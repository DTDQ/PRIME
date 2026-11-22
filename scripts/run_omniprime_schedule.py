#!/usr/bin/env python3
"""Incrementally run and publish OmniPRIME every 10 A-share trading days.

The job is intentionally idempotent: it derives the next signal date from the
last date in the local canonical weights file, uploads each new period as a
separate CSV, and only commits the local period after the platform receipt is
clean.  It stops doing work after 2026-12-25.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from pymysql.err import InterfaceError, OperationalError


PROJECT = Path(os.environ.get('OMNIPRIME_PROJECT', Path(__file__).resolve().parents[1])).resolve()
OUTPUTS = PROJECT / "outputs"
BUNDLE = OUTPUTS / "prime_output_202608_202610_bundle"
AUTOMATION = OUTPUTS / "omniprime_scheduler"
DATA = AUTOMATION / "data"
RUNS = AUTOMATION / "runs"
ARCHIVE = AUTOMATION / "archive"
STATE_PATH = AUTOMATION / "state.json"
CONFIG_PATH = Path(os.environ.get('OMNIPRIME_CONFIG', AUTOMATION / 'config.json'))
LOCAL_CONFIG = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}

PYTHON = Path(os.environ.get('OMNIPRIME_PYTHON', LOCAL_CONFIG.get('python', sys.executable)))
FACTOR = PROJECT / ".claude/skills/quant-data/factor.py"
FETCH_PANEL = PROJECT / "scripts/fetch_panel.py"
FETCH_EXTRA = PROJECT / "scripts/fetch_backfill.py"
FETCH_MACRO = PROJECT / "scripts/fetch_macro.py"
INFER = PROJECT / "scripts/infer_ext16_2101.py"
HISTORICAL_PANEL = PROJECT / "data/prime_panel_ext16.npz"
HISTORICAL_MACRO = PROJECT / "data/macro.parquet"
MASTER_WEIGHTS = BUNDLE / "results/prime_output/weights.csv"
GUARDIAN = BUNDLE / "model/guardian_fold6.joblib"

CUTOFF = date.fromisoformat(LOCAL_CONFIG.get('cutoff', '2026-12-25'))
FETCH_FLOOR = "2026-08-01"
LIVE_FROM = "2025-01-02"
VALIDATION_DATE = "2026-07-21"

BASE_SOURCES = ("stock_market", "stock_status", "stock_equity")
EXTRA_SOURCES = ("trading_descriptors", "stock_ttm", "barra_factors")

SSH_KEY = Path(LOCAL_CONFIG.get('ssh_key', str(Path.home()/'.ssh/id_ed25519_omniprime'))).expanduser()
REMOTE = LOCAL_CONFIG.get('remote', '')
REMOTE_DIR = LOCAL_CONFIG.get('remote_dir', '')
SSH_OPTS = (
    "-i", str(SSH_KEY),
    "-o", "BatchMode=yes",
    "-o", "IdentitiesOnly=yes",
    "-o", "ConnectTimeout=20",
    "-o", "StrictHostKeyChecking=yes",
)


class RetryableFailure(RuntimeError):
    """A temporary external failure; the next cron invocation should retry."""


def external_run(cmd, **kwargs):
    try:
        return run(cmd, **kwargs)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ConnectionError) as exc:
        raise RetryableFailure(f'external command unavailable: {Path(str(cmd[0])).name}: {exc}') from exc


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def run(cmd: list[str | Path], *, cwd: Path = PROJECT, capture: bool = False) -> str:
    argv = [str(x) for x in cmd]
    log("RUN " + " ".join(argv))
    result = subprocess.run(
        argv,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=capture,
        timeout=3600,
    )
    if capture:
        return result.stdout
    return ""


def atomic_dataframe(frame: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def load_factor_module():
    spec = importlib.util.spec_from_file_location("omniprime_factor", FACTOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {FACTOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refresh_calendar() -> pd.DataFrame:
    """Refresh the exchange calendar without downloading the stock tables."""
    factor = load_factor_module()
    conn = factor.get_connection("market")
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT date, is_trading_day FROM trading_calendar "
                "WHERE date >= %s AND date <= %s ORDER BY date",
                (LIVE_FROM, CUTOFF.isoformat()),
            )
            rows = cur.fetchall()
    finally:
        conn.close()
    if not rows:
        raise RuntimeError("trading_calendar returned no rows")
    new = pd.DataFrame(rows, columns=["date", "is_trading_day"])
    new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
    path = DATA / "trade_cal.parquet"
    if path.exists():
        old = pd.read_parquet(path)
        old["date"] = old["date"].astype(str)
        new = (pd.concat([old, new], ignore_index=True)
               .drop_duplicates("date", keep="last")
               .sort_values("date").reset_index(drop=True))
    atomic_dataframe(new, path)
    return new


def load_calendar() -> pd.DataFrame:
    """A complete cached calendar keeps non-signal days independent of the network."""
    path = DATA / 'trade_cal.parquet'
    if path.exists():
        calendar = pd.read_parquet(path)
        calendar['date'] = pd.to_datetime(calendar['date']).dt.strftime('%Y-%m-%d')
        if calendar['date'].min() <= LIVE_FROM and calendar['date'].max() >= CUTOFF.isoformat():
            return calendar
    try:
        return refresh_calendar()
    except (OSError, ConnectionError, InterfaceError, OperationalError) as exc:
        raise RetryableFailure(f'calendar unavailable: {exc}') from exc


def read_weight_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["日期", "代码", "权重"]:
            raise RuntimeError(f"unexpected weights header in {path}: {reader.fieldnames}")
        return list(reader)


def due_signal_dates(calendar: pd.DataFrame, today: date) -> list[str]:
    rows = read_weight_rows(MASTER_WEIGHTS)
    if not rows:
        raise RuntimeError("master weights is empty")
    last = max(row["日期"] for row in rows)
    # This job runs at 06:20. Today's closing prices do not exist yet.
    # Always use strictly earlier sessions, even when an operator runs it early.
    upper = min(today - timedelta(days=1), CUTOFF).isoformat()
    trading = sorted(calendar.loc[
        calendar["is_trading_day"].eq(1), "date"
    ].astype(str).unique())
    future = [day for day in trading if last < day <= upper]
    due: list[str] = []
    while len(future) >= 10:
        target = future[9]
        due.append(target)
        future = [day for day in future if day > target]
    return due


def trading_days(calendar: pd.DataFrame, end: str) -> list[str]:
    return sorted(calendar.loc[
        calendar["is_trading_day"].eq(1)
        & calendar["date"].astype(str).between(FETCH_FLOOR, end),
        "date",
    ].astype(str).tolist())


def earliest_missing(days: list[str], sources: tuple[str, ...]) -> str | None:
    for day in days:
        if any(not (DATA / source / f"{day}.parquet").exists() for source in sources):
            return day
    return None


def fetch_data(calendar: pd.DataFrame, end: str) -> None:
    days = trading_days(calendar, end)
    if not days or days[-1] != end:
        raise RuntimeError(f"{end} is absent from the A-share trading calendar")

    missing = earliest_missing(days, BASE_SOURCES)
    if missing:
        external_run([
            PYTHON, FETCH_PANEL,
            "--data-dir", DATA,
            "--from-date", missing,
            "--to-date", end,
            "--workers", "3",
        ])

    missing = earliest_missing(days, EXTRA_SOURCES)
    if missing:
        external_run([
            PYTHON, FETCH_EXTRA,
            "--data-dir", DATA,
            "--from", missing,
            "--to", end,
        ])

    absent = [f'{source}/{day}' for day in days for source in BASE_SOURCES + EXTRA_SOURCES
              if not (DATA / source / f'{day}.parquet').exists()]
    if absent:
        raise RetryableFailure(f"source data through {end} not ready: {absent[:12]}")

    macro = DATA / "macro_live.parquet"
    # US CPI is transformed using a 252-session lag. A short fetch silently
    # produces a missing CPI column and a different model input distribution.
    macro_start = (pd.Timestamp(end) - pd.DateOffset(years=2)).date().isoformat()
    external_run([
        PYTHON, FETCH_MACRO,
        "--from", macro_start,
        "--to", end,
        "--out", macro,
    ])
    frame = pd.read_parquet(macro)
    if frame.empty or pd.Timestamp(frame.index.max()).date().isoformat() < end:
        raise RetryableFailure(f"macro data not ready through {end}")
    last = frame.loc[frame.index <= pd.Timestamp(end)].iloc[-1]
    if last.isna().any():
        raise RetryableFailure(f'macro columns not ready: {last.index[last.isna()].tolist()}')


def validate_new_weights(path: Path, due: list[str]) -> list[dict[str, str]]:
    rows = read_weight_rows(path)
    found = sorted({row["日期"] for row in rows})
    if found != due:
        raise RuntimeError(f"inference dates mismatch: expected={due}, actual={found}")
    for day in due:
        part = [row for row in rows if row["日期"] == day]
        codes = [row["代码"] for row in part]
        weights = [float(row['权重']) for row in part]
        if any(not math.isfinite(w) or w <= 0 or w > 1 for w in weights):
            raise RuntimeError(f'invalid finite positive weights in {day}')
        total = sum(weights)
        if len(part) != 100 or len(set(codes)) != 100 or abs(total - 1.0) > 1e-9:
            raise RuntimeError(
                f"invalid {day}: rows={len(part)} unique={len(set(codes))} sum={total}"
            )
        if any(not re.fullmatch(r"\d{6}\.(SH|SZ)", code) for code in codes):
            raise RuntimeError(f"invalid Wind code in {day}")
    return rows


def run_inference(due: list[str]) -> tuple[Path, Path, Path]:
    end = due[-1]
    run_dir = RUNS / end.replace("-", "")
    if run_dir.exists():
        # Retain failed/prepared runs for recovery rather than deleting evidence.
        previous = run_dir.with_name(run_dir.name + '_' + datetime.now().strftime('%Y%m%dT%H%M%S'))
        run_dir.rename(previous)
    run_dir.mkdir(parents=True)
    run([
        PYTHON, INFER,
        "--project-root", PROJECT,
        "--checkpoint", BUNDLE / 'model/fold6.pt',
        "--data-dir", DATA,
        "--historical-panel", HISTORICAL_PANEL,
        "--historical-macro", HISTORICAL_MACRO,
        "--new-macro", DATA / "macro_live.parquet",
        "--from-date", LIVE_FROM,
        "--to-date", end,
        "--signal-dates", *due,
        "--validation-date", VALIDATION_DATE,
        "--expected-weights", MASTER_WEIGHTS,
        "--guardian-cache", GUARDIAN,
        "--out-dir", run_dir,
        "--point-in-time-live",
    ], cwd=BUNDLE)
    weights = run_dir / "weights_202608_202610.csv"
    rankings = run_dir / "rankings_202608_202610.csv"
    manifest = run_dir / "inference_manifest.json"
    validate_new_weights(weights, due)
    return weights, rankings, manifest


def ssh(command: str, *, capture: bool = True) -> str:
    return external_run(["ssh", *SSH_OPTS, REMOTE, command], cwd=AUTOMATION, capture=capture)


def write_period_files(rows: list[dict[str, str]], due: list[str], staging: Path) -> list[Path]:
    staging.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for day in due:
        path = staging / f"weights_{day.replace('-', '')}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["日期", "代码", "权重"],
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(row for row in rows if row["日期"] == day)
        files.append(path)
    return files


def upload_periods(files: list[Path]) -> int:
    before_text = ssh(f"stat -c %Y {REMOTE_DIR}/_回执.txt 2>/dev/null || echo 0")
    before = int(before_text.strip().splitlines()[-1])
    remote_temps: list[tuple[str, str]] = []
    for path in files:
        target = f'{REMOTE_DIR}/{path.name}'
        existing = ssh(f'if [ -e {shlex.quote(target)} ]; then sha256sum {shlex.quote(target)}; fi').strip()
        if existing:
            if existing.split()[0] != sha256(path):
                raise RuntimeError(f'refusing to overwrite a different remote period: {path.name}')
            # Local umask is private (077), but the platform ingests these files
            # under a separate account. Repair permissions when resuming too.
            ssh(f'chmod 644 {shlex.quote(target)}', capture=False)
            log(f'remote period already identical: {path.name}')
            continue
        temp = f"_{path.name}.upload"
        external_run(["scp", *SSH_OPTS, path, f"{REMOTE}:{REMOTE_DIR}/{temp}"], cwd=AUTOMATION)
        remote_temps.append((temp, path.name))
    if not remote_temps:
        # A previous run may have uploaded successfully but crashed before its
        # local commit. Identical files plus a clean receipt permit recovery.
        return 0
    moves = " && ".join(
        f"chmod 644 {shlex.quote(REMOTE_DIR+'/'+temp)} && test ! -e {shlex.quote(REMOTE_DIR+'/'+name)} && mv {shlex.quote(REMOTE_DIR+'/'+temp)} {shlex.quote(REMOTE_DIR+'/'+name)}"
        for temp, name in remote_temps
    )
    ssh(moves, capture=False)
    return before


def wait_for_receipt(before: int, latest: str) -> str:
    for attempt in range(31):
        out = ssh(
            f"stamp=$(stat -c %Y {REMOTE_DIR}/_回执.txt 2>/dev/null || echo 0); "
            f"echo $stamp; if [ $stamp -gt {before} ]; then cat {REMOTE_DIR}/_回执.txt; fi"
        )
        lines = out.splitlines()
        stamp = int(lines[0]) if lines else 0
        if stamp > before:
            receipt = "\n".join(lines[1:])
            if '错误:' in receipt and not re.search(r"错误:\s*无", receipt):
                if before == 0:
                    # Identical-file recovery may just have repaired permissions.
                    # Give the platform one fresh inspection before judging it.
                    before = stamp
                    log('waiting for a fresh receipt after repairing an existing upload')
                else:
                    raise RuntimeError(f"platform receipt contains errors:\n{receipt}")
            elif latest in receipt:
                if not re.search(r"错误:\s*无", receipt):
                    raise RuntimeError(f"platform receipt contains errors:\n{receipt}")
                return receipt
            else:
                log('received an intermediate receipt; waiting for the latest period')
        if attempt < 30:
            log(f"waiting for platform receipt ({attempt + 1}/30)")
            time.sleep(20)
    raise RetryableFailure("platform receipt was not refreshed within 10 minutes")


def commit_local(rows: list[dict[str, str]], rankings: Path, manifest: Path,
                 receipt: str, due: list[str]) -> None:
    old = read_weight_rows(MASTER_WEIGHTS)
    old_dates = {row["日期"] for row in old}
    collision = sorted(old_dates & set(due))
    if collision:
        raise RuntimeError(f"refusing to overwrite existing local periods: {collision}")
    merged = old + rows
    merged.sort(key=lambda row: row["日期"])
    tmp = MASTER_WEIGHTS.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["日期", "代码", "权重"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged)
    os.replace(tmp, MASTER_WEIGHTS)

    ARCHIVE.mkdir(parents=True, exist_ok=True)
    tag = f"{due[0].replace('-', '')}_{due[-1].replace('-', '')}"
    shutil.copy2(rankings, ARCHIVE / f"rankings_{tag}.csv")
    shutil.copy2(manifest, ARCHIVE / f"manifest_{tag}.json")
    (ARCHIVE / f"receipt_{tag}.txt").write_text(receipt + "\n", encoding="utf-8")
    STATE_PATH.write_text(json.dumps({
        "last_successful_signal": due[-1],
        "successful_signals": due,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "cutoff": CUTOFF.isoformat(),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight() -> None:
    if not re.fullmatch(r'[A-Za-z0-9_.@-]+', REMOTE) or not re.fullmatch(r'/[A-Za-z0-9_./-]+', REMOTE_DIR):
        raise RuntimeError(f'configure remote and remote_dir in local {CONFIG_PATH}')
    required = [PYTHON, FACTOR, FETCH_PANEL, FETCH_EXTRA, FETCH_MACRO, INFER,
                HISTORICAL_PANEL, HISTORICAL_MACRO, MASTER_WEIGHTS, GUARDIAN, SSH_KEY]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"preflight missing paths: {missing}")
    for source in BASE_SOURCES + EXTRA_SOURCES:
        if not (DATA / source).is_dir():
            raise RuntimeError(f"scheduler data source is not seeded: {source}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--today", help="testing override, YYYY-MM-DD")
    parser.add_argument("--dry-run", action="store_true",
                        help="check configuration and print completed due dates; no stock fetch/inference/upload")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    today = date.fromisoformat(args.today) if args.today else date.today()
    log(f"OmniPRIME scheduler start; today={today} cutoff={CUTOFF}")
    if today > CUTOFF:
        log("cutoff passed; no action")
        return 0
    preflight()
    calendar = load_calendar()
    due = due_signal_dates(calendar, today)
    if not due:
        log("no signal is due")
        return 0
    log("due signal dates: " + ", ".join(due))
    if args.dry_run:
        return 0

    ssh(f'test -d {shlex.quote(REMOTE_DIR)}')
    fetch_data(calendar, due[-1])
    new_weights, rankings, manifest = run_inference(due)
    rows = validate_new_weights(new_weights, due)
    period_files = write_period_files(rows, due, new_weights.parent / "upload")
    before = upload_periods(period_files)
    receipt = wait_for_receipt(before, due[-1])
    commit_local(rows, rankings, manifest, receipt, due)
    log(f"success through {due[-1]}; master_sha256={sha256(MASTER_WEIGHTS)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RetryableFailure as exc:
        log(f'DEFERRED: {exc}; next scheduled run will retry')
        raise SystemExit(75)
    except Exception as exc:
        log(f"FAILED: {type(exc).__name__}: {exc}")
        raise

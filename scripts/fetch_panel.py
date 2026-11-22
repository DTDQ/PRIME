#!/usr/bin/env python
"""按月分块从 Factor DB 拉原始表，逐日落 parquet，可断点续传。

    python scripts/fetch_panel.py --from-date 2019-01-01 --to-date 2026-08-07
    python scripts/fetch_panel.py --tables stock_market stock_status   # 只拉部分表

输出：
    data/<table>/<YYYY-MM-DD>.parquet     每个交易日一个文件
    data/trade_cal.parquet

已存在的日文件会跳过，所以中断后重跑即可继续。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prime.universe import INDUSTRY_COLS

SKILL_DIR = Path(__file__).resolve().parents[1] / ".claude/skills/quant-data"


@dataclass(frozen=True)
class TableSpec:
    database: str
    table: str
    columns: tuple[str, ...]


SPECS: dict[str, TableSpec] = {
    "stock_market": TableSpec("market", "stock_market", (
        "date", "stock_id", "open", "high", "low", "close", "volume", "amt",
        "vwap", "adj_factor", "pct_chg", "pre_close", "trade_status",
        "max_updown_open", "max_updown_close", "max_updown_ever",
    )),
    "stock_status": TableSpec("market", "stock_status", (
        "date", "stock_id", "is_ST", "is_new_stock", "winda", *INDUSTRY_COLS,
    )),
    "stock_equity": TableSpec("market", "stock_equity", (
        "date", "stock_id", "float_a_share", "tot_share_cap", "float_a_share_cap",
    )),
}
# 此入口负责基础三张表；扩展到 103 个特征时，另外三张表
# 由 scripts/fetch_backfill.py 补齐。


def load_skill_factor():
    """载入 skill 的 factor.py，只为复用它的凭证解析。"""
    path = SKILL_DIR / "factor.py"
    spec = importlib.util.spec_from_file_location("quant_data_factor", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def connect(factor_mod, database: str, read_timeout: int = 600):
    """自建连接：skill 默认 read_timeout=60，整月 64 列的查询会超时。"""
    import pymysql

    c = factor_mod._load_creds()
    return pymysql.connect(
        host=c["FACTOR_HOST"], port=int(c["FACTOR_PORT"]),
        user=c["FACTOR_USER"], password=c["FACTOR_PASSWORD"],
        database=database, charset="utf8mb4",
        connect_timeout=20, read_timeout=read_timeout,
        cursorclass=pymysql.cursors.Cursor,
    )


def month_ranges(start: str, end: str) -> list[tuple[str, str, str]]:
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for p in pd.period_range(lo.to_period("M"), hi.to_period("M"), freq="M"):
        out.append((str(p),
                    max(lo, p.start_time).date().isoformat(),
                    min(hi, p.end_time).date().isoformat()))
    return out


def atomic_parquet(frame: pd.DataFrame, target: Path) -> None:
    tmp = target.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def fetch_calendar(factor_mod, data_dir: Path, start: str, end: str) -> pd.DataFrame:
    path = data_dir / "trade_cal.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        d = cached["date"].astype(str)
        # 缓存必须覆盖请求区间，否则重拉 —— 否则会静默返回一个更短的日历
        if d.min() <= start and d.max() >= end:
            return cached
        print(f"[cal] 缓存只覆盖 {d.min()}..{d.max()}，重新拉取 {start}..{end}", flush=True)
    conn = connect(factor_mod, "market")
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT date, is_trading_day FROM trading_calendar "
                "WHERE date >= %s AND date <= %s ORDER BY date", (start, end))
            cols = [d[0] for d in cur.description]
            frame = pd.DataFrame.from_records(cur.fetchall(), columns=cols)
    finally:
        conn.close()
    if frame.empty:
        raise RuntimeError("trading_calendar 返回空")
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    # **合并**而不是覆盖。之前是直接 atomic_parquet(frame)，
    # 于是 `--to-date 2018-12-31` 会把一份 2019~2026 的日历换成只有 2016~2018 的，
    # 下游 build_prime_panel 静默地只建了 731 天的面板。
    if path.exists():
        old = pd.read_parquet(path)
        old["date"] = old["date"].astype(str)
        frame = (pd.concat([old, frame])
                 .drop_duplicates(subset="date", keep="last")
                 .sort_values("date").reset_index(drop=True))
    atomic_parquet(frame, path)
    return frame


def fetch_month(factor_mod, name: str, spec: TableSpec, data_dir: Path,
                month: str, start: str, end: str, expected: tuple[str, ...],
                retries: int) -> tuple[str, str, int, int]:
    out_dir = data_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if expected and all((out_dir / f"{d}.parquet").exists() for d in expected):
        return name, month, 0, len(expected)

    cols_sql = ", ".join(f"`{c}`" for c in spec.columns)
    sql = (f"SELECT {cols_sql} FROM `{spec.table}` "
           "WHERE `date` >= %s AND `date` <= %s ORDER BY `date`, `stock_id`")

    last_err = None
    for attempt in range(1, retries + 1):
        conn = None
        try:
            conn = connect(factor_mod, spec.database)
            with conn.cursor() as cur:
                cur.execute(sql, (start, end))
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            frame = pd.DataFrame.from_records(rows, columns=cols)
            if frame.empty:
                return name, month, 0, 0
            frame["date"] = pd.to_datetime(frame["date"])
            written = skipped = 0
            for date, daily in frame.groupby("date", sort=True):
                target = out_dir / f"{date:%Y-%m-%d}.parquet"
                if target.exists():
                    skipped += 1
                    continue
                daily = daily.drop(columns=["date"]).reset_index(drop=True)
                if daily["stock_id"].duplicated().any():
                    raise RuntimeError(f"{spec.table} {date:%Y-%m-%d} 有重复 stock_id")
                atomic_parquet(daily, target)
                written += 1
            return name, month, written, skipped
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2 ** (attempt - 1))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    raise RuntimeError(f"{spec.table} {month} 重试 {retries} 次仍失败: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--from-date", default="2019-01-01")
    ap.add_argument("--to-date", default="2026-08-07")
    ap.add_argument("--tables", nargs="+", choices=sorted(SPECS), default=sorted(SPECS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    factor_mod = load_skill_factor()

    cal = fetch_calendar(factor_mod, args.data_dir, args.from_date, args.to_date)
    trading = cal.loc[cal["is_trading_day"].eq(1), "date"].astype(str)
    months = month_ranges(args.from_date, args.to_date)
    expected_by_month = {m: tuple(trading[trading.str.startswith(m)]) for m, _, _ in months}
    print(f"交易日 {trading.min()}..{trading.max()} 共 {len(trading)} 天", flush=True)

    tasks = [(n, SPECS[n], m, s, e) for n in args.tables for m, s, e in months]
    print(f"任务 {len(tasks)} 个（{len(args.tables)} 表 × {len(months)} 月），"
          f"workers={args.workers}", flush=True)

    done = written_total = 0
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_month, factor_mod, n, sp, args.data_dir, m, s, e,
                          expected_by_month[m], args.retries): (n, m)
                for n, sp, m, s, e in tasks}
        for fut in as_completed(futs):
            n, m = futs[fut]
            done += 1
            try:
                _, _, w, sk = fut.result()
                written_total += w
                if done % 20 == 0 or w:
                    print(f"[{done}/{len(tasks)}] {n} {m}: +{w}天 (skip {sk})", flush=True)
            except Exception as exc:
                failures.append((n, m, str(exc)[:200]))
                print(f"[{done}/{len(tasks)}] {n} {m}: 失败 {str(exc)[:120]}", flush=True)

    print(f"\n完成：新写入 {written_total} 个日文件", flush=True)
    if failures:
        print(f"失败 {len(failures)} 个任务：", flush=True)
        for n, m, e in failures[:20]:
            print(f"  {n} {m}: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

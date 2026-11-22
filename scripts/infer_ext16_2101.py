#!/usr/bin/env python3
"""Extend ext16_2101 with fixed fold-6 weights and the original Risk Guardian.

This script does not retrain the neural model.  It rebuilds the exact 103 input
features from point-in-time daily source tables, restores fold6.pt, refits the
Guardian on the original fold-6 train/validation windows, and emits rankings
and equal-weight Top-100 portfolios for requested signal dates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


SIGNAL_DATES = (
    "2026-08-04", "2026-08-18", "2026-09-01",
    "2026-09-15", "2026-09-29", "2026-10-20",
)

SOURCES = {
    "trading_descriptors": None,
    "stock_ttm": [
        "net_profit_parent_comp_ttm", "net_cash_flows_oper_act_ttm",
        "roe_ttm", "grossprofitmargin_ttm", "ocftoor_ttm",
        "debttoassets_mrq",
    ],
    "barra_factors": [
        "size", "beta", "momentum", "volatility", "nlsize", "value",
        "liquidity", "earnings_yield", "growth", "leverage",
    ],
}

PRICE_COLS = ("open", "high", "low", "close", "vwap")


def parse_args() -> argparse.Namespace:
    code_root = Path(__file__).resolve().parent
    project_root = code_root.parent
    bundle_root = project_root / 'outputs/prime_output_202608_202610_bundle'
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=project_root)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--historical-panel", type=Path,
                    default=Path("data/prime_panel_ext16.npz"))
    ap.add_argument("--historical-macro", type=Path,
                    default=Path("data/macro.parquet"))
    ap.add_argument("--new-macro", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path,
                    default=bundle_root / "model/fold6.pt")
    ap.add_argument("--from-date", default="2025-01-02")
    ap.add_argument("--to-date", default="2026-10-23")
    ap.add_argument("--signal-dates", nargs="+", default=list(SIGNAL_DATES))
    ap.add_argument("--validation-date", default="2026-07-21")
    ap.add_argument("--expected-weights", type=Path, default=None)
    ap.add_argument("--guardian-cache", type=Path,
                    default=bundle_root / "model/guardian_fold6.joblib")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--point-in-time-live",
        action="store_true",
        help=("对 --signal-dates 使用信号日收盘时可知的可交易状态，不读取次日一字涨停；"
              "用于实盘定时推理"),
    )
    return ap.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def trading_days(data_dir: Path, start: str, end: str) -> list[str]:
    cal = pd.read_parquet(data_dir / "trade_cal.parquet")
    d = cal.loc[cal["is_trading_day"].eq(1), "date"].astype(str)
    return sorted(d[(d >= start) & (d <= end)].tolist())


def build_live_panel(data_dir: Path, start: str, end: str,
                     feature_names_expected: list[str], feature_groups: dict,
                     macro: np.ndarray, prime_mods: dict,
                     point_in_time_dates: set[str] | None = None):
    Panel = prime_mods["Panel"]
    build_features = prime_mods["build_features"]
    rolling_zscore = prime_mods["rolling_zscore"]
    FEATURE_NAMES = prime_mods["FEATURE_NAMES"]
    eligible_mask = prime_mods["eligible_mask"]
    industry_labels = prime_mods["industry_labels"]

    days = trading_days(data_dir, start, end)
    raw: dict[str, tuple] = {}
    all_ids: set[str] = set()
    for i, day in enumerate(days):
        paths = [data_dir / table / f"{day}.parquet"
                 for table in ("stock_market", "stock_status", "stock_equity")]
        if not all(p.exists() for p in paths):
            continue
        market, status, equity = (pd.read_parquet(p) for p in paths)
        ok = eligible_mask(status) & industry_labels(status).ge(0)
        ids = status.loc[ok, "stock_id"].astype(str)
        if ids.empty:
            continue
        raw[day] = (market.set_index("stock_id"), set(ids),
                    equity.set_index("stock_id"))
        all_ids.update(ids)
        if (i + 1) % 100 == 0:
            print(f"read raw {i + 1}/{len(days)}", flush=True)

    days = [d for d in days if d in raw]
    stock_ids = sorted(all_ids)
    pos = {sid: i for i, sid in enumerate(stock_ids)}
    T, N = len(days), len(stock_ids)
    print(f"live panel raw: {days[0]}..{days[-1]} T={T} N={N}", flush=True)

    mats = {k: np.full((T, N), np.nan, dtype=np.float32)
            for k in ("close", "open", "high", "low", "vwap",
                      "volume", "amount", "fshare")}
    eligible = np.zeros((T, N), dtype=bool)
    has_volume = np.zeros((T, N), dtype=bool)
    limit_up_open = np.zeros((T, N), dtype=bool)

    for ti, day in enumerate(days):
        market, ids, equity = raw[day]
        sub = market.loc[market.index.intersection(ids)]
        idx = np.array([pos[str(s)] for s in sub.index], dtype=np.int64)
        adj = sub["adj_factor"].to_numpy(dtype=np.float64)
        for col in PRICE_COLS:
            mats[col][ti, idx] = (sub[col].to_numpy(dtype=np.float64) * adj).astype(np.float32)
        mats["volume"][ti, idx] = sub["volume"].to_numpy(dtype=np.float32)
        mats["amount"][ti, idx] = sub["amt"].to_numpy(dtype=np.float32)
        mats["fshare"][ti, idx] = equity["float_a_share"].reindex(
            sub.index).to_numpy(dtype=np.float32)
        eligible[ti, idx] = True
        vol = sub["volume"].to_numpy(dtype=np.float64)
        has_volume[ti, idx] = np.nan_to_num(vol, nan=0.0) > 0
        high = sub["high"].to_numpy(dtype=float)
        low = sub["low"].to_numpy(dtype=float)
        pre = sub["pre_close"].to_numpy(dtype=float)
        limit_up_open[ti, idx] = (high == low) & (high > pre)

    print("building the original 35 OHLCV features", flush=True)
    features = build_features(
        mats["close"], mats["open"], mats["high"], mats["low"], mats["vwap"],
        mats["volume"], mats["amount"], mats["fshare"],
    )
    features = rolling_zscore(features, 20)
    finite_features = np.isfinite(features).all(axis=2)
    base_valid = eligible & has_volume & finite_features
    valid = base_valid.copy()
    valid[:-1] &= ~limit_up_open[1:]
    valid[-1:] = False
    valid[:250] = False
    # 历史回放可用次日开盘状态复核可成交性；实盘信号在 T 日收盘产生，不能读取
    # T+1 的涨停/停牌信息。对明确标记的实盘日期恢复为纯 T 日可知的筛选口径。
    for day in point_in_time_dates or set():
        if day in days:
            ti = days.index(day)
            if ti >= 250:
                valid[ti] = base_valid[ti]

    blocks = [features]
    names = list(FEATURE_NAMES)
    group_cycle = ("bull", "bear", "fric")
    for source, requested in SOURCES.items():
        src_dir = data_dir / source
        probes = sorted(src_dir.glob("*.parquet"))
        if not probes:
            raise FileNotFoundError(f"no source data: {src_dir}")
        probe = pd.read_parquet(probes[-1])
        use = requested or [c for c in probe.columns if c != "stock_id"]
        use = [c for c in use if c in probe.columns]
        arr = np.full((T, N, len(use)), np.nan, dtype=np.float32)
        for ti, day in enumerate(days):
            path = src_dir / f"{day}.parquet"
            if not path.exists():
                continue
            frame = pd.read_parquet(path, columns=["stock_id"] + use)
            idx = frame["stock_id"].astype(str).map(pos)
            ok = idx.notna()
            if ok.any():
                arr[ti, idx[ok].to_numpy(dtype=np.int64), :] = frame.loc[
                    ok, use].to_numpy(dtype=np.float32)
        standardized = np.zeros_like(arr)
        denom = np.maximum(valid.sum(1), 1)
        for j, col in enumerate(use):
            coverage = (np.isfinite(arr[:, :, j]) & valid).sum(1) / denom
            good_days = coverage >= 0.5
            standardized[:, :, j] = cs_standardize(
                arr[:, :, j], valid & good_days[:, None])
            names.append(f"{source[:4]}_{col}")
            feature_groups.setdefault(names[-1], group_cycle[(len(names) - 1) % 3])
        del arr
        blocks.append(standardized)
        print(f"extended {source}: +{len(use)} features", flush=True)

    features = np.concatenate(blocks, axis=2)
    if names != feature_names_expected:
        mismatch = [(i, a, b) for i, (a, b) in enumerate(
            zip(names, feature_names_expected)) if a != b]
        raise RuntimeError(f"feature schema mismatch: {mismatch[:5]} ")
    group_idx = {g: [i for i, n in enumerate(names) if feature_groups[n] == g]
                 for g in ("bull", "bear", "fric")}
    fake_fwd = np.zeros(valid.shape, dtype=np.float32)
    return Panel(features=features, macro=macro, fwd_ret=fake_fwd, valid=valid,
                 days=days, feature_names=names, group_idx=group_idx, horizon=10,
                 stock_ids=stock_ids)


def cs_standardize(a: np.ndarray, valid: np.ndarray,
                   clip: float = 5.0) -> np.ndarray:
    out = np.zeros_like(a, dtype=np.float32)
    for t in range(a.shape[0]):
        v = valid[t]
        if v.sum() < 50:
            continue
        x = a[t, v].astype(np.float64)
        ok = np.isfinite(x)
        if ok.sum() < 50:
            continue
        med = np.median(x[ok])
        q1, q3 = np.percentile(x[ok], [25, 75])
        iqr = q3 - q1
        scale = iqr / 1.349 if iqr > 0 else (np.std(x[ok]) or 1.0)
        z = np.clip((x - med) / (scale + 1e-12), -clip, clip)
        z[~ok] = 0.0
        out[t, np.flatnonzero(v)] = z.astype(np.float32)
    return out


def config_from_checkpoint(saved: dict, Config):
    cfg = Config()
    for section, values in saved.items():
        obj = getattr(cfg, section)
        for key, value in values.items():
            setattr(obj, key, value)
    return cfg


def fold6_indices(panel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    D = np.asarray(panel.days)
    usable = panel.usable_days()
    H = panel.horizon
    te = usable[(D[usable] >= "2026-01-01") & (D[usable] < "2026-08-01")]
    test_start = int(te[0])
    val_end = test_start - max(H, 10)
    val_start = (pd.Timestamp(str(D[test_start])) -
                 pd.DateOffset(months=12)).date().isoformat()
    va = usable[(usable < val_end) & (D[usable] >= val_start)]
    tr = usable[usable < (int(va[0]) - max(H, 10))]
    return tr, va, te


def load_combined_macro(old_path: Path, new_path: Path) -> pd.DataFrame:
    old = pd.read_parquet(old_path).sort_index()
    new = pd.read_parquet(new_path).sort_index()
    new_only = new.loc[new.index > old.index.max()]
    return pd.concat([old, new_only]).sort_index()


def write_outputs(out_dir: Path, dates: list[str], panel, scores: np.ndarray,
                  guardian, checkpoint: Path, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = out_dir / "rankings_202608_202610.csv"
    weights_path = out_dir / "weights_202608_202610.csv"
    selections: dict[str, list[str]] = {}

    with ranking_path.open("w", newline="", encoding="utf-8-sig") as rf, \
            weights_path.open("w", newline="", encoding="utf-8-sig") as wf:
        rw, ww = csv.writer(rf), csv.writer(wf)
        rw.writerow(["日期", "代码", "模型得分", "原始排名", "Guardian崩盘概率",
                     "Guardian通过", "实际Top100"])
        ww.writerow(["日期", "代码", "权重"])
        for day in dates:
            t = panel.days.index(day)
            valid = panel.valid[t] & np.isfinite(scores[t])
            idx = np.flatnonzero(valid)
            order = idx[np.argsort(-scores[t, idx])]
            X = np.column_stack([panel.features[t, idx], scores[t, idx]])
            probability = guardian.clf.predict_proba(X)[:, 1]
            safe = probability < guardian.report.theta
            if safe.sum() < 100:
                keep = np.argsort(probability)[:100]
                safe = np.zeros_like(safe)
                safe[keep] = True
            candidates = idx[safe]
            selected = candidates[np.argsort(-scores[t, candidates])[:100]]
            selected_set = set(selected.tolist())
            selections[day] = [panel.stock_ids[i] for i in selected]
            raw_rank = {int(i): rank for rank, i in enumerate(order, start=1)}
            pmap = {int(i): float(p) for i, p in zip(idx, probability)}
            smap = {int(i): bool(x) for i, x in zip(idx, safe)}
            for i in order:
                rw.writerow([day, panel.stock_ids[i], f"{scores[t, i]:.9g}",
                             raw_rank[int(i)], f"{pmap[int(i)]:.9g}",
                             int(smap[int(i)]), int(int(i) in selected_set)])
            for i in selected:
                ww.writerow([day, panel.stock_ids[i], "0.01"])

    report.update({
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha256(checkpoint),
        "signal_dates": dates,
        "n_signal_dates": len(dates),
        "n_holdings_each": 100,
        "guardian": guardian.report.__dict__,
        "outputs": [ranking_path.name, weights_path.name],
    })
    (out_dir / "inference_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.project_root))
    from prime.config import Config
    from prime.data import Panel, encode_macro, load_panel
    from prime.features import FEATURE_NAMES, build_features, rolling_zscore
    from prime.guardian import RiskGuardian
    from prime.model import build_model
    from prime.train import predict_scores
    from prime.universe import eligible_mask, industry_labels

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = config_from_checkpoint(checkpoint["cfg"], Config)
    cfg.train.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.train.num_workers = 0

    meta = json.loads(args.historical_panel.with_suffix(".meta.json").read_text())
    hist_npz = np.load(args.historical_panel, allow_pickle=True)
    hist_days = hist_npz["days"].astype(str).tolist()
    hist_valid = hist_npz["valid"]
    D = np.asarray(hist_days)
    usable = np.flatnonzero(hist_valid.sum(1) >= 100)
    te = usable[(D[usable] >= "2026-01-01") & (D[usable] < "2026-08-01")]
    test_start = int(te[0])
    embargo = max(int(meta["horizon"]), 10)
    val_end = test_start - embargo
    val_start = (pd.Timestamp(str(D[test_start])) -
                 pd.DateOffset(months=12)).date().isoformat()
    va = usable[(usable < val_end) & (D[usable] >= val_start)]
    tr = usable[usable < (int(va[0]) - embargo)]
    old_macro_frame = pd.read_parquet(args.historical_macro)
    raw_hist_macro = encode_macro(old_macro_frame, hist_days, cfg.data.macro_months)
    fit_macro = raw_hist_macro[:int(tr[-1]) + 1]
    macro_mu, macro_sd = fit_macro.mean(0), fit_macro.std(0)
    feature_names = list(meta["feature_names"])
    group_idx = {g: [i for i, name in enumerate(feature_names)
                     if meta["feature_groups"][name] == g]
                 for g in ("bull", "bear", "fric")}
    model = build_model(cfg, feature_names, group_idx).to(cfg.train.device)
    model.load_state_dict(checkpoint["state_dict"])
    have_guardian_cache = bool(args.guardian_cache and args.guardian_cache.exists())
    if have_guardian_cache:
        import joblib
        guardian = joblib.load(args.guardian_cache)
        print(f"loaded Guardian cache: {args.guardian_cache}", flush=True)
    else:
        historical = load_panel(args.historical_panel, args.historical_macro,
                                cfg.data.macro_months)
        historical.macro = ((historical.macro - macro_mu) /
                            (macro_sd + 1e-8)).astype(np.float32)
        hist_scores = predict_scores(model, historical, np.concatenate([tr, va]), cfg)
        guardian = RiskGuardian(cfg.guardian)
        guardian.fit(historical.features, hist_scores, historical.fwd_ret,
                     historical.valid, tr, va, forbidden_idx=te)
        if args.guardian_cache:
            import joblib
            args.guardian_cache.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(guardian, args.guardian_cache)
            print(f"cached Guardian: {args.guardian_cache}", flush=True)
        del historical, hist_scores
    print(guardian.report, flush=True)

    combined_macro = load_combined_macro(args.historical_macro, args.new_macro)
    live_days = trading_days(args.data_dir, args.from_date, args.to_date)
    live_macro = encode_macro(combined_macro, live_days, cfg.data.macro_months)
    live_macro = ((live_macro - macro_mu) / (macro_sd + 1e-8)).astype(np.float32)
    prime_mods = {
        "Panel": Panel, "build_features": build_features,
        "rolling_zscore": rolling_zscore, "FEATURE_NAMES": FEATURE_NAMES,
        "eligible_mask": eligible_mask, "industry_labels": industry_labels,
    }
    live = build_live_panel(args.data_dir, args.from_date, args.to_date,
                            feature_names, dict(meta["feature_groups"]),
                            live_macro, prime_mods,
                            (set(args.signal_dates) if args.point_in_time_live else None))
    # 归档面板是模型发布时的冻结特征快照；原始日表可能会被数据供应商
    # 事后修订。因此，版本复现校验必须在该冻结快照上完成，不能把“数据
    # 修订”误报为模型/代码失败。实盘信号仍完全由最新日表重建。
    wanted = list(args.signal_dates)
    missing = [d for d in wanted if d not in live.days]
    if missing:
        raise RuntimeError(f"dates absent from live panel: {missing}")
    idx = np.array([live.days.index(d) for d in wanted], dtype=np.int64)
    empty = [live.days[t] for t in idx if live.valid[t].sum() < 100]
    if empty:
        raise RuntimeError(f"dates have insufficient valid stocks: {empty}")
    live_scores = predict_scores(model, live, idx, cfg)

    validation = {}
    if args.expected_weights:
        expected = pd.read_csv(args.expected_weights)
        expected = set(expected.loc[expected["日期"].astype(str).eq(args.validation_date),
                                    "代码"].astype(str))
        if args.validation_date not in hist_days:
            raise RuntimeError(f"validation date absent from archive: {args.validation_date}")
        archived = load_panel(args.historical_panel, args.historical_macro,
                              cfg.data.macro_months)
        archived.macro = ((archived.macro - macro_mu) /
                          (macro_sd + 1e-8)).astype(np.float32)
        t = archived.days.index(args.validation_date)
        archived_scores = predict_scores(model, archived, np.array([t]), cfg)
        selected = guardian.select(archived.features[t], archived_scores[t],
                                   archived.valid[t], 100)
        actual = {archived.stock_ids[i] for i in selected}
        overlap = len(actual & expected)
        validation = {
            "date": args.validation_date,
            "expected_count": len(expected),
            "actual_count": len(actual),
            "overlap": overlap,
            "exact_match": actual == expected,
            "missing": sorted(expected - actual),
            "unexpected": sorted(actual - expected),
        }
        print(f"validation {args.validation_date}: {overlap}/100", flush=True)
        if actual != expected:
            raise RuntimeError(f"historical reproduction failed: {validation}")
        del archived, archived_scores

    report = {
        "experiment": "ext16_2101",
        "method": "fixed fold6 PRIME checkpoint + refitted original fold6 Risk Guardian",
        "retrained": False,
        "feature_count": len(feature_names),
        "fold6_train": [hist_days[int(tr[0])], hist_days[int(tr[-1])]],
        "fold6_validation": [hist_days[int(va[0])], hist_days[int(va[-1])]],
        "historical_reproduction": validation,
        "source_data_through": args.to_date,
    }
    write_outputs(args.out_dir, list(args.signal_dates), live, live_scores,
                  guardian, args.checkpoint, report)
    print(f"wrote results to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

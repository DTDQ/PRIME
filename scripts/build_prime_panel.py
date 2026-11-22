#!/usr/bin/env python
"""按论文口径构造面板：OHLCV -> bull/bear/fric 特征 -> 20 日滚动 Z-score。

    python scripts/build_prime_panel.py --from-date 2019-01-01 --to-date 2026-08-07

基础面板使用 35 个 OHLCV 衍生特征、20 日滚动 Z-score、原始 tau 日前瞻收益，
形状为 [T,N,F]。扩展到当前 103 个特征使用 scripts/extend_panel.py。

全部按论文 4.1 / 3.2 来。股票池口径（ST/次新/winda/停牌/次日一字板）保留，
那是"能不能买"的问题，和模型无关。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prime.features import (          # noqa: E402
    FEATURE_NAMES, FEATURE_SPEC, build_features, rolling_zscore,
)
from prime.universe import eligible_mask, industry_labels   # noqa: E402

PRICE_COLS = ["open", "high", "low", "close", "vwap"]


def trading_days(data_dir: Path, start: str, end: str) -> list[str]:
    cal = pd.read_parquet(data_dir / "trade_cal.parquet")
    d = cal.loc[cal["is_trading_day"].eq(1), "date"].astype(str)
    return sorted(d[(d >= start) & (d <= end)].tolist())


def load_day(data_dir: Path, table: str, date: str):
    p = data_dir / table / f"{date}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/prime_panel.npz"))
    ap.add_argument("--from-date", default="2019-01-01")
    ap.add_argument("--to-date", default="2026-08-07")
    ap.add_argument("--horizon", type=int, default=10,
                    help="论文的 tau。论文没给具体值，默认 10 个交易日")
    ap.add_argument("--zscore-window", type=int, default=20, help="论文 4.1 的 20 日")
    ap.add_argument("--min-amt-pct", type=float, default=0.0,
                    help="每天剔除 20 日平均成交额最低的这个比例（0.2 = 剔除后 20%%）。"
                         "0 = 关闭（论文行为，全 A 不设流动性门槛）。"
                         "用截面分位而非绝对金额：2016-2026 全市场成交额量级变化很大，"
                         "绝对阈值会给不同年份施加不同强度的筛选。")
    ap.add_argument("--amt-window", type=int, default=20, help="成交额滚动平均窗口")
    args = ap.parse_args()

    days = trading_days(args.data_dir, args.from_date, args.to_date)
    print(f"交易日 {days[0]}..{days[-1]} 共 {len(days)} 天", flush=True)

    # ---- pass 1：读全量，建股票索引 ----
    raw: dict[str, tuple] = {}
    all_ids: set[str] = set()
    for i, d in enumerate(days):
        mkt, sts = load_day(args.data_dir, "stock_market", d), load_day(args.data_dir, "stock_status", d)
        eq = load_day(args.data_dir, "stock_equity", d)
        if mkt is None or sts is None or eq is None:
            continue
        ok = eligible_mask(sts) & industry_labels(sts).ge(0)
        ids = sts.loc[ok, "stock_id"].astype(str)
        if ids.empty:
            continue
        raw[d] = (mkt.set_index("stock_id"), set(ids), eq.set_index("stock_id"))
        all_ids |= set(ids)
        if (i + 1) % 200 == 0:
            print(f"  读取 {i+1}/{len(days)}  累计股票 {len(all_ids)}", flush=True)

    days = [d for d in days if d in raw]
    stock_ids = sorted(all_ids)
    pos = {s: i for i, s in enumerate(stock_ids)}
    T, N = len(days), len(stock_ids)
    print(f"面板 T={T} N={N} F={len(FEATURE_NAMES)}", flush=True)

    # ---- pass 2：铺成 [T,N] 价量矩阵 ----
    mats = {k: np.full((T, N), np.nan, dtype=np.float32)
            for k in ("close", "open", "high", "low", "vwap", "volume", "amount", "fshare")}
    eligible = np.zeros((T, N), dtype=bool)
    has_volume = np.zeros((T, N), dtype=bool)
    limit_up_open = np.zeros((T, N), dtype=bool)   # 一字涨停：high==low 且当天涨

    for ti, d in enumerate(days):
        mkt, ids, eq = raw[d]
        sub = mkt.loc[mkt.index.intersection(ids)]
        idx = np.array([pos[s] for s in sub.index])
        adj = sub["adj_factor"].to_numpy(dtype=np.float64)
        for c in PRICE_COLS:
            mats[c][ti, idx] = (sub[c].to_numpy(dtype=np.float64) * adj).astype(np.float32)
        mats["volume"][ti, idx] = sub["volume"].to_numpy(dtype=np.float32)
        mats["amount"][ti, idx] = sub["amt"].to_numpy(dtype=np.float32)
        fs = eq["float_a_share"].reindex(sub.index).to_numpy(dtype=np.float64)
        mats["fshare"][ti, idx] = fs.astype(np.float32)

        eligible[ti, idx] = True
        v = sub["volume"].to_numpy(dtype=np.float64)
        has_volume[ti, idx] = np.nan_to_num(v, nan=0.0) > 0
        hi, lo = sub["high"].to_numpy(float), sub["low"].to_numpy(float)
        pc = sub["pre_close"].to_numpy(float)
        limit_up_open[ti, idx] = (hi == lo) & (hi > pc)
        if (ti + 1) % 400 == 0:
            print(f"  铺矩阵 {ti+1}/{T}", flush=True)

    # ---- 特征 ----
    print("算特征...", flush=True)
    feats = build_features(mats["close"], mats["open"], mats["high"], mats["low"],
                           mats["vwap"], mats["volume"], mats["amount"], mats["fshare"])
    print(f"20 日滚动 Z-score（论文 4.1）...", flush=True)
    feats = rolling_zscore(feats, args.zscore_window)

    # ---- label：论文式 (4) 的 tau 日前瞻收益，**不做中性化、不做 rank 变换** ----
    H = args.horizon
    vwap = mats["vwap"]
    fwd = np.full((T, N), np.nan, dtype=np.float32)
    fwd[: T - H - 1] = vwap[1 + H : T] / vwap[1 : T - H] - 1.0

    # ---- valid：可买 = 合格 且 未停牌 且 次日非一字板 且 特征/label 齐全 ----
    valid = eligible & has_volume
    valid[: T - 1] &= ~limit_up_open[1:]            # t+1 一字涨停买不到
    valid[T - 1 :] = False
    valid &= np.isfinite(fwd)
    warm = max(args.zscore_window, 250)             # 最长窗口 dist_to_high250
    valid[:warm] = False
    valid &= np.isfinite(feats).all(axis=2)

    # ---- 流动性门槛（论文没有，见 --min-amt-pct 的说明） ----
    #
    # 动机：等权采样下，数量占优的小微盘主导损失函数；它们截面离散度大、
    # 极端收益多，模型为了降损失会优先适配这批样本，最终因子在 Barra 归因上
    # 呈现明显的小市值/低流动性暴露。实测本模型的选股画像正是如此
    # （fric 组「模型偏好 vs 真实赢家」相关性 -0.936）。
    #
    # 门槛同时作用于训练和回测：只滤训练集会让模型在推理时碰到没见过的微盘票，
    # 外推行为不可控；而且基准（全池等权）不变、组合池子变了，超额不可比。
    amt20 = np.full_like(mats["amount"], np.nan)
    if args.min_amt_pct > 0:
        a = np.nan_to_num(mats["amount"], nan=0.0).astype(np.float64)
        c = np.cumsum(a, axis=0)
        w = args.amt_window
        amt20[w - 1:] = ((c[w - 1:] - np.vstack([np.zeros((1, N)), c[:-w]])) / w).astype(np.float32)
        drop = np.zeros_like(valid)
        for t in range(T):
            v = valid[t]
            if v.sum() < 100:
                continue
            x = amt20[t, v]
            thr = np.nanquantile(x, args.min_amt_pct)
            idx = np.flatnonzero(v)
            drop[t, idx[~(x > thr)]] = True
        before = valid.sum(1)[warm:].mean()
        valid &= ~drop
        print(f"流动性门槛：剔除 {args.min_amt_pct:.0%} 最不活跃  "
              f"日均可用 {before:.0f} -> {valid.sum(1)[warm:].mean():.0f} 只", flush=True)

    # ---- 存 ----
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, features=feats, valid=valid, fwd_ret=fwd,
        days=np.array(days), stock_ids=np.array(stock_ids),
    )
    meta = {
        "T": T, "N": N, "F": len(FEATURE_NAMES), "horizon": H,
        "zscore_window": args.zscore_window,
        "feature_names": FEATURE_NAMES,
        "feature_groups": {n: g for n, g, _ in FEATURE_SPEC},
        "paper_terms": {n: t for n, _, t in FEATURE_SPEC},
        "from": days[0], "to": days[-1],
        "avg_universe": float(valid.sum(1)[warm:].mean()),
        "min_amt_pct": args.min_amt_pct,
        "amt_window": args.amt_window,
        "label": "raw tau-day forward VWAP return (paper eq.4) — NOT neutralized",
        "normalization": f"{args.zscore_window}-day rolling z-score (paper 4.1)",
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    print(f"\n写出 {args.out}  T={T} N={N} F={len(FEATURE_NAMES)}")
    print(f"日均可用 {valid.sum(1)[warm:].mean():.0f} 只   有效天 {(valid.sum(1) >= 100).sum()}")
    print(f"label: tau={H} 日 VWAP 前瞻收益，原始值   "
          f"均值 {np.nanmean(fwd[valid]):+.4%}  std {np.nanstd(fwd[valid]):.4%}")


if __name__ == "__main__":
    main()

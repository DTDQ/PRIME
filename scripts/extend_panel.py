#!/usr/bin/env python
"""把 trading_descriptors / stock_ttm / barra_factors 接进面板，35 -> ~104 个特征。

    python scripts/extend_panel.py --out data/prime_panel_ext.npz

论文 3.2 只用 OHLCV，所以原面板 35 个特征全部是量价衍生。实测这 35 个特征的
信息上限约 RankIC 0.07（PRIME 0.054 / GBDT 0.067，两条完全不同的技术路线
收敛到同一区间）。要突破必须加信息源，而不是继续调架构。

新增三块，与现有短周期量价的信息重叠都很低：
    trading_descriptors  52 列  3/6/12 个月尺度的量能/换手/波动/动量描述子
    stock_ttm             6 列  ROE/毛利率/经营现金流/资产负债率等基本面（TTM）
    barra_factors        10 列  10 个风格暴露

标准化口径**故意和原 35 个不同**：
  原 35 个用 20 日滚动 Z-score（论文 4.1），那是时序方向的归一化，适合
  "这只票现在的动量相对它自己最近的水平如何"这类量。
  新增的是**水平量**（ROE、市值暴露、12 个月均量），做时序滚动 Z-score 会把
  季度才变一次的基本面压成恒等的 0，等于白加。所以用**截面** median/IQR
  标准化：减当日截面中位数、除以当日截面 IQR、裁剪 ±5。

时间范围被新数据卡在 2019-01-02 起（三个源都是 1838~1843 天），
所以训练集起点从 2017 推到 2019，损失两年样本。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    "trading_descriptors": None,       # None = 用掉除 stock_id 外全部列
    "stock_ttm": ["net_profit_parent_comp_ttm", "net_cash_flows_oper_act_ttm",
                  "roe_ttm", "grossprofitmargin_ttm", "ocftoor_ttm",
                  "debttoassets_mrq"],   # ann_date 是公告日，不是数值特征
    "barra_factors": ["size", "beta", "momentum", "volatility", "nlsize", "value",
                      "liquidity", "earnings_yield", "growth", "leverage"],
}


def cs_standardize(a: np.ndarray, valid: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """逐日截面 median/IQR 标准化，就地返回新数组。无效位置置 0。"""
    out = np.zeros_like(a, dtype=np.float32)
    T = a.shape[0]
    for t in range(T):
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
        idx = np.flatnonzero(v)
        out[t, idx] = z.astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("data/prime_panel.npz"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/prime_panel_ext.npz"))
    ap.add_argument("--from-date", default="2019-01-02")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="某列在某日的非空覆盖率低于此值则该日该列全部置 0")
    args = ap.parse_args()

    meta = json.loads(args.panel.with_suffix(".meta.json").read_text())
    z = np.load(args.panel, allow_pickle=True)
    days_all = z["days"].astype(str)
    sids_all = z["stock_ids"].astype(str)
    keep_t = np.flatnonzero(days_all >= args.from_date)
    days = days_all[keep_t]
    valid = z["valid"][keep_t]
    fwd = z["fwd_ret"][keep_t]

    # 只保留在这段时间里至少可交易过一次的股票，控内存
    keep_n = np.flatnonzero(valid.any(0))
    valid = valid[:, keep_n]
    fwd = fwd[:, keep_n]
    sids = sids_all[keep_n]
    base = z["features"][keep_t][:, keep_n]        # [T,N,35]
    T, N, F0 = base.shape
    pos = {s: i for i, s in enumerate(sids)}
    print(f"基础面板 {days[0]}..{days[-1]}  T={T} N={N} F={F0}  "
          f"日均可用 {valid.sum(1).mean():.0f} 只", flush=True)

    blocks, names, groups = [base], list(meta["feature_names"]), dict(meta["feature_groups"])
    GROUP_CYCLE = ("bull", "bear", "fric")

    for src, cols in SOURCES.items():
        d0 = args.data_dir / src
        files = {p.stem: p for p in d0.glob("*.parquet")}
        probe = pd.read_parquet(next(iter(files.values())))
        use = cols or [c for c in probe.columns if c != "stock_id"]
        use = [c for c in use if c in probe.columns]
        print(f"\n[{src}] {len(files)} 天  取 {len(use)} 列", flush=True)

        arr = np.full((T, N, len(use)), np.nan, dtype=np.float32)
        miss = 0
        for ti, d in enumerate(days):
            p = files.get(d)
            if p is None:
                miss += 1
                continue
            df = pd.read_parquet(p, columns=["stock_id"] + use)
            idx = df["stock_id"].astype(str).map(pos)
            ok = idx.notna()
            if not ok.any():
                continue
            r = idx[ok].to_numpy(dtype=np.int64)
            arr[ti, r, :] = df.loc[ok, use].to_numpy(dtype=np.float32)
            if (ti + 1) % 500 == 0:
                print(f"  {ti+1}/{T}", flush=True)
        if miss:
            print(f"  [注意] {miss}/{T} 天无文件（这些天该块全部为 0）")

        # 覆盖率检查 + 逐列截面标准化
        std = np.zeros_like(arr)
        for j, c in enumerate(use):
            cov = (np.isfinite(arr[:, :, j]) & valid).sum(1) / np.maximum(valid.sum(1), 1)
            bad = cov < args.min_coverage
            std[:, :, j] = cs_standardize(arr[:, :, j], valid & ~bad[:, None])
            print(f"    {c:32s} 日均覆盖 {cov.mean():.1%}"
                  f"{'   [低覆盖日 %d 天已置0]' % bad.sum() if bad.any() else ''}")
        del arr
        blocks.append(std)
        for j, c in enumerate(use):
            nm = f"{src[:4]}_{c}"
            names.append(nm)
            # all_features=True 时分组不影响模型，这里按轮转保证三组大小均衡
            groups[nm] = GROUP_CYCLE[(len(names) - 1) % 3]

    feats = np.concatenate(blocks, axis=2)
    del blocks
    print(f"\n合并后 {feats.shape}  ({feats.nbytes/1e9:.2f} GB)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, features=feats, valid=valid, fwd_ret=fwd,
             days=np.array(days), stock_ids=np.array(sids))
    meta2 = dict(meta)
    meta2.update(T=T, N=N, F=feats.shape[2], feature_names=names,
                 feature_groups=groups, **{"from": days[0], "to": days[-1]},
                 avg_universe=float(valid.sum(1).mean()),
                 source_panel=str(args.panel),
                 extra_sources={k: (v or "all") for k, v in SOURCES.items()},
                 normalization=(f"{meta.get('zscore_window',20)} 日滚动 Z-score（原 {F0} 个量价特征，论文 4.1）"
                                f" + 逐日截面 median/IQR 标准化（新增 {feats.shape[2]-F0} 个水平量）"))
    args.out.with_suffix(".meta.json").write_text(
        json.dumps(meta2, indent=1, ensure_ascii=False))
    print(f"wrote {args.out}  F={feats.shape[2]}  "
          f"（原 {F0} + 新增 {feats.shape[2]-F0}）")


if __name__ == "__main__":
    main()

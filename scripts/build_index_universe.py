#!/usr/bin/env python
"""按市值排名构造三大宽基指数的代理成分股掩码 [T,N] bool。

    python scripts/build_index_universe.py

真实成分股本机取不到（iFinD 成分接口 -4001，WDS 缺 oracledb），
用 Barra size（对数流通市值）的每日排名代理，构造逻辑与三个指数一致：

    沪深300   市值排名 1   ~ 300
    中证500   市值排名 301 ~ 800      （沪深300 之外的下一个 500）
    中证1000  市值排名 801 ~ 1800     （中证800 之外的下一个 1000）

与真实指数的差异（用的时候要记住）：
  - 没有流动性筛选（真实指数按日均成交额剔尾）
  - 没有行业均衡与调样缓冲（真实指数季度调样、有缓冲带，成分更稳定）
  - 没有剔除 ST/停牌以外的特殊处理
所以这是"市值层级"而不是"指数成分"，回测结论适用于层级，不能直接当指增业绩。

掩码存成单独的 npz（T×N bool 约 10 MB），训练时与 panel.valid 取交集，
不必复制 4 GB 的面板。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = {
    "hs300": (0, 300),
    "zz500": (300, 800),
    "zz1000": (800, 1800),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("data/prime_panel_ext16.npz"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--outdir", type=Path, default=Path("data/universe16"))
    args = ap.parse_args()

    z = np.load(args.panel, allow_pickle=True)
    valid, days = z["valid"], z["days"].astype(str)
    sids = z["stock_ids"].astype(str)
    pos = {s: i for i, s in enumerate(sids)}
    T, N = valid.shape
    masks = {k: np.zeros((T, N), dtype=bool) for k in BANDS}
    miss = 0

    for t in range(T):
        v = valid[t]
        if v.sum() < 500:
            continue
        p = args.data_dir / "barra_factors" / f"{days[t]}.parquet"
        if not p.exists():
            miss += 1
            continue
        bf = pd.read_parquet(p, columns=["stock_id", "size"]).dropna(subset=["size"])
        bf = bf.set_index("stock_id")
        ids = sids[v]
        ok = np.array([s in bf.index for s in ids])
        if ok.sum() < 500:
            continue
        sel = ids[ok]
        gi = np.array([pos[s] for s in sel])
        order = gi[np.argsort(-bf.loc[sel, "size"].to_numpy(dtype=np.float64))]
        for k, (lo, hi) in BANDS.items():
            masks[k][t, order[lo:hi]] = True
        if (t + 1) % 400 == 0:
            print(f"  {t+1}/{T}", flush=True)
    if miss:
        print(f"[注意] {miss} 天缺 barra_factors，该日三个域均为空")

    args.outdir.mkdir(parents=True, exist_ok=True)
    for k, (lo, hi) in BANDS.items():
        m = masks[k]
        cnt = m.sum(1)
        ok = cnt > 0
        out = args.outdir / f"{k}.npz"
        np.savez_compressed(out, mask=m, days=z["days"], stock_ids=z["stock_ids"])
        (args.outdir / f"{k}.meta.json").write_text(json.dumps(dict(
            band=[lo, hi], source_panel=str(args.panel),
            n_days_covered=int(ok.sum()), avg_size=float(cnt[ok].mean()),
            note="Barra size 排名代理，非真实成分股"), indent=1, ensure_ascii=False))
        print(f"{k:8s} 排名 {lo+1:>4}~{hi:<4}  覆盖 {int(ok.sum())} 天  "
              f"日均 {cnt[ok].mean():.0f} 只  -> {out}")


if __name__ == "__main__":
    main()

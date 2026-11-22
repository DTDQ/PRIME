#!/usr/bin/env python
"""PRIME 复现：训练 + Risk Guardian + 回测。

    python scripts/run_prime.py                       # 全模型，Top-50
    python scripts/run_prime.py --ablate PRIME "w/o gua" "w/o mod"
    python scripts/run_prime.py --ablate PRIME heat_level   # 验证式(15)是否恒等
    python scripts/run_prime.py --seeds 0 1 2

输出论文 Table 1 的口径：ARR / AVol / MDD / SR / CR / IC，外加逐日诊断。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prime.config import ABLATIONS, make_config          # noqa: E402
from prime.data import load_panel                        # noqa: E402
from prime.guardian import RiskGuardian                  # noqa: E402
from prime.metrics import backtest, ic_significance      # noqa: E402
from prime.train import predict_scores, train            # noqa: E402


def run_one(panel, cfg, name, seed, args):
    print(f"\n########## {name}  seed={seed} ##########", flush=True)
    res = train(panel, cfg, verbose=True)
    model, (tr, va, te) = res["model"], res["splits"]

    print("  方向x重要性（式 5 学到的每个特征的符号与权重）:", flush=True)
    print(model.readout(8), flush=True)

    need = np.concatenate([tr, va, te]) if cfg.guardian.enabled else te
    scores = predict_scores(model, panel, need, cfg)

    raw = backtest(scores, panel.fwd_ret, panel.valid, panel.days, te,
                   k=args.topk, horizon=panel.horizon, friction=args.friction)
    print(f"  [无 Guardian] {raw}", flush=True)

    gua = grep = None
    guarded = None
    if cfg.guardian.enabled:
        gua = RiskGuardian(cfg.guardian)
        grep = gua.fit(panel.features, scores, panel.fwd_ret, panel.valid,
                       tr, va, forbidden_idx=te)
        print(f"  {grep}", flush=True)
        sel = lambda t, v: gua.select(panel.features[t], scores[t], v, args.topk)  # noqa: E731
        guarded = backtest(scores, panel.fwd_ret, panel.valid, panel.days, te,
                           k=args.topk, horizon=panel.horizon,
                           friction=args.friction, selector=sel)
        print(f"  [有 Guardian] {guarded}", flush=True)

    sig = ic_significance(raw.period_ic, overlap_periods=1)
    if "t_newey_west" in sig:
        print(f"  IC 显著性: t={sig['t_naive']:+.2f}  (n={sig['n']} 个不重叠持有期)",
              flush=True)

    # 宏观调制系数：论文说 alpha 在牛市升、beta 降
    m = torch.from_numpy(panel.macro[te]).float().to(cfg.train.device)
    a, b, g = model.macro_coefficients(m)
    print(f"  宏观调制  alpha={a.mean():.3f}±{a.std():.3f}  "
          f"beta={b.mean():.3f}±{b.std():.3f}  gamma={g.mean():.3f}±{g.std():.3f}",
          flush=True)

    ck = Path("results/ckpt"); ck.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg.to_dict()},
               ck / f"prime_{name.replace('/', '').replace(' ', '_')}_seed{seed}.pt")

    best = res["history"][res["best_epoch"]] if res["history"] else {}
    return {
        "ablation": name, "seed": seed, "n_params": model.n_params(),
        "best_epoch": res["best_epoch"], "best_val": res["best_val"],
        "raw": {k: v for k, v in raw.__dict__.items() if k != "equity"},
        "guarded": ({k: v for k, v in guarded.__dict__.items() if k != "equity"}
                    if guarded else None),
        "guardian": grep.__dict__ if grep else None,
        "ic_significance": sig,
        "fric_share": best.get("fric_share"), "var_alpha": best.get("var_alpha"),
        "macro_coef": {"alpha_mean": float(a.mean()), "alpha_std": float(a.std()),
                       "beta_mean": float(b.mean()), "beta_std": float(b.std()),
                       "gamma_mean": float(g.mean()), "gamma_std": float(g.std())},
        "test_dates": raw.dates,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("data/prime_panel.npz"))
    ap.add_argument("--macro", type=Path, default=Path("data/macro.parquet"))
    ap.add_argument("--ablate", nargs="+", default=["PRIME"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-days", type=int, default=8)
    ap.add_argument("--friction", type=float, default=0.003, help="论文 4.1 的 0.3%%")
    ap.add_argument("--macro-months", type=int, default=3)
    ap.add_argument("--monitor", default="topk_excess", choices=["topk_excess", "ic", "sharpe"])
    ap.add_argument("--out", type=Path, default=Path("results/prime_repro.json"))
    args = ap.parse_args()

    bad = [a for a in args.ablate if a not in ABLATIONS]
    if bad:
        raise SystemExit(f"未知消融 {bad}，可选 {list(ABLATIONS)}")

    panel = load_panel(args.panel, args.macro, args.macro_months)
    meta = json.loads(args.panel.with_suffix(".meta.json").read_text())
    usable = panel.usable_days()
    print(f"面板 T={panel.n_days} N={panel.features.shape[1]} F={panel.features.shape[2]} "
          f"Dm={panel.macro.shape[1]}  {panel.days[0]}..{panel.days[-1]}\n"
          f"可用天 {len(usable)}  日均 {panel.valid.sum(1)[usable].mean():.0f} 只  "
          f"tau={panel.horizon}  label={meta['label']}\n"
          f"分组 " + "  ".join(f"{g}={len(i)}" for g, i in panel.group_idx.items()),
          flush=True)

    rows = []
    for name in args.ablate:
        for seed in args.seeds:
            cfg = make_config(max_epochs=args.epochs, batch_days=args.batch_days,
                              topk=args.topk, seed=seed, horizon=panel.horizon,
                              monitor=args.monitor, **ABLATIONS[name])
            rows.append(run_one(panel, cfg, name, seed, args))

    print("\n" + "=" * 118)
    print(f"{'变体':14s}{'params':>9s}{'ARR':>9s}{'AVol':>7s}{'MDD':>9s}{'SR':>8s}"
          f"{'CR':>8s}{'IC':>9s}{'超额/期':>10s}{'换手':>7s}{'Guard.ARR':>11s}")
    print("-" * 118)
    for name in args.ablate:
        sub = [r for r in rows if r["ablation"] == name]
        g = lambda p, k: float(np.nanmean([r[p][k] for r in sub if r[p]]))  # noqa: E731
        ga = g("guarded", "arr") if sub[0]["guarded"] else float("nan")
        print(f"{name:14s}{sub[0]['n_params']:>9,}{g('raw','arr'):>+9.2%}"
              f"{g('raw','avol'):>7.3f}{g('raw','mdd'):>+9.2%}{g('raw','sharpe'):>+8.3f}"
              f"{g('raw','calmar'):>+8.3f}{g('raw','ic'):>+9.4f}"
              f"{g('raw','excess'):>+10.3%}{g('raw','turnover'):>7.1%}"
              f"{(f'{ga:+.2%}' if np.isfinite(ga) else '-'):>11s}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                    "rows": rows}, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

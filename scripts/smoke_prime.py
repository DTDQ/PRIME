#!/usr/bin/env python
"""PRIME 复现的自检：形状 / mask / 论文各式的性质 / 梯度 / 穿越。

    python scripts/smoke_prime.py

重点验的不是"能跑"，是**论文里那几条约束是不是真的起作用** ——
式 (15) 在论文原始定义下就是恒等式，这一条必须被自检抓出来。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prime.config import ABLATIONS, make_config     # noqa: E402
from prime.features import FEATURE_SPEC, group_index, rolling_zscore   # noqa: E402
from prime.guardian import RiskGuardian, crash_labels   # noqa: E402
from prime.losses import PrimeLoss, pairwise_energy_loss  # noqa: E402
from prime.metrics import backtest                  # noqa: E402
from prime.model import build_model                 # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = [n for n, _, _ in FEATURE_SPEC]
GIDX = group_index()


def _batch(b=4, n=200, f=len(NAMES), dm=30):
    x = torch.randn(b, n, f, device=DEV)
    mask = torch.ones(b, n, dtype=torch.bool, device=DEV)
    for i in range(b):
        mask[i, n - (i + 1) * 10:] = False
    return x, mask, torch.randn(b, dm, device=DEV), torch.randn(b, n, device=DEV) * mask


def t1_shapes():
    print("\n=== 1. 形状 / mask / 各消融可构建 ===")
    for name, ab in ABLATIONS.items():
        cfg = make_config(**ab)
        m = build_model(cfg, NAMES, GIDX).to(DEV)
        x, mask, macro, _ = _batch()
        s = m(x, mask, macro)
        assert s.shape == mask.shape and torch.isfinite(s).all()
        assert (s[~mask] == 0).all(), "padding 没清零"
        print(f"  {name:12s} ok  params={m.n_params():>7,}  组={m.active}")


def t2_bounded_energy():
    """式 (8): 能量必须落在 (0,1)，实际集中在 (0.1,0.9)。"""
    print("\n=== 2. 式(8) 有界能量 ===")
    cfg = make_config()
    m = build_model(cfg, NAMES, GIDX).to(DEV)
    m.train()
    for _ in range(20):
        x, mask, macro, _ = _batch()
        out = m(x, mask, macro, return_aux=True)
    e = torch.cat([v[mask] for v in out.aux["energies"].values()])
    inside = ((e > 0.1) & (e < 0.9)).float().mean()
    print(f"  能量范围 [{e.min():.3f}, {e.max():.3f}]  落在(0.1,0.9)的比例 {inside:.1%}")
    assert (e > 0).all() and (e < 1).all(), "式(8) 没把能量压进 (0,1)"


def t3_heat_identity():
    """式(15) 在论文原始定义（heat_mode='level'）下是不是恒等式。"""
    print("\n=== 3. 式(15) 摩擦占比约束是否真的起作用 ===")
    for mode in ("level", "dispersion"):
        cfg = make_config(heat_mode=mode)
        m = build_model(cfg, NAMES, GIDX).to(DEV)
        crit = PrimeLoss(cfg).to(DEV)
        m.train()
        shares = []
        for _ in range(30):
            x, mask, macro, y = _batch()
            out = m(x, mask, macro, return_aux=True)
            r = crit(out.scores.float(), y, mask, out.aux)
            shares.append(float(r["fric_share"]))
        s = np.array(shares)
        print(f"  heat_mode={mode:11s} fric_share 均值={s.mean():.4f} "
              f"标准差={s.std():.5f} 极差={np.ptp(s):.5f}")
        if mode == "level":
            assert s.std() < 1e-3, "预期 level 模式下占比恒为 1/3"
            print("    -> 恒等于 1/3，论文原式下这条约束**不起作用**（已确认）")
        else:
            assert s.std() > 1e-4, "dispersion 模式下占比应当随训练变化"
            print("    -> 会随训练变化，约束有效")


def t4_pairwise():
    """式(24): 完美排序的 loss 必须低于随机、随机低于反向。"""
    print("\n=== 4. 式(24) pairwise loss 方向性 ===")
    b, n = 4, 300
    mask = torch.ones(b, n, dtype=torch.bool, device=DEV)
    mask[:, 250:] = False
    y = torch.randn(b, n, device=DEV) * mask
    lp = pairwise_energy_loss(y.clone(), y, mask, 4000).item()
    lu = pairwise_energy_loss(torch.randn(b, n, device=DEV), y, mask, 4000).item()
    lr = pairwise_energy_loss(-y.clone(), y, mask, 4000).item()
    print(f"  perfect={lp:.4f}  random={lu:.4f}  reverse={lr:.4f}")
    assert lp < lu < lr, "pairwise loss 方向错了"


def t5_grad():
    print("\n=== 5. 梯度回传 ===")
    for name, ab in ABLATIONS.items():
        cfg = make_config(**ab)
        m = build_model(cfg, NAMES, GIDX).to(DEV)
        crit = PrimeLoss(cfg).to(DEV)
        x, mask, macro, y = _batch()
        out = m(x, mask, macro, return_aux=True)
        r = crit(out.scores.float(), y, mask, out.aux)
        r["loss"].backward()
        named = [(k, p) for k, p in m.named_parameters() if p.requires_grad]
        ng = [k for k, p in named if p.grad is None]
        bad = [k for k, p in named if p.grad is not None and not torch.isfinite(p.grad).all()]
        gn = torch.norm(torch.stack([p.grad.norm() for _, p in named if p.grad is not None]))
        print(f"  {name:12s} loss={float(r['loss']):.4f} |g|={gn:.3f} "
              f"no_grad={len(ng)} nonfinite={len(bad)}")
        assert not bad, f"{name} 梯度出现 NaN/Inf"


def t6_zscore_causal():
    """20 日滚动 z-score 只能用历史 —— 改未来不能影响过去。"""
    print("\n=== 6. 滚动 z-score 无穿越 ===")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 10, 3)).astype(np.float32)
    a = rolling_zscore(x, 20)
    x2 = x.copy(); x2[80:] += 100.0
    b = rolling_zscore(x2, 20)
    d = np.abs(a[:80] - b[:80]).max()
    print(f"  篡改 t>=80 之后，t<80 的输出 max|Δ| = {d:.2e}")
    assert d == 0.0, "滚动 z-score 用到了未来数据"


def t7_guardian_leak():
    print("\n=== 7. Guardian 穿越检查 + 有效性 ===")
    rng = np.random.default_rng(0)
    T, N, F = 400, 300, len(NAMES)
    feats = rng.normal(size=(T, N, F)).astype(np.float32)
    valid = rng.random((T, N)) > 0.1
    scores = rng.normal(size=(T, N)).astype(np.float32)
    # 人为埋一个"高分且 feats[...,0] 大 -> 崩盘"的规律
    fwd = (0.3 * scores - 1.2 * (feats[:, :, 0] > 1.0) * (scores > 0.5)
           + rng.normal(size=(T, N)) * 0.5).astype(np.float32)
    cfg = make_config()
    tr, va, te = np.arange(0, 250), np.arange(260, 320), np.arange(330, 400)

    g = RiskGuardian(cfg.guardian)
    print(f"  {g.fit(feats, scores, fwd, valid, tr, va, forbidden_idx=te)}")
    base = backtest(scores, fwd, valid, [str(i) for i in range(T)], te, k=20, horizon=10)
    sel = lambda t, v: g.select(feats[t], scores[t], v, 20)   # noqa: E731
    gua = backtest(scores, fwd, valid, [str(i) for i in range(T)], te, k=20,
                   horizon=10, selector=sel)
    print(f"  Top-20 每期收益  无 Guardian={np.mean(base.period_ret):+.4f}  "
          f"有 Guardian={np.mean(gua.period_ret):+.4f}")
    try:
        g.fit(feats, scores, fwd, valid, np.arange(0, 340), va, forbidden_idx=te)
        raise AssertionError("穿越检查没触发")
    except ValueError as e:
        print(f"  穿越检查 ok: {e}")


if __name__ == "__main__":
    print(f"device = {DEV}  F={len(NAMES)}  分组 " +
          "  ".join(f"{g}={len(i)}" for g, i in GIDX.items()))
    t1_shapes(); t2_bounded_energy(); t3_heat_identity(); t4_pairwise()
    t5_grad(); t6_zscore_causal(); t7_guardian_leak()
    print("\n全部通过。")

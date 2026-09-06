"""论文 Table 1 的指标：ARR / AVol / MDD / SR / CR / IR + IC。

论文 4.1: `The backtesting incorporates a realistic market friction of 0.3%
covering commission, slippage, and stamp tax.`

关键实现决定：论文的组合是 Top-K 多头。tau 日持有期 + 每日调仓会导致仓位重叠，
这里按**分段持有**回测（每 tau 天换一次仓），避免重叠头寸把收益重复计算 ——
这是论文没说清楚、但会显著影响 ARR 的地方。逐日调仓的版本用 overlap=True。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    arr: float          # 年化收益率
    avol: float         # 年化波动
    mdd: float          # 最大回撤（负数）
    sharpe: float       # ARR / AVol
    calmar: float       # ARR / |MDD|
    ic: float           # 逐期截面 RankIC 均值
    icir: float
    ic_win: float
    excess: float       # 相对全池等权的超额（每期）
    turnover: float
    n_periods: int
    equity: list[float] = field(default_factory=list)
    period_ret: list[float] = field(default_factory=list)
    period_ic: list[float] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (f"ARR={self.arr:+.2%} AVol={self.avol:.3f} MDD={self.mdd:+.2%} "
                f"SR={self.sharpe:+.3f} CR={self.calmar:+.3f} IC={self.ic:+.4f} "
                f"ICIR={self.icir:+.2f} 超额={self.excess:+.3%}/期 换手={self.turnover:.1%} "
                f"n={self.n_periods}")


def _rank(a: np.ndarray) -> np.ndarray:
    o = a.argsort()
    r = np.empty_like(o, dtype=np.float64)
    r[o] = np.arange(len(a))
    return r


def rank_ic(scores: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(scores) & np.isfinite(y)
    if ok.sum() < 20 or np.std(scores[ok]) == 0:
        return np.nan
    return float(np.corrcoef(_rank(scores[ok]), _rank(y[ok]))[0, 1])


def backtest(scores: np.ndarray, fwd_ret: np.ndarray, valid: np.ndarray,
             days: list[str], test_idx: np.ndarray, k: int = 50,
             horizon: int = 10, friction: float = 0.003,
             selector=None, overlap: bool = False) -> BacktestResult:
    """scores/fwd_ret/valid: [T,N]；test_idx: 测试段的日期下标。

    selector(t, valid_t) -> 全局股票下标（给 Risk Guardian 用）；None 则纯 Top-K。
    """
    step = 1 if overlap else horizon
    picks, rets, ics, dates, turns = [], [], [], [], []
    prev = None

    for t in test_idx[::step]:
        v = valid[t]
        if v.sum() < max(k, 100):
            continue
        idx = np.flatnonzero(v)
        sel = (idx[np.argsort(-scores[t, v])[:k]] if selector is None
               else selector(t, v))
        if len(sel) == 0:
            continue
        r_sel = float(np.nanmean(fwd_ret[t, sel]))
        r_all = float(np.nanmean(fwd_ret[t, v]))

        cur = set(sel.tolist())
        to = 1.0 if prev is None else 1.0 - len(cur & prev) / max(len(cur), 1)
        turns.append(to)
        # 双边成本：换手部分才付费
        rets.append(r_sel - friction * to)
        picks.append(r_all)
        ics.append(rank_ic(scores[t, v], fwd_ret[t, v]))
        dates.append(days[t])
        prev = cur

    if not rets:
        return BacktestResult(*([np.nan] * 10), 0)

    r = np.asarray(rets)
    eq = np.cumprod(1.0 + r)
    n_per_year = TRADING_DAYS / step
    years = len(r) / n_per_year
    arr = float(eq[-1] ** (1 / years) - 1) if years > 0 and eq[-1] > 0 else float("nan")
    avol = float(r.std() * np.sqrt(n_per_year))
    peak = np.maximum.accumulate(eq)
    mdd = float((eq / peak - 1).min())
    ics_a = np.asarray(ics, dtype=float)
    ics_a = ics_a[np.isfinite(ics_a)]

    return BacktestResult(
        arr=arr, avol=avol, mdd=mdd,
        sharpe=float(arr / avol) if avol > 0 else float("nan"),
        calmar=float(arr / abs(mdd)) if mdd < 0 else float("nan"),
        ic=float(ics_a.mean()) if ics_a.size else float("nan"),
        icir=float(ics_a.mean() / ics_a.std()) if ics_a.size and ics_a.std() > 0 else float("nan"),
        ic_win=float((ics_a > 0).mean()) if ics_a.size else float("nan"),
        excess=float(np.mean(np.asarray(rets) + friction * np.asarray(turns)
                             - np.asarray(picks))),
        turnover=float(np.mean(turns)), n_periods=len(r),
        equity=eq.tolist(), period_ret=r.tolist(),
        period_ic=ics_a.tolist(), dates=dates,
    )


def ic_significance(per_period_ic: list[float], overlap_periods: int = 1) -> dict:
    """重叠标签下的 IC 显著性。分段持有时 overlap_periods=1（不重叠），
    逐日调仓时 = horizon。"""
    ic = np.asarray(per_period_ic, dtype=float)
    ic = ic[np.isfinite(ic)]
    n = len(ic)
    if n < 4:
        return {"n": n}
    mu, sd = ic.mean(), ic.std(ddof=1)
    t_naive = mu / (sd / np.sqrt(n)) if sd > 0 else np.nan
    if overlap_periods <= 1 or n < overlap_periods + 2:
        return {"n": n, "mean": float(mu), "t_naive": float(t_naive),
                "t_newey_west": float(t_naive), "inflation": 1.0, "effective_n": float(n)}
    L = overlap_periods
    ac = [float(np.corrcoef(ic[:-k], ic[k:])[0, 1]) for k in range(1, L + 1)]
    var = sd ** 2 * (1 + 2 * sum((1 - k / L) * ac[k - 1] for k in range(1, L)))
    t_nw = mu / np.sqrt(var / n)
    return {"n": n, "mean": float(mu), "t_naive": float(t_naive),
            "t_newey_west": float(t_nw), "inflation": float(t_naive / t_nw),
            "effective_n": float(n / (t_naive / t_nw) ** 2), "autocorr_lag1": ac[0]}

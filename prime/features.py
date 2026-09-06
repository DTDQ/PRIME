"""从 OHLCV 构造 bull / bear / fric 三组特征（PRIME 论文 3.2 + 4.1）。

论文只说了两件事：
  4.1  `We use daily Open, High, Low, Close, and Volume as stock-specific inputs.
        ... we use a 20-day rolling Z-score normalization on these features.`
  3.2  `x^bull captures bullish momentum features such as momentum and capital
        inflow. x^bear represents bearish resistance features including resistance
        pressure and locked-in shares. x^fric denotes friction indicators like
        volatility and turnover rate.`

**论文没有列出具体特征清单**，所以下面这张表是按它给的语义（动量/资金流入、
阻力/套牢、波动/换手）从 OHLCV 推出来的，属于复现时必须自己补的空缺。
每个特征都标了它对应论文里的哪个词。

两点实现上的要害：
1. 论文用 **20 日滚动 Z-score**（时序方向），不是截面标准化。这和 A 股常规做法
   不同，但既然是复现就照它的来。滚动 Z-score 天然只用历史，无穿越。
2. 论文的输入是**每股每日一个扁平向量**（式 3: x = [x^bull; x^bear; x^fric]），
   没有 [L, F] 序列维。历史信息全部通过多窗口特征进入。
"""

from __future__ import annotations

import numpy as np

# (名字, 组, 论文里的对应说法)
FEATURE_SPEC: list[tuple[str, str, str]] = [
    # ---- bull: momentum and capital inflow ----
    ("ret_1d",            "bull", "momentum"),
    ("ret_5d",            "bull", "momentum"),
    ("ret_20d",           "bull", "momentum"),
    ("ret_60d",           "bull", "momentum"),
    ("ret_120d",          "bull", "momentum"),
    ("close_over_ma20",   "bull", "momentum"),
    ("close_over_ma60",   "bull", "momentum"),
    ("intraday_ret",      "bull", "momentum"),
    ("overnight_ret",     "bull", "momentum"),
    ("amt_growth_5d",     "bull", "capital inflow"),
    ("amt_growth_20d",    "bull", "capital inflow"),
    ("vol_price_corr20",  "bull", "capital inflow"),
    ("up_vol_share20",    "bull", "capital inflow"),
    # ---- bear: resistance pressure and locked-in shares ----
    ("dist_to_high20",    "bear", "resistance pressure"),
    ("dist_to_high60",    "bear", "resistance pressure"),
    ("dist_to_high250",   "bear", "resistance pressure"),
    ("close_position20",  "bear", "resistance pressure"),
    ("close_position60",  "bear", "resistance pressure"),
    ("drawdown60",        "bear", "resistance pressure"),
    ("overhead_supply20", "bear", "locked-in shares"),
    ("overhead_supply60", "bear", "locked-in shares"),
    ("rev_1d",            "bear", "resistance pressure"),
    ("rev_5d",            "bear", "resistance pressure"),
    ("down_vol_share20",  "bear", "locked-in shares"),
    # ---- fric: volatility and turnover rate ----
    ("vol_20d",           "fric", "volatility"),
    ("vol_60d",           "fric", "volatility"),
    ("amplitude_1d",      "fric", "volatility"),
    ("amplitude_20d",     "fric", "volatility"),
    ("gap_abs",           "fric", "volatility"),
    ("turn_1d",           "fric", "turnover rate"),
    ("turn_20d",          "fric", "turnover rate"),
    ("turn_std20",        "fric", "turnover rate"),
    ("illiq20",           "fric", "friction"),
    ("vol_ratio_5_60",    "fric", "friction"),
    ("close_to_vwap",     "fric", "friction"),
]

FEATURE_NAMES = [n for n, _, _ in FEATURE_SPEC]
GROUPS = ("bull", "bear", "fric")


def group_index() -> dict[str, list[int]]:
    return {g: [i for i, (_, gg, _) in enumerate(FEATURE_SPEC) if gg == g] for g in GROUPS}


# ---------------------------------------------------------------------------
# 全部算子都在 [T, N] 上按时间轴做，NaN 安全，只用历史（不含未来）
# ---------------------------------------------------------------------------
def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k == 0:
        out[:] = a
    return out


# 滚动窗口按股票分块算：sliding_window_view 是视图，但 nanmean/nanmax 会物化成
# [T, chunk, w] 的副本。T=1843, N=5760, w=250 时整体一次算需要 ~21GB，直接把
# 31GB 的机器打爆（实测 RSS 29.5GB 后卡死）。分块把峰值压到 1GB 以内。
_CHUNK = 256


def _roll(a: np.ndarray, w: int, fn) -> np.ndarray:
    """沿时间轴滚动，按股票分块以限制峰值内存。"""
    T, N = a.shape
    out = np.full_like(a, np.nan)
    if T < w:
        return out
    for s in range(0, N, _CHUNK):
        e = min(s + _CHUNK, N)
        sw = np.lib.stride_tricks.sliding_window_view(a[:, s:e], w, axis=0)
        out[w - 1:, s:e] = fn(sw, axis=-1)
    return out


def _rmean(a, w): return _roll(a, w, np.nanmean)
def _rstd(a, w):  return _roll(a, w, np.nanstd)
def _rmax(a, w):  return _roll(a, w, np.nanmax)
def _rmin(a, w):  return _roll(a, w, np.nanmin)
def _rsum(a, w):  return _roll(a, w, np.nansum)


def _logret(close: np.ndarray, k: int) -> np.ndarray:
    lc = np.log(np.where(close > 0, close, np.nan))
    return lc - _shift(lc, k)


def build_features(adj_close, adj_open, adj_high, adj_low, adj_vwap,
                   volume, amount, float_shares) -> np.ndarray:
    """全部输入 [T, N]，返回 [T, N, F]（顺序同 FEATURE_NAMES）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return _build(adj_close, adj_open, adj_high, adj_low, adj_vwap,
                      volume, amount, float_shares)


def _build(c, o, h, low, vwap, volume, amount, fshare):
    f = {}
    lc = np.log(np.where(c > 0, c, np.nan))
    r1 = lc - _shift(lc, 1)

    # ---- bull ----
    f["ret_1d"] = r1
    f["ret_5d"] = _logret(c, 5)
    f["ret_20d"] = _logret(c, 20)
    f["ret_60d"] = _logret(c, 60)
    f["ret_120d"] = _logret(c, 120)
    f["close_over_ma20"] = c / _rmean(c, 20) - 1.0
    f["close_over_ma60"] = c / _rmean(c, 60) - 1.0
    f["intraday_ret"] = c / np.where(o > 0, o, np.nan) - 1.0
    f["overnight_ret"] = o / _shift(c, 1) - 1.0
    la = np.log(np.where(amount > 0, amount, np.nan))
    f["amt_growth_5d"] = _rmean(la, 5) - _rmean(la, 20)
    f["amt_growth_20d"] = _rmean(la, 20) - _rmean(la, 60)
    # 量价相关：资金是在推价还是在出货
    lv = np.log(np.where(volume > 0, volume, np.nan))
    dv = lv - _shift(lv, 1)
    f["vol_price_corr20"] = _rolling_corr(r1, dv, 20)
    up = np.where(r1 > 0, volume, 0.0)
    f["up_vol_share20"] = _rsum(up, 20) / (_rsum(volume, 20) + 1e-12)

    # ---- bear ----
    for w in (20, 60, 250):
        f[f"dist_to_high{w}"] = c / _rmax(h, w) - 1.0
    for w in (20, 60):
        hi, lo = _rmax(h, w), _rmin(low, w)
        f[f"close_position{w}"] = (c - lo) / (hi - lo + 1e-12)
    f["drawdown60"] = c / _rmax(c, 60) - 1.0
    # 套牢盘代理：过去 w 天里成交均价高于现价的成交额占比
    for w in (20, 60):
        f[f"overhead_supply{w}"] = _overhead(c, vwap, amount, w)
    f["rev_1d"] = -r1
    f["rev_5d"] = -_logret(c, 5)
    dn = np.where(r1 < 0, volume, 0.0)
    f["down_vol_share20"] = _rsum(dn, 20) / (_rsum(volume, 20) + 1e-12)

    # ---- fric ----
    f["vol_20d"] = _rstd(r1, 20)
    f["vol_60d"] = _rstd(r1, 60)
    amp = (h - low) / (_shift(c, 1) + 1e-12)
    f["amplitude_1d"] = amp
    f["amplitude_20d"] = _rmean(amp, 20)
    f["gap_abs"] = np.abs(o / _shift(c, 1) - 1.0)
    turn = volume / np.where(fshare > 0, fshare, np.nan)
    f["turn_1d"] = turn
    f["turn_20d"] = _rmean(turn, 20)
    f["turn_std20"] = _rstd(turn, 20)
    f["illiq20"] = _rmean(np.abs(r1) / (amount + 1e-12), 20) * 1e9
    f["vol_ratio_5_60"] = _rmean(volume, 5) / (_rmean(volume, 60) + 1e-12)
    f["close_to_vwap"] = c / np.where(vwap > 0, vwap, np.nan) - 1.0

    missing = [n for n in FEATURE_NAMES if n not in f]
    if missing:
        raise RuntimeError(f"FEATURE_SPEC 里有 {missing} 没算出来")
    return np.stack([f[n] for n in FEATURE_NAMES], axis=-1).astype(np.float32)


def _rolling_corr(a: np.ndarray, b: np.ndarray, w: int) -> np.ndarray:
    ma, mb = _rmean(a, w), _rmean(b, w)
    sa, sb = _rstd(a, w), _rstd(b, w)
    cov = _rmean(a * b, w) - ma * mb
    return cov / (sa * sb + 1e-12)


def _overhead(c, vwap, amount, w):
    """套牢盘代理：过去 w 天成交均价 > 当前价的那部分成交额占比。

    真正的套牢盘要用筹码分布，这里只能用日频 VWAP 近似 —— 论文说的
    "locked-in shares" 在只有 OHLCV 的前提下没有更好的做法。
    """
    T, N = c.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    if T < w:
        return out
    for s in range(0, N, _CHUNK):
        e = min(s + _CHUNK, N)
        vw = np.lib.stride_tricks.sliding_window_view(vwap[:, s:e], w, axis=0)
        am = np.lib.stride_tricks.sliding_window_view(amount[:, s:e], w, axis=0)
        cur = c[w - 1:, s:e][:, :, None]
        above = (vw > cur) * am
        out[w - 1:, s:e] = np.nansum(above, axis=-1) / (np.nansum(am, axis=-1) + 1e-12)
    return out


def rolling_zscore(x: np.ndarray, window: int = 20, clip: float = 5.0) -> np.ndarray:
    """论文 4.1 的 20 日滚动 Z-score（时序方向，逐股票逐特征）。

    只用 [t-window+1, t] 的历史，天然无穿越。窗口内标准差为 0 时置 0
    （常数序列没有信息，不是缺失）。

    用 cumsum 增量算滚动均值/方差，内存 O(T·N·F) 而不是 O(T·N·F·window)。
    [1843, 5760, 35] 的面板，window=20 的 sliding view 物化后是 29GB。
    """
    T = x.shape[0]
    out = np.zeros_like(x, dtype=np.float32)
    if T < window:
        return out

    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0).astype(np.float64)
    cnt = ok.astype(np.float64)

    def _win_sum(a):
        """[t-w+1, t] 的窗口和，前 w-1 行无效。"""
        cs = np.cumsum(a, axis=0)
        s = cs[window - 1:].copy()
        s[1:] -= cs[: -window]
        return s

    s1 = _win_sum(v)
    s2 = _win_sum(v * v)
    n = _win_sum(cnt)

    with np.errstate(invalid="ignore", divide="ignore"):
        mu = s1 / np.where(n > 0, n, np.nan)
        var = s2 / np.where(n > 0, n, np.nan) - mu * mu
        sd = np.sqrt(np.maximum(var, 0.0))
        z = (x[window - 1:] - mu) / np.where(sd > 1e-12, sd, np.nan)
    # 窗口内样本不足 2 个、或序列是常数 -> 没有信息，置 0（不是缺失）
    z = np.where(n >= 2, z, 0.0)
    out[window - 1:] = np.nan_to_num(np.clip(z, -clip, clip),
                                     nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out

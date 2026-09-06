"""股票池过滤与截面标准化，口径对齐 ../condition_diffusion。

参考实现（只读参考，不 import）：
  condition_diffusion/scripts/raw_snapshot.py         `_universe_stock_ids` / `robust_standardize`
  condition_diffusion/scripts/build_monthly_48d_features.py  `industry_labels` / INDUSTRY_COLS
  condition_diffusion/scripts/feature_config.py       特征命名与顺序

和 condition_diffusion 的一处**刻意不同**：不做 balanced panel。
`condition_diffusion/scripts/filter_balanced_panel.py` 只保留"每个交易日都在"的
股票，是为了给扩散模型喂固定形状的张量；对选股模型这会引入明显的幸存者偏差
（退市、长期停牌、期间上市的票全被剔掉），而且白扔掉大半个池子。本项目用
变长股票池 + mask（见 data.py 的 collate_days），所以按天取合格集合即可。
"""

from __future__ import annotations

import numpy as np

# 中信一级行业在 market.stock_status 里的 one-hot 列
INDUSTRY_COLS = [
    "zx_petro", "zx_coal", "zx_metals", "zx_power", "zx_steel",
    "zx_chemicals", "zx_construct_eng", "zx_construct_mat", "zx_light_man",
    "zx_machinery", "zx_electr_equip", "zx_defense", "zx_automobiles",
    "zx_retail", "zx_hotels_lei", "zx_household_dur", "zx_textile",
    "zx_medical", "zx_food_bev", "zx_agriculture", "zx_banks",
    "zx_non_bank_fin", "zx_real_estate", "zx_transportation",
    "zx_electronic_comp", "zx_communication", "zx_computers", "zx_media",
    "zx_compre", "zx_securites", "zx_insurance", "zx_diversified_fin",
]
N_INDUSTRIES = len(INDUSTRY_COLS)

UNIVERSE_FLAG = "winda"          # 万得全A 成分
_A_SHARE_PREFIXES = ("0", "3", "6")   # 剔除北交所(4/8开头)与B股


def eligible_mask(status, universe_flag: str = UNIVERSE_FLAG):
    """market.stock_status 的一天 -> bool Series，True = 当天进入股票池。

    口径同 raw_snapshot._universe_stock_ids：
      is_ST == 0 且 is_new_stock == 0 且 winda == 1 且 代码以 0/3/6 开头
    """
    ok = (
        status["is_ST"].fillna(1).eq(0)
        & status["is_new_stock"].fillna(1).eq(0)
        & status[universe_flag].fillna(0).eq(1)
        & status["stock_id"].astype(str).str[0].isin(_A_SHARE_PREFIXES)
    )
    return ok


def industry_labels(status):
    """stock_status -> 中信一级行业 id（0..31），没有行业归属的返回 -1。"""
    import pandas as pd

    cols = [c for c in INDUSTRY_COLS if c in status.columns]
    matrix = status[cols].fillna(0).to_numpy()
    has_industry = matrix.max(axis=1) > 0
    ids = matrix.argmax(axis=1).astype(np.int64)
    ids[~has_industry] = -1
    return pd.Series(ids, index=status.index, name="industry")


def daily_universe(status, market=None, next_market=None):
    """一天的完整股票池构造 -> (mask: bool Series, industry: int64 Series)。

    真实管线用这个入口，它把三件事一次做完：
      1. eligible_mask —— ST / 次新 / winda / 代码前缀
      2. 行业归属      —— 没有中信一级归属的票**必须剔除**：label 要做行业中性，
         没有行业就没法中性化；而且下游 industry_slot 的 clamp 会把 -1 静默
         错映射成第 0 个行业。实测 2026-08-07 有 9/4897 只属于这种情况。
      3. tradable_mask —— 停牌 / 次日一字板（给了 market/next_market 才做）
    """
    ok = eligible_mask(status)
    ind = industry_labels(status)
    ok &= ind.ge(0)
    if market is not None:
        ok &= tradable_mask(status, market, next_market)
    return ok, ind


def tradable_mask(status, market, next_market=None):
    """在 eligible_mask 之上再加**可交易性**：停牌、次日一字涨停不可买。

    ranking 模型的 label 是 t+1 买入，所以 t+1 一字涨停的票必须在 t 就 mask 掉，
    否则回测里会买到根本买不到的涨停板。condition_diffusion 没做这一层
    （它不做组合回测），这里必须补上。

    参数
    ----
    status / market : 当天 (t) 的 stock_status / stock_market
    next_market     : t+1 的 stock_market；为 None 时跳过一字板检查
    """
    ok = eligible_mask(status)
    if "volume" in market.columns:
        vol = market.set_index("stock_id")["volume"].reindex(status["stock_id"]).to_numpy()
        ok &= np.nan_to_num(vol, nan=0.0) > 0          # 当天停牌

    if next_market is not None:
        nm = next_market.set_index("stock_id")
        need = {"high", "low", "volume"}
        if need <= set(nm.columns):
            hi = nm["high"].reindex(status["stock_id"]).to_numpy()
            lo = nm["low"].reindex(status["stock_id"]).to_numpy()
            vo = nm["volume"].reindex(status["stock_id"]).to_numpy()
            one_word = np.isclose(np.nan_to_num(hi), np.nan_to_num(lo)) & (np.nan_to_num(hi) > 0)
            ok &= ~one_word                              # t+1 一字板
            ok &= np.nan_to_num(vo, nan=0.0) > 0         # t+1 停牌
    return ok


# ---------------------------------------------------------------------------
# 截面标准化
# ---------------------------------------------------------------------------
def robust_standardize(x: np.ndarray, valid: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """按天做 (x - median) / IQR。x: [T,N,F] 或 [T,N]，valid: [T,N]。

    用 median/IQR 而不是 mean/std —— A 股因子尾部很厚，均值方差会被极值拖走。
    口径同 raw_snapshot.robust_standardize，额外加了 clip（原实现在更早的
    clip_bounds 步骤里做全局 [0.1%, 99.9%] 截断）。
    """
    squeeze = x.ndim == 2
    if squeeze:
        x = x[:, :, None]
    out = np.zeros_like(x, dtype=np.float32)
    for t in range(x.shape[0]):
        v = valid[t]
        if v.sum() < 4:
            continue
        sub = x[t, v]
        med = np.nanmedian(sub, axis=0)
        q75, q25 = np.nanpercentile(sub, 75, axis=0), np.nanpercentile(sub, 25, axis=0)
        scale = q75 - q25
        # 稀疏计数型因子（如 down_list 有 78% 恰好为 0）IQR 会退化成 0，
        # 直接回退到 1 等于不标准化。逐级放宽：IQR -> P90-P10 -> std -> 1
        if np.any(scale <= 0):
            p90, p10 = np.nanpercentile(sub, 90, axis=0), np.nanpercentile(sub, 10, axis=0)
            scale = np.where(scale <= 0, p90 - p10, scale)
        if np.any(scale <= 0):
            scale = np.where(scale <= 0, np.nanstd(sub, axis=0), scale)
        scale = np.where((scale <= 0) | ~np.isfinite(scale), 1.0, scale)
        out[t, v] = np.clip((sub - med) / scale, -clip, clip)
    out = np.nan_to_num(out)
    return out[:, :, 0] if squeeze else out


def global_clip_bounds(x: np.ndarray, valid: np.ndarray,
                       lo: float = 0.1, hi: float = 99.9) -> tuple[np.ndarray, np.ndarray]:
    """全样本 [0.1%, 99.9%] 分位截断边界，对齐 condition_diffusion 的 clip_bounds。

    ⚠️ 这一步用了全样本分位数，严格说是轻微的未来函数。condition_diffusion 接受了
    这个近似；本项目**只应在训练集上**计算，然后固定下来用于验证/测试集。
    """
    flat = x[valid]
    return (np.nanpercentile(flat, lo, axis=0), np.nanpercentile(flat, hi, axis=0))

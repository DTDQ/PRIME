"""面板容器、变长股票池 Dataset、宏观条件向量、时序切分。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def encode_macro(macro_df: pd.DataFrame, days: list[str], months: int = 3) -> np.ndarray:
    """式 (10): e_t = [mean(m_{t-T:t}); delta_mean; std(m_{t-T:t})]。

    delta_mean = 前半段均值与后半段均值之差（论文：`the difference between the
    means of the first and second halves, representing the trend`）。

    只用 t 及之前的数据，无穿越。T 个月按 21 个交易日/月折算。
    """
    w = max(months * 21, 6)
    idx = pd.to_datetime(days)
    m = macro_df.reindex(macro_df.index.union(idx)).sort_index().ffill().reindex(idx)
    x = m.to_numpy(dtype=np.float64)
    # 逐列前向填充后仍缺的（序列起点之前）用该列训练段均值兜底
    col_mean = np.nanmean(x, axis=0)
    x = np.where(np.isfinite(x), x, col_mean)

    T, K = x.shape
    out = np.zeros((T, 3 * K), dtype=np.float32)
    half = w // 2
    for t in range(T):
        lo = max(0, t - w + 1)
        win = x[lo : t + 1]
        if len(win) < 4:
            out[t] = np.concatenate([x[t], np.zeros(K), np.zeros(K)])
            continue
        mu = win.mean(0)
        d = win[-half:].mean(0) - win[:half].mean(0)
        sd = win.std(0)
        out[t] = np.concatenate([mu, d, sd])
    # 标准化留给调用方（必须只用训练段统计量）
    return out


@dataclass
class Panel:
    features: np.ndarray       # [T, N, F]  已做 20 日滚动 z-score
    macro: np.ndarray          # [T, Dm]    式 (10) 编码后
    fwd_ret: np.ndarray        # [T, N]     原始 tau 日前瞻收益（论文 label）
    valid: np.ndarray          # [T, N] bool
    days: list[str]
    feature_names: list[str]
    group_idx: dict[str, list[int]]
    horizon: int
    # 股票代码，第二维的标签。中性化选股要用它去对齐 Barra / 行业数据。
    stock_ids: list[str] = field(default_factory=list)

    @property
    def n_days(self) -> int:
        return self.features.shape[0]

    def usable_days(self) -> np.ndarray:
        d = np.arange(self.n_days)
        return d[self.valid.sum(1) >= 100]


def load_panel(path: Path, macro_path: Path, months: int = 3) -> Panel:
    path, macro_path = Path(path), Path(macro_path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    z = np.load(path, allow_pickle=True)
    days = z["days"].astype(str).tolist()

    macro_df = pd.read_parquet(macro_path)
    macro = encode_macro(macro_df, days, months)

    names = meta["feature_names"]
    groups = meta["feature_groups"]
    gidx = {g: [i for i, n in enumerate(names) if groups[n] == g]
            for g in ("bull", "bear", "fric")}

    return Panel(features=z["features"], macro=macro, fwd_ret=z["fwd_ret"],
                 valid=z["valid"], days=days, feature_names=names,
                 group_idx=gidx, horizon=meta["horizon"],
                 stock_ids=z["stock_ids"].astype(str).tolist()
                 if "stock_ids" in z else [])


def standardize_macro(panel: Panel, train_end: int) -> None:
    """宏观条件向量的标准化 —— 只能用训练段统计量，否则穿越。就地修改。"""
    fit = panel.macro[:train_end]
    mu, sd = fit.mean(0), fit.std(0)
    panel.macro = ((panel.macro - mu) / (sd + 1e-8)).astype(np.float32)


class PanelDataset(Dataset):
    """一个样本 = 一天。截面 pairwise 必须整天一起算，不能按股票切。"""

    def __init__(self, panel: Panel, days: np.ndarray):
        self.p = panel
        self.days = np.asarray(days)

    def __len__(self) -> int:
        return len(self.days)

    def __getitem__(self, i: int) -> dict:
        p = self.p
        t = int(self.days[i])
        idx = np.where(p.valid[t])[0]
        L = getattr(p, "seq_len", 1)
        if L > 1:
            # [L, n, F]：t-L+1 .. t。窗口不足时在**开头**补最早一天
            # （不能在末尾补，那会污染最新的信息）。
            lo = max(t - L + 1, 0)
            w = p.features[lo: t + 1, idx]
            if w.shape[0] < L:
                w = np.concatenate([np.repeat(w[:1], L - w.shape[0], axis=0), w], 0)
            # 当天有效但历史某日未上市/停牌处可能是 NaN，置 0
            x = torch.from_numpy(np.nan_to_num(np.ascontiguousarray(w))).float()
        else:
            x = torch.from_numpy(np.ascontiguousarray(p.features[t, idx])).float()
        return {
            "x": x,
            "macro": torch.from_numpy(p.macro[t]).float(),
            "y": torch.from_numpy(p.fwd_ret[t, idx]).float(),
            "stock_id": torch.from_numpy(idx.astype(np.int64)),
            "day": t,
        }


def collate_days(batch: list[dict]) -> dict:
    b = len(batch)
    seq = batch[0]["x"].dim() == 3            # [L,n,F] vs [n,F]
    n_max = max(int(s["x"].shape[-2]) for s in batch)
    F = batch[0]["x"].shape[-1]

    x = (torch.zeros(b, batch[0]["x"].shape[0], n_max, F) if seq
         else torch.zeros(b, n_max, F))
    mask = torch.zeros(b, n_max, dtype=torch.bool)
    y = torch.zeros(b, n_max)
    sid = torch.full((b, n_max), -1, dtype=torch.long)
    for i, s in enumerate(batch):
        n = s["x"].shape[-2]
        if seq:
            x[i, :, :n] = s["x"]
        else:
            x[i, :n] = s["x"]
        mask[i, :n], y[i, :n], sid[i, :n] = True, s["y"], s["stock_id"]
    return {"x": x, "mask": mask, "y": y, "stock_id": sid,
            "macro": torch.stack([s["macro"] for s in batch]),
            "day": torch.tensor([s["day"] for s in batch])}


def chronological_split(days: np.ndarray, train_frac: float, val_frac: float,
                        embargo: int):
    """论文 4.1 用的是按时间顺序切（`chronological splitting technique`）。

    段间留 embargo：tau 日 label 在日频上重叠，不留 gap 验证集指标会虚高。
    """
    days = np.sort(np.asarray(days))
    n = len(days)
    n_tr, n_va = int(n * train_frac), int(n * val_frac)
    tr = days[:n_tr]
    va = days[n_tr + embargo : n_tr + embargo + n_va]
    te = days[n_tr + n_va + 2 * embargo :]
    return tr, va, te

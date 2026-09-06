"""Risk Guardian（论文 3.5）。

    H       = {i : s_i >= Q_rho(s)  AND  y_crash_i = 1}          式 (17)
    w_i     = kappa * w_balance  if i in H  else w_balance       式 (18)
    theta*  = argmax F1(theta)  s.t. Recall(theta) >= 0.6, theta <= 0.5
    S_safe  = {i : p_crash_i < theta*}，再在 S_safe 里取 Top-K

论文用 LightGBM，本机没装，用 sklearn 的 HistGradientBoostingClassifier
（同为 histogram-based GBDT，行为基本等价）。

**它是选股阶段的后处理，不参与主模型梯度。** 只能用训练/验证段的日期拟合，
fit() 会强制检查测试段没有混进去。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GuardianReport:
    theta: float
    n_train: int
    n_hard: int
    crash_rate: float
    precision: float
    recall: float
    f1: float

    def __str__(self) -> str:
        return (f"Guardian theta={self.theta:.3f}  样本 {self.n_train:,}"
                f"（硬负 {self.n_hard:,}）崩盘率 {self.crash_rate:.1%}  "
                f"val P={self.precision:.3f} R={self.recall:.3f} F1={self.f1:.3f}")


def crash_labels(fwd_ret: np.ndarray, valid: np.ndarray, q: float) -> np.ndarray:
    """按天做截面分位：当天收益最差的 q 分位记 crash=1。

    用截面分位而不是绝对阈值（比如 -10%）：全市场普跌的日子里"跌 10%"是市场的事，
    绝对阈值会把 beta 当成选股错误来罚。
    """
    out = np.zeros_like(fwd_ret, dtype=np.int8)
    for t in range(fwd_ret.shape[0]):
        v = valid[t]
        if v.sum() < 20:
            continue
        r = fwd_ret[t, v]
        lab = np.zeros(int(v.sum()), dtype=np.int8)
        lab[r <= np.nanquantile(r, q)] = 1
        out[t, v] = lab
    return out


class RiskGuardian:
    def __init__(self, cfg):
        self.cfg = cfg
        self.clf = None
        self.report: GuardianReport | None = None

    def _xy(self, feats, scores, crash, valid, days_idx):
        X, y, hard = [], [], []
        for t in days_idx:
            v = valid[t]
            if v.sum() < 20:
                continue
            s = scores[t, v]
            if not np.isfinite(s).any():
                continue
            thr = np.nanquantile(s, self.cfg.score_quantile)
            X.append(np.column_stack([feats[t, v], s]))
            y.append(crash[t, v])
            hard.append(((s >= thr) & (crash[t, v] == 1)).astype(np.float32))
        if not X:
            raise ValueError("Guardian 没有可用样本")
        return np.vstack(X), np.concatenate(y), np.concatenate(hard)

    def fit(self, feats, scores, fwd_ret, valid, train_idx, val_idx, forbidden_idx=None):
        from sklearn.ensemble import HistGradientBoostingClassifier

        c = self.cfg
        if forbidden_idx is not None:
            bad = (set(map(int, train_idx)) | set(map(int, val_idx))) & set(map(int, forbidden_idx))
            if bad:
                raise ValueError(f"Guardian 训练集里混进了 {len(bad)} 个测试段日期 —— 穿越")

        crash = crash_labels(fwd_ret, valid, c.crash_quantile)
        Xtr, ytr, hard = self._xy(feats, scores, crash, valid, train_idx)
        Xva, yva, _ = self._xy(feats, scores, crash, valid, val_idx)

        pos = max(int(ytr.sum()), 1)
        w_bal = np.where(ytr == 1, len(ytr) / (2.0 * pos),
                         len(ytr) / (2.0 * max(len(ytr) - pos, 1)))
        w = w_bal * np.where(hard > 0, c.kappa, 1.0)          # 式 (18)

        self.clf = HistGradientBoostingClassifier(
            max_iter=c.max_iter, learning_rate=c.learning_rate,
            max_leaf_nodes=c.max_leaf_nodes, random_state=c.seed, early_stopping=False)
        self.clf.fit(Xtr, ytr, sample_weight=w)

        p = self.clf.predict_proba(Xva)[:, 1]
        theta, prec, rec, f1 = self._pick_theta(p, yva)
        self.report = GuardianReport(theta, len(ytr), int(hard.sum()),
                                     float(ytr.mean()), prec, rec, f1)
        return self.report

    def _pick_theta(self, p, y):
        c = self.cfg
        best, fallback = None, None
        for theta in np.linspace(0.01, c.theta_max, 100):
            pred = p >= theta
            tp = float((pred & (y == 1)).sum())
            if tp == 0 or pred.sum() == 0:
                continue
            prec, rec = tp / pred.sum(), tp / max(int((y == 1).sum()), 1)
            f1 = 2 * prec * rec / (prec + rec)
            cand = (float(theta), prec, rec, f1)
            if rec >= c.min_recall and (best is None or f1 > best[3]):
                best = cand
            if fallback is None or f1 > fallback[3]:
                fallback = cand
        if best is None:
            print(f"[guardian] 没有 theta 满足 Recall>={c.min_recall}，退回 F1 最优")
            best = fallback or (c.theta_max, 0.0, 0.0, 0.0)
        return best

    def select(self, feats_t, scores_t, valid_t, k: int) -> np.ndarray:
        idx = np.flatnonzero(valid_t)
        if idx.size == 0:
            return idx
        if self.clf is None:
            return idx[np.argsort(-scores_t[valid_t])[:k]]
        X = np.column_stack([feats_t[valid_t], scores_t[valid_t]])
        p = self.clf.predict_proba(X)[:, 1]
        safe = p < self.report.theta
        if safe.sum() < k:      # 全被过滤时不能空仓：退回崩盘概率最低的 k 只
            keep = np.argsort(p)[:k]
            safe = np.zeros_like(safe)
            safe[keep] = True
        cand = idx[safe]
        return cand[np.argsort(-scores_t[cand])[:k]]

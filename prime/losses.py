"""PRIME 的损失（论文 3.4 + 附录 B）。

    L_pair   = -log sigmoid(E_j - E_i)  for r_i > r_j        式 (23)(24)
    L_neg    = sum_k ReLU(-E_k)                              式 (14)
    L_heat   = ReLU(|E_fric| / (sum |E|) - eta)               式 (15)
    L_var    = ReLU(v - Var(alpha)) + ReLU(v - Var(beta))     式 (12)
    L_dir    = (1/d) sum exp(-|w_dir|)                       式 (9)
    L        = L_pair + L_neg + L_heat + L_var + L_dir       式 (16)

pairwise 的意义（附录 B, Lemma B.2）：Gibbs 分布里两只股票的选择概率之比
p(s_i)/p(s_j) = exp(-(E_i - E_j))，配分函数 Z 直接约掉，所以不需要 MCMC /
contrastive divergence，只要比较能量差。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-8


def pairwise_energy_loss(scores: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                         n_pairs: int = 20000, topk_frac: float = 0.0,
                         k: int = 50, min_gap: float = 0.0) -> torch.Tensor:
    """式 (24): L_pair = -log sigmoid(dE_ji)，其中 dE_ji = E_j - E_i，r_i > r_j。

    score = -E，所以 E_j - E_i = score_i - score_j，即"赢家分数要高于输家"。

    N≈4500 时每天 C(N,2)≈1000 万对，论文没说怎么采样（batch=512 也不可能全算），
    这里按天随机采样 n_pairs 对。topk_frac>0 时把一半 pair 的赢家限定在真实
    top-k 内 —— 论文没有这一条，默认关闭，只在做 top-heavy 消融时开。
    """
    scores, y = scores.float(), y.float()
    b, n = scores.shape
    dev = scores.device
    losses = []

    if topk_frac > 0:
        y_masked = y.masked_fill(~mask, float("-inf"))
        order = y_masked.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(n, device=dev).expand_as(order))
        is_top = (rank < k) & mask

    for d in range(b):
        valid = mask[d].nonzero(as_tuple=True)[0]
        if valid.numel() < 2:
            continue
        if topk_frac > 0:
            top = is_top[d].nonzero(as_tuple=True)[0]
            n_t = int(n_pairs * topk_frac) if top.numel() else 0
            i_idx = torch.cat([
                top[torch.randint(top.numel(), (n_t,), device=dev)] if n_t else
                torch.empty(0, dtype=torch.long, device=dev),
                valid[torch.randint(valid.numel(), (n_pairs - n_t,), device=dev)]])
            j_idx = valid[torch.randint(valid.numel(), (n_pairs,), device=dev)]
        else:
            i_idx = valid[torch.randint(valid.numel(), (n_pairs,), device=dev)]
            j_idx = valid[torch.randint(valid.numel(), (n_pairs,), device=dev)]

        # 同 label 的 pair 没有监督信号；min_gap>0 时进一步要求收益差拉开，
        # 否则 sign(y_i-y_j) 只是噪声（10 日收益差千分之几的两只没有可学的排序）
        gap = (y[d, i_idx] - y[d, j_idx]).abs()
        keep = gap > min_gap if min_gap > 0 else (gap > 0)
        if not keep.any():
            continue
        i_idx, j_idx = i_idx[keep], j_idx[keep]
        # 让"真实收益更高的那只"分数更高
        sign = torch.sign(y[d, i_idx] - y[d, j_idx])
        margin = sign * (scores[d, i_idx] - scores[d, j_idx])
        losses.append(F.softplus(-margin).mean())

    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def _masked_cs_std(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    cnt = m.sum(1).clamp_min(1.0)
    mu = (x * m).sum(1) / cnt
    return ((((x - mu.unsqueeze(1)) * m) ** 2).sum(1) / cnt + _EPS).sqrt()


class PrimeLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.loss
        self.register_buffer("buf_alpha", torch.zeros(c.var_buffer))
        self.register_buffer("buf_beta", torch.zeros(c.var_buffer))
        self.register_buffer("buf_ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("buf_n", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def _push(self, a, b):
        cap = self.cfg.loss.var_buffer
        dev = self.buf_alpha.device
        a = a.detach().flatten().to(dev, self.buf_alpha.dtype)
        b = b.detach().flatten().to(dev, self.buf_beta.dtype)
        k = min(a.numel(), cap)
        pos = (int(self.buf_ptr) + torch.arange(k, device=dev)) % cap
        self.buf_alpha[pos], self.buf_beta[pos] = a[-k:], b[-k:]
        self.buf_ptr.fill_((int(self.buf_ptr) + k) % cap)
        self.buf_n.fill_(min(int(self.buf_n) + k, cap))

    def _var(self, cur, buf):
        n = int(self.buf_n)
        if self.cfg.loss.var_mode == "batch" or n < 2:
            return cur.var(unbiased=False) if cur.numel() >= 2 else cur.sum() * 0.0
        return torch.cat([cur, buf[:n].to(cur.device, cur.dtype)]).var(unbiased=False)

    def forward(self, scores, y, mask, aux) -> dict:
        c = self.cfg.loss
        out = {}

        # ---- 式 (24) 主项 ----
        lp = pairwise_energy_loss(scores, y, mask, c.n_pairs, c.topk_frac, c.topk,
                                  c.pair_min_gap)
        out["l_pair"] = lp.detach()
        total = lp

        energies = {k: v.float() for k, v in aux["energies"].items()}
        m = mask.float()
        cnt = m.sum().clamp_min(1.0)

        # ---- 式 (14) 非负 ----
        if c.w_neg:
            neg = sum((torch.relu(-e) * m).sum() for e in energies.values()) / cnt
            out["l_neg"] = neg.detach()
            total = total + c.w_neg * neg

        # ---- 式 (15) 摩擦占比 <= eta ----
        #
        # 论文原式按能量**绝对水平**算占比。但式 (8) 已把三个分量各自归一到
        # mean=0.5/std=0.15，三者水平恒等，占比恒为 1/3 —— 这条约束在论文
        # 自己的实现下是**恒等式**（实测 fric_share 三个 epoch 卡在 0.3333
        # 一动不动，l_heat 恒为 0.0333）。
        #
        # 对排序模型有意义的不是水平而是**截面离散度**：某分量在当天截面上没有
        # 区分度，就对排名没有贡献。heat_mode='dispersion' 用
        #     share = |coef|·sd_cs(E_fric) / sum_k |coef_k|·sd_cs(E_k)
        # 论文原版保留在 heat_mode='level'，用 --heat-mode level 可复现其行为。
        if c.w_heat and "fric" in energies:
            if c.heat_mode == "level":
                share = energies["fric"].abs() / (sum(e.abs() for e in energies.values()) + _EPS)
                heat = (torch.relu(share - c.eta_heat) * m).sum() / cnt
                share_val = (share * m).sum() / cnt
            else:
                coef = {"bull": aux["alpha"].float(), "bear": aux["beta"].float(),
                        "fric": aux["gamma"].float() * self.cfg.model.lam_friction}
                # energy_norm 开启时，聚合用的是截面标准化后的能量，离散度占比
                # 必须按标准化后的算（否则测的是一个根本没进 E_total 的量）
                src = aux.get("energies_cs") or energies
                src = {k: v.float() for k, v in src.items()}
                sd = {k: _masked_cs_std(v, mask) * coef[k].abs() for k, v in src.items()}
                share_day = sd["fric"] / (sum(sd.values()) + _EPS)
                ok = mask.sum(1) >= 2
                heat = torch.relu(share_day - c.eta_heat)[ok].mean() if ok.any() else lp * 0
                share_val = share_day[ok].mean() if ok.any() else lp * 0
            out["l_heat"] = heat.detach()
            out["fric_share"] = share_val.detach()
            total = total + c.w_heat * heat

        # ---- 式 (12) 调制系数方差下限 ----
        if c.w_var and aux["alpha"].requires_grad:
            a, b = aux["alpha"].float().flatten(), aux["beta"].float().flatten()
            va, vb = self._var(a, self.buf_alpha), self._var(b, self.buf_beta)
            var = torch.relu(c.var_floor - va) + torch.relu(c.var_floor - vb)
            out["l_var"] = var.detach()
            out["var_alpha"] = va.detach()
            total = total + c.w_var * var
            if self.training:
                self._push(a, b)

        # ---- 式 (9) 方向参数远离 0 ----
        if c.w_dir and aux.get("dir_losses"):
            d = sum(aux["dir_losses"].values()) / len(aux["dir_losses"])
            out["l_dir"] = d.detach()
            total = total + c.w_dir * d

        out["loss"] = total
        return out

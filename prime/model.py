"""PRIME —— 论文四模块的直接实现（KDD'26, Beyond Black Boxes）。

    3.2 Energy-Informed Feature Encoder    式 (5)(6)(7)(8)(9)
    3.3 Macroeconomic Modulation Network   式 (10)(11)(12)
    3.4 Game-Theoretic Energy Aggregation  式 (13)
    3.5 Risk Guardian                      guardian.py（不在本文件，不参与梯度）

    E_total = beta*E_bear - alpha*E_bull + lam*gamma*E_fric      式 (13)
    score   = -E_total                                          低能量 = 该买

论文附录 B 自陈 `The physics terminology serves only as a design analogy`，
式 (29) 的"势博弈"就是对式 (13) 这个加权和的另一种叙述，没有独立的实现内容。
所以本文件实现加权和 + 那四条约束，不实现任何"博弈求解"。

**没有** StockMixer 的时序混合，**没有** MASTER 的截面注意力 —— 论文式 (3) 的输入
就是每股每日一个扁平向量，历史信息通过多窗口特征进入（见 features.py）。

Shapes
------
x     [B, N, F]   B = 天数，一个样本 = 一天
mask  [B, N] bool True = 当天可交易
macro [B, Dm]     宏观条件向量（式 10 编好的 [mean; delta; std]）
-> scores [B, N]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUPS = ("bull", "bear", "fric")


@dataclass
class PrimeOutput:
    scores: torch.Tensor                     # [B,N]  = -E_total
    aux: dict = field(default_factory=dict)  # 能量分量 / 调制系数，给 losses


class DirectionImportanceGate(nn.Module):
    """式 (5): x~ = x ⊙ tanh(w_dir) ⊙ sigmoid(w_imp)。

    tanh 把方向限制在 [-1,+1]（正贡献还是负贡献），sigmoid 把重要性限制在 [0,1]。
    论文说这让模型 `automatically uncover the true contribution direction of each
    feature, avoiding reliance on manual priors` —— 对 A 股尤其要紧：实测
    ret_20d 的 RankIC 是 **负** 的（反转主导），如果按"动量=正向"写死就全错了。
    """

    def __init__(self, n_features: int, init_dir: float = 0.5):
        super().__init__()
        # w_dir 不能初始化在 0：tanh(0)=0 会把整组特征乘没，梯度也对称无法破缺
        self.w_dir = nn.Parameter(torch.empty(n_features).uniform_(-init_dir, init_dir))
        self.w_imp = nn.Parameter(torch.zeros(n_features))     # sigmoid(0)=0.5 起步

    def coefficients(self):
        return torch.tanh(self.w_dir), torch.sigmoid(self.w_imp)

    def direction_loss(self) -> torch.Tensor:
        """式 (9): (1/d)·sum exp(-|w_dir|)，惩罚方向参数塌到 0。"""
        return torch.exp(-self.w_dir.abs()).mean()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, imp = self.coefficients()
        return x * d * imp

    @torch.no_grad()
    def readout(self, names: list[str], top: int = 10) -> str:
        d, imp = self.coefficients()
        eff = (d * imp).cpu()
        order = eff.abs().argsort(descending=True)[:top]
        return "  ".join(f"{names[i]}={eff[i]:+.3f}" for i in order.tolist())


class BoundedEnergy(nn.Module):
    """式 (8): E^ = sigmoid((E - mu_B)/(sigma_B + eps) · sigma_target + mu_target)。

    mu_target=0.5, sigma_target=0.15 -> 能量落在 (0,1)、实际集中在 (0.1,0.9)，
    避免 sigmoid 饱和、保住 pairwise 梯度（论文 Theorem B.5 / Corollary B.6）。

    统计量按当前 batch 内所有有效股票算，eval 用 running。
    """

    def __init__(self, momentum: float = 0.1, mu_target: float = 0.5,
                 sigma_target: float = 0.15, eps: float = 1e-5):
        super().__init__()
        self.momentum, self.mu_t, self.sig_t, self.eps = momentum, mu_target, sigma_target, eps
        self.register_buffer("running_mu", torch.zeros(()))
        self.register_buffer("running_sigma", torch.ones(()))
        self.register_buffer("inited", torch.zeros((), dtype=torch.bool))

    def forward(self, e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.training:
            v = e[mask]
            if v.numel() >= 2:
                mu, sigma = v.mean().detach(), v.std().detach()
                with torch.no_grad():
                    if self.inited:
                        self.running_mu.lerp_(mu, self.momentum)
                        self.running_sigma.lerp_(sigma, self.momentum)
                    else:
                        self.running_mu.copy_(mu); self.running_sigma.copy_(sigma)
                        self.inited.fill_(True)
            else:
                mu, sigma = self.running_mu, self.running_sigma
        else:
            mu, sigma = self.running_mu, self.running_sigma
        return torch.sigmoid((e - mu) / (sigma + self.eps) * self.sig_t + self.mu_t)


class TimeMixer(nn.Module):
    """多尺度时间混合：[B,n,L,d] -> [B,n,d]。移植自归档的 StockMixer 实现。

    论文式 (3) 的输入是"每股每日一个扁平向量"，PRIME **没有任何时序编码器**，
    历史信息只能通过多窗口特征（ret_5d/ret_20d/ret_60d...）间接进入。
    这个模块给它补上真正的时序维度。

    每个 scale s 把 L 平均池化成 P=ceil(L/s) 个 patch，在 patch 维做一次残差 MLP
    （时间维全连接），再用学出来的权重把 P 个 patch 压成 1 个向量。
    scale=1 抓短期形态，scale=4/8 抓趋势，最后融合。
    """

    def __init__(self, d_model: int, seq_len: int, scales=(1, 2, 4),
                 dropout: float = 0.0):
        super().__init__()
        self.scales = tuple(scales)
        self.norm = nn.LayerNorm(d_model)
        self.patch_mix = nn.ModuleList()
        self.pool = nn.ModuleList()
        for s in self.scales:
            p = -(-seq_len // s)
            self.patch_mix.append(nn.Sequential(
                nn.Linear(p, p), nn.GELU(), nn.Dropout(dropout), nn.Linear(p, p)))
            self.pool.append(nn.Linear(p, 1))
        self.fuse = nn.Sequential(
            nn.Linear(d_model * len(self.scales), d_model), nn.GELU(), nn.Dropout(dropout))
        self.out_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _to_patches(h: torch.Tensor, s: int) -> torch.Tensor:
        """L 不整除 s 时在**序列开头**补齐（复制最早一天），保证最近的一天永远
        落在最后一个 patch 的末尾 —— 末尾 pad 会污染最新信息。"""
        if s == 1:
            return h
        b, n, L, d = h.shape
        p = -(-L // s)
        pad = p * s - L
        if pad:
            h = torch.cat([h[:, :, :1].expand(b, n, pad, d), h], dim=2)
        return h.view(b, n, p, s, d).mean(dim=3)

    def forward(self, h: torch.Tensor) -> torch.Tensor:      # [B,n,L,d]
        h = self.norm(h)
        outs = []
        for i, s in enumerate(self.scales):
            p = self._to_patches(h, s).transpose(-1, -2)      # [B,n,d,P]
            p = p + self.patch_mix[i](p)
            outs.append(self.pool[i](p).squeeze(-1))          # [B,n,d]
        return self.out_norm(self.fuse(torch.cat(outs, dim=-1)))


class EnergyEncoder(nn.Module):
    """式 (6)(7)：一组特征 -> 标量能量。

        h = W2·GELU(LN(W1·x~ + b1)) + b2          式 (6)
        E = Softplus(W4·GELU(W3·h + b3) + b4)     式 (7)

    论文 4.1: `The energy-informed encoder consists of 32-dimensional hidden
    layers projecting to a 16-dimensional output`。
    """

    def __init__(self, n_features: int, d_hidden: int = 32, d_out: int = 16,
                 dropout: float = 0.0, seq_len: int = 1, scales=(1, 2, 4)):
        super().__init__()
        self.gate = DirectionImportanceGate(n_features)
        # seq_len>1 时先做时序混合，再进式(6)(7) 的编码器。门控是逐特征标量，
        # 放在时序混合之前，可解释性（每个特征的方向与权重）不受影响。
        self.tmix = (TimeMixer(n_features, seq_len, scales, dropout)
                     if seq_len > 1 else None)
        self.enc = nn.Sequential(
            nn.LayerNorm(n_features),
            nn.Linear(n_features, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_out),
        )
        self.proj = nn.Sequential(nn.GELU(), nn.Linear(d_out, 1))
        self.bound = BoundedEnergy()

    def forward(self, x, mask):
        g = self.gate(x)                              # [B,n,F] 或 [B,L,n,F]
        if self.tmix is not None:
            g = self.tmix(g.permute(0, 2, 1, 3))      # [B,L,n,F] -> [B,n,F]
        h = self.enc(g)
        e = F.softplus(self.proj(h).squeeze(-1))      # [B,N] >= 0
        return self.bound(e, mask)


class MacroModulation(nn.Module):
    """3.3 + 式 (11)：宏观条件向量 -> alpha (bull), beta (bear), gamma (fric)。

        z         = GELU(LN(Wm·e_macro + bm))                     式 (11)
        alpha     = 0.5 + 1.5·sigmoid(Wa·z + ba)     in [0.5, 2.0]
        beta      = 0.5 + 1.5·sigmoid(Wb·z + bb)     in [0.5, 2.0]
        gamma     = sigmoid(Wg·z + bg)               in [0, 1]

    论文：`alpha increases during bull markets to emphasize momentum, while beta
    decreases to reduce resistance pressure; the reverse occurs in bear markets`。
    """

    def __init__(self, d_macro: int, d_hidden: int = 32, dropout: float = 0.0,
                 gamma_wide: bool = False):
        super().__init__()
        self.gamma_wide = gamma_wide
        self.backbone = nn.Sequential(
            nn.LayerNorm(d_macro),
            nn.Linear(d_macro, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.to_alpha = nn.Linear(d_hidden, 1)
        self.to_beta = nn.Linear(d_hidden, 1)
        self.to_gamma = nn.Linear(d_hidden, 1)
        for lin in (self.to_alpha, self.to_beta, self.to_gamma):
            # **不能**零初始化：零权重下三个系数是常数，只靠 L_var 那点惩罚推不动，
            # 实测会一直卡在 Var(alpha)=0，等价于 macro 分支不存在。
            nn.init.normal_(lin.weight, std=0.1)
            nn.init.zeros_(lin.bias)      # 均值起步 alpha=beta=1.25, gamma=0.5

    def forward(self, m: torch.Tensor):
        z = self.backbone(m)
        a = 0.5 + 1.5 * torch.sigmoid(self.to_alpha(z)).squeeze(-1)
        b = 0.5 + 1.5 * torch.sigmoid(self.to_beta(z)).squeeze(-1)
        gs = torch.sigmoid(self.to_gamma(z)).squeeze(-1)
        g = 0.5 + 1.5 * gs if self.gamma_wide else gs
        return a, b, g


def _cs_standardize(e: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6):
    """按当日截面（只在 mask=True 的股票上）标准化，无效位置置 0。

    式 (8) 的 BoundedEnergy 归的是**跨天跨股的全局**统计量，不保证某一天的
    截面离散度。排序只关心截面，所以聚合前要按天再归一次，否则式 (11) 的
    alpha/beta/gamma 权重会被各分量自身的截面 sd 稀释掉。
    """
    m = mask.to(e.dtype)
    cnt = m.sum(1, keepdim=True).clamp_min(1.0)
    mu = (e * m).sum(1, keepdim=True) / cnt
    var = (((e - mu) * m) ** 2).sum(1, keepdim=True) / cnt
    return ((e - mu) / (var + eps).sqrt()) * m


class PRIME(nn.Module):
    def __init__(self, cfg, feature_names: list[str], group_idx: dict[str, list[int]]):
        super().__init__()
        self.cfg = cfg
        self.feature_names = feature_names
        self.active = [g for g in GROUPS if getattr(cfg.model, f"use_{g}")]
        if not self.active:
            raise ValueError("bull/bear/fric 至少要开一组")

        # all_features: 每个编码器都看全部特征，而不是互斥的三组。
        # 论文的互斥切分让最终分数只由 3 个标量决定、且三者只有线性关系，
        # 结构上表达不了跨组交互（"高动量且低换手"）。这个开关用来定位
        # 瓶颈到底在"分组"这一层还是在"3 标量线性聚合"那一层。
        self.group_idx = ({g: list(range(len(feature_names))) for g in self.active}
                          if cfg.model.all_features
                          else {g: group_idx[g] for g in self.active})
        self.encoders = nn.ModuleDict()
        for g in self.active:
            idx = self.group_idx[g]
            self.register_buffer(f"idx_{g}", torch.tensor(idx, dtype=torch.long),
                                 persistent=False)
            self.encoders[g] = EnergyEncoder(len(idx), cfg.model.d_hidden,
                                             cfg.model.d_out, cfg.model.dropout,
                                             cfg.data.seq_len, cfg.model.time_scales)

        self.macro = (MacroModulation(cfg.data.d_macro, cfg.model.d_hidden,
                                      cfg.model.dropout, cfg.model.gamma_wide)
                      if cfg.model.use_macro else None)

        # 式 (13) 的替代聚合：输入是 [E_bull, E_bear, E_fric] 各自乘上调制系数后
        # 的三个标量，输出 E_total。用 MLP 而不是加权和，让三者可以交互。
        self.agg = (nn.Sequential(nn.Linear(3, cfg.model.d_hidden), nn.GELU(),
                                  nn.Linear(cfg.model.d_hidden, 1))
                    if cfg.model.agg_mlp else None)

    def forward(self, x, mask, macro=None, return_aux: bool = False):
        b, n = mask.shape
        # x: [B,n,F]（论文）或 [B,L,n,F]（seq_len>1）。index_select 取最后一维，
        # 两种形状都适用。
        energies = {g: self.encoders[g](x.index_select(-1, getattr(self, f"idx_{g}")), mask)
                    for g in self.active}

        dtype = next(self.parameters()).dtype
        zero = torch.zeros(b, n, device=mask.device, dtype=dtype)
        e_bull, e_bear, e_fric = (energies.get(g, zero) for g in GROUPS)

        if self.macro is not None:
            if macro is None:
                raise ValueError("use_macro=True 但没有传 macro")
            alpha, beta, gamma = self.macro(macro)
        else:
            one = torch.ones(b, device=mask.device, dtype=e_bull.dtype)
            alpha, beta, gamma = one, one, one * 0.5

        energies_cs = None
        if self.cfg.model.energy_norm:
            energies_cs = {g_: _cs_standardize(e, mask) for g_, e in energies.items()}
            e_bull, e_bear, e_fric = (energies_cs.get(g_, zero) for g_ in GROUPS)

        lam = self.cfg.model.lam_friction
        a, bb, g = alpha.unsqueeze(1), beta.unsqueeze(1), gamma.unsqueeze(1)
        if self.agg is not None:
            stacked = torch.stack([a * e_bull, bb * e_bear, lam * g * e_fric], dim=-1)
            e_total = self.agg(stacked).squeeze(-1)
        else:
            e_total = bb * e_bear - a * e_bull + lam * g * e_fric    # 式 (13)
        scores = (-e_total).masked_fill(~mask, 0.0)

        if return_aux:
            return PrimeOutput(scores=scores, aux={
                # energies = 式 (8) 的原始有界能量，L_neg（式 14）必须用它；
                # energies_cs = 截面标准化后的（energy_norm 开启时才有），
                # L_heat 的 dispersion 口径要用它，否则算的是聚合前的离散度。
                "energies": dict(energies), "energies_cs": energies_cs, "mask": mask,
                "alpha": alpha, "beta": beta, "gamma": gamma, "e_total": e_total,
                "dir_losses": {g_: self.encoders[g_].gate.direction_loss()
                               for g_ in self.active},
            })
        return scores

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def readout(self, top: int = 10) -> str:
        """直接读出每组里权重最大的特征及其学到的方向。"""
        return "\n".join(
            f"  [{g}] {self.encoders[g].gate.readout([self.feature_names[i] for i in self.group_idx[g]], top)}"
            for g in self.active
        )

    @torch.no_grad()
    def macro_coefficients(self, macro: torch.Tensor):
        if self.macro is None:
            one = torch.ones(macro.shape[0], device=macro.device)
            return one, one, one * 0.5
        return self.macro(macro)


def build_model(cfg, feature_names, group_idx) -> PRIME:
    return PRIME(cfg, feature_names, group_idx)

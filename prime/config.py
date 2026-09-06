"""PRIME 复现的配置。默认值全部取自论文 4.1，取不到的标了 [论文未给]。"""

from dataclasses import asdict, dataclass, field


@dataclass
class DataConfig:
    n_features: int = 35
    d_macro: int = 30           # 式 (10): 10 个宏观序列 x [mean; delta; std]
    horizon: int = 10           # 论文的 tau [论文未给具体值]
    # seq_len=1 是论文行为：式 (3) 的输入是每股每日一个扁平向量，没有时序维度，
    # 历史信息只通过多窗口特征间接进入。>1 时启用 TimeMixer（见 model.py）。
    seq_len: int = 1
    macro_months: int = 3       # 式 (10) 的 T：回看 T 个月 [论文未给]
    # 论文 4.1: `training set 2014-2022, validation 2023, test 2024` -> 按比例切
    train_frac: float = 0.70
    val_frac: float = 0.15


@dataclass
class ModelConfig:
    # 论文 4.1: `32-dimensional hidden layers projecting to a 16-dimensional output`
    d_hidden: int = 32
    d_out: int = 16
    dropout: float = 0.1        # [论文未给]
    lam_friction: float = 0.5   # 式 (13) 的 lambda [论文未给]

    # --- 以下三项论文没有，是针对实测问题加的，默认保持论文行为 ---
    #
    # energy_norm: 式 (13) 聚合前先把每个分量按当日截面标准化。
    #   动机：式 (8) 只保证三个分量的**全局**均值/方差一致，不保证**当日截面**
    #   离散度一致。实测 E_bull 的截面 sd 是 E_fric 的 4 倍，叠加式 (11) 的
    #   系数上下界（alpha∈[0.5,2] vs lam*gamma∈[0,0.5]），bull 拿走 74.6% 的
    #   截面方差，而 fric 才是 IC 最高的分量（ICIR 0.72 vs 0.29）。
    #   标准化后 alpha/beta/gamma 控制的才是真正的影响力权重。
    energy_norm: bool = False
    # gamma 的取值范围。论文式 (11) 是 sigmoid -> [0,1]，再乘 lam=0.5，
    # 所以 fric 的有效系数最大 0.5，结构上永远压不过 alpha。设为 True 时
    # 改成和 alpha/beta 对称的 [0.5, 2.0]。
    gamma_wide: bool = False
    # all_features: 三个编码器各自都看**全部 35 个特征**，而不是互斥的三组。
    #   动机：论文把特征互斥切三组 -> 每组压成一个标量 -> 三个日级系数线性组合，
    #   最终分数只由 3 个数决定，且三者只有线性关系。这在结构上**无法表达
    #   跨组交互**（"高动量且低换手"：bull 看不到换手，fric 看不到动量，
    #   加法表达不了"且"）。GBDT 每棵树都在 35 个特征上自由分裂，实测
    #   RankIC 0.0722 vs PRIME 0.0482。
    #   打开后每个编码器保留自己的 DirectionImportanceGate（可解释性还在，
    #   而且能观察 bull 编码器会不会自己挑出动量类特征），但组语义不再互斥。
    #   这是对论文结构的实质偏离，用来定位瓶颈到底在哪一层。
    all_features: bool = False
    # agg_mlp: 把式 (13) 的线性聚合换成一个小 MLP。
    #   式 (13) 是 E_total = b*E_bear - a*E_bull + lam*g*E_fric —— 三个标量的
    #   **加权和**，加法表达不了"高动量且低换手"这类条件。打开后
    #   score = MLP([E_bull, E_bear, E_fric])，三个能量分量本身仍然保留、仍可解读，
    #   但它们之间可以有非线性交互。这是对论文式 (13) 的实质替换。
    #   与 all_features 配对使用可以定位瓶颈在哪一层：
    #     all_features 有效  -> 瓶颈是特征互斥分组
    #     agg_mlp 有效       -> 瓶颈是 3 标量线性聚合
    agg_mlp: bool = False
    time_scales: tuple = (1, 2, 4)   # TimeMixer 的多尺度，seq_len>1 时生效

    use_bull: bool = True
    use_bear: bool = True
    use_fric: bool = True
    use_macro: bool = True


@dataclass
class LossConfig:
    n_pairs: int = 20000        # 每天采样的 pair 数 [论文未给]
    topk_frac: float = 0.0      # >0 时把一半 pair 的赢家限定在真实 top-k（论文没有）
    topk: int = 50
    # pair 的最小收益间隔（绝对值，如 0.02 = 2%）。论文没有这一条。
    # N≈4500 时均匀抽对，大量 pair 的两只 10 日收益只差千分之几，
    # sign(y_i-y_j) 基本是噪声标签；要求拉开间隔能让梯度指向真正的排序差异。
    # 0 = 关闭（论文行为）。
    pair_min_gap: float = 0.0

    w_neg: float = 1.0          # 式 (14)
    w_heat: float = 1.0         # 式 (15)
    eta_heat: float = 0.3       # 论文 4.1: `eta = 0.3`
    heat_mode: str = "dispersion"   # 'dispersion'(默认) | 'level'(论文原式，恒等)
    w_var: float = 0.1          # 式 (12)
    var_floor: float = 0.01     # 论文 v=0.1，但那是 batch=512；见 var_mode
    var_mode: str = "running"   # 'running'(滑动缓冲) | 'batch'(论文原文)
    var_buffer: int = 64
    w_dir: float = 0.01         # 式 (9)


@dataclass
class GuardianConfig:
    """3.5 Risk Guardian。"""

    enabled: bool = True
    score_quantile: float = 0.80   # 式 (17) 的 Q_rho，论文 `default 80%`
    crash_quantile: float = 0.10   # 崩盘标签 [论文未给定义，用截面最差 10%]
    kappa: float = 3.0             # 式 (18)，论文 `kappa = 3`
    min_recall: float = 0.60       # 论文 `subject to Recall(theta) >= 0.6`
    theta_max: float = 0.50        # 论文 `upper bound of 0.5`
    max_iter: int = 200
    learning_rate: float = 0.05
    max_leaf_nodes: int = 31
    seed: int = 0


@dataclass
class TrainConfig:
    # 论文 4.1: `AdamW with a learning rate of 1e-4, weight decay of 0.01,
    #            batch size of 512, cosine scheduler with 5 warmup steps`
    # 但那是"每条样本=一只股票"的 batch；我们一个样本=一天（截面 pairwise 必须
    # 整天一起算），所以 batch_days 是天数，不是 512。
    lr: float = 1e-4
    weight_decay: float = 0.01
    batch_days: int = 8
    warmup_steps: int = 5
    max_epochs: int = 30        # 论文 4.1: `Training spans 60 epochs, divided into
    patience: int = 10          #   three curriculum stages (10, 30, 20)`；Table 2
    grad_clip: float = 1.0      #   显示 epochs=30 最优，故默认 30
    amp: bool = True
    embargo: int = 10           # >= horizon，避免重叠标签泄漏
    seed: int = 0
    device: str = "cuda"
    # DataLoader 并行度。单进程时 GPU 利用率只有 ~10%：每个样本要从 [T,N,F] 的
    # 大数组里按当日可交易股票做花式索引（扩展面板 4 GB），CPU 侧是瓶颈。
    #
    # **保持 0**。多进程加载在这个管线上得不偿失，实测记录：
    #   num_workers=4：GPU 利用率 10% -> 25%，但每个 worker 实际驻留 2.8~3.3 GB
    #     （写时复制**没有**按预期共享 4 GB 面板），总内存 15 -> 27/31 GB
    #   num_workers=2：跑到第 3 折被 OOM 静默杀死，且退出后留下孤儿 worker
    #     继续占用 6+ GB，需要手动清理
    # 另注：Python 3.14 起 multiprocessing 默认 forkserver，会 pickle 整个
    # dataset（含面板）传给子进程，直接报 UnpicklingError: pickle data was
    # truncated；要用多进程必须显式传 multiprocessing_context=fork。
    #
    # 真正的瓶颈不是并行度，是数据布局：面板是 [T,N,F] C 连续数组，取一天要
    # 按当日可交易股票做花式索引、跨越整个 N×F 切片，缓存局部性差。要提速应
    # 改成按天预切的存储，或把面板整体搬上显存（4 GB，12 GB 显存装得下）。
    num_workers: int = 0
    monitor: str = "topk_excess"   # 'topk_excess' | 'ic' | 'sharpe'


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    guardian: GuardianConfig = field(default_factory=GuardianConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)


def make_config(**overrides) -> Config:
    cfg = Config()
    for k, v in overrides.items():
        # GuardianConfig 和 TrainConfig 都有 seed。旧的“找到第一个就 break”会
        # 只改 Guardian 的随机种子，导致命令行 --seed 1..N 的主模型仍全部用
        # seed=0，伪装成多种子实验。seed 是唯一有意共享的配置项，两处都设置。
        if k == "seed":
            cfg.guardian.seed = v
            cfg.train.seed = v
            continue
        for sub in (cfg.data, cfg.model, cfg.loss, cfg.guardian, cfg.train):
            if hasattr(sub, k):
                setattr(sub, k, v)
                break
        else:
            raise KeyError(f"unknown config key {k!r}")
    return cfg


# 论文 Table 3 的消融
ABLATIONS = {
    "PRIME": {},
    "bull_only": dict(use_bear=False, use_fric=False),
    "bear_only": dict(use_bull=False, use_fric=False),
    "w/o bull": dict(use_bull=False),
    "w/o bear": dict(use_bear=False),
    "w/o fric": dict(use_fric=False),
    "w/o mod": dict(use_macro=False),
    "w/o gua": dict(enabled=False),
    # 论文没有这一条，是我们加的：验证式 (15) 在论文原始定义下是否恒等
    "heat_level": dict(heat_mode="level"),
}

# 论文之外的改进项，针对 scripts/diag_energy.py 测出来的三个问题：
#   (1) 聚合层把 74.6% 的截面方差给了 IC 最差的 bull，最好的 fric 只有 12.5%
#   (2) 头部（前 2%）内部 IC 三个分量全部 ~0，pairwise 均匀采样没给头部梯度
#   (3) alpha/gamma 的变异系数只有 0.06，宏观调制近乎常数
FIXES = {
    "base":        {},                                        # 现状，对照组
    "norm":        dict(energy_norm=True),                    # (1)
    "gwide":       dict(gamma_wide=True),                     # (1)
    "norm+gwide":  dict(energy_norm=True, gamma_wide=True),   # (1)
    "topheavy":    dict(topk_frac=0.5, topk=100),             # (2)
    # (4) 早停判据：验证段只有 6 个月 ≈ 12 个持有期，用 12 个噪声观测挑 epoch
    #     方差极大；验证集日度 IC 有 ~120 个观测，稳得多
    "icsel":       dict(monitor="ic"),
    "all":         dict(energy_norm=True, gamma_wide=True,
                        topk_frac=0.5, topk=100),
    "all+icsel":   dict(energy_norm=True, gamma_wide=True,
                        topk_frac=0.5, topk=100, monitor="ic"),
    "all+var":     dict(energy_norm=True, gamma_wide=True,
                        topk_frac=0.5, topk=100, monitor="ic",
                        w_var=1.0, var_floor=0.05),           # (3)

    # ---- 第二梯队：目标是 RankIC，先把"没训够"这一类修完 ----
    # 全部建立在 monitor="ic" 之上（早停判据必须和优化目标一致）
    #
    # (5) lr=1e-4 x 238步/epoch x 30epoch = 7000 步，对 4142 参数的模型过于保守
    "ic+lr":       dict(monitor="ic", lr=1e-3),
    # (6) 容量：论文自称 ~1M 参数，实际按 4.1 的 32/16 搭出来只有 4142
    "ic+cap":      dict(monitor="ic", d_hidden=128, d_out=64),
    "ic+lr+cap":   dict(monitor="ic", lr=1e-3, d_hidden=128, d_out=64),
    # (7) pair 采样最小间隔：N≈4500 时均匀抽对，大量 pair 的两只收益几乎相同，
    #     sign(y_i-y_j) 是纯噪声标签，浪费梯度
    "ic+lr+gap":   dict(monitor="ic", lr=1e-3, pair_min_gap=0.02),
    "ic+all":      dict(monitor="ic", lr=1e-3, d_hidden=128, d_out=64,
                        pair_min_gap=0.02),

    # ---- 第三梯队：拆结构瓶颈 ----
    # 第二梯队证明训练层面的旋钮全部拧不动（RankIC 锁死 0.043~0.049，
    # GBDT 同特征同窗口 0.0722），所以瓶颈在架构。两个探针分别切一层：
    "ic+feat":     dict(monitor="ic", all_features=True),   # 切"特征互斥分组"
    "ic+agg":      dict(monitor="ic", agg_mlp=True),        # 切"3标量线性聚合"
    "ic+feat+agg": dict(monitor="ic", all_features=True, agg_mlp=True),
    # 拆完瓶颈后再加容量才有意义
    "ic+feat+cap": dict(monitor="ic", all_features=True, d_hidden=128, d_out=64),
    "ic+free":     dict(monitor="ic", all_features=True, agg_mlp=True,
                        d_hidden=128, d_out=64),

    # ---- 第四梯队：ic+feat 拆开瓶颈后，原来的训练预算就不够用了 ----
    # ic+feat 的 best_ep=26 而 max_epochs=30 —— 撞到上限时验证 IC 还在涨，
    # 说明没训完。原架构 1~5 个 epoch 就收敛，是因为它没东西可学；
    # 现在有东西可学了，预算要跟上。
    "feat+long":   dict(monitor="ic", all_features=True,
                        max_epochs=120, patience=20),
    "feat+long+cap": dict(monitor="ic", all_features=True, d_hidden=128, d_out=64,
                          max_epochs=120, patience=20),
    "feat+long+gap": dict(monitor="ic", all_features=True, pair_min_gap=0.02,
                          max_epochs=120, patience=20),

    # ---- 第五梯队：头部 ----
    # scripts/label_decomp.py 证明真实 Top-100 的超额里 93.1% 是个股特异残差，
    # 行业+风格只占 6.9% —— 头部**是可学的**，标签中性化救不了它（标签在头部
    # 本来就近乎纯 alpha）。真正的病因是：真实赢家高波动/高流动性/高动量/高beta，
    # 而所有模型都在这四个风格上反向暴露。
    # 原因是 RankIC 这个目标奖励"避开输家"——低波动票收益分布窄、很少落进最差
    # 十分位，拉高平均秩相关，但也机械地把自己排除在头部之外（高波动才有厚右尾）。
    # 这是 RankIC 目标和 Top-K 组合之间的固有张力，只能靠 top-weighted 目标解。
    #
    # 注意：之前 topheavy 测出 -0.0370 是**无效结论**（best_ep=0，模型没训练）。
    # 必须在 all_features 解除瓶颈之后重测。
    "feat+top":    dict(monitor="ic", all_features=True, topk_frac=0.5, topk=100,
                        max_epochs=120, patience=20),
    "feat+top+ex": dict(monitor="topk_excess", all_features=True,
                        topk_frac=0.5, topk=100, max_epochs=120, patience=20),

    # topk_frac=0.5 + topk=100 会把一半梯度砸在 2.2% 的股票上（每只被采样约 100 次），
    # 而这批票的收益 93% 是个股特异、大部分不可预测 -> 模型拟合噪声，RankIC 崩到 -0.04。
    # 下面这组把硬约束逐级放松，验证"方向对、强度太猛"这个判断：
    # 如果 IC 随放松单调恢复且头部 IC 有改善，再上 LambdaRank 式连续加权才有依据。
    "feat+t10":    dict(monitor="ic", all_features=True, topk_frac=0.1, topk=100),
    "feat+t20":    dict(monitor="ic", all_features=True, topk_frac=0.2, topk=100),
    "feat+t500":   dict(monitor="ic", all_features=True, topk_frac=0.5, topk=500),
    "feat+t10w":   dict(monitor="ic", all_features=True, topk_frac=0.2, topk=500),

    # ---- 第六梯队：改选型，不改损失 ----
    # 硬采样（topk_frac）的可用窗口只有 0.1 一个点，头部收益 +0.0017 就到顶，
    # 0.2 直接训崩。根因是按**已实现赢家**决定采样分布，学到的是 P(特征|赢家)
    # 而赢家主要是运气，所以那部分梯度是纯噪声。LambdaRank 病根相同，不走。
    # 改用干净的均匀 pairwise + 头部选型判据（见 walkforward.head_hit_rate）。
    "feat+hit":    dict(monitor="hit", all_features=True, topk=100),
    "free+hit":    dict(monitor="hit", all_features=True, agg_mlp=True,
                        d_hidden=128, d_out=64, topk=100),
    "free+hit+t10": dict(monitor="hit", all_features=True, agg_mlp=True,
                         d_hidden=128, d_out=64, topk=100, topk_frac=0.1),

    # ---- 第七梯队：三条突破 RankIC 0.07 天花板的路径 ----
    # 依据：GBDT（完全不同的模型类）用同样 35 个特征也只到 0.067，说明
    # 0.07 是**这批特征**的信息上限，继续调架构无用。三条路分别加信息：
    #   (a) 加数据   —— 见 scripts/extend_panel.py，35 -> ~104 个特征
    #   (b) 加时序   —— seq_len>1 启用 TimeMixer，补上论文式(3) 缺失的时间维
    #   (c) 多种子   —— 见 --seed，分数取秩平均
    "free+seq20":  dict(monitor="ic", all_features=True, agg_mlp=True,
                        d_hidden=128, d_out=64, seq_len=20, batch_days=4),
    "free+seq40":  dict(monitor="ic", all_features=True, agg_mlp=True,
                        d_hidden=128, d_out=64, seq_len=40, batch_days=2),
}

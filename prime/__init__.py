"""PRIME — Beyond Black Boxes: An Energy-Based Unified Framework for
Interpretable Stock Selection (KDD'26) 的 A 股复现。

论文对应关系见各模块 docstring。凡是论文没给的取值，代码里都标了 [论文未给]。
"""

from .config import ABLATIONS, Config, make_config
from .data import Panel, PanelDataset, chronological_split, collate_days, encode_macro, load_panel
from .features import FEATURE_NAMES, FEATURE_SPEC, build_features, group_index, rolling_zscore
from .guardian import RiskGuardian, crash_labels
from .losses import PrimeLoss, pairwise_energy_loss
from .metrics import BacktestResult, backtest, ic_significance, rank_ic
from .model import PRIME, BoundedEnergy, DirectionImportanceGate, EnergyEncoder, MacroModulation, build_model
from .train import evaluate, predict_scores, train

__all__ = [
    "Config", "make_config", "ABLATIONS",
    "Panel", "PanelDataset", "collate_days", "load_panel", "encode_macro",
    "chronological_split",
    "FEATURE_NAMES", "FEATURE_SPEC", "build_features", "rolling_zscore", "group_index",
    "PRIME", "build_model", "DirectionImportanceGate", "BoundedEnergy",
    "EnergyEncoder", "MacroModulation",
    "PrimeLoss", "pairwise_energy_loss",
    "RiskGuardian", "crash_labels",
    "backtest", "BacktestResult", "rank_ic", "ic_significance",
    "train", "evaluate", "predict_scores",
]

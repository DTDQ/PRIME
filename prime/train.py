"""训练循环。论文 4.1: AdamW, lr=1e-4, wd=0.01, cosine + 5 warmup steps。"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import Panel, PanelDataset, chronological_split, collate_days, standardize_macro
from .losses import PrimeLoss
from .metrics import backtest
from .model import build_model


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()}


@torch.no_grad()
def predict_scores(model, panel: Panel, days_idx, cfg: Config) -> np.ndarray:
    """摊回 [T, N]，未覆盖处 NaN。"""
    model.eval()
    out = np.full(panel.valid.shape, np.nan, dtype=np.float32)
    nw = getattr(cfg.train, "num_workers", 0)
    # 见 walkforward.train_fold 的说明：3.14 默认 forkserver 会 pickle 整个面板
    import multiprocessing as _mp
    ctx = _mp.get_context("fork") if nw > 0 else None
    loader = DataLoader(PanelDataset(panel, days_idx), batch_size=cfg.train.batch_days,
                        shuffle=False, collate_fn=collate_days,
                        num_workers=nw, pin_memory=(cfg.train.device == "cuda"),
                        multiprocessing_context=ctx,
                        prefetch_factor=4 if nw > 0 else None)
    for batch in loader:
        days, sid = batch["day"], batch["stock_id"].numpy()
        b = _to_dev(batch, cfg.train.device)
        s = model(b["x"], b["mask"], b["macro"]).float().cpu().numpy()
        m = b["mask"].cpu().numpy()
        for i, t in enumerate(days):
            out[int(t), sid[i][m[i]]] = s[i][m[i]]
    return out


def evaluate(model, panel: Panel, days_idx, cfg: Config, k: int = 50):
    scores = predict_scores(model, panel, days_idx, cfg)
    return backtest(scores, panel.fwd_ret, panel.valid, panel.days, days_idx,
                    k=k, horizon=panel.horizon), scores


def train(panel: Panel, cfg: Config, verbose: bool = True) -> dict:
    set_seed(cfg.train.seed)
    dev = cfg.train.device
    if dev == "cuda" and not torch.cuda.is_available():
        dev = cfg.train.device = "cpu"
        if verbose:
            print("[warn] CUDA 不可用，回退 CPU")

    days = panel.usable_days()
    tr, va, te = chronological_split(days, cfg.data.train_frac, cfg.data.val_frac,
                                     max(cfg.train.embargo, panel.horizon))
    standardize_macro(panel, int(tr[-1]) + 1)      # 只用训练段统计量

    cfg.data.n_features = panel.features.shape[2]
    cfg.data.d_macro = panel.macro.shape[1]
    model = build_model(cfg, panel.feature_names, panel.group_idx).to(dev)
    criterion = PrimeLoss(cfg).to(dev)

    loader = DataLoader(PanelDataset(panel, tr), batch_size=cfg.train.batch_days,
                        shuffle=True, collate_fn=collate_days, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    total_steps = max(1, len(loader)) * cfg.train.max_epochs
    warm = cfg.train.warmup_steps

    def lr_at(step):
        if step < warm:
            return (step + 1) / max(warm, 1)
        p = (step - warm) / max(total_steps - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = cfg.train.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if verbose:
        print(f"params={model.n_params():,}  组={model.active}  "
              f"天数 train/val/test = {len(tr)}/{len(va)}/{len(te)}  "
              f"early stop on val {cfg.train.monitor}", flush=True)

    best, best_state, best_ep, bad = -math.inf, None, -1, 0
    history = []
    for ep in range(cfg.train.max_epochs):
        model.train()
        t0, tot, nb, diag = time.time(), 0.0, 0, {}
        for batch in loader:
            b = _to_dev(batch, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                res = model(b["x"], b["mask"], b["macro"], return_aux=True)
            # loss 一律 fp32：pairwise softplus / 方差在 fp16 下不稳
            out = criterion(res.scores.float(), b["y"], b["mask"], res.aux)
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(out["loss"].detach()); nb += 1
            for k_ in ("l_pair", "fric_share", "l_heat", "var_alpha", "l_dir"):
                if k_ in out:
                    diag[k_] = diag.get(k_, 0.0) + float(out[k_])

        val, _ = evaluate(model, panel, va, cfg, k=cfg.loss.topk)
        rec = {"epoch": ep, "loss": tot / max(nb, 1),
               **{k_: v / max(nb, 1) for k_, v in diag.items()},
               "val_arr": val.arr, "val_ic": val.ic, "val_excess": val.excess,
               "val_sharpe": val.sharpe}
        history.append(rec)
        if verbose:
            extra = " ".join(f"{k_}={v/max(nb,1):.3f}" for k_, v in diag.items())
            print(f"  ep{ep:03d} loss={tot/max(nb,1):.4f}  val {val}  {extra}  "
                  f"({time.time()-t0:.1f}s)", flush=True)

        cur = {"topk_excess": val.excess, "ic": val.ic, "sharpe": val.sharpe}[cfg.train.monitor]
        if np.isfinite(cur) and cur > best:
            best, best_ep, bad = cur, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.train.patience:
                if verbose:
                    print(f"  early stop @ep{ep} (best ep{best_ep}, "
                          f"val {cfg.train.monitor}={best:+.4f})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "best_epoch": best_ep, "best_val": best,
            "history": history, "splits": (tr, va, te)}

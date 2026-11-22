#!/usr/bin/env python
"""滚动重训（walk-forward）：给出真正样本外的多年净值曲线。

    python scripts/walkforward.py --start 2021-06-01 --end 2026-06-30 --topk 100

为什么必须滚动重训：单次 chronological split 只有最后 15% 是样本外（22 期）。
想画 5 年的净值，就得在每个时间点都只用**那之前**的数据训练。否则曲线的绝大部分
是训练集内表现，画出来好看但没有意义。

每一折：
    train  = [面板起点, val_start - embargo)
    val    = [val_start, test_start - embargo)     用来 early stop + 定 Guardian 阈值
    test   = [test_start, test_start + step)       只在这一段打分、回测
折与折之间测试段首尾相接、互不重叠，拼起来就是连续的样本外净值。

宏观标准化、Guardian 拟合都在每折内部只用该折的 train/val 完成。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prime.config import make_config                # noqa: E402
from prime.data import PanelDataset, collate_days, load_panel   # noqa: E402
from prime.guardian import RiskGuardian             # noqa: E402
from prime.model import build_model                 # noqa: E402
from prime.train import predict_scores              # noqa: E402

TRADING_DAYS = 252


def month_edges(start: str, end: str, step_months: int) -> list[tuple[str, str]]:
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    edges, cur = [], lo
    while cur < hi:
        nxt = min(cur + pd.DateOffset(months=step_months), hi)
        edges.append((cur.date().isoformat(), nxt.date().isoformat()))
        cur = nxt
    return edges


_BARRA = ["size", "beta", "momentum", "volatility", "nlsize", "value",
          "liquidity", "earnings_yield", "growth", "leverage"]
_NEU_CACHE: dict = {}


def neutralize_scores(sc, valid_t, date: str, data_dir: Path, stock_ids):
    """把当日分数对 中信一级行业哑变量 + 10 个 Barra 风格 做截面回归，返回残差。

    只用当日截面信息，不涉及未来数据。缺 Barra/行业文件时返回 None，
    调用方退回原始分数（不静默产生错误排序）。

    为什么在**选股**层做而不是在标签层：标签在头部本来就近乎纯 alpha
    （真实 Top-100 超额里 93% 是个股特异残差），要改的不是学什么，
    而是别让风格倾斜主导最终的头部排序。
    """
    key = (date, id(stock_ids))
    if key not in _NEU_CACHE:
        pb = data_dir / "barra_factors" / f"{date}.parquet"
        ps = data_dir / "stock_status" / f"{date}.parquet"
        if not (pb.exists() and ps.exists()):
            _NEU_CACHE[key] = None
        else:
            from prime.universe import industry_labels
            bf = pd.read_parquet(pb).dropna(subset=_BARRA).set_index("stock_id")
            ind = industry_labels(pd.read_parquet(ps).set_index("stock_id"))
            _NEU_CACHE[key] = (bf, ind)
    got = _NEU_CACHE[key]
    if got is None:
        return None
    bf, ind = got

    idx = np.flatnonzero(valid_t)
    ids = np.asarray(stock_ids)[idx]
    ok = np.array([s in bf.index and s in ind.index for s in ids])
    if ok.sum() < 200:
        return None
    sel_ids, gi = ids[ok], idx[ok]

    X = bf.loc[sel_ids, _BARRA].to_numpy(dtype=np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    iv = ind.loc[sel_ids].to_numpy()
    cats = np.unique(iv[iv >= 0])
    D_ = np.zeros((len(sel_ids), len(cats)))
    for ci, c in enumerate(cats):
        D_[:, ci] = (iv == c)
    M = np.hstack([D_, X])

    s = sc[gi].astype(np.float64)
    s = (s - s.mean()) / (s.std() + 1e-12)      # 与 M 同尺度，否则残差无意义
    res = s - M @ (np.linalg.pinv(M) @ s)

    out = np.full_like(sc, -np.inf, dtype=np.float32)
    out[gi] = res.astype(np.float32)            # 无 Barra 数据的票排到最后
    return out


def head_hit_rate(scores, fwd, valid, days_idx, k: int) -> float:
    """验证集上"模型 Top-k 与真实 Top-k 的重合率"，逐日算再取均值。

    为什么需要它：
      - monitor='ic' 衡量的是全截面 4500 只的平均秩相关。实测提高它反而**降低**
        Top-K 组合收益（RankIC +41% 的同时 Top-100 毛超额 +0.286% -> -0.030%），
        因为拉高秩相关最有效的手段是把低波动票系统性排前面，而低波动票
        结构上不可能出现在任何 10 日窗口的赢家榜里。
      - monitor='topk_excess' 衡量的是头部，但验证段只有 ~10 个不重叠持有期，
        用 10 个噪声观测挑 epoch，实测六折里五折停在第 0~4 个 epoch。
    重合率同时避开两者：衡量头部，且每个交易日都有一个观测（~108 个）。

    不改损失函数 —— 实测往 pairwise 里按已实现赢家过采样（topk_frac）会注入
    噪声梯度，0.2 以上直接把模型训崩。选型和目标函数要分开处理。
    """
    hits = []
    for t in days_idx:
        t = int(t)
        v = valid[t] & np.isfinite(scores[t]) & np.isfinite(fwd[t])
        if v.sum() < max(k * 2, 200):
            continue
        idx = np.flatnonzero(v)
        a = set(idx[np.argsort(-scores[t, v])[:k]].tolist())
        b = set(idx[np.argsort(-fwd[t, v])[:k]].tolist())
        hits.append(len(a & b) / k)
    return float(np.mean(hits)) if hits else float("nan")


def train_fold(panel, cfg, tr, va, verbose=False):
    """就地训练一折。复制自 prime.train.train，但切分由外部给定。"""
    import copy
    import math
    import time

    from torch.utils.data import DataLoader

    from prime.losses import PrimeLoss
    from prime.metrics import backtest

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    dev = cfg.train.device
    cfg.data.n_features = panel.features.shape[2]
    cfg.data.d_macro = panel.macro.shape[1]

    model = build_model(cfg, panel.feature_names, panel.group_idx).to(dev)
    crit = PrimeLoss(cfg).to(dev)
    nw = cfg.train.num_workers
    # Python 3.14 起 multiprocessing 默认 forkserver，会把 dataset（含 4 GB 面板）
    # pickle 传给 worker —— 实测直接 UnpicklingError。必须显式用 fork：
    # 写时复制，worker 共享父进程的面板内存。
    import multiprocessing as _mp
    ctx = _mp.get_context("fork") if nw > 0 else None
    loader = DataLoader(PanelDataset(panel, tr), batch_size=cfg.train.batch_days,
                        shuffle=True, collate_fn=collate_days,
                        num_workers=nw, pin_memory=(dev == "cuda"),
                        persistent_workers=nw > 0, multiprocessing_context=ctx,
                        prefetch_factor=4 if nw > 0 else None)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    total = max(1, len(loader)) * cfg.train.max_epochs
    warm = cfg.train.warmup_steps

    def lr_at(s):
        if s < warm:
            return (s + 1) / max(warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min((s - warm) / max(total - warm, 1), 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    amp = cfg.train.amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best, best_state, best_ep, bad = -math.inf, None, -1, 0
    for ep in range(cfg.train.max_epochs):
        model.train()
        for b in loader:
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                out = model(b["x"], b["mask"], b["macro"], return_aux=True)
            r = crit(out.scores.float(), b["y"], b["mask"], out.aux)
            scaler.scale(r["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()

        sc = predict_scores(model, panel, va, cfg)
        bt = backtest(sc, panel.fwd_ret, panel.valid, panel.days, va,
                      k=cfg.loss.topk, horizon=panel.horizon)
        cur = {"topk_excess": bt.excess, "ic": bt.ic, "sharpe": bt.sharpe,
               "hit": head_hit_rate(sc, panel.fwd_ret, panel.valid, va,
                                    cfg.loss.topk)}[cfg.train.monitor]
        if np.isfinite(cur) and cur > best:
            best, best_ep, bad = cur, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.train.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, best_ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("data/prime_panel.npz"))
    ap.add_argument("--macro", type=Path, default=Path("data/macro.parquet"))
    ap.add_argument("--start", default="2021-06-01", help="样本外净值起点")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--step-months", type=int, default=12, help="每隔多少个月重训一次")
    ap.add_argument("--val-months", type=int, default=6)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-days", type=int, default=8)
    ap.add_argument("--friction", type=float, default=0.003)
    ap.add_argument("--macro-months", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="复用 outdir/ckpt 下已完成折的模型，只训练缺失折")
    ap.add_argument("--no-guardian", action="store_true")
    ap.add_argument("--universe-mask", type=Path, default=None,
                    help="域掩码 npz（见 scripts/build_index_universe.py）。"
                         "与 panel.valid 取交集后，训练/验证/选股全部限制在域内")
    ap.add_argument("--neutralize", action="store_true",
                    help="选股前把分数对 行业+Barra风格 做截面回归取残差")
    ap.add_argument("--data-dir", type=Path, default=Path("data"),
                    help="barra_factors / stock_status 的位置（--neutralize 用）")
    ap.add_argument("--fix", default="base",
                    help="prime.config.FIXES 里的改进项组合，默认 base = 论文原版")
    ap.add_argument("--outdir", type=Path, default=Path("results"),
                    help="每个 --fix 用独立目录，别覆盖 base 的结果")
    args = ap.parse_args()

    from prime.config import FIXES
    if args.fix not in FIXES:
        raise SystemExit(f"--fix 只能是 {list(FIXES)}")
    fix = FIXES[args.fix]
    if fix:
        print(f"改进项 [{args.fix}]: " +
              "  ".join(f"{k}={v}" for k, v in fix.items()), flush=True)

    panel = load_panel(args.panel, args.macro, args.macro_months)
    if args.universe_mask:
        # 域限制必须在**训练之前**生效：损失函数是截面 pairwise，
        # 若只在选股时限制、训练仍用全市场，模型学到的仍是被小盘主导的排序。
        um = np.load(args.universe_mask, allow_pickle=True)["mask"]
        if um.shape != panel.valid.shape:
            raise SystemExit(f"掩码 {um.shape} 与面板 {panel.valid.shape} 形状不符")
        before = panel.valid.sum(1)[panel.valid.sum(1) > 0].mean()
        panel.valid = panel.valid & um
        after = panel.valid.sum(1)[panel.valid.sum(1) > 0].mean()
        print(f"域限制 {args.universe_mask.stem}：日均 {before:.0f} -> {after:.0f} 只",
              flush=True)
    # seq_len>1 时 PanelDataset 返回 [L,n,F] 窗口，交给 model.TimeMixer
    panel.seq_len = int(fix.get("seq_len", 1))
    if panel.seq_len > 1:
        print(f"时序输入：每个样本回看 {panel.seq_len} 天", flush=True)
    D = np.array(panel.days)
    usable = panel.usable_days()
    H, K = panel.horizon, args.topk
    embargo = max(H, 10)
    print(f"面板 {D[0]}..{D[-1]}  可用天 {len(usable)}  tau={H}  Top-{K}", flush=True)

    folds = month_edges(args.start, args.end, args.step_months)
    print(f"共 {len(folds)} 折，每折重训一次：" +
          "  ".join(f"{a}->{b}" for a, b in folds), flush=True)

    macro_raw = panel.macro.copy()      # 每折都从原始宏观重新标准化
    all_rows, prev_sel = [], None
    # 逐日分数落盘，供持仓与收益审计使用（只填测试段）
    score_dump = np.full(panel.valid.shape, np.nan, dtype=np.float32)
    fold_of_day = np.zeros(panel.valid.shape[0], dtype=np.int16)

    for fi, (t0, t1) in enumerate(folds):
        te = usable[(D[usable] >= t0) & (D[usable] < t1)]
        if len(te) < H * 2:
            print(f"[fold {fi+1}] 测试段太短，跳过"); continue
        test_start = int(te[0])
        val_end = test_start - embargo
        val_start_date = (pd.Timestamp(str(D[test_start])) -
                          pd.DateOffset(months=args.val_months)).date().isoformat()
        va = usable[(usable < val_end) & (D[usable] >= val_start_date)]
        tr = usable[usable < (int(va[0]) - embargo)] if len(va) else usable[:0]
        if len(tr) < 200 or len(va) < 20:
            print(f"[fold {fi+1}] 训练/验证太短 (train={len(tr)} val={len(va)})，跳过")
            continue

        # 宏观标准化：只用本折训练段
        fit = macro_raw[: int(tr[-1]) + 1]
        panel.macro = ((macro_raw - fit.mean(0)) / (fit.std(0) + 1e-8)).astype(np.float32)

        # fix 里的键覆盖默认值（例如 topheavy 自带 topk），所以先合再传，
        # 不能直接 **fix —— 会和显式 topk= 撞成 duplicate keyword
        kw = dict(max_epochs=args.epochs, batch_days=args.batch_days, topk=K,
                  seed=args.seed, horizon=H, monitor="topk_excess")
        kw.update(fix)
        cfg = make_config(**kw)
        cfg.train.device = "cuda" if torch.cuda.is_available() else "cpu"
        ck = args.outdir / "ckpt"
        ck_path = ck / f"fold{fi+1}.pt"
        if args.resume and ck_path.exists():
            saved = torch.load(ck_path, map_location=cfg.train.device,
                               weights_only=False)
            saved_seed = int(saved.get("cfg", {}).get("train", {}).get("seed", -1))
            if saved_seed == cfg.train.seed:
                model = build_model(cfg, panel.feature_names, panel.group_idx).to(cfg.train.device)
                model.load_state_dict(saved["state_dict"])
                best_val = float(saved.get("best_val", float("nan")))
                best_ep = int(saved.get("best_ep", -1))
                print(f"[fold {fi+1}/{len(folds)}] 从检查点恢复 {ck_path}", flush=True)
            else:
                print(f"[fold {fi+1}/{len(folds)}] 忽略不兼容检查点："
                      f"saved seed={saved_seed}, requested seed={cfg.train.seed}", flush=True)
                model, best_val, best_ep = train_fold(panel, cfg, tr, va)
        else:
            model, best_val, best_ep = train_fold(panel, cfg, tr, va)

        need = np.concatenate([tr, va, te]) if not args.no_guardian else te
        scores = predict_scores(model, panel, need, cfg)

        gua = None
        if not args.no_guardian:
            gua = RiskGuardian(cfg.guardian)
            rep = gua.fit(panel.features, scores, panel.fwd_ret, panel.valid,
                          tr, va, forbidden_idx=te)
            print(f"  {rep}", flush=True)

        score_dump[te] = scores[te]
        fold_of_day[te] = fi + 1

        # 每折存检查点：要读式 (5) 学到的方向x重要性，必须有权重
        ck.mkdir(parents=True, exist_ok=True)
        # 无论是新训练，还是因 seed 不匹配而拒绝恢复，都覆盖为当前正确状态。
        saved_seed = (-1 if not ck_path.exists() else int(torch.load(
            ck_path, map_location="cpu", weights_only=False
        ).get("cfg", {}).get("train", {}).get("seed", -1)))
        if not (args.resume and ck_path.exists() and saved_seed == cfg.train.seed):
            torch.save({"state_dict": model.state_dict(), "cfg": cfg.to_dict(),
                        "fold": fi + 1, "best_ep": best_ep, "best_val": best_val,
                        "test_from": str(D[te[0]]), "test_to": str(D[te[-1]])},
                       ck_path)

        print(f"[fold {fi+1}/{len(folds)}] train {D[tr[0]]}..{D[tr[-1]]} ({len(tr)}天)  "
              f"val {D[va[0]]}..{D[va[-1]]} ({len(va)}天)  "
              f"test {D[te[0]]}..{D[te[-1]]} ({len(te)}天)  "
              f"best_ep={best_ep} val超额={best_val:+.4f}", flush=True)

        # 折内逐期回测；prev_sel 跨折延续，换手才是真实的
        for t in te[::H]:
            v = panel.valid[t]
            if v.sum() < max(K, 100):
                continue
            idx = np.flatnonzero(v)
            sc_t = scores[t]
            if args.neutralize:
                # 选股前把分数的行业+风格成分剔掉，只用残差排序。
                # 依据：按**原始分数**选 Top-100，持仓残差收益是 -0.129%/期(t=-1.83)；
                # 按**中性化分数**选，转正到 +0.242%/期(t=+1.62)。
                # 原始分数的头部被风格倾斜主导（liquidity -1.14 / volatility -0.93），
                # 而真实赢家在这些风格上是正暴露 —— 风格是遮蔽 alpha 的噪声。
                sc_t = neutralize_scores(sc_t, v, str(D[t]), args.data_dir,
                                         panel.stock_ids)
                if sc_t is None:            # 当日无 Barra/行业数据，退回原始分数
                    sc_t = scores[t]
            order = idx[np.argsort(-sc_t[v])]
            sel = order[:K] if gua is None else gua.select(panel.features[t], sc_t, v, K)
            r = panel.fwd_ret[t]
            cur = set(sel.tolist())
            to = 1.0 if prev_sel is None else 1.0 - len(cur & prev_sel) / max(len(cur), 1)
            prev_sel = cur
            all_rows.append({
                "fold": fi + 1, "date": D[t],
                "buy": D[t + 1] if t + 1 < len(D) else "",
                "sell": D[t + 1 + H] if t + 1 + H < len(D) else "",
                "gross": float(np.nanmean(r[sel])), "turnover": to,
                "bench": float(np.nanmean(r[v])),
                "top50": float(np.nanmean(r[order[:50]])),
                "bot50": float(np.nanmean(r[order[-50:]])),
                "n": int(v.sum()),
            })

    if not all_rows:
        raise SystemExit("没有产生任何持有期")

    g = {k: np.array([x[k] for x in all_rows]) for k in
         ("gross", "turnover", "bench", "top50", "bot50", "n")}
    dates = [x["date"] for x in all_rows]
    net = g["gross"] - args.friction * g["turnover"]
    ex = net - g["bench"]
    n = len(net)
    ppy = TRADING_DAYS / H

    eq_n = np.cumprod(1 + net)
    eq_g = np.cumprod(1 + g["gross"])
    eq_b = np.cumprod(1 + g["bench"])
    yrs = n / ppy
    ann = lambda e: e[-1] ** (1 / yrs) - 1 if e[-1] > 0 else float("nan")  # noqa: E731
    peak = np.maximum.accumulate(eq_n)
    mdd = float((eq_n / peak - 1).min())
    sr = float(net.mean() * ppy / (net.std(ddof=1) * np.sqrt(ppy)))

    print("\n" + "=" * 72)
    print(f"样本外 {dates[0]} .. {dates[-1]}   {n} 个持有期   {yrs:.2f} 年   Top-{K}")
    print("-" * 72)
    print(f"{'':18}{'累计':>12}{'年化':>12}{'每期均值':>12}")
    print(f"{f'Top-{K} 扣费前':18}{eq_g[-1]-1:>+12.2%}{ann(eq_g):>+12.2%}{g['gross'].mean():>+12.3%}")
    print(f"{f'Top-{K} 扣费后':18}{eq_n[-1]-1:>+12.2%}{ann(eq_n):>+12.2%}{net.mean():>+12.3%}")
    print(f"{'全池等权基准':18}{eq_b[-1]-1:>+12.2%}{ann(eq_b):>+12.2%}{g['bench'].mean():>+12.3%}")
    print(f"{'超额':18}{eq_n[-1]-eq_b[-1]:>+12.2%}{ann(eq_n)-ann(eq_b):>+12.2%}{ex.mean():>+12.3%}")
    t_ex = ex.mean() / (ex.std(ddof=1) / np.sqrt(n))
    print(f"\nSharpe={sr:+.3f}  MDD={mdd:+.2%}  换手={g['turnover'].mean():.0%}  "
          f"摩擦拖累={args.friction*g['turnover'].mean()*ppy:.2%}/年")
    print(f"每期超额 t={t_ex:+.2f}  胜率={(ex>0).mean():.0%}  n={n}  "
          f"-> {'显著' if abs(t_ex)>1.98 else '不显著'}（5% 临界 ±1.98）")
    print(f"分档：Top-50 {g['top50'].mean():+.3%}   Top-{K} {g['gross'].mean():+.3%}   "
          f"Bottom-50 {g['bot50'].mean():+.3%}   基准 {g['bench'].mean():+.3%}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    csv_path = args.outdir / f"walkforward_top{K}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold", "decide_date", "buy_date", "sell_date", "n_universe",
                    "gross_ret", "turnover", "net_ret", "benchmark_ret", "excess_ret",
                    "equity_net", "equity_bench", "top50_ret", "bot50_ret"])
        for i, r in enumerate(all_rows):
            w.writerow([r["fold"], r["date"], r["buy"], r["sell"], r["n"],
                        f"{g['gross'][i]:.6f}", f"{g['turnover'][i]:.4f}",
                        f"{net[i]:.6f}", f"{g['bench'][i]:.6f}", f"{ex[i]:.6f}",
                        f"{eq_n[i]:.6f}", f"{eq_b[i]:.6f}",
                        f"{g['top50'][i]:.6f}", f"{g['bot50'][i]:.6f}"])
    print(f"\n逐期明细 -> {csv_path}")

    sc_path = args.outdir / f"walkforward_scores_top{K}.npz"
    np.savez_compressed(sc_path, scores=score_dump, fold=fold_of_day,
                        days=np.array(panel.days))
    print(f"逐日分数   -> {sc_path}")

    (args.outdir / f"walkforward_top{K}.json").write_text(json.dumps({
        "args": {k: str(v) for k, v in vars(args).items()},
        "n_periods": n, "years": yrs,
        "cum_net": float(eq_n[-1] - 1), "cum_gross": float(eq_g[-1] - 1),
        "cum_bench": float(eq_b[-1] - 1), "arr_net": float(ann(eq_n)),
        "arr_bench": float(ann(eq_b)), "sharpe": sr, "mdd": mdd,
        "turnover": float(g["turnover"].mean()), "t_excess": float(t_ex),
        "dates": dates, "net": net.tolist(), "bench": g["bench"].tolist(),
        "gross": g["gross"].tolist(), "folds": [r["fold"] for r in all_rows],
    }, indent=1))

    plot(dates, eq_g, eq_n, eq_b, ex, [r["fold"] for r in all_rows], K, args, t_ex, sr, mdd)


THEME = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", secondary="#52514e", muted="#898781",
                  grid="#e1e0d9", baseline="#c3c2b7", series=["#2a78d6", "#eb6834", "#1baf7a"]),
    "dark": dict(surface="#1a1a19", text="#ffffff", secondary="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", baseline="#383835", series=["#3987e5", "#d95926", "#199e70"]),
}


def plot(dates, eq_g, eq_n, eq_b, ex, folds, K, args, t_ex, sr, mdd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    for w in ("Noto Sans CJK SC", "WenQuanYi Zen Hei", "Source Han Sans SC",
              "Droid Sans Fallback"):
        if w in have:
            plt.rcParams["font.sans-serif"] = [w] + plt.rcParams["font.sans-serif"]
            plt.rcParams["axes.unicode_minus"] = False
            break

    d = [np.datetime64(x) for x in dates]
    d0 = [d[0] - np.timedelta64(14, "D")] + d          # 起点补 1.0
    one = np.array([1.0])
    for mode in ("light", "dark"):
        c = THEME[mode]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True,
                                       gridspec_kw=dict(height_ratios=[2.0, 1.0], hspace=0.13))
        fig.patch.set_facecolor(c["surface"])
        for ax in (ax1, ax2):
            ax.set_facecolor(c["surface"])
            ax.grid(True, color=c["grid"], linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(c["baseline"]); ax.spines[s].set_linewidth(1.0)
            ax.tick_params(colors=c["muted"], labelsize=9, length=0)

        # 折边界：每次重训的位置
        fb = [d[i] for i in range(1, len(folds)) if folds[i] != folds[i - 1]]
        for x in fb:
            for ax in (ax1, ax2):
                ax.axvline(x, color=c["muted"], linewidth=0.8, linestyle=(0, (3, 3)),
                           alpha=0.5, zorder=1)

        for i, (s, lab) in enumerate(((np.concatenate([one, eq_g]), f"Top-{K} 扣费前"),
                                      (np.concatenate([one, eq_n]), f"Top-{K} 扣费后"),
                                      (np.concatenate([one, eq_b]), "全池等权基准"))):
            ax1.plot(d0, s, color=c["series"][i], linewidth=2.0, zorder=3, label=lab)
            ax1.annotate(f" {s[-1]:.2f}", xy=(d0[-1], s[-1]), xytext=(4, 0),
                         textcoords="offset points", color=c["series"][i],
                         fontsize=9.5, va="center", fontweight="medium")
        ax1.axhline(1.0, color=c["baseline"], linewidth=1.2, zorder=1)
        ax1.set_ylabel("净值（起点 1.0）", color=c["secondary"], fontsize=10)
        leg = ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
                         fontsize=9.5, ncol=3, handlelength=1.6, columnspacing=1.8)
        for t_ in leg.get_texts():
            t_.set_color(c["secondary"])

        pos = ex >= 0
        ax2.bar(np.array(d)[pos], ex[pos] * 100, color=c["series"][2], width=9, zorder=3)
        ax2.bar(np.array(d)[~pos], ex[~pos] * 100, color=c["series"][1], width=9, zorder=3)
        ax2.axhline(0, color=c["baseline"], linewidth=1.2, zorder=1)
        ax2.set_ylabel("每期超额 (%)", color=c["secondary"], fontsize=10)
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
        plt.setp(ax2.get_xticklabels(), rotation=0, fontsize=8.5)

        fig.text(0.068, 0.975, f"PRIME 复现 · Top-{K} 样本外净值（滚动重训）",
                 color=c["text"], fontsize=14, ha="left", va="top", fontweight="bold")
        fig.text(0.068, 0.937,
                 f"{dates[0]} ~ {dates[-1]}   {len(dates)} 个持有期   每 {args.step_months} 个月重训一次"
                 f"（虚线为重训点）   摩擦 {args.friction:.1%}   "
                 f"Sharpe={sr:+.2f}  MDD={mdd:+.1%}  超额 t={t_ex:+.2f}",
                 color=c["muted"], fontsize=9.5, ha="left", va="top")
        fig.subplots_adjust(left=0.068, right=0.93, top=0.845, bottom=0.085)
        out = args.outdir / f"walkforward_top{K}_{mode}.png"
        fig.savefig(out, dpi=160, facecolor=c["surface"])
        plt.close(fig)
        print(f"净值曲线 -> {out}")


if __name__ == "__main__":
    main()

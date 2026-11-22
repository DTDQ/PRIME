#!/usr/bin/env python
"""Export every ext16_2101 rebalance cross-section into a self-contained ZIP.

The archive contains both the raw model ranking and the Risk Guardian's actual
Top-100 selection.  Guardian state was not serialized by walkforward.py, so it
is deterministically rebuilt from the saved fold checkpoints and the original
train/validation slices.  The reconstructed holdings are checked against each
period's saved gross return before the archive is written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prime.config import Config
from prime.data import load_panel
from prime.guardian import RiskGuardian
from prime.model import build_model
from prime.train import predict_scores
from scripts.walkforward import month_edges


def config_from_dict(raw: dict) -> Config:
    cfg = Config()
    for section in ("data", "model", "loss", "guardian", "train"):
        target = getattr(cfg, section)
        for key, value in raw.get(section, {}).items():
            if hasattr(target, key):
                setattr(target, key, value)
    return cfg


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_text(rows: list[list[object]]) -> bytes:
    out = io.StringIO(newline="")
    w = csv.writer(out, lineterminator="\n")
    w.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path("results/ext16_2101"))
    ap.add_argument("--panel", type=Path, default=Path("data/prime_panel_ext16.npz"))
    ap.add_argument("--macro", type=Path, default=Path("data/macro.parquet"))
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/ext16_2101_all_stock_rankings_20210104_20260721.zip"),
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run_json = args.run_dir / "walkforward_top100.json"
    period_csv = args.run_dir / "walkforward_top100.csv"
    score_file = args.run_dir / "walkforward_scores_top100.npz"
    run = json.loads(run_json.read_text())
    run_args = run["args"]
    periods = list(csv.DictReader(period_csv.open(newline="")))
    period_by_date = {r["decide_date"]: r for r in periods}

    print("Loading panel and stored out-of-sample scores...", flush=True)
    panel = load_panel(args.panel, args.macro, int(run_args["macro_months"]))
    days = np.asarray(panel.days)
    day_to_i = {d: i for i, d in enumerate(panel.days)}
    dumped = np.load(score_file, allow_pickle=True)
    raw_scores = dumped["scores"]
    dumped_folds = dumped["fold"]
    if raw_scores.shape != panel.valid.shape:
        raise SystemExit(f"score/panel shape mismatch: {raw_scores.shape} vs {panel.valid.shape}")

    usable = panel.usable_days()
    horizon = panel.horizon
    topk = int(run_args["topk"])
    embargo = max(horizon, 10)
    macro_raw = panel.macro.copy()

    guardian_prob: dict[str, np.ndarray] = {}
    guardian_pass: dict[str, np.ndarray] = {}
    actual_top100: dict[str, set[int]] = {}
    fold_reports: list[dict] = []
    max_score_diff = 0.0
    max_return_diff = 0.0

    folds = month_edges(run_args["start"], run_args["end"], int(run_args["step_months"]))
    for fi, (test_from, test_to) in enumerate(folds, start=1):
        te = usable[(days[usable] >= test_from) & (days[usable] < test_to)]
        if len(te) < horizon * 2:
            continue
        test_start = int(te[0])
        val_end = test_start - embargo
        val_start_date = (
            pd.Timestamp(str(days[test_start]))
            - pd.DateOffset(months=int(run_args["val_months"]))
        ).date().isoformat()
        va = usable[(usable < val_end) & (days[usable] >= val_start_date)]
        tr = usable[usable < (int(va[0]) - embargo)] if len(va) else usable[:0]

        ckpt_path = args.run_dir / "ckpt" / f"fold{fi}.pt"
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = config_from_dict(saved["cfg"])
        cfg.train.device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
        cfg.data.n_features = panel.features.shape[2]
        cfg.data.d_macro = panel.macro.shape[1]
        panel.seq_len = int(cfg.data.seq_len)

        fit = macro_raw[: int(tr[-1]) + 1]
        panel.macro = ((macro_raw - fit.mean(0)) / (fit.std(0) + 1e-8)).astype(np.float32)

        model = build_model(cfg, panel.feature_names, panel.group_idx).to(cfg.train.device)
        model.load_state_dict(saved["state_dict"])
        need = np.concatenate([tr, va, te])
        print(
            f"fold {fi}/{len(folds)}: inference {len(need)} days on {cfg.train.device}; "
            f"fit Guardian on {len(tr)} train + {len(va)} validation days",
            flush=True,
        )
        scores = predict_scores(model, panel, need, cfg)
        both = np.isfinite(scores[te]) & np.isfinite(raw_scores[te])
        score_diff = float(np.max(np.abs(scores[te][both] - raw_scores[te][both])))
        max_score_diff = max(max_score_diff, score_diff)
        if score_diff > 2e-5:
            raise SystemExit(f"fold {fi}: reconstructed scores differ by {score_diff}")

        guardian = RiskGuardian(cfg.guardian)
        report = guardian.fit(
            panel.features,
            scores,
            panel.fwd_ret,
            panel.valid,
            tr,
            va,
            forbidden_idx=te,
        )
        fold_reports.append(
            {
                "fold": fi,
                "test_from": str(days[te[0]]),
                "test_to": str(days[te[-1]]),
                "theta": report.theta,
                "precision": report.precision,
                "recall": report.recall,
                "f1": report.f1,
                "score_reconstruction_max_abs_diff": score_diff,
            }
        )

        for date, row in period_by_date.items():
            if int(row["fold"]) != fi:
                continue
            t = day_to_i[date]
            valid_t = panel.valid[t] & np.isfinite(raw_scores[t])
            idx = np.flatnonzero(valid_t)
            x = np.column_stack([panel.features[t, valid_t], raw_scores[t, valid_t]])
            prob = guardian.clf.predict_proba(x)[:, 1].astype(np.float32)
            p_full = np.full(len(panel.stock_ids), np.nan, dtype=np.float32)
            p_full[idx] = prob
            pass_full = np.zeros(len(panel.stock_ids), dtype=bool)
            pass_full[idx] = prob < report.theta
            selected = guardian.select(panel.features[t], raw_scores[t], valid_t, topk)

            guardian_prob[date] = p_full
            guardian_pass[date] = pass_full
            actual_top100[date] = set(map(int, selected))

            reconstructed = float(np.nanmean(panel.fwd_ret[t, selected]))
            saved_return = float(row["gross_ret"])
            return_diff = abs(reconstructed - saved_return)
            max_return_diff = max(max_return_diff, return_diff)
            if return_diff > 5.1e-7:
                raise SystemExit(
                    f"{date}: reconstructed gross return {reconstructed:.9f} "
                    f"!= saved {saved_return:.9f} (diff {return_diff:.3g})"
                )

        del scores, model, guardian
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(actual_top100) != len(periods):
        raise SystemExit(f"rebalance count mismatch: rebuilt {len(actual_top100)} vs saved {len(periods)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    header = [
        "decide_date",
        "buy_date",
        "sell_date",
        "fold",
        "stock_id",
        "eligible",
        "raw_score",
        "raw_rank",
        "raw_top100",
        "guardian_crash_probability",
        "guardian_pass",
        "actual_top100",
    ]

    print(f"Writing {len(periods)} rebalance cross-sections to {args.out}...", flush=True)
    summary_rows = [[
        "fold",
        "decide_date",
        "buy_date",
        "sell_date",
        "n_universe",
        "raw_actual_top100_overlap",
        "turnover",
        "gross_ret",
        "net_ret",
    ]]

    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        combined_buffer = io.StringIO(newline="")
        combined_writer = csv.writer(combined_buffer, lineterminator="\n")
        combined_writer.writerow(header)

        for num, row in enumerate(periods, start=1):
            date = row["decide_date"]
            t = day_to_i[date]
            eligible = panel.valid[t] & np.isfinite(raw_scores[t])
            idx = np.flatnonzero(eligible)
            order = idx[np.argsort(-raw_scores[t, idx], kind="stable")]
            rank = np.zeros(len(panel.stock_ids), dtype=np.int32)
            rank[order] = np.arange(1, len(order) + 1, dtype=np.int32)
            raw_top = set(map(int, order[:topk]))
            actual = actual_top100[date]
            prob = guardian_prob[date]
            passed = guardian_pass[date]

            # Ranked names first, followed by non-eligible master names.  This keeps
            # every date at exactly N rows while making the CSV pleasant to inspect.
            ineligible = np.flatnonzero(~eligible)
            all_order = np.concatenate([order, ineligible])
            date_rows = [header]
            for j in all_order:
                is_eligible = bool(eligible[j])
                rec = [
                    date,
                    row["buy_date"],
                    row["sell_date"],
                    int(row["fold"]),
                    panel.stock_ids[j],
                    int(is_eligible),
                    f"{float(raw_scores[t, j]):.9g}" if is_eligible else "",
                    int(rank[j]) if is_eligible else "",
                    int(j in raw_top),
                    f"{float(prob[j]):.9g}" if is_eligible else "",
                    int(passed[j]) if is_eligible else "",
                    int(j in actual),
                ]
                date_rows.append(rec)
                combined_writer.writerow(rec)

            zf.writestr(f"rankings/{num:03d}_{date}.csv", csv_text(date_rows))
            summary_rows.append(
                [
                    int(row["fold"]),
                    date,
                    row["buy_date"],
                    row["sell_date"],
                    int(row["n_universe"]),
                    len(raw_top & actual),
                    row["turnover"],
                    row["gross_ret"],
                    row["net_ret"],
                ]
            )

        zf.writestr("combined_all_stock_rankings.csv", "\ufeff" + combined_buffer.getvalue())
        zf.writestr("rebalance_summary.csv", csv_text(summary_rows))

        manifest = {
            "experiment": "ext16_2101",
            "test_setting": [run_args["start"], run_args["end"]],
            "first_rebalance": periods[0]["decide_date"],
            "last_rebalance": periods[-1]["decide_date"],
            "last_sell_date": periods[-1]["sell_date"],
            "n_rebalances": len(periods),
            "n_master_stocks": len(panel.stock_ids),
            "topk": topk,
            "holding_horizon_trading_days": horizon,
            "friction_round_trip": float(run_args["friction"]),
            "ranking": "descending raw model score within that day's eligible universe",
            "actual_top100": "Risk Guardian filtering followed by descending raw score",
            "validation": {
                "max_score_reconstruction_abs_diff": max_score_diff,
                "max_gross_return_abs_diff_vs_saved_csv": max_return_diff,
            },
            "folds": fold_reports,
            "sources": {
                str(run_json): sha256(run_json),
                str(period_csv): sha256(period_csv),
                str(score_file): sha256(score_file),
            },
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))

        readme = f"""ext16_2101 每次调仓全股票排序
====================================

测试设置：{run_args['start']} 至 {run_args['end']}
实际调仓：{periods[0]['decide_date']} 至 {periods[-1]['decide_date']}
最后卖出：{periods[-1]['sell_date']}
调仓次数：{len(periods)}
股票主表：{len(panel.stock_ids)} 只；每个调仓日均保留全部主表股票。

文件：
- rankings/*.csv：每个调仓日一份，共 {len(periods)} 份。
- combined_all_stock_rankings.csv：所有调仓日合并表。
- rebalance_summary.csv：逐次调仓摘要。
- manifest.json：实验参数、折信息、来源校验和及复原校验。

字段：
- eligible：当日是否属于可交易池；不可交易股票的分数和名次留空。
- raw_score/raw_rank：模型原始分数及其当日截面降序名次。
- raw_top100：不经过 Risk Guardian 的原始分数前100。
- guardian_crash_probability：Risk Guardian 预测的崩盘概率。
- guardian_pass：是否通过 Guardian 的原始阈值。
- actual_top100：该实验回测真正持有的 Guardian 后 Top100。

复原校验：
- 与已保存测试分数的最大绝对误差：{max_score_diff:.9g}
- 用 actual_top100 重算单期毛收益，与原回测CSV最大绝对误差：{max_return_diff:.9g}

说明：万得全A只用于计算超额，不参与个股排序。
"""
        zf.writestr("README.txt", readme.encode("utf-8-sig"))

    tmp_out.replace(args.out)
    print(f"DONE: {args.out.resolve()}", flush=True)
    print(f"size={args.out.stat().st_size} sha256={sha256(args.out)}", flush=True)


if __name__ == "__main__":
    main()

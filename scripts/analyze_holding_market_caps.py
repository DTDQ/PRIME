#!/usr/bin/env python3
"""Audit saved target holdings using same-date market caps; never fetch or publish.

Run with the project's quant Python environment. Outputs CSVs, JSON and a chart.
The comparison pool uses observable same-day eligibility/trading filters, not
future returns, model feature availability or the Guardian's risk filter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prime.universe import daily_universe

BUCKET_EDGES = [0, 30, 50, 100, 200, 500, np.inf]
BUCKET_LABELS = ["<30亿", "30–50亿", "50–100亿", "100–200亿", "200–500亿", "≥500亿"]


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    x, w = np.asarray(values)[order], np.asarray(weights)[order]
    return float(np.interp(q, (w.cumsum() - w / 2) / w.sum(), x))


def read_unique(path):
    frame = pd.read_parquet(path)
    if frame.stock_id.duplicated().any():
        raise ValueError(f"duplicate stock_id: {path}")
    return frame


def analyze(weights, data_dir):
    details, summaries, buckets, checks = [], [], [], []
    for day, holdings in weights.groupby("date", sort=True):
        if holdings.code.duplicated().any() or (holdings.weight <= 0).any():
            raise ValueError(f"invalid holdings: {day}")
        if not np.isclose(holdings.weight.sum(), 1, atol=1e-9, rtol=0):
            raise ValueError(f"weights do not sum to one: {day}")
        equity = read_unique(data_dir / "stock_equity" / f"{day}.parquet")
        status = read_unique(data_dir / "stock_status" / f"{day}.parquet")
        market = read_unique(data_dir / "stock_market" / f"{day}.parquet")
        eligible, _ = daily_universe(status, market)
        pool = equity[equity.stock_id.isin(status.loc[eligible, "stock_id"])].copy()
        pool = pool[np.isfinite(pool.tot_share_cap) & pool.tot_share_cap.gt(0)].copy()
        pool["total_cap_yi"] = pool.tot_share_cap / 1e8
        pool["float_a_cap_yi"] = pool.float_a_share_cap / 1e8
        pool["size_percentile"] = pool.tot_share_cap.rank(pct=True, method="average")
        # Ties use a deterministic stock-code tiebreaker for the smallest-400 proxy.
        pool = pool.sort_values(["tot_share_cap", "stock_id"])
        pool["size_rank_ascending"] = np.arange(1, len(pool) + 1)
        log_cap = np.log(pool.tot_share_cap)
        pool["log_cap_z"] = (log_cap - log_cap.mean()) / log_cap.std(ddof=0)
        h = holdings.merge(pool, left_on="code", right_on="stock_id", how="left", validate="one_to_one")
        required = ["total_cap_yi", "float_a_cap_yi", "size_percentile"]
        if h[required].isna().any().any() or (h[required] <= 0).any().any():
            raise ValueError(f"missing/nonpositive held market caps or pool membership: {day}")
        # Check raw cap units against unadjusted closing price and shares (10,000 shares).
        unit = pool.merge(market[["stock_id", "close"]], on="stock_id", validate="one_to_one")
        ratio = unit.float_a_share_cap / (unit.close * unit.float_a_share)
        finite = ratio[np.isfinite(ratio) & ratio.gt(0)]
        if finite.empty or not 5000 < finite.median() < 15000:
            raise ValueError(f"unrecognized market-cap/share units: {day}")
        unit["cap_price_consistent"] = np.isclose(ratio, 10000, rtol=1e-5)
        h["cap_price_consistent"] = h.code.map(unit.set_index("stock_id").cap_price_consistent)
        quality_ok = bool(unit.cap_price_consistent.all())
        checks.append({"date": day, "unit_check_rows": len(finite), "matched_holdings": len(h),
                       "pool_inconsistent_rows": int((~unit.cap_price_consistent).sum()),
                       "held_inconsistent_rows": int((~h.cap_price_consistent).sum()),
                       "data_quality_ok": quality_ok})
        w = h.weight.to_numpy()
        cap = h.total_cap_yi
        s = dict(date=day, data_quality_ok=quality_ok, n_holdings=len(h), weight_sum=float(w.sum()), pool_n=len(pool),
                 total_cap_mean_yi=float(np.average(cap, weights=w)),
                 total_cap_median_yi=weighted_quantile(cap, w, .5),
                 total_cap_p10_yi=weighted_quantile(cap, w, .1),
                 total_cap_p90_yi=weighted_quantile(cap, w, .9),
                 total_cap_min_yi=float(cap.min()), total_cap_max_yi=float(cap.max()),
                 float_a_cap_mean_yi=float(np.average(h.float_a_cap_yi, weights=w)),
                 float_a_cap_median_yi=weighted_quantile(h.float_a_cap_yi, w, .5),
                 size_percentile_mean=float(np.average(h.size_percentile, weights=w)),
                 log_cap_z_mean=float(np.average(h.log_cap_z, weights=w)),
                 pool_cap_median_yi=float(pool.total_cap_yi.median()),
                 pool_cap_mean_yi=float(pool.total_cap_yi.mean()),
                 bottom400_weight=float(h.loc[h.size_rank_ascending.le(400), "weight"].sum()),
                 pool_bottom400_weight=float(pool.size_rank_ascending.le(400).mean()))
        for cutoff in [30, 50, 100, 200, 500]:
            s[f"lt{cutoff}_weight"] = float(h.loc[cap.lt(cutoff), "weight"].sum())
            s[f"pool_lt{cutoff}_weight"] = float(pool.total_cap_yi.lt(cutoff).mean())
        for pct in [10, 20, 30, 50]:
            s[f"bottom{pct}_weight"] = float(h.loc[h.size_percentile.le(pct / 100), "weight"].sum())
        h["cap_bucket"] = pd.cut(cap, BUCKET_EDGES, labels=BUCKET_LABELS, right=False)
        pool["cap_bucket"] = pd.cut(pool.total_cap_yi, BUCKET_EDGES, labels=BUCKET_LABELS, right=False)
        for label in BUCKET_LABELS:
            member = h.cap_bucket.eq(label)
            buckets.append(dict(date=day, bucket=label, count=int(member.sum()),
                                portfolio_weight=float(h.loc[member, "weight"].sum()),
                                pool_equal_weight=float(pool.cap_bucket.eq(label).mean()),
                                pool_cap_weight=float(pool.loc[pool.cap_bucket.eq(label), "tot_share_cap"].sum() / pool.tot_share_cap.sum())))
        details.append(h[["date", "code", "weight", "total_cap_yi", "float_a_cap_yi",
                          "cap_bucket", "size_percentile", "size_rank_ascending", "log_cap_z", "cap_price_consistent"]])
        summaries.append(s)
    return pd.concat(details, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(buckets), checks


def make_chart(periods, buckets, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import PercentFormatter

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.exists():
        plt.rcParams["font.family"] = FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    latest = periods.iloc[-1]
    part = buckets[buckets.date.eq(latest.date)].set_index("bucket").loc[BUCKET_LABELS]
    x = np.arange(len(part))
    axes[0, 0].bar(x - .18, part.portfolio_weight, .36, label="组合权重", color="#087f8c")
    axes[0, 0].bar(x + .18, part.pool_equal_weight, .36, label="可比池等权", color="#9eabb8")
    for i, v in enumerate(part.portfolio_weight):
        axes[0, 0].text(i - .18, v + .008, f"{v:.0%}", ha="center", fontsize=9)
    axes[0, 0].set_xticks(x, BUCKET_LABELS, rotation=15)
    axes[0, 0].set_title(f"最新信号 {latest.date}：总市值分布")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend()
    dates = pd.to_datetime(periods.date)
    periods = periods.copy()
    plot_cols = ["total_cap_median_yi", "pool_cap_median_yi", "lt50_weight", "lt100_weight", "bottom20_weight", "bottom400_weight"]
    periods.loc[~periods.data_quality_ok, plot_cols] = np.nan
    axes[0, 1].plot(dates, periods.total_cap_median_yi, label="持仓市值中位数", color="#087f8c")
    axes[0, 1].plot(dates, periods.pool_cap_median_yi, label="可比池市值中位数", color="#e28e39")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("典型持仓规模的变化（亿元，对数坐标）")
    axes[0, 1].legend()
    for column, label, color in [("lt50_weight", "低于50亿元", "#087f8c"),
                                  ("lt100_weight", "低于100亿元", "#e28e39")]:
        axes[1, 0].plot(dates, periods[column], label=label, color=color)
    axes[1, 0].set_title("小市值持仓占比：逐期目标权重")
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()
    axes[1, 1].plot(dates, periods.bottom20_weight, label="可比池最小20%股票", color="#087f8c")
    axes[1, 1].plot(dates, periods.bottom400_weight, label="可比池最小400只股票", color="#a166af")
    axes[1, 1].axhline(.2, color="#9eabb8", linestyle="--", label="等权池最小20%参照")
    axes[1, 1].set_title("相对微盘暴露（不等同于指数成分）")
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("OmniPRIME 持仓市值分析｜" + periods.date.min() + " 至 " + latest.date +
                 "\n同日收盘市值 × 目标权重；价格/市值不一致的历史期留空", fontsize=17, fontweight="bold")
    fig.savefig(out / "market_cap_analysis.png", dpi=170)
    fig.savefig(out / "market_cap_analysis.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, default=ROOT / "outputs/prime_output_202608_202610_bundle/results/prime_output/weights.csv")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "outputs/omniprime_scheduler/data")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/market_cap_analysis_20261121")
    args = ap.parse_args()
    weights = pd.read_csv(args.weights).rename(columns={"日期": "date", "代码": "code", "权重": "weight"})
    details, periods, buckets, checks = analyze(weights, args.data_dir)
    def annual_summary(frame):
        result = frame.assign(year=frame.date.str[:4]).groupby("year").mean(numeric_only=True)
        result.insert(0, "n_periods", frame.groupby(frame.date.str[:4]).size())
        return result
    yearly = annual_summary(periods[periods.data_quality_ok])
    yearly_raw = annual_summary(periods)
    latest = details[details.date.eq(periods.iloc[-1].date)].sort_values("total_cap_yi")
    args.out.mkdir(parents=True, exist_ok=True)
    frames = {"all_holdings_market_caps.csv": details, "period_summary.csv": periods,
              "yearly_summary.csv": yearly.reset_index(), "yearly_summary_raw_including_flagged.csv": yearly_raw.reset_index(), "bucket_weights.csv": buckets,
              "data_quality_checks.csv": pd.DataFrame(checks),
              "latest_holdings_market_caps.csv": latest}
    for name, frame in frames.items():
        frame.to_csv(args.out / name, index=False, encoding="utf-8-sig", float_format="%.8f")
    latest.rename(columns={
        "date": "信号日", "code": "股票代码", "weight": "组合目标权重",
        "total_cap_yi": "总市值_亿元", "float_a_cap_yi": "流通A股市值_亿元",
        "cap_bucket": "总市值分档", "size_percentile": "可比池市值分位_0最小1最大",
        "size_rank_ascending": "可比池市值升序排名", "log_cap_z": "对数总市值标准分",
        "cap_price_consistent": "流通市值与股价股本校验通过",
    }).to_csv(args.out / "最新持仓市值明细.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    tail_removed = latest.iloc[:-10]
    result = {
        "source_weights": str(args.weights),
        "source_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "data_dir": str(args.data_dir), "first_date": periods.date.min(), "last_date": periods.date.max(),
        "n_periods": len(periods), "n_holding_rows": len(details), "coverage": 1.0,
        "n_consistent_periods": int(periods.data_quality_ok.sum()),
        "flagged_dates": periods.loc[~periods.data_quality_ok, "date"].tolist(),
        "latest": periods.iloc[-1].to_dict(), "yearly": yearly.reset_index().to_dict("records"),
        "latest_mean_excluding_largest10_yi": float(np.average(tail_removed.total_cap_yi, weights=tail_removed.weight)),
        "latest_largest10_weight": float(latest.tail(10).weight.sum()),
        "latest_largest10_contribution_to_mean": float((latest.tail(10).weight * latest.tail(10).total_cap_yi).sum() / (latest.weight * latest.total_cap_yi).sum()),
        "methodology": {
            "unit": "人民币亿元；tot_share_cap、float_a_share_cap 原始单位为元，除以1e8；流通市值/(未复权收盘价×以万股计流通股本)应为10000，逐期校验并记录异常。",
            "timing": "每期信号日当天收盘市值，配当期目标权重；不是2026-11-21实时市值或券商实际持仓。",
            "pool": "同日 winda=1、0/3/6开头、非ST/非次新、有中信行业、成交量>0、总市值有效。不是实际模型/Guardian最终候选池。",
            "buckets": "绝对市值分档为分析自定义，左闭右开；小微盘相对口径同时看可比池最小20%与最小400只，不代表任何指数成分。",
            "float": "流通A股市值，不是自由流通市值。",
            "averaging": "单期按目标权重加权；年度为各期统计量等权平均，不是收益贡献或每日漂移后权重。yearly_summary排除当期可比池市值/价格恒等式异常的整期；raw文件保留全部期作为敏感性比较。图表异常期留空。",
            "quantiles": "按排序后累计权重中点插值，等权中位数等于普通中位数。",
            "size_z": "同日可比池 ln(总市值) 截面均值/总体标准差标准化；不是数据库Barra size。",
            "limitations": "持仓暴露不能单独证明收益来自市值因子；历史为滚动不同fold，后六期为固定fold6推理。",
            "external_reference": "中证2000官方编制方案还含流动性及指数样本排除条件，故不把市值排名代理标为指数成分。https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208180041-932000_Index_Methodology_cn.pdf",
        }, "validation": checks,
    }
    (args.out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    make_chart(periods, buckets, args.out)
    print(json.dumps({k: result[k] for k in ["n_periods", "n_holding_rows", "coverage", "latest", "latest_mean_excluding_largest10_yi", "latest_largest10_contribution_to_mean"]}, ensure_ascii=False, indent=2))
    print("Saved to", args.out)


if __name__ == "__main__":
    main()

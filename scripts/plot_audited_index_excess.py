#!/usr/bin/env python3
"""Plot cumulative relative returns from the audited continuous daily account."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"hs300": "沪深300", "zz500": "中证500", "zz1000": "中证1000"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", choices=list(NAMES), default="zz1000")
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args()
    directory = args.audit_dir or ROOT / "outputs" / f"{args.index}_annual_audit_20261122"
    source = pd.read_csv(directory / "continuous_daily_nav.csv", parse_dates=["date"])
    assert source.date.is_monotonic_increasing and source.date.is_unique
    cols = ["ex20_gross_nav", "ex20_net_nav", "benchmark_nav"]
    assert np.isfinite(source[cols]).all().all() and source[cols].gt(0).all().all()
    # Normalize explicitly so the formula also holds if an input slice is used.
    nav = source[cols] / source[cols].iloc[0]
    curve = pd.DataFrame({
        "date": source.date,
        "gross_relative_excess": nav.ex20_gross_nav / nav.benchmark_nav - 1,
        "net_relative_excess": nav.ex20_net_nav / nav.benchmark_nav - 1,
        "gross_cumulative_return_difference": nav.ex20_gross_nav - nav.benchmark_nav,
        "net_cumulative_return_difference": nav.ex20_net_nav - nav.benchmark_nav,
    })
    curve.to_csv(directory / "ex20_daily_excess_curves.csv", index=False, float_format="%.10f")
    gross = curve.gross_relative_excess.to_numpy() * 100
    net = curve.net_relative_excess.to_numpy() * 100
    dates = source.date
    year = pd.read_csv(directory / "calendar_year_returns.csv")
    y25 = year[year.year.eq(2025) & year.scheme.eq("ex20")].iloc[0]
    # Ensure the plotted cumulative-relative NAV reproduces the annual result.
    ratio = 1 + curve.set_index("date").net_relative_excess
    actual25 = ratio.loc["2025-12-31"] / ratio.loc["2024-12-31"] - 1
    assert abs(actual25 - y25.relative_excess_net) < 1e-10

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 11
    blue, gray, ink = "#126b89", "#8894a0", "#182c3d"
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    fig.patch.set_facecolor("#fcfcfa")
    ax.set_facecolor("#fcfcfa")
    fig.subplots_adjust(left=.075, right=.90, bottom=.20, top=.78)
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01"),
               color=blue, alpha=.045, linewidth=0)
    ax.fill_between(dates, 0, net, where=net >= 0, color=blue, alpha=.08, linewidth=0)
    ax.plot(dates, gross, color=gray, linewidth=1.6, linestyle=(0, (4, 3)), label="扣费前")
    ax.plot(dates, net, color=blue, linewidth=2.2, label="扣费后")
    ax.axhline(0, color="#7c8792", linewidth=.9)
    for values, color in [(gross, gray), (net, blue)]:
        ax.scatter(dates.iloc[-1], values[-1], color=color, s=25, zorder=4)
        ax.annotate(f"{values[-1]:+.2f}%", (dates.iloc[-1], values[-1]),
                    xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=12, color=color, fontweight="bold")
    ax.set_xlim(dates.iloc[0], dates.iloc[-1] + pd.Timedelta(days=30))
    ax.set_ylim(min(float(net.min()), 0)-3, max(float(gross.max()), 0)+5)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    ax.grid(axis="y", color="#dfe4e8", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c8cfd5")
    ax.tick_params(axis="both", length=0, pad=9, colors="#546575")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.text(pd.Timestamp("2025-07-01"), ax.get_ylim()[0]+2, "2025", color="#647b89",
            ha="center", va="bottom", fontsize=10)
    start, end = dates.iloc[0].strftime("%Y.%m.%d"), dates.iloc[-1].strftime("%Y.%m.%d")
    fig.text(.075, .94, f"{NAMES[args.index]}指增 · 累计超额收益率", fontsize=22,
             fontweight="bold", color=ink, va="top")
    fig.text(.075, .877, f"剔除末20%（ex20）  /  连续持仓复算  /  {start}—{end}",
             fontsize=11, color="#596b79")
    fig.text(.075, .817,
             f"区间累计净超额  {net[-1]:+.2f}%"
             f"        2025年相对收益  {y25.relative_excess_net:+.2%}"
             f"（年度收益差 {y25.excess_net_pp*100:+.2f} 个百分点）",
             fontsize=12, color=blue)
    fig.text(.075, .105,
             "曲线口径：累计超额＝组合归一化净值 ÷ 中证1000价格指数归一化净值 − 1。".replace("中证1000", NAMES[args.index]),
             fontsize=10, color="#596b79")
    fig.text(.075, .068,
             "费用沿用0.3%×单边换手；新信号替换旧仓。市值代理池回测，原选股筛选的前视问题仍保留。",
             fontsize=9, color="#7b8790")
    stem = directory / f"{args.index}_ex20_cumulative_excess"
    fig.savefig(stem.with_suffix(".png"), dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(stem.with_suffix(".pdf"), facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"{stem}.png")
    print(f"Net relative excess: {net[-1]:.8f}%; gross: {gross[-1]:.8f}%")
    print(f"Net cumulative return difference: {curve.net_cumulative_return_difference.iloc[-1]*100:.8f} pp")
    print(f"2025 annual relative excess reconciled: {actual25:.10%}")


if __name__ == "__main__":
    main()

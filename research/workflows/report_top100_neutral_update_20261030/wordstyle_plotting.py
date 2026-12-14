"""Restore the original Word chart contract; smooth display only, retaining audited data."""
from pathlib import Path
from copy import deepcopy
import hashlib, json, shutil, textwrap, zipfile, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.interpolate import PchipInterpolator
from PIL import Image
from docx import Document
from docx.shared import Inches, Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
OUT = Path(__file__).resolve().parents[1]
BASE = OUT
BLUE = '#2a78d6'
LIGHT_BLUE = '#8fb8e8'
GREEN = '#1baf7a'
INDEX_GRAY = '#898781'
DARK_BLUE = '#225c91'
BAR_GRAY = '#8996a2'
RED = '#b3443d'
TEAL = '#2b817b'
HEADER = '#BF211A'
BAND = '#F1F1F1'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Noto Sans CJK SC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 10, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': '#000000', 'axes.labelcolor': '#52514e', 'xtick.color': '#898781', 'ytick.color': '#898781', 'figure.max_open_warning': 40})
FIGS = {}
TABLE_FIGS = {}
META = {}
TABLE_META = {}
AUDIT = []
INPUT_HASHES = {}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def export(fig, number, title, labels, colors, note, reference, panels):
    stem = f'图{number:02d}_{title}'
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / 'figures' / f'{stem}.{ext}', dpi=250, facecolor='white')
    FIGS[number] = fig
    META[number] = dict(number=number, title=title, png=f'figures/{stem}.png', labels=labels, colors=colors, note=note, original_reference=reference, series_per_panel=panels)

def axis_style(ax, kind='line'):
    color = '#e1e0d9' if kind == 'line' else '#e4e7eb'
    ax.grid(True, axis='both' if kind == 'line' else 'y', color=color, lw=0.8)
    ax.set_axisbelow(True)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#c3c2b7' if kind == 'line' else '#aaaaaa')
        ax.spines[s].set_linewidth(1.0)
    ax.tick_params(labelsize=9 if kind == 'line' else 11, length=0 if kind == 'line' else 4, colors='#898781' if kind == 'line' else '#333333')

def time_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%y-%m'))
    ax.set_xlim(pd.Timestamp('2020-10-15'), pd.Timestamp('2027-01-25'))
    plt.setp(ax.get_xticklabels(), fontsize=8.5)

def legend_top(ax, ncol):
    leg = ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), frameon=False, fontsize=9.5, ncol=ncol, handlelength=1.6, columnspacing=1.8)
    for t in leg.get_texts():
        t.set_color('#52514e')

def endpoints(ax, x, y, color, percent=False):
    val = float(y[-1])
    label = f' {val:+.1f}%' if percent else f' {val:.2f}'
    ax.annotate(label, (x[-1], val), xytext=(4, 0), textcoords='offset points', fontsize=9.5, color=color, va='center', fontweight='medium', clip_on=False)

def critical_indices(y, dates):
    """Retain year ends and peaks/troughs, including maximum-drawdown peak/trough."""
    y = np.asarray(y)
    keep = {0, len(y) - 1, int(np.argmin(y)), int(np.argmax(y))}

    def add_extrema(indices):
        v = y[indices]
        keep.update([int(indices[0]), int(indices[-1]), int(indices[np.argmin(v)]), int(indices[np.argmax(v)])])
        if (v > 0).all():
            dd = v / np.maximum.accumulate(v) - 1
            tr = int(np.argmin(dd))
            pk = int(np.argmax(v[:tr + 1]))
            keep.update([int(indices[tr]), int(indices[pk])])
    add_extrema(np.arange(len(y)))
    years = pd.DatetimeIndex(dates).year
    for year in np.unique(years):
        add_extrema(np.flatnonzero(years == year))
    return keep

def smooth_daily(number, dates, series):
    """Preserve every real period endpoint and interpolate without overshoot."""
    dates = pd.DatetimeIndex(dates)
    x = mdates.date2num(dates)
    knots = set(range(len(x)))
    for y in series.values():
        knots |= critical_indices(y, dates)
    knots = np.asarray(sorted(knots))
    xx = np.unique(np.r_[np.linspace(x[0], x[-1], 5000), x[knots]])
    anchor = pd.DataFrame({'date': dates[knots]})
    shown = pd.DataFrame({'date': pd.to_datetime(mdates.num2date(xx), utc=True).tz_localize(None)})
    result = {}
    for name, values in series.items():
        y = np.asarray(values, dtype=float)
        fit = PchipInterpolator(x[knots], y[knots])
        yy = fit(xx)
        assert np.max(abs(fit(x[knots]) - y[knots])) < 1e-10
        bins = np.clip(np.searchsorted(x[knots], xx, side='right') - 1, 0, len(knots) - 2)
        lo = np.minimum(y[knots[bins]], y[knots[bins + 1]])
        hi = np.maximum(y[knots[bins]], y[knots[bins + 1]])
        assert (yy >= lo - 1e-10).all() and (yy <= hi + 1e-10).all()
        assert abs(yy[0] - y[0]) < 1e-10 and abs(yy[-1] - y[-1]) < 1e-10
        anchor[name] = y[knots]
        shown[name] = yy
        result[name] = yy
        if (y > 0).all():
            rawdd = float((y / np.maximum.accumulate(y) - 1).min())
            showdd = float((yy / np.maximum.accumulate(yy) - 1).min())
            assert abs(rawdd - showdd) < 1e-10, (number, name, rawdd, showdd)
        AUDIT.append(dict(figure=number, series=name, raw_days=len(y), anchor_count=len(knots), first=y[0], last=y[-1], max_anchor_error=float(np.max(abs(fit(x[knots]) - y[knots])))))
    prefix = f'图{number:02d}' if isinstance(number, int) else str(number)
    anchor.to_csv(OUT / 'display_data' / f'{prefix}_真实取样节点.csv', index=False, encoding='utf-8-sig')
    shown.to_csv(OUT / 'display_data' / f'{prefix}_平滑展示曲线.csv', index=False, encoding='utf-8-sig')
    return (xx, result)

def monthly_line(ax, x, y, color, label, marker='o', ls='-', lw=1.8):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xx = np.unique(np.r_[np.linspace(x[0], x[-1], 600), x])
    ax.plot(xx, PchipInterpolator(x, y)(xx), color=color, lw=lw, ls=ls, marker=marker, markevery=np.searchsorted(xx, x).tolist(), ms=5, label=label)

def daily_charts(nav):
    dates = nav.index
    for number in [14, 15]:
        if number == 14:
            series = {'gross': nav.all_a_gross_nav, 'net': nav.all_a_net_nav, 'benchmark': nav.all_a_benchmark_nav}
            labels = ['Top-100（毛，零成本）', 'Top-100（净，单边 15bp）', '万得全A']
            cols = [BLUE, LIGHT_BLUE, GREEN]
            ylabel = '净值曲线（起点 1.0）'
            title = '全A Top100组合的毛净值与基准'
        else:
            series = {'gross': (nav.all_a_gross_nav - nav.all_a_benchmark_nav) * 100, 'net': (nav.all_a_net_nav - nav.all_a_benchmark_nav) * 100}
            labels = ['毛超额（零成本）', '净超额（单边 15bp）']
            cols = [BLUE, LIGHT_BLUE]
            ylabel = '累计超额收益率 (%)'
            title = '全A Top100组合的毛净累计超额'
        x, s = smooth_daily(number, dates, series)
        fig, ax = plt.subplots(figsize=(12, 5.32))
        axis_style(ax)
        for key, lab, c in zip(series, labels, cols):
            ax.plot(x, s[key], label=lab, color=c, lw=2.0)
            endpoints(ax, x, s[key], c, number == 15)
        for year in range(2022, 2027):
            ax.axvline(pd.Timestamp(f'{year}-01-01'), color=INDEX_GRAY, lw=0.8, ls=(0, (3, 3)), alpha=0.5, zorder=1)
        ax.axhline(1.0 if number == 14 else 0.0, color='#c3c2b7', lw=1.2, zorder=1)
        ax.set_ylabel(ylabel, fontsize=10)
        time_axis(ax)
        legend_top(ax, len(labels))
        fig.subplots_adjust(left=0.068, right=0.952, top=0.91, bottom=0.09)
        note = '按原Word保留图例、坐标文字、线条数量与颜色。截止2026-10-30；每个真实持有期节点全部保留，PCHIP只平滑连接。图14在2026-08-05仍精确通过原版毛净值3.271233。'
        if number == 15:
            note += ' 累计超额恢复原版：组合净值减基准净值，即累计收益差。'
        export(fig, number, title, labels, cols, note, f'image{number + 3}.png', [len(labels)])

def comparison_charts(annual, mon, diag, monthly):
    ann = lambda p, k: annual[(annual.portfolio == p) & (annual.kind == k)].sort_values('year')
    fig, ax = plt.subplots(figsize=(13, 5.43))
    axis_style(ax, 'bar')
    x = np.arange(6)
    labels = ['无摩擦 年化超额', '有摩擦 年化超额']
    colors = [DARK_BLUE, BAR_GRAY]
    raw = []
    for j, kind in enumerate(['gross', 'net']):
        a = ann('all_a', kind)
        y = a.annualized_excess_pp.to_numpy() * 100
        bars = ax.bar(x + (j - 0.5) * 0.34, y, 0.33, color=colors[j], label=labels[j])
        bars[-1].set_hatch('//')
        for i, v in enumerate(y):
            ax.annotate(f'{v:.2f}', (x[i] + (j - 0.5) * 0.34, v), xytext=(0, 5 if v >= 0 else -14), textcoords='offset points', ha='center', fontsize=10, color='black')
        raw.extend((dict(year=int(r.year), series=labels[j], value=float(r.annualized_excess_pp), source_field='annualized_excess_pp') for r in a.itertuples()))
    ax.axhline(0, color='#777777', lw=1)
    ax.set_xticks(x, ['2021', '2022', '2023', '2024', '2025', '2026\n1至10月'])
    ax.set_ylabel('年化超额收益率 %', fontsize=12, color='#333333')
    ax.legend(loc='upper left', frameon=False, ncols=2, fontsize=11)
    ax.margins(y=0.15)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.96)
    pd.DataFrame(raw).to_csv(OUT / 'display_data/图16_年化柱形源数据.csv', index=False, encoding='utf-8-sig')
    export(fig, 16, '全A组合分年度年化超额与成本影响', labels, colors, '图例与纵轴恢复原文“年化超额”，数值取本版信号年分组的annualized_excess_pp列，按持有期暴露天数年化；2026截至10月30日。表格另列实际区间收益。', 'image19.png', [2])
    fig, ax = plt.subplots(figsize=(13, 5.22))
    axis_style(ax, 'bar')
    labels = ['全A Top100 有摩擦', '沪深300增强', '中证1000增强']
    colors = [DARK_BLUE, RED, TEAL]
    raw = []
    for key, label, c, marker in zip(['all_a', 'hs300', 'zz1000'], labels, colors, ['o', 's', '^']):
        a = ann(key, 'net')
        y = a.annualized_excess_pp.to_numpy() * 100
        ax.plot(x, y, color=c, label=label, marker=marker, ms=5, lw=2.2)
        raw.extend((dict(year=int(r.year), series=label, value=float(r.annualized_excess_pp), source_field='annualized_excess_pp') for r in a.itertuples()))
    ax.axhline(0, color='#777777', lw=1)
    ax.set_xticks(x, [str(y) for y in range(2021, 2027)])
    ax.set_ylabel('原表年化超额收益率 %', fontsize=12, color='#333333')
    ax.legend(loc='upper left', frameon=False, ncols=3, fontsize=11)
    ax.margins(y=0.17)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.96)
    pd.DataFrame(raw).to_csv(OUT / 'display_data/图19_年化折线源数据.csv', index=False, encoding='utf-8-sig')
    export(fig, 19, '三个投资域在2021至2026年的年度超额', labels, colors, '恢复原文3条折线、圆点/方点/三角标记和全部图例文字，补充2026年1—10月。纵轴沿用原文年化字段，数值按本版信号年和持有期口径计算；每条线6个真实点，以直线连接，不做平滑。指数域为市值代理ex20。', 'image22.png', [3])
    fig, axs = plt.subplots(2, 1, figsize=(12, 7.0), sharex=True, gridspec_kw={'hspace': 0.22})
    x = np.arange(len(mon))
    labels = ['Score', '−Bull', '−Bear', '−Friction']
    colors = [DARK_BLUE, RED, TEAL, BAR_GRAY]
    for col, lab, c, ls in zip(['ic_score', 'ic_bull', 'ic_bear', 'ic_fric'], labels, colors, ['-', '--', '--', '--']):
        monthly_line(axs[0], x, mon[col].to_numpy() * 100, c, lab, ls=ls)
    for ax in axs:
        axis_style(ax, 'bar')
        ax.axhline(0, color='#777777', lw=0.8)
    axs[0].set_ylabel('月均RankIC（%）')
    axs[0].legend(frameon=False, ncols=4, loc='upper left')
    mg = monthly[(monthly.portfolio == 'all_a') & (monthly.kind == 'gross')].set_index('month')
    axs[1].bar(x - 0.18, mg.loc[mon.index, 'excess_pp'] * 100, 0.36, label='毛月度超额', color=DARK_BLUE)
    axs[1].bar(x + 0.18, mon.excess_pp * 100, 0.36, label='净月度超额', color=BAR_GRAY)
    axs[1].set_ylabel('信号月超额（百分点）')
    axs[1].legend(frameon=False, ncols=2, loc='upper left')
    axs[1].set_xticks(x, [str(int(v[-2:])) + '月' for v in mon.index])
    fig.subplots_adjust(left=0.075, right=0.98, top=0.97, bottom=0.07)
    export(fig, 20, '2026年排序表现与月度超额的时序对照', labels + ['毛月度超额', '净月度超额'], colors + [DARK_BLUE, BAR_GRAY], '原Word仅有目录，无原图可逐字比对；保留4条IC线和2组收益柱及原配色；因本版按信号月统计收益，将纵轴改为“信号月超额”。10月IC样本仅至15日，收益估值至30日。', None, [4, 2])

def draw_table(df, fontsize=10, width=12):
    col_widths = None
    if len(df.columns) == 2:
        col_widths = [0.22, 0.78]
    values = df.astype(str).values.tolist()
    for row in values:
        for j, value in enumerate(row):
            limit = 68 if len(df.columns) == 2 and j == 1 else 27 if len(df.columns) == 2 else 18
            if ',' in value and '_' in value:
                parts = re.findall('[^,]+,?', value)
                wrapped = []
                current = ''
                for part in parts:
                    if current and len(current + part) > limit:
                        wrapped.append(current)
                        current = part
                    else:
                        current += part
                if current:
                    wrapped.append(current)
                row[j] = '\n'.join(wrapped)
            else:
                row[j] = '\n'.join(textwrap.wrap(value, width=limit, break_long_words=True, break_on_hyphens=False))
    lines = [max((v.count('\n') + 1 for v in row)) for row in values]
    heights = [0.47] + [max(0.43, 0.25 * n + 0.15) for n in lines]
    height = sum(heights) + 0.25
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis('off')
    tab = ax.table(cellText=values, colLabels=df.columns, cellLoc='center', colLoc='center', loc='center', colWidths=col_widths)
    tab.auto_set_font_size(False)
    tab.set_fontsize(fontsize)
    for (r, c), cell in tab.get_celld().items():
        cell.set_height(heights[r] / height)
        cell.set_edgecolor('white')
        cell.set_linewidth(1.0)
        cell.set_facecolor(HEADER if r == 0 else 'white' if r % 2 else BAND)
        cell.set_text_props(color='white' if r == 0 else '#000000', weight='bold' if r == 0 else 'normal')
        if len(df.columns) == 2 and c == 1 and (r > 0):
            cell.set_text_props(ha='left')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig

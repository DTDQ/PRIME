"""Cross-check the delivered report against frozen returns, holdings and price snapshots."""
from pathlib import Path
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from docx import Document
from pypdf import PdfReader
from PIL import Image

OUT = Path(__file__).resolve().parents[1]
DATA = OUT / 'data'
SOURCE = OUT / 'source_reference'
END = '2026-10-30'
KEYS = {'all_a': '万得全A', 'hs300': '沪深300', 'zz500': '中证500', 'zz1000': '中证1000'}
CODES = {'all_a': '881001.WI', 'hs300': '000300.SH', 'zz500': '000905.SH', 'zz1000': '000852.SH'}


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def close(a, b, atol=1e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_metrics(g, kind, row, full=False):
    r = g[kind + '_return'].to_numpy()
    b = g.benchmark_return.to_numpy()
    nav, bench = np.cumprod(1+r), np.cumprod(1+b)
    days = g.holding_days.sum()
    annual = nav[-1] ** (252/days)-1
    bench_annual = bench[-1] ** (252/days)-1
    close(row['cumulative_return' if full else 'portfolio_return'], nav[-1]-1)
    close(row.benchmark_return, bench[-1]-1)
    close(row.excess_pp, nav[-1]-bench[-1])
    close(row['annual_return' if full else 'annualized_return'], annual)
    close(row['annual_excess_pp' if full else 'annualized_excess_pp'], annual-bench_annual)
    close(row.mdd, (nav/np.maximum.accumulate(nav)-1).min())
    relative = nav/bench
    close(row.relative_mdd, (relative/np.maximum.accumulate(relative)-1).min())
    if len(r) > 1:
        factor = np.sqrt(252*len(r)/days)
        close(row.volatility, r.std(ddof=1)*factor)
        close(row.information_ratio, (r-b).mean()/(r-b).std(ddof=1)*factor)
    assert row.n_days == days and row.n_periods == len(g)


def main():
    frozen = json.loads((SOURCE/'walkforward_top100.json').read_text())
    index = json.loads((SOURCE/'index_enhance.json').read_text())
    original_csv = read(SOURCE/'walkforward_top100.csv')
    legacy_summary = json.loads((SOURCE/'report_wind_ext16.json').read_text())
    full = read(DATA/'full_sample_statistics.csv')
    annual = read(DATA/'annual_statistics.csv')
    monthly = read(DATA/'monthly_returns.csv')
    nav = read(DATA/'period_nav.csv')
    evidence = read(DATA/'extension_pricing.csv')
    benchmark = read(DATA/'benchmark_daily_closes.csv')
    winda = benchmark[benchmark.code.eq('881001.WI')].set_index('date').close
    prices = {p.stem: pd.read_parquet(p).set_index('stock_id') for p in (DATA/'prices').glob('*.parquet')}
    assert max(prices) == END and len(prices) == 7
    assert nav.date.is_unique and nav.date.is_monotonic_increasing and nav.date.iloc[-1] == END
    blocks = {}
    for key, name in KEYS.items():
        p = read(DATA/f'{key}_period_returns.csv')
        blocks[key] = p
        w = read(DATA/f'{key}_target_weights.csv')
        assert len(p) == 145 and p.signal_date.nunique() == 145
        assert p.signal_date.tolist()[:139] == frozen['dates']
        assert p.end_date.max() == END and p.buy_date.max() == '2026-10-21'
        assert p.holding_days.sum() == 1446
        assert p.holding_days.iloc[139:].tolist() == [10, 10, 10, 9, 10, 7]
        assert p.complete.iloc[:-1].all() and not p.complete.iloc[-1]
        assert p.end_date.lt(p.buy_date.shift(-1)).sum() == 0
        assert p.end_date.gt(p.buy_date.shift(-1)).sum() == 5
        assert w.signal_date.nunique() == 145 and not w.duplicated(['signal_date', 'code']).any()
        close(w.groupby('signal_date').weight.sum(), 1)
        assert (w.weight > 0).all()
        if key == 'all_a':
            assert w.groupby('signal_date').size().eq(100).all()
            close(w.weight, .01)
            g, n = np.array(frozen['gross']), np.array(frozen['net'])
            b = original_csv.sell_date.map(winda).to_numpy()/original_csv.buy_date.map(winda).to_numpy()-1
        else:
            g = np.array(index[name]['ret']['ex20'])
            n = g-.003*np.array(index[name]['turnover']['ex20'])
            b = np.array(index[name]['bench'])
        assert np.array_equal(p.gross_return.iloc[:139], g)
        assert np.array_equal(p.net_return.iloc[:139], n)
        close(p.benchmark_return.iloc[:139], b)
        close(p.gross_return-p.net_return, .003*p.turnover)
        for kind in ['gross', 'net', 'benchmark']:
            compounded = np.cumprod(1+p[kind+'_return'].to_numpy())
            close(p[kind+'_nav'], compounded)
            close(nav[f'{key}_{kind}_nav'], np.r_[1, compounded])
        for r in p.iloc[139:].itertuples():
            e = evidence[(evidence.portfolio==key)&(evidence.signal_date==r.signal_date)]
            target = w[w.signal_date==r.signal_date].set_index('code').weight
            assert set(e.code) == set(target.index)
            close(e.weight, target.loc[e.code])
            a = prices[r.buy_date].loc[e.code]
            z = prices[r.end_date].loc[e.code]
            field = 'vwap' if r.complete else 'close'
            assert e.end_price_field.eq(field).all()
            buy = a.vwap.to_numpy()*a.adj_factor.to_numpy()
            sell = z[field].to_numpy()*z.adj_factor.to_numpy()
            close(e.buy_adj_vwap, buy, 1e-8)
            close(e.end_adjusted_price, sell, 1e-8)
            close(e.individual_return, sell/buy-1)
            close(r.gross_return, (e.weight*(sell/buy-1)).sum())
            close(r.benchmark_return, prices[r.end_date].loc[CODES[key], 'close']/prices[r.buy_date].loc[CODES[key], 'close']-1)
        for kind in ['gross', 'net']:
            f = full[(full.portfolio==key)&(full.kind==kind)].iloc[0]
            check_metrics(p, kind, f, full=True)
            ar = annual[(annual.portfolio==key)&(annual.kind==kind)].set_index('year')
            for year, g in p.groupby(p.signal_date.str[:4]):
                check_metrics(g, kind, ar.loc[int(year)])
            close(np.prod(1+ar.portfolio_return), p[kind+'_nav'].iloc[-1])
            mr = monthly[(monthly.portfolio==key)&(monthly.kind==kind)].set_index('month')
            for month, g in p[p.signal_date.str.startswith('2026')].groupby(p.signal_date.str[:7]):
                check_metrics(g, kind, mr.loc[month])
            close(np.prod(1+mr.portfolio_return), 1+ar.loc[2026, 'portfolio_return'])
    all_a = blocks['all_a']
    assert all_a.gross_nav.iloc[138] == 3.2712333460484984
    assert all_a.net_nav.iloc[138] == 2.510826421971125
    close(all_a.gross_nav.iloc[138]**(252/1390)-1, legacy_summary['ann_gross'], 1e-6)
    old_ext = read(SOURCE/'original_extension_returns.csv').set_index('signal_date')
    for r in all_a.iloc[139:144].itertuples():
        for field, old_field in [('gross_return','gross_return'),('net_return','net_return'),('benchmark_return','winda_return')]:
            close(getattr(r,field), old_ext.loc[r.signal_date,old_field])
    assert read(DATA/'database_vs_local_cache.csv').n_different.eq(0).all()
    assert read(DATA/'price_fallbacks.csv').empty

    # IC and coefficient diagnostics use frozen model outputs and mature labels only.
    ic = json.loads((DATA/'ic_summary.json').read_text())
    daily = read(DATA/'daily_rank_ic.csv')
    close(daily.rank_ic.mean(), ic['rank_ic_mean'])
    close(daily.rank_ic.mean()/daily.rank_ic.std(ddof=1), ic['icir'])
    close(daily.rank_ic.gt(0).mean(), ic['ic_win_rate'])
    assert len(daily)==1399 and daily.date.max()=='2026-10-15'
    diag = read(DATA/'daily_energy_diagnostics.csv')
    assert diag.date.max()==END and diag.label_end.dropna().max()==END
    for filename in ['diagnostic_score_reproduction.csv','extension_score_reproduction.csv']:
        repro = read(DATA/filename)
        assert repro.max_score_difference.max()<2e-6 and repro.rank_correlation.min()>.999999
    mon = read(DATA/'monthly_diagnostics.csv').set_index('month')
    means = diag[diag.date.str.startswith('2026')].groupby(diag.date.str[:7])
    for col in ['ic_score','ic_bull','ic_bear','ic_fric','alpha','beta','gamma']:
        close(mon[col], means[col].mean().loc[mon.index])
    close(mon.excess_pp, monthly.query("portfolio=='all_a' and kind=='net'").set_index('month').loc[mon.index,'excess_pp'])

    # Verify exact figure nodes, excess definition and the unsmoothed annual SVG.
    specs = {14: ('all_a', ['gross','net','benchmark']), 15: ('all_a',['gross','net']), 17: ('hs300',['gross','benchmark','excess']), 18: ('zz1000',['gross','benchmark','excess'])}
    for number,(key,fields) in specs.items():
        anchors = read(OUT/'display_data'/f'图{number:02d}_真实取样节点.csv')
        shown = read(OUT/'display_data'/f'图{number:02d}_平滑展示曲线.csv')
        assert anchors.date.tolist()==nav.date.tolist()
        shown_dates = pd.to_datetime(shown.date, format='mixed')
        for field in fields:
            expected = nav[f'{key}_{field if field!="excess" else "gross"}_nav'].to_numpy()
            if number==15 or field=='excess': expected = (expected-nav[f'{key}_benchmark_nav'].to_numpy())*100
            close(anchors[field], expected)
            exact = shown.set_index(shown_dates).loc[pd.to_datetime(nav.date),field]
            close(exact, expected)
    raw19 = read(OUT/'display_data/图19_年化折线源数据.csv')
    for key,label in [('all_a','全A Top100 有摩擦'),('hs300','沪深300增强'),('zz1000','中证1000增强')]:
        rows=raw19[raw19.series.eq(label)]
        assert rows.year.tolist()==list(range(2021,2027))
        close(rows.value, annual[(annual.portfolio==key)&(annual.kind=='net')].sort_values('year').annualized_excess_pp)
    svg=ET.parse(next((OUT/'figures').glob('图19_*.svg')))
    for color in ['#225c91','#b3443d','#2b817b']:
        paths=[n.get('d','') for n in svg.iter() if n.tag.endswith('path') and 'stroke: '+color in n.get('style','')]
        assert sum(len(re.findall(r'\bL\b',s))==5 and 'C' not in s and 'z' not in s.lower() for s in paths)==1

    # The editable Word and workbook must have exactly the CSV display values.
    word = next(OUT.glob('*.docx'))
    with zipfile.ZipFile(word) as z: assert z.testzip() is None
    doc = Document(word)
    assert len(doc.tables)==13 and len(doc.inline_shapes)==17
    headings=[p.text for p in doc.paragraphs if p.style.name=='Heading 1']
    assert sum(bool(re.match(r'^表\d+ ',s)) for s in headings)==9
    assert sum(bool(re.match(r'^图\d+ ',s)) for s in headings)==21
    book = pd.ExcelFile(OUT/'实验表格汇总_截至20261030.xlsx')
    for i,path in enumerate(sorted((OUT/'tables').glob('*.csv'))):
        table=pd.read_csv(path,dtype=str,keep_default_na=False)
        expected=[table.columns.tolist()]+table.values.tolist()
        assert [[c.text for c in row.cells] for row in doc.tables[i].rows]==expected
        sheet=pd.read_excel(book,sheet_name=book.sheet_names[i],dtype=str,keep_default_na=False)
        assert sheet.columns.tolist()==table.columns.tolist() and sheet.values.tolist()==table.values.tolist()
    for number,count in [('实验图表汇总_截至20261030.pdf',30),('更新曲线图_截至20261030.pdf',8)]:
        assert len(PdfReader(OUT/number).pages)==count
    for folder,total in [('figures',21),('tables',9)]:
        for ext in ['png','pdf','svg']: assert len(list((OUT/folder).glob('*.'+ext)))==total
        for path in (OUT/folder).glob('*.png'):
            with Image.open(path) as im: im.verify()
    metadata=json.loads((OUT/'图形样式与文字核对.json').read_text())
    for no in [1,2,3,4,5,6,7,12,13]:
        m=metadata[str(no)]
        assert sha(OUT/m['png'])==sha(SOURCE/m['original_reference'])
    result={
        'status':'PASS','cutoff':END,'original_139_periods_unchanged':True,
        'original_anchor_gross':float(all_a.gross_nav.iloc[138]),
        'original_anchor_net':float(all_a.net_nav.iloc[138]),
        'original_anchor_settlement':'2026-08-05',
        'final_gross_nav':float(all_a.gross_nav.iloc[-1]),'final_net_nav':float(all_a.net_nav.iloc[-1]),
        'final_winda_nav':float(all_a.benchmark_nav.iloc[-1]),
        'four_domains_periods_each':145,'all_a_stocks_each_period':100,
        'appended_periods':6,'mature_appended_periods_reproduced':5,
        'last_period_close_valuation':END,'last_period_trading_days':7,
        'total_exposure_days':1446,'historical_overlap_intervals_retained':5,
        'price_dates_used':sorted(prices),'price_fallbacks':0,
        'full_annual_monthly_compounding_and_metrics_checked':True,
        'ic_dates':1399,'ic_last_signal':'2026-10-15','label_end':END,
        'figure19_three_lines_six_vertices_no_smoothing':True,
        'all_actual_curve_nodes_retained':True,'original_word_color_and_series_contract_checked':True,
        'editable_tables':9,'figures':21,'extra_original_feature_tables':4,
        'word_csv_excel_values_identical':True,'pdf_pages':{'all_tables_figures':30,'updated_charts':8},
        'word_validation':'DOCX structure, table contents, picture count and dimensions; not a Word-engine pagination render',
        'visual_review':'Figures 14, 15, 18, 19, 20, 21 and tables 2, 8 inspected',
        'accounting':'original holding-period compounding, signal-year/month attribution; not continuous daily NAV',
    }
    (OUT/'校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

"""Independent FWL regression, portfolio accounting, exposure and document checks."""
from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import pandas as pd
from docx import Document
from pypdf import PdfReader
from PIL import Image
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]

def close(a,b,atol=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=atol)

def residual_fwl(g,field):
    # Remove group means first, then fit the one remaining within-industry ln-cap regressor.
    # This independently checks the dummy-matrix least-squares implementation.
    y=g.score-g.groupby('industry_id').score.transform('mean')
    log=np.log(g[field]);x=log-log.groupby(g.industry_id).transform('mean')
    beta=np.dot(x,y)/np.dot(x,x)
    return y-beta*x

def main():
    x=pd.read_parquet(OUT/'data/input_crosssections.parquet')
    r=pd.read_parquet(OUT/'data/residual_scores.parquet')
    h=pd.read_csv(OUT/'data/target_holdings.csv',float_precision='round_trip')
    p=pd.read_csv(OUT/'data/period_returns.csv',float_precision='round_trip')
    e=pd.read_csv(OUT/'data/period_exposures.csv',float_precision='round_trip')
    stats=pd.read_csv(OUT/'data/performance_summary.csv')
    annual=pd.read_csv(OUT/'data/annual_performance.csv')
    bucket=pd.read_csv(OUT/'data/cap_bucket_weights.csv')
    industry=pd.read_csv(OUT/'data/industry_weights.csv')
    original=pd.read_csv(OUT/'source_reference/original_period_returns.csv',float_precision='round_trip')
    hashes=json.loads((OUT/'source_reference/input_hashes.json').read_text())
    for name,digest in hashes.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        if '/stock_market/' in name:assert Path(name).stem<='2026-10-30',name
    assert x.exposure_valid.all() and not x.holding_return.isna().any()
    assert x.signal_date.nunique()==145 and not x.duplicated(['signal_date','code']).any()
    assert x.signal_date.max()=='2026-10-20' and p.end_date.max()=='2026-10-30'
    z=x.merge(r[['signal_date','code','residual','residual_sensitivity','neutral_selected','sensitivity_selected']],on=['signal_date','code'],validate='one_to_one')
    max_error=0;previous={s:set() for s in p.strategy.unique()}
    flagged=[];counts=[]
    for day,g in z.groupby('signal_date',sort=True):
        g=g.sort_values('code').copy();expected=residual_fwl(g,'total_cap')
        err=float(np.max(abs(expected-g.residual)));max_error=max(max_error,err)
        close(g.residual,expected,1e-11)
        close(g.residual_sensitivity,residual_fwl(g,'total_cap_price_share_sensitivity'),1e-11)
        if not g.cap_price_consistent.all():flagged.append(day)
        ranks=g.total_cap.rank(method='average',pct=True)
        small400=set(g.sort_values(['total_cap','code']).head(400).code)
        for strategy,column in [('original','score'),('neutral','residual'),('sensitivity','residual_sensitivity')]:
            chosen=g[g.guardian_pass].sort_values([column,'code'],ascending=[False,True]).head(100)
            t=h[(h.signal_date==day)&(h.strategy==strategy)].set_index('code')
            assert t.index.is_unique and len(t)==100 and set(t.index)==set(chosen.code)
            close(t.weight,.01);close(t.weight.sum(),1)
            q=p[(p.signal_date==day)&(p.strategy==strategy)].iloc[0]
            gross=chosen.holding_return.mean();close(q.gross_return,gross,5e-8 if strategy=='original' else 1e-12)
            turn=1-len(previous[strategy]&set(chosen.code))/100;previous[strategy]=set(chosen.code)
            close(q.turnover,turn);close(q.net_return,q.gross_return-.003*turn)
            exp=e[(e.signal_date==day)&(e.strategy==strategy)].iloc[0]
            close(exp.median_cap_yi,chosen.total_cap.median()/1e8)
            close(exp.mean_cap_yi,chosen.total_cap.mean()/1e8)
            close(exp.lt50_weight,chosen.total_cap.lt(50e8).mean())
            close(exp.lt100_weight,chosen.total_cap.lt(100e8).mean())
            close(exp.mean_cap_percentile,ranks.loc[chosen.index].mean())
            close(exp.bottom20_weight,ranks.loc[chosen.index].le(.2).mean())
            close(exp.bottom400_weight,chosen.code.isin(small400).mean())
            ln=np.log(g.total_cap);close(exp.mean_lncap_z,((np.log(chosen.total_cap)-ln.mean())/ln.std(ddof=0)).mean())
            iw=industry[(industry.signal_date==day)&(industry.strategy==strategy)]
            close(iw.portfolio_weight.sum(),1);close(iw.pool_equal_weight.sum(),1)
            close(iw.active_weight,iw.portfolio_weight-iw.pool_equal_weight)
            close(exp.industry_active_share,iw.active_weight.abs().sum()/2)
            close(exp.max_industry_deviation,iw.active_weight.abs().max())
            bw=bucket[(bucket.signal_date==day)&(bucket.strategy==strategy)];close(bw.portfolio_weight.sum(),1);close(bw.pool_equal_weight.sum(),1)
        counts.append(len(g))
    assert flagged==['2026-06-23','2026-07-21']
    for strategy,g in p.groupby('strategy',sort=False):
        assert len(g)==145 and g.holding_days.sum()==1446
        assert g.holding_days.iloc[-6:].tolist()==[10,10,10,9,10,7]
        assert g.end_date.gt(g.buy_date.shift(-1)).sum()==5
        assert g.complete.iloc[:-1].all() and not g.complete.iloc[-1]
        for kind in ['gross','net']:
            nav=np.cumprod(1+g[kind+'_return'].to_numpy());close(nav,g[kind+'_nav'])
            s=stats[(stats.strategy==strategy)&(stats.kind==kind)].iloc[0]
            close(s.final_nav,nav[-1]);close(s.annual_return,nav[-1]**(252/1446)-1)
            close(s.max_drawdown,(nav/np.maximum.accumulate(nav)-1).min())
            close(s.average_turnover,g.turnover.mean())
            a=annual[(annual.strategy==strategy)&(annual.kind==kind)].set_index('year')
            for year,block in g.groupby(g.signal_date.str[:4]):
                endpoint=np.prod(1+block[kind+'_return']);close(a.loc[int(year),'final_nav'],endpoint)
                close(a.loc[int(year),'annual_return'],endpoint**(252/block.holding_days.sum())-1)
            close(a.final_nav.prod(),nav[-1])
        if strategy=='original':
            assert np.array_equal(g.gross_return.to_numpy(),original.gross_return.to_numpy())
            assert np.array_equal(g.net_return.to_numpy(),original.net_return.to_numpy())
            close(g.gross_nav.iloc[138],3.2712333460484984)
            close(g.net_nav.iloc[-1],2.4333850250082403)
    means=pd.read_csv(OUT/'data/average_cap_exposures.csv').set_index('strategy')
    for strategy,g in e[e.cap_quality_ok].groupby('strategy'):
        assert len(g)==143 and means.loc[strategy,'n_periods']==143
        for c in ['median_cap_yi','lt50_weight','bottom20_weight','bottom400_weight','mean_lncap_z']:close(means.loc[strategy,c],g[c].mean())
    docpath=next(OUT.glob('*.docx'))
    with zipfile.ZipFile(docpath) as zipdoc:assert zipdoc.testzip() is None
    doc=Document(docpath);assert len(doc.tables)==6 and len(doc.inline_shapes)==8
    sec=doc.sections[0];assert all(s.width<=sec.page_width-sec.left_margin-sec.right_margin for s in doc.inline_shapes)
    book=pd.ExcelFile(OUT/'收益与市值行业对照.xlsx')
    for i,path in enumerate(sorted((OUT/'tables').glob('*.csv'))):
        df=pd.read_csv(path,dtype=str,keep_default_na=False);expected=[df.columns.tolist()]+df.values.tolist()
        assert [[c.text for c in row.cells] for row in doc.tables[i].rows]==expected
        sheet=pd.read_excel(book,sheet_name=book.sheet_names[i],dtype=str,keep_default_na=False)
        assert sheet.columns.tolist()==df.columns.tolist() and sheet.values.tolist()==df.values.tolist()
    assert len(PdfReader(OUT/'实验图表汇总.pdf').pages)==14
    for sub,count in [('figures',8),('tables',6)]:
        for ext in ['png','pdf','svg']:assert len(list((OUT/sub).glob('*.'+ext)))==count
        for path in (OUT/sub).glob('*.png'):
            with Image.open(path) as im:im.verify()
    result=dict(status='PASS',periods=145,stocks_per_portfolio_per_period=100,regression_candidate_rows=len(x),
                independently_checked='Within-industry demeaning + one-variable regression (FWL), independent of dummy-design OLS',
                max_residual_error=max_error,original_145_holdings_and_returns_preserved=True,guardian_filter_preserved=True,
                selection_sort='descending residual then stock code',new_model_training=False,
                cap_quality_flagged_dates=flagged,cap_exposure_summary_periods=143,industry_and_return_periods=145,
                last_signal='2026-10-20',last_buy='2026-10-21',last_valuation='2026-10-30',last_valuation_field='adjusted close',
                past_cutoff_prices_used=False,exposure_days=1446,historical_overlaps_retained=5,
                all_source_hashes_unchanged=True,word_tables=6,word_figures=8,pdf_pages=14,
                word_excel_csv_values_identical=True,word_validation='Structure and content; no Word-engine pagination rendering',
                visual_review='Figures 1,3,4,5,7,8 inspected; individual graphic files readable')
    (OUT/'校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    summary=json.loads((OUT/'结果摘要.json').read_text());summary['status']='PASS';(OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

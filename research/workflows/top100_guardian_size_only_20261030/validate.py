"""Independent single-variable covariance regression and portfolio/accounting checks."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]

def main():
    checks=[]
    def check(name, condition):
        assert condition,name
        checks.append(name)
    manifest=json.loads((OUT/'source_reference/input_hashes.json').read_text())
    for row in manifest:
        check('Frozen copy hash: '+row['copy'],hashlib.sha256((OUT/row['copy']).read_bytes()).hexdigest()==row['copy_sha256'])
        source=OUT.parents[1]/row['source']
        if source.exists():check('Original untouched: '+row['source'],hashlib.sha256(source.read_bytes()).hexdigest()==row['source_sha256'])
    f=pd.read_parquet(OUT/'data/input_crosssections.parquet')
    r=pd.read_parquet(OUT/'data/residual_scores.parquet')
    p=pd.read_csv(OUT/'data/period_returns.csv',float_precision='round_trip')
    h=pd.read_csv(OUT/'data/target_holdings.csv',float_precision='round_trip')
    perf=pd.read_csv(OUT/'data/performance_summary.csv',float_precision='round_trip')
    old=pd.read_csv(OUT/'source_reference/previous_period_returns.csv',float_precision='round_trip')
    oldh=pd.read_csv(OUT/'source_reference/previous_target_holdings.csv',float_precision='round_trip')
    ex=pd.read_csv(OUT/'data/period_exposures.csv',float_precision='round_trip')
    oldex=pd.read_csv(OUT/'source_reference/previous_period_exposures.csv',float_precision='round_trip')
    merged=f.merge(r[['signal_date','code','residual_size_only','residual_size_sensitivity','size_only_selected','size_sensitivity_selected']],on=['signal_date','code'],validate='one_to_one')
    check('All 145 input dates and 646039 rows retained',len(merged)==646039 and merged.signal_date.nunique()==145)
    check('No regression residuals assigned to Guardian rejects',merged.loc[~merged.guardian_pass,['residual_size_only','residual_size_sensitivity']].isna().all().all())
    max_error=0.
    for day,g in merged.groupby('signal_date'):
        safe=g[g.guardian_pass].copy()
        for key,capfield,resfield,selected in [('size_only','total_cap','residual_size_only','size_only_selected'),
                                             ('size_sensitivity','total_cap_price_share_sensitivity','residual_size_sensitivity','size_sensitivity_selected')]:
            # Independent scalar covariance/variance formula; industry is not used.
            log=np.log(safe[capfield]);x=log-log.mean()
            y=safe.score-safe.score.mean()
            expected=y-x*np.dot(x,y)/np.dot(x,x)
            err=float(np.max(abs(expected-safe[resfield])));max_error=max(max_error,err)
            assert err<1e-10,(day,key,err)
            test=safe.assign(test_residual=expected).sort_values(['test_residual','code'],ascending=[False,True]).head(100)
            assert set(test.code)==set(g.loc[g[selected],'code'])
            held=h[(h.strategy==key)&(h.signal_date==day)]
            assert set(held.code)==set(test.code) and len(held)==100 and held.weight.eq(.01).all()
            period=p[(p.strategy==key)&(p.signal_date==day)].iloc[0]
            assert abs(period.gross_return-test.holding_return.mean())<1e-14
            e=ex[(ex.strategy==key)&(ex.signal_date==day)].iloc[0]
            assert abs(e.median_cap_yi-test.total_cap.median()/1e8)<1e-12
            assert abs(e.lt50_weight-test.total_cap.lt(50e8).mean())<1e-12
            pool=g.industry_id.value_counts(normalize=True)
            active=test.industry_id.value_counts(normalize=True).reindex(pool.index,fill_value=0)-pool
            assert abs(e.industry_active_share-active.abs().sum()/2)<1e-12
    check('All after-Guardian residuals match independent covariance/variance formula',max_error<1e-10)
    check('All main/sensitivity Top100 sets, individual returns and exposures independently reproduced',True)
    for newkey,oldkey in [('original','original'),('size_industry','neutral_after')]:
        a=p[p.strategy==newkey].sort_values('signal_date');b=old[old.strategy==oldkey].sort_values('signal_date')
        for col in ['gross_return','net_return','turnover','benchmark_return','gross_nav','net_nav','benchmark_nav']:
            check(f'{newkey} frozen {col} unchanged',np.array_equal(a[col].to_numpy(),b[col].to_numpy()))
        aa=h[h.strategy==newkey].sort_values(['signal_date','code']);bb=oldh[oldh.strategy==oldkey].sort_values(['signal_date','code'])
        check(f'{newkey} frozen holdings unchanged',np.array_equal(aa[['signal_date','code']].to_numpy(),bb[['signal_date','code']].to_numpy()))
        ae=ex[ex.strategy==newkey].sort_values('signal_date');be=oldex[oldex.strategy==oldkey].sort_values('signal_date')
        for col in ['median_cap_yi','mean_lncap_z','lt50_weight','bottom20_weight','industry_active_share']:
            check(f'{newkey} exposure reference unchanged: {col}',np.allclose(ae[col],be[col],rtol=0,atol=1e-12))
    for key,g in p.groupby('strategy'):
        assert len(g)==145 and g.holding_days.sum()==1446 and g.end_date.max()=='2026-10-30'
        prev=set()
        for period in g.itertuples():
            codes=set(h.loc[(h.strategy==key)&(h.signal_date==period.signal_date),'code'])
            to=1-len(prev&codes)/100;prev=codes
            assert abs(to-period.turnover)<1e-12
            assert abs(period.net_return-(period.gross_return-.003*to))<1e-12
        for kind in ['gross','net']:
            nav=np.cumprod(1+g[kind+'_return'].to_numpy())
            s=perf[(perf.strategy==key)&(perf.kind==kind)].iloc[0]
            assert abs(s.final_nav-nav[-1])<1e-12
            assert abs(s.annual_return-(nav[-1]**(252/1446)-1))<1e-12
            assert abs(s.max_drawdown-(nav/np.maximum.accumulate(nav)-1).min())<1e-12
        check(f'{key}: 145 periods, cutoff, turnover, fees, NAV, CAGR and period-end drawdown',True)
    check('Exactly two flagged cap dates',sorted(ex.loc[~ex.cap_quality_ok,'signal_date'].unique())==['2026-06-23','2026-07-21'])
    avg=pd.read_csv(OUT/'data/average_cap_exposures.csv').set_index('strategy')
    for key,g in ex[ex.cap_quality_ok].groupby('strategy'):
        assert len(g)==143 and avg.loc[key,'n_periods']==143
        assert abs(g.lt50_weight.mean()-avg.loc[key,'lt50_weight'])<1e-12
    check('Size summaries use 143 valid dates',True)
    diagnostics=pd.read_csv(OUT/'data/regression_diagnostics.csv')
    check('Exactly intercept and ln cap: every OLS design rank is 2',diagnostics.design_rank.eq(2).all())
    check('Residuals are ln-cap orthogonal at all dates',diagnostics.residual_lncap_corr.abs().max()<1e-10)
    result={'status':'PASS','checks':checks,'check_count':len(checks),'max_independent_residual_error':max_error}
    (OUT/'校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

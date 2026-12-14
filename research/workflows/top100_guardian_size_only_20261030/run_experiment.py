"""Compare size-only and size-plus-industry OLS after the same Guardian filter."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from common import stats, INDUSTRY_NAMES, BUCKETS, EDGES

OUT = Path(__file__).resolve().parents[1]
KEYS = ['original', 'size_industry', 'size_only', 'size_sensitivity']

def regression(f, cap):
    """Unweighted OLS of raw Score on intercept and ln cap only."""
    log=np.log(cap.to_numpy(float));mu=log.mean();sd=log.std(ddof=0)
    assert np.isfinite(log).all() and sd>0
    x=(log-mu)/sd
    X=np.column_stack([np.ones(len(f)),x])
    y=f.score.to_numpy(float)
    beta,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
    assert rank==2 and X.shape[1]==2
    resid=y-X@beta
    correlation=float(np.corrcoef(resid,log)[0,1])
    orthogonality=float(np.max(abs(X.T@resid))/len(f))
    assert abs(correlation)<1e-10 and orthogonality<1e-10 and abs(resid.mean())<1e-10
    # Industry is observed only for diagnostics, never included in X.
    groups=pd.Series(resid,index=f.index).groupby(f.industry_id).mean()
    return resid,dict(n_regression=len(f),n_guardian=int(f.guardian_pass.sum()),
        n_industries=f.industry_id.nunique(),design_rank=int(rank),ln_cap_beta=float(beta[1]/sd),
        r_squared=float(1-np.sum(resid**2)/np.sum((y-y.mean())**2)),
        raw_score_lncap_corr=float(np.corrcoef(y,log)[0,1]),residual_lncap_corr=correlation,
        guardian_residual_lncap_corr=correlation,max_industry_residual_mean=float(groups.abs().max()),
        mean_residual=float(resid.mean()),normal_equation_error=orthogonality)

def main():
    data = pd.read_parquet(OUT/'data/input_crosssections.parquet')
    previous = pd.read_parquet(OUT/'source_reference/previous_residual_scores.parquet')
    data = data.merge(previous[['signal_date','code','residual_after','neutral_after_selected']],
                      on=['signal_date','code'], validate='one_to_one').rename(columns={'residual_after':'residual_size_industry','neutral_after_selected':'size_industry_selected'})
    base = pd.read_csv(OUT/'source_reference/original_period_returns.csv', float_precision='round_trip')
    oldp = pd.read_csv(OUT/'source_reference/previous_period_returns.csv', float_precision='round_trip').set_index(['strategy','signal_date'])
    frames = {day:g.sort_values('code').reset_index(drop=True) for day,g in data.groupby('signal_date')}
    last = {k:set() for k in KEYS}
    periods=[]; holdings=[]; diagnostics=[]; scores=[]; exposures=[]; industries=[]; buckets=[]; quintiles=[]
    for i,p in enumerate(base.itertuples()):
        f = frames[p.signal_date].copy()
        assert f.exposure_valid.all() and f.holding_return.notna().all()
        safe = f[f.guardian_pass].copy()
        assert len(safe) >= 100
        # Only Guardian survivors enter the regression. Guardian probabilities are never recalculated.
        residual, diag = regression(safe, safe.total_cap)
        f['residual_size_only'] = np.nan
        f.loc[safe.index,'residual_size_only'] = residual
        f['residual_size_sensitivity'] = f.residual_size_only
        if not f.cap_price_consistent.all():
            residual2,_ = regression(safe, safe.total_cap_price_share_sensitivity)
            f.loc[safe.index,'residual_size_sensitivity'] = residual2
        f['cap_yi'] = f.total_cap/1e8
        f['cap_percentile'] = f.total_cap.rank(method='average',pct=True)
        f['size_rank'] = f.sort_values(['total_cap','code']).reset_index().reset_index().set_index('index')['level_0']+1
        logcap = np.log(f.total_cap)
        f['lncap_z'] = (logcap-logcap.mean())/logcap.std(ddof=0)
        f['safe_lncap_z'] = (logcap-logcap[f.guardian_pass].mean())/logcap[f.guardian_pass].std(ddof=0)
        f['bucket'] = pd.cut(f.cap_yi, EDGES, labels=BUCKETS, right=False)
        pool_ind = f.industry_id.value_counts(normalize=True).sort_index()
        safe_ind = safe.industry_id.value_counts(normalize=True).reindex(pool_ind.index,fill_value=0)
        selection = {
            'original': f[f.original_selected],
            'size_industry': f[f.size_industry_selected],
            'size_only': f[f.guardian_pass].sort_values(['residual_size_only','code'],ascending=[False,True]).head(100),
            'size_sensitivity': f[f.guardian_pass].sort_values(['residual_size_sensitivity','code'],ascending=[False,True]).head(100),
        }
        before_safe = f.loc[f.guardian_pass,'residual_size_industry']
        diag.update(signal_date=p.signal_date,n_eligible=len(f),cap_quality_ok=bool(f.cap_price_consistent.all()),
                    size_industry_safe_lncap_corr=float(np.corrcoef(before_safe,logcap[f.guardian_pass])[0,1]),
                    size_industry_safe_max_industry_mean=float(before_safe.groupby(safe.industry_id).mean().abs().max()),
                    size_industry_overlap=len(set(selection['size_industry'].code)&set(selection['size_only'].code)),
                    original_size_only_overlap=len(set(selection['original'].code)&set(selection['size_only'].code)),
                    size_sensitivity_overlap=len(set(selection['size_only'].code)&set(selection['size_sensitivity'].code)))
        diagnostics.append(diag)
        for key,h in selection.items():
            assert len(h)==100 and h.code.nunique()==100 and h.guardian_pass.all()
            f[key+'_selected'] = f.code.isin(h.code)
            codes=set(h.code);turnover=1-len(last[key]&codes)/100;last[key]=codes
            gross=float(h.holding_return.to_numpy(float).mean());net=gross-.003*turnover
            if key in ['original','size_industry']:
                old = oldp.loc[('original' if key=='original' else 'neutral_after',p.signal_date)]
                assert abs(gross-old.gross_return)<5e-8 and abs(turnover-old.turnover)<1e-12
                gross=float(old.gross_return);net=float(old.net_return)
            periods.append(dict(strategy=key,signal_date=p.signal_date,buy_date=p.buy_date,end_date=p.end_date,
                                holding_days=p.holding_days,complete=p.complete,gross_return=gross,net_return=net,
                                benchmark_return=p.benchmark_return,turnover=turnover))
            h=h.copy();h['strategy']=key;h['weight']=.01;h['buy_date']=p.buy_date;h['end_date']=p.end_date
            holdings.append(h[['strategy','signal_date','buy_date','end_date','code','weight','score','residual_size_industry','residual_size_only',
                               'residual_size_sensitivity','holding_return','total_cap','float_a_cap','industry_id','cap_price_consistent']])
            hi=h.industry_id.value_counts(normalize=True).reindex(pool_ind.index,fill_value=0)
            active=hi-pool_ind;safeactive=hi-safe_ind
            exposures.append(dict(strategy=key,signal_date=p.signal_date,year=int(p.signal_date[:4]),cap_quality_ok=diag['cap_quality_ok'],
                mean_cap_yi=float(h.cap_yi.mean()),median_cap_yi=float(h.cap_yi.median()),
                p10_cap_yi=float(h.cap_yi.quantile(.1)),p90_cap_yi=float(h.cap_yi.quantile(.9)),
                median_float_a_cap_yi=float(h.float_a_cap.median()/1e8),mean_cap_percentile=float(h.cap_percentile.mean()),
                mean_lncap_z=float(h.lncap_z.mean()),safe_mean_lncap_z=float(h.safe_lncap_z.mean()),
                lt30_weight=float(h.cap_yi.lt(30).mean()),lt50_weight=float(h.cap_yi.lt(50).mean()),lt100_weight=float(h.cap_yi.lt(100).mean()),
                bottom20_weight=float(h.cap_percentile.le(.2).mean()),bottom400_weight=float(h.size_rank.le(400).mean()),
                industry_active_share=float(active.abs().sum()/2),max_industry_deviation=float(active.abs().max()),
                safe_industry_active_share=float(safeactive.abs().sum()/2),safe_max_industry_deviation=float(safeactive.abs().max()),
                n_industries=int(h.industry_id.nunique())))
            for ind in pool_ind.index:
                industries.append(dict(strategy=key,signal_date=p.signal_date,industry_id=ind,industry_name=INDUSTRY_NAMES[ind],
                    portfolio_weight=float(hi[ind]),pool_equal_weight=float(pool_ind[ind]),safe_equal_weight=float(safe_ind[ind]),
                    active_weight=float(active[ind]),safe_active_weight=float(safeactive[ind])))
            for b in BUCKETS:
                buckets.append(dict(strategy=key,signal_date=p.signal_date,cap_quality_ok=diag['cap_quality_ok'],bucket=b,
                    portfolio_weight=float(h.bucket.eq(b).mean()),pool_equal_weight=float(f.bucket.eq(b).mean()),
                    safe_equal_weight=float(f.loc[f.guardian_pass,'bucket'].eq(b).mean())))
        f['quintile']=np.ceil(f.cap_percentile*5).clip(1,5).astype(int)
        for q,g in f.groupby('quintile'):
            s=g[g.guardian_pass]
            quintiles.append(dict(signal_date=p.signal_date,quintile=q,cap_quality_ok=diag['cap_quality_ok'],
                pool_weight=len(g)/len(f),safe_weight=len(s)/len(safe),guardian_pass_rate=float(g.guardian_pass.mean()),
                size_only_safe_residual_std_relative=float(s.residual_size_only.std(ddof=0)/f.loc[f.guardian_pass,'residual_size_only'].std(ddof=0)),
                **{k+'_weight':float(g[k+'_selected'].sum()/100) for k in KEYS}))
        scores.append(f[['signal_date','code','score','guardian_pass','residual_size_industry','residual_size_only',
                         'residual_size_sensitivity','industry_id','total_cap']+[k+'_selected' for k in KEYS]])
        if (i+1)%25==0 or i==144:print(f'Computed {i+1}/145 cross-sections',flush=True)
    p=pd.DataFrame(periods);perf=[];annual=[]
    for key in KEYS:
        mask=p.strategy.eq(key);g=p[mask]
        for kind in ['gross','net','benchmark']:p.loc[mask,kind+'_nav']=(1+g[kind+'_return']).cumprod()
        for kind in ['gross','net']:
            perf.append(dict(strategy=key,kind=kind,**stats(g,kind)))
            for year,h in g.groupby(g.signal_date.str[:4]):annual.append(dict(strategy=key,kind=kind,year=int(year),**stats(h,kind)))
    h=pd.concat(holdings,ignore_index=True);h['industry_name']=h.industry_id.map(dict(enumerate(INDUSTRY_NAMES)))
    ex=pd.DataFrame(exposures);good=ex[ex.cap_quality_ok]
    avg=good.groupby('strategy').mean(numeric_only=True).drop(columns=['year','cap_quality_ok']);avg['n_periods']=good.groupby('strategy').size()
    outputs={'period_returns':p,'performance_summary':pd.DataFrame(perf),'annual_performance':pd.DataFrame(annual),
             'regression_diagnostics':pd.DataFrame(diagnostics),'target_holdings':h,'period_exposures':ex,
             'average_cap_exposures':avg.reset_index(),'industry_weights':pd.DataFrame(industries),
             'cap_bucket_weights':pd.DataFrame(buckets),'cap_quintile_diagnostics':pd.DataFrame(quintiles),
             'annual_cap_exposures':good.groupby(['strategy','year']).mean(numeric_only=True).reset_index(),
             'latest_holdings':h[h.signal_date.eq(h.signal_date.max())&h.strategy.isin(KEYS[:3])],
             'guardian_then_size_only_target_weights':h[h.strategy.eq('size_only')][['signal_date','code','weight']]}
    for name,df in outputs.items():df.to_csv(OUT/'data'/f'{name}.csv',index=False)
    pd.concat(scores,ignore_index=True).to_parquet(OUT/'data/residual_scores.parquet',index=False)
    old_cost=p[p.strategy.eq('original')].sort_values('signal_date').reset_index(drop=True)
    new_cost=p[p.strategy.eq('size_only')].sort_values('signal_date').reset_index(drop=True)
    pd.DataFrame([
        dict(case='original_actual',net_nav=float(old_cost.net_nav.iloc[-1])),
        dict(case='size_only_actual',net_nav=float(new_cost.net_nav.iloc[-1])),
        dict(case='size_only_with_original_period_cost_diagnostic',net_nav=float(np.prod(1+new_cost.gross_return-.003*old_cost.turnover)))
    ]).to_csv(OUT/'data/cost_diagnostic.csv',index=False)
    summary=dict(cutoff='2026-10-30',latest_signal=h.signal_date.max(),strategies=KEYS,
                 formula='original Score ~ intercept + ln(total market cap); unweighted OLS within fixed Guardian survivors; no industry regressors',
                 periods=145,exposure_days=int(p[p.strategy.eq('original')].holding_days.sum()),
                 size_valid_periods=143,performance=perf,average_exposures=avg.reset_index().to_dict('records'),
                 latest_exposures=ex[ex.signal_date.eq(h.signal_date.max())].to_dict('records'),
                 diagnostics=pd.DataFrame(diagnostics).mean(numeric_only=True).to_dict(),
                 limits='Size-only residual is orthogonal to ln cap in Guardian survivors; industry means are unconstrained and selected Top100 is not strictly size neutral. Same inherited period-overlap accounting and timing limitations.')
    (OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(pd.DataFrame(perf)[['strategy','kind','final_nav','annual_return','max_drawdown','average_turnover']].to_string(index=False))
    print(avg[['median_cap_yi','mean_lncap_z','lt50_weight','bottom20_weight']].to_string())
    print('Mean safe residual correlation combined/size-only:',pd.DataFrame(diagnostics)[['size_industry_safe_lncap_corr','guardian_residual_lncap_corr']].mean().to_dict())

if __name__=='__main__':main()

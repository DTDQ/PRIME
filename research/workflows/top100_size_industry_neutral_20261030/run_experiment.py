"""OLS residual ranking of frozen PRIME scores, preserving the original risk filter."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parents[1]
LABELS={'original':'原版Top100','neutral':'市值行业残差Top100','sensitivity':'两异常日股本×收盘价敏感性'}
INDUSTRY_NAMES=['石油石化','煤炭','有色金属','电力及公用事业','钢铁','基础化工','建筑','建材','轻工制造','机械','电力设备及新能源','国防军工','汽车','商贸零售','消费者服务','家电','纺织服装','医药','食品饮料','农林牧渔','银行','非银行金融','房地产','交通运输','电子','通信','计算机','传媒','综合','证券','保险','多元金融']
BUCKETS=['<30亿','30–50亿','50–100亿','100–200亿','200–500亿','≥500亿']
EDGES=[0,30,50,100,200,500,np.inf]

def regression(f,cap):
    # Centering/scaling ln(cap) improves numerical conditioning without changing its column space.
    log=np.log(cap.to_numpy(float));mu=log.mean();sd=log.std(ddof=0)
    x=(log-mu)/sd;cats=np.sort(f.industry_id.unique())
    X=np.column_stack([np.ones(len(f)),x]+[f.industry_id.eq(c).to_numpy(float) for c in cats[1:]])
    y=f.score.to_numpy(float)
    beta,_,rank,s=np.linalg.lstsq(X,y,rcond=None)
    assert rank==X.shape[1]
    resid=y-X@beta
    correlation=float(np.corrcoef(resid,log)[0,1])
    orthogonality=float(np.max(abs(X.T@resid))/len(f))
    groups=pd.Series(resid,index=f.index).groupby(f.industry_id).mean()
    assert abs(correlation)<1e-10 and orthogonality<1e-10 and groups.abs().max()<1e-10
    safe=f.guardian_pass.to_numpy()
    stats=dict(n_regression=len(f),n_guardian=int(safe.sum()),n_industries=len(cats),design_rank=int(rank),
               ln_cap_beta=float(beta[1]/sd),r_squared=float(1-np.sum(resid**2)/np.sum((y-y.mean())**2)),
               raw_score_lncap_corr=float(np.corrcoef(y,log)[0,1]),residual_lncap_corr=correlation,
               guardian_residual_lncap_corr=float(np.corrcoef(resid[safe],log[safe])[0,1]),
               max_industry_residual_mean=float(groups.abs().max()),normal_equation_error=orthogonality)
    return resid,stats

def stats(p,kind):
    r=p[kind+'_return'].to_numpy();b=p.benchmark_return.to_numpy();n=len(p);days=p.holding_days.sum()
    nav=np.cumprod(1+r);bn=np.cumprod(1+b);relative=nav/bn
    ann=nav[-1]**(252/days)-1;ba=bn[-1]**(252/days)-1;ppy=252*n/days
    return dict(final_nav=float(nav[-1]),cumulative_return=float(nav[-1]-1),annual_return=float(ann),
                benchmark_return=float(bn[-1]-1),benchmark_annual_return=float(ba),cumulative_excess_pp=float(nav[-1]-bn[-1]),
                annual_excess_pp=float(ann-ba),max_drawdown=float((nav/np.maximum.accumulate(nav)-1).min()),
                relative_max_drawdown=float((relative/np.maximum.accumulate(relative)-1).min()),
                volatility=float(r.std(ddof=1)*np.sqrt(ppy)),information_ratio=float((r-b).mean()/(r-b).std(ddof=1)*np.sqrt(ppy)),
                average_turnover=float(p.turnover.mean()),periods=n,exposure_days=int(days))

def main():
    data=pd.read_parquet(OUT/'data/input_crosssections.parquet')
    baseline=pd.read_csv(OUT/'source_reference/original_period_returns.csv',float_precision='round_trip')
    frames={day:f.copy().sort_values('code').reset_index(drop=True) for day,f in data.groupby('signal_date')}
    period_rows=[];targets=[];regression_rows=[];regression_data=[];exposures=[];buckets=[];industries=[];pool_rows=[]
    previous={k:set() for k in LABELS};quality=pd.read_csv(OUT/'data/input_quality.csv').set_index('signal_date')
    for i,p in enumerate(baseline.itertuples()):
        f=frames[p.signal_date];f=f[f.exposure_valid].copy()
        assert len(f)==len(frames[p.signal_date]),'Missing exposures require an explicit matched-universe control'
        f['residual'],diag=regression(f,f.total_cap)
        residual2=f.residual.to_numpy().copy()
        if not f.cap_price_consistent.all():residual2,_=regression(f,f.total_cap_price_share_sensitivity)
        f['residual_sensitivity']=residual2
        f['cap_yi']=f.total_cap/1e8
        f['cap_percentile']=f.total_cap.rank(method='average',pct=True)
        f['size_rank']=f.sort_values(['total_cap','code']).reset_index().reset_index().set_index('index')['level_0']+1
        f['lncap_z']=(np.log(f.total_cap)-np.log(f.total_cap).mean())/np.log(f.total_cap).std(ddof=0)
        f['bucket']=pd.cut(f.cap_yi,EDGES,labels=BUCKETS,right=False)
        pool_ind=f.industry_id.value_counts(normalize=True)
        selections={'original':f[f.original_selected],
                    'neutral':f[f.guardian_pass].sort_values(['residual','code'],ascending=[False,True]).head(100),
                    'sensitivity':f[f.guardian_pass].sort_values(['residual_sensitivity','code'],ascending=[False,True]).head(100)}
        diag.update(signal_date=p.signal_date,original_neutral_overlap=len(set(selections['original'].code)&set(selections['neutral'].code)),
                    neutral_sensitivity_overlap=len(set(selections['neutral'].code)&set(selections['sensitivity'].code)),
                    cap_quality_ok=bool(f.cap_price_consistent.all()))
        regression_rows.append(diag)
        f['neutral_selected']=f.code.isin(selections['neutral'].code)
        f['sensitivity_selected']=f.code.isin(selections['sensitivity'].code)
        regression_data.append(f[['signal_date','code','score','residual','residual_sensitivity','guardian_pass','industry_id','total_cap','neutral_selected','sensitivity_selected']])
        pool_rows.append(dict(signal_date=p.signal_date,n=len(f),cap_quality_ok=bool(f.cap_price_consistent.all()),
                              median_cap_yi=float(f.cap_yi.median()),mean_cap_yi=float(f.cap_yi.mean()),lt50_weight=float(f.cap_yi.lt(50).mean()),
                              lt100_weight=float(f.cap_yi.lt(100).mean()),bottom400_weight=float(f.size_rank.le(400).mean())))
        for key,h in selections.items():
            assert len(h)==100 and h.code.nunique()==100 and h.guardian_pass.all()
            codes=set(h.code)
            to=1-len(previous[key]&codes)/100;previous[key]=codes
            returns=h.holding_return.to_numpy();assert np.isfinite(returns).all()
            gross=float(returns.mean())
            if key=='original':
                assert abs(gross-p.gross_return)<5e-8
                assert abs(to-p.turnover)<1e-12
                gross=p.gross_return;net=p.net_return
            else:net=gross-.003*to
            period_rows.append(dict(strategy=key,signal_date=p.signal_date,buy_date=p.buy_date,end_date=p.end_date,
                                    holding_days=p.holding_days,complete=p.complete,gross_return=gross,net_return=net,
                                    benchmark_return=p.benchmark_return,turnover=to))
            h=h.copy();h['strategy']=key;h['weight']=.01;h['buy_date']=p.buy_date;h['end_date']=p.end_date
            targets.append(h[['strategy','signal_date','buy_date','end_date','code','weight','score','residual','holding_return','total_cap','float_a_cap','industry_id','cap_price_consistent']])
            active=h.industry_id.value_counts(normalize=True).reindex(pool_ind.index,fill_value=0)-pool_ind
            e=dict(strategy=key,signal_date=p.signal_date,year=int(p.signal_date[:4]),cap_quality_ok=bool(f.cap_price_consistent.all()),
                   mean_cap_yi=float(h.cap_yi.mean()),median_cap_yi=float(h.cap_yi.median()),p10_cap_yi=float(h.cap_yi.quantile(.1)),
                   p90_cap_yi=float(h.cap_yi.quantile(.9)),geometric_mean_cap_yi=float(np.exp(np.log(h.total_cap).mean())/1e8),
                   median_float_a_cap_yi=float(h.float_a_cap.median()/1e8),mean_cap_percentile=float(h.cap_percentile.mean()),
                   mean_lncap_z=float(h.lncap_z.mean()),lt30_weight=float(h.cap_yi.lt(30).mean()),lt50_weight=float(h.cap_yi.lt(50).mean()),
                   lt100_weight=float(h.cap_yi.lt(100).mean()),bottom20_weight=float(h.cap_percentile.le(.2).mean()),
                   bottom400_weight=float(h.size_rank.le(400).mean()),industry_active_share=float(active.abs().sum()/2),
                   max_industry_deviation=float(active.abs().max()),n_industries=int(h.industry_id.nunique()))
            exposures.append(e)
            for b in BUCKETS:
                buckets.append(dict(strategy=key,signal_date=p.signal_date,bucket=b,cap_quality_ok=e['cap_quality_ok'],
                                    portfolio_weight=float(h.bucket.eq(b).mean()),pool_equal_weight=float(f.bucket.eq(b).mean())))
            for ind in sorted(pool_ind.index):
                industries.append(dict(strategy=key,signal_date=p.signal_date,industry_id=ind,industry_name=INDUSTRY_NAMES[ind],
                                        portfolio_weight=float(h.industry_id.eq(ind).mean()),pool_equal_weight=float(pool_ind[ind]),
                                        active_weight=float(active[ind])))
        if (i+1)%25==0 or i==len(baseline)-1:print('Ran',i+1,'/',len(baseline),flush=True)
    p=pd.DataFrame(period_rows);all_stats=[];annual=[]
    for key in LABELS:
        mask=p.strategy.eq(key);q=p[mask]
        for kind in ['gross','net','benchmark']:p.loc[mask,kind+'_nav']=(1+q[kind+'_return']).cumprod()
        for kind in ['gross','net']:
            all_stats.append(dict(strategy=key,kind=kind,**stats(q,kind)))
            for year,g in q.groupby(q.signal_date.str[:4]):annual.append(dict(strategy=key,kind=kind,year=int(year),**stats(g,kind)))
    p.to_csv(OUT/'data/period_returns.csv',index=False)
    pd.DataFrame(all_stats).to_csv(OUT/'data/performance_summary.csv',index=False)
    pd.DataFrame(annual).to_csv(OUT/'data/annual_performance.csv',index=False)
    pd.DataFrame(regression_rows).to_csv(OUT/'data/regression_diagnostics.csv',index=False)
    pd.concat(regression_data,ignore_index=True).to_parquet(OUT/'data/residual_scores.parquet',index=False)
    holdings=pd.concat(targets,ignore_index=True);holdings['industry_name']=holdings.industry_id.map(dict(enumerate(INDUSTRY_NAMES)))
    holdings.to_csv(OUT/'data/target_holdings.csv',index=False)
    holdings[holdings.strategy.eq('neutral')][['signal_date','code','weight']].to_csv(OUT/'data/neutral_target_weights.csv',index=False)
    latest=holdings.signal_date.max()
    holdings[holdings.signal_date.eq(latest)&holdings.strategy.isin(['original','neutral'])].sort_values(['strategy','total_cap']).to_csv(OUT/'data/latest_holdings.csv',index=False)
    ex=pd.DataFrame(exposures);ex.to_csv(OUT/'data/period_exposures.csv',index=False)
    pd.DataFrame(buckets).to_csv(OUT/'data/cap_bucket_weights.csv',index=False)
    pd.DataFrame(industries).to_csv(OUT/'data/industry_weights.csv',index=False)
    pd.DataFrame(pool_rows).to_csv(OUT/'data/pool_summary.csv',index=False)
    good=ex[ex.cap_quality_ok]
    full_ex=good.groupby('strategy').mean(numeric_only=True).drop(columns=['year','cap_quality_ok']);full_ex['n_periods']=good.groupby('strategy').size()
    full_ex.to_csv(OUT/'data/average_cap_exposures.csv')
    year_ex=good.groupby(['strategy','year']).mean(numeric_only=True).drop(columns=['cap_quality_ok']);year_ex['n_periods']=good.groupby(['strategy','year']).size()
    year_ex.to_csv(OUT/'data/annual_cap_exposures.csv')
    summary=dict(status='COMPUTED',cutoff='2026-10-30',latest_signal=latest,regression_universe='original eligible universe before Guardian; equal-weight OLS',
                 regression='raw_score = intercept + beta*ln(total_market_cap) + industry dummies + residual',
                 selection='fixed original Guardian pass list; descending residual then stock code; top 100, equal weight',
                 performance=all_stats,average_exposures=full_ex.reset_index().to_dict('records'),
                 latest_exposures=ex[ex.signal_date.eq(latest)].to_dict('records'),
                 mean_original_neutral_overlap=float(pd.DataFrame(regression_rows).original_neutral_overlap.mean()),
                 max_abs_residual_logcap_correlation=float(pd.DataFrame(regression_rows).residual_lncap_corr.abs().max()),
                 cap_flagged_dates=quality[quality.n_inconsistent_cap_price.gt(0)].index.tolist(),
                 primary_cap_summary_periods=int(good[good.strategy.eq('neutral')].shape[0]),
                 sensitivity='only replace cap on two inconsistent dates by contemporaneous total shares times close; re-run selection and subsequent turnover',
                 limits='Residual is neutral over the regression universe, not necessarily over Guardian survivors or the selected long-only Top100. Original period-overlap accounting and data-timing limitations retained.')
    (OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(pd.DataFrame(all_stats)[['strategy','kind','final_nav','annual_return','annual_excess_pp','max_drawdown','average_turnover']].to_string(index=False),flush=True)
    print(full_ex[['median_cap_yi','mean_lncap_z','lt50_weight','bottom20_weight','bottom400_weight']].to_string(),flush=True)

if __name__=='__main__':main()

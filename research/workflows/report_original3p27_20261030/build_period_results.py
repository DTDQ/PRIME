"""Extend the frozen 3.271233 experiment using its original period-compounding convention."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
OLD=ROOT/'outputs/report_experiments_20261031'
END='2026-10-30';KEYS={'all_a':('全A Top100','881001.WI'),'hs300':('沪深300','000300.SH'),'zz500':('中证500','000905.SH'),'zz1000':('中证1000','000852.SH')}
COST=.003
PRICES={};FALLBACKS=[];EVIDENCE=[];USED_PATHS=set()

def prices(day):
    assert day<=END,day
    if day not in PRICES:
        p=OUT/'data/prices'/f'{day}.parquet'
        if not p.exists():p=ROOT/'data/stock_market'/f'{day}.parquet'
        if not p.exists():p=ROOT/'outputs/omniprime_scheduler/data/stock_market'/f'{day}.parquet'
        f=pd.read_parquet(p,columns=['stock_id','vwap','close','adj_factor']).set_index('stock_id')
        assert f.index.is_unique
        PRICES[day]=f;USED_PATHS.add(str(p.relative_to(ROOT)))
    return PRICES[day]

def stock_price(day,ids,field,key,signal):
    f=prices(day).reindex(ids);v=f[field].to_numpy(float);adj=f.adj_factor.to_numpy(float)
    bad=~np.isfinite(v)|(v<=0)
    if bad.any() and field=='vwap':
        for code in np.asarray(ids)[bad]:FALLBACKS.append(dict(portfolio=key,signal_date=signal,date=day,code=code,method='same_day_close_for_missing_vwap'))
        v[bad]=f.close.to_numpy(float)[bad]
    assert np.isfinite(v).all() and (v>0).all() and np.isfinite(adj).all() and (adj>0).all(),(day,key,signal)
    return v*adj

def mdd(returns):
    # Preserve the original estimator: observations are compounded period endpoints.
    x=np.cumprod(1+np.asarray(returns,float));return float((x/np.maximum.accumulate(x)-1).min())

def metrics(block,kind):
    r=block[kind+'_return'].to_numpy(float);b=block.benchmark_return.to_numpy(float)
    days=float(block.holding_days.sum());rate=252/(days/len(block));ex=r-b
    pr=float(np.prod(1+r)-1);br=float(np.prod(1+b)-1)
    ann=(1+pr)**(252/days)-1;ba=(1+br)**(252/days)-1
    return dict(portfolio_return=pr,benchmark_return=br,excess_pp=pr-br,relative_excess=(1+pr)/(1+br)-1,
                annualized_return=ann,annualized_excess_pp=ann-ba,benchmark_annual_return=ba,
                mdd=mdd(r),relative_mdd=mdd((1+r)/(1+b)-1),
                volatility=float(r.std(ddof=1)*np.sqrt(rate)) if len(r)>1 else float('nan'),
                information_ratio=float(ex.mean()/ex.std(ddof=1)*np.sqrt(rate)) if len(r)>1 and ex.std(ddof=1)>0 else float('nan'),
                n_days=int(days),n_periods=len(block))

def main():
    orig=OUT/'source_reference';j=json.loads((orig/'walkforward_top100.json').read_text())
    oldperiod=pd.read_csv(orig/'walkforward_top100.csv')
    saved_extension=pd.read_csv(orig/'original_extension_returns.csv').set_index('signal_date')
    oldindex=json.loads((orig/'index_enhance.json').read_text())
    benchmark=pd.read_csv(OUT/'data/benchmark_daily_closes.csv');winda=benchmark[benchmark.code.eq('881001.WI')].set_index('date').close
    cal=pd.read_parquet(ROOT/'outputs/omniprime_scheduler/data/trade_cal.parquet');days=sorted(cal.loc[cal.is_trading_day.eq(1),'date'].astype(str));di={d:i for i,d in enumerate(days)}
    z=np.load(ROOT/'data/prime_panel_ext16.npz',allow_pickle=True);fw=z['fwd_ret'];stockpos={v:i for i,v in enumerate(z['stock_ids'].astype(str))};datepos={v:i for i,v in enumerate(z['days'].astype(str))}
    blocks={};full=[];annual=[];monthly=[];events=[]
    sources={};all_targets={}
    for key,(name,indexcode) in KEYS.items():
        target=pd.read_csv(OUT/'data'/f'{key}_target_weights.csv');target=target[target.signal_date<=END].copy()
        assert target.signal_date.nunique()==145 and not target.duplicated(['signal_date','code']).any()
        assert np.max(abs(target.groupby('signal_date').weight.sum()-1))<1e-12
        all_targets[key]={d:g.set_index('code').weight for d,g in target.groupby('signal_date')}
        if key=='all_a':
            assert target.groupby('signal_date').size().eq(100).all()
            gross=np.asarray(j['gross']);net=np.asarray(j['net']);turn=oldperiod.turnover.to_numpy(float)
            bench=oldperiod.sell_date.map(winda).to_numpy()/oldperiod.buy_date.map(winda).to_numpy()-1
        else:
            b=oldindex[name];assert b['dates']==j['dates']
            gross=np.asarray(b['ret']['ex20']);turn=np.asarray(b['turnover']['ex20']);net=gross-COST*turn;bench=np.asarray(b['bench'])
        rows=[dict(portfolio=key,signal_date=r.decide_date,buy_date=r.buy_date,end_date=r.sell_date,planned_end_date=r.sell_date,
                   complete=True,holding_days=10,gross_return=float(gross[i]),net_return=float(net[i]),benchmark_return=float(bench[i]),turnover=float(turn[i]),source='frozen_original') for i,r in enumerate(oldperiod.itertuples())]
        assert np.max(abs(gross-net-COST*turn))<1e-8
        previous=all_targets[key][j['dates'][-1]]
        if key!='all_a':
            label=fw[datepos[j['dates'][-1]],[stockpos[s] for s in previous.index]].astype(float)
            assert np.isfinite(label).all()
            previous=previous*(1+label);previous/=previous.sum()
        for signal,w in all_targets[key].items():
            if signal<=j['dates'][-1]:continue
            buy=days[di[signal]+1]
            # Preserve the delivered rebalance schedule, including the nine-session
            # Sep 16 -> Sep 30 interval around the Mid-Autumn holiday.
            prior=saved_extension.loc[signal]
            assert buy==prior.buy_date
            planned=prior.end_date if bool(prior.complete) else days[di[buy]+10]
            end=min(planned,END);complete=planned<=END
            ids=w.index.to_numpy();p0=stock_price(buy,ids,'vwap',key,signal)
            p1=stock_price(end,ids,'vwap' if complete else 'close',key,signal)
            individual=p1/p0-1;g=float(w.to_numpy()@individual)
            if key=='all_a':to=1-len(set(ids)&set(previous.index))/100
            else:
                ix=w.index.union(previous.index);to=float(.5*np.abs(w.reindex(ix,fill_value=0)-previous.reindex(ix,fill_value=0)).sum())
            br=float(prices(end).loc[indexcode,'close']/prices(buy).loc[indexcode,'close']-1)
            rows.append(dict(portfolio=key,signal_date=signal,buy_date=buy,end_date=end,planned_end_date=planned,
                             complete=complete,holding_days=di[end]-di[buy],gross_return=g,net_return=g-COST*to,benchmark_return=br,turnover=to,source='extension_frozen_weights'))
            for code,weight,a,b,r in zip(ids,w,p0,p1,individual):EVIDENCE.append(dict(portfolio=key,signal_date=signal,buy_date=buy,end_date=end,code=code,weight=weight,buy_adj_vwap=a,end_adjusted_price=b,end_price_field='vwap' if complete else 'close',individual_return=r))
            previous=w.copy() if key=='all_a' else w*(1+individual)
            if key!='all_a':previous/=previous.sum()
        f=pd.DataFrame(rows);assert len(f)==145 and f.end_date.max()==END and f.end_date.is_monotonic_increasing
        f['gross_nav']=(1+f.gross_return).cumprod();f['net_nav']=(1+f.net_return).cumprod();f['benchmark_nav']=(1+f.benchmark_return).cumprod()
        f['gross_excess_pp']=f.gross_return-f.benchmark_return;f['net_excess_pp']=f.net_return-f.benchmark_return
        assert np.array_equal(f.gross_return.iloc[:139].to_numpy(),gross)
        assert np.array_equal(f.net_return.iloc[:139].to_numpy(),net)
        f.to_csv(OUT/'data'/f'{key}_period_returns.csv',index=False)
        blocks[key]=f
        for r in f.itertuples():events.append(dict(portfolio=key,date=r.buy_date,signal_date=r.signal_date,one_way_turnover=r.turnover,fee_fraction=COST*r.turnover))
        for kind in ['gross','net']:
            stats=metrics(f,kind)
            full.append(dict(portfolio=key,kind=kind,start=f.signal_date.iloc[0],end=END,cumulative_return=stats['portfolio_return'],annual_return=stats['annualized_return'],annual_excess_pp=stats['annualized_excess_pp'],cumulative_relative=stats['relative_excess'],**{k:v for k,v in stats.items() if k not in ['portfolio_return','annualized_return','annualized_excess_pp','relative_excess']}))
            for year,g in f.groupby(f.signal_date.str[:4]):annual.append(dict(portfolio=key,kind=kind,year=int(year),start=g.signal_date.iloc[0],end=g.end_date.iloc[-1],**metrics(g,kind)))
            for month,g in f[f.signal_date.str.startswith('2026')].groupby(f.signal_date.str[:7]):monthly.append(dict(portfolio=key,kind=kind,month=month,start=g.signal_date.iloc[0],end=g.end_date.iloc[-1],**metrics(g,kind)))
    f=blocks['all_a'];assert f.gross_nav.iloc[138]==1+j['cum_gross'];assert f.net_nav.iloc[138]==1+j['cum_net']
    # Validate the five fully matured extension periods against the original delivered extension.
    previous_extension=saved_extension
    check=[]
    for r in f.iloc[139:144].itertuples():
        for name,field in [('gross_return','gross_return'),('net_return','net_return'),('benchmark_return','winda_return')]:
            error=abs(getattr(r,name)-previous_extension.loc[r.signal_date,field]);assert error<1e-10,(r.signal_date,name,error)
            check.append(dict(signal_date=r.signal_date,field=name,absolute_error=error))
    pd.DataFrame(check).to_csv(OUT/'data/extension_period_reproduction.csv',index=False)
    nav=pd.DataFrame({'date':[j['dates'][0]]+f.end_date.tolist()})
    for key,block in blocks.items():
        assert block.end_date.tolist()==f.end_date.tolist()
        for field in ['gross','net','benchmark']:nav[f'{key}_{field}_nav']=np.r_[1,block[field+'_nav']]
    assert nav.date.is_unique
    nav.to_csv(OUT/'data/period_nav.csv',index=False)
    pd.DataFrame(full).to_csv(OUT/'data/full_sample_statistics.csv',index=False)
    pd.DataFrame(annual).to_csv(OUT/'data/annual_statistics.csv',index=False)
    pd.DataFrame(monthly).to_csv(OUT/'data/monthly_returns.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'data/rebalance_costs.csv',index=False)
    pd.DataFrame(EVIDENCE).to_csv(OUT/'data/extension_pricing.csv',index=False)
    pd.DataFrame(FALLBACKS,columns=['portfolio','signal_date','date','code','method']).to_csv(OUT/'data/price_fallbacks.csv',index=False)
    (OUT/'data/pricing_sources.json').write_text(json.dumps(sorted(USED_PATHS),indent=2))
    pd.DataFrame(annual).query("portfolio=='zz500'").to_csv(OUT/'bonus/中证500_逐年统计.csv',index=False)
    nav[['date']+[c for c in nav if c.startswith('zz500_')]].to_csv(OUT/'bonus/中证500_持有期净值.csv',index=False)
    metricsold=json.loads((OUT/'source_reference/report_wind_ext16.json').read_text());a=metrics(f.iloc[:139],'gross');n=metrics(f.iloc[:139],'net')
    assert abs(a['annualized_return']-metricsold['ann_gross'])<1e-6
    assert abs(n['annualized_return']-metricsold['ann_net'])<1e-6
    (OUT/'data/legacy_anchor_check.json').write_text(json.dumps(dict(status='PASS',experiment='ext16_2101',original_period_count=139,extended_period_count=145,
        original_anchor_date=f.end_date.iloc[138],original_gross_nav=float(f.gross_nav.iloc[138]),original_net_nav=float(f.net_nav.iloc[138]),
        final_gross_nav=float(f.gross_nav.iloc[-1]),final_net_nav=float(f.net_nav.iloc[-1]),final_winda_nav=float(f.benchmark_nav.iloc[-1]),
        last_signal=f.signal_date.iloc[-1],last_buy=f.buy_date.iloc[-1],planned_end=f.planned_end_date.iloc[-1],actual_end=END,last_holding_days=int(f.holding_days.iloc[-1]),
        total_period_exposure_days=int(f.holding_days.sum()),return_accounting='frozen original holding-period compounding; five historical cross-fold overlaps retained',
        monthly_grouping='signal_month',annual_grouping='signal_year',cumulative_excess_curve='portfolio NAV minus benchmark NAV',
        extended_period_max_reproduction_error=float(pd.DataFrame(check).absolute_error.max()),price_fallbacks=len(FALLBACKS)),ensure_ascii=False,indent=2))
    print((OUT/'data/legacy_anchor_check.json').read_text(),flush=True)
    print(f.iloc[139:][['signal_date','end_date','holding_days','gross_return','net_return','benchmark_return','gross_nav','net_nav']].to_string(index=False))

if __name__=='__main__':main()

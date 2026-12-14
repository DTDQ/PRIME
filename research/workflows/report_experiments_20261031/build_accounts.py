"""Continuous accounts for the report, using frozen selections and local daily prices."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
RAW = ROOT/'outputs/omniprime_scheduler/data'
END = '2026-10-30'
CONFIG = {'all_a': ('全A Top100', '881001.WI', None),
          'hs300': ('沪深300代理 ex20', '000300.SH', (0,300)),
          'zz500': ('中证500代理 ex20', '000905.SH', (300,800)),
          'zz1000': ('中证1000代理 ex20', '000852.SH', (800,1800))}

def read(table, day, columns=None):
    if table=='barra_factors' and day=='2026-08-04':
        return pd.read_parquet(OUT/'data/barra_size_20260804_refetch.parquet',columns=columns).set_index('stock_id')
    p = ROOT/'data'/table/f'{day}.parquet'
    if not p.exists(): p = RAW/table/f'{day}.parquet'
    return pd.read_parquet(p, columns=columns).set_index('stock_id')

def drawdown(x):
    a = np.asarray(x, dtype=float)
    return float(np.min(a/np.maximum.accumulate(a)-1))

def main():
    cal = pd.read_parquet(RAW/'trade_cal.parquet')
    days = sorted(cal.loc[cal.is_trading_day.eq(1),'date'].astype(str))
    nextday = dict(zip(days[:-1], days[1:]))
    targets = {}
    a = pd.read_csv(ROOT/'outputs/prime_output_202608_202610_bundle/results/prime_output/weights.csv')
    a.columns=['signal_date','code','weight']
    a['buy_date'] = a.signal_date.map(nextday)
    targets['all_a'] = a
    ranking = pd.read_csv(ROOT/'outputs/prime_output_202608_202610_bundle/results/rankings_202608_202610.csv')
    for key, (_,_,band) in CONFIG.items():
        if key == 'all_a': continue
        old = pd.read_csv(ROOT/f'outputs/{key}_annual_audit_20261122/ex20_reconstructed_targets.csv')
        rows=[]
        for day, block in ranking.groupby('日期'):
            # Panel identifiers were sorted lexically before size ranking in the original builder.
            block=block.set_index('代码').sort_index()
            size = read('barra_factors',day,['stock_id','size']).reindex(block.index)['size'].dropna()
            order = size.index[np.argsort(-size.to_numpy(float))][slice(*band)]
            scores = block.loc[order,'模型得分'].to_numpy(float)
            # Historical universe masks discard the size ordering before scoring.
            selected = np.asarray(sorted(order))
            selected = selected[np.argsort(-block.loc[selected,'模型得分'].to_numpy(float))[:int(len(selected)*.8)]]
            cap = read('stock_equity',day,['stock_id','float_a_share_cap']).loc[selected,'float_a_share_cap'].to_numpy(float)
            assert np.isfinite(cap).all() and (cap>0).all()
            rows.extend(dict(signal_date=day,buy_date=nextday[day],code=s,weight=float(w)) for s,w in zip(selected,cap/cap.sum()))
        targets[key]=pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
    for key, t in targets.items():
        assert not t.duplicated(['signal_date','code']).any()
        assert np.max(abs(t.groupby('signal_date').weight.sum()-1)) < 1e-12
        assert t.signal_date.nunique()==145,(key,t.signal_date.nunique(),t.tail().to_dict())
        t.to_csv(OUT/'data'/f'{key}_target_weights.csv',index=False)

    # Verify the entire historical Top100 selection against the stored 10-day return labels.
    z=np.load(ROOT/'data/prime_panel_ext16.npz',allow_pickle=True)
    hd=z['days'].astype(str); hi=z['stock_ids'].astype(str); fw=z['fwd_ret']
    dm={d:i for i,d in enumerate(hd)}; im={s:i for i,s in enumerate(hi)}
    saved=pd.read_csv(ROOT/'results/ext16_2101/walkforward_top100.csv').set_index('decide_date')
    check=[]
    for day,b in a.groupby('signal_date'):
        if day not in saved.index: continue
        obs=float(b.weight.to_numpy() @ fw[dm[day],[im[s] for s in b.code]].astype(float))
        check.append(dict(signal_date=day,original_gross=float(saved.loc[day,'gross_ret']),reproduced_gross=obs,difference=obs-saved.loc[day,'gross_ret']))
    # The original CSV rounds returns to six decimal places.
    check=pd.DataFrame(check);assert check.difference.abs().max()<5.1e-7
    check.to_csv(OUT/'data/all_a_original_reproduction.csv',index=False)
    del fw,z

    ids=np.asarray(sorted(set(pd.concat(list(targets.values())).code)))
    pos={s:i for i,s in enumerate(ids)}
    dense={k:{} for k in CONFIG}
    for k,t in targets.items():
        for day,b in t.groupby('buy_date'):
            v=np.zeros(len(ids));v[[pos[s] for s in b.code]]=b.weight
            dense[k][day]=v
    shares={k:np.zeros(len(ids)) for k in CONFIG}
    factor={k:1. for k in CONFIG}; started={k:False for k in CONFIG}
    base={}; last=np.full(len(ids),np.nan)
    records=[]; events=[]; anomalies=[]; evidence=[]
    for j,day in enumerate(d for d in days if '2020-12-31'<=d<=END):
        p=read('stock_market',day,['stock_id','close','vwap','adj_factor'])
        x=p.reindex(ids)
        cl=(x.close*x.adj_factor).to_numpy(float);vw=(x.vwap*x.adj_factor).to_numpy(float)
        ok=np.isfinite(cl)&(cl>0);close=np.where(ok,cl,last)
        vok=np.isfinite(vw)&(vw>0);exe=np.where(vok,vw,close)
        row={'date':day}
        for key,(_,bench,_) in CONFIG.items():
            bc=float(p.loc[bench,'close']);base.setdefault(key,bc)
            row[f'{key}_benchmark_nav']=bc/base[key]
            evidence.append(dict(date=day,code=bench,close=bc))
            old=shares[key]
            if day in dense[key]:
                new=dense[key][day];used=(old>0)|(new>0)
                assert np.isfinite(exe[used]).all() and (exe[used]>0).all(),(day,key)
                for i in np.flatnonzero(used&~vok):anomalies.append(dict(date=day,portfolio=key,code=ids[i],kind='execution_close_fallback'))
                nav=float(old[old>0]@exe[old>0]) if started[key] else 1.
                oldw=np.zeros(len(ids));oldw[old>0]=old[old>0]*exe[old>0]/nav
                turn=float(.5*np.abs(new-oldw).sum()) if started[key] else 1.
                fee=.003*turn;factor[key]*=1-fee
                shares[key]=np.zeros(len(ids));shares[key][new>0]=new[new>0]*nav/exe[new>0]
                started[key]=True
                events.append(dict(date=day,portfolio=key,one_way_turnover=turn,fee_fraction=fee,gross_nav_execution=nav))
            held=shares[key]>0
            assert np.isfinite(close[held]).all(),(day,key)
            for i in np.flatnonzero(held&~ok):anomalies.append(dict(date=day,portfolio=key,code=ids[i],kind='valuation_forward_fill'))
            gross=float(shares[key][held]@close[held]) if held.any() else 1.
            row[f'{key}_gross_nav']=gross;row[f'{key}_net_nav']=gross*factor[key]
        records.append(row);last=close
        if j%250==0:print('replay',day,flush=True)
    daily=pd.DataFrame(records).set_index('date')
    daily.to_csv(OUT/'data/daily_nav.csv')
    pd.DataFrame(evidence).to_csv(OUT/'data/benchmark_daily_closes.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'data/rebalance_costs.csv',index=False)
    pd.DataFrame(anomalies,columns=['date','portfolio','code','kind']).to_csv(OUT/'data/price_fallbacks.csv',index=False)
    # Prove that existing audited years have been kept, even though the tail is extended.
    checks=[]
    for k in ['hs300','zz500','zz1000']:
        prior=pd.read_csv(ROOT/f'outputs/{k}_annual_audit_20261122/continuous_daily_nav.csv').set_index('date')
        # The extension adds its first rebalance on Aug 5; the old audit carried Jul 22 holdings that day.
        prior=prior.loc[prior.index<'2026-08-05']
        for typ in ['gross','net']:
            diff=float(np.max(np.abs(daily.loc[prior.index,f'{k}_{typ}_nav']-prior[f'ex20_{typ}_nav'])))
            assert diff<1e-11,(k,typ,diff)
            checks.append(dict(portfolio=k,series=typ,max_difference=diff))
    pd.DataFrame(checks).to_csv(OUT/'data/prior_audit_reproduction.csv',index=False)
    annual=[];full=[];monthly=[]
    for key in CONFIG:
        b=daily[f'{key}_benchmark_nav']
        for kind in ['gross','net']:
            p=daily[f'{key}_{kind}_nav']
            r=p.pct_change().dropna();br=b.pct_change().dropna();ex=r-br
            n=len(r);pa=float((p.iloc[-1]/p.iloc[0])**(252/n)-1);ba=float((b.iloc[-1]/b.iloc[0])**(252/n)-1)
            full.append(dict(portfolio=key,kind=kind,start=daily.index[0],end=END,n_days=n,cumulative_return=float(p.iloc[-1]-1),benchmark_return=float(b.iloc[-1]-1),annual_return=pa,benchmark_annual_return=ba,annual_excess_pp=pa-ba,cumulative_relative=float(p.iloc[-1]/b.iloc[-1]-1),mdd=drawdown(p),relative_mdd=drawdown(p/b),volatility=float(r.std(ddof=1)*np.sqrt(252)),information_ratio=float(ex.mean()/ex.std(ddof=1)*np.sqrt(252))))
            for year in range(2021,2027):
                take=daily.index.str.startswith(str(year));first=np.flatnonzero(take)[0]-1;lastidx=np.flatnonzero(take)[-1]
                pp=p.iloc[first:lastidx+1];bb=b.iloc[first:lastidx+1]
                rr=pp.pct_change().dropna();ee=rr-bb.pct_change().dropna()
                pr=float(pp.iloc[-1]/pp.iloc[0]-1);be=float(bb.iloc[-1]/bb.iloc[0]-1)
                annual.append(dict(portfolio=key,kind=kind,year=year,start=pp.index[0],end=pp.index[-1],n_days=len(rr),portfolio_return=pr,benchmark_return=be,excess_pp=pr-be,relative_excess=(1+pr)/(1+be)-1,mdd=drawdown(pp),relative_mdd=drawdown(pp/bb),information_ratio=float(ee.mean()/ee.std(ddof=1)*np.sqrt(252)),volatility=float(rr.std(ddof=1)*np.sqrt(252)),annualized_return=(1+pr)**(252/len(rr))-1,annualized_excess_pp=(1+pr)**(252/len(rr))-(1+be)**(252/len(rr))))
            for month in sorted(set(d[:7] for d in daily.index if d>='2026-01-01')):
                indices=np.flatnonzero(daily.index.str.startswith(month));s=indices[0]-1;e=indices[-1]
                pr=float(p.iloc[e]/p.iloc[s]-1);be=float(b.iloc[e]/b.iloc[s]-1)
                monthly.append(dict(portfolio=key,kind=kind,month=month,start=daily.index[s],end=daily.index[e],portfolio_return=pr,benchmark_return=be,excess_pp=pr-be))
    pd.DataFrame(annual).to_csv(OUT/'data/annual_statistics.csv',index=False)
    pd.DataFrame(full).to_csv(OUT/'data/full_sample_statistics.csv',index=False)
    pd.DataFrame(monthly).to_csv(OUT/'data/monthly_returns.csv',index=False)
    print(pd.DataFrame(annual).query("year==2026 and kind=='net'").to_string(index=False),flush=True)
    print('ACCOUNTS COMPLETE',flush=True)

if __name__=='__main__':main()

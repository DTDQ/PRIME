"""Unchanged OLS and period-accounting helpers from the previous experiment."""
from pathlib import Path

import json

import numpy as np

import pandas as pd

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

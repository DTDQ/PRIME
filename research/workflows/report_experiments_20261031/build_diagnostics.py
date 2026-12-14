"""Exact-fold monthly diagnostics; forward labels stop at the report cutoff."""
from pathlib import Path
import sys, json, importlib.util, gc
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from prime.config import Config
from prime.data import Panel, encode_macro
from prime.features import build_features,rolling_zscore,FEATURE_NAMES
from prime.universe import eligible_mask,industry_labels
from prime.model import build_model

spec=importlib.util.spec_from_file_location('infer_report', ROOT/'outputs/prime_output_202608_202610_bundle/code/infer_ext16_2101.py')
inf=importlib.util.module_from_spec(spec);spec.loader.exec_module(inf)
RAW=ROOT/'outputs/omniprime_scheduler/data'
DEV='cuda' if torch.cuda.is_available() else 'cpu'

def feature_blocks(*arrays):
    """Identical per-stock arithmetic, without materializing all 35 feature temporaries."""
    t,n=arrays[0].shape
    out=np.empty((t,n,len(FEATURE_NAMES)),dtype=np.float32)
    for start in range(0,n,128):
        end=min(start+128,n)
        out[:,start:end]=build_features(*(a[:,start:end] for a in arrays))
    return out

def zscore_blocks(x,window):
    out=np.empty_like(x)
    for start in range(0,x.shape[1],64):
        out[:,start:start+64]=rolling_zscore(x[:,start:start+64],window)
    return out

def ic(a,b):
    v=np.isfinite(a)&np.isfinite(b)
    if v.sum()<100:return np.nan
    return float(spearmanr(a[v],b[v]).statistic)

def main():
    torch.set_num_threads(4)
    meta=json.loads((ROOT/'data/prime_panel_ext16.meta.json').read_text())
    names=meta['feature_names'];groups=meta['feature_groups']
    gi={g:[i for i,n in enumerate(names) if groups[n]==g] for g in ['bull','bear','fric']}
    z=np.load(ROOT/'data/prime_panel_ext16.npz',allow_pickle=True)
    days=z['days'].astype(str);ids=z['stock_ids'].astype(str);valid=z['valid'];fw=z['fwd_ret']
    sz=np.load(ROOT/'results/ext16_2101/walkforward_scores_top100.npz',allow_pickle=True)
    scores=sz['scores'];fold=sz['fold']
    old=pd.read_parquet(ROOT/'data/macro.parquet').sort_index()
    deployed=pd.read_parquet(RAW/'macro_live.parquet').sort_index()
    fresh=pd.read_parquet(OUT/'data/macro_fetched.parquet').sort_index()
    # The deployed short macro fetch has no CPI lookback. Use a >=1-year original-source
    # fetch for the extension, while preserving the frozen macro history exactly.
    combined=pd.concat([old,fresh[fresh.index>old.index.max()]])
    assert combined.index.is_unique
    combined.to_parquet(OUT/'data/macro_combined.parquet')
    macro=encode_macro(old,list(days),3)
    usable=np.flatnonzero(valid.sum(1)>=100)
    norm={};models={};cfgs={};metadata=[]
    for f in [5,6]:
        ck=torch.load(ROOT/f'results/ext16_2101/ckpt/fold{f}.pt',map_location='cpu',weights_only=False)
        cfg=inf.config_from_checkpoint(ck['cfg'],Config);cfgs[f]=cfg
        te=usable[(days[usable]>=ck['test_from'])&(days[usable]<=ck['test_to'])]
        start=int(te[0]);vs=(pd.Timestamp(str(days[start]))-pd.DateOffset(months=12)).date().isoformat()
        va=usable[(usable<start-10)&(days[usable]>=vs)];tr=usable[usable<int(va[0])-10]
        fit=macro[:int(tr[-1])+1];norm[f]=(fit.mean(0),fit.std(0))
        model=build_model(cfg,names,gi).to(DEV);model.load_state_dict(ck['state_dict']);model.eval();models[f]=model
        metadata.append(dict(fold=f,train_from=days[tr[0]],train_to=days[tr[-1]],validation_from=days[va[0]],validation_to=days[va[-1]],checkpoint_test_from=ck['test_from'],checkpoint_test_to=ck['test_to']))
    (OUT/'data/diagnostics_model_windows.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))

    # Historic score IC uses stored out-of-sample scores, with average ranks for ties.
    daily_ic=[]
    for t in np.flatnonzero(fold>0):
        v=valid[t]&np.isfinite(fw[t])&np.isfinite(scores[t])
        if v.sum()<100:continue
        daily_ic.append(dict(date=days[t],fold=int(fold[t]),n=int(v.sum()),rank_ic=ic(scores[t,v],fw[t,v]),source='frozen_oos'))
    pd.DataFrame(daily_ic).to_csv(OUT/'data/daily_rank_ic_historical.csv',index=False)
    print('historic IC',pd.DataFrame(daily_ic).rank_ic.mean(),flush=True)
    # Only retain recent features after decompressing the frozen archive.
    ix=np.flatnonzero((days>='2025-01-01')&(fold>=5))
    features=z['features'][ix].copy();lookup={int(t):i for i,t in enumerate(ix)}
    rows=[];reproduction=[]
    def forward(model,x,m,ma):
        # Use only valid stocks, as PanelDataset/predict_scores does.
        with torch.no_grad():
            out=model(torch.from_numpy(np.nan_to_num(x[m],nan=0.,posinf=0.,neginf=0.)[None]).float().to(DEV),
                      torch.ones((1,int(m.sum())),dtype=torch.bool,device=DEV),
                      torch.from_numpy(ma[None]).float().to(DEV),return_aux=True)
        return out
    def record(day,f,out,ret,label_end=None):
        sc=out.scores[0].cpu().numpy();ener=out.aux['energies']
        r=dict(date=day,fold=f,n=int(len(sc)),label_end=label_end,
               alpha=float(out.aux['alpha'].item()),beta=float(out.aux['beta'].item()),gamma=float(out.aux['gamma'].item()))
        r['n_label']=int(np.isfinite(ret).sum());r['ic_score']=ic(sc,ret)
        for g in ['bull','bear','fric']:r[f'ic_{g}']=ic(-ener[g][0].cpu().numpy(),ret)
        rows.append(r)
        return sc
    for no,t in enumerate(ix):
        f=int(fold[t]);m=valid[t];mu,sd=norm[f];ma=(macro[t]-mu)/(sd+1e-8)
        out=forward(models[f],features[lookup[int(t)]],m,ma)
        observed=record(days[t],f,out,fw[t,m],days[t+11] if t+11<len(days) else None)
        reproduction.append(dict(date=days[t],max_score_difference=float(np.nanmax(abs(observed-scores[t,m]))),rank_correlation=ic(observed,scores[t,m])))
        if no%100==0:print('frozen diagnostics',days[t],flush=True)
    repro=pd.DataFrame(reproduction);repro.to_csv(OUT/'data/diagnostic_score_reproduction.csv',index=False)
    assert repro.max_score_difference.max()<2e-5,repro.max_score_difference.max()
    del features,scores,sz,z;gc.collect()

    live_days=inf.trading_days(RAW,'2016-01-04','2026-10-30')
    # Rolling encoding on the full calendar avoids resetting the 63-day lookback.
    all_days=inf.trading_days(RAW,days[0],'2026-10-30')
    extmacro=encode_macro(combined,all_days,3)
    mm=dict(zip(all_days,extmacro))
    live_macro=np.asarray([mm[d] for d in live_days],dtype=np.float32)
    cache=ROOT/'outputs/report_experiments_20261031_workcache';cache.mkdir(exist_ok=True)
    if (cache/'live_meta.npz').exists():
        cz=np.load(cache/'live_meta.npz');cd=cz['days'].astype(str).tolist();cv=cz['valid']
        live=Panel(features=np.load(cache/'live_features.npy',mmap_mode='r'),macro=np.asarray([mm[d] for d in cd],dtype=np.float32),
                   fwd_ret=np.zeros(cv.shape,np.float32),valid=cv,days=cd,feature_names=names,group_idx=gi,horizon=10,stock_ids=cz['stock_ids'].astype(str).tolist())
        print('loaded extended feature cache',flush=True)
    else:
        live=inf.build_live_panel(RAW,live_days[0],live_days[-1],names,dict(groups),live_macro,
             dict(Panel=Panel,build_features=feature_blocks,rolling_zscore=zscore_blocks,FEATURE_NAMES=FEATURE_NAMES,
                  eligible_mask=eligible_mask,industry_labels=industry_labels),point_in_time_dates={'2026-10-30'})
        keep=np.asarray(live.days)>'2026-07-23'
        np.save(cache/'live_features.npy',live.features[keep])
        np.savez(cache/'live_meta.npz',days=np.asarray(live.days)[keep],valid=live.valid[keep],stock_ids=np.asarray(live.stock_ids))
    ld=np.asarray(live.days);last_hist=max(r['date'] for r in daily_ic)
    # Forward return = adjusted VWAP(t+11) / adjusted VWAP(t+1) - 1.
    prices={}
    for day in ld[ld>='2026-07-23']:
        p=pd.read_parquet(RAW/'stock_market'/f'{day}.parquet',columns=['stock_id','vwap','adj_factor']).set_index('stock_id').reindex(live.stock_ids)
        prices[day]=(p.vwap*p.adj_factor).to_numpy(float)
    extension=[];rankchecks=[];new_scores=[];new_days=[]
    saved_ranking=pd.read_csv(ROOT/'outputs/prime_output_202608_202610_bundle/results/rankings_202608_202610.csv')
    for t in np.flatnonzero(ld>last_hist):
        m=live.valid[t];mu,sd=norm[6];ma=(live.macro[t]-mu)/(sd+1e-8)
        if m.sum()<100:continue
        r=np.full(len(live.stock_ids),np.nan);label_end=None
        if t+11<len(ld):
            label_end=ld[t+11]
            with np.errstate(invalid='ignore',divide='ignore'):r=prices[ld[t+11]]/prices[ld[t+1]]-1
            r[~np.isfinite(r)]=np.nan
        out=forward(models[6],live.features[t],m,ma)
        sc=record(ld[t],6,out,r[m],label_end)
        full=np.full(len(live.stock_ids),np.nan,np.float32);full[m]=sc;new_scores.append(full);new_days.append(ld[t])
        if label_end is not None:
            extension.append(dict(date=ld[t],fold=6,n=int((np.isfinite(r)&m).sum()),rank_ic=ic(sc,r[m]),source='extended_fixed_fold6'))
        oldr=saved_ranking[saved_ranking['日期']==ld[t]]
        if len(oldr):
            obs=pd.Series(full,index=live.stock_ids).reindex(oldr['代码']).to_numpy()
            rankchecks.append(dict(date=ld[t],max_score_difference=float(np.max(abs(obs-oldr['模型得分'].to_numpy()))),rank_correlation=ic(obs,oldr['模型得分'].to_numpy()),n=len(oldr)))
    check=pd.DataFrame(rankchecks);check.to_csv(OUT/'data/extension_score_reproduction.csv',index=False)
    np.savez_compressed(OUT/'data/extended_daily_scores.npz',scores=np.asarray(new_scores),days=np.asarray(new_days),stock_ids=np.asarray(live.stock_ids))
    pd.DataFrame(rows).to_csv(OUT/'data/daily_energy_diagnostics.csv',index=False)
    icdf=pd.concat([pd.DataFrame(daily_ic),pd.DataFrame(extension)],ignore_index=True).sort_values('date')
    assert not icdf.date.duplicated().any()
    icdf.to_csv(OUT/'data/daily_rank_ic.csv',index=False)
    stats=dict(rank_ic_mean=float(icdf.rank_ic.mean()),icir=float(icdf.rank_ic.mean()/icdf.rank_ic.std(ddof=1)),ic_win_rate=float((icdf.rank_ic>0).mean()),n_dates=len(icdf),first_date=icdf.date.min(),last_date=icdf.date.max(),label_horizon=10,label_cutoff='2026-10-30',rank_ties='average',energy_sign='negative_energy_all_three',new_score_reproduction_max=float(check.max_score_difference.max()))
    (OUT/'data/ic_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    assert check.rank_correlation.min()>.99999 and check.max_score_difference.max()<2e-5,check.to_dict()
    print(stats,flush=True);print('DIAGNOSTICS COMPLETE',flush=True)

if __name__=='__main__':main()

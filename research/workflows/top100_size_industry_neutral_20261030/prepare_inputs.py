"""Freeze the original eligible scores, risk filter, exposures and holding-period returns."""
from pathlib import Path
import sys,json,hashlib,zipfile,shutil
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from prime.universe import INDUSTRY_COLS,industry_labels
BASE=ROOT/'outputs/report_original3p27_20261030'
END='2026-10-30'
SOURCES={}

def fingerprint(p):
    SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()

def raw(table,date):
    p=ROOT/'data'/table/f'{date}.parquet'
    if not p.exists():p=ROOT/'outputs/omniprime_scheduler/data'/table/f'{date}.parquet'
    fingerprint(p)
    f=pd.read_parquet(p).set_index('stock_id');assert f.index.is_unique
    return f

def main():
    periods=pd.read_csv(BASE/'data/all_a_period_returns.csv',float_precision='round_trip')
    original_weights=pd.read_csv(BASE/'data/all_a_target_weights.csv')
    for src,name in [(BASE/'data/all_a_period_returns.csv','original_period_returns.csv'),
                     (BASE/'data/all_a_target_weights.csv','original_target_weights.csv'),
                     (BASE/'计算口径说明.txt','原版回测口径.txt')]:
        shutil.copyfile(src,OUT/'source_reference'/name);fingerprint(src)
    archive=ROOT/'outputs/ext16_2101_all_stock_rankings_20210104_20260721.zip';fingerprint(archive)
    with zipfile.ZipFile(archive) as z:
        ranks=pd.read_csv(z.open('combined_all_stock_rankings.csv'))
        ranks=ranks[ranks.eligible.eq(1)].copy()
        (OUT/'source_reference/original_ranking_manifest.json').write_bytes(z.read('manifest.json'))
    ranks=ranks.rename(columns={'decide_date':'signal_date','stock_id':'code','raw_score':'score','actual_top100':'original_selected'})
    extension=BASE/'source_reference/rankings_202608_202610.csv';fingerprint(extension)
    new=pd.read_csv(extension).rename(columns={'日期':'signal_date','代码':'code','模型得分':'score','Guardian崩盘概率':'guardian_crash_probability','Guardian通过':'guardian_pass','实际Top100':'original_selected'})
    new['fold']=6
    use=['signal_date','code','score','guardian_pass','guardian_crash_probability','original_selected','fold']
    ranks=pd.concat([ranks[use],new[use]],ignore_index=True)
    scorepath=ROOT/'results/ext16_2101/walkforward_scores_top100.npz';fingerprint(scorepath)
    scores=np.load(scorepath,allow_pickle=True);sc=scores['scores'];sd={d:i for i,d in enumerate(scores['days'].astype(str))}
    panel=np.load(ROOT/'data/prime_panel_ext16.npz',allow_pickle=True)
    fwd=panel['fwd_ret'];days=panel['days'].astype(str);stocks=panel['stock_ids'].astype(str)
    di={d:i for i,d in enumerate(days)};si={s:i for i,s in enumerate(stocks)}
    pieces=[];quality=[];reproduced=[]
    for i,p in enumerate(periods.itertuples()):
        day=p.signal_date
        f=ranks[ranks.signal_date.eq(day)].sort_values('code').copy().set_index('code')
        if i<139:
            f['score']=sc[sd[day],[si[s] for s in f.index]].astype(float)
            f['holding_return']=fwd[di[day],[si[s] for s in f.index]].astype(float)
            f['return_source']='original_frozen_float32_label'
        else:
            a=raw('stock_market',p.buy_date).reindex(f.index)
            b=raw('stock_market',p.end_date).reindex(f.index)
            field='vwap' if p.complete else 'close'
            f['holding_return']=(b[field]*b.adj_factor/(a.vwap*a.adj_factor)-1).to_numpy(float)
            f['return_source']='adjusted_vwap' if p.complete else 'adjusted_close_partial'
        eq=raw('stock_equity',day).reindex(f.index)
        status=raw('stock_status',day).reindex(f.index)
        price=raw('stock_market',day).reindex(f.index)
        f['total_cap']=eq.tot_share_cap.to_numpy(float)
        f['float_a_cap']=eq.float_a_share_cap.to_numpy(float)
        f['float_a_shares_10000']=eq.float_a_share.to_numpy(float)
        f['signal_close']=price.close.to_numpy(float)
        f['industry_id']=industry_labels(status).to_numpy()
        f['industry_code']=[INDUSTRY_COLS[int(v)] if v>=0 else None for v in f.industry_id]
        f['multiple_industry_flags']=status[INDUSTRY_COLS].fillna(0).sum(axis=1).gt(1).to_numpy()
        ratio=f.float_a_cap/(f.signal_close*f.float_a_shares_10000*10000)
        f['cap_price_consistent']=np.isclose(ratio,1,rtol=1e-5,atol=1e-8)
        f['cap_price_ratio']=ratio
        f['total_cap_price_share_sensitivity']=f.total_cap
        if day in ['2026-06-23','2026-07-21']:
            special=OUT/'source_reference'/f'stock_equity_{day}_db.parquet';fingerprint(special)
            totalshares=pd.read_parquet(special).set_index('stock_id').tot_share.reindex(f.index).astype(float)
            f['total_cap_price_share_sensitivity']=totalshares*10000*f.signal_close
        f['exposure_valid']=np.isfinite(f.total_cap)&f.total_cap.gt(0)&f.industry_id.ge(0)
        f['guardian_pass']=f.guardian_pass.astype(bool)
        f['original_selected']=f.original_selected.astype(bool)
        expected=set(original_weights.loc[original_weights.signal_date.eq(day),'code'])
        assert set(f.index[f.original_selected])==expected
        assert f.loc[list(expected),'exposure_valid'].all(),day
        selected=f.loc[f.guardian_pass].sort_values(['score','code'],ascending=[False,True]).head(100)
        assert set(selected.index)==expected,('original_selection_mismatch',day)
        r=f.loc[list(expected),'holding_return'].to_numpy()
        assert np.isfinite(r).all()
        reconstructed=float(r.mean())
        err=abs(reconstructed-p.gross_return);assert err<5e-8,(day,err)
        reproduced.append(dict(signal_date=day,n_universe=len(f),n_guardian=int(f.guardian_pass.sum()),overlap=100,return_error=err))
        quality.append(dict(signal_date=day,n_universe=len(f),n_missing_exposure=int((~f.exposure_valid).sum()),
                            n_inconsistent_cap_price=int((~f.cap_price_consistent).sum()),
                            original_holdings_inconsistent=int((~f.loc[list(expected),'cap_price_consistent']).sum()),
                            n_multiple_industry_flags=int(f.multiple_industry_flags.sum()),
                            n_missing_forward_return=int(f.holding_return.isna().sum())))
        pieces.append(f.reset_index())
        if (i+1)%25==0 or i==len(periods)-1:print('Prepared',i+1,'/',len(periods),'signal dates',flush=True)
    data=pd.concat(pieces,ignore_index=True)
    assert data.signal_date.nunique()==145 and not data.duplicated(['signal_date','code']).any()
    data.to_parquet(OUT/'data/input_crosssections.parquet',index=False)
    pd.DataFrame(quality).to_csv(OUT/'data/input_quality.csv',index=False)
    pd.DataFrame(reproduced).to_csv(OUT/'data/original_reproduction.csv',index=False)
    (OUT/'source_reference/input_hashes.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2))
    (OUT/'source_reference/preparation_summary.json').write_text(json.dumps(dict(rows=len(data),periods=145,industry_assignment='Original industry_labels: first active industry in the saved schema; parent non-bank dummy takes precedence over sub-industry flags',quality_flagged_dates=pd.DataFrame(quality).query('n_inconsistent_cap_price>0').signal_date.tolist(),max_original_return_error=max(r['return_error'] for r in reproduced)),ensure_ascii=False,indent=2))
    print(pd.DataFrame(quality).query('n_inconsistent_cap_price>0 or n_missing_exposure>0').to_string(index=False),flush=True)
    print('Saved',len(data),'candidate rows',flush=True)

if __name__=='__main__':main()

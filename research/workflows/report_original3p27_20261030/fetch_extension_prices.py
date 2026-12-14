"""Save the exact source prices used by this independent report; never overwrite production caches."""
from pathlib import Path
import importlib.util,json
import pandas as pd,numpy as np
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1];END='2026-10-30'
spec=importlib.util.spec_from_file_location('source_factor_prices',ROOT/'.claude/skills/quant-data/factor.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
weights=pd.concat([pd.read_csv(OUT/'data'/f'{k}_target_weights.csv') for k in ['all_a','hs300','zz500','zz1000']]);weights=weights[weights.signal_date.between('2026-08-01',END)]
codes=sorted(set(weights.code)|{'881001.WI','000300.SH','000905.SH','000852.SH'})
days=['2026-08-05','2026-08-19','2026-09-02','2026-09-16','2026-09-30','2026-10-21',END]
conn=m.get_connection('market')
try:
 with conn.cursor() as cur:
  sql='SELECT date,stock_id,vwap,close,adj_factor FROM stock_market WHERE date IN ('+','.join(['%s']*len(days))+') AND stock_id IN ('+','.join(['%s']*len(codes))+')'
  cur.execute(sql,[*days,*codes]);f=pd.DataFrame(cur.fetchall(),columns=[d[0] for d in cur.description])
finally:conn.close()
f['date']=f.date.astype(str)
for c in ['vwap','close','adj_factor']:f[c]=pd.to_numeric(f[c])
assert not f.duplicated(['date','stock_id']).any() and f.date.max()==END
(OUT/'data/prices').mkdir(exist_ok=True)
for day,b in f.groupby('date'):b.drop(columns='date').to_parquet(OUT/'data/prices'/f'{day}.parquet',index=False)
f.to_csv(OUT/'data/extension_database_prices.csv',index=False)
comparison=[]
for day,b in f.groupby('date'):
 p=ROOT/'data/stock_market'/f'{day}.parquet'
 if not p.exists():p=ROOT/'outputs/omniprime_scheduler/data/stock_market'/f'{day}.parquet'
 old=pd.read_parquet(p,columns=['stock_id','vwap','close','adj_factor']).set_index('stock_id');a=b.set_index('stock_id');old=old.reindex(a.index)
 for col in ['vwap','close','adj_factor']:
  delta=a[col].to_numpy(float)-old[col].to_numpy(float);different=~np.isclose(a[col],old[col],rtol=1e-10,atol=1e-10,equal_nan=True)
  comparison.append(dict(date=day,field=col,n_stocks=len(a),n_different=int(different.sum()),max_absolute_difference=float(np.nanmax(abs(delta)))))
pd.DataFrame(comparison).to_csv(OUT/'data/database_vs_local_cache.csv',index=False)
print('Saved',len(f),'price rows;',len(codes),'codes;',len(days),'dates')
print(pd.DataFrame(comparison).query('n_different>0').to_string(index=False))

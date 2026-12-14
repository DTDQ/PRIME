"""Read-only source confirmation for the two previously flagged market-cap dates."""
from pathlib import Path
import importlib.util
import pandas as pd
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]

def main():
    spec=importlib.util.spec_from_file_location('factor_data',ROOT/'.claude/skills/quant-data/factor.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    conn=module.get_connection('market')
    try:
        with conn.cursor() as cur:
            for day in ['2026-06-23','2026-07-21']:
                for table,fields in [
                    ('stock_equity','stock_id,tot_share,float_share,float_a_share,tot_share_cap,float_a_share_cap'),
                    ('stock_market','stock_id,close,vwap,adj_factor'),
                ]:
                    cur.execute('SELECT '+fields+' FROM '+table+' WHERE date=%s',[day])
                    data=pd.DataFrame(cur.fetchall(),columns=[v[0] for v in cur.description])
                    data.to_parquet(OUT/'source_reference'/f'{table}_{day}_db.parquet',index=False)
                    print(day,table,len(data),'rows saved')
    finally:conn.close()

if __name__=='__main__':main()

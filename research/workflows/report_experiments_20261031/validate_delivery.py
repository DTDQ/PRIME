"""Independent financial identities, source checks and delivery completeness."""
from pathlib import Path
import hashlib,json,zipfile
import numpy as np
import pandas as pd
from PIL import Image

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]

def main():
    nav=pd.read_csv(OUT/'data/daily_nav.csv').set_index('date')
    a=pd.read_csv(OUT/'data/annual_statistics.csv');m=pd.read_csv(OUT/'data/monthly_returns.csv')
    costs=pd.read_csv(OUT/'data/rebalance_costs.csv');checks=[]
    assert nav.index[0]=='2020-12-31' and nav.index[-1]=='2026-10-30'
    assert nav.index.is_unique and nav.index.is_monotonic_increasing
    assert np.isfinite(nav.to_numpy()).all() and (nav.to_numpy()>0).all()
    official={'hs300':{2022:-.2163,2023:-.1138,2024:.1468,2025:.1766,2026:-.1392},
              'zz500':{2022:-.2031,2023:-.0742,2024:.0546,2025:.3039,2026:-.1607},
              'zz1000':{2022:-.2158,2023:-.0628,2024:.0120,2025:.2749,2026:-.1888}}
    official_rows=[]
    for key in ['all_a','hs300','zz500','zz1000']:
        weights=pd.read_csv(OUT/'data'/f'{key}_target_weights.csv')
        assert weights.signal_date.nunique()==145
        assert (weights.weight>0).all() and not weights.duplicated(['signal_date','code']).any()
        assert np.max(abs(weights.groupby('signal_date').weight.sum()-1))<1e-12
        assert (nav[f'{key}_gross_nav']>=nav[f'{key}_net_nav']-1e-12).all()
        fee=costs[costs.portfolio==key].fee_fraction.to_numpy()
        factor=np.prod(1-fee)
        assert abs(nav[f'{key}_net_nav'].iloc[-1]/nav[f'{key}_gross_nav'].iloc[-1]-factor)<1e-12
        for kind in ['gross','net']:
            r=a[(a.portfolio==key)&(a.kind==kind)]
            assert abs(np.prod(1+r.portfolio_return)-nav[f'{key}_{kind}_nav'].iloc[-1])<1e-11
            mm=m[(m.portfolio==key)&(m.kind==kind)]
            expected=r[r.year==2026].portfolio_return.iloc[0]
            assert abs(np.prod(1+mm.portfolio_return)-1-expected)<1e-12
        if key in official:
            for year,value in official[key].items():
                observed=a[(a.portfolio==key)&(a.kind=='net')&(a.year==year)].benchmark_return.iloc[0]
                assert abs(observed-value)<.000051,(key,year,observed,value)
                official_rows.append(dict(index=key,year=year,local_return=observed,official_rounded_return=value,difference=observed-value))
    checks.append('四组合145期权重、日净值、年度/月度复利恒等式、成本累计因子均通过')
    pd.DataFrame(official_rows).to_csv(OUT/'data/官方基准收益交叉核验.csv',index=False,encoding='utf-8-sig')
    checks.append('三指数2022—2025年度及2026年初至10月30日收益与中证官方资料在舍入精度内一致')
    diag=pd.read_csv(OUT/'data/daily_energy_diagnostics.csv')
    assert diag.label_end.dropna().max()<='2026-10-30'
    assert diag.date.max()=='2026-10-30'
    assert diag.loc[diag.label_end.isna(),'ic_score'].isna().all()
    repro=pd.read_csv(OUT/'data/diagnostic_score_reproduction.csv')
    assert repro.max_score_difference.max()<2e-5
    extension=pd.read_csv(OUT/'data/extension_score_reproduction.csv')
    assert extension.rank_correlation.min()>.99999 and extension.max_score_difference.max()<2e-5
    checks.append('历史得分按各fold真实宏观归一化复现；新增得分对照已有六期排名检查通过')
    checks.append('月末未到期10日标签未进入RankIC，全部标签价格截止日不晚于2026-10-30')
    manifest=pd.read_csv(OUT/'图表逐项替换清单.csv')
    assert set(manifest[manifest.type=='表'].number)==set(range(1,10))
    assert set(manifest[manifest.type=='图'].number)==set(range(1,22))
    for p in OUT.rglob('*.png'):
        with Image.open(p) as im:im.verify()
    for p in OUT.glob('*.docx'):
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    for p in OUT.rglob('*.pdf'):assert p.read_bytes().startswith(b'%PDF')
    checks.append('表1—9、图1—21编号齐全；全部PNG、PDF及Word容器可读')
    source=json.loads((OUT/'source_reference/source_document.json').read_text())
    assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest()==source['sha256']
    checks.append('原始Word SHA256与开工前一致，未被覆盖')
    print('source reference',source,flush=True)
    out=dict(status='PASS',cutoff='2026-10-30',checks=checks,n_trading_days=len(nav)-1,
             historical_score_max_error=float(repro.max_score_difference.max()),
             extension_min_rank_correlation=float(extension.rank_correlation.min()),
             extension_max_score_error=float(extension.max_score_difference.max()),
             price_fallback_count=len(pd.read_csv(OUT/'data/price_fallbacks.csv')),
             limitations='既有历史选股与数据可用时点限制仍保留，见计算口径说明；不表示无前视实盘业绩。')
    (OUT/'校验结果.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    # Portable hashes of deliverables; original multi-GB raw panels remain in the project.
    sums=[]
    for p in sorted(OUT.rglob('*')):
        if not p.is_file() or p.name=='SHA256SUMS' or '__pycache__' in str(p):continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        sums.append(f'{h.hexdigest()}  {p.relative_to(OUT)}')
    (OUT/'SHA256SUMS').write_text('\n'.join(sums)+'\n')
    print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()

"""Check delivered tables, Word/Excel data and figure assets."""
from pathlib import Path
import json,zipfile,hashlib
import numpy as np
import pandas as pd
from docx import Document
from openpyxl import load_workbook
from PIL import Image
from pypdf import PdfReader

OUT=Path(__file__).resolve().parents[1]

def main():
    checks=[]
    docpath=next(OUT.glob('*.docx'));doc=Document(docpath)
    index=pd.read_csv(OUT/'图表清单.csv')
    tables=index[index.type.eq('表')].sort_values('number')
    figures=index[index.type.eq('图')].sort_values('number')
    assert len(doc.tables)==len(tables)==6 and len(doc.inline_shapes)==len(figures)==7
    checks.append('Word contains exactly 6 editable tables and 7 figure images')
    for table,row in zip(doc.tables,tables.itertuples()):
        df=pd.read_csv((OUT/row.file).with_suffix('.csv'),dtype=str,keep_default_na=False)
        values=[[cell.text for cell in r.cells] for r in table.rows]
        assert values==[df.columns.tolist()]+df.values.tolist()
    checks.append('All Word table cells equal their published CSV values')
    book=load_workbook(OUT/'三组收益与市值行业对照.xlsx',read_only=True,data_only=True)
    for row in tables.itertuples():
        df=pd.read_csv((OUT/row.file).with_suffix('.csv'),dtype=str,keep_default_na=False)
        vals=[[str(v) for v in rr] for rr in book[f'表{row.number}_{row.title}'[:31]].values]
        assert vals==[df.columns.tolist()]+df.values.tolist()
    checks.append('All formatted Excel table cells equal their CSV values')
    for stem,sheet in [('performance_summary','精确_全期收益'),('annual_performance','精确_年度收益'),('period_returns','精确_逐期收益'),
        ('average_cap_exposures','精确_平均市值'),('period_exposures','精确_逐期市值行业'),('industry_weights','精确_行业权重'),
        ('cap_bucket_weights','精确_市值档位'),('cap_quintile_diagnostics','精确_市值五分组'),('regression_diagnostics','回归检验'),
        ('latest_holdings','最新持仓明细'),('guardian_then_size_only_target_weights','新增版全部目标权重'),('cost_diagnostic','费用诊断')]:
        src=pd.read_csv(OUT/'data'/f'{stem}.csv',float_precision='round_trip')
        dst=pd.read_excel(OUT/'三组收益与市值行业对照.xlsx',sheet_name=sheet)
        assert src.shape==dst.shape and src.columns.tolist()==dst.columns.tolist()
        for col in src:
            if pd.api.types.is_numeric_dtype(src[col]):assert np.allclose(src[col],dst[col],rtol=1e-13,atol=1e-13,equal_nan=True),(stem,col)
            else:assert src[col].fillna('').astype(str).tolist()==dst[col].fillna('').astype(str).tolist(),(stem,col)
    checks.append('All 12 precise Excel sheets match their source data')
    assert len(PdfReader(OUT/'三组对照图表汇总.pdf').pages)==13
    checks.append('Figure/table PDF has 13 pages')
    for row in index.itertuples():
        path=OUT/row.file
        with Image.open(path) as im:im.verify()
        for ext in ['.svg','.pdf']:assert path.with_suffix(ext).is_file()
        assert len(PdfReader(path.with_suffix('.pdf')).pages)==1
    checks.append('All 13 table/figure PNG, SVG and single-page PDF assets exist and load')
    with zipfile.ZipFile(docpath) as z:
        media=[z.read(n) for n in z.namelist() if n.startswith('word/media/')]
        for row in figures.itertuples():assert (OUT/row.file).read_bytes() in media
    checks.append('All seven Word embedded figures equal published PNG files byte for byte')
    audit=pd.read_csv(OUT/'data/绘图节点校验.csv')
    assert audit.max_node_error.eq(0).all() and len(audit)==24
    checks.append('24 smoothed series preserve all true nodes and interval bounds')
    nodes=pd.read_csv(OUT/'data/cumulative_excess_nodes.csv',float_precision='round_trip')
    periods=pd.read_csv(OUT/'data/period_returns.csv',float_precision='round_trip')
    assert len(nodes)==146 and nodes.date.iloc[-1]=='2026-10-30'
    for key in ['original','size_industry','size_only']:
        g=periods[periods.strategy.eq(key)].sort_values('signal_date')
        expected=np.r_[0.,100*(g.net_nav-g.benchmark_nav)]
        assert np.allclose(nodes[key+'_cumulative_excess_pp'],expected,rtol=0,atol=1e-10)
    checks.append('All 146 cumulative excess nodes per strategy equal 100 times portfolio-minus-benchmark NAV')
    cost=pd.read_csv(OUT/'data/cost_diagnostic.csv').set_index('case')
    old=periods[periods.strategy.eq('original')].reset_index(drop=True)
    new=periods[periods.strategy.eq('size_only')].reset_index(drop=True)
    assert abs(cost.loc['size_only_with_original_period_cost_diagnostic','net_nav']-np.prod(1+new.gross_return-.003*old.turnover))<1e-12
    checks.append('Cost diagnostic replaces only period costs and is separate from tradable strategies')
    res={'status':'PASS','checks':checks,'check_count':len(checks)}
    (OUT/'交付校验结果.json').write_text(json.dumps(res,ensure_ascii=False,indent=2))
    print(json.dumps(res,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

"""Check Top100 replacements and exact preservation of the other report components."""
from pathlib import Path
import json,hashlib,zipfile,re
import numpy as np
import pandas as pd
from lxml import etree as ET
from docx import Document
from pypdf import PdfReader
from PIL import Image
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
BASE=ROOT/'outputs/report_original3p27_20261030';EXP=ROOT/'outputs/top100_guardian_size_only_20261030'
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
READ=lambda p:pd.read_csv(p,float_precision='round_trip')
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}

def close(a,b,atol=1e-10):np.testing.assert_allclose(a,b,rtol=0,atol=atol)

def main():
    checked=[]
    for folder,protected in [('figures',set(range(1,22))-{14,15,16,19,20}),('tables',{5,6,9})]:
        for path in (BASE/folder).iterdir():
            if int(path.name[1:3]) in protected:
                assert SHA(path)==SHA(OUT/folder/path.name),path.name;checked.append(str(path.relative_to(BASE)))
    for path in (BASE/'bonus').iterdir():
        assert SHA(path)==SHA(OUT/'bonus'/path.name);checked.append(str(path.relative_to(BASE)))
    for path in (OUT/'data').iterdir():
        if path.name.startswith(('hs300_','zz500_','zz1000_')) or path.name in ['daily_energy_diagnostics.csv','daily_rank_ic.csv','ic_summary.json']:
            assert SHA(path)==SHA(BASE/'data'/path.name);checked.append(str(path.relative_to(OUT)))
    for name in ['full_sample_statistics.csv','annual_statistics.csv','monthly_returns.csv']:
        a=READ(BASE/'data'/name);b=READ(OUT/'data'/name)
        pd.testing.assert_frame_equal(a[a.portfolio.ne('all_a')].reset_index(drop=True),b[b.portfolio.ne('all_a')].reset_index(drop=True),check_exact=True)
    oldnav=READ(BASE/'data/period_nav.csv');nav=READ(OUT/'data/period_nav.csv')
    protected=[c for c in nav if not c.startswith('all_a_')]+['all_a_benchmark_nav']
    pd.testing.assert_frame_equal(oldnav[protected],nav[protected],check_exact=True)
    p=READ(OUT/'data/all_a_period_returns.csv');source=READ(EXP/'data/period_returns.csv').query("strategy=='size_only'").reset_index(drop=True)
    for c in ['gross_return','net_return','gross_nav','net_nav','turnover','benchmark_return']:
        assert np.array_equal(p[c],source[c]),c
    assert len(p)==145 and p.end_date.max()=='2026-10-30'
    close(p.gross_nav.iloc[-1],3.210127135289552);close(p.net_nav.iloc[-1],2.4024631611927956)
    weights=READ(OUT/'data/all_a_target_weights.csv')
    assert weights.groupby('signal_date').size().eq(100).all();close(weights.groupby('signal_date').weight.sum(),1)
    full=READ(OUT/'data/full_sample_statistics.csv');exp=READ(EXP/'data/performance_summary.csv').query("strategy=='size_only'")
    for kind in ['gross','net']:
        a=full.query("portfolio=='all_a' and kind==@kind").iloc[0];b=exp.query('kind==@kind').iloc[0]
        for old,new in [('cumulative_return','cumulative_return'),('annual_return','annual_return'),('annual_excess_pp','annual_excess_pp'),('mdd','max_drawdown'),('relative_mdd','relative_max_drawdown'),('volatility','volatility'),('information_ratio','information_ratio')]:close(a[old],b[new])
    annual=READ(OUT/'data/annual_statistics.csv');months=READ(OUT/'data/monthly_returns.csv')
    for kind in ['gross','net']:
        for year,g in p.groupby(p.signal_date.str[:4]):
            r=annual[(annual.portfolio=='all_a')&(annual.kind==kind)&(annual.year==int(year))].iloc[0]
            close(r.portfolio_return,np.prod(1+g[kind+'_return'])-1)
        for month,g in p[p.signal_date.str.startswith('2026')].groupby(p.signal_date.str[:7]):
            r=months[(months.portfolio=='all_a')&(months.kind==kind)&(months.month==month)].iloc[0]
            close(r.portfolio_return,np.prod(1+g[kind+'_return'])-1)
            close(r.excess_pp,np.prod(1+g[kind+'_return'])-np.prod(1+g.benchmark_return))
    oldmon=READ(BASE/'data/monthly_diagnostics.csv');newmon=READ(OUT/'data/monthly_diagnostics.csv')
    columns=[c for c in oldmon if c not in ['portfolio_return','benchmark_return','excess_pp']]
    pd.testing.assert_frame_equal(oldmon[columns],newmon[columns],check_exact=True)
    csv19=READ(OUT/'display_data/图19_年化折线源数据.csv');old19=READ(BASE/'display_data/图19_年化折线源数据.csv')
    for label,key in [('全A Top100 有摩擦','all_a'),('沪深300增强','hs300'),('中证1000增强','zz1000')]:
        rows=csv19[csv19.series.eq(label)];assert rows.year.tolist()==list(range(2021,2027))
        close(rows.value,annual[(annual.portfolio==key)&(annual.kind=='net')].sort_values('year').annualized_excess_pp)
        if key!='all_a':assert np.array_equal(rows.value,old19[old19.series.eq(label)].value)
    for color in ['#b3443d','#2b817b']:
        paths=[]
        for root in [BASE,OUT]:
            svg=ET.parse(next((root/'figures').glob('图19_*.svg')))
            values=[n.get('d') for n in svg.iter() if n.tag.endswith('path') and 'stroke: '+color in n.get('style','') and len(re.findall(r'\bL\b',n.get('d','')))==5]
            assert len(values)==1 and 'C' not in values[0];paths.append(values)
        assert paths[0]==paths[1],color
    for number in [14,15]:
        anchor=READ(OUT/'display_data'/f'图{number:02d}_真实取样节点.csv');assert anchor.date.tolist()==nav.date.tolist()
        for kind in ['gross','net']:
            expected=nav[f'all_a_{kind}_nav']
            if number==15:expected=(expected-nav.all_a_benchmark_nav)*100
            close(anchor[kind],expected)
    def tablecsv(root,no):return pd.read_csv(next((root/'tables').glob(f'表{no:02d}_*.csv')),dtype=str,keep_default_na=False)
    assert tablecsv(BASE,7).iloc[1:].equals(tablecsv(OUT,7).iloc[1:])
    a,b=tablecsv(BASE,8),tablecsv(OUT,8).rename(columns={'原始Score IC':'Score IC'})
    assert a.iloc[:,:-1].equals(b.iloc[:,:-1])
    patch=json.loads((OUT/'source_reference/word_patch_manifest.json').read_text());src=Path(patch['source'])
    assert SHA(src)==patch['source_sha256']==SHA(BASE/src.name)
    newdoc=OUT/'PRIME_Top100仅市值中性化图表更新_截至20261030.docx'
    with zipfile.ZipFile(src) as a,zipfile.ZipFile(newdoc) as b:
        assert a.namelist()==b.namelist() and b.testzip() is None
        changed=[name for name in a.namelist() if a.read(name)!=b.read(name)]
        assert set(changed)==set(patch['updated_parts'])
        old=ET.fromstring(a.read('word/document.xml')).find('w:body',NS)
        new=ET.fromstring(b.read('word/document.xml')).find('w:body',NS)
        assert len(old)==len(new)
        for i,(x,y) in enumerate(zip(old,new)):
            if i not in patch['updated_body_blocks']:assert ET.tostring(x,method='c14n')==ET.tostring(y,method='c14n'),i
    doc=Document(newdoc);assert len(doc.tables)==13 and len(doc.inline_shapes)==17
    book=pd.ExcelFile(OUT/'实验表格汇总_截至20261030.xlsx')
    for i in range(9):
        df=tablecsv(OUT,i+1);expected=[df.columns.tolist()]+df.values.tolist()
        assert [[c.text for c in row.cells] for row in doc.tables[i].rows]==expected
        sheet=pd.read_excel(book,sheet_name=book.sheet_names[i],dtype=str,keep_default_na=False)
        assert sheet.columns.tolist()==df.columns.tolist() and sheet.values.tolist()==df.values.tolist()
    for folder,n in [('figures',21),('tables',9)]:
        for ext in ['png','pdf','svg']:assert len(list((OUT/folder).glob('*.'+ext)))==n
        for path in (OUT/folder).glob('*.png'):
            with Image.open(path) as im:im.verify()
    assert len(PdfReader(OUT/'实验图表汇总_截至20261030.pdf').pages)==30
    assert len(PdfReader(OUT/'更新曲线图_截至20261030.pdf').pages)==8
    result=dict(status='PASS',source_word=str(BASE/src.name),original_word_unchanged=True,
                top100_gross_nav=float(p.gross_nav.iloc[-1]),top100_net_nav=float(p.net_nav.iloc[-1]),
                index_enhancement_tables_unchanged=[5,6],index_enhancement_figures_unchanged=[17,18],
                csi500_bonus_unchanged=True,mixed_table7_index_rows_unchanged=True,
                figure19_index_data_and_svg_coordinates_identical=True,figure19_straight_lines_2021_2026=True,
                original_model_ic_and_energy_diagnostics_preserved=True,word_excel_csv_match=True,
                untouched_docx_parts_identical=True,changed_docx_parts=changed,
                unchanged_asset_checks=len(checked),unchanged_assets=checked,n_tables=9,n_figures=21,
                word_validation='Content, structure and unchanged components; no Word-engine pagination render')
    (OUT/'校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='unchanged_assets'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

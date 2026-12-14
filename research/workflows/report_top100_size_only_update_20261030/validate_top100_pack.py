"""Check requested figure style, underlying arithmetic, Word extraction and source integrity."""
from pathlib import Path
import hashlib,json,zipfile,posixpath
import numpy as np
import pandas as pd
from lxml import etree as ET
from pypdf import PdfReader
from docx import Document
from PIL import Image

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
BASE=ROOT/'outputs/report_original3p27_20261030'
PACK=OUT/'Top100三图四表'
DOC=OUT/'仅市值中性化_Top100三图四表_截至20261030.docx'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
READ=lambda p:pd.read_csv(p,float_precision='round_trip')
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    checks=[]
    for item in json.loads((OUT/'source_reference/input_hashes.json').read_text()):assert SHA(item['path'])==item['sha256']
    checks.append('Original source documents and frozen size-only experiment unchanged')
    base=json.loads((BASE/'图形样式与文字核对.json').read_text())
    new=json.loads((OUT/'图形样式与文字核对.json').read_text())
    for number in [14,15,16]:
        for field in ['labels','colors','series_per_panel','title']:assert new[str(number)][field]==base[str(number)][field],(number,field)
    checks.append('Figures 14/15/16 preserve original Word labels, colors, titles and series counts')
    p=READ(OUT/'data/all_a_period_returns.csv');assert len(p)==145
    close=lambda a,b:np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
    close(p.net_return,p.gross_return-.003*p.turnover)
    close(p.gross_nav,np.cumprod(1+p.gross_return));close(p.net_nav,np.cumprod(1+p.net_return))
    close(p.benchmark_nav,np.cumprod(1+p.benchmark_return))
    checks.append('All 145 period costs and gross/net/benchmark compounding independently recomputed')
    for number in [14,15]:
        f=READ(OUT/'display_data'/f'图{number:02d}_真实取样节点.csv')
        assert len(f)==146 and f.date.iloc[-1]=='2026-10-30'
        for kind in ['gross','net']:
            expected=np.r_[1.,p[kind+'_nav']]
            if number==15:expected=100*(expected-np.r_[1.,p.benchmark_nav])
            close(f[kind],expected)
    checks.append('Net-value and cumulative-excess curves match every actual source node')
    cost=READ(OUT/'data/annual_cost_impact.csv');bars=READ(OUT/'display_data/图16_年化柱形源数据.csv')
    for year,g in p.groupby(p.signal_date.str[:4]):
        n=int(year);row=cost[cost['信号年']==n].iloc[0];days=g.holding_days.sum()
        ga=np.prod(1+g.gross_return)**(252/days)-1;na=np.prod(1+g.net_return)**(252/days)-1
        ba=np.prod(1+g.benchmark_return)**(252/days)-1
        close(row['成本对年化收益影响_百分点'],100*(ga-na))
        close(row['毛年化超额_百分点'],100*(ga-ba));close(row['净年化超额_百分点'],100*(na-ba))
        close(bars[(bars.year==n)&bars.series.eq('无摩擦 年化超额')].value.iloc[0],ga-ba)
        close(bars[(bars.year==n)&bars.series.eq('有摩擦 年化超额')].value.iloc[0],na-ba)
    assert cost.loc[cost['信号年']==2025,'最后结算日'].iloc[0]=='2026-01-15'
    checks.append('Six annual gross/net excess bars and cost effects use 252/holding-days, with 2025 cross-year boundary explicit')
    audit=READ(OUT/'display_data/平滑节点校验.csv')
    assert audit.max_anchor_error.max()<1e-10
    checks.append('Smoothed curves preserve every original node')
    catalog=pd.read_csv(OUT/'本次三图四表清单.csv');assert len(catalog)==7
    for row in catalog.itertuples():
        f=OUT/row.file;folder='tables' if row.type=='表' else 'figures'
        for ext in ['.png','.pdf','.svg']+(['.csv'] if row.type=='表' else []):
            assert SHA(f.with_suffix(ext))==SHA(OUT/folder/f.with_suffix(ext).name)
        with Image.open(f) as im:im.verify()
    checks.append('All focused PNG/PDF/SVG/CSV assets exactly match the full report')
    doc=Document(DOC);assert len(doc.tables)==4 and len(doc.inline_shapes)==3
    book=pd.ExcelFile(OUT/'仅市值中性化_Top100图表数据_截至20261030.xlsx');assert len(book.sheet_names)==10
    for i in range(4):
        f=next((OUT/'tables').glob(f'表{i+1:02d}_*.csv'));df=pd.read_csv(f,dtype=str,keep_default_na=False)
        assert [[c.text for c in row.cells] for row in doc.tables[i].rows]==[df.columns.tolist()]+df.values.tolist()
        assert pd.read_excel(book,sheet_name=i,dtype=str,keep_default_na=False).equals(df)
    checks.append('Focused Word has four editable tables and three figures; all four tables equal CSV and Excel')
    with zipfile.ZipFile(DOC) as z:
        assert z.testzip() is None
        xml=ET.fromstring(z.read('word/document.xml'));rel=ET.fromstring(z.read('word/_rels/document.xml.rels'))
        rels={r.get('Id'):r.get('Target') for r in rel};blips=xml.findall('.//a:blip',NS);assert len(blips)==3
        for no,blip in zip([14,15,16],blips):
            target=posixpath.normpath('word/'+rels[blip.get('{'+NS['r']+'}embed')])
            f=next((OUT/'figures').glob(f'图{no:02d}_*.png'));assert z.read(target)==f.read_bytes()
        text=''.join(xml.xpath('.//w:t/text()',namespaces=NS))
        for phrase in ['不含行业哑变量','2026-01-15','不是年度超额的累计和','3.210127','2.402463','0.003']:
            assert phrase in text,phrase
    checks.append('Embedded figure bytes and size-only, cumulative-excess, fee and signal-year explanations verified')
    assert len(PdfReader(OUT/'仅市值中性化_Top100三图四表_截至20261030.pdf').pages)==7
    checks.append('Focused PDF has exactly seven figure/table pages')
    result=dict(status='PASS',checks=checks,check_count=len(checks),
        word_validation='Content and structure validated; no Word-engine pagination render')
    (OUT/'专项校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

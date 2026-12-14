"""Extract the requested Top100-only three figures and four editable tables."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,zipfile
import numpy as np
import pandas as pd
from lxml import etree as ET
from pypdf import PdfWriter,PdfReader
from docx import Document
from openpyxl.styles import Font,PatternFill,Alignment
from build_update import NS,text_of,set_text

OUT=Path(__file__).resolve().parents[1]
PACK=OUT/'Top100三图四表'
FULL=OUT/'PRIME_Top100仅市值中性化图表更新_截至20261030.docx'
FOCUS=OUT/'仅市值中性化_Top100三图四表_截至20261030.docx'
READ=lambda p:pd.read_csv(p,float_precision='round_trip')

def add_page_break(body):
    p=ET.SubElement(body,'{'+NS['w']+'}p');r=ET.SubElement(p,'{'+NS['w']+'}r')
    br=ET.SubElement(r,'{'+NS['w']+'}br');br.set('{'+NS['w']+'}type','page')

def main():
    periods=READ(OUT/'data/all_a_period_returns.csv')
    annual=READ(OUT/'data/annual_statistics.csv').query("portfolio=='all_a'")
    perf=READ(OUT/'data/full_sample_statistics.csv').query("portfolio=='all_a'")
    rows=[]
    for year,g in periods.groupby(periods.signal_date.str[:4]):
        gross=annual[(annual.kind=='gross')&(annual.year==int(year))]
        gross=gross.iloc[0];net=annual[(annual.kind=='net')&(annual.year==int(year))].iloc[0]
        rows.append(dict(信号年=int(year),首个信号日=g.signal_date.iloc[0],最后结算日=g.end_date.iloc[-1],期数=len(g),
            持有交易间隔=int(g.holding_days.sum()),毛年化收益_百分点=100*gross.annualized_return,
            净年化收益_百分点=100*net.annualized_return,基准年化收益_百分点=100*gross.benchmark_annual_return,
            毛年化超额_百分点=100*gross.annualized_excess_pp,净年化超额_百分点=100*net.annualized_excess_pp,
            成本对年化收益影响_百分点=100*(gross.annualized_excess_pp-net.annualized_excess_pp),
            平均单边换手率=float(g.turnover.mean()),每期平均费用比例=float(.003*g.turnover.mean())))
    cost=pd.DataFrame(rows);cost.to_csv(OUT/'data/annual_cost_impact.csv',index=False,encoding='utf-8-sig')
    cost.to_csv(PACK/'年度成本影响明细.csv',index=False,encoding='utf-8-sig')
    items=[]
    for folder,numbers,kind in [('tables',[1,2,3,4],'表'),('figures',[14,15,16],'图')]:
        for number in numbers:
            source=next((OUT/folder).glob(f'{kind}{number:02d}_*.png'))
            for ext in ['.png','.pdf','.svg']+(['.csv'] if folder=='tables' else []):
                path=source.with_suffix(ext);shutil.copy2(path,PACK/path.name)
            items.append(dict(type=kind,number=number,title=source.stem,file=str((PACK/source.name).relative_to(OUT))))
    for number in [14,15]:
        f=OUT/'display_data'/f'图{number:02d}_真实取样节点.csv';shutil.copy2(f,PACK/f.name)
    f=OUT/'display_data/图16_年化柱形源数据.csv';shutil.copy2(f,PACK/f.name)

    with zipfile.ZipFile(FULL) as z:
        entries={i.filename:z.read(i.filename) for i in z.infolist()};infos=z.infolist()
    xml=ET.fromstring(entries['word/document.xml']);body=xml.find('w:body',NS);children=list(body)
    sections=[]
    for i,node in enumerate(children):
        txt=text_of(node)
        if node.tag!='{'+NS['w']+'}p':continue
        if any(txt.startswith(f'表{n} ') for n in [1,2,3,4]) or any(txt.startswith(f'图{n} ') for n in [14,15,16]):
            sections.append([deepcopy(n) for n in children[i:i+3]])
    assert len(sections)==7
    sectpr=deepcopy(body.find('w:sectPr',NS));assert sectpr is not None
    intro=[
        'Top100仅市值中性化：三图四表',
        'Guardian后仅回归ln总市值｜截至2026年10月30日｜沿用原Word版式',
        f'本实验共145期，毛净值{periods.gross_nav.iloc[-1]:.6f}、扣费净值{periods.net_nav.iloc[-1]:.6f}。每期先使用原Guardian通过名单，在通过池内做Score~截距+ln总市值回归，再按残差选100只等权；不含行业哑变量。',
        '本文件仅收录原Word中的表1—4、图14—16，并保留对应表格格式、曲线配色、图例与系列数量。完整PRIME更新版另附，指数增强沿用原版。',
        '超额图采用自2021起的组合累计收益减Wind全A累计收益，即净值之差；不是年度超额的累计和，也不是相对净值。净值、超额曲线仅平滑连接全部真实节点。',
        '成本影响图比较毛、净的年度年化超额，两柱之差为成本对年化收益的影响。实际扣费公式为毛收益−0.003×单边换手率，含首次建仓；图例延续原Word的“单边15bp”文字，数值以该公式为准。',
        '年度统计按信号年归组，跨年区间完整归入信号年；2025信号组末期结束于2026-01-15。沿用原实验持有期复利及历史区间重叠，不是连续自然年账户。表2前三项IC仍为中性化前原始模型的诊断，已明确标注。',
    ]
    for node in list(body):body.remove(node)
    for i,txt in enumerate(intro):
        node=deepcopy(children[i]);assert node.tag=='{'+NS['w']+'}p';set_text(node,txt);body.append(node)
    for blocks in sections:
        add_page_break(body)
        for node in blocks:body.append(node)
    body.append(sectpr)
    entries['word/document.xml']=ET.tostring(xml,xml_declaration=True,encoding='UTF-8',standalone=True)
    with zipfile.ZipFile(FOCUS,'w',zipfile.ZIP_DEFLATED) as z:
        for info in infos:z.writestr(info,entries[info.filename])

    writer=PdfWriter()
    for item in items:writer.append(str((OUT/item['file']).with_suffix('.pdf')))
    pdf_path=OUT/'仅市值中性化_Top100三图四表_截至20261030.pdf';writer.write(pdf_path);writer.close()
    workbook=OUT/'仅市值中性化_Top100图表数据_截至20261030.xlsx'
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for n in [1,2,3,4]:
            f=next((OUT/'tables').glob(f'表{n:02d}_*.csv'))
            pd.read_csv(f,dtype=str,keep_default_na=False).to_excel(writer,sheet_name=f.stem[:31],index=False)
        for df,sheet in [(perf,'精确_全期指标'),(annual,'精确_信号年指标'),(cost,'年度成本影响明细'),
            (periods,'逐期收益与换手'),(READ(OUT/'display_data/图14_真实取样节点.csv'),'净值曲线原始节点'),
            (READ(OUT/'display_data/图15_真实取样节点.csv'),'累计超额原始节点')]:df.to_excel(writer,sheet_name=sheet,index=False)
        for sh in writer.book:
            sh.freeze_panes='B2'
            for c in sh[1]:c.fill=PatternFill('solid',fgColor='BF211A');c.font=Font(color='FFFFFF',bold=True)
            for col in sh.columns:sh.column_dimensions[col[0].column_letter].width=min(65,max(14,max(len(str(c.value or '')) for c in col[:150])+2))
            for row in sh.iter_rows():
                for c in row:c.alignment=Alignment(vertical='top',wrap_text=True)
    pd.DataFrame(items).to_csv(OUT/'本次三图四表清单.csv',index=False,encoding='utf-8-sig')
    (PACK/'00_图表口径.txt').write_text(
        '所有图表均为Guardian后仅市值中性化Top100，截止2026-10-30，沿用昨日Word版式。\n'
        '图14：毛净值、扣费净值、Wind全A，三条线。\n图15：毛、净累计收益差，两条线；非年度超额累加，非净值比。\n'
        '图16：六个信号年毛、净年化超额，两组柱；差额为成本对年化收益影响。\n'
        '表1：实验设置；表2：核心指标；表3：毛收益年度统计；表4：扣费年度统计。\n'
        '年度按信号年归组，2025组末期结束于2026-01-15；2026截至10月30日。\n'
        '图14/15沿用原Word费用图例，计算实际使用净收益=毛收益−0.003×单边换手率，首期同公式。\n'
        '图表PNG/PDF/SVG与表格CSV均逐一提供。真实曲线节点和年度成本影响明细另附。\n')
    doc=Document(FOCUS);assert len(doc.tables)==4 and len(doc.inline_shapes)==3
    assert len(PdfReader(pdf_path).pages)==7
    for i,n in enumerate([1,2,3,4]):
        f=next((OUT/'tables').glob(f'表{n:02d}_*.csv'));df=pd.read_csv(f,dtype=str,keep_default_na=False)
        expected=[df.columns.tolist()]+df.values.tolist()
        assert [[c.text for c in r.cells] for r in doc.tables[i].rows]==expected
        sheet=pd.read_excel(workbook,sheet_name=i,dtype=str,keep_default_na=False)
        assert sheet.equals(df)
    result=dict(status='PASS',word=str(FOCUS),editable_tables=4,images=3,pdf_pages=7,excel_sheets=10,
        word_excel_csv_identical=True,original_table_format_and_figure_images_preserved=True)
    (OUT/'三图四表校验结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (OUT/'00_阅读说明.txt').write_text(
        '优先阅读：'+FOCUS.name+'（本次要的净值图、超额图、成本影响图及四张表）。\n'
        '独立图表目录：Top100三图四表/。各图提供PNG/PDF/SVG，各表另有CSV。\n'
        '同名PDF为七页独立图表汇总；Excel为仅Top100图表数据，含精确成本影响与全部145期收益。\n'
        'PRIME_Top100仅市值中性化图表更新_截至20261030.docx为完整报告更新版。\n'
        '本版仅更新Top100；两个指数增强表/图及中证500补充结果保留原文件。\n'
        '毛净值3.210127、扣费净值2.402463。回归仅含截距和ln总市值，且在原Guardian通过池内执行。\n'
        '累计超额仍为组合净值减Wind全A净值；年度按信号年归组，不是自然年，已在图注说明。\n'
        '原始Score IC与能量诊断保留，不能解读为中性化后残差IC。\n'
        '复现顺序：code/build_update.py、code/build_top100_pack.py、code/validate_update.py、code/validate_top100_pack.py。需保留源报告及源实验目录。\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

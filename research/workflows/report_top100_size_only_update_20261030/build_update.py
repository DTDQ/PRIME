"""Replace only Top100 data, tables and chart components in the delivered Word report."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,zipfile,posixpath
import numpy as np
import pandas as pd
from lxml import etree as ET
from pypdf import PdfReader,PdfWriter
import wordstyle_plotting as plot

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
BASE=ROOT/'outputs/report_original3p27_20261030'
EXP=ROOT/'outputs/top100_guardian_size_only_20261030'
SOURCE_DOC=OUT/'source_reference/PRIME_原版3.27实验更新_截至20261030.docx'
DOC_NAME='PRIME_Top100仅市值中性化图表更新_截至20261030.docx'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
UPDATED_TABLES={1,2,3,4,7,8};UPDATED_FIGURES={14,15,16,19,20}
PCT=lambda v,n=2:f'{v*100:.{n}f}%'
PP=lambda v:f'{v*100:+.2f}'
SHA=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):return pd.read_csv(p,float_precision='round_trip')

def metrics(b,kind):
    r=b[kind+'_return'].to_numpy();bench=b.benchmark_return.to_numpy();days=b.holding_days.sum();ppy=252*len(b)/days
    nav=np.cumprod(1+r);bn=np.cumprod(1+bench);rel=nav/bn
    ann=nav[-1]**(252/days)-1;ba=bn[-1]**(252/days)-1;ex=r-bench
    return dict(portfolio_return=float(nav[-1]-1),benchmark_return=float(bn[-1]-1),excess_pp=float(nav[-1]-bn[-1]),relative_excess=float(rel[-1]-1),
                annualized_return=float(ann),annualized_excess_pp=float(ann-ba),benchmark_annual_return=float(ba),
                mdd=float((nav/np.maximum.accumulate(nav)-1).min()),relative_mdd=float((rel/np.maximum.accumulate(rel)-1).min()),
                volatility=float(r.std(ddof=1)*np.sqrt(ppy)) if len(r)>1 else np.nan,
                information_ratio=float(ex.mean()/ex.std(ddof=1)*np.sqrt(ppy)) if len(r)>1 else np.nan,n_days=int(days),n_periods=len(b))

def prepare_data():
    for file in (BASE/'data').glob('*'):
        if file.is_file() and (file.name.startswith(('hs300_','zz500_','zz1000_')) or file.name in ['daily_energy_diagnostics.csv','daily_rank_ic.csv','daily_rank_ic_historical.csv','ic_summary.json','benchmark_daily_closes.csv','diagnostic_score_reproduction.csv','extension_score_reproduction.csv','diagnostics_model_windows.json']):
            shutil.copyfile(file,OUT/'data'/file.name)
    source=read(EXP/'data/period_returns.csv').query("strategy=='size_only'").reset_index(drop=True)
    old=read(BASE/'data/all_a_period_returns.csv');p=old.copy()
    assert source.signal_date.tolist()==p.signal_date.tolist()
    for c in ['gross_return','net_return','turnover','gross_nav','net_nav']:p[c]=source[c].to_numpy()
    assert np.array_equal(p.benchmark_return,source.benchmark_return)
    p['gross_excess_pp']=p.gross_return-p.benchmark_return;p['net_excess_pp']=p.net_return-p.benchmark_return
    p['source']='guardian_then_size_only_residual_selection'
    p.to_csv(OUT/'data/all_a_period_returns.csv',index=False)
    targets=read(EXP/'data/guardian_then_size_only_target_weights.csv');targets['buy_date']=targets.signal_date.map(p.set_index('signal_date').buy_date)
    targets.to_csv(OUT/'data/all_a_target_weights.csv',index=False)
    nav=read(BASE/'data/period_nav.csv')
    for kind in ['gross','net']:nav[f'all_a_{kind}_nav']=np.r_[1,p[kind+'_nav']]
    nav.to_csv(OUT/'data/period_nav.csv',index=False)
    full=[];annual=[];monthly=[]
    for kind in ['gross','net']:
        m=metrics(p,kind)
        full.append(dict(portfolio='all_a',kind=kind,start=p.signal_date.iloc[0],end='2026-10-30',
                         cumulative_return=m['portfolio_return'],annual_return=m['annualized_return'],annual_excess_pp=m['annualized_excess_pp'],cumulative_relative=m['relative_excess'],
                         **{k:v for k,v in m.items() if k not in ['portfolio_return','annualized_return','annualized_excess_pp','relative_excess']}))
        for year,g in p.groupby(p.signal_date.str[:4]):annual.append(dict(portfolio='all_a',kind=kind,year=int(year),start=g.signal_date.iloc[0],end=g.end_date.iloc[-1],**metrics(g,kind)))
        for month,g in p[p.signal_date.str.startswith('2026')].groupby(p.signal_date.str[:7]):monthly.append(dict(portfolio='all_a',kind=kind,month=month,start=g.signal_date.iloc[0],end=g.end_date.iloc[-1],**metrics(g,kind)))
    for name,rows in [('full_sample_statistics.csv',full),('annual_statistics.csv',annual),('monthly_returns.csv',monthly)]:
        before=read(BASE/'data'/name);after=pd.concat([pd.DataFrame(rows),before[before.portfolio.ne('all_a')]],ignore_index=True)[before.columns]
        after.to_csv(OUT/'data'/name,index=False)
    mon=read(BASE/'data/monthly_diagnostics.csv').set_index('month');mr=pd.DataFrame(monthly).query("kind=='net'").set_index('month')
    for c in ['portfolio_return','benchmark_return','excess_pp']:mon[c]=mr.loc[mon.index,c]
    mon.to_csv(OUT/'data/monthly_diagnostics.csv')
    costs=read(BASE/'data/rebalance_costs.csv');mask=costs.portfolio.eq('all_a')
    costs.loc[mask,'one_way_turnover']=p.turnover.to_numpy();costs.loc[mask,'fee_fraction']=p.turnover.to_numpy()*.003
    costs.to_csv(OUT/'data/rebalance_costs.csv',index=False)
    for file in ['regression_diagnostics.csv','period_exposures.csv','average_cap_exposures.csv','latest_holdings.csv']:
        shutil.copyfile(EXP/'data'/file,OUT/'data'/file)
    shutil.copyfile(EXP/'结果摘要.json',OUT/'source_reference/残差实验结果摘要.json')
    shutil.copyfile(EXP/'校验结果.json',OUT/'source_reference/残差实验校验结果.json')
    nav.to_csv(OUT/'data/图14_15_17_18_持有期曲线源数据.csv',index=False)
    read(OUT/'data/annual_statistics.csv').to_csv(OUT/'data/图16_19_年度源数据.csv',index=False)
    mon.to_csv(OUT/'data/图20_21_月度源数据.csv')
    return p

def update_tables(p):
    frames={int(f.name[1:3]):pd.read_csv(f,dtype=str,keep_default_na=False) for f in (OUT/'tables').glob('*.csv')}
    paths={int(f.name[1:3]):f for f in (OUT/'tables').glob('*.csv')}
    full=read(OUT/'data/full_sample_statistics.csv');annual=read(OUT/'data/annual_statistics.csv');mon=read(OUT/'data/monthly_diagnostics.csv')
    g=full.query("portfolio=='all_a' and kind=='gross'").iloc[0];n=full.query("portfolio=='all_a' and kind=='net'").iloc[0]
    ic=json.loads((OUT/'data/ic_summary.json').read_text())
    t=frames[1]
    updates={0:'2021-01-04至2026-10-30，共145期；末期按10月30日收盘价估值。',
             1:'ext16_2101冻结模型及原Guardian通过名单；仅对Score做仅市值回归，不重训。',
             3:'先固定原Guardian通过池；仅回归Score对截距及ln总市值，按残差选Top100等权，不含行业项。',
             4:'残差选股145期毛净值3.210127、扣费净值2.402463；基准Wind全A。'}
    for i,v in updates.items():t.iloc[i,1]=v
    t.iloc[4,0]='本版期末净值'
    t.iloc[7,1]='沿用持有期复利与费用方法；Top100换成残差选股。指数增强保持底稿原值。图19直线连接。'
    rows=[['原始Score RankIC',PCT(ic['rank_ic_mean']),PCT(ic['rank_ic_mean'])],['原始Score ICIR',f"{ic['icir']:.3f}",f"{ic['icir']:.3f}"],
          ['原始Score IC胜率',PCT(ic['ic_win_rate'],1),PCT(ic['ic_win_rate'],1)],['年化超额（百分点）',PP(g.annual_excess_pp),PP(n.annual_excess_pp)],
          ['年化收益',PCT(g.annual_return),PCT(n.annual_return)],['最大回撤',PCT(g.mdd),PCT(n.mdd)],
          ['每次平均单边换手率',PCT(p.turnover.mean(),1),PCT(p.turnover.mean(),1)],['累计收益',PCT(g.cumulative_return),PCT(n.cumulative_return)],
          ['累计超额（收益差）',PCT(g.excess_pp),PCT(n.excess_pp)]]
    frames[2]=pd.DataFrame(rows,columns=frames[2].columns)
    for no,kind in [(3,'gross'),(4,'net')]:
        a=annual.query("portfolio=='all_a' and kind==@kind").sort_values('year');frames[no]=pd.DataFrame({
            '年份':[str(y) if y!=2026 else '2026截至10/30' for y in a.year],'区间超额(pp)':[PP(v) for v in a.excess_pp],
            '最大回撤':[PCT(v) for v in a.mdd],'信息比':[f'{v:.2f}' for v in a.information_ratio],
            '区间收益':[PCT(v) for v in a.portfolio_return],'年化波动':[PCT(v) for v in a.volatility]})
    frames[7].iloc[0,2:]=[PP(n.annual_excess_pp),PCT(n.mdd),PCT(n.relative_mdd)]
    frames[8]['净月度超额(pp)']=[PP(v) for v in mon.excess_pp]
    frames[8]=frames[8].rename(columns={'Score IC':'原始Score IC'})
    notes={1:'Top100先经过固定原Guardian筛选，再在通过池内对Score回归截距和ln总市值，按残差选100只等权；不含行业项，不施加最终组合权重中性约束。指数增强保持原版。',
           2:'收益及风险使用残差Top100：毛净值3.210127、扣费净值2.402463。前三项仅是中性化前原始模型Score的日频排序诊断，原模型未重训；不是残差RankIC。回撤按持有期末节点计算。',
           3:'残差Top100毛收益。按信号年归组、持有期复利；2026截至10月30日。回撤为期末节点回撤，年度收益列未年化；2025信号组末期结算到2026-01-15，不能当作2025自然年。',
           4:'残差Top100扣费收益。按信号年归组、持有期复利；2026截至10月30日。回撤为期末节点回撤，年度收益列未年化；2025信号组末期结算到2026-01-15，不能当作2025自然年。',
           7:'仅全A Top100行更新为仅市值残差选股结果，沪深300及中证1000的行保持底稿原值。Top100并非严格的组合权重中性。',
           8:'月度收益换成残差Top100，按信号月归组。原始Score及分能量IC继续使用中性化前冻结模型的日频诊断，数值不变；10月成熟标签仅至15日。'}
    for no in UPDATED_TABLES:
        frames[no].to_csv(paths[no],index=False,encoding='utf-8-sig')
        fig=plot.draw_table(frames[no],fontsize=9.2 if len(frames[no].columns)>6 else 10)
        for ext in ['png','pdf','svg']:fig.savefig(paths[no].with_suffix('.'+ext),dpi=250)
        plot.plt.close(fig)
    with pd.ExcelWriter(OUT/'实验表格汇总_截至20261030.xlsx',engine='openpyxl') as writer:
        for no in sorted(frames):frames[no].to_excel(writer,sheet_name=paths[no].stem[:31],index=False)
        full.to_excel(writer,sheet_name='精确_全期指标',index=False);annual.to_excel(writer,sheet_name='精确_信号年指标',index=False)
        read(OUT/'data/monthly_returns.csv').to_excel(writer,sheet_name='精确_信号月指标',index=False);p.to_excel(writer,sheet_name='全A_145期明细',index=False)
        from openpyxl.styles import Font,PatternFill,Alignment
        for sh in writer.book:
            sh.freeze_panes='B2'
            for c in sh[1]:c.fill=PatternFill('solid',fgColor='BF211A');c.font=Font(color='FFFFFF',bold=True)
            for column in sh.columns:sh.column_dimensions[column[0].column_letter].width=min(65,max(12,max(len(str(c.value or '')) for c in column)+3))
            for row in sh.iter_rows():
                for c in row:c.alignment=Alignment(vertical='top',wrap_text=True)
    return frames,notes

def update_figures():
    plot.META.update({int(k):v for k,v in json.loads((BASE/'图形样式与文字核对.json').read_text()).items()})
    notes={14:'Guardian后仅市值残差Top100：毛净值3.210127、扣费净值2.402463；Wind全A基准保持。毛、净、基准共三条线，原Word配色及图例保留。实际扣费公式为毛收益−0.003×单边换手率，含首期。',
           15:'仅市值残差Top100的毛、净累计超额：组合累计收益−Wind全A累计收益＝两者净值之差；起点为2021-01-04，差额单位为百分点。不是年度超额的累计和，也不是净值比。两条线及配色沿用原Word。',
           16:'仅市值残差Top100。按信号年归组，毛、净收益分别按252/该组持有交易间隔年化，再各自减去基准年化收益；两柱差为成本对年化收益的影响，不是费用简单相加。跨年持有期完整归入信号年；2026截至10月30日。',
           19:'仅全A Top100有摩擦曲线更新为残差选股结果；沪深300、中证1000的全部年度数值、颜色和标记保持。2021—2026，每条线6个点，直线连接，不平滑。',
           20:'下图月度毛、净超额换成残差Top100；上图Score及分能量IC保持原始模型中性化前的日频诊断。模型未重训，Score图例指原始得分。'}
    original_export=plot.export
    a=read(BASE/'data/annual_statistics.csv')
    old=a[a.kind.eq('net')&a.portfolio.isin(['all_a','hs300','zz1000'])].annualized_excess_pp.to_numpy()*100
    old_limits=(float(old.min()-.17*np.ptp(old)),float(old.max()+.17*np.ptp(old)))
    def export(fig,number,title,labels,colors,note,reference,panels):
        assert number in UPDATED_FIGURES,number
        if number==19:
            fig.axes[0].set_ylim(*old_limits)
            previous=read(BASE/'display_data/图19_年化折线源数据.csv')
            current=read(OUT/'display_data/图19_年化折线源数据.csv')
            for label in ['沪深300增强','中证1000增强']:
                values=previous[previous.series.eq(label)].value.to_numpy()
                current.loc[current.series.eq(label),'value']=values
                line=next(line for line in fig.axes[0].lines if line.get_label()==label)
                line.set_ydata(values*100)
            current.to_csv(OUT/'display_data/图19_年化折线源数据.csv',index=False,encoding='utf-8-sig')
        if number in [14,15,16]:
            footnotes={
                14:'仅市值中性化：Guardian通过池内 Score ~ 截距 + ln总市值；扣费 = 0.003 × 单边换手率。',
                15:'累计超额 = 自2021起组合累计收益 − Wind全A累计收益（百分点）；不是年度超额逐年相加。',
                16:'按信号年归组，跨年区间归入信号年；两柱之差为成本对年化收益的影响，2026截至10月30日。'}
            if number in [14,15]:fig.subplots_adjust(bottom=.16)
            else:fig.subplots_adjust(bottom=.20)
            fig.text(.068 if number in [14,15] else .08,.035,footnotes[number],fontsize=9,color='#666666')
        original_export(fig,number,title,labels,colors,notes[number],reference,panels)
    plot.export=export
    nav=read(OUT/'data/period_nav.csv');nav['date']=pd.to_datetime(nav.date)
    plot.daily_charts(nav.set_index('date'))
    plot.comparison_charts(read(OUT/'data/annual_statistics.csv'),read(OUT/'data/monthly_diagnostics.csv').set_index('month'),read(OUT/'data/daily_energy_diagnostics.csv'),read(OUT/'data/monthly_returns.csv'))
    assert set(plot.FIGS)==UPDATED_FIGURES
    (OUT/'图形样式与文字核对.json').write_text(json.dumps(plot.META,ensure_ascii=False,indent=2))
    pd.DataFrame(plot.AUDIT).to_csv(OUT/'display_data/平滑节点校验.csv',index=False)
    return notes

def text_of(node):return ''.join(node.xpath('.//w:t/text()',namespaces=NS))

def set_text(node,text):
    texts=node.findall('.//w:t',NS)
    if texts:
        texts[0].text=str(text)
        for t in texts[1:]:t.text=''
    else:
        p=node if node.tag=='{'+NS['w']+'}p' else node.find('w:p',NS)
        if p is None:p=ET.SubElement(node,'{'+NS['w']+'}p')
        r=ET.SubElement(p,'{'+NS['w']+'}r');t=ET.SubElement(r,'{'+NS['w']+'}t');t.text=str(text)

def update_word(frames,table_notes,figure_notes):
    with zipfile.ZipFile(SOURCE_DOC) as z:entries={i.filename:z.read(i.filename) for i in z.infolist()};infos=z.infolist()
    xml=ET.fromstring(entries['word/document.xml']);body=xml.find('w:body',NS);children=list(body)
    rel=ET.fromstring(entries['word/_rels/document.xml.rels']);rels={r.get('Id'):r.get('Target') for r in rel}
    changed_parts={'word/document.xml'};changed_blocks=[]
    for i,node in enumerate(children):
        text=text_of(node)
        if node.tag=='{'+NS['w']+'}p':
            for no in UPDATED_TABLES:
                if text.startswith(f'表{no} '):
                    tab=children[i+1];assert tab.tag=='{'+NS['w']+'}tbl'
                    df=frames[no];rows=[df.columns.tolist()]+df.astype(str).values.tolist();trs=tab.findall('w:tr',NS);assert len(rows)==len(trs)
                    for row,tr in zip(rows,trs):
                        cells=tr.findall('w:tc',NS);assert len(cells)==len(row)
                        for cell,value in zip(cells,row):
                            if text_of(cell)!=str(value):set_text(cell,value)
                    set_text(children[i+2],table_notes[no]);changed_blocks.extend([i+1,i+2])
            for no in UPDATED_FIGURES:
                if text.startswith(f'图{no} '):
                    picture=children[i+1];blip=picture.find('.//a:blip',NS);assert blip is not None
                    rid=blip.get('{'+NS['r']+'}embed');path=posixpath.normpath('word/'+rels[rid])
                    entries[path]=(OUT/plot.META[no]['png']).read_bytes();changed_parts.add(path)
                    set_text(children[i+2],figure_notes[no]);changed_blocks.append(i+2)
    replacements={
        '原版3.27持有期口径延长｜':'Top100仅市值残差选股｜截至2026年10月30日｜指数增强沿用原版',
        '本版延长原毛净值3.27对应的ext16_2101实验。':'本版仅将Top100替换为仅市值回归残差选股实验：145期毛净值3.210127、扣费净值2.402463。沪深300、中证1000及补充中证500保持所选底稿的结果。',
        '净值曲线以PCHIP保形插值连接全部真实持有期节点，原3.27锚点':'净值曲线以PCHIP连接全部真实持有期节点，平滑只用于展示。图19仍为2021—2026的直线折线，只更新Top100曲线。原版3.27是对照实验的历史终值，不再是本版Top100的锚点。',
        '收益按信号年/月归组，超额曲线恢复原版累计收益差。':'收益按信号年/月归组，超额曲线使用累计收益差。Score IC和能量系数沿用中性化前原始模型诊断；Top100的收益、风险与换手使用残差选股结果。',
        '本版明确采用原3.27实验的持有期复利口径。':'本版采用原3.27实验的持有期复利统计方法，但Top100的全部145期持仓和收益已替换为残差选股结果。每期先固定原Guardian通过池，在通过池内回归Score~截距+ln总市值，不含行业哑变量，再按残差选100只等权；模型和Guardian未重训。',
        '旧Word写20260731，实际原末期为7月21日信号':'底稿原Top100毛净值3.271233的历史结算日实际是2026-08-05。本版使用新的残差Top100结果，毛净值3.210127、扣费净值2.402463，估值截至2026-10-30。',
        '历史5处跨年度fold持有期重叠随原实验保留':'残差选股回测沿用原调仓日历，包括5处跨年度fold持有区间重叠。本版为相同统计框架下的新选股结果，不能与连续账户净值直接混比；期末节点回撤不代表逐日回撤。',
        '全A每期100只等权，换手按原方法':'全A残差Top100每期100只等权，换手率=1−相邻期持仓重合数/100；净收益=毛收益−0.003×单边换手率。仅市值残差在Guardian通过池内与ln市值线性正交，行业均值不受约束，最终Top100也不保证组合市值中性。指数增强的持仓、收益、费用及统计全部沿用底稿。',
        'IC与能量诊断采用同一冻结checkpoint和已校验日得分序列；':'IC与能量诊断保持同一冻结checkpoint的原始模型输出。表2前三项、表8和图20的Score IC均为中性化前原始Score的日频诊断，不是残差IC；因此原始Score RankIC仍为10.292771%，1399日，成熟信号截止2026-10-15。',
    }
    for i,node in enumerate(children):
        if node.tag!='{'+NS['w']+'}p':continue
        for prefix,new in replacements.items():
            if text_of(node).startswith(prefix):set_text(node,new);changed_blocks.append(i);break
    entries['word/document.xml']=ET.tostring(xml,xml_declaration=True,encoding='UTF-8',standalone=True)
    with zipfile.ZipFile(OUT/DOC_NAME,'w',zipfile.ZIP_DEFLATED) as z:
        for info in infos:z.writestr(info,entries[info.filename])
    (OUT/'source_reference/word_patch_manifest.json').write_text(json.dumps(dict(source=str(SOURCE_DOC),source_sha256=SHA(SOURCE_DOC),updated_parts=sorted(changed_parts),updated_body_blocks=sorted(set(changed_blocks)),updated_tables=sorted(UPDATED_TABLES),updated_figures=sorted(UPDATED_FIGURES)),ensure_ascii=False,indent=2))

def main():
    assert json.loads((EXP/'校验结果.json').read_text())['status']=='PASS'
    p=prepare_data();frames,table_notes=update_tables(p);figure_notes=update_figures();update_word(frames,table_notes,figure_notes)
    for name,parts in [('实验图表汇总_截至20261030.pdf',list(sorted((OUT/'tables').glob('*.pdf')))+list(sorted((OUT/'figures').glob('*.pdf')))),
                       ('更新曲线图_截至20261030.pdf',[next((OUT/'figures').glob(f'图{i:02d}_*.pdf')) for i in range(14,22)])]:
        writer=PdfWriter()
        for part in parts:writer.append(str(part))
        writer.write(OUT/name);writer.close()
    manifest=[]
    for no in range(1,10):manifest.append(dict(type='表',number=no,changed=no in UPDATED_TABLES,note=table_notes.get(no,'保持底稿原样')))
    for no in range(1,22):manifest.append(dict(type='图',number=no,changed=no in UPDATED_FIGURES,note=figure_notes.get(no,'保持底稿原样')))
    pd.DataFrame(manifest).to_csv(OUT/'图表更新清单.csv',index=False,encoding='utf-8-sig')
    (OUT/'00_阅读说明.txt').write_text('底稿：PRIME_原版3.27实验更新_截至20261030.docx（图表汇总版）。\n更新版：'+DOC_NAME+'。\n\n只替换Top100为仅市值回归残差选股结果。毛净值3.210127、扣费净值2.402463。\n表1/2/3/4及表7的Top100行、表8的Top100收益更新；图14/15/16、图19的Top100线、图20的月度收益更新。\n表5/6、图17/18与中证500补充结果保留原文件；图19两个指数域的数据、颜色、标记和坐标尺度保持。\n原始模型Score IC、分能量IC和能量系数不变，并明确注明为中性化前模型诊断。\n图19保持2021—2026直线折线，不平滑；其他曲线仅做保形插值。\n源Word保存在source_reference，原文件未覆盖。\n')
    summary=dict(cutoff='2026-10-30',experiment='Top100 Guardian-then-size-only residual ranking, original index enhancement preserved',gross_nav=float(p.gross_nav.iloc[-1]),net_nav=float(p.net_nav.iloc[-1]),updated_tables=sorted(UPDATED_TABLES),updated_figures=sorted(UPDATED_FIGURES),n_tables=9,n_figures=21,source_word=str(BASE/SOURCE_DOC.name))
    (OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    plot.plt.close('all');print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

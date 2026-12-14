"""Create a standalone three-way comparison without changing earlier documents."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.backends.backend_pdf import PdfPages
from docx import Document
from docx.shared import Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image
import plot_helpers as ph
from report_notes import make_notes
from plot_excess import add_excess_figure

OUT=Path(__file__).resolve().parents[1]
KEYS=['original','size_industry','size_only']
LABELS={'original':'未中性化','size_industry':'Guardian后市值＋行业中性化','size_only':'Guardian后仅市值中性化'}
SHORT={'original':'未中性化','size_industry':'市值＋行业','size_only':'仅市值'}
COLORS={'original':ph.BLUE,'size_industry':ph.GREEN,'size_only':ph.RED}
PCT=lambda x:f'{x*100:.2f}%'
NUM=lambda x:f'{x:.3f}'
DOCNAME='Top100_Guardian后仅市值中性化_对照实验_截至20261030.docx'

def main():
    p=pd.read_csv(OUT/'data/period_returns.csv');s=pd.read_csv(OUT/'data/performance_summary.csv').set_index(['strategy','kind'])
    annual=pd.read_csv(OUT/'data/annual_performance.csv');ex=pd.read_csv(OUT/'data/period_exposures.csv')
    avg=pd.read_csv(OUT/'data/average_cap_exposures.csv').set_index('strategy');reg=pd.read_csv(OUT/'data/regression_diagnostics.csv')
    buckets=pd.read_csv(OUT/'data/cap_bucket_weights.csv');ind=pd.read_csv(OUT/'data/industry_weights.csv')
    quint=pd.read_csv(OUT/'data/cap_quintile_diagnostics.csv');last=p.signal_date.max()
    latest=ex[ex.signal_date.eq(last)].set_index('strategy')
    ia=ex.groupby('strategy')[['industry_active_share','max_industry_deviation','safe_industry_active_share','safe_max_industry_deviation','n_industries']].mean()
    old=s.loc['size_industry','net'];new=s.loc['size_only','net'];orig=s.loc['original','net']
    qm=quint[quint.cap_quality_ok].groupby('quintile').mean(numeric_only=True)
    notes=make_notes(s,avg,latest,reg,ia,last)
    (OUT/'实验说明与结果解读.txt').write_text('\n\n'.join(notes)+'\n')
    cols=['指标']+[SHORT[k] for k in KEYS]
    rows=[]
    for label,kind,field,fmt in [('毛收益期末净值','gross','final_nav',lambda x:f'{x:.6f}'),('扣费期末净值','net','final_nav',lambda x:f'{x:.6f}'),
        ('扣费年化收益','net','annual_return',PCT),('扣费年化超额','net','annual_excess_pp',lambda x:f'{100*x:.2f} pp'),
        ('期末节点最大回撤','net','max_drawdown',PCT),('扣费年化波动','net','volatility',PCT),('信息比','net','information_ratio',NUM),('平均单边换手','net','average_turnover',PCT)]:
        rows.append([label]+[fmt(s.loc[(k,kind),field]) for k in KEYS])
    ph.table(1,'全期收益风险对照',pd.DataFrame(rows,columns=cols),'未中性化使用原始Score；市值＋行业和仅市值均在固定Guardian通过池内回归后选股。三组均100只等权，145期。')
    rows=[];aa=annual[annual.kind.eq('net')].set_index(['strategy','year'])
    for y in range(2021,2027):
        rows.append([str(y) if y<2026 else '2026截至10/30']+[PCT(aa.loc[(k,y),'cumulative_return']) for k in KEYS]+[f'{100*aa.loc[(k,y),"annual_excess_pp"]:.2f}' for k in KEYS])
    ph.table(2,'逐年扣费收益和年化超额',pd.DataFrame(rows,columns=['信号年','原版收益','市值行业收益','仅市值收益','原版超额pp','市值行业超额pp','仅市值超额pp']),
             '收益为各信号年持有期复利，未年化；后三列为年化超额，组合与Wind全A分别年化后相减。2026非完整年度。')
    specs=[('持仓市值中位数（亿元）','median_cap_yi',lambda x:f'{x:.2f}'),('持仓市值均值（亿元）','mean_cap_yi',lambda x:f'{x:.2f}'),
           ('平均ln市值标准分（全池）','mean_lncap_z',NUM),('平均ln市值标准分（通过池）','safe_mean_lncap_z',NUM),
           ('低于30亿元权重','lt30_weight',PCT),('低于50亿元权重','lt50_weight',PCT),('低于100亿元权重','lt100_weight',PCT),
           ('全池最小20%权重','bottom20_weight',PCT),('全池最小400只权重','bottom400_weight',PCT)]
    for n,title,frame,note in [(3,'全期市值暴露对照',avg,'143个有效截面的逐期指标等权平均，排除2026-06-23及2026-07-21。最小20%/400只是本实验股票池代理。'),
                               (4,'最新一期市值暴露对照',latest,f'最新信号日{last}的100只等权目标组合，市值按信号日计算。')]:
        rows=[[name]+[fmt(frame.loc[k,field]) for k in KEYS] for name,field,fmt in specs]
        ph.table(n,title,pd.DataFrame(rows,columns=cols),note)
    rows=[]
    for label,field,fmt in [('行业偏离总量（全池）','industry_active_share',PCT),('最大单行业偏离（全池）','max_industry_deviation',PCT),
                           ('行业偏离总量（通过池）','safe_industry_active_share',PCT),('最大单行业偏离（通过池）','safe_max_industry_deviation',PCT),('持有行业数','n_industries',lambda x:f'{x:.1f}')]:
        rows.append([label]+[fmt(ia.loc[k,field]) for k in KEYS])
    ph.table(5,'行业暴露对照',pd.DataFrame(rows,columns=cols),'145期均值。行业偏离总量=Σ|组合行业权重−参照行业权重|/2；参照分别为全合格股票池等权及Guardian通过池等权。')
    rows=[['市值＋行业：残差与ln市值相关均值',f'{reg.size_industry_safe_lncap_corr.mean():.6f}'],
          ['仅市值：残差与ln市值相关均值',f'{reg.guardian_residual_lncap_corr.mean():.2e}'],
          ['新增版最大|残差与ln市值相关|',f'{reg.residual_lncap_corr.abs().max():.2e}'],
          ['仅市值最大|行业残差均值|（未约束）',f'{reg.max_industry_residual_mean.max():.2e}'],
          ['新增版平均回归股票数',f'{reg.n_regression.mean():.1f}'],['新增版平均回归R²',PCT(reg.r_squared.mean())],
          ['与市值＋行业版平均重合数',f'{reg.size_industry_overlap.mean():.2f} / 100'],
          ['新增版扣费净值：原始市值字段',f'{new.final_nav:.6f}'],
          ['新增版扣费净值：两异常日敏感性',f'{s.loc[("size_sensitivity","net"),"final_nav"]:.6f}']]
    ph.table(6,'残差中性检验及敏感性',pd.DataFrame(rows,columns=['检验项目','结果']),'线性中性检验在Guardian通过池内执行。Top100最终持仓的市值和行业偏离见表3—5。')

    fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
    for key in KEYS:
        q=p[p.strategy.eq(key)];dates=['2021-01-04']+q.end_date.tolist();nav=np.r_[1,q.net_nav]
        ph.smooth(axs[0],dates,nav,LABELS[key],COLORS[key])
        draw=q.net_nav/q.net_nav.cummax()-1
        ph.smooth(axs[1],dates,np.r_[0,draw],LABELS[key],COLORS[key])
    q=p[p.strategy.eq('original')];ph.smooth(axs[0],['2021-01-04']+q.end_date.tolist(),np.r_[1,q.benchmark_nav],'万得全A',ph.GRAY)
    axs[0].set_ylabel('扣费净值（起点1）');axs[1].set_ylabel('期末节点回撤');axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:ph.style(ax);ax.legend(frameon=False,ncols=2,fontsize=9)
    ph.figure(1,'扣费净值与回撤',fig,'原3.27实验持有期复利口径，五处重叠区间沿用；回撤为期末节点口径。')

    fig,axs=plt.subplots(3,1,figsize=(12,10),sharex=True,layout='constrained')
    for key in KEYS:
        q=ex[ex.strategy.eq(key)]
        for ax,field in zip(axs,['median_cap_yi','lt50_weight','bottom20_weight']):ph.smooth(ax,q.signal_date,q[field].where(q.cap_quality_ok),LABELS[key],COLORS[key])
    axs[0].set_yscale('log');axs[0].set_ylabel('持仓市值中位数\n（亿元，对数坐标）')
    axs[1].set_ylabel('低于50亿元权重');axs[2].set_ylabel('全池最小20%权重')
    for ax in axs[1:]:ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:ph.style(ax)
    axs[0].legend(frameon=False,ncols=3,fontsize=9)
    ph.figure(2,'持仓市值偏向随时间变化',fig,'两处异常市值截面留空；同一全池参照与阈值用于三组，所有统计取真实节点。')

    fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained');x=np.arange(6)
    order=['<30亿','30–50亿','50–100亿','100–200亿','200–500亿','≥500亿']
    for ax,part,title in [(axs[0],buckets[buckets.cap_quality_ok],'143期平均'),(axs[1],buckets[buckets.signal_date.eq(last)],'最新信号 '+last)]:
        for offset,key in zip([-.27,-.09,.09],KEYS):
            q=part[part.strategy.eq(key)].groupby('bucket').portfolio_weight.mean().reindex(order)
            ax.bar(x+offset,q,.17,label=LABELS[key],color=COLORS[key])
        q=part[part.strategy.eq('original')].groupby('bucket').safe_equal_weight.mean().reindex(order)
        ax.bar(x+.27,q,.17,label='Guardian通过池等权',color=ph.GRAY)
        ax.set_xticks(x,order,rotation=20);ax.set_title(title);ax.yaxis.set_major_formatter(PercentFormatter(1));ph.style(ax)
    axs[0].set_ylabel('组合权重');axs[0].legend(frameon=False,fontsize=8)
    ph.figure(3,'总市值分档权重',fig,'绝对市值档位为左闭右开；通过池等权参照单独显示。')

    im=ind[ind.strategy.isin(KEYS)].groupby(['industry_id','industry_name','strategy']).portfolio_weight.mean().unstack('strategy').sort_index()
    ref=ind[ind.strategy.eq('original')].groupby(['industry_id','industry_name']).pool_equal_weight.mean().reindex(im.index)
    fig,ax=plt.subplots(figsize=(12,10),layout='constrained');y=np.arange(len(im))
    for offset,key in zip([-.27,-.09,.09],KEYS):ax.barh(y+offset,im[key],.17,label=LABELS[key],color=COLORS[key])
    ax.barh(y+.27,ref,.17,label='原合格股票池等权',color=ph.GRAY)
    ax.set_yticks(y,im.index.get_level_values('industry_name'));ax.invert_yaxis();ax.set_xlabel('145期平均目标权重');ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,ncols=2,fontsize=9,loc='lower right');ax.grid(axis='x',color='#e4e7eb');ax.set_axisbelow(True)
    ph.figure(4,'各行业平均持仓权重',fig,'显示样本内出现的全部行业；参照同日原合格股票池等权。三版均保持100只等权，未设置行业配额。')

    fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
    ph.smooth(axs[0],reg.signal_date,reg.raw_score_lncap_corr,'原始Score与ln市值相关',COLORS['original'])
    ph.smooth(axs[0],reg.signal_date,reg.guardian_residual_lncap_corr,LABELS['size_only'],COLORS['size_only'])
    for key in KEYS:
        q=ex[ex.strategy.eq(key)];ph.smooth(axs[1],q.signal_date,q.safe_industry_active_share,LABELS[key],COLORS[key])
    axs[0].set_ylabel('通过池得分与ln市值相关系数');axs[0].axhline(0,color=ph.GRAY,lw=.7,ls='--')
    axs[1].set_ylabel('Top100行业偏离总量\n（相对Guardian通过池）');axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:ph.style(ax);ax.legend(frameon=False,ncols=3,fontsize=9)
    ph.figure(5,'市值残差中性与行业偏离',fig,'上图对照通过池中原始Score及仅市值回归残差与ln市值的相关；下图是最终组合的行业偏离，仅市值版本没有行业约束。')

    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');x=np.arange(6)
    for offset,key in zip([-.25,0,.25],KEYS):
        vals=[aa.loc[(key,y),'cumulative_return'] for y in range(2021,2027)]
        bars=ax.bar(x+offset,vals,.24,label=LABELS[key],color=COLORS[key]);bars[-1].set_hatch('//')
        for j,v in enumerate(vals):ax.annotate(f'{100*v:.1f}%',(x[j]+offset,v),xytext=(0,4 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(x,['2021','2022','2023','2024','2025','2026\n截至10/30']);ax.set_ylabel('信号年度扣费区间收益');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,ncols=3,fontsize=9);ax.margins(y=.18);ph.style(ax)
    ph.figure(6,'逐年扣费收益对照',fig,'按信号年归组，跨年区间完整计入信号年。这里显示区间收益，不是年化收益；2026未满一年。')

    add_excess_figure(p,KEYS,LABELS,COLORS)

    with pd.ExcelWriter(OUT/'三组收益与市值行业对照.xlsx',engine='openpyxl') as writer:
        for no,(title,df,_,_,_) in ph.TABLES.items():df.to_excel(writer,sheet_name=f'表{no}_{title}'[:31],index=False)
        for filename,sheet in [('performance_summary','精确_全期收益'),('annual_performance','精确_年度收益'),('period_returns','精确_逐期收益'),
            ('average_cap_exposures','精确_平均市值'),('period_exposures','精确_逐期市值行业'),('industry_weights','精确_行业权重'),
            ('cap_bucket_weights','精确_市值档位'),('cap_quintile_diagnostics','精确_市值五分组'),('regression_diagnostics','回归检验'),
            ('latest_holdings','最新持仓明细'),('guardian_then_size_only_target_weights','新增版全部目标权重'),('cost_diagnostic','费用诊断')]:
            pd.read_csv(OUT/'data'/f'{filename}.csv',float_precision='round_trip').to_excel(writer,sheet_name=sheet,index=False)
        from openpyxl.styles import Font,PatternFill,Alignment
        for sh in writer.book:
            sh.freeze_panes='B2';sh.auto_filter.ref=sh.dimensions
            for c in sh[1]:c.fill=PatternFill('solid',fgColor=ph.HEADER);c.font=Font(color='FFFFFF',bold=True)
            for column in sh.columns:sh.column_dimensions[column[0].column_letter].width=min(48,max(14,max(len(str(c.value or '')) for c in column[:100])+2))
    doc=Document();sec=doc.sections[0];sec.left_margin=sec.right_margin=Cm(1.6);sec.top_margin=sec.bottom_margin=Cm(1.6)
    st=doc.styles['Normal'];st.font.name='Arial';st.font.size=Pt(9);st._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
    doc.add_heading('Top100：Guardian后仅市值中性化对照',0);doc.add_paragraph('ext16_2101｜截至2026年10月30日｜独立回归变量对照实验')
    for note in notes[:6]:doc.add_paragraph(note)
    for no,(title,df,_,stem,note) in ph.TABLES.items():
        doc.add_page_break();doc.add_heading(f'表{no} {title}',1);t=doc.add_table(rows=1,cols=len(df.columns));t.style='Table Grid'
        for c,v in zip(t.rows[0].cells,df.columns):c.text=str(v)
        for row in df.itertuples(index=False,name=None):
            for c,v in zip(t.add_row().cells,row):c.text=str(v)
        for ri,row in enumerate(t.rows):
            prop=row._tr.get_or_add_trPr();prop.append(OxmlElement('w:cantSplit'))
            if ri==0:prop.append(OxmlElement('w:tblHeader'))
            for c in row.cells:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),ph.HEADER if ri==0 else 'F1F1F1' if ri%2==0 else 'FFFFFF');c._tc.get_or_add_tcPr().append(shade)
                for par in c.paragraphs:
                    for run in par.runs:run.font.size=Pt(8);run.bold=ri==0;run.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '000000')
        doc.add_paragraph(note)
    for no,(title,_,stem,note) in ph.FIGS.items():
        doc.add_page_break();doc.add_heading(f'图{no} {title}',1);path=OUT/'figures'/f'{stem}.png'
        with Image.open(path) as im:w,h=im.size
        doc.add_picture(str(path),width=Cm(min(17.6,21*w/h)));doc.add_paragraph(note)
    doc.add_page_break();doc.add_heading('实验方法与限制',1)
    for note in notes[6:]:doc.add_paragraph(note)
    doc.save(OUT/DOCNAME)
    with PdfPages(OUT/'三组对照图表汇总.pdf') as pdf:
        for _,_,fig,_,_ in ph.TABLES.values():pdf.savefig(fig)
        for _,fig,_,_ in ph.FIGS.values():pdf.savefig(fig)
    pd.DataFrame(ph.AUDIT).to_csv(OUT/'data/绘图节点校验.csv',index=False)
    pd.DataFrame([dict(type='表',number=n,title=v[0],file='tables/'+v[3]+'.png',note=v[4]) for n,v in ph.TABLES.items()]+
                 [dict(type='图',number=n,title=v[0],file='figures/'+v[2]+'.png',note=v[3]) for n,v in ph.FIGS.items()]).to_csv(OUT/'图表清单.csv',index=False,encoding='utf-8-sig')
    (OUT/'00_阅读说明.txt').write_text('先阅读 '+DOCNAME+'。\n包含6张可编辑表、7张图，独立PNG/PDF/SVG、精确Excel、全部145期持仓和可复算输入。\n未中性化、Guardian后市值＋行业中性化、Guardian后仅市值中性化三组对照；收益截止2026-10-30。\n新增版在固定Guardian通过池内对原始Score仅做ln总市值OLS（含截距，无行业变量），残差Top100等权。\n收益与行业统计145期，市值统计143期（两异常截面剔除）。沿用原实验持有期复利和时点限制。\ncode/run_experiment.py复算，code/validate.py独立校验，code/build_report.py生成图表。\nsource_reference保留旧版冻结结果及哈希，data/input_crosssections.parquet含全部输入。\n本次为独立比较，未替换此前Word或定时任务。\n')
    print('Created 6 tables, 7 figures, Word, Excel and 13-page figure/table PDF.',flush=True)
    plt.close('all')

if __name__=='__main__':main()

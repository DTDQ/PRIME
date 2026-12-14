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

OUT=Path(__file__).resolve().parents[1]
KEYS=['original','neutral_before','neutral_after']
LABELS={'original':'原版 Top100','neutral_before':'先中性化后 Guardian','neutral_after':'先 Guardian 后中性化'}
SHORT={'original':'原版','neutral_before':'先中性化','neutral_after':'先 Guardian'}
COLORS={'original':ph.BLUE,'neutral_before':ph.RED,'neutral_after':ph.GREEN}
PCT=lambda x:f'{x*100:.2f}%'
NUM=lambda x:f'{x:.3f}'
DOCNAME='Top100_Guardian后中性化_三组对照_截至20261030.docx'

def main():
    p=pd.read_csv(OUT/'data/period_returns.csv');s=pd.read_csv(OUT/'data/performance_summary.csv').set_index(['strategy','kind'])
    annual=pd.read_csv(OUT/'data/annual_performance.csv');ex=pd.read_csv(OUT/'data/period_exposures.csv')
    avg=pd.read_csv(OUT/'data/average_cap_exposures.csv').set_index('strategy');reg=pd.read_csv(OUT/'data/regression_diagnostics.csv')
    buckets=pd.read_csv(OUT/'data/cap_bucket_weights.csv');ind=pd.read_csv(OUT/'data/industry_weights.csv')
    quint=pd.read_csv(OUT/'data/cap_quintile_diagnostics.csv');last=p.signal_date.max()
    latest=ex[ex.signal_date.eq(last)].set_index('strategy')
    ia=ex.groupby('strategy')[['industry_active_share','max_industry_deviation','safe_industry_active_share','safe_max_industry_deviation','n_industries']].mean()
    old=s.loc['neutral_before','net'];new=s.loc['neutral_after','net'];orig=s.loc['original','net']
    qm=quint[quint.cap_quality_ok].groupby('quintile').mean(numeric_only=True)
    notes=[
        '本次新增顺序为：原始Score → 固定原Guardian剔除 → 仅在通过股票中回归 → 按残差从高到低选100只 → 各1%等权。三组沿用同一原模型、风险概率与通过名单、145个调仓信号、个股收益及费用，截止2026-10-30。',
        f'先Guardian再中性化，相比上一版先中性化再Guardian：扣费净值{old.final_nav:.6f}→{new.final_nav:.6f}，年化收益{PCT(old.annual_return)}→{PCT(new.annual_return)}，年化下降{(old.annual_return-new.annual_return)*100:.2f}个百分点；期末节点最大回撤幅度{PCT(-old.max_drawdown)}→{PCT(-new.max_drawdown)}。它改善了这段样本内的回撤和暴露，但没有提高收益。',
        f'相比原版，新增实验年化收益低{(orig.annual_return-new.annual_return)*100:.2f}个百分点，最大节点回撤幅度低{(-orig.max_drawdown+new.max_drawdown)*100:.2f}个百分点。三者之间存在收益、风险和暴露的取舍，不能只根据回归中性化是否更严格来判定策略收益更好。',
        f'全期有效143个市值截面中，各期持仓市值中位数的平均值由上一版{avg.loc["neutral_before","median_cap_yi"]:.2f}亿元升至{avg.loc["neutral_after","median_cap_yi"]:.2f}亿元，低于50亿元的权重由{PCT(avg.loc["neutral_before","lt50_weight"])}降至{PCT(avg.loc["neutral_after","lt50_weight"])}，股票池最小20%的权重由{PCT(avg.loc["neutral_before","bottom20_weight"])}降至{PCT(avg.loc["neutral_after","bottom20_weight"])}。小市值偏向较上一版减弱，仍未消除。',
        f'145期行业偏离总量（相对原始合格股票池等权，行业权重差绝对值之和的一半）由上一版{PCT(ia.loc["neutral_before","industry_active_share"])}降至{PCT(ia.loc["neutral_after","industry_active_share"])}；平均持有行业数{ia.loc["neutral_before","n_industries"]:.1f}→{ia.loc["neutral_after","n_industries"]:.1f}。以Guardian通过池等权为参照，行业偏离同样从{PCT(ia.loc["neutral_before","safe_industry_active_share"])}降至{PCT(ia.loc["neutral_after","safe_industry_active_share"])}。',
        f'最新信号日{last}：上一版→新增版，持仓市值中位数{latest.loc["neutral_before","median_cap_yi"]:.2f}→{latest.loc["neutral_after","median_cap_yi"]:.2f}亿元，低于50亿元占比{PCT(latest.loc["neutral_before","lt50_weight"])}→{PCT(latest.loc["neutral_after","lt50_weight"])}，最小20%占比{PCT(latest.loc["neutral_before","bottom20_weight"])}→{PCT(latest.loc["neutral_after","bottom20_weight"])}。这是调仓目标组合，而非10月30日价格漂移后的实际权重。',
        '回归为 Score_i = α + β ln(总市值_i) + Σγ_k×行业哑变量_ik + ε_i。每个信号日分别拟合；OLS等权，含截距并省略一个行业哑变量以避免共线性。只为数值稳定对ln市值中心化/标准化，回归空间与直接使用ln市值相同；不缩尾、不加其他风格因子、不重训模型。原始Score进入Guardian，残差只用于之后的排序。',
        f'上一版残差在原完整股票池内中性，但经过Guardian后，残差与ln市值相关系数的跨期均值变为{reg.before_safe_lncap_corr.mean():.3f}。新增版在Guardian通过池内重新拟合，该相关的最大绝对值为{reg.residual_lncap_corr.abs().max():.2e}，行业残差均值最大绝对值为{reg.max_industry_residual_mean.max():.2e}。独立的行业内去均值回归已复核全部145期，说明顺序变更和残差计算实现正确。',
        f'为什么还偏小市值：OLS约束的是通过池内残差的线性相关与行业均值，不约束高分尾部的入选比例。全股票池最小20%的股票在Guardian通过池中本就平均占{PCT(qm.loc[1,"safe_weight"])}，新增Top100中的占比进一步达到{PCT(qm.loc[1,"neutral_after_weight"])}。筛选100只是非线性截取，各市值组的残差尾部及行业入选率不受OLS约束；不能把因子中性直接解释成组合权重中性。',
        f'两种中性化顺序每期平均重合{reg.before_after_overlap.mean():.2f}只股票。新增版平均单边换手率{PCT(new.average_turnover)}，上一版{PCT(old.average_turnover)}；顺序变化实际改变了持仓与交易成本。若目标是最终组合接近指定基准的市值和行业权重，还需在选股/配权环节明确约束，这次没有加入这些额外变更。',
        '行业沿用原项目中信行业标签的第一个有效标记；非银行金融父类优先于重叠的证券、保险等子类。回归与持仓分析使用当期总市值字段tot_share_cap（元）；图表换算成亿元。市值和行业比较主参照统一为原始合格股票池等权，另列Guardian通过池等权；两者均不是Wind全A指数真实成分权重。',
        '2026-06-23、2026-07-21的原市值字段存在已核对源数据库的股价/股本不一致。主实验保留原字段以隔离顺序效果；全期市值汇总剔除两期，共143期，图中留空。收益和行业统计保留145期。附加敏感性仅在这两天改用同日总股本×收盘价，重新回归选股和计算后续换手，不择优替换主结果。',
        f'新增版市值字段敏感性：扣费净值{new.final_nav:.6f}→{s.loc[("after_sensitivity","net"),"final_nav"]:.6f}，年化收益{PCT(new.annual_return)}→{PCT(s.loc[("after_sensitivity","net"),"annual_return"])}，不足以改变上述比较结论。',
        '保留原3.27版本的持有期收益复利口径，非连续逐日净值。历史五处跨折/跨年重叠区间继续保留；原139期毛净值3.271233实际最后结算日是2026-08-05。前139期使用冻结float32个股标签，追加六期按原结算日期使用复权VWAP，最后一期10月21日买入、10月30日复权收盘估值。原版精确汇总值保留；新增股票收益聚合使用float64。',
        '换手率=1−相邻两期持仓重合数/100，首期100%；扣费收益=毛收益−0.003×单边换手。年化用252/1446持有交易间隔，逐年按信号年归组，2026截至10月30日。年化超额是组合与Wind全A各自年化收益之差；回撤仅按持有期末节点，不是逐日最大回撤。',
        '本实验保留原始股票池的未来标签可用性、次日涨停检查及原始数据修订等时点限制，未重新审计全流程前视问题。因而这些数字用于同口径顺序对照，不等同于经完整时点审计的可交易收益。',
        '图线使用PCHIP连接全部真实节点，不改变节点或产生区间过冲；市值异常日期留空，不跨缺口平滑。所有收益、风险和暴露指标由原始未平滑数据计算。原版及上一版数据完全冻结，本次产物独立保存。'
    ]
    (OUT/'实验说明与结果解读.txt').write_text('\n\n'.join(notes)+'\n')
    cols=['指标']+[SHORT[k] for k in KEYS]
    rows=[]
    for label,kind,field,fmt in [('毛收益期末净值','gross','final_nav',lambda x:f'{x:.6f}'),('扣费期末净值','net','final_nav',lambda x:f'{x:.6f}'),
        ('扣费年化收益','net','annual_return',PCT),('扣费年化超额','net','annual_excess_pp',lambda x:f'{100*x:.2f} pp'),
        ('期末节点最大回撤','net','max_drawdown',PCT),('扣费年化波动','net','volatility',PCT),('信息比','net','information_ratio',NUM),('平均单边换手','net','average_turnover',PCT)]:
        rows.append([label]+[fmt(s.loc[(k,kind),field]) for k in KEYS])
    ph.table(1,'全期收益风险对照',pd.DataFrame(rows,columns=cols),'原版：Guardian后按原始得分选股；先中性化：全池回归后Guardian；先Guardian：通过池内回归。三组均Top100等权，145期。')
    rows=[];aa=annual[annual.kind.eq('net')].set_index(['strategy','year'])
    for y in range(2021,2027):
        rows.append([str(y) if y<2026 else '2026截至10/30']+[PCT(aa.loc[(k,y),'cumulative_return']) for k in KEYS]+[f'{100*aa.loc[(k,y),"annual_excess_pp"]:.2f}' for k in KEYS])
    ph.table(2,'逐年扣费收益和年化超额',pd.DataFrame(rows,columns=['信号年','原版收益','先中性化收益','先Guardian收益','原版超额pp','先中性化超额pp','先Guardian超额pp']),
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
    rows=[['通过池残差与ln市值相关均值：上一版',f'{reg.before_safe_lncap_corr.mean():.6f}'],
          ['通过池残差与ln市值相关均值：新增版',f'{reg.guardian_residual_lncap_corr.mean():.2e}'],
          ['新增版最大|残差与ln市值相关|',f'{reg.residual_lncap_corr.abs().max():.2e}'],
          ['新增版最大|行业残差均值|',f'{reg.max_industry_residual_mean.max():.2e}'],
          ['新增版平均回归股票数',f'{reg.n_regression.mean():.1f}'],['新增版平均回归R²',PCT(reg.r_squared.mean())],
          ['与上一版平均重合数',f'{reg.before_after_overlap.mean():.2f} / 100'],
          ['新增版扣费净值：原始市值字段',f'{new.final_nav:.6f}'],
          ['新增版扣费净值：两异常日敏感性',f'{s.loc[("after_sensitivity","net"),"final_nav"]:.6f}']]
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
    ph.smooth(axs[0],reg.signal_date,reg.before_safe_lncap_corr,LABELS['neutral_before'],COLORS['neutral_before'])
    ph.smooth(axs[0],reg.signal_date,reg.guardian_residual_lncap_corr,LABELS['neutral_after'],COLORS['neutral_after'])
    for key in KEYS:
        q=ex[ex.strategy.eq(key)];ph.smooth(axs[1],q.signal_date,q.safe_industry_active_share,LABELS[key],COLORS[key])
    axs[0].set_ylabel('通过池残差与ln市值相关系数');axs[0].axhline(0,color=ph.GRAY,lw=.7,ls='--')
    axs[1].set_ylabel('Top100行业偏离总量\n（相对Guardian通过池）');axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:ph.style(ax);ax.legend(frameon=False,ncols=3,fontsize=9)
    ph.figure(5,'回归中性与组合偏离',fig,'上图检验因子在通过池中的线性中性；下图检验最终Top100的行业权重偏离，两者不是同一约束。')

    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');x=np.arange(6)
    for offset,key in zip([-.25,0,.25],KEYS):
        vals=[aa.loc[(key,y),'cumulative_return'] for y in range(2021,2027)]
        bars=ax.bar(x+offset,vals,.24,label=LABELS[key],color=COLORS[key]);bars[-1].set_hatch('//')
        for j,v in enumerate(vals):ax.annotate(f'{100*v:.1f}%',(x[j]+offset,v),xytext=(0,4 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(x,['2021','2022','2023','2024','2025','2026\n截至10/30']);ax.set_ylabel('信号年度扣费区间收益');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,ncols=3,fontsize=9);ax.margins(y=.18);ph.style(ax)
    ph.figure(6,'逐年扣费收益对照',fig,'按信号年归组，跨年区间完整计入信号年。这里显示区间收益，不是年化收益；2026未满一年。')

    with pd.ExcelWriter(OUT/'三组收益与市值行业对照.xlsx',engine='openpyxl') as writer:
        for no,(title,df,_,_,_) in ph.TABLES.items():df.to_excel(writer,sheet_name=f'表{no}_{title}'[:31],index=False)
        for filename,sheet in [('performance_summary','精确_全期收益'),('annual_performance','精确_年度收益'),('period_returns','精确_逐期收益'),
            ('average_cap_exposures','精确_平均市值'),('period_exposures','精确_逐期市值行业'),('industry_weights','精确_行业权重'),
            ('cap_bucket_weights','精确_市值档位'),('cap_quintile_diagnostics','精确_市值五分组'),('regression_diagnostics','回归检验'),
            ('latest_holdings','最新持仓明细'),('guardian_then_neutral_target_weights','新增版全部目标权重')]:
            pd.read_csv(OUT/'data'/f'{filename}.csv',float_precision='round_trip').to_excel(writer,sheet_name=sheet,index=False)
        from openpyxl.styles import Font,PatternFill,Alignment
        for sh in writer.book:
            sh.freeze_panes='B2';sh.auto_filter.ref=sh.dimensions
            for c in sh[1]:c.fill=PatternFill('solid',fgColor=ph.HEADER);c.font=Font(color='FFFFFF',bold=True)
            for column in sh.columns:sh.column_dimensions[column[0].column_letter].width=min(48,max(14,max(len(str(c.value or '')) for c in column[:100])+2))
    doc=Document();sec=doc.sections[0];sec.left_margin=sec.right_margin=Cm(1.6);sec.top_margin=sec.bottom_margin=Cm(1.6)
    st=doc.styles['Normal'];st.font.name='Arial';st.font.size=Pt(9);st._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
    doc.add_heading('Top100：Guardian后中性化三组对照',0);doc.add_paragraph('ext16_2101｜截至2026年10月30日｜独立顺序对照实验')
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
    (OUT/'00_阅读说明.txt').write_text('先阅读 '+DOCNAME+'。\n包含6张可编辑表、6张图，独立PNG/PDF/SVG、精确Excel、全部145期持仓和可复算输入。\n原版、先中性化后Guardian、先Guardian后中性化三组对照；收益截止2026-10-30。\n新增版在固定Guardian通过池内对原始Score做ln总市值和行业OLS，残差Top100等权。\n收益与行业统计145期，市值统计143期（两异常截面剔除）。沿用原实验持有期复利和时点限制。\ncode/run_experiment.py复算，code/validate.py独立校验，code/build_report.py生成图表。\nsource_reference保留旧版冻结结果及哈希，data/input_crosssections.parquet含全部输入。\n本次为独立比较，未替换此前Word或定时任务。\n')
    print('Created 6 tables, 6 figures, Word, Excel and 12-page figure/table PDF.',flush=True)
    plt.close('all')

if __name__=='__main__':main()

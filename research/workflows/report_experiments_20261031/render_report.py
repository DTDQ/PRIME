"""Render the numbered report tables, charts, workbook and a Word appendix."""
from pathlib import Path
import json, textwrap, shutil, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
from docx import Document
from docx.shared import Inches,Pt,Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
plt.rcParams.update({'font.family':FontProperties(fname=FONT).get_name(),'axes.unicode_minus':False,
                     'font.size':10,'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.facecolor':'white','axes.labelcolor':'#344455','text.color':'#21374b',
                     'axes.edgecolor':'#b5c0c7','pdf.fonttype':42,'svg.fonttype':'none'})
TEAL='#087f8c';GOLD='#d7a43b';BLUE='#2878b5';GRAY='#8996a1';RED='#bb5a63'
TABLES={};FIGURES={};PAGES=[];PAGEMAP={};MANIFEST=[]

def pct(v,n=2):return f'{v*100:.{n}f}%'
def pp(v):return f'{v*100:+.2f}'
def yr(y):return str(y) if y!=2026 else '2026截至10/30'
def wrap(x,width):return '\n'.join(textwrap.wrap(str(x),width=width,break_long_words=True,replace_whitespace=False))

def savefig(fig,name,title,note,category='figures',number=None):
    fig.suptitle(title,x=.065,y=.98,ha='left',fontsize=16,fontweight='bold')
    fig.text(.065,.018,note,va='bottom',fontsize=8.4,color='#556573')
    fig.subplots_adjust(top=.86,bottom=.18,left=.075,right=.95,hspace=.3)
    dest=OUT/category;dest.mkdir(exist_ok=True,parents=True)
    for ext in ['png','pdf','svg']:fig.savefig(dest/f'{name}.{ext}',dpi=220,facecolor='white')
    PAGES.append(fig)
    PAGEMAP[(category,number)]=fig
    if category=='figures':FIGURES[number]=(title,dest/f'{name}.png',note)
    MANIFEST.append(dict(type='图' if category=='figures' else '表',number=number,title=title,png=str((dest/f'{name}.png').relative_to(OUT)),status='重新计算并生成',note=note))

def table(number,title,df,note,widths=None):
    name=f'表{number:02d}_{title}'
    df.to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
    TABLES[number]=(title,df,note)
    width=14 if len(df.columns)>6 else 12.6
    h=max(4.0,1.6+.49*(len(df)+1))
    if number==1:h=8.0
    fig,ax=plt.subplots(figsize=(width,h));ax.axis('off')
    data=df.astype(str).values.tolist()
    if number==1:data=[[wrap(row[0],12),wrap(row[1],55)] for row in data]
    tab=ax.table(cellText=data,colLabels=[wrap(c,12) for c in df.columns],cellLoc='center',colLoc='center',loc='center',colWidths=widths)
    tab.auto_set_font_size(False);tab.set_fontsize(10.5 if len(df.columns)<8 else 9.3)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('white');cell.set_linewidth(1.2)
        cell.set_height((.95/(len(df)+1)) if number!=1 else (.12 if r>0 else .07))
        if r==0:cell.set_facecolor('#1f4963');cell.set_text_props(color='white',weight='bold')
        else:
            cell.set_facecolor('#eef3f5' if r%2 else '#fafbfc')
            if c==0:cell.set_text_props(weight='bold')
            if number==1 and c==1:cell.set_text_props(ha='left',fontsize=9.4)
    savefig(fig,name,f'表{number}  {title}',note,'tables',number)

def style(ax,ylabel=None,percent=False):
    ax.grid(axis='y',color='#dde4e8',lw=.6);ax.set_axisbelow(True)
    if ylabel:ax.set_ylabel(ylabel)
    if percent:ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
def dateaxis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
def end_label(ax,x,y,fmt,color):
    ax.annotate(fmt,(x[-1],float(y.iloc[-1])),xytext=(7,0),textcoords='offset points',fontsize=10,color=color,va='center')

def main():
    annual=pd.read_csv(OUT/'data/annual_statistics.csv');full=pd.read_csv(OUT/'data/full_sample_statistics.csv')
    nav=pd.read_csv(OUT/'data/daily_nav.csv',parse_dates=['date']).set_index('date')
    events=pd.read_csv(OUT/'data/rebalance_costs.csv')
    monthly=pd.read_csv(OUT/'data/monthly_returns.csv')
    diag=pd.read_csv(OUT/'data/daily_energy_diagnostics.csv');diag['month']=diag.date.str[:7]
    icstats=json.loads((OUT/'data/ic_summary.json').read_text())
    fs=lambda k,t:full[(full.portfolio==k)&(full.kind==t)].iloc[0]
    ann=lambda k,t:annual[(annual.portfolio==k)&(annual.kind==t)].sort_values('year')
    standard='净值截至2026-10-30；2026为年初至今。年度超额＝组合年度收益－基准年度收益（百分点）。'
    cost='成本沿用0.30%×单边换手率；初次建仓按100%换手计费。每日收盘估值，信号次日复权VWAP调仓。'
    icnote=f'RankIC为逐日截面Spearman均值，10日远期标签截至{icstats["last_date"]}；ICIR不年化。'
    setup=[['回测范围','2021-01-04至2026-10-30；净值基点2020-12-31。2026-10-31非交易日。'],
           ['模型与重训','年度扩展窗训练，最近12个月验证，训练/验证之间留10日隔离。2026沿用fold6，不重训。'],
           ['模型实现','103个特征；三编码器均使用全部特征，采用MLP能量聚合（ic+free），与论文线性势能式不同。'],
           ['全A组合','原Guardian筛选后Top100等权，沿用145期持仓；基准881001.WI万得全A价格指数。'],
           ['打分与交易','原则上每10个交易日更新，跨年度fold重新起算。次日VWAP执行，新信号替换旧仓，避免重叠。'],
           ['交易成本','0.003×单边换手率（0.5×权重变化绝对值之和）；初次建仓换手固定为1。'],
           ['指数代理组合','按Barra size分层：沪深300第1–300，中证1000第801–1800。剔除得分末20%，流通A股市值加权。'],
           ['比较边界','指数代理ex20不含Guardian或约束优化，也非真实指数成分回测。保留原历史筛选，不声称消除前视偏差。']]
    table(1,'实验设置与比较对象',pd.DataFrame(setup,columns=['项目','本次计算口径']),
          '独立延长既有实验；不改变生产调度。历史模型的次日可交易筛选、宏观发布时间/修订等限制仍保留。',[.17,.83])
    g,n=fs('all_a','gross'),fs('all_a','net')
    turnover=float(events.loc[events.portfolio=='all_a','one_way_turnover'].mean())
    rows=[['RankIC',pct(icstats['rank_ic_mean']),pct(icstats['rank_ic_mean'])],
          ['ICIR',f'{icstats["icir"]:.3f}',f'{icstats["icir"]:.3f}'],
          ['IC胜率',pct(icstats['ic_win_rate'],1),pct(icstats['ic_win_rate'],1)],
          ['年化超额（百分点）',pp(g.annual_excess_pp),pp(n.annual_excess_pp)],
          ['年化收益',pct(g.annual_return),pct(n.annual_return)],
          ['最大回撤',pct(g.mdd),pct(n.mdd)],
          ['每次平均单边换手率',pct(turnover,1),pct(turnover,1)],
          ['累计收益',pct(g.cumulative_return),pct(n.cumulative_return)],
          ['累计相对超额（净值比）',pct(g.cumulative_relative),pct(n.cumulative_relative)]]
    table(2,'全A无摩擦与有摩擦组合的核心指标',pd.DataFrame(rows,columns=['指标','无摩擦（毛）','有摩擦（净）']),icnote+'\n全样本年化按252个交易日；年化超额为组合CAGR减基准CAGR。',[.5,.25,.25])
    for number,kind,label in [(3,'gross','无摩擦'),(4,'net','有摩擦')]:
        a=ann('all_a',kind)
        d=pd.DataFrame({'年份':[yr(y) for y in a.year],'区间超额(pp)':[pp(x) for x in a.excess_pp],
                        '最大回撤':[pct(x) for x in a.mdd],'信息比':[f'{x:.2f}' for x in a.information_ratio],
                        '区间收益':[pct(x) for x in a.portfolio_return],'年化波动':[pct(x) for x in a.volatility]})
        table(number,f'全A{label}组合的年度超额与回撤',d,standard+'\n最大回撤基于年初基点及全年每日净值；波动、信息比使用日收益年化。')
    for number,key,label in [(5,'hs300','沪深300'),(6,'zz1000','中证1000')]:
        a=ann(key,'net');f=fs(key,'net')
        rows=[[yr(r.year),pct(r.portfolio_return),pct(r.benchmark_return),pp(r.excess_pp),pct(r.relative_mdd)] for r in a.itertuples()]
        rows.append(['全期年化',pct(f.annual_return),pct(f.benchmark_annual_return),pp(f.annual_excess_pp),pct(f.relative_mdd)])
        table(number,f'{label}指数代理增强年度统计',pd.DataFrame(rows,columns=['年份','组合净收益','基准收益','超额(pp)','相对回撤']),
              standard+'\nex20市值代理；相对回撤取组合净值/基准净值的回撤。“全期年化”行回撤仍为全样本实际回撤。')
    rows=[]
    for k,label,method,benchmark in [('all_a','全A Top100','Guardian后100只等权','万得全A'),('hs300','沪深300代理','剔除末20%后市值加权','沪深300'),('zz1000','中证1000代理','剔除末20%后市值加权','中证1000')]:
        f=fs(k,'net');rows.append([label,benchmark,pp(f.annual_excess_pp),pct(f.mdd),pct(f.relative_mdd)])
    table(7,'不同投资域的比较口径与更新结果',pd.DataFrame(rows,columns=['投资域','比较基准','年化净超额(pp)','组合最大回撤','相对最大回撤']),
          '统一为2021年初至2026-10-30的连续账户、扣费结果。全A为Guardian后等权Top100；两指数为市值代理ex20。')
    d26=diag[diag.date.str.startswith('2026')]
    grouped=d26.groupby('month')
    mon=grouped[['ic_score','ic_bull','ic_bear','ic_fric','alpha','beta','gamma']].mean()
    mon['ic_days']=grouped.ic_score.count();mon['coefficient_days']=grouped.alpha.count();mon['gamma_sd']=grouped.gamma.std()
    mr=monthly[(monthly.portfolio=='all_a')&(monthly.kind=='net')].set_index('month')
    mg=monthly[(monthly.portfolio=='all_a')&(monthly.kind=='gross')].set_index('month')
    mon=mon.join(mr[['portfolio_return','benchmark_return','excess_pp']]);mon.to_csv(OUT/'data/monthly_diagnostics.csv')
    d=pd.DataFrame({'月份':mon.index,'IC天数':mon.ic_days,'Score IC':[pct(v) for v in mon.ic_score],
                    '−Bull IC':[pct(v) for v in mon.ic_bull],'−Bear IC':[pct(v) for v in mon.ic_bear],
                    '−Fric IC':[pct(v) for v in mon.ic_fric],'净月度超额(pp)':[pp(v) for v in mon.excess_pp]})
    table(8,'2026年月度Score及分能量RankIC与超额',d,
          f'10月RankIC仅含截至{icstats["last_date"]}且10日标签已到期的信号；净月度超额按月末连续账户计算至10月30日。\n三个能量统一取负号做单变量IC诊断；不等同于MLP实际边际贡献，IC在Guardian筛选之前计算。')
    baseline=diag[diag.date.str.startswith('2025')][['alpha','beta','gamma']].mean()
    rows=[['2025均值',str(int((diag.date.str.startswith('2025')).sum())),f'{baseline.alpha:.4f}',f'{baseline.beta:.4f}',f'{baseline.gamma:.4f}',f'{baseline.gamma*.5:.4f}','—']]
    for m,r in mon.iterrows():rows.append([m,str(int(r.coefficient_days)),f'{r.alpha:.4f}',f'{r.beta:.4f}',f'{r.gamma:.4f}',f'{r.gamma*.5:.4f}',f'{r.gamma_sd:.4f}'])
    table(9,'宏观网络能量系数的月度变化',pd.DataFrame(rows,columns=['月份','系数天数','α(Bull)','β(Bear)','γ(Friction)','λγ(λ=0.5)','γ月内标准差']),
          '每天一组宏观系数，逐月求均值；2025采用fold5，2026采用fold6，因此跨年差异同时包含模型更换影响。\n本实现使用MLP聚合；系数大小不能直接解释为收益贡献或排序影响。宏观输入保留原发布/修订限制。')

    # Source data for every numbered chart is independent of the rendering code.
    nav.reset_index().to_csv(OUT/'data/图14_15_17_18_净值曲线源数据.csv',index=False,encoding='utf-8-sig')
    annual.to_csv(OUT/'data/图16_19_年度源数据.csv',index=False,encoding='utf-8-sig')
    mon.to_csv(OUT/'data/图20_21_月度源数据.csv',encoding='utf-8-sig')
    dates=nav.index
    fig,ax=plt.subplots(figsize=(12,5.4))
    for col,lab,c in [('all_a_gross_nav','Top100 毛净值',TEAL),('all_a_net_nav','Top100 扣费净值',GOLD),('all_a_benchmark_nav','万得全A价格指数',GRAY)]:
        ax.plot(dates,nav[col],label=lab,color=c,lw=1.8);end_label(ax,dates,nav[col],f'{nav[col].iloc[-1]:.3f}',c)
    style(ax,'净值（初始=1）');dateaxis(ax);ax.legend(loc='upper left',ncols=3,frameon=False,fontsize=9)
    savefig(fig,'图14_全A组合净值与基准','图14  全A Top100组合的毛、净值与基准',cost+'\n数据：既有145期目标持仓与本地每日行情；终值截至2026-10-30。',number=14)
    fig,ax=plt.subplots(figsize=(12,5.2))
    for kind,lab,c in [('gross','无摩擦',TEAL),('net','有摩擦',GOLD)]:
        y=nav[f'all_a_{kind}_nav']/nav.all_a_benchmark_nav-1;ax.plot(dates,y,color=c,label=lab,lw=1.8);end_label(ax,dates,y,pct(y.iloc[-1]),c)
    style(ax,'累计相对超额',True);dateaxis(ax);ax.axhline(0,color=GRAY,lw=.8);ax.legend(frameon=False)
    savefig(fig,'图15_全A毛净累计超额','图15  全A Top100组合的毛、净累计超额',
            '累计相对超额＝组合净值÷万得全A净值−1；与年度“收益差”超额属于不同口径。\n2020-12-31为净值基点；数据截至2026-10-30。',number=15)
    ag,an=ann('all_a','gross'),ann('all_a','net');x=np.arange(6)
    fig,ax=plt.subplots(figsize=(12,5.2))
    ax.bar(x-.19,ag.excess_pp*100,.38,color=TEAL,label='无摩擦超额');ax.bar(x+.19,an.excess_pp*100,.38,color=GOLD,label='有摩擦超额')
    for i,(a,b) in enumerate(zip(ag.excess_pp,an.excess_pp)):
        ax.text(i,max(a,b)*100+1,f'成本影响\n{(a-b)*100:.2f}pp',ha='center',fontsize=9)
    ax.set_xticks(x,[yr(y).replace('截至','\n至') for y in ag.year]);style(ax,'年度/区间超额（百分点）');ax.axhline(0,color=GRAY,lw=.8);ax.legend(frameon=False,ncols=2)
    savefig(fig,'图16_全A年度超额与成本影响','图16  全A组合分年度超额与成本影响',standard+'\n图中显示实际区间收益差，未将2026年初至今收益外推为全年。',number=16)
    for number,key,label in [(17,'hs300','沪深300'),(18,'zz1000','中证1000')]:
        fig,axs=plt.subplots(2,1,figsize=(12,7.7),sharex=True,gridspec_kw={'height_ratios':[1.15,1]})
        for typ,lab,c in [('gross','ex20 毛净值',TEAL),('net','ex20 扣费净值',GOLD),('benchmark',f'{label}价格指数',GRAY)]:
            y=nav[f'{key}_{typ}_nav'];axs[0].plot(dates,y,color=c,label=lab,lw=1.6)
        axs[0].legend(frameon=False,ncols=3,fontsize=9);style(axs[0],'净值（初始=1）')
        for typ,lab,c in [('gross','毛相对超额',TEAL),('net','净相对超额',GOLD)]:
            y=nav[f'{key}_{typ}_nav']/nav[f'{key}_benchmark_nav']-1
            axs[1].plot(dates,y,color=c,label=lab,lw=1.7);end_label(axs[1],dates,y,pct(y.iloc[-1]),c)
        style(axs[1],'累计相对超额',True);dateaxis(axs[1]);axs[1].axhline(0,color=GRAY,lw=.7);axs[1].legend(frameon=False,ncols=2,fontsize=9)
        savefig(fig,f'图{number}_{label}净值及超额',f'图{number}  {label}市值代理ex20：净值、基准与累计超额',
                '指数域按Barra size排名代理；剔除得分末20%后按流通A股市值加权；未使用约束优化。\n下图累计相对超额＝组合净值÷基准净值−1。统一日期与连续账户；截至2026-10-30。',number=number)
    fig,ax=plt.subplots(figsize=(12,5.6))
    for j,(key,lab,c) in enumerate([('all_a','全A Top100',TEAL),('hs300','沪深300代理ex20',GOLD),('zz1000','中证1000代理ex20',BLUE)]):
        a=ann(key,'net');v=a.excess_pp.to_numpy()*100;ax.bar(x+(j-1)*.25,v,.25,color=c,label=lab)
        for i,y in enumerate(v):ax.annotate(f'{y:+.1f}',(x[i]+(j-1)*.25,y),xytext=(0,4 if y>=0 else -11),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(x,[yr(y).replace('截至','\n至') for y in ag.year]);style(ax,'净超额（百分点）');ax.axhline(0,color=GRAY,lw=.8);ax.legend(frameon=False,ncols=3,fontsize=9)
    savefig(fig,'图19_三个投资域年度超额','图19  三个投资域在2021—2026年的年度净超额',standard+'\n三类组合均扣除同口径成本；全A和指数代理股票池及权重规则不同。',number=19)
    fig,axs=plt.subplots(2,1,figsize=(12,7.8),sharex=True)
    xm=np.arange(len(mon));labs=[str(int(m[-2:]))+'月' for m in mon.index]
    for col,lab,c,ls in [('ic_score','Score',TEAL,'-'),('ic_bull','−Bull',GOLD,'--'),('ic_bear','−Bear',BLUE,'--'),('ic_fric','−Friction',RED,'--')]:
        axs[0].plot(xm,mon[col]*100,marker='o',ms=4,label=lab,color=c,ls=ls,lw=1.7)
    axs[0].legend(frameon=False,ncols=4,fontsize=9);style(axs[0],'月均RankIC（%）');axs[0].axhline(0,color=GRAY,lw=.7)
    axs[1].bar(xm-.18,mg.loc[mon.index,'excess_pp']*100,.36,color=TEAL,label='毛月度超额')
    axs[1].bar(xm+.18,mon.excess_pp*100,.36,color=GOLD,label='净月度超额')
    axs[1].set_xticks(xm,labs);style(axs[1],'自然月超额（百分点）');axs[1].axhline(0,color=GRAY,lw=.7);axs[1].legend(frameon=False,ncols=2,fontsize=9)
    savefig(fig,'图20_月度排序表现与超额','图20  2026年排序表现与月度超额的时序对照',
            f'10月IC仅统计至{icstats["last_date"]}的成熟10日标签；月度组合净值使用至10月30日行情。\nIC按信号月归组，组合收益按自然月估值，二者用于时序对照，不是一一对应的收益归因。',number=20)
    fig,ax=plt.subplots(figsize=(12,5.4))
    ax.plot(xm,mon.gamma,marker='o',color=TEAL,lw=2,label='2026月均γ（fold6）')
    ax.fill_between(xm,mon.gamma-mon.gamma_sd,mon.gamma+mon.gamma_sd,color=TEAL,alpha=.12,label='月内±1个标准差')
    ax.axhline(baseline.gamma,color=GOLD,ls='--',lw=1.8,label=f'2025均值（fold5）：{baseline.gamma:.4f}')
    for i,v in enumerate(mon.gamma):ax.annotate(f'{v:.4f}',(i,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(xm,labs);style(ax,'摩擦系数 γ');ax.legend(frameon=False,fontsize=9,loc='best')
    savefig(fig,'图21_月度摩擦系数与2025均值','图21  2026年月度摩擦系数与2025年均值比较',
            '2025与2026使用不同年度检查点；跨年差异包含模型更换影响。λ=0.5，实际送入聚合器的摩擦分量为λγE_fric。\n权重本身不等同于收益贡献；系数截至2026-10-30，宏观原序列与缺失值处理沿用已保存版本。',number=21)

    # Figure 13 must no longer imply that the updated ex20 tables used a constrained optimizer.
    fig,ax=plt.subplots(figsize=(12,4.4));ax.set_axis_off()
    boxes=['当日可用股票\n读取原模型得分','Barra size分层\n1–300 / 801–1800','域内剔除\n得分末20%','流通A股市值\n归一化权重','次日VWAP成交\n每日连续估值']
    for i,label in enumerate(boxes):
        x0=.02+i*.196
        ax.text(x0+.08,.6,label,ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.7',fc='#e8f2f4' if i%2==0 else '#faf1dc',ec='#aec4cd'))
        if i<4:ax.annotate('',xy=(x0+.192,.6),xytext=(x0+.169,.6),arrowprops=dict(arrowstyle='->',color=GRAY,lw=1.5))
    savefig(fig,'图13_ex20指数代理组合构建流程','图13  本次指数代理ex20组合的构建流程',
            '为匹配表5、表6实际实验，替换原“约束优化目标与约束”示意。原优化示意保存在source_reference/image16.png。\n本实验没有风格/行业/个股偏离约束，也未使用真实指数成分；同口径补充中证500代理域第301–800名。',number=13)

    # Static paper diagrams and descriptive feature tables: retain rather than invent new experiments.
    inv=json.loads((OUT/'source_reference/document_inventory.json').read_text())
    static=[(1,34,'原论文2014—2024模型效果对比'),(2,38,'能量模型物理与金融类比'),(3,52,'PRIME框架'),(4,62,'能量编码器'),(5,72,'宏观感知网络'),(6,80,'Loss函数'),(7,89,'风险门禁流程'),(8,96,'Bull原文特征表'),(9,98,'Bear原文特征表'),(10,101,'Friction原文特征表'),(11,103,'宏观网络原文特征表'),(12,118,'市场与势博弈示意')]
    staticdir=OUT/'figures/static_reference';staticdir.mkdir(exist_ok=True)
    from PIL import Image
    for num,bi,title in static:
        item=next(x for x in inv if x['body_index']==bi);dest=staticdir/f'图{num:02d}_{title}.png'
        if item['images']:
            src=OUT/'source_reference'/Path(item['images'][0]).name;shutil.copyfile(src,dest)
            im=Image.open(src).convert('RGB');im.save(dest.with_suffix('.pdf'),'PDF',resolution=150)
        else:
            rows=item['rows'][2:-1];header=item['rows'][1]
            sf,sa=plt.subplots(figsize=(12,max(5,.75*len(rows)+1.8)));sa.axis('off')
            tt=sa.table(cellText=[[r[0],wrap(r[1],72)] for r in rows],colLabels=header,cellLoc='left',colWidths=[.2,.8],loc='center')
            tt.auto_set_font_size(False);tt.set_fontsize(8.5)
            for (r,c),cell in tt.get_celld().items():
                cell.set_height(.9/(len(rows)+1));cell.set_edgecolor('white');cell.set_facecolor('#eef3f5' if r else '#d0e1e7')
            sf.suptitle(f'图{num}  {title}（静态参考，按原文保留）',fontsize=14)
            sf.text(.08,.04,'原文示意，不是本次实际特征互斥分组。当前检查点三编码器均读取103个特征。' if num!=11 else '原文宏观名称为示意；中国利率使用国债期货代理，美国CPI沿用原脚本口径，详见说明。',fontsize=8)
            sf.savefig(dest,dpi=200);sf.savefig(dest.with_suffix('.pdf'));plt.close(sf)
            pd.DataFrame(rows,columns=header).to_csv(dest.with_suffix('.csv'),index=False,encoding='utf-8-sig')
        MANIFEST.append(dict(type='图',number=num,title=title,png=str(dest.relative_to(OUT)),status='静态原文保留（不涉及截止日更新）',note='图1为外部原论文结果，未擅自延长；图8–11为原文描述，仅作参考。'))

    # CSI500 is part of the user's earlier request; keep it as an explicitly separate supplement.
    bonus=OUT/'bonus';bonus.mkdir(exist_ok=True)
    a=ann('zz500','net');a.to_csv(bonus/'中证500_逐年统计.csv',index=False,encoding='utf-8-sig')
    nav[[c for c in nav.columns if c.startswith('zz500_')]].to_csv(bonus/'中证500_日净值.csv',encoding='utf-8-sig')
    bf,bax=plt.subplots(2,1,figsize=(12,7.5),sharex=True)
    for typ,lab,c in [('gross','代理ex20毛净值',TEAL),('net','代理ex20净值',GOLD),('benchmark','中证500价格指数',GRAY)]:
        bax[0].plot(dates,nav[f'zz500_{typ}_nav'],label=lab,color=c,lw=1.7)
    for typ,lab,c in [('gross','毛相对超额',TEAL),('net','净相对超额',GOLD)]:
        y=nav[f'zz500_{typ}_nav']/nav.zz500_benchmark_nav-1;bax[1].plot(dates,y,label=lab,color=c,lw=1.7)
    for ax in bax:ax.legend(frameon=False,ncols=3,fontsize=9);style(ax)
    bax[0].set_ylabel('净值');bax[1].set_ylabel('累计相对超额');bax[1].yaxis.set_major_formatter(PercentFormatter(1));dateaxis(bax[1])
    bf.suptitle('补充：中证500市值代理ex20净值与累计超额',x=.075,ha='left',fontsize=15,fontweight='bold')
    bf.text(.075,.03,'Barra size第301–800名，剔除得分末20%，流通A股市值加权；截至2026-10-30。累计相对超额=净值比−1。',fontsize=8.5)
    bf.subplots_adjust(bottom=.13,top=.9,left=.075,right=.95)
    for ext in ['png','pdf','svg']:bf.savefig(bonus/f'中证500_净值与超额.{ext}',dpi=220)
    plt.close(bf)

    old_values={'RankIC':.1147,'ICIR':.795,'IC胜率':.761,'毛年化收益':.2397,'净年化收益':.1816,
                '毛年化超额':.2090,'净年化超额':.1509,'毛最大回撤':-.2129,'净最大回撤':-.2354,'平均换手':.639}
    new_values={'RankIC':icstats['rank_ic_mean'],'ICIR':icstats['icir'],'IC胜率':icstats['ic_win_rate'],
                '毛年化收益':g.annual_return,'净年化收益':n.annual_return,'毛年化超额':g.annual_excess_pp,'净年化超额':n.annual_excess_pp,
                '毛最大回撤':g.mdd,'净最大回撤':n.mdd,'平均换手':turnover}
    pd.DataFrame([dict(指标=k,原文值=v,更新值=new_values[k],说明='数值为小数；更新同时包含日期延长和口径核正，不可把全部差异归因于8—10月') for k,v in old_values.items()]).to_csv(OUT/'data/原文核心指标与更新对照.csv',index=False,encoding='utf-8-sig')

    with pd.ExcelWriter(OUT/'实验表格汇总_截至20261031.xlsx',engine='openpyxl') as writer:
        for num,(title,df,note) in sorted(TABLES.items()):
            sh=f'表{num:02d}';df.to_excel(writer,sheet_name=sh,index=False)
            ws=writer.book[sh];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import PatternFill,Font,Alignment
            for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='1F4963');cell.font=Font(color='FFFFFF',bold=True)
            for col in ws.columns:
                letter=col[0].column_letter;ws.column_dimensions[letter].width=min(90,max(18,max(len(str(c.value or '')) for c in col)*1.5))
            ws.cell(len(df)+4,1,note);ws.cell(len(df)+4,1).alignment=Alignment(wrap_text=True)
        annual.to_excel(writer,sheet_name='精确年度统计',index=False);full.to_excel(writer,sheet_name='精确全期统计',index=False)
        mon.to_excel(writer,sheet_name='精确月度诊断');monthly.to_excel(writer,sheet_name='精确月度收益',index=False)
    with PdfPages(OUT/'实验图表汇总_截至20261031.pdf') as pdf:
        for key in [('tables',i) for i in range(1,10)]+[('figures',i) for i in range(13,22)]:pdf.savefig(PAGEMAP[key])
    # Standalone editable Word appendix: every experiment appears once, in report order.
    doc=Document();sec=doc.sections[0];sec.top_margin=Cm(1.7);sec.bottom_margin=Cm(1.7);sec.left_margin=Cm(1.6);sec.right_margin=Cm(1.6)
    normal=doc.styles['Normal'];normal.font.name='Arial';normal._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑');normal.font.size=Pt(9)
    doc.add_heading('PRIME 实验结果更新',0);doc.add_paragraph('截至2026年10月31日｜最后交易日2026年10月30日')
    doc.add_paragraph('本文件为原报告的独立替换附件。表1–9、图13–21按实际计算口径重新生成，图1–12作为静态参考单列。表8–9、图20–21在原文仅见目录，本次补齐。')
    doc.add_paragraph('年度统计统一按自然年末连续账户重算；图中累计超额使用组合净值/基准净值−1。2026标为年初至今。原文“约束优化”说明与表中ex20结果不一致，此附件按既有ex20结果更新并更正名称。')
    doc.add_paragraph(f'全A扣费年化收益{pct(n.annual_return)}、年化超额{pp(n.annual_excess_pp)}个百分点、最大回撤{pct(n.mdd)}；更新后逐日RankIC为{pct(icstats["rank_ic_mean"])}，ICIR为{icstats["icir"]:.3f}。')
    order=[('t',1),('f',13),('t',2),('f',14),('f',15),('f',16),('t',3),('t',4),('f',17),('t',5),('f',18),('t',6),('t',7),('f',19),('t',8),('f',20),('t',9),('f',21)]
    for typ,num in order:
        doc.add_page_break()
        if typ=='t':
            title,df,note=TABLES[num];doc.add_heading(f'表{num} {title}',1)
            dt=doc.add_table(rows=1,cols=len(df.columns));dt.style='Light Shading Accent 1'
            for c,v in zip(dt.rows[0].cells,df.columns):c.text=str(v)
            for row in df.itertuples(index=False,name=None):
                for c,v in zip(dt.add_row().cells,row):c.text=str(v)
            for row in dt.rows:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        for run in para.runs:run.font.size=Pt(8)
            doc.add_paragraph(note)
        else:
            title,path,note=FIGURES[num];doc.add_heading(title,1);doc.add_picture(str(path),width=Inches(6.9));doc.add_paragraph(note)
    doc.add_page_break();doc.add_heading('数据与口径说明',1)
    notes=[
        '净值回放保留历史与8—10月已保存目标持仓；跨fold新信号替换旧仓，期末未完成10日持有的10月20日持仓按10月30日收盘价估值，不使用11月价格。',
        '旧文标示2026-07-31，但其持有期原始结果包含7月21日信号、8月5日结算；原始代码实际始于2021年1月，不能标为2020年10月。本次按明确的收盘估值截止日统计。',
        '指数域是Barra size排名代理，非真实指数成分。原报告包含的优化描述、净值图和年度统计混用了不同方案，本次统一为ex20。原优化示意保留在source_reference。',
        '8月4日本地Barra size整列缺失，本次从原Factor DB补取同日size，仅用于指数域构建；模型得分与已保存全A持仓保持原版本。',
        '年化收益=期末净值^(252/交易日数)−1；年化超额=组合CAGR−基准CAGR。年度/区间超额=同期收益差；累计曲线=净值比−1。最大回撤包含期初基点；信息比=日超额均值/标准差×sqrt(252)。',
        '全A扣费最大回撤由旧文23.54%变为37.14%，低点在2024-02-07，前高在2023-11-23；逐日估值与自然连续账户揭示的期间风险不能归因于2026年8—10月。',
        '成本为0.30%×单边换手率；初建仓仍沿用原审计的100%换手，收取0.30%。这是原实验计费约定，不等同于初次只买入15bp。原文“双边换手率63.9%”标签应改为单边换手率。',
        '历史选股没有因本次更新而重新训练或排除原有数据限制：历史valid含次日一字涨停筛选，宏观/基本面未逐条审计公告可用时点及事后修订。结果属于既有实验延长，不应称为已完成无前视审计的实盘业绩。',
        '月度诊断使用每折真实训练窗宏观均值/标准差，修正旧诊断脚本“全样本前70%”近似归一化。宏观2025比较用fold5，2026用fold6，不能将跨年差异全部归因于市场状态。',
        '按现有ext16_2101冻结样本外得分，2021-01-04至2026-07-23共1345日的逐日RankIC重算为10.03%，与旧文11.47%不一致。本次表2使用同一冻结得分加后续延长样本统一重算，未沿用无法在该得分口径下复现的旧汇总值。',
        '原macro.parquet保留到8月13日，之后用原数据源补取到10月30日，取数回看至少一年以计算CPI。调度目录macro_live因取数起点太晚导致CPI整列缺失，本次诊断未用该缺失片段，也未修改生产文件。国债期货是利率代理，美国CPI是原脚本252交易日变化代理，非经公布日期校准的中国宏观实值。',
        '净值图使用实际价格指数，未改用全收益指数；组合价格使用复权口径。两者股息处理可能不同，超额不全是纯选股能力。中证500同口径更新另存bonus中供比较。'
    ]
    for text in notes:doc.add_paragraph(text,style='List Bullet')
    doc.save(OUT/'实验结果更新_截至20261031.docx')
    manifest=pd.DataFrame(MANIFEST).sort_values(['type','number'])
    original_tables={1:'实验设置与比较对象',2:'全A无摩擦与有摩擦组合的核心指标',3:'全A无摩擦组合的年度超额与回撤',
                     4:'全A有摩擦组合的年度超额与回撤',5:'沪深300指数增强年度统计',6:'中证1000指数增强年度统计',
                     7:'不同投资域的比较口径与原报结果',8:'2026年月度Score 分能量RankIC与超额（仅目录）',9:'宏观网络能量系数的月度变化（仅目录）'}
    original_figs={13:'指数增强的组合优化目标与约束',14:'全A Top100组合的毛净值与基准',15:'全A Top100组合的毛净累计超额',
                   16:'全A组合分年度年化超额与成本影响',17:'沪深300增强组合净值基准与累计超额',18:'中证1000增强组合净值基准与累计超额',
                   19:'三个投资域在2021至2025年的年度超额',20:'2026年排序表现与月度超额的时序对照（仅目录）',21:'2026年月度摩擦权重与2025年均值比较（仅目录）'}
    manifest['原文标题']=[(original_tables if r.type=='表' else original_figs).get(r.number,r.title) for r in manifest.itertuples()]
    manifest.to_csv(OUT/'图表逐项替换清单.csv',index=False,encoding='utf-8-sig')
    (OUT/'计算口径说明.txt').write_text('\n\n'.join(notes)+'\n',encoding='utf-8')
    summary={'cutoff_requested':'2026-10-31','last_valuation_date':'2026-10-30','ic':icstats,'full_sample':full.to_dict('records'),
             'annual_2025_2026_net':annual[(annual.kind=='net')&(annual.year>=2025)].to_dict('records'),
             'n_tables':len(TABLES),'n_updated_figures':len(FIGURES),'n_static_reference_figures':len(static)}
    (OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    readme=f'''交付目录：PRIME实验结果更新，截至2026-10-31（最后交易日2026-10-30）

先看：实验结果更新_截至20261031.docx（可编辑表格＋图），或实验图表汇总_截至20261031.pdf。
表格：tables中表01—09，每表CSV、PNG、PDF、SVG；Excel工作簿包含九张表与精确数值。
图形：figures中图13—21，每图PNG、PDF、SVG；图01—12在figures/static_reference，原文静态保留。
原编号逐项状态见“图表逐项替换清单.csv”。原始Word未改动。
表8/9、图20/21原文仅有目录，本次补齐。图13更换为与ex20结果匹配的实际构建流程。
中证500附加结果见bonus（不挤占原文表图编号）。

2026年初至今净超额（收益差，百分点）：全A +5.22，沪深300代理 +6.36，中证500代理 +1.33，中证1000代理 +6.67。
RankIC样本截至{icstats['last_date']}，其10日收益标签到期至10月30日；净值和宏观系数截至10月30日。
年度收益与年化收益分别标明，累计超额采用净值比−1。报告对原错误口径的修正详见“计算口径说明.txt”。

data包含日净值、日基准价、持仓、成本、年度/月度指标、IC/能量诊断及复现检查结果，可直接复画图表。
code/render_report.py只依赖本目录数值文件即可重建图表、Excel和Word。
code/build_accounts.py与build_diagnostics.py需原项目的冻结面板、检查点和逐日原始行情；没有把数GB原始数据复制进交付包。
本次保留既有历史策略，不声称已经消除次日可交易筛选等前视风险；指数是市值代理，非真实指数成分增强。
'''
    (OUT/'00_阅读说明.txt').write_text(readme,encoding='utf-8')
    print('RENDER COMPLETE',len(TABLES),'tables',len(FIGURES),'updated figures',len(static),'static figures',flush=True)
    for f in PAGES:plt.close(f)

if __name__=='__main__':main()

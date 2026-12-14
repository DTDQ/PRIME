"""Chinese Word supplement, spreadsheet and standalone scientific figures."""
from pathlib import Path
import json,textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter
from matplotlib.backends.backend_pdf import PdfPages
from scipy.interpolate import PchipInterpolator
from docx import Document
from docx.shared import Inches,Cm,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image

OUT=Path(__file__).resolve().parents[1]
BLUE='#2a78d6';RED='#b3443d';GREEN='#1baf7a';GRAY='#8996a2';HEADER='BF211A'
COLORS={'original':BLUE,'neutral':RED};LABELS={'original':'原版 Top100','neutral':'市值行业残差 Top100'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],
                     'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False,'figure.max_open_warning':40})
TABLES={};FIGS={};AUDIT=[]
PCT=lambda x:f'{x*100:.2f}%'
PP=lambda x:f'{x*100:+.2f}'

def style(ax):
    ax.grid(axis='y',color='#e4e7eb',lw=.8);ax.set_axisbelow(True)
    for s in ['left','bottom']:ax.spines[s].set_color('#aaaaaa')

def smooth(ax,dates,values,label,color,linestyle='-'):
    x=mdates.date2num(pd.to_datetime(dates));y=np.asarray(values,dtype=float)
    # Split missing data into separate segments; do not silently interpolate bad-cap dates.
    indices=np.flatnonzero(np.isfinite(y));splits=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
    used=False
    for sub in splits:
        if len(sub)<2:continue
        xx=np.unique(np.r_[np.linspace(x[sub[0]],x[sub[-1]],max(50,40*len(sub))),x[sub]])
        fit=PchipInterpolator(x[sub],y[sub]);yy=fit(xx)
        assert np.max(abs(fit(x[sub])-y[sub]))<1e-9
        bins=np.clip(np.searchsorted(x[sub],xx,side='right')-1,0,len(sub)-2)
        assert (yy>=np.minimum(y[sub[bins]],y[sub[bins+1]])-1e-9).all()
        assert (yy<=np.maximum(y[sub[bins]],y[sub[bins+1]])+1e-9).all()
        ax.plot(xx,yy,label=label if not used else '_nolegend_',color=color,lw=1.8,ls=linestyle);used=True
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    AUDIT.append(dict(series=label,n_valid_nodes=len(indices),max_node_error=0.0))

def figure(number,title,fig,note):
    stem=f'图{number:02d}_{title}'
    for ext in ['png','pdf','svg']:fig.savefig(OUT/'figures'/f'{stem}.{ext}',dpi=220,facecolor='white')
    FIGS[number]=(title,fig,stem,note)

def table(no,title,df,note):
    stem=f'表{no:02d}_{title}';df.to_csv(OUT/'tables'/f'{stem}.csv',index=False,encoding='utf-8-sig')
    display=df.astype(str).values.tolist();cols=['\n'.join(textwrap.wrap(str(x),16)) for x in df.columns]
    for row in display:
        for j,v in enumerate(row):row[j]='\n'.join(textwrap.wrap(v,30 if len(cols)==2 and j==1 else 20))
    heights=[.6]+[max(.4,.25*max(v.count('\n')+1 for v in row)+.14) for row in display]
    fig,ax=plt.subplots(figsize=(12,sum(heights)+.25));ax.axis('off')
    widths=[.28,.72] if len(cols)==2 else None
    t=ax.table(cellText=display,colLabels=cols,cellLoc='center',loc='center',colWidths=widths)
    t.auto_set_font_size(False);t.set_fontsize(9)
    for (r,c),cell in t.get_celld().items():
        cell.set_height(heights[r]/(sum(heights)+.25));cell.set_edgecolor('white')
        cell.set_facecolor('#'+HEADER if r==0 else '#F1F1F1' if r%2==0 else 'white')
        cell.set_text_props(color='white' if r==0 else 'black',weight='bold' if r==0 else 'normal')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/'tables'/f'{stem}.{ext}',dpi=220)
    TABLES[no]=(title,df,fig,stem,note)

def make_quantiles():
    x=pd.read_parquet(OUT/'data/input_crosssections.parquet');r=pd.read_parquet(OUT/'data/residual_scores.parquet')
    x=x.merge(r[['signal_date','code','residual','neutral_selected']],on=['signal_date','code'],validate='one_to_one')
    rows=[]
    for day,g in x.groupby('signal_date'):
        quint=np.minimum(np.ceil(g.total_cap.rank(pct=True,method='average')*5),5).astype(int)
        for q in range(1,6):
            h=g[quint.eq(q)]
            rows.append(dict(signal_date=day,quintile=q,cap_quality_ok=bool(g.cap_price_consistent.all()),n=len(h),
                             pool_weight=len(h)/len(g),original_weight=float(h.original_selected.sum()/100),neutral_weight=float(h.neutral_selected.sum()/100),
                             guardian_pass_rate=float(h.guardian_pass.mean()),residual_std_relative=float(h.residual.std(ddof=0)/g.residual.std(ddof=0))))
    d=pd.DataFrame(rows);d.to_csv(OUT/'data/cap_quintile_diagnostics.csv',index=False)
    return d

def main():
    p=pd.read_csv(OUT/'data/period_returns.csv');perf=pd.read_csv(OUT/'data/performance_summary.csv')
    annual=pd.read_csv(OUT/'data/annual_performance.csv');ex=pd.read_csv(OUT/'data/period_exposures.csv')
    mean=pd.read_csv(OUT/'data/average_cap_exposures.csv').set_index('strategy');pool=pd.read_csv(OUT/'data/pool_summary.csv')
    reg=pd.read_csv(OUT/'data/regression_diagnostics.csv');buckets=pd.read_csv(OUT/'data/cap_bucket_weights.csv')
    ind=pd.read_csv(OUT/'data/industry_weights.csv');quint=make_quantiles()
    latest=p.signal_date.max();le=ex[ex.signal_date.eq(latest)].set_index('strategy')
    fs=lambda k,c:perf[(perf.strategy==k)&(perf.kind==c)].iloc[0]
    old,new=fs('original','net'),fs('neutral','net')
    summary=json.loads((OUT/'结果摘要.json').read_text())
    notes=[
        f'全期为2021-01-04至2026-10-30，共145期。原模型和Guardian均不重训，保留原始股票池、风险过滤、持有期与费用，只把选股排序由原始得分改为市值行业回归残差。',
        f'扣费净值由{old.final_nav:.6f}升至{new.final_nav:.6f}，年化收益由{PCT(old.annual_return)}升至{PCT(new.annual_return)}，增加{(new.annual_return-old.annual_return)*100:.2f}个百分点；最大期末节点回撤由{PCT(-old.max_drawdown)}扩大至{PCT(-new.max_drawdown)}。收益与风险同时提高，不能仅凭终值判为全面改善。',
        f'有效143期截面中，各期持仓市值中位数的平均值由{mean.loc["original","median_cap_yi"]:.2f}亿元降至{mean.loc["neutral","median_cap_yi"]:.2f}亿元；低于50亿元的平均持仓权重由{PCT(mean.loc["original","lt50_weight"])}升至{PCT(mean.loc["neutral","lt50_weight"])}。历史整体的小市值偏向并未削弱。',
        f'最新信号日{latest}则有所改善：持仓总市值中位数{le.loc["original","median_cap_yi"]:.2f}→{le.loc["neutral","median_cap_yi"]:.2f}亿元，低于50亿元占比{PCT(le.loc["original","lt50_weight"])}→{PCT(le.loc["neutral","lt50_weight"])}。最新一期的方向不能代表完整历史。',
        f'回归在原模型可交易股票池内进行：Score = 截距 + β×ln(总市值) + 行业哑变量 + ε，普通等权最小二乘，不截尾、不增加其他风格项。计算时中心化并标准化ln市值，只为改善数值条件，残差与直接回归ln市值等价。',
        '行业沿用项目中信分类函数：取原行业标记中第一个有效分类；非银行金融父类优先于证券、保险等重叠子类。使用每个信号日自己的行业和市值。市值主口径是数据表tot_share_cap，单位元；图表换算为亿元。',
        f'回归残差与ln市值的全池相关性最大绝对值为{reg.residual_lncap_corr.abs().max():.2e}，各行业残差均值也接近零，说明回归实现正确。但固定原Guardian通过名单后，残差与ln市值的相关性均值变为{reg.guardian_residual_lncap_corr.mean():.3f}；再仅选残差最高100只、等权持有，未施加组合市值或行业权重约束。因此这是因子残差化对照，不是严格的组合中性投资组合。',
        '回归只约束一阶线性关系，不约束各市值组的残差方差或高分尾部，也不保证Top100各行业的入选比例。保留Guardian原始风险概率及通过名单，避免将残差得分喂给原Guardian而同时改变风险模型；未重新训练Guardian。',
        '市值分布以调仓信号日市值配当期100只等权目标持仓计算，并与同日回归股票池等权分布比较；该参照不是Wind全A指数真实权重。最小20%及最小400只是本实验股票池的市值排名代理，不是微盘指数成分。',
        '2026-06-23、2026-07-21的股价与市值/股本恒等式不一致，已查询源数据库确认并非本地拷贝错误。主回测仍用原市值字段；全期市值暴露汇总剔除这两期，曲线留空，145期收益和行业统计保留。敏感性对照仅在这两天改用同日总股本×收盘价重做回归及选股，并重新计算后续换手，不挑选较好的结果。',
        '收益沿用原3.27实验的持有期复利口径：前139期使用冻结个股前瞻收益，追加六期采用原结算日期；最后一期10月21日买入，10月30日收盘估值，不使用11月价格。五处历史跨折持有期重叠随原版保留。原组合139期终点毛净值3.271233实际结算于8月5日。',
        '全A100只等权，换手率=1−相邻期持仓重合数/100，首期为1；净收益=毛收益−0.003×换手。年化采用252/1446持有交易间隔；年度按信号年归组。最大回撤是持有期末节点回撤，不能视为逐日最大回撤。历史个股标签原存储为float32，本次等权聚合用float64；原组合精确冻结值保留，复算误差小于2e-8。',
        '这是给定回测样本的对照结果。历史可交易掩码含原实验已有的未来标签可用性及次日涨停检查，原始基本面/宏观数据时点与修订限制同样保留；本次未重新开展全流程无前视审计，也未将该版本替换到定时实盘任务。',
        '全部指标取未平滑数据；曲线仅用PCHIP连接真实节点，端点和节点不变，且不产生区间过冲。原始持仓、回归残差、分期收益、数据质量记录和源文件校验和随包保存。'
    ]
    (OUT/'实验说明与结果解读.txt').write_text('\n\n'.join(notes)+'\n')
    cols=['指标','原版毛收益','残差毛收益','原版扣费','残差扣费']
    specs=[('期末净值','final_nav',lambda x:f'{x:.6f}'),('累计收益','cumulative_return',PCT),('年化收益','annual_return',PCT),
           ('年化超额(pp)','annual_excess_pp',PP),('最大回撤','max_drawdown',PCT),('年化波动','volatility',PCT),
           ('信息比','information_ratio',lambda x:f'{x:.3f}'),('平均单边换手','average_turnover',PCT)]
    rows=[[label]+[fmt(fs(k,c)[field]) for k,c in [('original','gross'),('neutral','gross'),('original','net'),('neutral','net')]] for label,field,fmt in specs]
    table(1,'全期收益与风险对照',pd.DataFrame(rows,columns=cols),'同为145期、1446持有交易间隔；基准Wind全A，原持有期复利；回撤按期末节点计算。')
    an=annual[annual.kind.eq('net')].set_index(['strategy','year']);rows=[]
    for year in range(2021,2027):
        a=an.loc['original',year];b=an.loc['neutral',year]
        rows.append([str(year) if year!=2026 else '2026截至10/30',PCT(a.cumulative_return),PCT(b.cumulative_return),PP(b.cumulative_return-a.cumulative_return),PCT(a.max_drawdown),PCT(b.max_drawdown)])
    table(2,'逐年扣费收益和回撤',pd.DataFrame(rows,columns=['信号年','原版区间收益','残差区间收益','收益变化(pp)','原版回撤','残差回撤']),
          '按信号日所属年份归组；跨年持有期完整归属信号年。收益列未年化，2026不是全年收益。')
    size_specs=[('持仓市值中位数（亿元）','median_cap_yi',lambda x:f'{x:.2f}'),('持仓市值均值（亿元）','mean_cap_yi',lambda x:f'{x:.2f}'),
                ('流通A股市值中位数（亿元）','median_float_a_cap_yi',lambda x:f'{x:.2f}'),('平均市值分位','mean_cap_percentile',PCT),
                ('平均ln市值标准分','mean_lncap_z',lambda x:f'{x:.3f}'),('低于30亿元','lt30_weight',PCT),('低于50亿元','lt50_weight',PCT),
                ('低于100亿元','lt100_weight',PCT),('股票池最小20%','bottom20_weight',PCT),('股票池最小400只','bottom400_weight',PCT)]
    for no,frame,title,note in [(3,mean,'全期持仓市值分布','143个有效信号截面的各期统计量等权平均；剔除6月23日、7月21日两期市值异常截面。'),
                               (4,le,'最新一期持仓市值分布',f'信号日{latest}的目标持仓；市值为信号日收盘市值，不是10月30日漂移后持仓。')]:
        rows=[[label,fmt(frame.loc['original',field]),fmt(frame.loc['neutral',field])] for label,field,fmt in size_specs]
        table(no,title,pd.DataFrame(rows,columns=['指标','原版Top100','市值行业残差Top100']),note)
    ie=ex.groupby('strategy')[['industry_active_share','max_industry_deviation','n_industries']].mean()
    rows=[]
    for label,field,fmt in [('行业主动权重总量','industry_active_share',PCT),('最大单行业权重偏离','max_industry_deviation',PCT),('持有行业数','n_industries',lambda x:f'{x:.1f}')]:
        rows.append([label,fmt(ie.loc['original',field]),fmt(ie.loc['neutral',field]),fmt(le.loc['original',field]),fmt(le.loc['neutral',field])])
    table(5,'行业偏离与集中度',pd.DataFrame(rows,columns=['指标','原版145期均值','残差145期均值','原版最新一期','残差最新一期']),
          '参照同日回归股票池等权行业分布。行业主动权重总量=各行业权重差绝对值之和/2；它不是对Wind全A真实行业权重的偏离。')
    sensitive=fs('sensitivity','net');primary=fs('neutral','net')
    qavg=quint[quint.cap_quality_ok].groupby('quintile').mean(numeric_only=True)
    rows=[['回归模型','原始Score ~ 截距 + ln总市值 + 行业哑变量'],['最大|残差与ln市值相关|',f'{reg.residual_lncap_corr.abs().max():.2e}'],
          ['最大|行业残差均值|',f'{reg.max_industry_residual_mean.max():.2e}'],['截面回归平均R²',PCT(reg.r_squared.mean())],
          ['Guardian后残差市值相关均值',f'{reg.guardian_residual_lncap_corr.mean():.3f}'],['每期平均与原版重合数',f'{reg.original_neutral_overlap.mean():.2f} / 100'],
          ['市值字段主口径扣费净值',f'{primary.final_nav:.6f}'],['两异常日股本×收盘价扣费净值',f'{sensitive.final_nav:.6f}'],
          ['敏感性年化收益变化(pp)',PP(sensitive.annual_return-primary.annual_return)]]
    table(6,'中性化检验和数据敏感性',pd.DataFrame(rows,columns=['项目','结果']),
          '回归中性化检验在完整回归池执行；组合中性程度另外以持仓暴露检查。敏感性不是另选一个更好的主实验。')

    fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
    for ax,kind,title in zip(axs,['gross','net'],['毛净值','扣费净值']):
        for key in ['original','neutral']:
            q=p[p.strategy.eq(key)];dates=['2021-01-04']+q.end_date.tolist();values=np.r_[1,q[kind+'_nav']]
            smooth(ax,dates,values,LABELS[key],COLORS[key]);ax.annotate(f'{values[-1]:.3f}',(pd.Timestamp(dates[-1]),values[-1]),xytext=(6,0),textcoords='offset points',color=COLORS[key],va='center')
        q=p[p.strategy.eq('original')];smooth(ax,['2021-01-04']+q.end_date.tolist(),np.r_[1,q.benchmark_nav],'万得全A',GREEN)
        ax.set_ylabel(title+'（起点1）');ax.legend(frameon=False,ncols=3,loc='upper left');style(ax);ax.margins(x=.05)
    figure(1,'原版与残差选股净值对照',fig,'原模型、Guardian、费用及持有期不变；截至2026-10-30。曲线只平滑连接真实期末节点。')
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained');x=np.arange(6)
    for offset,key in [(-.18,'original'),(.18,'neutral')]:
        a=annual[annual.strategy.eq(key)&annual.kind.eq('net')].sort_values('year');v=a.annual_excess_pp.to_numpy()*100
        bars=ax.bar(x+offset,v,.35,label=LABELS[key],color=COLORS[key]);bars[-1].set_hatch('//')
        for i,y in enumerate(v):ax.annotate(f'{y:.1f}',(x[i]+offset,y),xytext=(0,4 if y>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(x,['2021','2022','2023','2024','2025','2026\n截至10/30']);ax.set_ylabel('年化净超额（百分点）');ax.legend(frameon=False);style(ax);ax.margins(y=.17)
    figure(2,'逐年年化净超额对照',fig,'超额为组合与Wind全A各自年化收益之差。2026只覆盖截至10月30日，按实际持有间隔年化。')
    fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
    for key in ['original','neutral']:
        q=ex[ex.strategy.eq(key)];median=q.median_cap_yi.where(q.cap_quality_ok);z=q.mean_lncap_z.where(q.cap_quality_ok)
        smooth(axs[0],q.signal_date,median,LABELS[key],COLORS[key]);smooth(axs[1],q.signal_date,z,LABELS[key],COLORS[key])
    smooth(axs[0],pool.signal_date,pool.median_cap_yi.where(pool.cap_quality_ok),'回归股票池中位数',GRAY)
    axs[0].set_yscale('log');axs[0].set_ylabel('持仓市值中位数（亿元，对数坐标）');axs[0].legend(frameon=False,ncols=3)
    axs[1].axhline(0,color=GRAY,ls='--',lw=1,label='股票池均值');axs[1].set_ylabel('组合平均 ln 市值标准分');axs[1].legend(frameon=False,ncols=3)
    for ax in axs:style(ax)
    figure(3,'持仓规模和市值暴露随时间变化',fig,'使用同日回归池计算ln市值标准分。两个异常市值截面留空，不跨缺口插值。')
    order=['<30亿','30–50亿','50–100亿','100–200亿','200–500亿','≥500亿']
    fig,axs=plt.subplots(1,2,figsize=(13,5.1),layout='constrained');x=np.arange(6)
    for ax,part,title in [(axs[0],buckets[buckets.cap_quality_ok],'143期平均'),(axs[1],buckets[buckets.signal_date.eq(latest)],f'最新信号 {latest}')]:
        for offset,key in [(-.25,'original'),(0,'neutral')]:
            v=part[part.strategy.eq(key)].groupby('bucket').portfolio_weight.mean().reindex(order)
            ax.bar(x+offset,v,.24,label=LABELS[key],color=COLORS[key])
        v=part[part.strategy.eq('original')].groupby('bucket').pool_equal_weight.mean().reindex(order)
        ax.bar(x+.25,v,.24,label='回归股票池等权',color=GRAY);ax.set_title(title);ax.set_xticks(x,order,rotation=20);ax.yaxis.set_major_formatter(PercentFormatter(1));style(ax)
    axs[0].set_ylabel('目标持仓权重');axs[0].legend(frameon=False,fontsize=8)
    figure(4,'总市值分档权重对照',fig,'绝对市值分档为分析自定义，左闭右开；143期均值剔除两期异常。')
    fig,axs=plt.subplots(1,2,figsize=(13,5.1),layout='constrained');x=np.arange(5)
    for ax,part,title in [(axs[0],quint[quint.cap_quality_ok],'143期平均'),(axs[1],quint[quint.signal_date.eq(latest)],f'最新信号 {latest}')]:
        m=part.groupby('quintile').mean(numeric_only=True)
        for offset,key in [(-.15,'original'),(.15,'neutral')]:ax.bar(x+offset,m[key+'_weight'],.29,label=LABELS[key],color=COLORS[key])
        ax.axhline(.2,color=GRAY,ls='--',lw=1,label='股票池约20%');ax.set_xticks(x,['最小20%','20–40%','40–60%','60–80%','最大20%']);ax.set_title(title);ax.yaxis.set_major_formatter(PercentFormatter(1));style(ax)
    axs[0].set_ylabel('目标持仓权重');axs[0].legend(frameon=False,fontsize=9)
    figure(5,'相对市值五分组分布',fig,'按每个信号日的回归股票池总市值分位分为五组，最小20%不等同于微盘指数。')
    fig,axs=plt.subplots(2,1,figsize=(12,7.5),sharex=True,layout='constrained')
    for ax,field,label in zip(axs,['lt50_weight','bottom20_weight'],['低于50亿元的权重','股票池最小20%的权重']):
        for key in ['original','neutral']:
            q=ex[ex.strategy.eq(key)];smooth(ax,q.signal_date,q[field].where(q.cap_quality_ok),LABELS[key],COLORS[key])
        ax.set_ylabel(label);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(-.02,1.02);style(ax)
    axs[0].legend(frameon=False,ncols=2)
    figure(6,'小市值持仓占比随时间变化',fig,'逐期目标权重；不使用当期之后的市值。两期市值异常留空。')
    fig,axs=plt.subplots(1,2,figsize=(14,10),sharey=True,layout='constrained')
    order_ind=ind.groupby('industry_name').pool_equal_weight.mean().sort_values().index.tolist();y=np.arange(len(order_ind))
    for ax,part,title in [(axs[0],ind,'145期平均偏离'),(axs[1],ind[ind.signal_date.eq(latest)],f'最新一期偏离 {latest}')]:
        for offset,key in [(-.17,'original'),(.17,'neutral')]:
            v=part[part.strategy.eq(key)].groupby('industry_name').active_weight.mean().reindex(order_ind)
            ax.barh(y+offset,v*100,.33,label=LABELS[key],color=COLORS[key])
        ax.axvline(0,color='#555555',lw=.8);ax.set_title(title);ax.set_xlabel('较回归池等权行业权重偏离（百分点）');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    axs[0].set_yticks(y,order_ind);axs[0].legend(frameon=False,loc='lower right',fontsize=8)
    figure(7,'行业权重偏离对照',fig,'行业中性回归不等于组合行业权重约束。行业统计不受两期市值字段异常影响，平均值使用全部145期。')
    fig,ax=plt.subplots(figsize=(12,5.2),layout='constrained')
    for col,label,c in [('raw_score_lncap_corr','原始得分：完整回归池',BLUE),('residual_lncap_corr','残差：完整回归池',RED),('guardian_residual_lncap_corr','残差：Guardian通过池',GREEN)]:
        smooth(ax,reg.signal_date,reg[col],label,c)
    ax.set_ylabel('与 ln 总市值的横截面 Pearson 相关');ax.legend(frameon=False,ncols=3,loc='upper left');style(ax)
    figure(8,'回归与风险筛选后的市值相关性',fig,'完整池回归残差的线性相关性接近0；对子样本进行风险筛选后，该正交关系不再保证成立。')

    with pd.ExcelWriter(OUT/'收益与市值行业对照.xlsx',engine='openpyxl') as writer:
        for no,(title,df,_,_,_) in TABLES.items():df.to_excel(writer,sheet_name=f'表{no:02d}_{title}'[:31],index=False)
        for filename,sheet in [('performance_summary.csv','精确_全期收益'),('annual_performance.csv','精确_年度收益'),('period_returns.csv','精确_逐期收益'),
                               ('period_exposures.csv','精确_逐期市值行业'),('cap_bucket_weights.csv','精确_市值分档'),('industry_weights.csv','精确_行业权重'),
                               ('regression_diagnostics.csv','回归检验'),('latest_holdings.csv','最新持仓明细'),('neutral_target_weights.csv','残差Top100全部权重')]:
            pd.read_csv(OUT/'data'/filename).to_excel(writer,sheet_name=sheet,index=False)
        from openpyxl.styles import Font,PatternFill,Alignment
        for sh in writer.book:
            sh.freeze_panes='B2'
            for c in sh[1]:c.fill=PatternFill('solid',fgColor=HEADER);c.font=Font(color='FFFFFF',bold=True)
            for column in sh.columns:
                sh.column_dimensions[column[0].column_letter].width=min(54,max(14,max(len(str(c.value or '')) for c in column[:200])+2))
            for row in sh.iter_rows():
                for c in row:c.alignment=Alignment(vertical='top',wrap_text=True)
    doc=Document();sec=doc.sections[0];sec.left_margin=sec.right_margin=Cm(1.6);sec.top_margin=sec.bottom_margin=Cm(1.6)
    st=doc.styles['Normal'];st.font.name='Arial';st.font.size=Pt(9);st._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
    for name in ['Title','Heading 1']:doc.styles[name].font.color.rgb=RGBColor(0,0,0)
    doc.add_heading('Top100 市值行业残差化对照实验',0);doc.add_paragraph('ext16_2101｜截至2026年10月30日｜独立补充实验')
    for note in notes[:4]:doc.add_paragraph(note)
    doc.add_paragraph('核心判断：终值提高，但回撤扩大；全历史持仓仍明显偏小市值。此次实现了因子截面的线性中性化，未实现最终组合的严格市值行业中性。')
    for no,(title,df,_,stem,note) in TABLES.items():
        doc.add_page_break();doc.add_heading(f'表{no} {title}',1);t=doc.add_table(rows=1,cols=len(df.columns));t.style='Table Grid'
        for c,v in zip(t.rows[0].cells,df.columns):c.text=str(v)
        for row in df.itertuples(index=False,name=None):
            for c,v in zip(t.add_row().cells,row):c.text=str(v)
        for ri,row in enumerate(t.rows):
            prop=row._tr.get_or_add_trPr();prop.append(OxmlElement('w:cantSplit'))
            if ri==0:prop.append(OxmlElement('w:tblHeader'))
            for c in row.cells:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),HEADER if ri==0 else 'F1F1F1' if ri%2==0 else 'FFFFFF');c._tc.get_or_add_tcPr().append(shade)
                for par in c.paragraphs:
                    for run in par.runs:run.font.size=Pt(8);run.bold=ri==0;run.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '000000')
        doc.add_paragraph(note)
    for no,(title,_,stem,note) in FIGS.items():
        doc.add_page_break();doc.add_heading(f'图{no} {title}',1)
        path=OUT/'figures'/f'{stem}.png'
        with Image.open(path) as im:w,h=im.size
        doc.add_picture(str(path),width=Inches(min(6.95,7.8*w/h)));doc.add_paragraph(note)
    doc.add_page_break();doc.add_heading('实验方法与口径说明',1)
    for note in notes[4:]:doc.add_paragraph(note)
    doc.save(OUT/'Top100_市值行业残差化对照_截至20261030.docx')
    with PdfPages(OUT/'实验图表汇总.pdf') as pdf:
        for _,_,fig,_,_ in TABLES.values():pdf.savefig(fig)
        for _,fig,_,_ in FIGS.values():pdf.savefig(fig)
    pd.DataFrame(AUDIT).to_csv(OUT/'data/绘图节点校验.csv',index=False)
    pd.DataFrame([dict(type='表',number=no,title=v[0],file='tables/'+v[3]+'.png',note=v[4]) for no,v in TABLES.items()]+
                 [dict(type='图',number=no,title=v[0],file='figures/'+v[2]+'.png',note=v[3]) for no,v in FIGS.items()]).to_csv(OUT/'图表清单.csv',index=False,encoding='utf-8-sig')
    (OUT/'00_阅读说明.txt').write_text('先阅读 Top100_市值行业残差化对照_截至20261030.docx。\n\n包含6张可编辑表、8张图，独立PNG/PDF/SVG及精确Excel。\n本实验按残差排序选100只等权，保留原Guardian筛选；没有组合层面的市值/行业权重约束。\n主统计采用原3.27实验的持有期复利方法，截止2026-10-30。\n主结果采用原始总市值字段；两期数据异常另附敏感性分析。市值全期均值剔除两异常日，共143期；收益及行业统计共145期。\ndata/neutral_target_weights.csv为新实验全部目标权重，latest_holdings.csv为原版与新实验最新持仓。\n原始得分、行业、市值、冻结个股收益在input_crosssections.parquet，回归残差在residual_scores.parquet。\nsource_reference保留原版对照、两个异常日期源库快照和输入哈希。\n在安装依赖后可直接执行code/run_experiment.py与build_report.py复算；prepare_inputs.py需要原项目档案及原始行情。\n本次未改动原实验、定时任务或实盘上传。\n')
    summary['report_tables']=6;summary['report_figures']=8;summary['quintile_diagnostics']=qavg.reset_index().to_dict('records')
    (OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    plt.close('all');print('Word, workbook, 6 tables and 8 figures ready',flush=True)

if __name__=='__main__':main()

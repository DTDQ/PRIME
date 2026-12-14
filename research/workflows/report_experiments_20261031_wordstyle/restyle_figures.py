"""Restore the original Word chart contract; smooth display only, retaining audited data."""
from pathlib import Path
from copy import deepcopy
import hashlib, json, shutil, textwrap, zipfile, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator,PercentFormatter
from scipy.interpolate import PchipInterpolator
from PIL import Image
from docx import Document
from docx.shared import Inches, Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT=Path(__file__).resolve().parents[1]
BASE=OUT.parent/'report_experiments_20261031'
if not (BASE/'data/daily_nav.csv').exists():BASE=OUT
BLUE='#2a78d6'; LIGHT_BLUE='#8fb8e8'; GREEN='#1baf7a'; INDEX_GRAY='#898781'
DARK_BLUE='#225c91'; BAR_GRAY='#8996a2'; RED='#b3443d'; TEAL='#2b817b'
HEADER='#BF211A'; BAND='#F1F1F1'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],
    'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
    'axes.spines.top':False,'axes.spines.right':False,'text.color':'#000000',
    'axes.labelcolor':'#52514e','xtick.color':'#898781','ytick.color':'#898781',
    'figure.max_open_warning':40})
FIGS={};TABLE_FIGS={};META={};TABLE_META={};AUDIT=[]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup():
    if BASE==OUT:
        for sub in ['figures','display_data','logs']:(OUT/sub).mkdir(exist_ok=True)
        return
    for sub in ['data','source_reference','tables','bonus']:
        shutil.copytree(BASE/sub,OUT/sub,dirs_exist_ok=True)
    for sub in ['figures','display_data','logs']: (OUT/sub).mkdir(exist_ok=True)
    for file in ['实验表格汇总_截至20261031.xlsx','结果摘要.json','计算口径说明.txt','校验结果.json']:
        shutil.copyfile(BASE/file,OUT/file)
    shutil.copyfile(BASE/'图表逐项替换清单.csv',OUT/'source_reference/上一版图表替换清单.csv')
    # The original numeric workbook is byte-for-byte preserved.

def export(fig,number,title,labels,colors,note,reference,panels):
    stem=f'图{number:02d}_{title}'
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/'figures'/f'{stem}.{ext}',dpi=250,facecolor='white')
    FIGS[number]=fig
    META[number]=dict(number=number,title=title,png=f'figures/{stem}.png',
        labels=labels,colors=colors,note=note,original_reference=reference,series_per_panel=panels)

def axis_style(ax,kind='line'):
    color='#e1e0d9' if kind=='line' else '#e4e7eb'
    ax.grid(True,axis='both' if kind=='line' else 'y',color=color,lw=.8)
    ax.set_axisbelow(True)
    for s in ['left','bottom']:ax.spines[s].set_color('#c3c2b7' if kind=='line' else '#aaaaaa');ax.spines[s].set_linewidth(1.)
    ax.tick_params(labelsize=9 if kind=='line' else 11,length=0 if kind=='line' else 4,colors='#898781' if kind=='line' else '#333333')

def time_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%y-%m'))
    # Match the quarterly formatting of the Word image, while showing the new cutoff.
    ax.set_xlim(pd.Timestamp('2020-10-15'),pd.Timestamp('2027-01-25'))
    plt.setp(ax.get_xticklabels(),fontsize=8.5)

def legend_top(ax,ncol):
    leg=ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),frameon=False,
                  fontsize=9.5,ncol=ncol,handlelength=1.6,columnspacing=1.8)
    for t in leg.get_texts():t.set_color('#52514e')

def endpoints(ax,x,y,color,percent=False):
    val=float(y[-1]);label=f' {val:+.1f}%' if percent else f' {val:.2f}'
    ax.annotate(label,(x[-1],val),xytext=(4,0),textcoords='offset points',
                fontsize=9.5,color=color,va='center',fontweight='medium',clip_on=False)

def critical_indices(y,dates):
    """Retain year ends and peaks/troughs, including maximum-drawdown peak/trough."""
    y=np.asarray(y); keep={0,len(y)-1,int(np.argmin(y)),int(np.argmax(y))}
    def add_extrema(indices):
        v=y[indices];keep.update([int(indices[0]),int(indices[-1]),int(indices[np.argmin(v)]),int(indices[np.argmax(v)])])
        if (v>0).all():
            dd=v/np.maximum.accumulate(v)-1;tr=int(np.argmin(dd));pk=int(np.argmax(v[:tr+1]))
            keep.update([int(indices[tr]),int(indices[pk])])
    add_extrema(np.arange(len(y)))
    years=pd.DatetimeIndex(dates).year
    for year in np.unique(years):add_extrema(np.flatnonzero(years==year))
    return keep

def smooth_daily(number,dates,series):
    """10 trading-day sampling + exact critical knots + shape-preserving cubic interpolation."""
    dates=pd.DatetimeIndex(dates);x=mdates.date2num(dates)
    knots=set(range(0,len(x),10))|{len(x)-1}
    for y in series.values():knots |= critical_indices(y,dates)
    knots=np.asarray(sorted(knots));xx=np.unique(np.r_[np.linspace(x[0],x[-1],5000),x[knots]])
    anchor=pd.DataFrame({'date':dates[knots]});shown=pd.DataFrame({'date':pd.to_datetime(mdates.num2date(xx),utc=True).tz_localize(None)})
    result={}
    for name,values in series.items():
        y=np.asarray(values,dtype=float);fit=PchipInterpolator(x[knots],y[knots]);yy=fit(xx)
        assert np.max(abs(fit(x[knots])-y[knots]))<1e-10
        bins=np.clip(np.searchsorted(x[knots],xx,side='right')-1,0,len(knots)-2)
        lo=np.minimum(y[knots[bins]],y[knots[bins+1]]);hi=np.maximum(y[knots[bins]],y[knots[bins+1]])
        assert (yy>=lo-1e-10).all() and (yy<=hi+1e-10).all()
        assert abs(yy[0]-y[0])<1e-10 and abs(yy[-1]-y[-1])<1e-10
        anchor[name]=y[knots];shown[name]=yy;result[name]=yy
        if (y>0).all():
            rawdd=float((y/np.maximum.accumulate(y)-1).min());showdd=float((yy/np.maximum.accumulate(yy)-1).min())
            assert abs(rawdd-showdd)<1e-10,(number,name,rawdd,showdd)
        AUDIT.append(dict(figure=number,series=name,raw_days=len(y),anchor_count=len(knots),
                          first=y[0],last=y[-1],max_anchor_error=float(np.max(abs(fit(x[knots])-y[knots])))))
    prefix=f'图{number:02d}' if isinstance(number,int) else str(number)
    anchor.to_csv(OUT/'display_data'/f'{prefix}_真实取样节点.csv',index=False,encoding='utf-8-sig')
    shown.to_csv(OUT/'display_data'/f'{prefix}_平滑展示曲线.csv',index=False,encoding='utf-8-sig')
    return xx,result

def monthly_line(ax,x,y,color,label,marker='o',ls='-',lw=1.8):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float);xx=np.unique(np.r_[np.linspace(x[0],x[-1],600),x])
    # Every actual monthly/yearly point remains visible; this only rounds the connecting line.
    ax.plot(xx,PchipInterpolator(x,y)(xx),color=color,lw=lw,ls=ls,marker=marker,
            markevery=np.searchsorted(xx,x).tolist(),ms=5,label=label)

def bonus_chart(nav):
    series={k:nav[f'zz500_{k}_nav'] for k in ['gross','net','benchmark']}
    series.update(gross_excess=(series['gross']/series['benchmark']-1)*100,
                  net_excess=(series['net']/series['benchmark']-1)*100)
    x,s=smooth_daily('补充_中证500',nav.index,series)
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12,7.02),sharex=True,gridspec_kw={'height_ratios':[1.55,1.],'hspace':.14})
    for ax in [ax1,ax2]:axis_style(ax)
    for k,lab,c in [('gross','代理ex20毛净值',BLUE),('net','代理ex20净值',LIGHT_BLUE),('benchmark','中证500价格指数',INDEX_GRAY)]:
        ax1.plot(x,s[k],color=c,lw=2.,label=lab);endpoints(ax1,x,s[k],c)
    for k,lab,c in [('gross_excess','毛相对超额',BLUE),('net_excess','净相对超额',LIGHT_BLUE)]:
        ax2.plot(x,s[k],color=c,lw=2.,label=lab);endpoints(ax2,x,s[k],c,True)
    ax1.set_ylabel('净值');ax2.set_ylabel('累计相对超额');legend_top(ax1,3)
    ax2.yaxis.set_major_formatter(PercentFormatter(100))
    ax2.legend(frameon=False,ncols=2,loc='upper left',fontsize=9.5);time_axis(ax2)
    ax1.axhline(1,color='#c3c2b7',lw=1.2,zorder=1);ax2.axhline(0,color='#c3c2b7',lw=1.2,zorder=1)
    fig.subplots_adjust(left=.068,right=.952,top=.94,bottom=.07)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/'bonus'/f'中证500_净值与超额.{ext}',dpi=250)
    plt.close(fig)

def daily_charts(nav):
    dates=nav.index
    for number in [14,15]:
        if number==14:
            series={'gross':nav.all_a_gross_nav,'net':nav.all_a_net_nav,'benchmark':nav.all_a_benchmark_nav}
            labels=['Top-100（毛，零成本）','Top-100（净，单边 15bp）','万得全A'];cols=[BLUE,LIGHT_BLUE,GREEN]
            ylabel='净值曲线（起点 1.0）';title='全A Top100组合的毛净值与基准'
        else:
            series={'gross':(nav.all_a_gross_nav/nav.all_a_benchmark_nav-1)*100,
                    'net':(nav.all_a_net_nav/nav.all_a_benchmark_nav-1)*100}
            labels=['毛超额（零成本）','净超额（单边 15bp）'];cols=[BLUE,LIGHT_BLUE]
            ylabel='累计超额收益率 (%)';title='全A Top100组合的毛净累计超额'
        x,s=smooth_daily(number,dates,series)
        fig,ax=plt.subplots(figsize=(12,5.32));axis_style(ax)
        for key,lab,c in zip(series,labels,cols):
            ax.plot(x,s[key],label=lab,color=c,lw=2.);endpoints(ax,x,s[key],c,number==15)
        for year in range(2022,2027):ax.axvline(pd.Timestamp(f'{year}-01-01'),color=INDEX_GRAY,lw=.8,ls=(0,(3,3)),alpha=.5,zorder=1)
        ax.axhline(1. if number==14 else 0.,color='#c3c2b7',lw=1.2,zorder=1)
        ax.set_ylabel(ylabel,fontsize=10);time_axis(ax);legend_top(ax,len(labels))
        fig.subplots_adjust(left=.068,right=.952,top=.91,bottom=.09)
        note='按原Word保留图例、坐标文字、线条数量与颜色。截止2026-10-30；10交易日取点并保留峰谷和年末，PCHIP保形连接。'
        if number==15:note+=' 超额沿用已核正的净值比减1口径；未改回旧文累计收益差口径。'
        export(fig,number,title,labels,cols,note,f'image{number+3}.png',[len(labels)])
    for number,key,label in [(17,'hs300','沪深300'),(18,'zz1000','中证1000')]:
        series={'gross':nav[f'{key}_gross_nav'],'benchmark':nav[f'{key}_benchmark_nav'],
                'excess':(nav[f'{key}_gross_nav']/nav[f'{key}_benchmark_nav']-1)*100}
        x,s=smooth_daily(number,dates,series)
        fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12,7.02),sharex=True,
                gridspec_kw={'height_ratios':[1.55,1.0],'hspace':.14})
        for ax in [ax1,ax2]:axis_style(ax)
        labels=['PRIME（毛）',f'{label} 指数']
        for k,lab,c,lw in [('gross',labels[0],BLUE,2.),('benchmark',labels[1],INDEX_GRAY,1.6)]:
            ax1.plot(x,s[k],color=c,label=lab,lw=lw);endpoints(ax1,x,s[k],c)
        ax1.axhline(1.,color='#c3c2b7',lw=1.2,zorder=1);ax1.set_ylabel('净值（起点 1.0）',fontsize=10);legend_top(ax1,2)
        ax2.plot(x,s['excess'],color=BLUE,lw=2.);ax2.fill_between(x,0,s['excess'],color=BLUE,alpha=.16,zorder=1)
        endpoints(ax2,x,s['excess'],BLUE,True);ax2.axhline(0,color='#c3c2b7',lw=1.2,zorder=1)
        ax2.set_ylabel('累计超额收益率 (%)',fontsize=10);time_axis(ax2)
        fig.subplots_adjust(left=.068,right=.952,top=.94,bottom=.07)
        note='按原Word恢复上图2条净值线、下图1条毛超额线及填色；净收益统计仍见表5/6，持仓与收益未重算。当前曲线来源为已核正市值代理ex20，累计超额为毛净值比减1。平滑方法见说明。'
        export(fig,number,f'{label}增强组合净值基准与累计超额',labels,[BLUE,INDEX_GRAY],note,f'image{number+3}.png',[2,1])

def comparison_charts(annual,mon,diag,monthly):
    ann=lambda p,k:annual[(annual.portfolio==p)&(annual.kind==k)].sort_values('year')
    # These figures literally say "annualized" in the source. Select the already audited
    # annualized column, instead of relabeling YTD returns as annualized returns.
    fig,ax=plt.subplots(figsize=(13,5.43));axis_style(ax,'bar');x=np.arange(6)
    labels=['无摩擦 年化超额','有摩擦 年化超额'];colors=[DARK_BLUE,BAR_GRAY]
    raw=[]
    for j,kind in enumerate(['gross','net']):
        a=ann('all_a',kind);y=a.annualized_excess_pp.to_numpy()*100
        bars=ax.bar(x+(j-.5)*.34,y,.33,color=colors[j],label=labels[j])
        bars[-1].set_hatch('//')
        for i,v in enumerate(y):ax.annotate(f'{v:.2f}',(x[i]+(j-.5)*.34,v),xytext=(0,5 if v>=0 else -14),textcoords='offset points',ha='center',fontsize=10,color='black')
        raw.extend(dict(year=int(r.year),series=labels[j],value=float(r.annualized_excess_pp),source_field='annualized_excess_pp') for r in a.itertuples())
    ax.axhline(0,color='#777777',lw=1);ax.set_xticks(x,['2021','2022','2023','2024','2025','2026\n1至10月'])
    ax.set_ylabel('年化超额收益率 %',fontsize=12,color='#333333');ax.legend(loc='upper left',frameon=False,ncols=2,fontsize=11)
    ax.margins(y=.15);fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.96)
    pd.DataFrame(raw).to_csv(OUT/'display_data/图16_年化柱形源数据.csv',index=False,encoding='utf-8-sig')
    export(fig,16,'全A组合分年度年化超额与成本影响',labels,colors,
           '图例与纵轴恢复原文“年化超额”，数值取既有annual_statistics.csv的annualized_excess_pp列（252/交易日数），不是将区间收益直接改名。2026更新至1—10月，表格的实际区间收益仍保持上一版。','image19.png',[2])
    fig,ax=plt.subplots(figsize=(13,5.22));axis_style(ax,'bar')
    labels=['全A Top100 有摩擦','沪深300增强','中证1000增强'];colors=[DARK_BLUE,RED,TEAL];raw=[]
    for key,label,c,marker in zip(['all_a','hs300','zz1000'],labels,colors,['o','s','^']):
        a=ann(key,'net');y=a.annualized_excess_pp.to_numpy()*100
        monthly_line(ax,x,y,c,label,marker=marker,lw=2.2)
        raw.extend(dict(year=int(r.year),series=label,value=float(r.annualized_excess_pp),source_field='annualized_excess_pp') for r in a.itertuples())
    ax.axhline(0,color='#777777',lw=1);ax.set_xticks(x,['2021','2022','2023','2024','2025','2026\n1至10月'])
    ax.set_ylabel('原表年化超额收益率 %',fontsize=12,color='#333333');ax.legend(loc='upper left',frameon=False,ncols=3,fontsize=11)
    ax.margins(y=.17);fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.96)
    pd.DataFrame(raw).to_csv(OUT/'display_data/图19_年化折线源数据.csv',index=False,encoding='utf-8-sig')
    export(fig,19,'三个投资域在2021至2026年的年度超额',labels,colors,
           '恢复原文3条折线、圆点/方点/三角标记和全部图例文字，补充2026年1—10月。纵轴原文为年化，取已有年化数据；年度实测点保留，连接线使用不超调插值。指数增强名称沿用原图，数据仍是市值代理ex20。','image22.png',[3])
    # The Word contains only TOC entries for Figures 20/21; keep the previous supplement's labels and series count.
    fig,axs=plt.subplots(2,1,figsize=(12,7.),sharex=True,gridspec_kw={'hspace':.22});x=np.arange(len(mon))
    labels=['Score','−Bull','−Bear','−Friction'];colors=[DARK_BLUE,RED,TEAL,BAR_GRAY]
    for col,lab,c,ls in zip(['ic_score','ic_bull','ic_bear','ic_fric'],labels,colors,['-','--','--','--']):
        monthly_line(axs[0],x,mon[col].to_numpy()*100,c,lab,ls=ls)
    for ax in axs:axis_style(ax,'bar');ax.axhline(0,color='#777777',lw=.8)
    axs[0].set_ylabel('月均RankIC（%）');axs[0].legend(frameon=False,ncols=4,loc='upper left')
    mg=monthly[(monthly.portfolio=='all_a')&(monthly.kind=='gross')].set_index('month')
    axs[1].bar(x-.18,mg.loc[mon.index,'excess_pp']*100,.36,label='毛月度超额',color=DARK_BLUE)
    axs[1].bar(x+.18,mon.excess_pp*100,.36,label='净月度超额',color=BAR_GRAY)
    axs[1].set_ylabel('自然月超额（百分点）');axs[1].legend(frameon=False,ncols=2,loc='upper left')
    axs[1].set_xticks(x,[str(int(v[-2:]))+'月' for v in mon.index]);fig.subplots_adjust(left=.075,right=.98,top=.97,bottom=.07)
    export(fig,20,'2026年排序表现与月度超额的时序对照',labels+['毛月度超额','净月度超额'],colors+[DARK_BLUE,BAR_GRAY],
           '原Word仅有目录，无原图可逐字比对；保留上一版4条IC线和2组收益柱、全部轴与图例文字，套用原文配色。10月IC样本仅至15日。',None,[4,2])
    fig,ax=plt.subplots(figsize=(12,5.32));axis_style(ax,'bar')
    baseline=diag[diag.date.str.startswith('2025')].gamma.mean()
    yy=mon.gamma.to_numpy();sd=mon.gamma_sd.to_numpy();xx=np.linspace(x[0],x[-1],600)
    monthly_line(ax,x,yy,DARK_BLUE,'2026月均γ（fold6）',lw=2)
    ax.fill_between(xx,PchipInterpolator(x,yy-sd)(xx),PchipInterpolator(x,yy+sd)(xx),color=DARK_BLUE,alpha=.12,label='月内±1个标准差')
    ax.axhline(baseline,color=BAR_GRAY,lw=1.8,ls='--',label=f'2025均值（fold5）：{baseline:.4f}')
    for i,v in enumerate(yy):ax.annotate(f'{v:.4f}',(i,v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
    ax.set_ylabel('摩擦系数 γ');ax.set_xticks(x,[str(int(v[-2:]))+'月' for v in mon.index]);ax.legend(frameon=False,loc='best',fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.95,bottom=.09)
    export(fig,21,'2026年月度摩擦权重与2025年均值比较',
           ['2026月均γ（fold6）','月内±1个标准差',f'2025均值（fold5）：{baseline:.4f}'],[DARK_BLUE,DARK_BLUE,BAR_GRAY],
           '原Word仅有目录；保留上一版曲线、均值线、标准差带及原有文字。月度真实数据点保留，连接线平滑；跨年变化同时含年度模型更换影响。',None,[2])

def draw_table(df,fontsize=10,width=12):
    # Word table palette and alternating row fills, without additional in-image prose.
    col_widths=None
    if len(df.columns)==2:col_widths=[.22,.78]
    values=df.astype(str).values.tolist()
    for row in values:
        for j,value in enumerate(row):
            limit=68 if len(df.columns)==2 and j==1 else 27 if len(df.columns)==2 else 18
            if ',' in value and '_' in value:
                # Wrap feature lists after commas; never split an identifier in half.
                parts=re.findall(r'[^,]+,?',value);wrapped=[];current=''
                for part in parts:
                    if current and len(current+part)>limit:
                        wrapped.append(current);current=part
                    else:current+=part
                if current:wrapped.append(current)
                row[j]='\n'.join(wrapped)
            else:row[j]='\n'.join(textwrap.wrap(value,width=limit,break_long_words=True,break_on_hyphens=False))
    lines=[max(v.count('\n')+1 for v in row) for row in values]
    heights=[.47]+[max(.43,.25*n+.15) for n in lines];height=sum(heights)+.25
    fig,ax=plt.subplots(figsize=(width,height));ax.axis('off')
    tab=ax.table(cellText=values,colLabels=df.columns,cellLoc='center',colLoc='center',loc='center',colWidths=col_widths)
    tab.auto_set_font_size(False);tab.set_fontsize(fontsize)
    for (r,c),cell in tab.get_celld().items():
        cell.set_height(heights[r]/height);cell.set_edgecolor('white');cell.set_linewidth(1.)
        cell.set_facecolor(HEADER if r==0 else ('white' if r%2 else BAND))
        cell.set_text_props(color='white' if r==0 else '#000000',weight='bold' if r==0 else 'normal')
        if len(df.columns)==2 and c==1 and r>0:cell.set_text_props(ha='left')
    fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01)
    return fig

def static_and_tables():
    inv=json.loads((BASE/'source_reference/document_inventory.json').read_text())
    inventory={v['body_index']:v for v in inv}
    originals={1:(34,'image8.png'),2:(38,'image9.png'),3:(52,'image10.png'),4:(62,'image11.png'),
               5:(72,'image12.png'),6:(80,'image13.png'),7:(89,'image14.png'),
               8:(96,None),9:(98,None),10:(101,None),11:(103,None),12:(118,'image15.png'),13:(126,'image16.png')}
    for no,(index,asset) in originals.items():
        entry=inventory[index];title=entry['title']
        if asset:
            src=BASE/'source_reference'/asset;im=Image.open(src);w,h=im.size
            fig,ax=plt.subplots(figsize=(w/180,h/180));ax.imshow(np.asarray(im));ax.axis('off');fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
            export(fig,no,title,[],[],'原Word图片原样提取，文字、配色、对象及布局保持原样。'+('该图为原文约束优化示意，当前业绩仍为市值代理ex20。' if no==13 else ''),asset,[])
            dest=OUT/META[no]['png'];shutil.copyfile(src,dest)
            assert sha(src)==sha(dest)
        else:
            rows=entry['rows'][2:-1];df=pd.DataFrame(rows,columns=entry['rows'][1])
            fig=draw_table(df,fontsize=10)
            export(fig,no,title,entry['rows'][1],[HEADER,'#FFFFFF',BAND],
                   '原Word中的原生表格，按原文字逐项保留；红色表头BF211A、白/浅灰交替背景取自原DOCX。可编辑原表另存于汇总Word。',f'word/document.xml body[{index}]',[])
            df.to_csv(OUT/'display_data'/f'图{no:02d}_原文字段.csv',index=False,encoding='utf-8-sig')
    for p in sorted((BASE/'tables').glob('*.csv')):
        number=int(p.name[1:3]);df=pd.read_csv(p,dtype=str,keep_default_na=False)
        fig=draw_table(df,fontsize=9.2 if len(df.columns)>6 else 10)
        stem=p.stem
        for ext in ['png','pdf','svg']:fig.savefig(OUT/'tables'/f'{stem}.{ext}',dpi=250)
        TABLE_FIGS[number]=fig;TABLE_META[number]=(stem[4:],df,str(Path('tables')/(stem+'.png')))

def set_cell_shading(cell,color):
    prop=cell._tc.get_or_add_tcPr();old=prop.find(qn('w:shd'))
    if old is not None:prop.remove(old)
    shd=OxmlElement('w:shd');shd.set(qn('w:fill'),color);prop.append(shd)

def write_documents():
    notes=[
        '本版只修改展示。数据文件、年度/月度指标、持仓和Excel工作簿与上一版一致。图14—19按原Word图例、坐标文字、颜色和系列数量恢复，日期与数值更新至2026-10-30。',
        '曲线平滑使用每10个交易日取点，并保留期初/期末、各年末、各年峰谷及最大回撤的峰谷，再做PCHIP保形插值。插值不超出相邻节点范围，终值与最大回撤的关键峰谷保持；平滑线不表示全部真实日变化，回撤和收益仍按原始日数据计算。真实节点与展示曲线保存在display_data。',
        '图14含Top100毛、净、万得全A共3条线；图15含毛/净2条超额线；图17/18各含2条净值线和1条毛超额线；图19恢复3条折线。全A仍是100只持仓，指数股票池和目标权重未改动。',
        '图16、图19原文轴和图例明确写“年化超额”。为保持文字准确，对应数值使用上一版已经计算并保存的annualized_excess_pp列，公式为(1+组合区间收益)^(252/交易日数)−(1+基准区间收益)^(252/交易日数)。表中的实际年度/区间收益差仍保持原值，不能把两者混读。',
        '图15、图17/18的“累计超额收益率 (%)”文字按原图恢复；计算继续采用已核正的组合净值/基准净值−1。图17/18按原图展示毛收益，净收益统计仍见表5/6。原图中的“PRIME”和“增强”标签不改变结果属于市值代理ex20的事实。',
        '图1—7、图12—13直接使用原Word图片，PNG内容校验和与原始图片一致。图8—11为Word原生表格，保留所有原文字段并恢复原表配色；汇总Word中提供可编辑原表。图13恢复原文约束优化示意，仅作方法说明，不表示本次ex20采用该优化器。',
        '图20、图21在原Word正文中不存在，仅有目录标题。因此保留上一版补充图的坐标/图例文字、4条IC曲线与2组收益柱，以及γ曲线/均值线/标准差带，按原文其余图的颜色统一。月度和年度原始数据点全部保留，只平滑连接线。',
        '图片内部去除上一版新增的大标题及说明文字，恢复原Word插图形式；图题、截止日期和计算说明放在Word正文及本说明文件中。'
    ]
    (OUT/'图片修订与平滑说明.txt').write_text('\n\n'.join(notes)+'\n',encoding='utf-8')
    doc=Document();sec=doc.sections[0];sec.left_margin=Cm(1.6);sec.right_margin=Cm(1.6);sec.top_margin=Cm(1.6);sec.bottom_margin=Cm(1.6)
    st=doc.styles['Normal'];st.font.name='Arial';st._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑');st.font.size=Pt(9)
    for style in ['Title','Heading 1','Heading 2']:
        doc.styles[style].font.color.rgb=RGBColor(0,0,0);doc.styles[style]._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
    doc.add_heading('PRIME 实验结果更新',0);doc.add_paragraph('原Word图式修订版｜截至2026年10月31日（最后交易日10月30日）')
    for note in notes:doc.add_paragraph(note)
    # Keep the editable audited tables and their data, using the source Word table colors.
    for no,(title,df,path) in sorted(TABLE_META.items()):
        doc.add_page_break();doc.add_heading(f'表{no} {title}',1)
        t=doc.add_table(rows=1,cols=len(df.columns));t.style='Table Grid'
        for c,val in zip(t.rows[0].cells,df.columns):c.text=str(val)
        for row in df.itertuples(index=False,name=None):
            for c,val in zip(t.add_row().cells,row):c.text=str(val)
        for ri,row in enumerate(t.rows):
            for cell in row.cells:
                set_cell_shading(cell,'BF211A' if ri==0 else ('FFFFFF' if ri%2 else 'F1F1F1'))
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.size=Pt(8);run.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '000000');run.bold=ri==0
        original=pd.read_csv(OUT/'source_reference/上一版图表替换清单.csv')
        doc.add_paragraph(original[(original.type=='表')&(original.number==no)].iloc[0].note)
    source=Document(BASE/'source_reference/原始报告.docx')
    # Preserve the original paragraph styles referenced by copied Word feature tables.
    existing={s.get(qn('w:styleId')) for s in doc.styles.element}
    for source_style in source.styles.element:
        style_id=source_style.get(qn('w:styleId'))
        if style_id and style_id not in existing:
            doc.styles.element.append(deepcopy(source_style));existing.add(style_id)
    for no in range(1,22):
        meta=META[no];doc.add_page_break();doc.add_heading(f'图{no} {meta["title"]}',1)
        if no in [8,9,10,11]:
            bi={8:96,9:98,10:101,11:103}[no];element=deepcopy(source.element.body[bi])
            for tag in ['commentRangeStart','commentRangeEnd','commentReference','bookmarkStart','bookmarkEnd']:
                for x in list(element.iter(qn('w:'+tag))):x.getparent().remove(x)
            # Avoid repeating the original caption row underneath our external numbered heading.
            first=element.find(qn('w:tr'));element.remove(first)
            doc.element.body.insert(len(doc.element.body)-1,element)
        else:
            im=Image.open(OUT/meta['png']);w,h=im.size
            width=min(6.95,8.0*w/h)
            doc.add_picture(str(OUT/meta['png']),width=Inches(width))
        doc.add_paragraph(meta['note'])
    doc.add_page_break();doc.add_heading('计算口径说明',1)
    for para in (BASE/'计算口径说明.txt').read_text().split('\n\n'):
        if para.strip():doc.add_paragraph(para.replace('原优化示意保留在source_reference。','原优化示意已在本版图13恢复。'))
    doc.save(OUT/'实验结果更新_截至20261031_原Word风格平滑版.docx')
    with PdfPages(OUT/'实验图表汇总_截至20261031_原Word风格平滑版.pdf') as pdf:
        for no in range(1,10):pdf.savefig(TABLE_FIGS[no])
        for no in range(1,22):pdf.savefig(FIGS[no])
    with PdfPages(OUT/'更新曲线图_原Word风格平滑版.pdf') as pdf:
        for no in range(14,22):pdf.savefig(FIGS[no])
    (OUT/'00_阅读说明.txt').write_text('本目录为按原Word图式修订的平滑展示版。\n\n'
        '先看：实验结果更新_截至20261031_原Word风格平滑版.docx，或更新曲线图_原Word风格平滑版.pdf。\n'
        'figures：图1—21逐张PNG/PDF/SVG；tables：表1—9原Word配色；data和Excel保持上一版数值。\n'
        'display_data：真实取样节点、平滑展示曲线及原图年化字段对照。图片修订与平滑说明.txt包含方法和口径。\n'
        '图20/21原Word只有目录，无法与不存在的原图逐字比对，已按现有补充图保留系列及文字。\n'
        '生成脚本：code/restyle_figures.py。\n',encoding='utf-8')

def verify():
    originals=json.loads((BASE/'source_reference/source_document.json').read_text())
    original_path=Path(originals['path'])
    assert sha(original_path if original_path.exists() else OUT/'source_reference/原始报告.docx')==originals['sha256']
    for p in (BASE/'data').glob('*'):
        if p.is_file():assert sha(p)==sha(OUT/'data'/p.name),p.name
    for p in (BASE/'tables').glob('*.csv'):assert sha(p)==sha(OUT/'tables'/p.name)
    assert sha(BASE/'实验表格汇总_截至20261031.xlsx')==sha(OUT/'实验表格汇总_截至20261031.xlsx')
    expected={14:(['Top-100（毛，零成本）','Top-100（净，单边 15bp）','万得全A'],[3]),
              15:(['毛超额（零成本）','净超额（单边 15bp）'],[2]),
              16:(['无摩擦 年化超额','有摩擦 年化超额'],[2]),
              17:(['PRIME（毛）','沪深300 指数'],[2,1]),18:(['PRIME（毛）','中证1000 指数'],[2,1]),
              19:(['全A Top100 有摩擦','沪深300增强','中证1000增强'],[3])}
    for no,(labels,counts) in expected.items():
        assert META[no]['labels']==labels and META[no]['series_per_panel']==counts
        assert FIGS[no].axes[0].get_legend_handles_labels()[1]==labels
        if no==16:assert len(FIGS[no].axes[0].containers)==2
        else:
            observed=[sum(len(line.get_xdata())>10 for line in ax.lines) for ax in FIGS[no].axes]
            assert observed==counts,(no,observed,counts)
    axes={14:['净值曲线（起点 1.0）'],15:['累计超额收益率 (%)'],16:['年化超额收益率 %'],
          17:['净值（起点 1.0）','累计超额收益率 (%)'],18:['净值（起点 1.0）','累计超额收益率 (%)'],19:['原表年化超额收益率 %']}
    for no,labs in axes.items():assert [ax.get_ylabel() for ax in FIGS[no].axes]==labs
    for p in (OUT/'figures').glob('*.png'):
        with Image.open(p) as im:im.verify()
    assert len(list((OUT/'figures').glob('*.png')))==21
    pd.DataFrame(AUDIT).to_csv(OUT/'display_data/平滑节点校验.csv',index=False,encoding='utf-8-sig')
    (OUT/'图形样式与文字核对.json').write_text(json.dumps(META,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame([{'图号':no,'标题':v['title'],'图内系列数':str(v['series_per_panel']),'图例':'; '.join(v['labels']),
                   '颜色':'; '.join(v['colors']),'文件':v['png'],'说明':v['note']} for no,v in sorted(META.items())]).to_csv(OUT/'图形逐项核对清单.csv',index=False,encoding='utf-8-sig')
    result=dict(status='PASS',numeric_data_unchanged=True,workbook_unchanged=True,original_word_unchanged=True,
                original_png_identical=[1,2,3,4,5,6,7,12,13],literal_labels_and_counts_checked=[14,15,16,17,18,19],
                no_original_figure_available=[20,21],interpolation='10-trading-day sampling + exact extrema/year boundaries + PCHIP',
                no_interpolation_overshoot=True,initial_and_terminal_values_unchanged=True,max_drawdown_of_nav_preserved=True,
                annual_label_figures_use_existing_annualized_column=[16,19])
    (OUT/'图片修订校验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False),flush=True)

def main():
    setup();nav=pd.read_csv(BASE/'data/daily_nav.csv',parse_dates=['date']).set_index('date')
    annual=pd.read_csv(BASE/'data/annual_statistics.csv');mon=pd.read_csv(BASE/'data/monthly_diagnostics.csv').set_index('month')
    diag=pd.read_csv(BASE/'data/daily_energy_diagnostics.csv');monthly=pd.read_csv(BASE/'data/monthly_returns.csv')
    daily_charts(nav);comparison_charts(annual,mon,diag,monthly);bonus_chart(nav);static_and_tables();write_documents();verify()
    for f in list(FIGS.values())+list(TABLE_FIGS.values()):plt.close(f)
    print('Restyled report ready:',OUT,flush=True)

if __name__=='__main__':main()

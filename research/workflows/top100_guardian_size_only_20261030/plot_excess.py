"""Three-strategy cumulative net excess chart; all series start at zero."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plot_helpers as ph

def add_excess_figure(p,keys,labels,colors):
    fig,ax=plt.subplots(figsize=(12.8,6.6))
    fig.subplots_adjust(left=.09,right=.89,bottom=.18,top=.83)
    fig.suptitle('Top100累计超额收益对比（扣费后）',x=.09,y=.96,ha='left',fontsize=17,fontweight='bold')
    fig.text(.09,.90,'基准：Wind全A    |    2021-01-04—2026-10-30',fontsize=10.5,color='#666666')
    wide=None
    offset={'original':12,'size_industry':-13,'size_only':0}
    for key in keys:
        g=p[p.strategy.eq(key)].sort_values('signal_date')
        dates=pd.to_datetime(['2021-01-04']+g.end_date.tolist())
        values=np.r_[0.,(g.net_nav-g.benchmark_nav)*100]
        if wide is None:wide=pd.DataFrame({'date':dates.strftime('%Y-%m-%d'),'benchmark_nav':np.r_[1.,g.benchmark_nav]})
        wide[key+'_net_nav']=np.r_[1.,g.net_nav]
        wide[key+'_cumulative_excess_pp']=values
        ph.smooth(ax,dates,values,labels[key],colors[key])
        ax.scatter(dates[-1],values[-1],s=22,color=colors[key],zorder=4)
        ax.annotate(f'{values[-1]:.2f}',(dates[-1],values[-1]),xytext=(10,offset[key]),textcoords='offset points',
                    color=colors[key],fontsize=10.5,fontweight='bold',ha='left',va='center',annotation_clip=False)
    ax.axhline(0,color=ph.GRAY,lw=.8,ls='--')
    ax.set_ylabel('累计超额收益（百分点）',labelpad=10);ax.legend(frameon=False,loc='upper left',fontsize=10)
    ax.margins(y=.13);ph.style(ax)
    fig.text(.09,.08,'累计超额 = 组合累计收益 − Wind全A累计收益；沿用原实验持有期复利口径。',fontsize=9,color='#666666')
    fig.text(.09,.045,'三组均通过相同Guardian筛选、100只等权、相同费用；平滑连接真实节点，不改变节点数值。',fontsize=9,color='#666666')
    wide.to_csv(ph.OUT/'data/cumulative_excess_nodes.csv',index=False)
    ph.figure(7,'三组累计超额收益对照',fig,'蓝色未中性化；绿色Guardian后市值＋行业中性化；红色Guardian后仅市值中性化。全部145期加起点共146个原始节点。')

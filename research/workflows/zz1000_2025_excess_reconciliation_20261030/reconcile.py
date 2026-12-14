"""Reconcile original cumulative NAV gaps, signal-year returns and calendar audit."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]

def main():
    paths={
        'periods':ROOT/'outputs/report_original3p27_20261030/data/zz1000_period_returns.csv',
        'annual':ROOT/'outputs/report_original3p27_20261030/data/annual_statistics.csv',
        'chart_nodes':ROOT/'outputs/report_original3p27_20261030/display_data/图18_真实取样节点.csv',
        'calendar_nav':ROOT/'outputs/zz1000_annual_audit_20261122/continuous_daily_nav.csv',
        'calendar_returns':ROOT/'outputs/zz1000_annual_audit_20261122/calendar_year_returns.csv',
    }
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    data={k:pd.read_csv(p,float_precision='round_trip') for k,p in paths.items()}
    f=data['periods'];g=f[f.signal_date.str.startswith('2025')].copy();before=f.iloc[g.index.min()-1];after=g.iloc[-1]
    assert len(g)==25 and g.holding_days.sum()==250
    annual=data['annual'].query("portfolio=='zz1000' and year==2025").set_index('kind')
    dates=pd.to_datetime([before.end_date]+g.end_date.tolist())
    bn=np.r_[before.benchmark_nav,g.benchmark_nav];br=float(np.prod(1+g.benchmark_return)-1)
    nodes=pd.DataFrame({'date':dates.strftime('%Y-%m-%d'),'benchmark_nav':bn})
    results=[];decomposition=[]
    for kind in ['gross','net']:
        pn=np.r_[before[kind+'_nav'],g[kind+'_nav']]
        r=float(np.prod(1+g[kind+'_return'])-1)
        assert abs(r-(pn[-1]/pn[0]-1))<1e-13
        assert abs(r-annual.loc[kind,'portfolio_return'])<1e-13
        assert abs(br-annual.loc[kind,'benchmark_return'])<1e-13
        gap=100*(pn-bn);reset=100*(pn/pn[0]-bn/bn[0])
        nodes[kind+'_nav']=pn;nodes[kind+'_cumulative_gap_pp']=gap;nodes[kind+'_rebased_excess_pp']=reset
        results.append(dict(basis='original_signal_year_2025',kind=kind,portfolio_return=r,benchmark_return=br,
                            excess_pp=100*(r-br),annualized_excess_pp=100*((1+r)**(252/250)-(1+br)**(252/250))))
        carry=(pn[0]-bn[0])*br*100;new=pn[0]*(r-br)*100
        assert abs((gap[-1]-gap[0])-(carry+new))<1e-11
        decomposition.append(dict(kind=kind,start_portfolio_nav=pn[0],start_benchmark_nav=bn[0],end_portfolio_nav=pn[-1],
            end_benchmark_nav=bn[-1],start_cumulative_gap_pp=gap[0],end_cumulative_gap_pp=gap[-1],
            change_cumulative_gap_pp=gap[-1]-gap[0],prior_gap_growth_pp=carry,current_underperformance_pp=new))
    saved=data['chart_nodes'].set_index('date')
    for row in nodes.itertuples():
        assert abs(saved.loc[row.date,'excess']-row.gross_cumulative_gap_pp)<1e-11
    nav=data['calendar_nav'].set_index('date');start=nav.loc['2024-12-31'];end=nav.loc['2025-12-31']
    calrow=data['calendar_returns'].query("scheme=='ex20' and year==2025").iloc[0]
    for kind in ['gross','net']:
        r=float(end['ex20_'+kind+'_nav']/start['ex20_'+kind+'_nav']-1)
        b=float(end.benchmark_nav/start.benchmark_nav-1)
        assert abs(r-calrow[kind])<1e-13 and abs(b-calrow.benchmark)<1e-13
        results.append(dict(basis='calendar_2025_continuous_account_audit',kind=kind,portfolio_return=r,
                            benchmark_return=b,excess_pp=100*(r-b),annualized_excess_pp=None))
    pd.DataFrame(results).to_csv(OUT/'收益口径对照.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(decomposition).to_csv(OUT/'累计超额变化分解.csv',index=False,encoding='utf-8-sig')
    nodes.to_csv(OUT/'2025信号组_原始绘图节点.csv',index=False,encoding='utf-8-sig')
    g.to_csv(OUT/'2025信号组_25期收益.csv',index=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,1,figsize=(12,8),sharex=True)
    fig.subplots_adjust(left=.10,right=.87,bottom=.17,top=.83,hspace=.28)
    fig.suptitle('中证1000：累计收益差上升，不等于本期收益率跑赢',x=.10,y=.96,ha='left',fontsize=16,fontweight='bold')
    fig.text(.10,.90,'原报告2025信号组的25期收益，使用同一组未平滑数据对照',fontsize=11,color='#666666')
    for ax,col,title in [(axs[0],'cumulative_gap_pp','延续2021起点：组合净值 − 基准净值'),
                         (axs[1],'rebased_excess_pp','本组起点重新归一：组合区间收益 − 基准区间收益')]:
        for kind,label,color in [('gross','毛口径','#2a78d6'),('net','扣费口径','#1baf7a')]:
            values=nodes[kind+'_'+col]
            ax.plot(dates,values,color=color,lw=1.8,marker='o',ms=2.7,label=label)
            ax.annotate(f'{values.iloc[-1]:+.2f} pp',(dates[-1],values.iloc[-1]),xytext=(8,0),textcoords='offset points',
                        color=color,va='center',fontsize=10,fontweight='bold',annotation_clip=False)
        ax.set_title(title,loc='left',fontsize=12);ax.set_ylabel('百分点');ax.grid(axis='y',color='#e4e7eb')
        ax.set_axisbelow(True);ax.legend(frameon=False,ncols=2,loc='upper left' if col=='cumulative_gap_pp' else 'lower left')
        ax.margins(x=.02,y=.20)
    axs[1].axhline(0,color='#8996a2',ls='--',lw=.8)
    axs[1].set_xticks(pd.to_datetime(['2025-01-15','2025-04-01','2025-07-01','2025-10-01','2026-01-15']))
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.text(.10,.095,'“2025”按信号年归组，最后一期结束于2026-01-15；图示不是2025自然年收益。',fontsize=9,color='#666666')
    fig.text(.10,.055,'进入本组前组合与基准净值不同，因此累计净值差的增量不等于本组的收益率差。原报告数据未改动。',fontsize=9,color='#666666')
    stem='中证1000_2025累计与区间超额口径对照'
    for ext in ['png','pdf','svg']:fig.savefig(OUT/(stem+'.'+ext),dpi=220,facecolor='white')
    plt.close(fig)
    summary=dict(status='PASS',original_report_unchanged=True,periods=25,holding_intervals=250,
        signal_start=g.signal_date.iloc[0],signal_end=g.signal_date.iloc[-1],first_buy=g.buy_date.iloc[0],last_end=g.end_date.iloc[-1],
        results=results,decomposition=decomposition,source_sha256=hashes,
        calendar_convention='Independent prior audit: replace old holdings on next execution, year-end close mark, calendar Dec31-to-Dec31; original fold overlaps not compounded twice.')
    for k,p in paths.items():assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[k]
    (OUT/'核对摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (OUT/'口径说明.txt').write_text(
        '原图18是自2021起算的组合毛净值减基准净值，单位应为百分点。累计差的增量不等于年度收益率差。\n'
        '原表6的2025行是信号年扣费区间超额−2.733878个百分点；原图19是该组按252/250年化后的净超额−2.763973个百分点。\n'
        '原2025信号组从2025-01-02至2025-12-29，首期2025-01-03买入，末期2026-01-15结束，且沿用原跨fold区间重叠。不能称为2025自然年收益。\n'
        '此前连续账户审计以新信号执行时替换旧仓，并在2024-12-31和2025-12-31收盘估值，2025年净收益29.1046%、基准27.4865%、净超额+1.6181个百分点。\n'
        '该连续账户结果与保留原持有期复利的3.27延长版采用不同的跨年及资金时间线口径，不可只替换一个年度数字而维持原累计曲线。\n'
        '本文件夹只做核对及解释，没有修改原Word、曲线或结果。\n')
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.DataFrame(decomposition).to_string(index=False))
    print('Reconciliation PASS; source files unchanged.')

if __name__=='__main__':main()

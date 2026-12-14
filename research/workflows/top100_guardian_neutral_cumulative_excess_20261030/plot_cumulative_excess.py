"""Two-strategy cumulative excess chart, using frozen period-end net NAVs."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.interpolate import PchipInterpolator

OUT=Path(__file__).resolve().parents[1]
SOURCE=OUT.parent/'top100_guardian_then_neutral_20261030/data/period_returns.csv'
STEM='Top100累计超额收益_Guardian后中性化与未中性化_截至20261030'

def main():
    source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    data=pd.read_csv(SOURCE,float_precision='round_trip')
    old=data[data.strategy.eq('original')].sort_values('signal_date').reset_index(drop=True)
    new=data[data.strategy.eq('neutral_after')].sort_values('signal_date').reset_index(drop=True)
    assert len(old)==len(new)==145
    assert old[['signal_date','buy_date','end_date']].equals(new[['signal_date','buy_date','end_date']])
    assert np.array_equal(old.benchmark_nav,new.benchmark_nav)
    assert old.end_date.iloc[-1]=='2026-10-30'
    assert old.end_date.is_monotonic_increasing and old.end_date.is_unique
    for g in [old,new]:
        assert np.allclose(np.cumprod(1+g.net_return),g.net_nav,rtol=0,atol=1e-13)
        assert np.allclose(np.cumprod(1+g.benchmark_return),g.benchmark_nav,rtol=0,atol=1e-13)
    original_nav=np.r_[1.,old.net_nav];neutral_nav=np.r_[1.,new.net_nav];benchmark_nav=np.r_[1.,old.benchmark_nav]
    # Difference of cumulative returns = difference of NAVs when both start at 1.
    original_excess=(original_nav-benchmark_nav)*100
    neutral_excess=(neutral_nav-benchmark_nav)*100
    dates=pd.to_datetime(['2021-01-04']+old.end_date.tolist())
    chart=pd.DataFrame({'日期':dates.strftime('%Y-%m-%d'),'未中性化_扣费净值':original_nav,
        'Guardian后中性化_扣费净值':neutral_nav,'Wind全A_基准净值':benchmark_nav,
        '未中性化_累计超额_百分点':original_excess,'Guardian后中性化_累计超额_百分点':neutral_excess})
    chart.to_csv(OUT/'累计超额收益_原始节点.csv',index=False,encoding='utf-8-sig')
    data[data.strategy.isin(['original','neutral_after'])].to_csv(OUT/'source_period_returns.csv',index=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Noto Sans CJK SC','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(12.8,6.6))
    fig.subplots_adjust(left=.09,right=.89,bottom=.19,top=.84)
    fig.suptitle('Top100累计超额收益对比（扣费后）',x=.09,y=.96,ha='left',fontsize=17,fontweight='bold')
    fig.text(.09,.90,'基准：Wind全A    |    2021-01-04—2026-10-30',fontsize=10.5,color='#666666')
    x=mdates.date2num(dates);xx=np.unique(np.r_[np.linspace(x[0],x[-1],6000),x])
    diagnostics=[]
    series=[('未中性化（Guardian → Top100）',original_excess,'#2a78d6',5),
            ('Guardian后中性化（Guardian → 中性化 → Top100）',neutral_excess,'#1baf7a',-6)]
    for label,y,color,dy in series:
        fit=PchipInterpolator(x,y);yy=fit(xx)
        err=float(abs(fit(x)-y).max());assert err<1e-10
        bins=np.clip(np.searchsorted(x,xx,side='right')-1,0,len(x)-2)
        assert (yy>=np.minimum(y[bins],y[bins+1])-1e-10).all()
        assert (yy<=np.maximum(y[bins],y[bins+1])+1e-10).all()
        ax.plot(xx,yy,label=label,color=color,lw=2.0)
        ax.scatter(x[-1],y[-1],s=24,color=color,zorder=4)
        ax.annotate(f'{y[-1]:.2f}',xy=(x[-1],y[-1]),xytext=(10,dy),textcoords='offset points',
                    ha='left',va='center',color=color,fontweight='bold',fontsize=11,annotation_clip=False)
        diagnostics.append({'series':label,'nodes':len(x),'max_node_error':err,'interval_overshoot':False,'final_excess_pp':float(y[-1])})
    ax.axhline(0,color='#8996a2',ls='--',lw=.85,zorder=0)
    ax.set_ylabel('累计超额收益（百分点）',labelpad=10)
    ax.xaxis.set_major_locator(mdates.YearLocator());ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(pd.Timestamp('2020-12-15'),pd.Timestamp('2026-11-15'))
    ax.grid(axis='y',color='#e4e7eb',lw=.8);ax.set_axisbelow(True);ax.margins(y=.12)
    for side in ['left','bottom']:ax.spines[side].set_color('#aaaaaa')
    ax.legend(loc='upper left',frameon=False,fontsize=10)
    fig.text(.09,.087,'累计超额 = 组合累计收益 − Wind全A累计收益；沿用原实验持有期复利口径。',fontsize=9,color='#666666')
    fig.text(.09,.048,'曲线平滑连接全部真实期末节点，不改变节点数值；两组均为100只等权、相同费用。',fontsize=9,color='#666666')
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{STEM}.{ext}',dpi=240,facecolor='white')
    plt.close(fig)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_hash
    validation={'status':'PASS','source':str(SOURCE),'source_sha256':source_hash,'periods':145,'cutoff':'2026-10-30',
        'formula':'100 * (portfolio net NAV - Wind A NAV); percentage points',
        'series':diagnostics,'neutral_minus_original_final_pp':float(neutral_excess[-1]-original_excess[-1])}
    (OUT/'校验结果.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
    (OUT/'图表说明.txt').write_text(
        '比较原版未中性化Top100与Guardian后中性化Top100，均扣费、100只等权，基准Wind全A。\n'
        '累计超额为组合累计收益减基准累计收益，等于净值之差，图中换算为百分点；不是净值比值减一，也不是逐期超额收益再复利。\n'
        '沿用原3.27实验的145期持有期复利，保留五处历史重叠区间，并非连续逐日净值。\n'
        '以2021-01-04零超额为起点，随后145个实际期末节点，最后结算至2026-10-30。\n'
        'PCHIP仅作视觉连接，不改变节点，且无区间过冲；CSV保存全部146个原始节点。\n'
        f'期末累计超额：未中性化{original_excess[-1]:.6f}个百分点，Guardian后中性化{neutral_excess[-1]:.6f}个百分点。\n')
    print(json.dumps(validation,ensure_ascii=False,indent=2))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    main()

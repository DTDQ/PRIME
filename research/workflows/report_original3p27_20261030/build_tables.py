from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[1]
PCT=lambda v,n=2:f'{v*100:.{n}f}%'
PP=lambda v:f'{v*100:+.2f}'
YR=lambda y:str(y) if y!=2026 else '2026截至10/30'

def main():
    full=pd.read_csv(OUT/'data/full_sample_statistics.csv');annual=pd.read_csv(OUT/'data/annual_statistics.csv');monthly=pd.read_csv(OUT/'data/monthly_returns.csv')
    diag=pd.read_csv(OUT/'data/daily_energy_diagnostics.csv');diag['month']=diag.date.str[:7]
    ic=json.loads((OUT/'data/ic_summary.json').read_text());anchor=json.loads((OUT/'data/legacy_anchor_check.json').read_text())
    fs=lambda p,k:full[(full.portfolio==p)&(full.kind==k)].iloc[0]
    ann=lambda p,k:annual[(annual.portfolio==p)&(annual.kind==k)].sort_values('year')
    tables={};manifest=[]
    yearnote='按信号年归组、持有期收益复利；跨年持有期完整归入信号年。2026截至10月30日。与自然年连续账户口径不同。'
    risknote='回撤、波动和信息比按持有期末节点计算；年化使用252÷平均实际持有交易间隔。期末节点回撤不能代表期间逐日风险。'
    def table(no,title,df,note):
        stem=f'表{no:02d}_{title}';df.to_csv(OUT/'tables'/f'{stem}.csv',index=False,encoding='utf-8-sig');tables[no]=(title,df,note)
        manifest.append(dict(type='表',number=no,title=title,png=f'tables/{stem}.png',status='原版持有期口径延长',note=note,原文标题=title))
    setup=[['回测范围','历史139期原样保留；追加6期，末期按2026-10-30收盘价估值。'],
           ['模型与重训','ext16_2101，年度扩展窗；2026年延长使用已保存fold6及Guardian持仓，不重训。'],
           ['模型实现','103个特征；三编码器均读取全部特征，MLP聚合，配置ic+free。'],
           ['全A组合','Guardian后Top100等权；每期100只，合计145期；基准为Wind全A（881001.WI）。'],
           ['历史复利锚点','原版139期毛净值3.271233、扣费2.510826，最后结算2026-08-05。'],
           ['计费与调仓','每期净收益=毛收益−0.003×原方法单边换手率。全A按新旧等权名单重合度；指数域按漂移权重。'],
           ['指数代理组合','沿用原ex20：市值分层后剔除末20%，按流通A股市值加权；沪深300/中证1000为代理域。'],
           ['统计与显示','按原持有期复利，历史5处跨折重叠保留。累计超额曲线=组合净值−基准净值；图19直线连接。']]
    table(1,'实验设置与比较对象',pd.DataFrame(setup,columns=['项目','本次计算口径']),
          '本版延长3.27对应的原实验；原139期收益和历史指数ex20逐期序列不改写。旧Word标示7月31日，实际原终值包含8月5日结算。')
    g,n=fs('all_a','gross'),fs('all_a','net');periods=pd.read_csv(OUT/'data/all_a_period_returns.csv');turn=periods.turnover.mean()
    rows=[['RankIC',PCT(ic['rank_ic_mean']),PCT(ic['rank_ic_mean'])],['ICIR',f"{ic['icir']:.3f}",f"{ic['icir']:.3f}"],
          ['IC胜率',PCT(ic['ic_win_rate'],1),PCT(ic['ic_win_rate'],1)],['年化超额（百分点）',PP(g.annual_excess_pp),PP(n.annual_excess_pp)],
          ['年化收益',PCT(g.annual_return),PCT(n.annual_return)],['最大回撤',PCT(g.mdd),PCT(n.mdd)],
          ['每次平均单边换手率',PCT(turn,1),PCT(turn,1)],['累计收益',PCT(g.cumulative_return),PCT(n.cumulative_return)],
          ['累计超额（收益差）',PCT(g.excess_pp),PCT(n.excess_pp)]]
    table(2,'全A无摩擦与有摩擦组合的核心指标',pd.DataFrame(rows,columns=['指标','无摩擦（毛）','有摩擦（净）']),
          f'原版毛净值3.271233延长至{1+g.cumulative_return:.6f}，扣费净值为{1+n.cumulative_return:.6f}。'+risknote+
          f"\nIC沿用同一冻结模型已复核的日序列，标签成熟至{ic['last_date']}，共{ic['n_dates']}日；未沿用原文无法在该冻结得分中复现的11.47%。")
    for no,kind,label in [(3,'gross','无摩擦'),(4,'net','有摩擦')]:
        a=ann('all_a',kind)
        df=pd.DataFrame({'年份':[YR(y) for y in a.year],'区间超额(pp)':[PP(x) for x in a.excess_pp],'最大回撤':[PCT(x) for x in a.mdd],
                         '信息比':[f'{x:.2f}' for x in a.information_ratio],'区间收益':[PCT(x) for x in a.portfolio_return],'年化波动':[PCT(x) for x in a.volatility]})
        table(no,f'全A{label}组合的年度超额与回撤',df,yearnote+'\n'+risknote)
    for no,key,label in [(5,'hs300','沪深300'),(6,'zz1000','中证1000')]:
        a=ann(key,'net');f=fs(key,'net')
        rows=[[YR(r.year),PCT(r.portfolio_return),PCT(r.benchmark_return),PP(r.excess_pp),PCT(r.relative_mdd)] for r in a.itertuples()]
        rows.append(['全期年化',PCT(f.annual_return),PCT(f.benchmark_annual_return),PP(f.annual_excess_pp),PCT(f.relative_mdd)])
        table(no,f'{label}指数代理增强年度统计',pd.DataFrame(rows,columns=['年份','组合净收益','基准收益','超额(pp)','相对回撤']),
              yearnote+'\n原ex20市值代理；相对回撤采用净值比的持有期节点回撤，末行回撤为全期实际值。')
    rows=[]
    for key,label,benchmark in [('all_a','全A Top100','万得全A'),('hs300','沪深300代理','沪深300'),('zz1000','中证1000代理','中证1000')]:
        f=fs(key,'net');rows.append([label,benchmark,PP(f.annual_excess_pp),PCT(f.mdd),PCT(f.relative_mdd)])
    table(7,'不同投资域的比较口径与更新结果',pd.DataFrame(rows,columns=['投资域','比较基准','年化净超额(pp)','组合最大回撤','相对最大回撤']),
          '统一为持有期复利及原计费方法。全A为Guardian后Top100；指数域为原市值代理ex20，非约束优化或真实成分指增。')
    d26=diag[diag.date.str.startswith('2026')];group=d26.groupby('month')
    mon=group[['ic_score','ic_bull','ic_bear','ic_fric','alpha','beta','gamma']].mean();mon['ic_days']=group.ic_score.count();mon['coefficient_days']=group.alpha.count();mon['gamma_sd']=group.gamma.std()
    mr=monthly.query("portfolio=='all_a' and kind=='net'").set_index('month')
    mon=mon.join(mr[['portfolio_return','benchmark_return','excess_pp']]);assert not mon.excess_pp.isna().any()
    mon.to_csv(OUT/'data/monthly_diagnostics.csv')
    df=pd.DataFrame({'月份':mon.index,'IC天数':mon.ic_days,'Score IC':[PCT(v) for v in mon.ic_score],
                     '−Bull IC':[PCT(v) for v in mon.ic_bull],'−Bear IC':[PCT(v) for v in mon.ic_bear],'−Fric IC':[PCT(v) for v in mon.ic_fric],'净月度超额(pp)':[PP(v) for v in mon.excess_pp]})
    table(8,'2026年月度Score及分能量RankIC与超额',df,
          '收益按信号月归属后复利，完整计入跨月持有期；10月末期仅估值至10月30日。图20纵轴据此标为“信号月超额”。\n10月IC仅含至10月15日的成熟10日标签；三个负能量IC用于单变量诊断，不等于MLP边际贡献。')
    base=diag[diag.date.str.startswith('2025')][['alpha','beta','gamma']].mean()
    rows=[['2025均值',str(int(diag.date.str.startswith('2025').sum())),f'{base.alpha:.4f}',f'{base.beta:.4f}',f'{base.gamma:.4f}',f'{base.gamma*.5:.4f}','—']]
    for month,r in mon.iterrows():rows.append([month,str(int(r.coefficient_days)),f'{r.alpha:.4f}',f'{r.beta:.4f}',f'{r.gamma:.4f}',f'{r.gamma*.5:.4f}',f'{r.gamma_sd:.4f}'])
    table(9,'宏观网络能量系数的月度变化',pd.DataFrame(rows,columns=['月份','系数天数','α(Bull)','β(Bear)','γ(Friction)','λγ(λ=0.5)','γ月内标准差']),
          '同一冻结模型的日系数按月平均，2025采用fold5，2026采用fold6；系数与收益统计方法无关，因此复用已验证序列。\n跨年变化包含年度模型更换影响；系数大小不等同于收益贡献。')
    prior=pd.read_csv(OUT/'source_reference/上一版图表替换清单.csv');figs=prior[prior.type=='图'].copy()
    figs['status']='原版持有期延长/原图式复用';figs['note']='具体口径见本版图形逐项核对清单与计算口径说明。'
    pd.concat([pd.DataFrame(manifest),figs],ignore_index=True).to_csv(OUT/'source_reference/上一版图表替换清单.csv',index=False,encoding='utf-8-sig')
    with pd.ExcelWriter(OUT/'实验表格汇总_截至20261030.xlsx',engine='openpyxl') as writer:
        for no,(title,df,note) in tables.items():df.to_excel(writer,sheet_name=f'表{no:02d}_{title}'[:31],index=False)
        full.to_excel(writer,sheet_name='精确_全期指标',index=False);annual.to_excel(writer,sheet_name='精确_信号年指标',index=False)
        monthly.to_excel(writer,sheet_name='精确_信号月指标',index=False);periods.to_excel(writer,sheet_name='全A_145期明细',index=False)
        for sh in writer.book:
            from openpyxl.styles import Font,PatternFill,Alignment
            sh.freeze_panes='B2'
            for cell in sh[1]:cell.fill=PatternFill('solid',fgColor='BF211A');cell.font=Font(color='FFFFFF',bold=True)
            for column in sh.columns:
                width=min(65,max(12,max(len(str(c.value or '')) for c in column)+3));sh.column_dimensions[column[0].column_letter].width=width
            for row in sh.iter_rows(min_row=2):
                for cell in row:cell.alignment=Alignment(vertical='top',wrap_text=True)
    notes=[
      '本版明确采用原3.27实验的持有期复利口径。冻结139期毛、净收益原样保留，2026-08-05节点分别为3.271233346048和2.510826421971，再追加既有6期持仓。该139期历史序列并未因本次制图、数据清理或调度修复而改变。',
      '旧Word写20260731，实际原末期为7月21日信号、7月22日买入、8月5日结算。本版将曲线节点画在结算/估值日，明确标识8月5日原版锚点；全版截止为2026-10-30。',
      '历史5处跨年度fold持有期重叠随原实验保留，故本版是原实验序列的延长，不能与上一版连续账户净值直接比较，也不能将原版期末节点回撤当作逐日回撤。',
      '新增5个完整持有区间分别为8/5—8/19、8/19—9/2、9/2—9/16、9/16—9/30、9/30—10/21；收益按复权VWAP计算。9/16—9/30因假期实际为9个交易日，沿用原已保存调仓日期，不向后推到10/8。',
      '最后一期10月20日信号、10月21日VWAP买入，原计划11月4日结算；本版只使用10月30日复权收盘价估值，实际持有间隔7个交易日，不读取11月价格。七个追加取价日期的原数据库快照已随包保存，与本地对应行情校验一致。',
      '全A每期100只等权，换手按原方法1−新旧名单重合数/100；指数ex20沿用原139期收益及成本，新增期按上期收益漂移后的权重计算换手。净收益=毛收益−0.003×单边换手率。',
      '年化收益=持有期复利净值^(252/持有交易间隔总和)−1。历史139期沿用原139×10日，追加期按实际10、10、10、9、10、7日计算，总计1446日；该统计暴露天数会含旧跨折重叠，并非自然连续账户的独立交易日数。波动和信息比按原持有期公式，以平均实际间隔折算年化。',
      '逐年/逐月按信号日所属年/月归组，跨年或跨月的完整持有期收益计入信号年/月。年度/区间超额为组合复利收益减基准复利收益，年化超额为两者CAGR之差。图15、17、18累计超额恢复原版净值差，等于累计收益差；相对回撤仍采用净值比计算。',
      '指数域延续原市值代理ex20：按Barra size分层、剔除末20%后市值加权。图13保留原Word优化示意作为方法参考；本次表5—7及图17—19不代表运行该约束优化器，也不是真实历史指数成分增强。中证500单独放在bonus。',
      'IC与能量诊断采用同一冻结checkpoint和已校验日得分序列；不因持有期复利口径而重新训练。IC共1399日，成熟信号截止2026-10-15、10日标签截止10月30日。原文11.47%与冻结得分不一致，表2使用可复现的10.292771%。',
      '原模型历史可交易状态、宏观/基本面发布时点和修订数据等既有局限保留。本次任务是原实验延长与图表更新，未重新开展无前视审计。',
      '图形颜色、图例、标的数量与原Word保持；净值和月度诊断以PCHIP平滑连接所有真实节点，指标仍用未平滑数据计算。图19按用户要求为2021—2026六个点的直线折线，不做插值。图20原文无正文图片，本版仅将“自然月超额”改为与本版计算一致的“信号月超额”。'
    ]
    (OUT/'计算口径说明.txt').write_text('\n\n'.join(notes)+'\n')
    summary=dict(cutoff='2026-10-30',experiment='ext16_2101 original 3.27 continuation',anchor=anchor,ic=ic,full_sample=full.to_dict('records'),n_tables=9,n_figures=21)
    (OUT/'结果摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (OUT/'校验结果.json').write_text(json.dumps({'status':'DATA_READY','legacy_anchor':anchor},ensure_ascii=False,indent=2))
    pd.read_csv(OUT/'data/period_nav.csv').to_csv(OUT/'data/图14_15_17_18_持有期曲线源数据.csv',index=False,encoding='utf-8-sig')
    annual.to_csv(OUT/'data/图16_19_年度源数据.csv',index=False,encoding='utf-8-sig');mon.to_csv(OUT/'data/图20_21_月度源数据.csv',encoding='utf-8-sig')
    print('Prepared 9 tables, workbook and report notes',flush=True)

OLD=ROOT/'outputs/report_experiments_20261031'
if __name__=='__main__':main()

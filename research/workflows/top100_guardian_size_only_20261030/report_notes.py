"""Interpretation and precise methodology for the size-only experiment."""
def make_notes(s,avg,latest,reg,ia,last):
    pct=lambda x:f'{100*x:.2f}%'
    orig=s.loc['original','net'];joint=s.loc['size_industry','net'];size=s.loc['size_only','net'];sens=s.loc['size_sensitivity','net']
    return [
        '新增实验：原始Score → 固定原Guardian通过名单 → 仅回归ln总市值 → 按残差选前100只 → 每只1%等权。与原版未中性化、Guardian后市值＋行业联合中性化比较，均截至2026-10-30，共145期。两种中性化均在相同Guardian通过池内拟合。',
        f'仅市值中性化的扣费净值{size.final_nav:.6f}，年化收益{pct(size.annual_return)}；未中性化为{orig.final_nav:.6f}、{pct(orig.annual_return)}，市值＋行业中性化为{joint.final_nav:.6f}、{pct(joint.annual_return)}。仅市值版本收益介于另外两版之间，但最大期末节点回撤为{pct(-size.max_drawdown)}，大于未中性化的{pct(-orig.max_drawdown)}和联合中性化的{pct(-joint.max_drawdown)}，未形成全面改善。',
        f'仅市值版本毛净值{s.loc[("size_only","gross"),"final_nav"]:.6f}，接近原版{s.loc[("original","gross"),"final_nav"]:.6f}。平均单边换手为{pct(size.average_turnover)}，原版为{pct(orig.average_turnover)}。扣费表现还受各期换手与收益路径共同影响，不能只比较毛收益终值。data/cost_diagnostic.csv额外保存将仅市值版本每期费用替换为原版同期费用的诊断结果，该假设不是可执行的额外策略。',
        f'有效143期市值截面中，各期持仓市值中位数的平均值依次为：原版{avg.loc["original","median_cap_yi"]:.2f}亿元、联合中性化{avg.loc["size_industry","median_cap_yi"]:.2f}亿元、仅市值{avg.loc["size_only","median_cap_yi"]:.2f}亿元。低于50亿元的平均权重依次为{pct(avg.loc["original","lt50_weight"])}/{pct(avg.loc["size_industry","lt50_weight"])}/{pct(avg.loc["size_only","lt50_weight"])}；最小20%股票的平均权重依次为{pct(avg.loc["original","bottom20_weight"])}/{pct(avg.loc["size_industry","bottom20_weight"])}/{pct(avg.loc["size_only","bottom20_weight"])}。不同市值指标的变化方向并不完全相同，最终Top100仍有小市值偏向。',
        f'145期平均行业偏离总量（相对原合格股票池等权）为：原版{pct(ia.loc["original","industry_active_share"])}、联合中性化{pct(ia.loc["size_industry","industry_active_share"])}、仅市值{pct(ia.loc["size_only","industry_active_share"])}。仅市值版的行业偏离接近原版；移除行业哑变量后，没有对行业得分均值施加归零约束。',
        f'最新信号日{last}，仅市值版持仓市值中位数{latest.loc["size_only","median_cap_yi"]:.2f}亿元，低于50亿元权重{pct(latest.loc["size_only","lt50_weight"])}，最小20%权重{pct(latest.loc["size_only","bottom20_weight"])}。这是当次调仓目标，不能用最新一期替代全历史市值判断；其行业偏离为{pct(latest.loc["size_only","industry_active_share"])}。',
        '回归方程为 Score_i,t = α_t + β_t×ln(总市值_i,t) + ε_i,t。每个调仓日只使用当期Guardian通过股票，以每只股票相同权重做OLS。设计矩阵仅包含截距和ln市值两列，不含行业哑变量、不做行业内去均值、不添加交互项、其他风格或正则化。β逐期估计，可正可负；它不是固定地惩罚大市值或小市值股票。',
        '实现中仅为数值稳定，在当期通过池内中心化并标准化ln市值，残差等价于直接使用ln市值。原始Score不缩尾、不做行业内标准化。Guardian通过名单、概率及模型参数均冻结，残差不反馈给Guardian。按残差降序、代码升序取100只，等权，不设置市值分组配额或行业配额。',
        f'145期最大|残差与ln市值相关系数|为{reg.residual_lncap_corr.abs().max():.2e}，设计矩阵秩始终为2；另用β=Cov(ln市值,Score)/Var(ln市值)的标量公式独立复核残差和全部持仓。行业残差均值没有被约束为零，本次各期最大行业均值绝对值的平均为{reg.max_industry_residual_mean.mean():.6f}。',
        f'仅市值版与原版每期平均重合{reg.original_size_only_overlap.mean():.2f}只，与联合中性化平均重合{reg.size_industry_overlap.mean():.2f}只。OLS中性是整个通过池的线性性质，残差最高100只是非线性尾部筛选，仍可重新产生市值和行业权重偏离；本实验没有声称最终组合严格中性。',
        '回归使用信号日总市值字段tot_share_cap，单位元；图表换算亿元。行业沿用项目既有中信分类映射和第一个有效标记，仅用于联合中性化对照与行业暴露分析。市值分位和行业偏离的主参照统一为原合格股票池等权，另列Guardian通过池等权，均不等同于Wind全A指数实际权重。',
        f'2026-06-23与2026-07-21的市值字段存在已确认的股价/股本不一致。主回测保留原字段以隔离回归变量变更；市值汇总剔除这两期，共143期，图中留空，收益和行业统计保留145期。附加敏感性仅在两天用同日总股本×收盘价重新回归选股并重算后续换手，扣费净值{sens.final_nav:.6f}、年化{pct(sens.annual_return)}，未改变比较结论。',
        '收益保留原3.27实验的持有期复利口径与五处跨折/跨年区间重叠，非连续逐日净值。前139期使用冻结个股float32标签，追加六期沿用原结算日期和复权VWAP，最后一期2026-10-21买入、10-30复权收盘估值。原139期毛净值3.271233实际结算于2026-08-05。原版及联合中性化精确逐期结果保持不变。',
        '单边换手=1−相邻期持仓重合数/100，首期100%；扣费收益=毛收益−0.003×单边换手。总持有间隔1446，年化采用252/1446；逐年按信号年归组，2026截至10月30日。累计超额为组合净值减Wind全A净值；年化超额为两者各自年化收益之差。最大回撤仅按期末节点计算。',
        '回归本身只拟合原始Score与当期市值，不使用未来收益。原始样本的未来标签可用性、次日涨停检查及数据时点/修订限制随旧实验保留，本次没有重新进行全流程前视审计。',
        '全部指标使用未平滑数据。曲线以PCHIP连接真实节点，节点误差为零、不产生区间过冲，市值异常日期不跨缺口插值。模型、原实验、既有Word和定时任务均保持原状态；本文件夹为独立补充实验。',
    ]

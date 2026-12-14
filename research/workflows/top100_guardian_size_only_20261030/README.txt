Python 3.11+；绘图需要 Noto Sans CJK SC 字体。
依次执行：
  python run_experiment.py
  python validate.py
  python build_report.py
  python validate_delivery.py
输入均保存于data与source_reference，无需重新训练或访问数据库。
run_experiment.py中的regression函数仅含截距与ln总市值，行业仅用于暴露统计。
原版与市值＋行业版为冻结对照。新版本每期Guardian通过名单相同，残差Top100等权。
费用诊断为保持新毛收益、替换为原版同期费用的反事实计算，不是可交易策略。

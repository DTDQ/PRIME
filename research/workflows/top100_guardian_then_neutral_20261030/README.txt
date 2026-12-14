Python 3.11+；绘图需要系统字体 Noto Sans CJK SC。
在同目录执行：
  python run_experiment.py
  python validate.py
  python build_report.py
  python validate_delivery.py
输入均位于相邻data和source_reference文件夹，无需访问数据库或重新训练。
common.py的OLS与收益统计函数复用上一版；新增版仅将OLS输入限制为固定Guardian通过池。

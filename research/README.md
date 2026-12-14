# 研究源码归档

这里保存截至 2026-10-30 的实验补全、三种中性化比较、Word 图表和 Excel 过程表源码。源码从原 `outputs/*/code/` 收集，按原工作流命名；内容完全一致的文件只保存一份，映射及 SHA-256 在 `manifest.json`。

`prime/` 和 `scripts/` 是维护中的模型与生产入口。本目录是历史实验快照，按各自的历史口径保留，不作为新的线上部署配置。

## 恢复使用

历史脚本通过文件位置查找相邻的 `data/` 和 `source_reference/`。因此不要直接在 `research/workflows/` 执行；先恢复原来的源码路径：

```bash
python scripts/restore_research_code.py --list
python scripts/restore_research_code.py --all --dry-run
python scripts/restore_research_code.py --all
python -m pip install -r requirements-research.txt
```

也可以用 `--workflow top100_guardian_size_only_20261030` 单独恢复一个工作流。工具先核对所有校验和及路径，再写入缺失文件；遇到已有内容不一致的文件会退出，不覆盖本地修改。恢复不会运行实验或连接外部服务。

GitHub 只包含源码。复算前还需单独恢复对应的 `data/`、`results/`、`outputs/*/data/`、`outputs/*/source_reference/`、原始 Word 和模型文件；**仅克隆仓库不能复原这些数据及交付文件**。数据库接口和凭证也不随源码发布。各工作流中的校验器依赖历史输入和相邻工作流，请按原目录恢复。

## 工作流

| 工作流 | 内容 |
| --- | --- |
| `prime_output_202608_202610_bundle` | 固定模型增量推理及原实验工具；与主代码相同的文件复用现有源码 |
| `report_experiments_20261031`、`report_experiments_20261031_wordstyle` | 连续账户口径报告、原始 Score 诊断和图形样式；与下述持有期口径不同 |
| `report_original3p27_20261030` | 原 3.27 版本补全及沪深300、中证1000指数代理结果 |
| `top100_size_industry_neutral_20261030` | 全池市值行业中性化后再进行 Guardian 筛选 |
| `top100_guardian_then_neutral_20261030` | Guardian 后市值行业中性化 |
| `top100_guardian_size_only_20261030` | Guardian 后仅市值中性化及三组比较 |
| `report_top100_neutral_update_20261030`、`report_top100_size_only_update_20261030` | 对应中性化版本的 Word 图表更新 |
| `top100_guardian_neutral_cumulative_excess_20261030` | 中性化与未中性化累计超额比较 |
| `four_charts_excel_plotdata_20261030` | 四张图的完整平滑绘图点、CSV 和 Excel 图表 |
| `top100_size_distribution_process_20261030` | 市值分布逐股、逐期计算过程与 Excel 公式 |
| `zz1000_2025_excess_reconciliation_20261030` | 2025 年累计超额与年度超额口径核对 |
| `excess_return_two_year_example` | 两年示例及 PDF 说明 |

尚未完成的旧 CSV 导出尝试和未生成的持仓/RankIC 工作簿不列入已完成的归档工作流。

## 指标口径

- 原版补全与中性化比较采用持有期复利，延续历史区间重叠；年度分组按信号年。自然年连续账户审计使用另一组入口，结果不能混用。
- 年化超额是组合与基准分别年化后的差；累计超额图使用两条归一化净值之差。表格中的原始 Score RankIC 不等同于中性化残差 RankIC。
- 仅市值中性化是在 Guardian 通过池内回归 `Score ~ 截距 + ln总市值`，按残差选 100 只等权；最终组合没有严格的市值权重中性约束。
- 市值历史平均使用 143 个有效截面，排除 2026-06-23、2026-07-21；全部 145 期持仓和收益另行保留。市值取信号日观察值。
- 平滑曲线中的插值点只用于展示。四图导出保存 5,144 个展示点，146 个真实节点包含在内，不能将插值点当作新的日收益观测。

## 本地清空与恢复

清空项目目录会同时移除不在 Git 中的约 30 GB 本地资产。Git 推送只备份源码；应单独确认数据、模型、报告和私有配置的保留方式。删除项目后还需要移除或停用指向该目录的 cron 条目，迁移恢复后再按 `docs/scheduler.md` 安装。

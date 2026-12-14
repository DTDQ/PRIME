# PRIME A 股选股与定时推理

本仓库实现 PRIME 能量模型、A 股数据处理、滚动训练、持仓审计，以及固定模型的定时推理和组合上传。代码与本地数据分开管理；GitHub 只保存源码、测试、配置示例和使用说明。

## 当前运行版本

现用实验为 `ext16_2101`：103 个输入特征、全 A 股票池、Risk Guardian 风险过滤后选取 Top-100 等权组合，每 10 个 A 股交易日形成一期信号。线上推理恢复固定的 `fold6.pt` 和 Guardian 缓存，不自动重训。

当前 checkpoint 开启 `all_features=True` 和 `agg_mlp=True`，三个编码器分别读取全部 103 个特征，最后通过 MLP 聚合加权能量。因此解释该版本的分数时，应使用实际网络输出，不能套用默认配置的线性能量公式。特征名称、顺序及标准化必须与 checkpoint 保持一致。

历史训练及审计依赖本地 `data/prime_panel_ext16.npz`、`results/ext16_2101/` 和 `data/universe16/`。不同持有期及旧版面板暂时保留在本机；它们不等同于重复数据。

## 目录

| 路径 | 用途 |
| --- | --- |
| `prime/` | 特征、数据集、能量网络、损失、Guardian、训练和回测 |
| `scripts/fetch_*.py` | 日频源表与宏观数据拉取 |
| `scripts/build_prime_panel.py`、`extend_panel.py` | 基础与扩展特征面板 |
| `scripts/walkforward.py`、`run_prime.py` | 滚动训练与基础实验入口 |
| `scripts/infer_ext16_2101.py` | 固定模型增量推理 |
| `scripts/run_omniprime_schedule.py`、`.sh` | 调度、补跑、校验、上传与回执确认 |
| `scripts/analyze_holding_market_caps.py` | 持仓市值分析 |
| `scripts/audit_index_annual.py`、`plot_audited_index_excess.py` | 三个投资域的逐年收益审计与超额曲线 |
| `scripts/build_index_universe.py` | 基于市值排名构造投资域代理 |
| `scripts/export_ext16_rankings.py` | 现用实验的排名与持仓导出 |
| `tests/` | 调度日期、补数边界、重试和上传保护的回归测试 |
| `config/omniprime.example.json` | 不含账号密钥的本地配置示例 |
| `research/` | 历史中性化实验、报告、图表与 Excel 计算过程源码及去重清单 |
| `scripts/restore_research_code.py` | 校验归档源码并恢复到原 `outputs/*/code/` 运行位置 |

`data/`、`results/`、`outputs/`、`.claude/`、模型、原始 Word/PDF 及交付压缩包都不提交到 Git。研究源码已单独归档到 [research/](research/README.md)，运行时恢复到原 `outputs/` 路径；数据和交付文件仍需另外备份。克隆 GitHub 仓库不会恢复被忽略的本地资产。

## 环境与数据

建议使用独立 Python 环境。模型及 Guardian 的序列化文件应使用与生成时兼容的 PyTorch/scikit-learn 版本；`requirements.txt` 给出最低依赖，不是锁定环境。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/smoke_prime.py
```

数据抓取依赖本机 `.claude/skills/quant-data/` 中的数据库、iFinD 与 FRED 接口程序及其凭证。它们不随公开仓库分发。已有日频数据采用 `data/<source>/YYYY-MM-DD.parquet` 格式；`fetch_backfill.py` 以已有文件确定额外数据表的列结构，运行前需要对应来源的样例文件。

主要入口均支持 `--help`。从仓库根目录运行，例如：

```bash
python scripts/fetch_panel.py --from-date 2026-11-03 --to-date 2026-11-17
python scripts/fetch_backfill.py --from 2026-11-03 --to 2026-11-17
python scripts/build_prime_panel.py --help
python scripts/extend_panel.py --help
python scripts/walkforward.py --help
```

这些命令用于数据处理与研究。定时任务使用自己的增量数据目录，并以固定 checkpoint 配置进行推理。需要复现实验时，显式指定面板、时间、参数和独立输出目录，避免把基础实验的默认设置当成线上配置。

## 定时任务

部署和故障恢复见 [docs/scheduler.md](docs/scheduler.md)。正式入口为：

```bash
./scripts/run_omniprime_schedule.sh --dry-run
./scripts/run_omniprime_schedule.sh
```

每天北京时间 06:20 检查上一个已收盘交易日以前是否有到期信号；缺失的多期按时间顺序补跑。临时网络或数据未就绪会记录 `RETRY_PENDING`，下次计划执行时重试；权重不合法、远端同一期内容冲突等问题仍会停止并报警。只有上传回执确认无误后才更新本地总持仓。

## 研究口径

`audit_index_annual.py --index hs300|zz500|zz1000` 使用相应指数作为基准，按日净值重放核算自然年收益，并保留旧口径对照。`audit_zz1000_annual.py` 是该入口复用的实现，保留名称用于已有调用兼容。

投资域使用 Barra size 排名近似构造，并非真实历史指数成分股。历史指增结果应结合域偏离、成本、成交假设及跨年归属一起阅读。现用宏观数据包含美国 CPI 等代理变量，历史序列不保证具备完整的数据发布时点和修订版本信息；定时推理的可交易状态按信号日可知信息处理。

2026-11-23 的仓库维护移除了已废弃实验入口及其结果目录，将清理副本保存在仓库外。原始数据、现用模型和近期交付报告保留；逐文件清单位于本机 `outputs/maintenance_20261123/`。

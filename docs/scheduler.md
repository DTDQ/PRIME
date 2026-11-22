# 定时推理维护

## 本地配置

将 `config/omniprime.example.json` 复制为 `outputs/omniprime_scheduler/config.json`，填写 Python 解释器绝对路径、上传服务器、收件目录、SSH 私钥路径和截止日期。配置文件权限建议为 `600`，仅保存在本机。

必须准备好：

- `data/prime_panel_ext16.npz` 和 `data/macro.parquet`；
- `outputs/prime_output_202608_202610_bundle/model/fold6.pt` 和 `guardian_fold6.joblib`；
- 同一 bundle 下的 `results/prime_output/weights.csv`，作为已完成信号的唯一依据；
- `outputs/omniprime_scheduler/data/` 下的交易日历和六类日频源表；历史数据可以用相对软链接共享；
- `.claude/skills/quant-data/` 的数据接口、凭证以及已验证的 SSH 主机密钥。

Shell 从脚本位置推导项目根目录。特殊部署可设置 `OMNIPRIME_PROJECT`、`OMNIPRIME_CONFIG` 或 `OMNIPRIME_PYTHON`。搬动仓库时还应更新 crontab 的脚本路径、配置中的解释器与私钥路径，以及任何指向旧位置的软链接。

## 安装与验证

先运行 `./scripts/run_omniprime_schedule.sh --dry-run`，再把以下条目加入当前用户的 crontab，并替换项目路径：

```cron
CRON_TZ=Asia/Shanghai
20 6 * * * /absolute/path/to/PRIME/scripts/run_omniprime_schedule.sh
```

确认宿主机 cron 服务正在运行，并确认其时区。不同 cron 实现对 `CRON_TZ` 的支持不同；本机系统时区也必须与预期执行时间一致。

`--dry-run` 检查配置并列出到期信号，不抓取股票数据、不推理、不上传。若交易日历缺失或未覆盖截止日，它可能查询并更新日历缓存。`--today YYYY-MM-DD` 供日期逻辑验证使用，应与 `--dry-run` 一起使用。

## 执行顺序

1. 以总持仓最后一个日期为锚点，每 10 个交易日生成下一信号；06:20 的任务仅处理当天以前的交易日。
2. 补齐六类日频数据；额外表按完整或部分自然月取数，避免月中区间被跳过。
3. 拉取至少两年的宏观原始序列，为 CPI 的 252 交易日变化计算提供历史；检查末日日期与缺失字段。
4. 用固定 checkpoint 推理，检查日期、100 只唯一标的、合法代码和有限正权重，总权重必须为 1。
5. 每期单独生成 CSV。远端同名文件只有 SHA-256 一致时才允许跳过，内容不一致时禁止覆盖。
6. 临时文件设为平台服务可读的 `0644` 权限后再发布；本地配置和日志仍保持私有权限。等待包含最新信号日期且没有错误的回执，再合并本地总持仓并归档结果。

## 日志与恢复

- 日志：`outputs/omniprime_scheduler/logs/scheduler.log`。
- 成功状态：`state.json`；每次推理目录在 `runs/`，回执与排名在 `archive/`。
- 临时外部故障：退出码 `75`，写入 `RETRY_PENDING`，下一次 cron 重试；成功后自动清除此标记。
- 校验或程序故障：写入 `STOPPED`，并在桌面生成 `OmniPRIME_定时任务报警.txt`。排查日志、修复问题后，归档这两个文件，再手动运行正式入口恢复。
- Shell 使用 `flock` 防止并发；重复启动时会记录已有任务正在运行并退出。

原设定的截止日为 **2026-12-25**。截止后任务保留，但不再推理上传；延长期限应同时核对本地配置和交易日历覆盖范围。

## 2026-11-23 修复记录

2026-11-03 06:20 的旧任务试图读取当天尚未生成的收盘数据，随后建立永久停止标记，导致后续每天都跳过。还修复了补数脚本遗漏同一月内非月初区间的问题，并延长了宏观序列回看范围。日历查询和远程命令的连接故障统一按可重试错误处理，保留实际数据校验失败时的停止保护。

正式代码已迁入 `scripts/`，原 `outputs/omniprime_scheduler/run_omniprime_schedule.*` 保留为兼容软链接。服务器账号和本机路径由忽略提交的 JSON 配置读取。

实际补跑还发现：本地 `umask 077` 生成的 CSV 经 SCP 上传后仍是 `0600`，平台的独立服务账号无法读取。发布流程现在显式设置远端 CSV 的读取权限，重试遇到相同文件时也会修复权限；不会覆盖内容不同的远端文件。回执中的明确读取错误会被报告，修复旧上传后会等待一次新的平台检查，避免把旧错误回执误认为修复失败。

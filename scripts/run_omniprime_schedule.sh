#!/usr/bin/env bash
set -euo pipefail
umask 077

SCRIPT=$(readlink -f "${BASH_SOURCE[0]}")
PROJECT=${OMNIPRIME_PROJECT:-$(dirname "$(dirname "$SCRIPT")")}
BASE="$PROJECT/outputs/omniprime_scheduler"
CONFIG=${OMNIPRIME_CONFIG:-"$BASE/config.json"}
PY=${OMNIPRIME_PYTHON:-$(python3 - "$CONFIG" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
print(json.loads(p.read_text()).get('python',sys.executable) if p.exists() else sys.executable)
PY
)}
STOP_FILE=${OMNIPRIME_STOP_FILE:-"$BASE/STOPPED"}
ALARM_FILE=${OMNIPRIME_ALARM_FILE:-"$HOME/Desktop/OmniPRIME_定时任务报警.txt"}
DRY_RUN=0
for arg in "$@"; do [[ "$arg" == --dry-run ]] && DRY_RUN=1; done
mkdir -p "$BASE/logs"

if [[ -f "$STOP_FILE" && "$DRY_RUN" == 0 ]]; then
    printf '[%s] scheduler is stopped after a previous failure; no action\n' "$(date -Iseconds)" \
        >>"$BASE/logs/scheduler.log"
    exit 0
fi

exec 9>"$BASE/scheduler.lock"
if ! flock -n 9; then
    printf '[%s] another OmniPRIME scheduler run is active; exiting\n' "$(date -Iseconds)" \
        >>"$BASE/logs/scheduler.log"
    exit 0
fi

printf '\n[%s] cron invocation\n' "$(date -Iseconds)" >>"$BASE/logs/scheduler.log"
set +e
"$PY" "$PROJECT/scripts/run_omniprime_schedule.py" "$@" >>"$BASE/logs/scheduler.log" 2>&1
status=$?
set -e

if (( DRY_RUN )); then
    exit "$status"
fi

if (( status == 75 )); then
    printf '[%s] External data/network not ready; the next scheduled run will retry.\n' "$(date -Iseconds)" >"$BASE/RETRY_PENDING"
    exit 75
fi

if (( status != 0 )); then
    timestamp=$(date -Iseconds)
    {
        printf 'OmniPRIME 定时任务已因一次失败而停止。\n'
        printf '失败时间: %s\n' "$timestamp"
        printf '退出码: %s\n' "$status"
        printf '任务配置: %s\n' "$CONFIG"
        printf '状态标记: %s\n' "$STOP_FILE"
        printf '完整日志: %s/logs/scheduler.log\n' "$BASE"
        printf '\n最近日志:\n'
        tail -n 80 "$BASE/logs/scheduler.log"
        printf '\n处理完成后，人工删除 STOPPED 和本报警文件才能恢复。\n'
    } >"$ALARM_FILE"
    : >"$STOP_FILE"
    chmod 600 "$ALARM_FILE" "$STOP_FILE"
    exit "$status"
fi
rm -f "$BASE/RETRY_PENDING"

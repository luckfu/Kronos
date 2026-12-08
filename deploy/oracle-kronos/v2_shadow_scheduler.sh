#!/usr/bin/env bash
set -Eeuo pipefail

# Standalone daily Dual-Core V2 + G44 PIT Veto10 shadow scheduler.
# Strictly isolated from live V1 (`daily_prediction_scheduler.sh` and `full_market/`):
# - Uses its own lock file (`.v2-shadow.lock`) and log file.
# - Waits for today's ETL approval AND V1 `full_market/summary.json` completion so `c2` aligns 100%.
# - Idempotent: exits cleanly on non-trading days or when `v2_dual_core/summary.json` is already complete.

REPO_ROOT="${KRONOS_REPO_ROOT:-/data/Kronos}"
WEB_ROOT="${KRONOS_WEB_ROOT:-/opt/kronos-web}"
PYTHON="${KRONOS_PYTHON:-/data/miniconda3/bin/python}"
HEALTH_SCRIPT="${KRONOS_HEALTH_SCRIPT:-/data/openclaw_workspace/imperial_data_engine/scripts/etl_health_status.py}"
RUNNER="${REPO_ROOT}/deploy/oracle-kronos/run_shadow_v2_daily.sh"
OUTPUT_ROOT="${KRONOS_SHADOW_ROOT:-${WEB_ROOT}/data/prediction_shadow}"
LOG_DIR="${WEB_ROOT}/logs"
LOCK_FILE="${OUTPUT_ROOT}/.v2-shadow.lock"
POLL_SECONDS="${KRONOS_V2_POLL_SECONDS:-120}"
MAX_WAIT_SECONDS="${KRONOS_V2_MAX_WAIT_SECONDS:-14400}"

mkdir -p "$LOG_DIR" "$OUTPUT_ROOT"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  exit 0
fi

target_date="${1:-$(date +%F)}"
log_file="$LOG_DIR/v2_shadow_scheduler_${target_date//-/}.log"
exec >>"$log_file" 2>&1

echo "[$(date '+%F %T')] v2 shadow scheduler started for $target_date"
if [[ -f "/home/opc/.kronos.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  . /home/opc/.kronos.env
  set +a
fi

summary_is_complete() {
  local path=$1
  [[ -f "$path" ]] || return 1
  "$PYTHON" - "$path" <<'PY'
import json
import sys
from pathlib import Path

try:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)
raise SystemExit(0 if payload.get("status") == "complete" else 1)
PY
}

etl_status() {
  local d=$1
  local tmp
  tmp=$(mktemp)
  if ! "$PYTHON" "$HEALTH_SCRIPT" status --date "$d" >"$tmp" 2>/dev/null; then
    rm -f "$tmp"
    echo "pending"
    return 0
  fi
  "$PYTHON" - "$tmp" <<'PY'
import json
import sys
from pathlib import Path

try:
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    print("pending")
    raise SystemExit(0)
if payload.get("status") == "skipped":
    print("skipped")
elif payload.get("ready_for_downstream") is True:
    print("ready")
else:
    print("pending")
PY
  rm -f "$tmp"
}

v2_summary="$OUTPUT_ROOT/$target_date/v2_dual_core/summary.json"
v1_summary="$OUTPUT_ROOT/$target_date/full_market/summary.json"

if summary_is_complete "$v2_summary"; then
  echo "[$(date '+%F %T')] $target_date v2_dual_core already complete; nothing to do"
  exit 0
fi

elapsed=0
while (( elapsed <= MAX_WAIT_SECONDS )); do
  st=$(etl_status "$target_date")
  if [[ "$st" == "skipped" ]]; then
    echo "[$(date '+%F %T')] $target_date is a skipped non-trading day; exiting"
    exit 0
  fi
  if [[ "$st" == "ready" ]] && summary_is_complete "$v1_summary"; then
    break
  fi
  echo "[$(date '+%F %T')] waiting for ETL ($st) and V1 full_market completion; retry in ${POLL_SECONDS}s"
  sleep "$POLL_SECONDS"
  elapsed=$((elapsed + POLL_SECONDS))
done

if ! summary_is_complete "$v1_summary"; then
  echo "[$(date '+%F %T')] timed out waiting for V1 full_market summary ($v1_summary)"
  exit 1
fi

if pgrep -af "[s]hadow_v2_drill.py.*--asof $target_date" >/dev/null; then
  echo "[$(date '+%F %T')] $target_date v2 shadow already running"
  exit 0
fi

echo "[$(date '+%F %T')] starting V2+G44 shadow drill for $target_date"
exec bash "$RUNNER" "$target_date"

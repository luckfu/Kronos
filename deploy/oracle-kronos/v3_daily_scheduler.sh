#!/usr/bin/env bash
set -Eeuo pipefail

# Standalone daily scheduler for V3 Delivery (`G62_FULL + G44_PIT_Veto10` on Modal T4 GPU).
# - Zero local model execution: only pushes PostgreSQL market + PIT snapshot to Modal and pulls finished rankings.
# - Runs immediately once `etl_health_status.py` marks `ready_for_downstream == true` (does NOT wait for C2 batches).
# - Idempotent: exits cleanly on holidays/weekends or when `<output-root>/<date>/v3_delivery/summary.json` is complete.

WEB_ROOT="${KRONOS_WEB_ROOT:-/opt/kronos-web}"
PYTHON="${KRONOS_PYTHON:-/data/miniconda3/bin/python}"
HEALTH_SCRIPT="${KRONOS_HEALTH_SCRIPT:-/data/openclaw_workspace/imperial_data_engine/scripts/etl_health_status.py}"
PREDICTOR="${WEB_ROOT}/deploy/v3_push_pull_drill.py"
if [[ ! -f "$PREDICTOR" ]]; then
  PREDICTOR="$(cd -- "$(dirname -- "$0")" && pwd)/v3_push_pull_drill.py"
fi
SECTOR_MAP="${WEB_ROOT}/webui/symbol_sector_map.json"
OUTPUT_ROOT="${KRONOS_SHADOW_ROOT:-${WEB_ROOT}/data/prediction_shadow}"
LOG_DIR="${WEB_ROOT}/logs"
LOCK_FILE="${OUTPUT_ROOT}/.v3-delivery.lock"
POLL_SECONDS="${KRONOS_V3_POLL_SECONDS:-120}"
MAX_WAIT_SECONDS="${KRONOS_V3_MAX_WAIT_SECONDS:-57600}"

mkdir -p "$LOG_DIR" "$OUTPUT_ROOT"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  exit 0
fi

target_date="${1:-$(date +%F)}"
log_file="$LOG_DIR/v3_daily_scheduler_${target_date//-/}.log"
exec >>"$log_file" 2>&1

echo "[$(date '+%F %T')] v3 delivery scheduler started for $target_date"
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

v3_summary="$OUTPUT_ROOT/$target_date/v3_delivery/summary.json"
if summary_is_complete "$v3_summary"; then
  echo "[$(date '+%F %T')] $target_date v3_delivery already complete; nothing to do"
  exit 0
fi

elapsed=0
while (( elapsed <= MAX_WAIT_SECONDS )); do
  st=$(etl_status "$target_date")
  if [[ "$st" == "skipped" ]]; then
    echo "[$(date '+%F %T')] $target_date is a skipped non-trading day; exiting"
    exit 0
  fi
  if [[ "$st" == "ready" ]]; then
    break
  fi
  echo "[$(date '+%F %T')] waiting for ETL approval ($st); retry in ${POLL_SECONDS}s"
  sleep "$POLL_SECONDS"
  elapsed=$((elapsed + POLL_SECONDS))
done

if [[ "$(etl_status "$target_date")" != "ready" ]]; then
  echo "[$(date '+%F %T')] timed out waiting for ETL approval on $target_date"
  exit 1
fi

if pgrep -af "[v]3_push_pull_drill.py.*--asof $target_date" >/dev/null; then
  echo "[$(date '+%F %T')] $target_date v3 push/pull already running"
  exit 0
fi

echo "[$(date '+%F %T')] pushing $target_date snapshot to Modal V3 GPU and pulling rankings"
exec "$PYTHON" "$PREDICTOR" \
  --asof "$target_date" \
  --sector-map "$SECTOR_MAP" \
  --output-root "$OUTPUT_ROOT"

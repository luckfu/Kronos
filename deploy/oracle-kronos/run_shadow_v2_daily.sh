#!/usr/bin/env bash
# Daily V2.1 Dual-Core Shadow Runner (strictly isolated from live V1 scheduler & full_market).
set -euo pipefail

REPO_ROOT="/data/Kronos"
PYTHON_BIN="${KRONOS_PYTHON:-/data/miniconda3/bin/python}"
OUTPUT_ROOT="${KRONOS_SHADOW_ROOT:-/opt/kronos-web/data/prediction_shadow}"
SECTOR_MAP="${KRONOS_SECTOR_MAP:-/opt/kronos-web/webui/symbol_sector_map.json}"

if [[ -f "/home/opc/.kronos.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "/home/opc/.kronos.env"
  set +a
fi

DEFAULT_V2_URL="https://luckfu--kronos-dual-core-v2-canary-dualcorev2canaryservice-web.us-east.modal.run"
ASOF_DATE="${1:-$(date +%Y-%m-%d)}"
V2_URL="${2:-${KRONOS_V2_INFERENCE_URL:-${DEFAULT_V2_URL}}}"

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" deploy/oracle-kronos/shadow_v2_drill.py \
  --live \
  --asof "${ASOF_DATE}" \
  --inference-url "${V2_URL}" \
  --sector-map "${SECTOR_MAP}" \
  --output-root "${OUTPUT_ROOT}" \
  --batch-size 64

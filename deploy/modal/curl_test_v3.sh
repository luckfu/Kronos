#!/usr/bin/env bash
set -euo pipefail

# End-to-end smoke test for the Modal V3 Delivery & C2-Enhanced GPU API (`/health`, `/predict-v3`, `/fuse-c2-enhanced`).
BASE_URL="${1:-${KRONOS_V3_INFERENCE_URL:-https://luckfu--kronos-v3-delivery-inference-v3deliverymodalservice-web.us-east.modal.run}}"
BASE_URL="${BASE_URL%/}"

auth_args=()
if [[ -n "${KRONOS_API_KEY:-}" ]]; then
  auth_args=(-H "Authorization: Bearer ${KRONOS_API_KEY}")
fi

echo "1) Checking ${BASE_URL}/health ..."
curl -fsS "${auth_args[@]}" "${BASE_URL}/health" | python3 -m json.tool

tmp_payload=$(mktemp)
trap 'rm -f "$tmp_payload"' EXIT

python3 - "$tmp_payload" <<'PY'
import json
import sys
from pathlib import Path

n = 24
codes = [f"sh.600{i:03d}" for i in range(n)]
sector_ids = [i % 8 for i in range(n)]
sector_labels = [f"C3{i % 8}测试行业" for i in range(n)]
size_pct = [round((i + 1) / n, 4) for i in range(n)]
histories = [
    [[10.0 + 0.02 * t + 0.1 * i, 10.3 + 0.02 * t + 0.1 * i, 9.8 + 0.02 * t + 0.1 * i, 10.1 + 0.02 * t + 0.1 * i, 100000.0 + 500 * i, 120000.0 + 1000 * i] for t in range(120)]
    for i in range(n)
]
pit_data = [
    {
        "code": c,
        "pub_date": "2026-10-30",
        "stat_date": "2026-09-30",
        "roe_avg": 8.0 + 0.4 * i,
        "gp_margin": 25.0 + 0.3 * i,
        "np_margin": 10.0 + 0.2 * i,
        "cfo_to_or": 0.12,
        "cfo_to_np": 1.05,
        "yoy_ni": 5.0 + 0.5 * i,
        "yoy_pni": 4.5 + 0.5 * i,
        "yoy_eps_basic": 5.0 + 0.4 * i,
        "yoy_equity": 6.0,
        "dupont_asset_turn": 0.65,
        "current_ratio": 1.8,
        "quick_ratio": 1.4,
        "cash_ratio": 0.6,
        "liability_to_asset": 45.0 - 0.3 * i,
        "ebit_to_interest": 8.0,
        "eps_ttm": 0.8 + 0.05 * i,
    }
    for i, c in enumerate(codes)
]
payload = {
    "asof": "2026-12-28",
    "codes": codes,
    "sector_ids": sector_ids,
    "sector_labels": sector_labels,
    "size_percentiles": size_pct,
    "histories": histories,
    "pit_data": pit_data,
    "breadth_history": {"2026-12-23": 0.387, "2026-12-24": 0.361, "2026-12-25": 0.235, "2026-12-28": 0.223},
}
Path(sys.argv[1]).write_text(json.dumps(payload), encoding="utf-8")
PY

echo "2) Testing POST ${BASE_URL}/predict-v3 ..."
curl -fsS -X POST "${auth_args[@]}" -H "Content-Type: application/json" --data-binary "@${tmp_payload}" "${BASE_URL}/predict-v3" \
  | python3 -c 'import json, sys; d = json.load(sys.stdin); print(json.dumps(d["summary"], indent=2, ensure_ascii=False))'

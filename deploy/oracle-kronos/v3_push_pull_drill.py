#!/usr/bin/env python3
"""Zero-Model Local Push/Pull Client for Modal V3 Delivery (`G62_FULL + G44_PIT_Veto10`).

Strictly enforces the local host boundary:
- ZERO `torch`, `lightgbm`, `xgboost`, `catboost`, or local model weight imports.
- Queries PostgreSQL (`ashare_daily_k`, `ashare_adj_factor`, `stock_fundamental_history`),
  packs 120-bar adjusted OHLCVA + causal PIT rows (`pub_date <= asof`), pushes via HTTPS
  to the Modal T4 GPU endpoint (`/predict-v3`), and atomically saves the returned
  `ranking_v3.csv`, `top10_cap2_invvol.json`, and `summary.json` into `<output-root>/<asof>/v3_delivery/`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import zlib
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

import prediction_drill as pd_v1

DEFAULT_V3_INFERENCE_URL = os.getenv(
    "KRONOS_V3_INFERENCE_URL",
    "https://luckfu--kronos-v3-delivery-inference-v3deliverymodalservice-web.us-east.modal.run",
)
DEFAULT_SECTOR_MAP = Path("/opt/kronos-web/webui/symbol_sector_map.json")
DEFAULT_OUTPUT_ROOT = Path("/opt/kronos-web/data/prediction_shadow")

PIT_VETO_RAW_COLS: tuple[str, ...] = (
    "roe_avg",
    "gp_margin",
    "np_margin",
    "cfo_to_or",
    "cfo_to_np",
    "yoy_ni",
    "yoy_pni",
    "yoy_eps_basic",
    "yoy_equity",
    "dupont_asset_turn",
    "current_ratio",
    "quick_ratio",
    "cash_ratio",
    "liability_to_asset",
    "ebit_to_interest",
    "eps_ttm",
)


def encode_f32_zlib_b64(arr: np.ndarray) -> str:
    buf = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    return base64.b64encode(zlib.compress(buf, level=6)).decode("ascii")


def resolve_v3_output_dir(output_root: Path, asof_str: str) -> Path:
    out_dir = output_root / asof_str / "v3_delivery"
    if out_dir.name != "v3_delivery" or "full_market" in out_dir.parts:
        raise RuntimeError(f"Unsafe V3 output path: {out_dir}")
    return out_dir


def fetch_causal_pit_fundamentals(conn, asof_d: date, lookback_days: int = 420) -> pd.DataFrame:
    """Read strictly causal (`pub_date <= asof_d` and `stat_date <= asof_d`) PIT rows from PostgreSQL."""
    cols_sql = ", ".join(
        [
            "code::text",
            "to_char(pub_date, 'YYYY-MM-DD') AS pub_date",
            "to_char(stat_date, 'YYYY-MM-DD') AS stat_date",
        ]
        + [f"{c}::double precision AS {c}" for c in PIT_VETO_RAW_COLS]
    )
    sql = f"""
        SELECT {cols_sql}
        FROM public.stock_fundamental_history
        WHERE pub_date IS NOT NULL
          AND pub_date <= %s::date
          AND pub_date >= (%s::date - (%s * INTERVAL '1 day'))
          AND stat_date IS NOT NULL
          AND stat_date <= %s::date
        ORDER BY code, pub_date, stat_date
    """
    with conn.cursor() as cur:
        cur.execute(sql, (asof_d, asof_d, int(lookback_days), asof_d))
        rows = cur.fetchall()
        col_names = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=col_names)


def pack_pit_payload(pit_df: pd.DataFrame) -> dict[str, Any]:
    if pit_df.empty:
        return {}
    vals = pit_df[list(PIT_VETO_RAW_COLS)].to_numpy(dtype=np.float32)
    return {
        "codes": pit_df["code"].astype(str).tolist(),
        "pub_dates": pit_df["pub_date"].astype(str).tolist(),
        "stat_dates": pit_df["stat_date"].astype(str).tolist(),
        "values_f32_zlib_b64": encode_f32_zlib_b64(vals),
    }


def fetch_causal_breadth_history(conn, asof_d: date, lookback_days: int = 55) -> dict[str, float]:
    """Query strictly `date <= asof_d` equal-weight MA20 breadth series from PostgreSQL."""
    with conn.cursor() as cur:
        cur.execute(
            """
            WITH recent_dates AS (
                SELECT DISTINCT date
                FROM public.ashare_daily_k
                WHERE date <= %s
                ORDER BY date DESC
                LIMIT %s
            ),
            base AS (
                SELECT k.code, k.date, k.trade_status, k.amount, k.close, f.adj_factor,
                       (k.close * f.adj_factor) AS adj_close
                FROM public.ashare_daily_k k
                JOIN public.ashare_adj_factor f ON f.code = k.code AND f.date = k.date
                JOIN recent_dates r ON r.date = k.date
            ),
            win AS (
                SELECT code, date, trade_status, amount, close, adj_factor, adj_close,
                       AVG(adj_close) OVER (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
                       COUNT(*) OVER (PARTITION BY code ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS cnt20
                FROM base
            )
            SELECT to_char(date, 'YYYY-MM-DD') AS dt,
                   COUNT(*) AS n_valid,
                   SUM(CASE WHEN adj_close > ma20 THEN 1 ELSE 0 END) AS n_above
            FROM win
            WHERE trade_status = '1'
              AND amount > 0
              AND close > 0
              AND adj_factor > 0
              AND cnt20 = 20
            GROUP BY date
            ORDER BY date ASC
            """,
            (asof_d, int(lookback_days)),
        )
        rows = cur.fetchall()
    out: dict[str, float] = {}
    for dt_str, n_val, n_abv in rows:
        if int(n_val) > 0:
            out[str(dt_str)] = round(float(n_abv) / float(n_val), 6)
    return out


def post_json_with_retry(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    *,
    max_retries: int = 3,
    timeout: int = 300,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.post(url, json=payload, timeout=timeout)
            if resp.status_code >= 500:
                raise RuntimeError(f"Modal server error HTTP {resp.status_code}: {resp.text[:300]}")
            if resp.status_code >= 400:
                raise ValueError(f"Modal request rejected HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        except (requests.RequestException, RuntimeError) as exc:
            last_err = exc
            if attempt >= max_retries:
                break
            wait_s = min(20, 3 * attempt)
            print(f"[v3-push-pull] attempt {attempt}/{max_retries} failed ({exc}); retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Modal V3 endpoint call failed after {max_retries} attempts") from last_err


def check_remote_health(inference_url: str, timeout: int = 60) -> dict[str, Any]:
    session = requests.Session()
    api_key = os.getenv("KRONOS_API_KEY", "").strip()
    if api_key:
        session.headers["Authorization"] = f"Bearer {api_key}"
    resp = session.get(inference_url.rstrip("/") + "/health", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def run_v3_push_pull(
    *,
    asof_d: date,
    sector_map_path: Path,
    output_root: Path,
    inference_url: str,
    limit: int = 0,
    max_retries: int = 3,
    request_timeout: int = 300,
) -> dict[str, Any]:
    import psycopg2

    asof_str = asof_d.isoformat()
    out_dir = resolve_v3_output_dir(output_root, asof_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    sectors = pd_v1.load_sector_map(sector_map_path)
    with psycopg2.connect(pd_v1.database_url()) as conn:
        audit_rows, dates = pd_v1.load_audit_rows(conn, asof_d)
        classified, counts = pd_v1.classify(audit_rows, sectors)
        eligible = classified[classified["reason"] == "eligible"].sort_values("code").copy()
        selected = eligible if limit == 0 else eligible.head(limit).copy()
        if len(selected) < 20:
            raise RuntimeError(f"Too few eligible symbols on {asof_str}: {len(selected)}")

        codes = selected["code"].astype(str).tolist()
        sector_ids = selected["sector_id"].astype(int).tolist()
        sector_labels = selected["sector_label"].astype(str).tolist()
        size_pct = selected["size_percentile"].astype(float).tolist()

        hist_by_code: dict[str, np.ndarray] = {}
        for off in range(0, len(codes), 512):
            sub_codes = codes[off : off + 512]
            hist_df = pd_v1.load_histories(conn, sub_codes, dates)
            pd_v1.validate_histories(hist_df, sub_codes, dates)
            for c_str, grp in hist_df.groupby("code", sort=False):
                grp_s = grp.sort_values("date")
                fac = grp_s["adj_factor"].to_numpy(dtype=np.float64)
                ratio = fac / float(fac[-1])
                mat = np.empty((len(dates), 6), dtype=np.float32)
                mat[:, 0] = grp_s["open"].to_numpy(dtype=np.float64) * ratio
                mat[:, 1] = grp_s["high"].to_numpy(dtype=np.float64) * ratio
                mat[:, 2] = grp_s["low"].to_numpy(dtype=np.float64) * ratio
                mat[:, 3] = grp_s["close"].to_numpy(dtype=np.float64) * ratio
                mat[:, 4] = grp_s["volume"].to_numpy(dtype=np.float64)
                mat[:, 5] = grp_s["amount"].to_numpy(dtype=np.float64)
                hist_by_code[str(c_str)] = mat

        pit_df = fetch_causal_pit_fundamentals(conn, asof_d)
        breadth_history = fetch_causal_breadth_history(conn, asof_d)

    ohlcva_tensor = np.stack([hist_by_code[c] for c in codes], axis=0).astype(np.float32)
    payload = {
        "asof": asof_str,
        "codes": codes,
        "sector_ids": sector_ids,
        "sector_labels": sector_labels,
        "size_percentiles": size_pct,
        "ohlcva_f32_zlib_b64": encode_f32_zlib_b64(ohlcva_tensor),
        "pit_data": pack_pit_payload(pit_df),
        "breadth_history": breadth_history,
    }

    session = requests.Session()
    api_key = os.getenv("KRONOS_API_KEY", "").strip()
    if api_key:
        session.headers["Authorization"] = f"Bearer {api_key}"

    endpoint = inference_url.rstrip("/") + "/predict-v3"
    t0 = time.time()
    result = post_json_with_retry(
        session,
        endpoint,
        payload,
        max_retries=max_retries,
        timeout=request_timeout,
    )
    elapsed_s = round(time.time() - t0, 2)

    ranking_rows = result.get("ranking_rows") or []
    top10_doc = result.get("top10_doc") or {}
    summary = result.get("summary") or {}
    if len(ranking_rows) != len(codes):
        raise RuntimeError(f"Modal V3 returned {len(ranking_rows)} rows, expected {len(codes)}")

    ranking_df = pd.DataFrame(ranking_rows)
    pd_v1.atomic_csv(out_dir / "ranking_v3.csv", ranking_df)
    pd_v1.atomic_json(out_dir / "top10_cap2_invvol.json", top10_doc)

    summary["reason_counts"] = dict(sorted(counts.items()))
    summary["modal_roundtrip_seconds"] = elapsed_s
    summary["output_dir"] = str(out_dir)
    pd_v1.atomic_json(out_dir / "summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Push daily A-share market + PIT snapshot to Modal V3 GPU and pull rankings.")
    parser.add_argument("--asof", type=date.fromisoformat, help="Trading date YYYY-MM-DD")
    parser.add_argument("--check-health", action="store_true", help="Only verify remote Modal V3 /health endpoint")
    parser.add_argument("--sector-map", type=Path, default=DEFAULT_SECTOR_MAP)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--v3-url", default=DEFAULT_V3_INFERENCE_URL)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--request-timeout", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.check_health:
        info = check_remote_health(args.v3_url, timeout=args.request_timeout)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    if args.asof is None:
        raise SystemExit("--asof YYYY-MM-DD is required unless --check-health is set")

    summary = run_v3_push_pull(
        asof_d=args.asof,
        sector_map_path=args.sector_map,
        output_root=args.output_root,
        inference_url=args.v3_url,
        limit=args.limit,
        max_retries=args.max_retries,
        request_timeout=args.request_timeout,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

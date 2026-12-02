#!/usr/bin/env python3
"""Standalone Shadow Runner & Offline Parity Verifier for Dual-Core V2.

Writes strictly to `<output-root>/<asof>/v2_dual_core/` and NEVER reads or writes
V1 `full_market/` directories or sealed 2026-10-24+ predictions in offline parity mode.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "deploy" / "oracle-kronos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from serverless.dual_core_v2 import DualCoreEngineV2, SCHEMA_VERSION, V2_ENSEMBLES  # noqa: E402

OFFLINE_SEALED_CUTOFF = "2026-10-23"
DEFAULT_V2_URL = os.getenv("KRONOS_V2_INFERENCE_URL", "")
DEFAULT_OUT_ROOT = REPO_ROOT / "scratch" / "shadow_v2_drill"

OFFLINE_PILLAR_FILES: dict[str, tuple[str, list[str]]] = {
    "g29": ("scratch/gpu_alpha_g29_out/oos_g29_scores.csv.gz", ["p_g29_mini_l45_pool_regime"]),
    "g31": ("scratch/gpu_alpha_g31_out/oos_g31_scores.csv.gz", ["p_g31_minic2_joint_regime", "p_g31_mini_l45_dep_s2"]),
    "g32": ("scratch/gpu_alpha_g32_out/oos_g32_scores.csv.gz", ["p_g32_c2_l45_ar16_d10_mean"]),
    "g37": ("scratch/gpu_alpha_g37_out/oos_g37_scores.csv.gz", ["p_g37_minic2_distill_resid", "p_g37_minic2_distill_xstock"]),
    "g39": (
        "scratch/gpu_alpha_g39_out/oos_g39_scores.csv.gz",
        ["p_g39_minic2_ridge_fwd5_10", "p_g39_minic2_mlp_cont_shield", "p_g39_minic2_xstock_tail", "p_g39_minic2_lgbm_cvar"],
    ),
    "g40": (
        "scratch/gpu_alpha_g40_out/oos_g40_scores.csv.gz",
        [
            "p_g40_ftmini_l45_e2e",
            "p_g40_ftmini_ridge_nowhipsaw",
            "p_g40_joint_ridge_nowhipsaw",
            "p_g40_joint_ridge_fwd5_10",
            "p_g40_joint_xstock_tail",
            "p_g40_joint_lgbm_cvar10",
        ],
    ),
}


def resolve_v2_output_dir(output_root: Path, asof_str: str) -> Path:
    """Resolve strictly `<output_root>/<asof>/v2_dual_core`, refusing `full_market`."""
    out_dir = output_root / asof_str / "v2_dual_core"
    if out_dir.name != "v2_dual_core" or "full_market" in out_dir.parts:
        raise RuntimeError(f"Refusing invalid V2 shadow directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def run_offline_parity_check(
    asof_str: str,
    repo_root: Path = REPO_ROOT,
    output_root: Path = DEFAULT_OUT_ROOT,
) -> dict[str, Any]:
    """Verify V2 cross-sectional fusion parity (<1e-5) on an OOS date <= 2026-10-23."""
    if asof_str > OFFLINE_SEALED_CUTOFF:
        raise RuntimeError(f"Offline parity refuses sealed date {asof_str} > {OFFLINE_SEALED_CUTOFF}")

    c2_shard = repo_root / "scratch" / "non_pv" / "c2_p16_65d" / f"c2_p16_65d_{asof_str}.csv.gz"
    if not c2_shard.is_file():
        c2_shards = sorted((repo_root / "scratch" / "non_pv" / "c2_p16_65d").glob(f"*{asof_str}*.csv.gz"))
        if not c2_shards:
            raise FileNotFoundError(f"No C2 shard found for {asof_str}")
        c2_shard = c2_shards[0]

    merged = pd.read_csv(c2_shard, usecols=["identity", "symbol", "asof_date", "predicted_return_d10"])
    merged = merged.rename(columns={"predicted_return_d10": "c2"})
    merged["asof_date"] = merged["asof_date"].astype(str)
    merged = merged[merged["asof_date"] == asof_str].reset_index(drop=True)

    pillar_vecs: dict[str, np.ndarray] = {"c2": merged["c2"].to_numpy(dtype=np.float64)}
    for _tag, (rel, cols) in OFFLINE_PILLAR_FILES.items():
        df = pd.read_csv(repo_root / rel, usecols=["identity", "asof_date"] + cols)
        df["asof_date"] = df["asof_date"].astype(str)
        sub_df = df[df["asof_date"] == asof_str]
        merged = merged.merge(sub_df[["identity"] + cols], on="identity", how="inner", validate="one_to_one")
        for c in cols:
            pillar_vecs[c] = merged[c].to_numpy(dtype=np.float64)

    # Recompute exact reference via pandas pct-rank & compare against DualCoreEngineV2
    v2_fused = DualCoreEngineV2.score_cross_section(pillar_vecs, V2_ENSEMBLES)
    ref_ranks = {
        f"r_{c}": merged[c].rank(pct=True, method="average").to_numpy(dtype=np.float64)
        for c in pillar_vecs
    }

    parity_stats: dict[str, dict[str, float]] = {}
    for ens_name, members in V2_ENSEMBLES.items():
        ref_vec = np.mean([ref_ranks[m] for m in members], axis=0)
        got_vec = v2_fused[ens_name]
        max_abs = float(np.max(np.abs(got_vec - ref_vec)))
        corr = float(pd.Series(got_vec).corr(pd.Series(ref_vec), method="spearman"))
        if max_abs >= 1e-5 or corr < 0.999999:
            raise AssertionError(f"Parity failed on {ens_name}: max_abs={max_abs}, corr={corr}")
        parity_stats[ens_name] = {"max_abs_diff": max_abs, "spearman_corr": corr}

    out_dir = resolve_v2_output_dir(output_root, asof_str)
    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "offline_parity",
        "asof": asof_str,
        "n_symbols": int(len(merged)),
        "all_max_abs_diff_lt_1e5": True,
        "ensembles": parity_stats,
    }
    (out_dir / "parity_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_live_v2_shadow(
    asof_str: str,
    sector_map_path: Path,
    inference_url: str,
    output_root: Path,
    batch_size: int = 32,
    request_timeout: int = 240,
) -> dict[str, Any]:
    """Run live canary inference against Modal Dual-Core V2 and save `<output_root>/<asof>/v2_dual_core/`."""
    import psycopg2
    import requests
    import prediction_drill as pd_v1

    if not inference_url:
        raise RuntimeError("--inference-url or KRONOS_V2_INFERENCE_URL is required for live mode")

    asof_d = date.fromisoformat(asof_str)
    sectors = pd_v1.load_sector_map(sector_map_path)
    with psycopg2.connect(pd_v1.database_url()) as conn:
        rows, dates = pd_v1.load_audit_rows(conn, asof_d)
        classified, counts = pd_v1.classify(rows, sectors)
        eligible = classified.loc[classified["reason"] == "eligible"].sort_values("code").copy()
        codes = eligible["code"].astype(str).tolist()

        session = requests.Session()
        api_key = os.getenv("KRONOS_API_KEY", "").strip()
        if api_key:
            session.headers["Authorization"] = f"Bearer {api_key}"
        endpoint = inference_url.rstrip("/") + "/predict-v2-batch"

        pillar_rows: list[dict[str, Any]] = []
        for off in range(0, len(codes), batch_size):
            batch_codes = codes[off : off + batch_size]
            hist_df = pd_v1.load_histories(conn, batch_codes, dates)
            grouped = hist_df.groupby("code")
            batch_rows = eligible[eligible["code"].isin(batch_codes)].set_index("code")
            items = []
            for c in batch_codes:
                sub_h = grouped.get_group(c).sort_values("date")
                row_meta = batch_rows.loc[c]
                items.append({
                    "id": c,
                    "asof_date": asof_str,
                    "sector_id": int(row_meta["sector_id"]),
                    "size_percentile": float(row_meta["size_percentile"]),
                    "history": [
                        {
                            "timestamp": r.date.isoformat(),
                            "open": float(r.open),
                            "high": float(r.high),
                            "low": float(r.low),
                            "close": float(r.close),
                            "volume": float(r.volume),
                            "amount": float(r.amount),
                        }
                        for r in sub_h.itertuples(index=False)
                    ],
                })
            resp = session.post(
                endpoint,
                json={"items": items, "profiles": ["g39_compact", "g40_ftmini"], "zscore_batch": True},
                timeout=request_timeout,
            )
            resp.raise_for_status()
            body = resp.json()
            for item_out in body["results"]:
                pillar_rows.append({"code": item_out["id"], **item_out.get("pillar_scores", {})})

    df_out = pd.DataFrame(pillar_rows)
    out_dir = resolve_v2_output_dir(output_root, asof_str)
    df_out.to_csv(out_dir / "ranking_v2.csv", index=False)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "asof": asof_str,
        "eligible_count": int(len(df_out)),
        "reason_counts": dict(sorted(counts.items())),
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Shadow V2 Dual-Core Drill & Parity Checker")
    parser.add_argument("--asof", required=False, help="YYYY-MM-DD trading date")
    parser.add_argument("--offline-parity-date", help="Run offline rank-fusion parity check on <= 2026-10-23")
    parser.add_argument("--live", action="store_true", help="Call Modal Dual-Core V2 canary endpoint")
    parser.add_argument("--sector-map", type=Path, default=Path("/opt/kronos-web/webui/symbol_sector_map.json"))
    parser.add_argument("--inference-url", default=DEFAULT_V2_URL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.offline_parity_date:
        res = run_offline_parity_check(args.offline_parity_date, repo_root=REPO_ROOT, output_root=args.output_root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.live:
        if not args.asof:
            parser.error("--asof is required with --live")
        res = run_live_v2_shadow(args.asof, args.sector_map, args.inference_url, args.output_root, args.batch_size)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    parser.error("Specify either --offline-parity-date YYYY-MM-DD or --live --asof YYYY-MM-DD")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

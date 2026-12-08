#!/usr/bin/env python3
"""Evaluate Kaggle G44 (PIT Fundamental FiLM + Distress Veto) on clean 65-day OOS (<= 2026-10-23).

Strictly operates on 2026-07-17 .. 2026-10-23 (335,312 rows); 2026-10-24+ sealed window is never accessed.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _mod in ("sklearn", "sklearn.linear_model", "xgboost"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        if _mod == "sklearn.linear_model":
            _m.Ridge = object
        if _mod == "xgboost":
            _m.XGBRegressor = object
        sys.modules[_mod] = _m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OOS_MOD = ROOT / "finetune" / "oos_eval" / "base_clean_sealed_oos"
for _p in (ROOT, HERE, OOS_MOD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import causal_shield_ledger as csl  # noqa: E402
import eval_e3_sector_vol_execution as e3  # noqa: E402
import eval_wave6_orthogonality_and_sop as ew6  # noqa: E402
import eval_wave7_v21_micro_and_pit_study as ew7  # noqa: E402
import fusion_analysis as fa  # noqa: E402
import signal_usage_backtest as sub  # noqa: E402

OOS_START = "2026-07-17"
OOS_END = "2026-10-23"

G44_PILLARS = [
    "p_g44_pit_neut_ridge",
    "p_g44_mc2_ridge_fwd5_10",
    "p_g44_film_cvar_shield",
    "p_g44_film_cont_shield",
    "p_g44_xstock_tail",
    "p_g44_lgbm_cvar",
    "p_g44_lgbm_fwd5_10",
]
G44_FILM_CORE_COLS = [
    "p_g44_mc2_ridge_fwd5_10",
    "p_g44_film_cvar_shield",
    "p_g44_film_cont_shield",
    "p_g44_xstock_tail",
]
G44_ALL_CORE_COLS = G44_FILM_CORE_COLS + [
    "p_g44_lgbm_cvar",
    "p_g44_lgbm_fwd5_10",
]


def evaluate_g44_oos(
    raw_path: Path,
    c2_dir: Path,
    haz_path: Path,
    g42_oos_path: Path,
    g44_oos_path: Path,
) -> dict[str, Any]:
    """Run cross-section, rank-correlation, and E3 ledger evaluation for G44 on 65-day OOS."""
    merged = e3.load_e3_score_panel(raw_path, c2_dir, g42_oos_path)
    raw_df = pd.read_csv(raw_path)
    work = ew6._attach_liq_and_rev10(merged, raw_df)

    g44_cols = ["identity", "asof_date", "p_g44_pit_veto_mask"] + G44_PILLARS
    g44_df = pd.read_csv(g44_oos_path, usecols=g44_cols)
    g44_df["asof_date"] = g44_df["asof_date"].astype(str)
    if g44_df["asof_date"].max() > OOS_END or g44_df["asof_date"].min() < OOS_START:
        raise AssertionError(f"G44 OOS range violation: {g44_df['asof_date'].min()}..{g44_df['asof_date'].max()}")

    work = work.merge(
        g44_df[["identity", "p_g44_pit_veto_mask"] + G44_PILLARS],
        on="identity",
        how="inner",
        validate="one_to_one",
    )
    if len(work) != len(merged):
        raise RuntimeError(f"G44 alignment mismatch: {len(work)} vs {len(merged)}")

    for col in G44_PILLARS:
        work[f"r_{col}"] = fa.ranks(work, col)

    work["r_W5_LIGHT_NOG32_SUPER_MINIC2"] = fa.ranks(work, "W5_LIGHT_NOG32_SUPER_MINIC2")
    work["r_W5_LIGHT_NOG32_G40_FTMINI"] = fa.ranks(work, "W5_LIGHT_NOG32_G40_FTMINI")

    work["G44_FILM_CORE"] = work[[f"r_{c}" for c in G44_FILM_CORE_COLS]].mean(axis=1)
    work["r_G44_FILM_CORE"] = fa.ranks(work, "G44_FILM_CORE")

    work["G44_ALL_CORE"] = work[[f"r_{c}" for c in G44_ALL_CORE_COLS]].mean(axis=1)
    work["r_G44_ALL_CORE"] = fa.ranks(work, "G44_ALL_CORE")

    work["W7_SUPER_PLUS_G44_10PCT"] = 0.90 * work["r_W5_LIGHT_NOG32_SUPER_MINIC2"] + 0.10 * work["r_G44_FILM_CORE"]
    work["W7_SUPER_PLUS_G44_20PCT"] = 0.80 * work["r_W5_LIGHT_NOG32_SUPER_MINIC2"] + 0.20 * work["r_G44_FILM_CORE"]
    work["W7_G40_PLUS_G44_15PCT"] = 0.85 * work["r_W5_LIGHT_NOG32_G40_FTMINI"] + 0.15 * work["r_G44_FILM_CORE"]
    work["W7_G40_PLUS_G44_25PCT"] = 0.75 * work["r_W5_LIGHT_NOG32_G40_FTMINI"] + 0.25 * work["r_G44_FILM_CORE"]

    veto = work["p_g44_pit_veto_mask"].to_numpy(dtype=np.float64) > 0.5
    work["W7_SUPER_G44_VETO10"] = np.where(veto, work["r_W5_LIGHT_NOG32_SUPER_MINIC2"] - 1.0, work["r_W5_LIGHT_NOG32_SUPER_MINIC2"])
    work["W7_G40_G44_VETO10"] = np.where(veto, work["r_W5_LIGHT_NOG32_G40_FTMINI"] - 1.0, work["r_W5_LIGHT_NOG32_G40_FTMINI"])
    work["W7_G40_PLUS_G44_25PCT_VETO10"] = np.where(veto, work["W7_G40_PLUS_G44_25PCT"] - 1.0, work["W7_G40_PLUS_G44_25PCT"])

    cols_cs = {col: f"r_{col}" for col in G44_PILLARS}
    cols_cs.update({
        "G44_FILM_CORE": "r_G44_FILM_CORE",
        "G44_ALL_CORE": "r_G44_ALL_CORE",
        "W5_LIGHT_NOG32_SUPER_MINIC2": "r_W5_LIGHT_NOG32_SUPER_MINIC2",
        "W5_LIGHT_NOG32_G40_FTMINI": "r_W5_LIGHT_NOG32_G40_FTMINI",
        "W7_SUPER_PLUS_G44_10PCT": "W7_SUPER_PLUS_G44_10PCT",
        "W7_SUPER_PLUS_G44_20PCT": "W7_SUPER_PLUS_G44_20PCT",
        "W7_G40_PLUS_G44_15PCT": "W7_G40_PLUS_G44_15PCT",
        "W7_G40_PLUS_G44_25PCT": "W7_G40_PLUS_G44_25PCT",
        "W7_SUPER_G44_VETO10": "W7_SUPER_G44_VETO10",
        "W7_G40_G44_VETO10": "W7_G40_G44_VETO10",
        "W7_G40_PLUS_G44_25PCT_VETO10": "W7_G40_PLUS_G44_25PCT_VETO10",
    })

    cols_ledger = {
        "W5_LIGHT_NOG32_SUPER_MINIC2": "r_W5_LIGHT_NOG32_SUPER_MINIC2",
        "W5_LIGHT_NOG32_G40_FTMINI": "r_W5_LIGHT_NOG32_G40_FTMINI",
        "G44_FILM_CORE": "r_G44_FILM_CORE",
        "G44_ALL_CORE": "r_G44_ALL_CORE",
        "W7_SUPER_PLUS_G44_10PCT": "W7_SUPER_PLUS_G44_10PCT",
        "W7_SUPER_PLUS_G44_20PCT": "W7_SUPER_PLUS_G44_20PCT",
        "W7_G40_PLUS_G44_15PCT": "W7_G40_PLUS_G44_15PCT",
        "W7_G40_PLUS_G44_25PCT": "W7_G40_PLUS_G44_25PCT",
        "W7_SUPER_G44_VETO10": "W7_SUPER_G44_VETO10",
        "W7_G40_G44_VETO10": "W7_G40_G44_VETO10",
        "W7_G40_PLUS_G44_25PCT_VETO10": "W7_G40_PLUS_G44_25PCT_VETO10",
    }

    cs = ew6._cross_section_metrics(work, cols_cs, ref_base_col="r_W5_LIGHT_NOG32_SUPER_MINIC2")
    corr_mat = ew6.compute_rank_corr_matrix(
        work,
        [
            "r_p_g44_pit_neut_ridge",
            "r_p_g44_film_cvar_shield",
            "r_p_g44_film_cont_shield",
            "r_G44_FILM_CORE",
            "r_G44_ALL_CORE",
            "r_W5_LIGHT_NOG32_SUPER_MINIC2",
            "r_W5_LIGHT_NOG32_G40_FTMINI",
        ],
    )

    market = sub.Market(raw_path)
    reg_df = csl.CausalRegimeShield.compute_gates_from_market(raw_path, haz_path)
    sector_ids = e3.build_symbol_sector_ids(work, market.symbols)
    vol20_matrix = e3.build_causal_vol20_matrix(market)
    ledgers = ew7._run_ledger_suite(work, cols_ledger, market, reg_df, sector_ids, vol20_matrix)

    return {
        "oos_range": [OOS_START, OOS_END],
        "n_rows": int(len(work)),
        "veto_rate_pct": float(veto.mean() * 100.0),
        "rank_correlations": corr_mat,
        "cross_section": cs,
        "ledger_step5_k10": ledgers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Kaggle G44 on clean 65-day OOS (<= 2026-10-23)")
    parser.add_argument("--raw", default="scratch/oos65/combined_raw.csv")
    parser.add_argument("--c2-dir", default="scratch/non_pv/c2_p16_65d")
    parser.add_argument("--haz", default="scratch/gpu_alpha_g38_out/oos_g38_regime_hazard.csv")
    parser.add_argument("--g42-oos", default="scratch/gpu_alpha_g42_out/oos_g42_scores.csv.gz")
    parser.add_argument("--g44-oos", default="scratch/gpu_alpha_g44_out/oos_g44_scores.csv.gz")
    parser.add_argument("--out", default="finetune/reports/20261206_g44_oos_eval_results.json")
    args = parser.parse_args()

    report = evaluate_g44_oos(
        ROOT / args.raw,
        ROOT / args.c2_dir,
        ROOT / args.haz,
        ROOT / args.g42_oos,
        ROOT / args.g44_oos,
    )
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved G44 OOS results -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Study E3: Portfolio Sector Concentration Cap & Inverse-Vol Sizing + Cost Stress (CPU-only, <= 2026-10-23).

Evaluates on clean 65-day OOS (2026-07-17 .. 2026-10-23, 335,312 rows), strictly untouched 2026-10-24+.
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
import eval_no_g32_and_midcycle_shield as e2  # noqa: E402
import eval_wave5_master_ensembles as ew5  # noqa: E402
import eval_wave6_orthogonality_and_sop as ew6  # noqa: E402
import few_names_backtest as fnb  # noqa: E402
import fusion_analysis as fa  # noqa: E402
import signal_usage_backtest as sub  # noqa: E402

OOS_START = "2026-07-17"
OOS_END = "2026-10-23"

E3_MODELS = [
    "W5_LIGHT_NOG32_SUPER_MINIC2",
    "W5_LIGHT_NOG32_G40_FTMINI",
    "NOG32_LIGHT_MINIC2_DISTILL6",
    "W5_LIGHT_NOG32_SUPER_MINIC2_PLUS_G42_10PCT",
    "W5_NOG32_CRASH_SHIELD_APEX",
]


def build_symbol_sector_ids(c2_df: pd.DataFrame, market_symbols: list[str]) -> np.ndarray:
    """Map each symbol in `market_symbols` to a deterministic non-negative CSRC integer sector ID."""
    sec_raw = c2_df.groupby("symbol")["sector"].first()
    if pd.api.types.is_numeric_dtype(sec_raw):
        sec_map = {str(sym): int(val) for sym, val in sec_raw.items() if pd.notna(val)}
    else:
        codes, _uniques = pd.factorize(sec_raw.astype(str))
        sec_map = {str(sym): int(code) for sym, code in zip(sec_raw.index, codes)}
    return np.asarray([sec_map.get(s, -1) for s in market_symbols], dtype=int)


def build_causal_vol20_matrix(market: sub.Market) -> np.ndarray:
    """Compute strictly causal trailing 20-bar daily return std `[T, N]` matching `market.close`."""
    close_df = pd.DataFrame(market.close)
    daily_ret = close_df.pct_change(fill_method=None)
    vol20 = daily_ret.rolling(20, min_periods=10).std().fillna(0.025).to_numpy(dtype=np.float64)
    return np.clip(vol20, 0.005, 0.15)


def load_e3_score_panel(raw_path: Path, c2_dir: Path, g42_oos_path: Path) -> pd.DataFrame:
    """Load Wave 5 + G42 OOS predictions strictly <= 2026-10-23 without peeking beyond OOS_END."""
    c2 = fa.load_model(c2_dir)
    c2["asof_date"] = c2["asof_date"].astype(str)
    c2 = c2[(c2["asof_date"] >= OOS_START) & (c2["asof_date"] <= OOS_END)].reset_index(drop=True)
    assert c2["asof_date"].max() <= OOS_END, "Sealed window violation!"

    merged = c2.copy()
    merged["r_c2"] = fa.ranks(merged, "predicted_return_d10")
    for tag, (rel_path, req_cols) in ew5.SOURCES.items():
        df = pd.read_csv(ROOT / rel_path, usecols=["identity", "asof_date"] + req_cols)
        df["asof_date"] = df["asof_date"].astype(str)
        assert df["asof_date"].max() <= OOS_END, f"Sealed violation in {tag}"
        merged = merged.merge(df[["identity"] + req_cols], on="identity", how="inner", validate="one_to_one")
        for sc in req_cols:
            merged[f"r_{sc}"] = fa.ranks(merged, sc)

    for name in (
        "W5_LIGHT_NOG32_SUPER_MINIC2",
        "W5_LIGHT_NOG32_G40_FTMINI",
        "NOG32_LIGHT_MINIC2_DISTILL6",
        "W5_NOG32_CRASH_SHIELD_APEX",
    ):
        merged[name] = merged[ew5.ENSEMBLES[name]].mean(axis=1)

    g42_df = pd.read_csv(g42_oos_path, usecols=["identity", "asof_date"] + ew6.G42_HETERO_PILLARS)
    g42_df["asof_date"] = g42_df["asof_date"].astype(str)
    assert g42_df["asof_date"].max() <= OOS_END, "Sealed violation in G42"
    merged = merged.merge(
        g42_df[["identity"] + ew6.G42_HETERO_PILLARS], on="identity", how="inner", validate="one_to_one"
    )
    if len(merged) != len(c2):
        raise RuntimeError(f"E3 alignment mismatch: {len(merged)} vs {len(c2)}")
    g42_ranks = [fa.ranks(merged, col) for col in ew6.G42_HETERO_PILLARS]
    merged["G42_HETERO_ENS"] = pd.concat(g42_ranks, axis=1).mean(axis=1)
    merged["r_G42_HETERO_ENS"] = fa.ranks(merged, "G42_HETERO_ENS")
    r_super = fa.ranks(merged, "W5_LIGHT_NOG32_SUPER_MINIC2")
    merged["W5_LIGHT_NOG32_SUPER_MINIC2_PLUS_G42_10PCT"] = 0.90 * r_super + 0.10 * merged["r_G42_HETERO_ENS"]
    return merged


def run_e3_study(
    merged: pd.DataFrame,
    market: sub.Market,
    reg_df: pd.DataFrame,
    sector_ids: np.ndarray,
    vol20_matrix: np.ndarray,
) -> dict[str, Any]:
    """Run Study E3 execution rule grid and extra-cost sensitivity on 65-day OOS."""
    last_day = len(market.dates) - 1
    sig_dates = sorted(merged["asof_date"].unique())
    sig_days = [market.date_index[d] for d in sig_dates]
    max_dec_day = max(sig_days)

    hyb_arr = np.full(len(market.dates), 2, dtype=int)
    mcb_arr = np.full(len(market.dates), 2, dtype=int)
    for d, idx in market.date_index.items():
        if d in reg_df.index:
            hyb_arr[idx] = int(reg_df.loc[d, "G_HYBRID_MIN"])
            mcb_arr[idx] = int(reg_df.loc[d, "MCB_PANIC_TIER"])
    raw_arr = np.full(len(market.dates), 2, dtype=int)

    score_mats = {
        m: market.score_matrix(
            merged[["symbol", "asof_date", m]].rename(columns={m: "predicted_return_d10"})
        )
        for m in E3_MODELS
    }

    shields = [
        ("RAW", raw_arr, False, False),
        ("G_HYBRID_MIN", hyb_arr, True, False),
        ("G_HYBRID_MIN_MCB", hyb_arr, True, True),
    ]

    books: dict[str, Any] = {}
    for step in (5, 10):
        phases = [sig_days[p::step] for p in range(step)]
        bench = [fnb.universe(market, score_mats[E3_MODELS[0]], days[0], last_day) for days in phases]
        for k in (10, 20):
            cap_variants = [
                ("BASE_EQ", None, "equal"),
                ("CAP2_EQ" if k == 10 else "CAP3_EQ", 2 if k == 10 else 3, "equal"),
                ("CAP3_EQ" if k == 10 else "CAP4_EQ", 3 if k == 10 else 4, "equal"),
                ("UNCAP_INVVOL", None, "inv_vol20"),
                ("CAP2_INVVOL" if k == 10 else "CAP3_INVVOL", 2 if k == 10 else 3, "inv_vol20"),
            ]
            for cfg_name, max_sec, sizing in cap_variants:
                ledger = csl.SlotPortfolioLedger(k=k, max_per_sector=max_sec, sizing_mode=sizing)
                for m in E3_MODELS:
                    for sh_name, gate_arr, use_g, en_mcb in shields:
                        runs = [
                            ledger.run_backtest(
                                market,
                                score_mats[m],
                                gate_arr,
                                days,
                                last_day,
                                use_gate=use_g,
                                mcb_tier=mcb_arr,
                                enable_mcb=en_mcb,
                                max_decision_day=max_dec_day,
                                sector_ids=sector_ids,
                                vol20_matrix=vol20_matrix,
                            )
                            for days in phases
                        ]
                        key = f"step{step}_k{k}_{sh_name}_{cfg_name}_{m}"
                        books[key] = {
                            "step": step,
                            "k": k,
                            "shield": sh_name,
                            "exec_rule": cfg_name,
                            "max_per_sector": max_sec,
                            "sizing_mode": sizing,
                            "model": m,
                            **e2._summarize_runs(runs, bench),
                        }

    # Cost sensitivity stress (extra_side_cost in {0bp, +10bp, +20bp})
    cost_stress: dict[str, Any] = {}
    stress_models = [
        "W5_LIGHT_NOG32_SUPER_MINIC2",
        "W5_LIGHT_NOG32_SUPER_MINIC2_PLUS_G42_10PCT",
    ]
    phases5 = [sig_days[p::5] for p in range(5)]
    bench5 = [fnb.universe(market, score_mats[stress_models[0]], days[0], last_day) for days in phases5]
    for extra_bp in (0, 10, 20):
        extra_cost = extra_bp / 10000.0
        for cfg_name, max_sec, sizing in [("BASE_EQ", None, "equal"), ("CAP2_INVVOL", 2, "inv_vol20")]:
            ledger = csl.SlotPortfolioLedger(
                k=10, extra_side_cost=extra_cost, max_per_sector=max_sec, sizing_mode=sizing
            )
            for m in stress_models:
                for sh_name, gate_arr, use_g, en_mcb in [
                    ("RAW", raw_arr, False, False),
                    ("G_HYBRID_MIN", hyb_arr, True, False),
                ]:
                    runs = [
                        ledger.run_backtest(
                            market,
                            score_mats[m],
                            gate_arr,
                            days,
                            last_day,
                            use_gate=use_g,
                            mcb_tier=mcb_arr,
                            enable_mcb=en_mcb,
                            max_decision_day=max_dec_day,
                            sector_ids=sector_ids,
                            vol20_matrix=vol20_matrix,
                        )
                        for days in phases5
                    ]
                    key = f"bp{extra_bp}_{sh_name}_{cfg_name}_{m}"
                    cost_stress[key] = {
                        "extra_side_bp": extra_bp,
                        "shield": sh_name,
                        "exec_rule": cfg_name,
                        "model": m,
                        **e2._summarize_runs(runs, bench5),
                    }

    return {
        "oos_range": [OOS_START, OOS_END],
        "oos_rows": int(len(merged)),
        "oos_dates": int(merged["asof_date"].nunique()),
        "portfolio_books": books,
        "cost_stress_step5_k10": cost_stress,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Study E3: Sector Cap & Inv-Vol Execution Rules")
    parser.add_argument("--raw", default="scratch/oos65/combined_raw.csv")
    parser.add_argument("--c2-dir", default="scratch/non_pv/c2_p16_65d")
    parser.add_argument("--haz", default="scratch/gpu_alpha_g38_out/oos_g38_regime_hazard.csv")
    parser.add_argument("--g42-oos", default="scratch/gpu_alpha_g42_out/oos_g42_scores.csv.gz")
    parser.add_argument("--out", default="finetune/reports/20261203_e3_sector_vol_execution_results.json")
    args = parser.parse_args()

    raw_path = ROOT / args.raw
    c2_dir = ROOT / args.c2_dir
    haz_path = ROOT / args.haz
    g42_oos_path = ROOT / args.g42_oos

    merged = load_e3_score_panel(raw_path, c2_dir, g42_oos_path)
    market = sub.Market(raw_path)
    reg_df = csl.CausalRegimeShield.compute_gates_from_market(raw_path, haz_path)
    sector_ids = build_symbol_sector_ids(merged, market.symbols)
    vol20_matrix = build_causal_vol20_matrix(market)

    res = run_e3_study(merged, market, reg_df, sector_ids, vol20_matrix)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved {len(res['portfolio_books'])} E3 books + {len(res['cost_stress_step5_k10'])} stress books -> {out_path}")
    for key in [
        "step5_k10_RAW_BASE_EQ_W5_LIGHT_NOG32_SUPER_MINIC2",
        "step5_k10_RAW_CAP2_EQ_W5_LIGHT_NOG32_SUPER_MINIC2",
        "step5_k10_RAW_UNCAP_INVVOL_W5_LIGHT_NOG32_SUPER_MINIC2",
        "step5_k10_RAW_CAP2_INVVOL_W5_LIGHT_NOG32_SUPER_MINIC2",
        "step5_k10_RAW_BASE_EQ_W5_LIGHT_NOG32_SUPER_MINIC2_PLUS_G42_10PCT",
        "step5_k10_RAW_CAP2_INVVOL_W5_LIGHT_NOG32_SUPER_MINIC2_PLUS_G42_10PCT",
    ]:
        b = res["portfolio_books"][key]
        print(f"{key}: net={b['mean_net']*100:+.2f}% dd={b['mean_max_drawdown']*100:+.2f}% cal={b['calmar_like']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

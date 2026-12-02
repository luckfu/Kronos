#!/usr/bin/env python3
"""Wave 6 Evaluator: G41 Rolling Recalibration SOP & G42 Zero-Kronos Orthogonality / Blends.

Strictly operates on historical OOS <= 2026-10-23 (and Seg B 2026-09-15..2026-10-23);
2026-10-24+ sealed acceptance window is never accessed.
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
import few_names_backtest as fnb  # noqa: E402
import fusion_analysis as fa  # noqa: E402
import signal_usage_backtest as sub  # noqa: E402

OOS_START = "2026-07-17"
OOS_END = "2026-10-23"
SEGB_START = "2026-09-15"

G42_HETERO_PILLARS = [
    "p_g42_chronos_cvar",
    "p_g42_micro_cvar",
    "p_g42_joint_nowhipsaw",
    "p_g42_dual_cont_shield",
    "p_g42_xstock_tail",
    "p_g42_lgbm_cvar",
]
G42_BLEND_WEIGHTS = (0.05, 0.10, 0.15)


def _attach_liq_and_rev10(df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal 10d reversal & trailing 20d median amount without mutating caller."""
    work = df.copy()
    if "rev10" not in work.columns:
        raw_df = raw_df.copy()
        raw_df["date"] = raw_df["date"].astype(str)
        # Recompute causal 10d past return cleanly from raw panel
        r_sorted = raw_df[raw_df["volume"] > 0].sort_values(["symbol", "date"]).copy()
        r_sorted["rev10"] = r_sorted["close"] / r_sorted.groupby("symbol")["close"].shift(10) - 1.0
        r_sorted["med_amt_20d"] = r_sorted.groupby("symbol")["amount"].transform(
            lambda s: s.rolling(20, min_periods=20).median()
        )
        aux = r_sorted[["symbol", "date", "rev10", "med_amt_20d"]].rename(columns={"date": "asof_date"})
        work = work.merge(aux, on=["symbol", "asof_date"], how="left")
    return work


def _cross_section_metrics(
    merged: pd.DataFrame,
    cols: dict[str, str],
    ref_base_col: str,
    *,
    liq_threshold: float = 5e7,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Compute D10 Spearman IC, ICIR, Seg A/B, Neutral IC, Liq Top10/20 excess & paired bootstrap."""
    work = merged.copy()
    work["resid_actual"] = fa.residualize(work, "actual_return_d10", ["size_decile", "rev10"], sector=True)
    liq = work[work["med_amt_20d"] >= liq_threshold].copy() if "med_amt_20d" in work.columns else work.copy()
    univ_daily = work.groupby("asof_date", sort=False)["actual_return_d10"].mean()
    base_ic = fa.daily_ic(work, ref_base_col)

    out: dict[str, Any] = {}
    for name, col in cols.items():
        ic_s = fa.daily_ic(work, col)
        res_sig = fa.residualize(work, col, ["size_decile", "rev10"], sector=True)
        tmp = pd.DataFrame({"asof_date": work["asof_date"], "res": res_sig, "act": work["resid_actual"]})
        nic_s = tmp.groupby("asof_date", sort=False).apply(
            lambda g: g["res"].corr(g["act"], method="spearman"), include_groups=False
        )
        nic_std = float(nic_s.std(ddof=1)) if len(nic_s) > 1 else float("nan")
        t10 = liq.sort_values(["asof_date", col], ascending=[True, False]).groupby("asof_date", sort=False).head(10)
        t20 = liq.sort_values(["asof_date", col], ascending=[True, False]).groupby("asof_date", sort=False).head(20)

        entry: dict[str, Any] = {
            **fa.ic_stats(ic_s),
            "neutral_ic": float(nic_s.mean()),
            "neutral_icir": float(nic_s.mean() / nic_std) if len(nic_s) > 1 and nic_std > 0 else float("nan"),
            "top10pct_excess": fa.top_bottom(work, col, 0.1),
            "liq_top10_excess": float((t10.groupby("asof_date")["actual_return_d10"].mean() - univ_daily).mean()),
            "liq_top20_excess": float((t20.groupby("asof_date")["actual_return_d10"].mean() - univ_daily).mean()),
        }
        if (ic_s.index <= "2026-09-10").any():
            entry["ic_seg_a"] = float(ic_s.loc[ic_s.index <= "2026-09-10"].mean())
        if (ic_s.index >= SEGB_START).any():
            entry["ic_seg_b"] = float(ic_s.loc[ic_s.index >= SEGB_START].mean())
        if col != ref_base_col and len(ic_s) >= 3:
            entry["paired_vs_base"] = fa.paired_bootstrap(base_ic, ic_s, block=min(10, len(ic_s)), seed=seed)
        out[name] = entry
    return out


def evaluate_g41_segb(
    segb_df: pd.DataFrame,
    c2_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    g41_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate G41 Part A summary + clean Seg B (2026-09-15..2026-10-23) FROZEN_0702 vs RECAL_0826."""
    segb = segb_df.copy()
    segb["asof_date"] = segb["asof_date"].astype(str)
    if segb["asof_date"].max() > OOS_END or segb["asof_date"].min() < SEGB_START:
        raise RuntimeError(f"Seg B bounds violated: {segb['asof_date'].min()} .. {segb['asof_date'].max()}")

    p_cols = [c for c in segb.columns if c.startswith("p_g41_")]
    if not np.isfinite(segb[p_cols].to_numpy()).all():
        raise RuntimeError("Non-finite values detected in G41 Seg B scores")

    c2_segb = c2_df.copy()
    c2_segb["asof_date"] = c2_segb["asof_date"].astype(str)
    c2_segb = c2_segb[(c2_segb["asof_date"] >= SEGB_START) & (c2_segb["asof_date"] <= OOS_END)].reset_index(drop=True)
    merged = c2_segb.merge(segb[["identity"] + p_cols], on="identity", how="inner", validate="one_to_one")
    if len(merged) != len(c2_segb):
        raise RuntimeError(f"G41 Seg B row mismatch: {len(merged)} vs {len(c2_segb)}")
    merged = _attach_liq_and_rev10(merged, raw_df)

    # Construct balanced family ensembles per arm (Ridge + DualTailMLP + LGBM) when present
    arm_recipes = {
        "G41_FROZEN_0702_ENS": [
            "p_g41_frozen_0702_nowhipsaw",
            "p_g41_frozen_0702_fwd5_10",
            "p_g41_frozen_0702_mlp_cvar",
            "p_g41_frozen_0702_mlp_fwd",
            "p_g41_frozen_0702_lgbm",
        ],
        "G41_RECAL_0826_HLINF_ENS": [
            "p_g41_recal_0826_hlinf_nowhipsaw",
            "p_g41_recal_0826_hlinf_fwd5_10",
            "p_g41_recal_0826_hlinf_mlp_cvar",
            "p_g41_recal_0826_hlinf_mlp_fwd",
            "p_g41_recal_0826_hlinf_lgbm",
        ],
        "G41_RECAL_0826_HL180_ENS": [
            "p_g41_recal_0826_hl180_nowhipsaw",
            "p_g41_recal_0826_hl180_fwd5_10",
            "p_g41_recal_0826_hl180_mlp_cvar",
            "p_g41_recal_0826_hl180_mlp_fwd",
            "p_g41_recal_0826_hl180_lgbm",
        ],
        "G41_RECAL_0826_HL90_ENS": [
            "p_g41_recal_0826_hl90_nowhipsaw",
            "p_g41_recal_0826_hl90_fwd5_10",
            "p_g41_recal_0826_hl90_mlp_cvar",
            "p_g41_recal_0826_hl90_mlp_fwd",
            "p_g41_recal_0826_hl90_lgbm",
        ],
    }
    cols: dict[str, str] = {"C2": "predicted_return_d10", **{c: c for c in p_cols}}
    for ename, members in arm_recipes.items():
        if all(m in merged.columns for m in members):
            merged[ename] = pd.concat([fa.ranks(merged, m) for m in members], axis=1).mean(axis=1)
            cols[ename] = ename

    ref_col = "G41_FROZEN_0702_ENS" if "G41_FROZEN_0702_ENS" in merged.columns else "predicted_return_d10"
    segb_cs = _cross_section_metrics(merged, cols, ref_base_col=ref_col)
    return {
        "segb_dates": int(merged["asof_date"].nunique()),
        "segb_rows": int(len(merged)),
        "ref_baseline": ref_col,
        "part_a_walkforward": (g41_summary or {}).get("part_a_walkforward", {}),
        "segb_cross_section": segb_cs,
    }


def compute_rank_corr_matrix(df: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    """Compute mean daily cross-sectional Spearman rank correlation matrix."""
    present = [c for c in cols if c in df.columns]
    acc = pd.DataFrame(0.0, index=present, columns=present)
    n_days = 0
    for _d, grp in df.groupby("asof_date", sort=False):
        acc = acc + grp[present].corr(method="spearman")
        n_days += 1
    mean_c = acc / max(1, n_days)
    return {
        r: {c: round(float(mean_c.loc[r, c]), 4) for c in present}
        for r in present
    }


def evaluate_g42_orthogonality_and_blends(
    merged_w5: pd.DataFrame,
    g42_df: pd.DataFrame,
    market,
    reg_df: pd.DataFrame,
    *,
    run_portfolio: bool = True,
) -> dict[str, Any]:
    """Evaluate G42 zero-Kronos pillars, orthogonality vs Kronos, & 5-15% blends on 65d OOS."""
    g42 = g42_df.copy()
    g42["asof_date"] = g42["asof_date"].astype(str)
    if g42["asof_date"].max() > OOS_END or g42["asof_date"].min() < OOS_START:
        raise RuntimeError(f"G42 OOS bounds violated: {g42['asof_date'].min()} .. {g42['asof_date'].max()}")

    p_cols = [c for c in g42.columns if c.startswith("p_g42_")]
    if not np.isfinite(g42[p_cols].to_numpy()).all():
        raise RuntimeError("Non-finite values in G42 OOS predictions")

    merged = merged_w5.merge(g42[["identity"] + p_cols], on="identity", how="inner", validate="one_to_one")
    if len(merged) != len(merged_w5):
        raise RuntimeError(f"G42 alignment mismatch: {len(merged)} vs {len(merged_w5)}")

    for c in p_cols:
        merged[f"r_{c}"] = fa.ranks(merged, c)

    eval_cols: dict[str, str] = {}
    for c in ("C2", "W5_LIGHT_NOG32_SUPER_MINIC2", "W5_NOG32_CRASH_SHIELD_APEX"):
        if c in merged.columns:
            eval_cols[c] = "predicted_return_d10" if c == "C2" else c
    for c in p_cols:
        eval_cols[c] = c

    active_pillars = [f"r_{c}" for c in G42_HETERO_PILLARS if f"r_{c}" in merged.columns]
    if active_pillars:
        merged["G42_HETERO_ENS"] = merged[active_pillars].mean(axis=1)
        merged["r_G42_HETERO_ENS"] = fa.ranks(merged, "G42_HETERO_ENS")
        eval_cols["G42_HETERO_ENS"] = "G42_HETERO_ENS"

        for base_name in ("W5_LIGHT_NOG32_SUPER_MINIC2", "W5_NOG32_CRASH_SHIELD_APEX"):
            if base_name in merged.columns:
                r_base = fa.ranks(merged, base_name)
                for w in G42_BLEND_WEIGHTS:
                    tag = f"{base_name}_PLUS_G42_{int(round(w * 100))}PCT"
                    merged[tag] = (1.0 - w) * r_base + w * merged["r_G42_HETERO_ENS"]
                    eval_cols[tag] = tag

    ref_col = "W5_NOG32_CRASH_SHIELD_APEX" if "W5_NOG32_CRASH_SHIELD_APEX" in merged.columns else "predicted_return_d10"
    cross_section = _cross_section_metrics(merged, eval_cols, ref_base_col=ref_col)

    corr_cols = [
        c
        for c in (
            "predicted_return_d10",
            "p_g39_minic2_mlp_cont_shield",
            "p_g40_ftmini_l45_e2e",
            "W5_LIGHT_NOG32_SUPER_MINIC2",
            "W5_NOG32_CRASH_SHIELD_APEX",
            "p_g42_chronos_cvar",
            "p_g42_micro_cvar",
            "p_g42_dual_cont_shield",
            "p_g42_xstock_tail",
            "p_g42_lgbm_cvar",
            "G42_HETERO_ENS",
        )
        if c in merged.columns
    ]
    corr_matrix = compute_rank_corr_matrix(merged, corr_cols)

    books: dict[str, Any] = {}
    if run_portfolio and market is not None and reg_df is not None:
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

        port_models = [m for m in eval_cols if not m.startswith("p_g42_") or m == "p_g42_dual_cont_shield"]
        score_mats = {
            m: market.score_matrix(merged[["symbol", "asof_date", eval_cols[m]]].rename(columns={eval_cols[m]: "predicted_return_d10"}))
            for m in port_models
        }
        for step in (10, 5):
            phases = [sig_days[p::step] for p in range(step)]
            bench = [fnb.universe(market, score_mats[port_models[0]], days[0], last_day) for days in phases]
            for k in (10, 20):
                ledger = csl.SlotPortfolioLedger(k=k)
                for m in port_models:
                    for mode_name, gate_arr, use_g, en_mcb in [
                        ("RAW", raw_arr, False, False),
                        ("G_HYBRID_MIN_MCB", hyb_arr, True, True),
                    ]:
                        runs = [
                            ledger.run_backtest(
                                market, score_mats[m], gate_arr, days, last_day,
                                use_gate=use_g, mcb_tier=mcb_arr, enable_mcb=en_mcb, max_decision_day=max_dec_day,
                            )
                            for days in phases
                        ]
                        books[f"step{step}_k{k}_{mode_name}_{m}"] = {
                            "step": step,
                            "k": k,
                            "shield": mode_name,
                            "model": m,
                            **e2._summarize_runs(runs, bench),
                        }

    return {
        "oos_rows": int(len(merged)),
        "oos_dates": int(merged["asof_date"].nunique()),
        "rank_correlation_matrix": corr_matrix,
        "cross_section": cross_section,
        "portfolio_books": books,
    }


def _load_w5_baseline(raw_path: Path, c2_dir: Path) -> pd.DataFrame:
    c2 = fa.load_model(c2_dir)
    c2["asof_date"] = c2["asof_date"].astype(str)
    c2 = c2[(c2["asof_date"] >= OOS_START) & (c2["asof_date"] <= OOS_END)].reset_index(drop=True)
    merged = c2.copy()
    merged["r_c2"] = fa.ranks(merged, "predicted_return_d10")
    for tag, (rel_path, req_cols) in ew5.SOURCES.items():
        df = pd.read_csv(ROOT / rel_path, usecols=["identity", "asof_date"] + req_cols)
        df["asof_date"] = df["asof_date"].astype(str)
        merged = merged.merge(df[["identity"] + req_cols], on="identity", how="inner", validate="one_to_one")
        for sc in req_cols:
            merged[f"r_{sc}"] = fa.ranks(merged, sc)
    for name in ("W5_LIGHT_NOG32_SUPER_MINIC2", "W5_NOG32_CRASH_SHIELD_APEX"):
        merged[name] = merged[ew5.ENSEMBLES[name]].mean(axis=1)
    raw_df = pd.read_csv(raw_path, dtype={"symbol": str})
    return _attach_liq_and_rev10(merged, raw_df)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Wave 6 G41 SOP & G42 Orthogonality")
    parser.add_argument("--raw", default="scratch/oos65/combined_raw.csv")
    parser.add_argument("--c2-dir", default="scratch/non_pv/c2_p16_65d")
    parser.add_argument("--haz", default="scratch/gpu_alpha_g38_out/oos_g38_regime_hazard.csv")
    parser.add_argument("--g41-summary", default="scratch/gpu_alpha_g41_out/g41_summary.json")
    parser.add_argument("--g41-segb", default="scratch/gpu_alpha_g41_out/segb_g41_scores.csv.gz")
    parser.add_argument("--g42-oos", default="scratch/gpu_alpha_g42_out/oos_g42_scores.csv.gz")
    parser.add_argument("--out", default="finetune/reports/20261130_wave6_master_results.json")
    args = parser.parse_args()

    raw_path = ROOT / args.raw
    c2_dir = ROOT / args.c2_dir
    haz_path = ROOT / args.haz
    raw_df = pd.read_csv(raw_path, dtype={"symbol": str})
    c2_df = fa.load_model(c2_dir)

    result: dict[str, Any] = {"oos_range": [OOS_START, OOS_END], "segb_range": [SEGB_START, OOS_END]}

    g41_sum_p = ROOT / args.g41_summary
    g41_segb_p = ROOT / args.g41_segb
    if g41_segb_p.is_file():
        g41_sum = json.loads(g41_sum_p.read_text(encoding="utf-8")) if g41_sum_p.is_file() else {}
        segb_df = pd.read_csv(g41_segb_p, dtype={"symbol": str})
        result["g41"] = evaluate_g41_segb(segb_df, c2_df, raw_df, g41_summary=g41_sum)

    g42_p = ROOT / args.g42_oos
    if g42_p.is_file():
        merged_w5 = _load_w5_baseline(raw_path, c2_dir)
        g42_df = pd.read_csv(g42_p, dtype={"symbol": str})
        market = sub.Market(raw_path)
        reg_df = csl.CausalRegimeShield.compute_gates_from_market(raw_path, haz_path)
        result["g42"] = evaluate_g42_orthogonality_and_blends(merged_w5, g42_df, market, reg_df, run_portfolio=True)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: list(v.keys()) if isinstance(v, dict) else v for k, v in result.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

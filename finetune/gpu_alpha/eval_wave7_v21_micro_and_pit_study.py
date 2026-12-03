#!/usr/bin/env python3
"""Wave 7 Offline Studies (Strictly <= 2026-10-23, Zero Sealed-Window Peek):

Study A: Zero-Chronos V2.1 `36d` Microstructure (`extract_36d_microstructure_batch`)
  - Numerically verify parity vs `oos_g42_scores.csv.gz` `p_g42_micro_cvar`
  - Compare 5% / 10% / 15% blends of Chronos-free `p_g42_micro_cvar` vs full `G42_HETERO_ENS`
    on `W5_LIGHT_NOG32_SUPER_MINIC2` & `W5_LIGHT_NOG32_G40_FTMINI` across cross-section + E3 ledgers.

Study B: 5-Year Point-in-Time Fundamentals (`<= 2026-10-23`) Neutralization & Distress Veto
  - Strictly `merge_asof(..., direction="backward")` on `pub_date <= asof_date` (`days_since_pub <= 365`)
  - Purged splits: TRAIN `2026-02-02..2026-04-30`, VAL_SEL `2026-05-18..2026-07-02`,
    REFIT `<= 2026-07-02`, OOS `2026-07-17..2026-10-23` (aligned to `c2_p16_65d`).
  - Compare un-neutralized `PIT_RAW_RIDGE` vs sector+size+rev10 neutralized Ridge/LGBM &
    bottom-10% causal distress veto (`PIT_DISTRESS_VETO_10PCT`).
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

import importlib.util

for _mod in ("sklearn", "sklearn.linear_model", "xgboost"):
    if _mod not in sys.modules and importlib.util.find_spec(_mod) is None:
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
import eval_no_g32_and_midcycle_shield as e2  # noqa: E402
import eval_wave6_orthogonality_and_sop as ew6  # noqa: E402
import evaluate_base_sealed as ev  # noqa: E402
import few_names_backtest as fnb  # noqa: E402
import fusion_analysis as fa  # noqa: E402
import signal_usage_backtest as sub  # noqa: E402
from export_pit_fundamentals_dataset import enforce_pit_cutoff_guard  # noqa: E402
from g1_kaggle_entry import build_oos_batches  # noqa: E402
from g1_multiscale_extract_and_fit import daily_spearman_ic, rank_pct_centered, standardize_1d  # noqa: E402
from serverless.dual_core_v2 import extract_36d_microstructure_batch, rank_pct_average  # noqa: E402
from wave4_common import fit_lgbm_regressor_isolated  # noqa: E402

OOS_START = "2026-07-17"
OOS_END = "2026-10-23"
PIT_TRAIN_START = "2026-02-02"
PIT_TRAIN_END = "2026-04-30"
PIT_VAL_START = "2026-05-18"
PIT_VAL_END = "2026-07-02"
PIT_MAX_STALE_DAYS = 365

PIT_FEATURE_NAMES = [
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
    "neg_liability_to_asset",
    "ebit_to_interest",
    "ep_ttm",
]
RIDGE_ALPHAS = (3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5)


def verify_v21_micro36_parity(oos_dir: Path, g42_heads_path: Path, g42_oos_path: Path) -> dict[str, Any]:
    """Verify native Chronos-free `extract_36d_microstructure_batch` matches G42 `p_g42_micro_cvar`."""
    sym_oos, batches = build_oos_batches(oos_dir, ev.SECTOR_MAP)
    d_str, recs = batches[-1]
    assert d_str <= OOS_END
    s_idx = np.asarray([r[0] for r in recs], dtype=np.int32)
    t_idx = np.asarray([r[1] for r in recs], dtype=np.int32)
    raw_b = np.stack([sym_oos[s_idx[i]][0][t_idx[i] - 90 : t_idx[i] + 1] for i in range(len(s_idx))], axis=0)
    mic36 = extract_36d_microstructure_batch(raw_b, normalize=True)
    w_micro = np.load(g42_heads_path)["micro_cvar"].astype(np.float64)
    pred_local = standardize_1d(mic36.astype(np.float64) @ w_micro).astype(np.float32)

    g42 = pd.read_csv(g42_oos_path, usecols=["identity", "asof_date", "p_g42_micro_cvar"])
    g42["asof_date"] = g42["asof_date"].astype(str)
    sub_df = g42[g42["asof_date"] == d_str].set_index("identity")
    ref = sub_df.loc[[r[4] for r in recs], "p_g42_micro_cvar"].to_numpy(dtype=np.float32)

    corr = float(np.corrcoef(pred_local, ref)[0, 1])
    max_abs = float(np.max(np.abs(pred_local - ref)))
    if corr <= 0.9999 or max_abs >= 1e-4:
        raise AssertionError(f"v21_micro36 parity check failed on {d_str}: corr={corr}, max_abs={max_abs}")
    return {"test_date": d_str, "n_stocks": len(recs), "pearson_corr": corr, "max_abs_diff": max_abs}


def _run_ledger_suite(
    work: pd.DataFrame,
    cols: dict[str, str],
    market: sub.Market,
    reg_df: pd.DataFrame,
    sector_ids: np.ndarray,
    vol20_matrix: np.ndarray,
) -> dict[str, Any]:
    last_day = len(market.dates) - 1
    sig_dates = sorted(work["asof_date"].unique())
    sig_days = [market.date_index[d] for d in sig_dates]
    max_dec_day = max(sig_days)
    phases = [sig_days[p::5] for p in range(5)]

    hyb_arr = np.full(len(market.dates), 2, dtype=int)
    for d, idx in market.date_index.items():
        if d in reg_df.index:
            hyb_arr[idx] = int(reg_df.loc[d, "G_HYBRID_MIN"])
    raw_arr = np.full(len(market.dates), 2, dtype=int)

    score_mats = {
        label: market.score_matrix(
            work[["symbol", "asof_date", col]].rename(columns={col: "predicted_return_d10"})
        )
        for label, col in cols.items()
    }
    first_label = next(iter(cols))
    bench = [fnb.universe(market, score_mats[first_label], days[0], last_day) for days in phases]

    out: dict[str, Any] = {}
    for cfg_name, max_sec, sizing in [("BASE_EQ", None, "equal"), ("CAP2_INVVOL", 2, "inv_vol20")]:
        ledger = csl.SlotPortfolioLedger(k=10, max_per_sector=max_sec, sizing_mode=sizing)
        for label in cols:
            for sh_name, gate_arr, use_g in [("RAW", raw_arr, False), ("G_HYBRID_MIN", hyb_arr, True)]:
                runs = [
                    ledger.run_backtest(
                        market,
                        score_mats[label],
                        gate_arr,
                        days,
                        last_day,
                        use_gate=use_g,
                        max_decision_day=max_dec_day,
                        sector_ids=sector_ids,
                        vol20_matrix=vol20_matrix,
                    )
                    for days in phases
                ]
                out[f"{sh_name}_{cfg_name}_{label}"] = e2._summarize_runs(runs, bench)
    return out


def run_study_a(
    merged: pd.DataFrame,
    raw_df: pd.DataFrame,
    market: sub.Market,
    reg_df: pd.DataFrame,
    sector_ids: np.ndarray,
    vol20_matrix: np.ndarray,
    parity_info: dict[str, Any],
) -> dict[str, Any]:
    """Compare Chronos-free `v21_micro36` blends vs full `G42_HETERO_ENS` blends."""
    work = ew6._attach_liq_and_rev10(merged, raw_df)
    work["r_v21_micro_cvar"] = fa.ranks(work, "p_g42_micro_cvar")
    work["r_g42_hetero"] = fa.ranks(work, "G42_HETERO_ENS")

    bases = ("W5_LIGHT_NOG32_SUPER_MINIC2", "W5_LIGHT_NOG32_G40_FTMINI")
    cols_cs: dict[str, str] = {
        "V21_MICRO_CVAR_STANDALONE": "r_v21_micro_cvar",
        "G42_HETERO_STANDALONE": "r_g42_hetero",
    }
    cols_ledger: dict[str, str] = {}
    for base in bases:
        r_base_col = f"r_{base}"
        work[r_base_col] = fa.ranks(work, base)
        cols_cs[base] = r_base_col
        cols_ledger[base] = r_base_col
        for pct in (5, 10, 15):
            w = pct / 100.0
            c_v21 = f"{base}_PLUS_V21MICRO_{pct}PCT"
            c_g42 = f"{base}_PLUS_G42HETERO_{pct}PCT"
            work[c_v21] = (1.0 - w) * work[r_base_col] + w * work["r_v21_micro_cvar"]
            work[c_g42] = (1.0 - w) * work[r_base_col] + w * work["r_g42_hetero"]
            cols_cs[c_v21] = c_v21
            cols_cs[c_g42] = c_g42
            if pct in (5, 10, 15):
                cols_ledger[c_v21] = c_v21
                cols_ledger[c_g42] = c_g42

    cs = ew6._cross_section_metrics(work, cols_cs, ref_base_col="r_W5_LIGHT_NOG32_SUPER_MINIC2")
    corr_mat = ew6.compute_rank_corr_matrix(
        work, ["r_v21_micro_cvar", "r_g42_hetero", "r_W5_LIGHT_NOG32_SUPER_MINIC2", "r_W5_LIGHT_NOG32_G40_FTMINI"]
    )
    ledgers = _run_ledger_suite(work, cols_ledger, market, reg_df, sector_ids, vol20_matrix)
    return {
        "parity_verification": parity_info,
        "rank_correlations": corr_mat,
        "cross_section": cs,
        "ledger_step5_k10": ledgers,
    }


def _cs_rank_z(series: pd.Series, dates: pd.Series) -> np.ndarray:
    df = pd.DataFrame({"d": dates.values, "v": pd.to_numeric(series, errors="coerce").values})
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("d", sort=False).groups.items():
        vals = df["v"].iloc[idx].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if valid.sum() >= 10:
            sub_v = np.clip(vals[valid], np.quantile(vals[valid], 0.01), np.quantile(vals[valid], 0.99))
            rz = standardize_1d(rank_pct_centered(sub_v))
            out[idx[valid]] = np.clip(rz, -5.0, 5.0)
    return out


def _fwl_sector_size_rev10_neutralize(
    df: pd.DataFrame, feat_cols: list[str], target_col: str | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact within-date Frisch-Waugh-Lovell residualization against sector dummies + log_mcap + rev10."""
    n = len(df)
    x_out = np.zeros((n, len(feat_cols)), dtype=np.float64)
    y_out = np.zeros(n, dtype=np.float64) if target_col is not None else None

    mat_f = np.column_stack([_cs_rank_z(df[c], df["asof_date"]) for c in feat_cols])
    lm_arr = _cs_rank_z(df["log_mcap"], df["asof_date"])
    rv_arr = _cs_rank_z(df["rev10"], df["asof_date"])
    y_arr = _cs_rank_z(df[target_col], df["asof_date"]) if target_col is not None else None

    sec_codes = pd.factorize(df["sector"].astype(str))[0]
    date_groups = df.groupby("asof_date", sort=False).groups
    for _, idx in date_groups.items():
        pos = np.asarray(idx, dtype=np.int64)
        s = sec_codes[pos]
        uniq, inv = np.unique(s, return_inverse=True)
        counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)

        def _demean_sec(vec: np.ndarray) -> np.ndarray:
            sums = np.bincount(inv, weights=vec, minlength=len(uniq))
            return vec - (sums / np.maximum(counts, 1.0))[inv]

        z1 = _demean_sec(lm_arr[pos])
        z2 = _demean_sec(rv_arr[pos])
        Z = np.column_stack([z1, z2])
        ztz = Z.T @ Z + 1e-4 * np.eye(2)

        for j in range(len(feat_cols)):
            v_dm = _demean_sec(mat_f[pos, j])
            beta = np.linalg.solve(ztz, Z.T @ v_dm)
            res = v_dm - Z @ beta
            x_out[pos, j] = np.clip(standardize_1d(res), -5.0, 5.0)

        if y_out is not None and y_arr is not None:
            ydm = _demean_sec(y_arr[pos])
            by = np.linalg.solve(ztz, Z.T @ ydm)
            y_out[pos] = np.clip(standardize_1d(ydm - Z @ by), -5.0, 5.0)
    return x_out, y_out


def build_pit_training_and_oos_panel(
    raw_df: pd.DataFrame,
    c2_merged: pd.DataFrame,
    pit_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct zero-leakage causal daily + PIT fundamental panel for 2026-02-02..2026-10-23."""
    pit = enforce_pit_cutoff_guard(pd.read_parquet(pit_path))
    pit["code"] = pd.Series(pit["code"].astype(str).str.zfill(6).tolist(), index=pit.index, dtype=object)
    pit["pub_date_dt"] = pd.to_datetime(pit["pub_date"]).astype("datetime64[ns]")
    pit = pit.sort_values(["pub_date_dt", "code", "stat_date"]).drop_duplicates(subset=["code", "pub_date_dt"], keep="last")

    raw = raw_df.copy()
    raw["asof_date"] = raw["date"].astype(str)
    raw = raw[raw["volume"] > 0].sort_values(["symbol", "asof_date"]).reset_index(drop=True)
    g = raw.groupby("symbol", sort=False)
    raw["rev10"] = g["close"].pct_change(10)
    raw["fwd_r10"] = g["close"].shift(-10) / raw["close"] - 1.0
    raw["med_amt_20d"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=20).median())
    raw["log_mcap"] = np.log(np.maximum(pd.to_numeric(raw["market_cap"], errors="coerce"), 1e6))
    raw["code"] = pd.Series(raw["symbol"].astype(str).str.split(".").str[-1].str.zfill(6).tolist(), index=raw.index, dtype=object)

    # Bound strictly to 2026-02-02 .. 2026-10-23 so sealed 2026-10-24+ is never part of modeling/eval
    panel = raw[(raw["asof_date"] >= PIT_TRAIN_START) & (raw["asof_date"] <= OOS_END)].copy()
    panel = panel[np.isfinite(panel["fwd_r10"]) & np.isfinite(panel["rev10"]) & np.isfinite(panel["med_amt_20d"])].copy()

    # Map sector deterministically from OOS C2 table
    sec_map = c2_merged.groupby("symbol")["sector"].first().to_dict()
    panel["sector"] = panel["symbol"].map(sec_map).fillna("unknown")

    panel["asof_date_dt"] = pd.to_datetime(panel["asof_date"]).astype("datetime64[ns]")
    panel = panel.sort_values(["asof_date_dt", "code"]).reset_index(drop=True)
    pit_sorted = pit.sort_values(["pub_date_dt", "code"]).reset_index(drop=True)

    joined = pd.merge_asof(
        panel,
        pit_sorted,
        left_on="asof_date_dt",
        right_on="pub_date_dt",
        by="code",
        direction="backward",
        allow_exact_matches=True,
    )
    stale_days = (joined["asof_date_dt"] - joined["pub_date_dt"]).dt.days
    valid_pit = joined["pub_date_dt"].notna() & (stale_days >= 0) & (stale_days <= PIT_MAX_STALE_DAYS)

    # Extra assertion: no PIT publication date may exceed stock's asof_date or OOS_END
    matched_pub = joined.loc[valid_pit, "pub_date"].astype(str)
    matched_asof = joined.loc[valid_pit, "asof_date"].astype(str)
    if not (matched_pub <= matched_asof).all() or matched_pub.max() > OOS_END:
        raise RuntimeError("PIT backward causality invariant violated!")

    joined["pit_valid"] = valid_pit.to_numpy(dtype=bool)
    joined["neg_liability_to_asset"] = -pd.to_numeric(joined["liability_to_asset"], errors="coerce")
    eps = pd.to_numeric(joined["eps_ttm"], errors="coerce")
    cls = pd.to_numeric(joined["close"], errors="coerce").clip(lower=1e-4)
    joined["ep_ttm"] = eps / cls

    for col in PIT_FEATURE_NAMES:
        joined.loc[~joined["pit_valid"], col] = np.nan

    stats = {
        "panel_rows_total": int(len(joined)),
        "train_rows": int(((joined["asof_date"] >= PIT_TRAIN_START) & (joined["asof_date"] <= PIT_TRAIN_END)).sum()),
        "val_sel_rows": int(((joined["asof_date"] >= PIT_VAL_START) & (joined["asof_date"] <= PIT_VAL_END)).sum()),
        "oos_rows_raw": int(((joined["asof_date"] >= OOS_START) & (joined["asof_date"] <= OOS_END)).sum()),
        "pit_coverage_pct_total": float(joined["pit_valid"].mean() * 100.0),
        "pit_coverage_pct_oos": float(joined.loc[joined["asof_date"] >= OOS_START, "pit_valid"].mean() * 100.0),
    }
    return joined, stats


def _fit_ridge_selected(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    d_va: np.ndarray,
    r_va: np.ndarray,
    x_refit: np.ndarray,
    y_refit: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    x64_tr = x_tr.astype(np.float64)
    g_tr = x64_tr.T @ x64_tr
    b_tr = x64_tr.T @ y_tr.astype(np.float64)
    d = x_tr.shape[1]

    best_a, best_ic = None, -1e9
    for a in RIDGE_ALPHAS:
        w = np.linalg.solve(g_tr + a * np.eye(d), b_tr)
        ic = daily_spearman_ic(d_va, x_va @ w, r_va)
        if ic > best_ic:
            best_ic, best_a = ic, a
    assert best_a is not None
    x64_rf = x_refit.astype(np.float64)
    w_full = np.linalg.solve(x64_rf.T @ x64_rf + best_a * np.eye(d), x64_rf.T @ y_refit.astype(np.float64))
    return w_full.astype(np.float64), {"alpha": float(best_a), "val_ic": float(best_ic)}


def run_study_b(
    joined: pd.DataFrame,
    pit_stats: dict[str, Any],
    c2_merged: pd.DataFrame,
    raw_df: pd.DataFrame,
    market: sub.Market,
    reg_df: pd.DataFrame,
    sector_ids: np.ndarray,
    vol20_matrix: np.ndarray,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Compare raw vs sector+size neutralized PIT Alpha + bottom-10% distress veto on 65d OOS."""
    raw_feat = np.column_stack([_cs_rank_z(joined[c], joined["asof_date"]) for c in PIT_FEATURE_NAMES])
    y_raw = _cs_rank_z(joined["fwd_r10"], joined["asof_date"])
    neut_feat, y_neut = _fwl_sector_size_rev10_neutralize(joined, PIT_FEATURE_NAMES, target_col="fwd_r10")
    assert y_neut is not None

    d_col = joined["asof_date"].astype(str)
    m_tr = (d_col >= PIT_TRAIN_START) & (d_col <= PIT_TRAIN_END)
    m_va = (d_col >= PIT_VAL_START) & (d_col <= PIT_VAL_END)
    m_rf = (d_col >= PIT_TRAIN_START) & (d_col <= PIT_VAL_END)
    m_oos = (d_col >= OOS_START) & (d_col <= OOS_END)

    w_raw, sel_raw = _fit_ridge_selected(
        raw_feat[m_tr], y_raw[m_tr],
        raw_feat[m_va], d_col[m_va].to_numpy(), joined.loc[m_va, "fwd_r10"].to_numpy(),
        raw_feat[m_rf], y_raw[m_rf],
    )
    w_neut, sel_neut = _fit_ridge_selected(
        neut_feat[m_tr], y_neut[m_tr],
        neut_feat[m_va], d_col[m_va].to_numpy(), joined.loc[m_va, "fwd_r10"].to_numpy(),
        neut_feat[m_rf], y_neut[m_rf],
    )

    tmp_dir.mkdir(parents=True, exist_ok=True)
    lgbm_path = str(tmp_dir / "pit_neut_lgbm.txt")
    sel_lgbm = fit_lgbm_regressor_isolated(
        neut_feat[m_tr].astype(np.float32),
        y_neut[m_tr].astype(np.float32),
        neut_feat[m_va].astype(np.float32),
        y_neut[m_va].astype(np.float32),
        d_col[m_va].to_numpy(),
        joined.loc[m_va, "fwd_r10"].to_numpy(dtype=np.float64),
        lgbm_path,
        seed=20261203,
        n_estimators=400,
        min_child_samples=600,
        reg_lambda=250.0,
    )
    import lightgbm as lgb

    booster = lgb.Booster(model_file=lgbm_path)

    oos_sub = joined.loc[m_oos, ["symbol", "asof_date", "pit_valid"]].copy().reset_index(drop=True)
    oos_sub["p_pit_raw_ridge"] = raw_feat[m_oos] @ w_raw
    oos_sub["p_pit_neut_ridge"] = neut_feat[m_oos] @ w_neut
    oos_sub["p_pit_neut_lgbm"] = booster.predict(neut_feat[m_oos].astype(np.float32), num_threads=2)

    work = ew6._attach_liq_and_rev10(c2_merged, raw_df)
    work = work.merge(oos_sub, on=["symbol", "asof_date"], how="left", validate="one_to_one")
    for c in ("p_pit_raw_ridge", "p_pit_neut_ridge", "p_pit_neut_lgbm"):
        work[c] = work[c].fillna(0.0)
    work["pit_valid"] = work["pit_valid"].fillna(False)

    work["r_pit_raw_ridge"] = fa.ranks(work, "p_pit_raw_ridge")
    work["r_pit_neut_ridge"] = fa.ranks(work, "p_pit_neut_ridge")
    work["r_pit_neut_lgbm"] = fa.ranks(work, "p_pit_neut_lgbm")
    work["PIT_SEC_SIZE_NEUT_ENS"] = 0.5 * work["r_pit_neut_ridge"] + 0.5 * work["r_pit_neut_lgbm"]
    work["r_pit_neut_ens"] = fa.ranks(work, "PIT_SEC_SIZE_NEUT_ENS")

    cols_cs: dict[str, str] = {
        "PIT_RAW_RIDGE": "r_pit_raw_ridge",
        "PIT_SEC_SIZE_NEUT_RIDGE": "r_pit_neut_ridge",
        "PIT_SEC_SIZE_NEUT_LGBM": "r_pit_neut_lgbm",
        "PIT_SEC_SIZE_NEUT_ENS": "r_pit_neut_ens",
    }
    cols_ledger: dict[str, str] = {}

    is_distress_10 = (work["pit_valid"]) & (work["r_pit_neut_ens"] <= 0.10)
    for base in ("W5_LIGHT_NOG32_SUPER_MINIC2", "W5_LIGHT_NOG32_G40_FTMINI"):
        r_col = f"r_{base}"
        work[r_col] = fa.ranks(work, base)
        cols_cs[base] = r_col
        cols_ledger[base] = r_col
        for pct in (5, 10):
            w = pct / 100.0
            cb = f"{base}_PLUS_PIT_NEUT_{pct}PCT"
            work[cb] = (1.0 - w) * work[r_col] + w * work["r_pit_neut_ens"]
            cols_cs[cb] = cb
            cols_ledger[cb] = cb
        cv = f"{base}_PIT_VETO10"
        work[cv] = np.where(is_distress_10, work[r_col] - 1.0, work[r_col])
        cols_cs[cv] = cv
        cols_ledger[cv] = cv
        cbv = f"{base}_PLUS_PIT5_AND_VETO10"
        work[cbv] = np.where(is_distress_10, work[f"{base}_PLUS_PIT_NEUT_5PCT"] - 1.0, work[f"{base}_PLUS_PIT_NEUT_5PCT"])
        cols_cs[cbv] = cbv
        cols_ledger[cbv] = cbv

    cs = ew6._cross_section_metrics(work, cols_cs, ref_base_col="r_W5_LIGHT_NOG32_SUPER_MINIC2")
    corr_mat = ew6.compute_rank_corr_matrix(
        work,
        ["r_pit_raw_ridge", "r_pit_neut_ridge", "r_pit_neut_lgbm", "r_pit_neut_ens", "r_W5_LIGHT_NOG32_SUPER_MINIC2", "r_W5_LIGHT_NOG32_G40_FTMINI"],
    )
    ledgers = _run_ledger_suite(work, cols_ledger, market, reg_df, sector_ids, vol20_matrix)
    return {
        "pit_panel_stats": pit_stats,
        "distress_veto_rate_pct": float(is_distress_10.mean() * 100.0),
        "val_selection": {"pit_raw_ridge": sel_raw, "pit_neut_ridge": sel_neut, "pit_neut_lgbm": sel_lgbm},
        "rank_correlations": corr_mat,
        "cross_section": cs,
        "ledger_step5_k10": ledgers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 7 Local Studies: V2.1 Micro36 & PIT Neutralization")
    parser.add_argument("--raw", default="scratch/oos65/combined_raw.csv")
    parser.add_argument("--c2-dir", default="scratch/non_pv/c2_p16_65d")
    parser.add_argument("--haz", default="scratch/gpu_alpha_g38_out/oos_g38_regime_hazard.csv")
    parser.add_argument("--g42-oos", default="scratch/gpu_alpha_g42_out/oos_g42_scores.csv.gz")
    parser.add_argument("--g42-heads", default="scratch/gpu_alpha_g42_out/g42_heads.npz")
    parser.add_argument("--pit", default="scratch/pit_fundamentals_pkg/pit_fundamentals_2021_20261023.parquet")
    parser.add_argument("--out", default="finetune/reports/20261203_wave7_v21_and_pit_local_results.json")
    args = parser.parse_args()

    raw_path = ROOT / args.raw
    c2_dir = ROOT / args.c2_dir
    haz_path = ROOT / args.haz
    g42_oos_path = ROOT / args.g42_oos
    g42_heads_path = ROOT / args.g42_heads
    pit_path = ROOT / args.pit

    parity_info = verify_v21_micro36_parity(raw_path.parent, g42_heads_path, g42_oos_path)
    merged = e3.load_e3_score_panel(raw_path, c2_dir, g42_oos_path)
    raw_df = pd.read_csv(raw_path)
    market = sub.Market(raw_path)
    reg_df = csl.CausalRegimeShield.compute_gates_from_market(raw_path, haz_path)
    sector_ids = e3.build_symbol_sector_ids(merged, market.symbols)
    vol20_matrix = e3.build_causal_vol20_matrix(market)

    study_a = run_study_a(merged, raw_df, market, reg_df, sector_ids, vol20_matrix, parity_info)
    joined_pit, pit_stats = build_pit_training_and_oos_panel(raw_df, merged, pit_path)
    study_b = run_study_b(
        joined_pit,
        pit_stats,
        merged,
        raw_df,
        market,
        reg_df,
        sector_ids,
        vol20_matrix,
        ROOT / "scratch" / "pit_fundamentals_pkg" / "_tmp",
    )

    report = {
        "oos_range": [OOS_START, OOS_END],
        "pit_splits": {
            "train": [PIT_TRAIN_START, PIT_TRAIN_END],
            "val_sel": [PIT_VAL_START, PIT_VAL_END],
            "oos": [OOS_START, OOS_END],
        },
        "study_a_v21_micro36": study_a,
        "study_b_pit_fundamentals": study_b,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Wave 7 local results -> {out_path}")
    print("Parity v21_micro36:", parity_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

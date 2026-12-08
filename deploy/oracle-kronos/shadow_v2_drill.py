#!/usr/bin/env python3
"""Standalone Shadow Runner, Endpoint Parity Verifier & Offline Verifier for Dual-Core V2 / V2.1.

Writes strictly to `<output-root>/<asof>/v2_dual_core/`, NEVER writes to `full_market/`,
and enforces strict zero-peek guards against historical sealed windows (`2026-10-24 .. 2026-12-01`
in live mode unless explicitly overridden; `> 2026-10-23` in offline parity mode).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "deploy" / "oracle-kronos", REPO_ROOT / "finetune" / "gpu_alpha"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from serverless.dual_core_v2 import (  # noqa: E402
    DualCoreEngineV2,
    PROFILE_DIMS,
    SCHEMA_VERSION,
    V2_ENSEMBLES,
    extract_36d_microstructure_batch,
    rank_pct_average,
    standardize_1d,
    zscore_cross_section,
)

OFFLINE_SEALED_CUTOFF = "2026-10-23"
HISTORICAL_SEALED_START = "2026-10-24"
HISTORICAL_SEALED_END = "2026-12-01"

DEFAULT_ENV_PATH = Path(os.getenv("KRONOS_ENV_FILE", "/home/opc/.kronos.env"))
DEFAULT_VAULT_DIR = REPO_ROOT / "scratch" / "frozen_weights_vault_w2w5"
DEFAULT_G42_HEADS = REPO_ROOT / "scratch" / "gpu_alpha_g42_out" / "g42_heads.npz"
DEFAULT_G44_VETO_HEADS = Path(__file__).resolve().parent / "g44_pit_veto_heads.npz"
FALLBACK_G44_HEADS = REPO_ROOT / "scratch" / "gpu_alpha_g44_out" / "g44_heads.npz"
DEFAULT_OUT_ROOT = REPO_ROOT / "scratch" / "shadow_v2_drill"

PIT_MAX_STALE_DAYS = 365
PIT_VETO_QUANTILE = 0.10
PIT_VETO_MIN_COVERAGE = 0.50
PIT_VETO_RAW_COLS: list[str] = [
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
]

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

G39_MC2_ANCHORS = [
    "c2_cvar",
    "c2_nowhipsaw",
    "c2_fwd5_10",
    "c2_crashentry",
    "mini_cvar",
    "mc2_cvar",
    "mc2_fwd5_10",
    "mc2_liqcvar",
]
G39_SL_C2 = slice(0, 5130)
G39_SL_MINI = slice(5130, 7188)
G39_SL_MC2 = slice(0, 7188)

G40_ANCHORS = [
    "ftmini_cvar",
    "ftmini_fwd5_10",
    "ftmini_nowhipsaw",
    "joint_cvar",
    "joint_nowhipsaw",
    "joint_fwd5_10",
    "joint_crashentry",
    "joint_liqcvar",
]
G40_SL_FTM = slice(0, 2324)
G40_SL_C2 = slice(2324, 5918)
G40_SL_ALL = slice(0, 5918)


def load_kronos_env(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Silently load missing environment variables from `.kronos.env` without echoing secrets."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k and v and not os.getenv(k):
            os.environ[k] = v


def resolve_v2_output_dir(output_root: Path, asof_str: str) -> Path:
    """Resolve strictly `<output_root>/<asof>/v2_dual_core`, refusing `full_market`."""
    out_dir = output_root / asof_str / "v2_dual_core"
    if out_dir.name != "v2_dual_core" or "full_market" in out_dir.parts:
        raise RuntimeError(f"Refusing invalid V2 shadow directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def decode_fp16_b64_matrix(b64_str: str, n_rows: int, dim: int) -> np.ndarray:
    """Decode base64-encoded fp16 C-order byte buffer into float32 `[n_rows, dim]`."""
    raw_bytes = base64.b64decode(b64_str)
    arr = np.frombuffer(raw_bytes, dtype=np.float16)
    expected = int(n_rows) * int(dim)
    if arr.size != expected:
        raise ValueError(f"Decoded fp16 buffer size {arr.size} != expected {expected}")
    return arr.reshape((int(n_rows), int(dim))).astype(np.float32)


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

    v2_fused = DualCoreEngineV2.score_cross_section(pillar_vecs, V2_ENSEMBLES)
    ref_ranks = {f"r_{c}": merged[c].rank(pct=True, method="average").to_numpy(dtype=np.float64) for c in pillar_vecs}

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


def run_online_endpoint_verification(
    inference_url: str,
    *,
    vault_dir: Path = DEFAULT_VAULT_DIR,
    request_timeout: int = 240,
) -> dict[str, Any]:
    """Verify live Modal V2 endpoint health, fp16_b64 encoding, determinism, and rank parity."""
    import requests

    load_kronos_env()
    if not inference_url:
        raise RuntimeError("--inference-url or KRONOS_V2_INFERENCE_URL is required")

    session = requests.Session()
    api_key = os.getenv("KRONOS_API_KEY", "").strip()
    if api_key:
        session.headers["Authorization"] = f"Bearer {api_key}"

    base = inference_url.rstrip("/")
    health_resp = session.get(f"{base}/health", timeout=60)
    health_resp.raise_for_status()
    health = health_resp.json()
    if health.get("status") != "ok" or not health.get("zero_base_pts"):
        raise RuntimeError(f"Unexpected V2 health payload: {health}")
    if "v21_micro36" not in health.get("supported_profiles", []):
        raise RuntimeError(f"V2.1 profile missing from /health: {health}")

    rng = np.random.default_rng(20261203)
    n_items = 16
    items = []
    raw_local = np.empty((n_items, 120, 6), dtype=np.float32)
    for idx in range(n_items):
        px = 10.0 + idx * 0.5
        hist = []
        for t in range(120):
            r = float(rng.normal(0.0, 0.015))
            o = px
            c = max(0.5, o * (1.0 + r))
            h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.006))))
            lo = min(o, c) * max(0.5, 1.0 - abs(float(rng.normal(0.0, 0.006))))
            v = float(1e6 + rng.uniform(0, 5e5))
            amt = float(v * c)
            raw_local[idx, t] = [o, h, lo, c, v, amt]
            hist.append({
                "timestamp": f"2026-10-{(t % 28) + 1:02d}",
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": v,
                "amount": amt,
            })
            px = c
        items.append({
            "id": f"SYNTH_{idx:03d}",
            "asof_date": "2026-12-02",
            "sector_id": idx % 20,
            "size_percentile": float((idx + 1) / (n_items + 1)),
            "c2_pred_d10": float(rng.normal(0.0, 0.02)),
            "history": hist,
        })

    payload = {
        "items": items,
        "profiles": ["g39_compact", "g40_ftmini", "v21_micro36"],
        "zscore_batch": False,
        "return_features_fp16_b64": True,
        "compute_cross_section_fusion": True,
    }
    r1 = session.post(f"{base}/predict-v2-batch", json=payload, timeout=request_timeout)
    r1.raise_for_status()
    b1 = r1.json()
    r2 = session.post(f"{base}/predict-v2-batch", json=payload, timeout=request_timeout)
    r2.raise_for_status()
    b2 = r2.json()

    b64_1 = b1["batch_features_fp16_b64"]
    b64_2 = b2["batch_features_fp16_b64"]
    m39_1 = decode_fp16_b64_matrix(b64_1["g39_compact"], n_items, PROFILE_DIMS["g39_compact"])
    m39_2 = decode_fp16_b64_matrix(b64_2["g39_compact"], n_items, PROFILE_DIMS["g39_compact"])
    m40_1 = decode_fp16_b64_matrix(b64_1["g40_ftmini"], n_items, PROFILE_DIMS["g40_ftmini"])
    mmic_1 = decode_fp16_b64_matrix(b64_1["v21_micro36"], n_items, PROFILE_DIMS["v21_micro36"])

    # Compare decoded G39/G40 linear heads against Modal's own server-side pillar_scores (fp16 quantization tolerance)
    d39 = np.load(vault_dir / "g39" / "g39_heads.npz")
    d40 = np.load(vault_dir / "g40" / "g40_heads.npz")
    x39_z = zscore_cross_section(m39_1)
    x40_z = zscore_cross_section(m40_1)
    loc_g39_fwd = standardize_1d(x39_z @ d39["mc2_fwd5_10"])
    srv_g39_fwd = np.asarray([it["pillar_scores"]["p_g39_minic2_ridge_fwd5_10"] for it in b1["results"]], dtype=np.float64)
    loc_g40_nw = standardize_1d(x40_z @ d40["joint_nowhipsaw"])
    srv_g40_nw = np.asarray([it["pillar_scores"]["p_g40_joint_ridge_nowhipsaw"] for it in b1["results"]], dtype=np.float64)

    loc_mic = extract_36d_microstructure_batch(raw_local, normalize=False).astype(np.float16).astype(np.float32)
    mic_max_diff = float(np.max(np.abs(mmic_1 - loc_mic)))
    g39_det_diff = float(np.max(np.abs(m39_1 - m39_2)))
    g39_head_diff = float(np.max(np.abs(loc_g39_fwd - srv_g39_fwd)))
    g40_head_diff = float(np.max(np.abs(loc_g40_nw - srv_g40_nw)))

    if mic_max_diff > 1e-2 or g39_det_diff > 0.0 or g39_head_diff > 1e-2 or g40_head_diff > 1e-2:
        raise AssertionError(
            f"Online endpoint parity failed: mic={mic_max_diff}, det={g39_det_diff}, g39_hd={g39_head_diff}, g40_hd={g40_head_diff}"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "online_endpoint_verification",
        "health": health,
        "determinism_max_abs_diff": g39_det_diff,
        "v21_micro36_fp16_max_abs_diff": mic_max_diff,
        "g39_ridge_fp16_max_abs_diff": g39_head_diff,
        "g40_ridge_fp16_max_abs_diff": g40_head_diff,
        "verified": True,
    }


def _pit_rank_pct_centered(values: np.ndarray) -> np.ndarray:
    """Rank-percentile in [-0.5, 0.5] matching G44 training/OOS extraction."""
    r = pd.Series(values).rank(pct=True, method="average").to_numpy(dtype=np.float64) - 0.5
    return np.nan_to_num(r, nan=0.0)


def _pit_standardize_1d(arr: np.ndarray) -> np.ndarray:
    """Unclipped cross-sectional z-score matching G44 training/OOS extraction."""
    a = np.asarray(arr, dtype=np.float64)
    a = a - a.mean()
    return a / max(float(a.std()), 1e-6)


def resolve_g44_heads_path(explicit_path: Path | None = None) -> Path | None:
    """Locate frozen G44 PIT veto linear heads (version-controlled `.npz` first, then scratch fallback)."""
    candidates = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    candidates.extend([DEFAULT_G44_VETO_HEADS, FALLBACK_G44_HEADS])
    for cand in candidates:
        if cand is not None and cand.is_file():
            return cand
    return None


def build_pit_index_from_df(
    df: pd.DataFrame,
    *,
    asof_cutoff: str | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Build causal per-code PIT lookup arrays from a bounded fundamentals DataFrame."""
    if df.empty:
        return {}, {"row_count": 0, "unique_codes": 0, "max_pub_date": None, "max_stat_date": None}

    work = df.copy()
    work["pub_date"] = work["pub_date"].astype(str)
    work["stat_date"] = work["stat_date"].astype(str)
    max_pub = str(work["pub_date"].max())
    max_stat = str(work["stat_date"].max())
    if asof_cutoff is not None:
        if max_pub > asof_cutoff:
            raise RuntimeError(f"Causal PIT pub_date guard tripped: {max_pub} > {asof_cutoff}")
        if max_stat > asof_cutoff:
            raise RuntimeError(f"Causal PIT stat_date guard tripped: {max_stat} > {asof_cutoff}")

    work["code"] = work["code"].astype(str).str.split(".").str[-1].str.zfill(6)
    work["pub_day"] = (
        pd.to_datetime(work["pub_date"]).astype("datetime64[ns]").astype("int64") // 86_400_000_000_000
    )
    work = work.sort_values(["code", "pub_day", "stat_date"]).drop_duplicates(subset=["code", "pub_day"], keep="last")

    index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, grp in work.groupby("code", sort=False):
        days = grp["pub_day"].to_numpy(dtype=np.int64, copy=True)
        vals = grp[PIT_VETO_RAW_COLS].to_numpy(dtype=np.float64, copy=True)
        vals[:, 13] = -vals[:, 13]  # -liability_to_asset (higher solvency = better)
        index[str(code)] = (days, vals)

    meta = {
        "row_count": int(len(work)),
        "unique_codes": int(len(index)),
        "max_pub_date": max_pub,
        "max_stat_date": max_stat,
    }
    return index, meta


def _fetch_causal_pit_fundamentals(conn, asof_d: date, lookback_days: int = 420) -> pd.DataFrame:
    """Fetch strictly causal (`pub_date <= asof_d` and `stat_date <= asof_d`) PIT fundamentals from PostgreSQL."""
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


def extract_pit_neut_18d_causal(
    asof_str: str,
    codes: list[str],
    closes: np.ndarray,
    sec_np: np.ndarray,
    pct_np: np.ndarray,
    rev10_z: np.ndarray,
    pit_index: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal PIT backward lookup (`pub_date <= asof_str`) + FWL sector/size/rev10 neutralization (`[N, 18]`)."""
    n = len(codes)
    n_ratios = len(PIT_VETO_RAW_COLS)
    asof_day = int(pd.Timestamp(asof_str).as_unit("ns").value // 86_400_000_000_000)
    raw = np.full((n, n_ratios), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    freshness = np.zeros(n, dtype=np.float64)

    for i, raw_code in enumerate(codes):
        code6 = str(raw_code).split(".")[-1].zfill(6)
        ent = pit_index.get(code6)
        if ent is None:
            continue
        p_days, p_vals = ent
        pos = int(np.searchsorted(p_days, asof_day, side="right")) - 1
        if pos < 0:
            continue
        age = asof_day - int(p_days[pos])
        if 0 <= age <= PIT_MAX_STALE_DAYS:
            valid_mask[i] = True
            freshness[i] = 1.0 - float(age) / float(PIT_MAX_STALE_DAYS)
            row = p_vals[pos].copy()
            row[15] = row[15] / max(float(closes[i]), 1e-4)  # ep_ttm
            raw[i] = row

    uniq, inv = np.unique(sec_np, return_inverse=True)
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)

    def _demean_sec(v: np.ndarray) -> np.ndarray:
        sums = np.bincount(inv, weights=v, minlength=len(uniq))
        return v - (sums / np.maximum(counts, 1.0))[inv]

    z_sz = _pit_standardize_1d(_pit_rank_pct_centered(pct_np.astype(np.float64)))
    z_rv = _pit_standardize_1d(rev10_z.astype(np.float64))
    z_mat = np.column_stack([_demean_sec(z_sz), _demean_sec(z_rv)])
    ztz = z_mat.T @ z_mat + 1e-4 * np.eye(2)

    neut = np.zeros((n, n_ratios), dtype=np.float64)
    for j in range(n_ratios):
        col = raw[:, j]
        fin = np.isfinite(col)
        col_z = np.zeros(n, dtype=np.float64)
        if fin.sum() >= 10:
            sub = col[fin]
            sub = np.clip(sub, np.quantile(sub, 0.01), np.quantile(sub, 0.99))
            col_z[fin] = np.clip(_pit_standardize_1d(_pit_rank_pct_centered(sub)), -5.0, 5.0)
        dm = _demean_sec(col_z)
        beta = np.linalg.solve(ztz, z_mat.T @ dm)
        neut[:, j] = np.clip(_pit_standardize_1d(dm - z_mat @ beta), -5.0, 5.0)

    valid_f = valid_mask.astype(np.float64) - float(valid_mask.mean())
    fresh_z = _pit_standardize_1d(freshness) if valid_mask.sum() >= 10 else np.zeros(n, dtype=np.float64)
    pit_18d = np.column_stack([neut, valid_f, fresh_z]).astype(np.float32)
    return pit_18d, valid_mask


def compute_g44_pit_veto_signals(
    asof_str: str,
    codes: list[str],
    closes: np.ndarray,
    sec_np: np.ndarray,
    pct_np: np.ndarray,
    rev10_z: np.ndarray,
    pit_index: dict[str, tuple[np.ndarray, np.ndarray]],
    g44_heads_path: Path,
    *,
    veto_quantile: float = PIT_VETO_QUANTILE,
) -> dict[str, Any]:
    """Compute frozen G44 causal PIT ridge pillar and bottom-10% distress veto mask."""
    pit_18d, valid_mask = extract_pit_neut_18d_causal(
        asof_str, codes, closes, sec_np, pct_np, rev10_z, pit_index
    )
    hd = np.load(g44_heads_path)
    w_cvar = hd["pit_neut_cvar"].astype(np.float32)
    w_fwd = hd["pit_neut_fwd5_10"].astype(np.float32)
    s_cvar = _pit_standardize_1d(pit_18d @ w_cvar).astype(np.float32)
    s_fwd = _pit_standardize_1d(pit_18d @ w_fwd).astype(np.float32)
    pit_comb = 0.5 * s_cvar + 0.5 * s_fwd
    pit_ridge = _pit_standardize_1d(pit_comb).astype(np.float64)
    pit_pct = rank_pct_average(pit_comb.astype(np.float64))
    veto_mask = (valid_mask & (pit_pct <= float(veto_quantile))).astype(np.float64)
    n = max(len(codes), 1)
    valid_cnt = int(valid_mask.sum())
    veto_cnt = int((veto_mask > 0.5).sum())
    return {
        "p_g44_pit_neut_ridge": pit_ridge,
        "p_g44_pit_veto_mask": veto_mask,
        "pit_valid_mask": valid_mask,
        "valid_count": valid_cnt,
        "valid_ratio": float(valid_cnt / n),
        "veto_count": veto_cnt,
        "veto_rate_pct": float(veto_cnt * 100.0 / n),
        "veto_quantile": float(veto_quantile),
        "heads_path": str(g44_heads_path),
    }


def apply_pit_veto_to_score(base_score: np.ndarray, veto_mask: np.ndarray) -> np.ndarray:
    """Apply causal G44 bottom-10% PIT distress veto to a cross-sectional score vector."""
    r_base = rank_pct_average(np.asarray(base_score, dtype=np.float64))
    veto = np.asarray(veto_mask, dtype=np.float64) > 0.5
    return np.where(veto, r_base - 1.0, r_base)


def _fetch_causal_breadth_series(conn, asof_d: date, lookback_days: int = 55) -> pd.Series:
    """Compute strictly `date <= asof_d` equal-weight MA20 breadth series from PostgreSQL."""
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
            SELECT date,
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
            (asof_d, lookback_days + 25),
        )
        rows = cur.fetchall()
    if not rows:
        raise RuntimeError(f"No breadth history found <= {asof_d}")
    dates = [r[0].isoformat() for r in rows]
    vals = [float(r[2]) / float(max(int(r[1]), 1)) for r in rows]
    return pd.Series(vals, index=dates, dtype=np.float64).iloc[-lookback_days:]


def _score_g39_g40_v21_cpu(
    x39: np.ndarray,
    x40: np.ndarray,
    x_mic: np.ndarray,
    e2e_raw: np.ndarray,
    ctx_np: np.ndarray,
    c2_vec: np.ndarray | None,
    vault_dir: Path,
    g42_heads_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run exact full-cross-section CPU scoring for G39 (Mini+C2), G40 (FT-Mini+C2), V2.1 Micro36, and ensembles."""
    import lightgbm as lgb
    import torch
    from g39_tailshield_fwd_light_distill_entry import _build_stu_nn
    from g40_mini_tailaware_gentle_ft_entry import G40CrossStockTailNet, G40DualTailShieldMLP

    pillars: dict[str, np.ndarray] = {}

    # 1. G39 Mini+C2 pillars
    d39 = np.load(vault_dir / "g39" / "g39_heads.npz")
    raw39: dict[str, np.ndarray] = {}
    for k in G39_MC2_ANCHORS:
        sl = G39_SL_C2 if k.startswith("c2_") else (G39_SL_MINI if k == "mini_cvar" else G39_SL_MC2)
        raw39[k] = standardize_1d(x39[:, sl].astype(np.float64) @ d39[k].astype(np.float64)).astype(np.float64)
    pillars["p_g39_minic2_ridge_cvar"] = raw39["mc2_cvar"]
    pillars["p_g39_minic2_ridge_liqcvar"] = raw39["mc2_liqcvar"]
    pillars["p_g39_minic2_ridge_fwd5_10"] = raw39["mc2_fwd5_10"]

    zc2_39 = zscore_cross_section(x39[:, G39_SL_C2] @ d39["u_c2"].astype(np.float32), clip_val=5.0)
    zmn_39 = zscore_cross_section(x39[:, G39_SL_MINI] @ d39["u_mini"].astype(np.float32), clip_val=5.0)
    x_mc2 = np.concatenate(
        [np.column_stack([raw39[k] for k in G39_MC2_ANCHORS]).astype(np.float32), zc2_39, zmn_39, ctx_np], axis=1
    ).astype(np.float32)

    m39 = torch.load(vault_dir / "g39" / "g39_models.pt", map_location="cpu", weights_only=False)
    xt_mc2 = torch.from_numpy(x_mc2)
    with torch.inference_mode():
        for name in ("g39_minic2_dual_mlp", "g39_minic2_xstock"):
            spec = m39["nn_specs"][name]
            mods = []
            for sd in spec["states"]:
                mod = _build_stu_nn(spec["kind"], spec["in_dim"], spec["n_anc"])
                mod.load_state_dict(sd)
                mod.eval()
                mods.append(mod)
            if spec["kind"] == "dual_mlp":
                outs = [mod(xt_mc2) for mod in mods]
                mc_z = standardize_1d(np.mean([o[0].numpy() for o in outs], axis=0))
                mf_z = standardize_1d(np.mean([o[1].numpy() for o in outs], axis=0))
                mfl_z = standardize_1d(np.mean([o[2].numpy() for o in outs], axis=0))
                pillars["p_g39_minic2_mlp_cvar_shield"] = standardize_1d(mc_z + 0.35 * mfl_z)
                pillars["p_g39_minic2_mlp_fwd"] = mf_z
                pillars["p_g39_minic2_mlp_cont_shield"] = standardize_1d(0.55 * mc_z + 0.45 * mf_z + 0.25 * mfl_z)
            else:
                pillars["p_g39_minic2_xstock_tail"] = standardize_1d(np.mean([mod(xt_mc2).numpy() for mod in mods], axis=0))

    b39_cvar = lgb.Booster(model_file=str(vault_dir / "g39" / "g39_lgbm_minic2_cvar.txt"))
    b39_fwd = lgb.Booster(model_file=str(vault_dir / "g39" / "g39_lgbm_minic2_fwd.txt"))
    pillars["p_g39_minic2_lgbm_cvar"] = standardize_1d(b39_cvar.predict(x_mc2, num_threads=2))
    pillars["p_g39_minic2_lgbm_fwd5_10"] = standardize_1d(b39_fwd.predict(x_mc2, num_threads=2))

    # 2. G40 FT-Mini+C2 pillars
    d40 = np.load(vault_dir / "g40" / "g40_heads.npz")
    raw40: dict[str, np.ndarray] = {}
    for k in G40_ANCHORS:
        sl = G40_SL_FTM if k.startswith("ftmini_") else G40_SL_ALL
        raw40[k] = standardize_1d(x40[:, sl].astype(np.float64) @ d40[k].astype(np.float64)).astype(np.float64)
    pillars["p_g40_ftmini_l45_e2e"] = standardize_1d(e2e_raw.astype(np.float64))
    pillars["p_g40_ftmini_ridge_nowhipsaw"] = raw40["ftmini_nowhipsaw"]
    pillars["p_g40_joint_ridge_nowhipsaw"] = raw40["joint_nowhipsaw"]
    pillars["p_g40_joint_ridge_fwd5_10"] = raw40["joint_fwd5_10"]

    z_pca40 = zscore_cross_section(
        np.concatenate(
            [x40[:, G40_SL_FTM] @ d40["u_ftm"].astype(np.float32), x40[:, G40_SL_C2] @ d40["u_c2"].astype(np.float32)],
            axis=1,
        ),
        clip_val=5.0,
    )
    x_feat40 = np.concatenate(
        [np.column_stack([raw40[k] for k in G40_ANCHORS]).astype(np.float32), z_pca40, ctx_np], axis=1
    ).astype(np.float32)

    m40 = torch.load(vault_dir / "g40" / "g40_models.pt", map_location="cpu", weights_only=False)
    xt_40 = torch.from_numpy(x_feat40)
    with torch.inference_mode():
        for name, col_out in [("g40_joint_xstock", "p_g40_joint_xstock_tail"), ("g40_joint_dual_cvar", "p_g40_joint_dual_cvar_shield"), ("g40_joint_dual_cont", "p_g40_joint_dual_cont_shield")]:
            spec = m40["nn_specs"][name]
            if spec["kind"] == "dual":
                vals = []
                for sd in spec["states"]:
                    mod = G40DualTailShieldMLP()
                    mod.load_state_dict(sd)
                    mod.eval()
                    mu, fl = mod(xt_40)
                    vals.append((mu + 0.35 * fl).numpy())
                pillars[col_out] = standardize_1d(np.mean(vals, axis=0))
            else:
                vals = []
                for sd in spec["states"]:
                    mod = G40CrossStockTailNet()
                    mod.load_state_dict(sd)
                    mod.eval()
                    vals.append(mod(xt_40).numpy())
                pillars[col_out] = standardize_1d(np.mean(vals, axis=0))

    b40_cvar = lgb.Booster(model_file=str(vault_dir / "g40" / "g40_lgbm_cvar10.txt"))
    b40_fwd = lgb.Booster(model_file=str(vault_dir / "g40" / "g40_lgbm_fwd5_10.txt"))
    pillars["p_g40_joint_lgbm_cvar10"] = standardize_1d(b40_cvar.predict(x_feat40, num_threads=2))
    pillars["p_g40_joint_lgbm_fwd5_10"] = standardize_1d(b40_fwd.predict(x_feat40, num_threads=2))

    # 3. V2.1 Chronos-free 36d microstructure pillar
    if g42_heads_path.is_file():
        w_mic = np.load(g42_heads_path)["micro_cvar"].astype(np.float64)
        pillars["p_v21_micro_cvar"] = standardize_1d(x_mic.astype(np.float64) @ w_mic)

    if c2_vec is not None:
        pillars["c2"] = c2_vec.astype(np.float64)

    live_recipes = {
        "W5_LIGHT_NOG32_G40_FTMINI": V2_ENSEMBLES["W5_LIGHT_NOG32_G40_FTMINI"],
        "W5_LIGHT_NOG32_G39_TAILFWD_V2": [
            "r_c2",
            "r_p_g39_minic2_ridge_fwd5_10",
            "r_p_g39_minic2_mlp_cont_shield",
            "r_p_g39_minic2_xstock_tail",
            "r_p_g39_minic2_lgbm_cvar",
        ],
    }
    fused = DualCoreEngineV2.score_cross_section(pillars, live_recipes)
    if "W5_LIGHT_NOG32_G40_FTMINI" in fused and "p_v21_micro_cvar" in pillars:
        r_g40 = rank_pct_average(fused["W5_LIGHT_NOG32_G40_FTMINI"])
        r_mic = rank_pct_average(pillars["p_v21_micro_cvar"])
        fused["V21_G40_FTMINI_PLUS_MICRO36_10PCT"] = 0.90 * r_g40 + 0.10 * r_mic
    return pillars, fused


def _build_top10_cap2_invvol_basket(
    codes: list[str],
    sector_ids: np.ndarray,
    sector_labels: list[str],
    scores: np.ndarray,
    vol20: np.ndarray,
    med_amt20: np.ndarray,
    target_exposure_ratio: float,
    *,
    k: int = 10,
    max_per_sector: int = 2,
    liq_threshold: float = 5e7,
    pit_veto_mask: np.ndarray | None = None,
    pit_neut_ridge: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Build causal Study E3 Top-10 target basket respecting sector cap, PIT veto & inverse-vol weights."""
    order = np.argsort(-np.nan_to_num(scores, nan=-1e9), kind="mergesort")
    use_liq = int((med_amt20 >= liq_threshold).sum()) >= 500
    chosen: list[int] = []
    sec_counts: dict[int, int] = {}
    for idx in order:
        if pit_veto_mask is not None and float(pit_veto_mask[idx]) > 0.5:
            continue
        if use_liq and med_amt20[idx] < liq_threshold:
            continue
        sec = int(sector_ids[idx])
        if sec >= 0 and sec_counts.get(sec, 0) >= max_per_sector:
            continue
        chosen.append(int(idx))
        if sec >= 0:
            sec_counts[sec] = sec_counts.get(sec, 0) + 1
        if len(chosen) >= k:
            break

    if not chosen:
        return []
    inv_v = np.asarray([1.0 / max(float(vol20[i]), 0.005) for i in chosen], dtype=np.float64)
    norm_w = inv_v / inv_v.sum()
    basket = []
    for pos, idx in enumerate(chosen):
        item: dict[str, Any] = {
            "rank": pos + 1,
            "code": codes[idx],
            "sector_id": int(sector_ids[idx]),
            "sector_label": sector_labels[idx],
            "score": float(scores[idx]),
            "vol20": float(vol20[idx]),
            "med_amt_20d": float(med_amt20[idx]),
            "weight_equal_if_100pct": round(1.0 / len(chosen), 6),
            "weight_inv_vol_unscaled": round(float(norm_w[pos]), 6),
            "target_weight": round(float(norm_w[pos] * target_exposure_ratio), 6),
        }
        if pit_veto_mask is not None:
            item["pit_vetoed"] = bool(float(pit_veto_mask[idx]) > 0.5)
        if pit_neut_ridge is not None:
            item["pit_neut_ridge"] = round(float(pit_neut_ridge[idx]), 6)
        basket.append(item)
    return basket


def run_live_v2_shadow(
    asof_str: str,
    sector_map_path: Path,
    inference_url: str,
    output_root: Path,
    batch_size: int = 64,
    request_timeout: int = 240,
    *,
    vault_dir: Path = DEFAULT_VAULT_DIR,
    g42_heads_path: Path = DEFAULT_G42_HEADS,
    g44_heads_path: Path | None = None,
    enable_pit_veto: bool = True,
    allow_historical_shadow: bool = False,
) -> dict[str, Any]:
    """Run live full-market Dual-Core V2 / V2.1 + G44 PIT Veto10 shadow inference and save `<output_root>/<asof>/v2_dual_core/`."""
    import psycopg2
    import requests
    import prediction_drill as pd_v1
    from causal_shield_ledger import CausalRegimeShield
    from wave4_common import compute_quad_context_14d

    load_kronos_env()
    if HISTORICAL_SEALED_START <= asof_str <= HISTORICAL_SEALED_END and not allow_historical_shadow:
        raise RuntimeError(
            f"Refusing live shadow inside sealed adjudication window {asof_str} "
            f"({HISTORICAL_SEALED_START}..{HISTORICAL_SEALED_END}) without --allow-historical-shadow"
        )
    if not inference_url:
        raise RuntimeError("--inference-url or KRONOS_V2_INFERENCE_URL is required for live mode")

    out_dir = resolve_v2_output_dir(output_root, asof_str)
    batches_dir = out_dir / "_batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    resolved_g44_heads = resolve_g44_heads_path(g44_heads_path) if enable_pit_veto else None

    asof_d = date.fromisoformat(asof_str)
    sectors = pd_v1.load_sector_map(sector_map_path)
    pit_df = pd.DataFrame()
    with psycopg2.connect(pd_v1.database_url()) as conn:
        rows, dates = pd_v1.load_audit_rows(conn, asof_d)
        classified, counts = pd_v1.classify(rows, sectors)
        eligible = classified.loc[classified["reason"] == "eligible"].sort_values("code").copy().reset_index(drop=True)
        codes = eligible["code"].astype(str).tolist()
        sector_ids = eligible["sector_id"].to_numpy(dtype=np.int64)
        sector_labels = eligible["sector_label"].astype(str).tolist()
        pct_all = eligible["size_percentile"].to_numpy(dtype=np.float32)

        # Fetch causal breadth series up to `asof_d`
        breadth_series = _fetch_causal_breadth_series(conn, asof_d)
        shield_status = CausalRegimeShield.decide_asof_tier(breadth_series)

        # Fetch strictly causal PIT fundamentals (`pub_date <= asof_d`, `stat_date <= asof_d`)
        if resolved_g44_heads is not None:
            pit_df = _fetch_causal_pit_fundamentals(conn, asof_d)

        # Fetch & adjust 120-bar OHLCVA histories in DB chunks (512 symbols per SQL query)
        hist_by_code: dict[str, tuple[np.ndarray, list[str]]] = {}
        for sql_off in range(0, len(codes), 512):
            sub_codes = codes[sql_off : sql_off + 512]
            hist_df = pd_v1.load_histories(conn, sub_codes, dates)
            for c_str, grp in hist_df.groupby("code", sort=False):
                grp_s = grp.sort_values("date").copy()
                latest_fac = float(grp_s.iloc[-1]["adj_factor"])
                ratio = grp_s["adj_factor"].to_numpy(dtype=np.float64) / latest_fac
                for col in ("open", "high", "low", "close"):
                    grp_s[col] = grp_s[col].to_numpy(dtype=np.float64) * ratio
                mat = grp_s[["open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float32)
                ts_list = [d_val.isoformat() for d_val in grp_s["date"]]
                hist_by_code[str(c_str)] = (mat, ts_list)

    n_stocks = len(codes)
    raw_all = np.stack([hist_by_code[c][0] for c in codes], axis=0).astype(np.float32)
    sym_proxy = [(raw_all[i],) for i in range(n_stocks)]
    ctx_np, ctx_stats = compute_quad_context_14d(
        sym_proxy, np.arange(n_stocks, dtype=np.int32), np.full(n_stocks, 119, dtype=np.int32), pct_all
    )
    vol20 = np.clip(ctx_stats["vol20"], 0.005, 0.15)
    med_amt20 = np.median(raw_all[:, -20:, 5].astype(np.float64), axis=1)
    asof_closes = raw_all[:, -1, 3].astype(np.float64)

    # Call Modal V2 endpoint in resumable batch_size=64 chunks with fp16_b64 return
    session = requests.Session()
    api_key = os.getenv("KRONOS_API_KEY", "").strip()
    if api_key:
        session.headers["Authorization"] = f"Bearer {api_key}"
    endpoint = inference_url.rstrip("/") + "/predict-v2-batch"

    x39_parts, x40_parts, xmic_parts, e2e_parts = [], [], [], []
    for off in range(0, n_stocks, batch_size):
        b_codes = codes[off : off + batch_size]
        cache_path = batches_dir / f"batch_{off:05d}.npz"
        loaded_ok = False
        if cache_path.is_file():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                if cached["codes"].tolist() == b_codes:
                    x39_parts.append(cached["g39"])
                    x40_parts.append(cached["g40"])
                    xmic_parts.append(cached["v21"])
                    e2e_parts.append(cached["e2e"])
                    loaded_ok = True
            except Exception:
                loaded_ok = False

        if loaded_ok:
            continue

        items = []
        for idx_in_batch, code_str in enumerate(b_codes):
            g_idx = off + idx_in_batch
            mat, ts_list = hist_by_code[code_str]
            items.append({
                "id": code_str,
                "asof_date": asof_str,
                "sector_id": int(sector_ids[g_idx]),
                "size_percentile": float(pct_all[g_idx]),
                "history": [
                    {
                        "timestamp": ts_list[t],
                        "open": float(mat[t, 0]),
                        "high": float(mat[t, 1]),
                        "low": float(mat[t, 2]),
                        "close": float(mat[t, 3]),
                        "volume": float(mat[t, 4]),
                        "amount": float(mat[t, 5]),
                    }
                    for t in range(len(ts_list))
                ],
            })
        resp = session.post(
            endpoint,
            json={
                "items": items,
                "profiles": ["g39_compact", "g40_ftmini", "v21_micro36"],
                "zscore_batch": False,
                "return_features_fp16_b64": True,
                "compute_cross_section_fusion": False,
            },
            timeout=request_timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        b64_map = body["batch_features_fp16_b64"]
        g39_b = np.frombuffer(base64.b64decode(b64_map["g39_compact"]), dtype=np.float16).reshape(len(b_codes), PROFILE_DIMS["g39_compact"])
        g40_b = np.frombuffer(base64.b64decode(b64_map["g40_ftmini"]), dtype=np.float16).reshape(len(b_codes), PROFILE_DIMS["g40_ftmini"])
        mic_b = np.frombuffer(base64.b64decode(b64_map["v21_micro36"]), dtype=np.float16).reshape(len(b_codes), PROFILE_DIMS["v21_micro36"])
        e2e_b = np.asarray(body["e2e_raw_f32"], dtype=np.float32)

        np.savez(cache_path, codes=np.asarray(b_codes), g39=g39_b, g40=g40_b, v21=mic_b, e2e=e2e_b)
        x39_parts.append(g39_b)
        x40_parts.append(g40_b)
        xmic_parts.append(mic_b)
        e2e_parts.append(e2e_b)

    raw_x39 = np.concatenate(x39_parts, axis=0).astype(np.float32)
    raw_x40 = np.concatenate(x40_parts, axis=0).astype(np.float32)
    raw_xmic = np.concatenate(xmic_parts, axis=0).astype(np.float32)
    e2e_raw = np.concatenate(e2e_parts, axis=0).astype(np.float32)

    x39_full = zscore_cross_section(raw_x39, clip_val=5.0)
    x40_full = zscore_cross_section(raw_x40, clip_val=5.0)
    xmic_full = zscore_cross_section(raw_xmic, clip_val=5.0)

    # Read ONLY predicted_return_d10 (`c2`) from same-day V1 ranking.csv if present (zero future peek)
    c2_vec: np.ndarray | None = None
    v1_c2_matched = 0
    v1_ranking_path = output_root / asof_str / "full_market" / "ranking.csv"
    if v1_ranking_path.is_file():
        v1_df = pd.read_csv(v1_ranking_path, usecols=["code", "predicted_return_d10"])
        c2_map = dict(zip(v1_df["code"].astype(str), pd.to_numeric(v1_df["predicted_return_d10"], errors="coerce")))
        c2_series = np.asarray([c2_map.get(c, np.nan) for c in codes], dtype=np.float64)
        v1_c2_matched = int(np.isfinite(c2_series).sum())
        if v1_c2_matched >= int(0.95 * n_stocks):
            med_c2 = float(np.nanmedian(c2_series))
            c2_vec = np.where(np.isfinite(c2_series), c2_series, med_c2)

    pillars, fused = _score_g39_g40_v21_cpu(
        x39_full, x40_full, xmic_full, e2e_raw, ctx_np, c2_vec, vault_dir, g42_heads_path
    )

    pit_veto_mask: np.ndarray | None = None
    pit_neut_ridge: np.ndarray | None = None
    pit_veto_status: dict[str, Any] = {
        "enabled": False,
        "reason": "disabled" if not enable_pit_veto else "heads_or_db_unavailable",
    }
    profiles_used = ["g39_compact", "g40_ftmini", "v21_micro36"]

    if resolved_g44_heads is not None and not pit_df.empty:
        pit_index, pit_meta = build_pit_index_from_df(pit_df, asof_cutoff=asof_str)
        pit_res = compute_g44_pit_veto_signals(
            asof_str,
            codes,
            asof_closes,
            sector_ids,
            pct_all,
            ctx_np[:, 2],
            pit_index,
            resolved_g44_heads,
            veto_quantile=PIT_VETO_QUANTILE,
        )
        if pit_res["valid_ratio"] >= PIT_VETO_MIN_COVERAGE:
            pit_neut_ridge = pit_res["p_g44_pit_neut_ridge"]
            pit_veto_mask = pit_res["p_g44_pit_veto_mask"]
            pillars["p_g44_pit_neut_ridge"] = pit_neut_ridge
            if "W5_LIGHT_NOG32_G40_FTMINI" in fused:
                fused["W7_G40_G44_VETO10"] = apply_pit_veto_to_score(
                    fused["W5_LIGHT_NOG32_G40_FTMINI"], pit_veto_mask
                )
            if "V21_G40_FTMINI_PLUS_MICRO36_10PCT" in fused:
                fused["W7_V21_G40_MICRO36_G44_VETO10"] = apply_pit_veto_to_score(
                    fused["V21_G40_FTMINI_PLUS_MICRO36_10PCT"], pit_veto_mask
                )
            if "W5_LIGHT_NOG32_G39_TAILFWD_V2" in fused:
                fused["W7_G39_G44_VETO10"] = apply_pit_veto_to_score(
                    fused["W5_LIGHT_NOG32_G39_TAILFWD_V2"], pit_veto_mask
                )
            profiles_used.append("g44_pit_veto10")
            pit_veto_status = {
                "enabled": True,
                "veto_quantile": pit_res["veto_quantile"],
                "valid_count": pit_res["valid_count"],
                "valid_ratio": round(pit_res["valid_ratio"], 6),
                "veto_count": pit_res["veto_count"],
                "veto_rate_pct": round(pit_res["veto_rate_pct"], 4),
                "max_pub_date": pit_meta["max_pub_date"],
                "max_stat_date": pit_meta["max_stat_date"],
                "heads_file": resolved_g44_heads.name,
            }
        else:
            pit_veto_status = {
                "enabled": False,
                "reason": f"coverage_below_threshold ({pit_res['valid_ratio']:.3f} < {PIT_VETO_MIN_COVERAGE:.2f})",
                "valid_count": pit_res["valid_count"],
                "valid_ratio": round(pit_res["valid_ratio"], 6),
                "max_pub_date": pit_meta["max_pub_date"],
                "max_stat_date": pit_meta["max_stat_date"],
            }

    out_cols: dict[str, Any] = {
        "asof": asof_str,
        "code": codes,
        "sector_id": sector_ids,
        "sector_label": sector_labels,
        "size_percentile": pct_all,
        "vol20": vol20,
        "med_amt_20d": med_amt20,
    }
    if pit_veto_mask is not None:
        out_cols["p_g44_pit_veto_mask"] = pit_veto_mask
    for k, vec in pillars.items():
        if not np.isfinite(vec).all():
            raise RuntimeError(f"Non-finite values in live V2 pillar {k}")
        out_cols[k] = vec
    for k, vec in fused.items():
        if not np.isfinite(vec).all():
            raise RuntimeError(f"Non-finite values in live V2 ensemble {k}")
        out_cols[k] = vec

    if "W7_G40_G44_VETO10" in fused:
        primary_col = "W7_G40_G44_VETO10"
    elif "V21_G40_FTMINI_PLUS_MICRO36_10PCT" in fused:
        primary_col = "V21_G40_FTMINI_PLUS_MICRO36_10PCT"
    elif "W5_LIGHT_NOG32_G40_FTMINI" in fused:
        primary_col = "W5_LIGHT_NOG32_G40_FTMINI"
    else:
        primary_col = "p_g40_joint_xstock_tail"
    out_cols["primary_score"] = out_cols[primary_col]
    out_cols["rank_primary"] = pd.Series(out_cols[primary_col]).rank(ascending=False, method="first").astype(int)
    out_cols["rank_percentile_primary"] = rank_pct_average(np.asarray(out_cols[primary_col], dtype=np.float64))

    df_out = pd.DataFrame(out_cols).sort_values("rank_primary").reset_index(drop=True)
    df_out.to_csv(out_dir / "ranking_v2.csv", index=False)

    basket = _build_top10_cap2_invvol_basket(
        codes,
        sector_ids,
        sector_labels,
        np.asarray(out_cols[primary_col], dtype=np.float64),
        vol20,
        med_amt20,
        float(shield_status["target_exposure_ratio"]),
        pit_veto_mask=pit_veto_mask,
        pit_neut_ridge=pit_neut_ridge,
    )
    top10_doc = {
        "schema_version": SCHEMA_VERSION,
        "asof": asof_str,
        "primary_signal": primary_col,
        "shield_status": shield_status,
        "pit_veto_status": pit_veto_status,
        "exec_rule": "CAP2_INVVOL_STEP5_K10",
        "max_per_sector": 2,
        "sizing_mode": "inv_vol20",
        "top10": basket,
    }
    (out_dir / "top10_cap2_invvol.json").write_text(json.dumps(top10_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "asof": asof_str,
        "eligible_count": int(len(df_out)),
        "v1_c2_matched": v1_c2_matched,
        "primary_signal": primary_col,
        "profiles": profiles_used,
        "pillars": sorted(pillars.keys()),
        "ensembles": sorted(fused.keys()),
        "shield_status": shield_status,
        "pit_veto_status": pit_veto_status,
        "top10_codes": [item["code"] for item in basket],
        "reason_counts": dict(sorted(counts.items())),
        "output_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(batches_dir, ignore_errors=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Shadow V2 Dual-Core Drill, Endpoint Verifier & Parity Checker")
    parser.add_argument("--asof", required=False, help="YYYY-MM-DD trading date")
    parser.add_argument("--offline-parity-date", help="Run offline rank-fusion parity check on <= 2026-10-23")
    parser.add_argument("--verify-online-endpoint", action="store_true", help="Verify live Modal V2 /health & fp16_b64 parity")
    parser.add_argument("--live", action="store_true", help="Call Modal Dual-Core V2 canary endpoint")
    parser.add_argument("--allow-historical-shadow", action="store_true", help="Explicit override for 2026-10-24..2026-12-01")
    parser.add_argument("--sector-map", type=Path, default=Path("/opt/kronos-web/webui/symbol_sector_map.json"))
    parser.add_argument("--inference-url", default=os.getenv("KRONOS_V2_INFERENCE_URL", ""))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--vault-dir", type=Path, default=DEFAULT_VAULT_DIR)
    parser.add_argument("--g42-heads", type=Path, default=DEFAULT_G42_HEADS)
    parser.add_argument("--g44-heads", type=Path, default=None, help="Path to frozen G44 PIT veto heads .npz")
    parser.add_argument("--disable-pit-veto", action="store_true", help="Disable causal G44 PIT bottom-10% veto gate")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.offline_parity_date:
        res = run_offline_parity_check(args.offline_parity_date, repo_root=REPO_ROOT, output_root=args.output_root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.verify_online_endpoint:
        res = run_online_endpoint_verification(args.inference_url, vault_dir=args.vault_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.live:
        if not args.asof:
            parser.error("--asof is required with --live")
        res = run_live_v2_shadow(
            args.asof,
            args.sector_map,
            args.inference_url,
            args.output_root,
            args.batch_size,
            vault_dir=args.vault_dir,
            g42_heads_path=args.g42_heads,
            g44_heads_path=args.g44_heads,
            enable_pit_veto=not args.disable_pit_veto,
            allow_historical_shadow=args.allow_historical_shadow,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    parser.error("Specify --offline-parity-date, --verify-online-endpoint, or --live --asof YYYY-MM-DD")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Modal T4 GPU Inference Engine for V3 Delivery (`G62_FULL + G44_PIT_Veto10`) & C2-Enhanced Fusion.

Strictly executes inside the Modal GPU container (`kronos-v3-delivery-inference`):
- Method 1 (`POST /predict-v3`):
  104d causal feature extraction -> 6-seed `LiquidDCNSwiGLUV2` on CUDA + 9 institutional Tri-GBDT
  trees (`G62_FULL` primary, `G62_GBDT_TRI` automatic hot-standby) -> `G44_PIT_Veto10` causal
  fundamental distress veto -> `G_BREADTH` causal shield -> `CAP2_INVVOL` Top-10 basket.
- Method 2 (`POST /fuse-c2-enhanced`):
  Cross-sectional `val_1e4` hidden-state Ridge head + `C2 Best` D10 rank blend (`FUSE_VAL_1E4`)
  + `G44_PIT_Veto10` fundamental veto -> single unified C2-Enhanced ranking & Top-10 basket.

The Oracle gateway host NEVER instantiates `V3DeliveryEngine` or runs local model inference;
it only pushes compressed daily market/PIT payloads to Modal and pulls the finished tables.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION_V3 = 3
REQUIRED_BARS = 120
N_OHLCVA_COLS = 6
HIDDEN_DIM_C2 = 512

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

G62_CB_FILES = {
    "cvar10": "g62_cb_cvar10.cbm",
    "nowhip10": "g62_cb_nowhip10.cbm",
    "d1_cvar": "g62_cb_d1_cvar.cbm",
}
G62_XGB_FILES = {
    "cvar10_l2": "g62_xgb_cvar10_l2.ubj",
    "cvar10_huber": "g62_xgb_cvar10_huber.ubj",
    "d1_cvar": "g62_xgb_d1_cvar.ubj",
}
G62_LGB_FILES = {
    "cvar10_l2": "g62_lgb_cvar10_l2.txt",
    "cvar10_huber": "g62_lgb_cvar10_huber.txt",
    "d1_cvar": "g62_lgb_d1_cvar.txt",
}


class V3RequestError(ValueError):
    """Raised when an incoming Modal V3 / C2-Enhanced request violates schema contracts."""


def encode_f32_zlib_b64(arr: np.ndarray) -> str:
    """Pack a contiguous float32 ndarray with zlib + base64 for compact HTTPS transport."""
    buf = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    return base64.b64encode(zlib.compress(buf, level=6)).decode("ascii")


def decode_f32_zlib_b64(blob: str, shape: tuple[int, ...], *, compressed: bool = True) -> np.ndarray:
    """Unpack a base64 (+ optional zlib) float32 ndarray and verify exact element count."""
    raw = base64.b64decode(blob)
    if compressed:
        raw = zlib.decompress(raw)
    arr = np.frombuffer(raw, dtype=np.float32)
    expected = int(np.prod(shape))
    if arr.size != expected:
        raise V3RequestError(f"Decoded float32 buffer has {arr.size} items, expected {expected} for shape {shape}")
    return arr.reshape(shape).copy()


def rank_pct_average(values: np.ndarray) -> np.ndarray:
    """Cross-sectional rank percentile in (0, 1] with average ties."""
    ser = pd.Series(np.asarray(values, dtype=np.float64))
    return ser.rank(pct=True, method="average").fillna(0.5).to_numpy(dtype=np.float64)


def _pit_rank_pct_centered(values: np.ndarray) -> np.ndarray:
    r = pd.Series(values).rank(pct=True, method="average").to_numpy(dtype=np.float64) - 0.5
    return np.nan_to_num(r, nan=0.0)


def _pit_standardize_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    a = a - a.mean()
    return a / max(float(a.std()), 1e-6)


def zscore_hidden_matrix(matrix: np.ndarray, clip_value: float = 5.0) -> np.ndarray:
    """Cross-sectional per-dimension z-score matching `prediction_drill.py` (`head_val_alpha1e4`)."""
    x = np.asarray(matrix, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True)
    std = np.maximum(x.std(axis=0, keepdims=True), 1e-5)
    return np.clip((x - mean) / std, -clip_value, clip_value)


def build_pit_index_from_payload(
    pit_payload: Any,
    *,
    asof_cutoff: str,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Reconstruct causal per-code PIT lookup arrays from JSON rows or columnar payload."""
    if not pit_payload:
        return {}, {"row_count": 0, "unique_codes": 0, "max_pub_date": None, "max_stat_date": None}

    if isinstance(pit_payload, dict) and "codes" in pit_payload:
        codes = pit_payload.get("codes") or []
        pub_dates = pit_payload.get("pub_dates") or []
        stat_dates = pit_payload.get("stat_dates") or []
        n_rows = len(codes)
        if not n_rows:
            return {}, {"row_count": 0, "unique_codes": 0, "max_pub_date": None, "max_stat_date": None}
        vals_mat = decode_f32_zlib_b64(
            pit_payload["values_f32_zlib_b64"],
            (n_rows, len(PIT_VETO_RAW_COLS)),
            compressed=True,
        ).astype(np.float64)
        work = pd.DataFrame({"code": codes, "pub_date": pub_dates, "stat_date": stat_dates})
        for idx, col in enumerate(PIT_VETO_RAW_COLS):
            work[col] = vals_mat[:, idx]
    elif isinstance(pit_payload, list):
        work = pd.DataFrame(pit_payload)
        if work.empty:
            return {}, {"row_count": 0, "unique_codes": 0, "max_pub_date": None, "max_stat_date": None}
        for col in PIT_VETO_RAW_COLS:
            work[col] = pd.to_numeric(work.get(col), errors="coerce")
    else:
        raise V3RequestError("pit_data must be a columnar dict or list of row objects")

    work["pub_date"] = work["pub_date"].astype(str)
    work["stat_date"] = work["stat_date"].astype(str)
    max_pub = str(work["pub_date"].max())
    max_stat = str(work["stat_date"].max())
    if max_pub > asof_cutoff:
        raise V3RequestError(f"Causal PIT pub_date guard tripped: {max_pub} > {asof_cutoff}")
    if max_stat > asof_cutoff:
        raise V3RequestError(f"Causal PIT stat_date guard tripped: {max_stat} > {asof_cutoff}")

    work["code"] = work["code"].astype(str).str.split(".").str[-1].str.zfill(6)
    work["pub_day"] = (
        pd.to_datetime(work["pub_date"]).astype("datetime64[ns]").astype("int64") // 86_400_000_000_000
    )
    work = work.sort_values(["code", "pub_day", "stat_date"]).drop_duplicates(
        subset=["code", "pub_day"], keep="last"
    )

    index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, grp in work.groupby("code", sort=False):
        days = grp["pub_day"].to_numpy(dtype=np.int64, copy=True)
        vals = grp[PIT_VETO_RAW_COLS].to_numpy(dtype=np.float64, copy=True)
        vals[:, 13] = -vals[:, 13]  # -liability_to_asset
        index[str(code)] = (days, vals)

    return index, {
        "row_count": int(len(work)),
        "unique_codes": int(len(index)),
        "max_pub_date": max_pub,
        "max_stat_date": max_stat,
    }


def compute_g44_pit_signals_from_weights(
    asof_str: str,
    codes: list[str],
    closes: np.ndarray,
    sec_np: np.ndarray,
    pct_np: np.ndarray,
    rev10_z: np.ndarray,
    pit_index: dict[str, tuple[np.ndarray, np.ndarray]],
    w_cvar: np.ndarray,
    w_fwd: np.ndarray,
    *,
    veto_quantile: float = PIT_VETO_QUANTILE,
) -> dict[str, Any]:
    """Exact G44 causal PIT FWL neutralization & bottom-10% distress veto calculation."""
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

    s_cvar = _pit_standardize_1d(pit_18d @ w_cvar).astype(np.float32)
    s_fwd = _pit_standardize_1d(pit_18d @ w_fwd).astype(np.float32)
    pit_comb = 0.5 * s_cvar + 0.5 * s_fwd
    pit_ridge = _pit_standardize_1d(pit_comb).astype(np.float64)
    pit_pct = rank_pct_average(pit_comb.astype(np.float64))
    veto_mask = (valid_mask & (pit_pct <= float(veto_quantile))).astype(np.float64)

    n_safe = max(n, 1)
    valid_cnt = int(valid_mask.sum())
    veto_cnt = int((veto_mask > 0.5).sum())
    return {
        "p_g44_pit_neut_ridge": pit_ridge,
        "p_g44_pit_veto_mask": veto_mask,
        "valid_count": valid_cnt,
        "valid_ratio": float(valid_cnt / n_safe),
        "veto_count": veto_cnt,
        "veto_rate_pct": float(veto_cnt * 100.0 / n_safe),
        "veto_quantile": float(veto_quantile),
    }


def apply_pit_veto_to_score(base_score: np.ndarray, veto_mask: np.ndarray) -> np.ndarray:
    """Push bottom-10% PIT distressed stocks below all clean candidates while preserving relative order."""
    r_base = rank_pct_average(np.asarray(base_score, dtype=np.float64))
    veto = np.asarray(veto_mask, dtype=np.float64) > 0.5
    return np.where(veto, r_base - 1.0, r_base)


def compute_g_breadth_shield_status(
    asof_str: str,
    breadth_history: dict[str, float] | None,
    fallback_breadth: float | None = None,
) -> dict[str, Any]:
    """Compute causal `G_BREADTH` shield (`<30% -> 0%`, `30-45% -> 50%`, `>=45% -> 100%`) + velocity telemetry."""
    series_map: dict[str, float] = {}
    if isinstance(breadth_history, dict):
        for k, v in breadth_history.items():
            ks = str(k)
            if ks <= asof_str and v is not None and np.isfinite(float(v)):
                series_map[ks] = float(v)
    if asof_str not in series_map and fallback_breadth is not None and np.isfinite(float(fallback_breadth)):
        series_map[asof_str] = float(fallback_breadth)

    if not series_map:
        return {
            "asof_date": asof_str,
            "available": False,
            "active_rule": "G_BREADTH",
            "breadth_ma20": None,
            "delta_b20_3d": None,
            "delta_b20_5d": None,
            "G_BREADTH": 1,
            "G_HYBRID_MIN": 1,
            "target_exposure_ratio": 0.5,
            "label": "半仓防守",
        }

    b_ser = pd.Series(series_map).sort_index()
    b_now = float(b_ser.iloc[-1])
    db3 = float(b_now - b_ser.iloc[-4]) if len(b_ser) >= 4 else None
    db5 = float(b_now - b_ser.iloc[-6]) if len(b_ser) >= 6 else None

    g_breadth = 0 if b_now < 0.30 else (1 if b_now < 0.45 else 2)
    vel_warn = (db5 is not None and db5 <= -0.12)
    g_vel = 0 if b_now < 0.30 else (max(g_breadth - 1, 0) if vel_warn else g_breadth)
    panic = (b_now < 0.28) or (db3 is not None and db3 <= -0.15) or (db5 is not None and db5 <= -0.18)
    mcb = 0 if panic else min(2, g_vel)

    ratio_map = {0: 0.0, 1: 0.5, 2: 1.0}
    label_map = {0: "空仓保护", 1: "半仓防守", 2: "满仓进攻"}
    return {
        "asof_date": asof_str,
        "available": True,
        "active_rule": "G_BREADTH",
        "rule_desc": "<30% 空仓 · 30–45% 半仓 · ≥45% 满仓",
        "breadth_ma20": round(b_now, 6),
        "delta_b20_3d": round(db3, 6) if db3 is not None else None,
        "delta_b20_5d": round(db5, 6) if db5 is not None else None,
        "G_BREADTH": int(g_breadth),
        "G_BREADTH_VEL": int(g_vel),
        "MCB_PANIC_TIER": int(mcb),
        "G_HYBRID_MIN": int(g_breadth),
        "target_exposure_ratio": float(ratio_map[g_breadth]),
        "label": label_map[g_breadth],
    }


def build_top10_cap2_invvol_basket(
    codes: list[str],
    sector_ids: np.ndarray,
    sector_labels: list[str],
    scores: np.ndarray,
    vol20: np.ndarray,
    med_amt20: np.ndarray,
    target_exposure_ratio: float,
    *,
    closes: np.ndarray | None = None,
    k: int = 10,
    max_per_sector: int = 2,
    liq_threshold_cny: float = 5e7,
    pit_veto_mask: np.ndarray | None = None,
    pit_neut_ridge: np.ndarray | None = None,
    extra_cols: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Build causal Top-10 target basket with unit-normalized `ADV20 >= 50M CNY`, sector cap=2 & inverse-vol weights."""
    order = np.argsort(-np.nan_to_num(scores, nan=-1e9), kind="mergesort")
    med_clean = np.nan_to_num(np.asarray(med_amt20, dtype=np.float64), nan=0.0)
    # `ashare_daily_k.amount` is in thousand CNY (median ~1.18e5), while CNY panels have median ~1.18e8.
    pos_med = float(np.median(med_clean[med_clean > 0])) if np.any(med_clean > 0) else 0.0
    med_cny = med_clean * 1000.0 if 0.0 < pos_med < 5e6 else med_clean
    use_liq = int((med_cny >= liq_threshold_cny).sum()) >= min(500, max(20, len(codes) // 3))

    chosen: list[int] = []
    sec_counts: dict[int, int] = {}
    for idx in order:
        if pit_veto_mask is not None and float(pit_veto_mask[idx]) > 0.5:
            continue
        if use_liq and med_cny[idx] < liq_threshold_cny:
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
    basket: list[dict[str, Any]] = []
    for pos, idx in enumerate(chosen):
        item: dict[str, Any] = {
            "rank": pos + 1,
            "code": str(codes[idx]),
            "sector_id": int(sector_ids[idx]),
            "sector_label": str(sector_labels[idx]),
            "score": round(float(scores[idx]), 6),
            "vol20": round(float(vol20[idx]), 6),
            "med_amt_20d": round(float(med_amt20[idx]), 3),
            "med_amt_20d_cny": round(float(med_cny[idx]), 1),
            "weight_equal_if_100pct": round(1.0 / len(chosen), 6),
            "weight_inv_vol_unscaled": round(float(norm_w[pos]), 6),
            "target_weight": round(float(norm_w[pos] * target_exposure_ratio), 6),
        }
        if closes is not None:
            item["close"] = round(float(closes[idx]), 4)
        if pit_veto_mask is not None:
            item["pit_vetoed"] = bool(float(pit_veto_mask[idx]) > 0.5)
        if pit_neut_ridge is not None:
            item["pit_neut_ridge"] = round(float(pit_neut_ridge[idx]), 6)
        if extra_cols:
            for col_name, arr in extra_cols.items():
                val = arr[idx]
                item[col_name] = None if val is None or not np.isfinite(float(val)) else round(float(val), 6)
        basket.append(item)
    return basket


class V3DeliveryEngine:
    """Modal T4 GPU Runtime holding frozen G62 (DCN + Tri-GBDT), G44 PIT heads, and C2 `val_1e4` head."""

    def __init__(
        self,
        *,
        device_str: str,
        std_mods: list[Any],
        hi_mods: list[Any],
        cb_mods: dict[str, Any],
        xgb_mods: dict[str, Any],
        lgb_mods: dict[str, Any],
        gate_w: dict[str, Any],
        g44_w_cvar: np.ndarray,
        g44_w_fwd: np.ndarray,
        val1e4_weights: np.ndarray,
    ) -> None:
        self.device_str = device_str
        self.std_mods = std_mods
        self.hi_mods = hi_mods
        self.cb_mods = cb_mods
        self.xgb_mods = xgb_mods
        self.lgb_mods = lgb_mods
        self.gate_w = gate_w
        self.g44_w_cvar = g44_w_cvar
        self.g44_w_fwd = g44_w_fwd
        self.val1e4_weights = val1e4_weights

    @classmethod
    def from_weights_dir(
        cls,
        weights_root: Path,
        *,
        gpu_alpha_dir: Path | None = None,
        device_str: str | None = None,
    ) -> "V3DeliveryEngine":
        import lightgbm as lgb
        import torch
        import xgboost as xgb
        from catboost import CatBoostRegressor

        if gpu_alpha_dir is not None and str(gpu_alpha_dir) not in sys.path:
            sys.path.insert(0, str(gpu_alpha_dir))
        from wave21_common import LiquidDCNSwiGLUV2

        resolved_device = device_str or ("cuda:0" if torch.cuda.is_available() else "cpu")
        device = torch.device(resolved_device)

        g62_dir = weights_root / "g62" if (weights_root / "g62").is_dir() else weights_root
        ckpt_path = g62_dir / "g62_models.pt"
        sum_path = g62_dir / "g62_summary.json"
        if not (ckpt_path.is_file() and sum_path.is_file()):
            raise FileNotFoundError(f"Missing G62 checkpoint or summary in {g62_dir}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        gate_w = summary["gated_weights"]

        std_mods, hi_mods = [], []
        for sd in ckpt["std_states"]:
            m = LiquidDCNSwiGLUV2(dropout=0.25).to(device)
            m.load_state_dict(sd)
            m.eval()
            std_mods.append(m)
        for sd in ckpt["hi_states"]:
            m = LiquidDCNSwiGLUV2(dropout=0.35).to(device)
            m.load_state_dict(sd)
            m.eval()
            hi_mods.append(m)

        lgb_mods = {k: lgb.Booster(model_file=str(g62_dir / fn)) for k, fn in G62_LGB_FILES.items()}
        xgb_mods = {}
        for k, fn in G62_XGB_FILES.items():
            booster = xgb.Booster()
            booster.load_model(str(g62_dir / fn))
            xgb_mods[k] = booster
        cb_mods = {}
        for k, fn in G62_CB_FILES.items():
            reg = CatBoostRegressor()
            reg.load_model(str(g62_dir / fn))
            cb_mods[k] = reg

        g44_path = weights_root / "g44_pit_veto_heads.npz"
        if not g44_path.is_file():
            raise FileNotFoundError(f"Missing G44 PIT heads at {g44_path}")
        g44_npz = np.load(g44_path)
        g44_w_cvar = g44_npz["pit_neut_cvar"].astype(np.float32)
        g44_w_fwd = g44_npz["pit_neut_fwd5_10"].astype(np.float32)

        val1e4_path = weights_root / "head_val_alpha1e4.npy"
        if not val1e4_path.is_file():
            raise FileNotFoundError(f"Missing val_1e4 head at {val1e4_path}")
        val1e4_weights = np.load(val1e4_path).astype(np.float32).reshape(-1)
        if val1e4_weights.shape[0] != HIDDEN_DIM_C2:
            raise RuntimeError(f"Unexpected val_1e4 dimension: {val1e4_weights.shape}")

        return cls(
            device_str=resolved_device,
            std_mods=std_mods,
            hi_mods=hi_mods,
            cb_mods=cb_mods,
            xgb_mods=xgb_mods,
            lgb_mods=lgb_mods,
            gate_w=gate_w,
            g44_w_cvar=g44_w_cvar,
            g44_w_fwd=g44_w_fwd,
            val1e4_weights=val1e4_weights,
        )

    def health_info(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION_V3,
            "device": self.device_str,
            "primary_method": "V3_G62_FULL_G44_VETO10",
            "hot_backup_method": "V3_G62_GBDT_TRI_G44_VETO10",
            "secondary_method": "C2_BEST_VAL1E4_G44_VETO10",
            "dcn_models_loaded": len(self.std_mods) + len(self.hi_mods),
            "gbdt_models_loaded": len(self.cb_mods) + len(self.xgb_mods) + len(self.lgb_mods),
            "g44_pit_loaded": True,
            "val1e4_loaded": True,
        }

    def _unpack_ohlcva(self, payload: dict[str, Any], n_stocks: int) -> np.ndarray:
        if "ohlcva_f32_zlib_b64" in payload:
            arr = decode_f32_zlib_b64(
                payload["ohlcva_f32_zlib_b64"],
                (n_stocks, REQUIRED_BARS, N_OHLCVA_COLS),
                compressed=True,
            )
        elif "ohlcva_f32_b64" in payload:
            arr = decode_f32_zlib_b64(
                payload["ohlcva_f32_b64"],
                (n_stocks, REQUIRED_BARS, N_OHLCVA_COLS),
                compressed=False,
            )
        elif "histories" in payload:
            arr = np.asarray(payload["histories"], dtype=np.float32)
            if arr.shape != (n_stocks, REQUIRED_BARS, N_OHLCVA_COLS):
                raise V3RequestError(
                    f"histories shape {arr.shape} != ({n_stocks}, {REQUIRED_BARS}, {N_OHLCVA_COLS})"
                )
        else:
            raise V3RequestError("Missing ohlcva_f32_zlib_b64 / ohlcva_f32_b64 / histories")
        if not np.all(np.isfinite(arr)):
            raise V3RequestError("OHLCVA tensor contains NaN or Inf")
        return arr

    def predict_v3_cross_section(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Score full A-share cross-section for V3 Delivery (`G62_FULL + G44_PIT_Veto10`) on Modal GPU."""
        import torch
        import xgboost as xgb
        from g1_multiscale_extract_and_fit import standardize_1d
        from g42_hetero_chronos_micro_entry import extract_36d_microstructure
        from g53_ms120_liquid_convmixer_entry import extract_macro120_14d
        from g59_zeropit_trigbdt_plr_d5d10_entry import (
            _weighted_rank_blend,
            extract_orderflow_vol_18d,
            extract_xsec_peer_liq_22d,
        )
        from wave4_common import compute_quad_context_14d

        asof_str = str(payload.get("asof") or "").strip()
        codes = [str(c) for c in (payload.get("codes") or [])]
        n_stocks = len(codes)
        if not asof_str or n_stocks < 20:
            raise V3RequestError(f"predict-v3 requires valid asof and >=20 symbols (got {n_stocks})")

        sec_np = np.asarray(payload.get("sector_ids") or [], dtype=np.int64)
        sector_labels = [str(s) for s in (payload.get("sector_labels") or [])]
        pct_np = np.asarray(payload.get("size_percentiles") or [], dtype=np.float32)
        if len(sec_np) != n_stocks or len(sector_labels) != n_stocks or len(pct_np) != n_stocks:
            raise V3RequestError("codes, sector_ids, sector_labels, size_percentiles length mismatch")

        raw_all = self._unpack_ohlcva(payload, n_stocks)
        sym_proxy = [(raw_all[i],) for i in range(n_stocks)]
        s_idx = np.arange(n_stocks, dtype=np.int32)
        t_idx = np.full(n_stocks, REQUIRED_BARS - 1, dtype=np.int32)

        ctx_np, ctx_stats = compute_quad_context_14d(sym_proxy, s_idx, t_idx, pct_np)
        mic_np = extract_36d_microstructure(sym_proxy, s_idx, t_idx, ctx_np)
        mac_np = extract_macro120_14d(sym_proxy, s_idx, t_idx, sec_np)
        peer_np = extract_xsec_peer_liq_22d(sym_proxy, s_idx, t_idx, sec_np, pct_np)
        of_np = extract_orderflow_vol_18d(sym_proxy, s_idx, t_idx, sec_np, pct_np)
        x104 = np.concatenate([mic_np, mac_np, peer_np, of_np, ctx_np], axis=1).astype(np.float32)

        vol20 = np.clip(ctx_stats["vol20"].astype(np.float64), 0.005, 0.15)
        med_amt20 = np.median(np.maximum(raw_all[:, -20:, 5].astype(np.float64), 0.0), axis=1)
        asof_closes = raw_all[:, -1, 3].astype(np.float64)

        # 1. Always evaluate hot-standby Tri-GBDT first (`G62_GBDT_TRI`)
        dm_x = xgb.DMatrix(x104)
        cb_p = {k: standardize_1d(self.cb_mods[k].predict(x104)).astype(np.float32) for k in self.cb_mods}
        xgb_p = {k: standardize_1d(self.xgb_mods[k].predict(dm_x)).astype(np.float32) for k in self.xgb_mods}
        lgb_p = {k: standardize_1d(self.lgb_mods[k].predict(x104, num_threads=2)).astype(np.float32) for k in self.lgb_mods}

        cb_ens = _weighted_rank_blend(cb_p, self.gate_w["cb"])
        xgb_ens = _weighted_rank_blend(xgb_p, self.gate_w["xgb"])
        lgb_ens = _weighted_rank_blend(lgb_p, self.gate_w["lgb"])
        gbdt_tri = _weighted_rank_blend(
            {"cb_ens": cb_ens, "xgb_ens": xgb_ens, "lgb_ens": lgb_ens},
            self.gate_w["gbdt_tri"],
        ).astype(np.float64)

        # 2. Evaluate 6-seed DCN on Modal CUDA T4 with automatic hot-standby fallback
        device = torch.device(self.device_str)
        active_backbone = "G62_FULL"
        fallback_reason: str | None = None
        try:
            with torch.inference_mode():
                xt = torch.as_tensor(x104, device=device, dtype=torch.float32)
                sec_t = torch.as_tensor(sec_np, device=device, dtype=torch.long)

                def _agg(mods: list[Any], wh: dict[str, float]) -> np.ndarray:
                    psh_a = []
                    for mod in mods:
                        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            pm, pnw, pa, pfl = mod(xt, sec_t)
                        pm_n = standardize_1d(pm.float().cpu().numpy())
                        pnw_n = standardize_1d(pnw.float().cpu().numpy())
                        pa_n = standardize_1d(pa.float().cpu().numpy())
                        pfl_n = standardize_1d(pfl.float().cpu().numpy())
                        psh_a.append(_weighted_rank_blend({"main": pm_n, "nowhip": pnw_n, "aux": pa_n, "floor": pfl_n}, wh))
                    return standardize_1d(np.mean(psh_a, axis=0)).astype(np.float32)

                d_sh = _agg(self.std_mods, self.gate_w["dcn_std_heads"])
                d_hi_sh = _agg(self.hi_mods, self.gate_w["dcn_hi_heads"])
                dcn_ens = _weighted_rank_blend({"std": d_sh, "hi": d_hi_sh}, self.gate_w["dcn_ens"])
                full_ens = _weighted_rank_blend(
                    {"cb_ens": cb_ens, "xgb_ens": xgb_ens, "lgb_ens": lgb_ens, "dcn_ens": dcn_ens},
                    self.gate_w["full"],
                ).astype(np.float64)
                if not np.all(np.isfinite(full_ens)):
                    raise RuntimeError("Non-finite output in G62 DCN branch")
        except Exception as exc:  # Hot-standby automatic failover
            active_backbone = "G62_GBDT_TRI"
            fallback_reason = str(exc)
            dcn_ens = np.zeros(n_stocks, dtype=np.float32)
            full_ens = gbdt_tri.copy()

        # 3. Evaluate causal G44 PIT Veto10 inside Modal container
        pit_index, pit_meta = build_pit_index_from_payload(payload.get("pit_data"), asof_cutoff=asof_str)
        pit_veto_mask: np.ndarray | None = None
        pit_neut_ridge: np.ndarray | None = None
        pit_veto_status: dict[str, Any] = {"enabled": False, "reason": "pit_data_empty"}

        if pit_index:
            pit_res = compute_g44_pit_signals_from_weights(
                asof_str,
                codes,
                asof_closes,
                sec_np,
                pct_np,
                ctx_np[:, 2],
                pit_index,
                self.g44_w_cvar,
                self.g44_w_fwd,
                veto_quantile=PIT_VETO_QUANTILE,
            )
            if pit_res["valid_ratio"] >= PIT_VETO_MIN_COVERAGE:
                pit_neut_ridge = pit_res["p_g44_pit_neut_ridge"]
                pit_veto_mask = pit_res["p_g44_pit_veto_mask"]
                primary_score = apply_pit_veto_to_score(full_ens, pit_veto_mask)
                backup_score = apply_pit_veto_to_score(gbdt_tri, pit_veto_mask)
                primary_signal = f"{active_backbone}_G44_VETO10"
                pit_veto_status = {
                    "enabled": True,
                    "veto_quantile": pit_res["veto_quantile"],
                    "valid_count": pit_res["valid_count"],
                    "valid_ratio": round(pit_res["valid_ratio"], 6),
                    "veto_count": pit_res["veto_count"],
                    "veto_rate_pct": round(pit_res["veto_rate_pct"], 4),
                    "max_pub_date": pit_meta["max_pub_date"],
                    "max_stat_date": pit_meta["max_stat_date"],
                }
            else:
                primary_score = rank_pct_average(full_ens)
                backup_score = rank_pct_average(gbdt_tri)
                primary_signal = active_backbone
                pit_veto_status = {
                    "enabled": False,
                    "reason": f"coverage_below_threshold ({pit_res['valid_ratio']:.3f})",
                    "valid_count": pit_res["valid_count"],
                    "valid_ratio": round(pit_res["valid_ratio"], 6),
                    "max_pub_date": pit_meta["max_pub_date"],
                    "max_stat_date": pit_meta["max_stat_date"],
                }
        else:
            primary_score = rank_pct_average(full_ens)
            backup_score = rank_pct_average(gbdt_tri)
            primary_signal = active_backbone

        # 4. Causal `G_BREADTH` shield & Top-10 basket
        fallback_b20 = float((asof_closes > np.mean(raw_all[:, -20:, 3], axis=1)).mean())
        shield_status = compute_g_breadth_shield_status(
            asof_str,
            payload.get("breadth_history"),
            fallback_breadth=fallback_b20,
        )

        rank_primary = pd.Series(primary_score).rank(ascending=False, method="first").astype(int).to_numpy()
        rank_pct_primary = rank_pct_average(primary_score)
        rank_backup = pd.Series(backup_score).rank(ascending=False, method="first").astype(int).to_numpy()

        basket = build_top10_cap2_invvol_basket(
            codes,
            sec_np,
            sector_labels,
            primary_score,
            vol20,
            med_amt20,
            float(shield_status["target_exposure_ratio"]),
            closes=asof_closes,
            pit_veto_mask=pit_veto_mask,
            pit_neut_ridge=pit_neut_ridge,
            extra_cols={
                "g62_full_score": full_ens,
                "g62_gbdt_tri_score": gbdt_tri,
                "rank_backup": rank_backup.astype(np.float64),
            },
        )

        order = np.argsort(rank_primary, kind="mergesort")
        ranking_rows: list[dict[str, Any]] = []
        for idx in order:
            row: dict[str, Any] = {
                "asof": asof_str,
                "rank_primary": int(rank_primary[idx]),
                "code": codes[idx],
                "sector_id": int(sec_np[idx]),
                "sector_label": sector_labels[idx],
                "size_percentile": round(float(pct_np[idx]), 6),
                "close": round(float(asof_closes[idx]), 4),
                "vol20": round(float(vol20[idx]), 6),
                "med_amt_20d": round(float(med_amt20[idx]), 3),
                "primary_score": round(float(primary_score[idx]), 6),
                "rank_percentile_primary": round(float(rank_pct_primary[idx]), 6),
                "p_g62_inst_full_ens": round(float(full_ens[idx]), 6),
                "p_g62_inst_gbdt_tri_ens": round(float(gbdt_tri[idx]), 6),
                "p_g62_inst_dcn_ens": round(float(dcn_ens[idx]), 6),
                "rank_backup": int(rank_backup[idx]),
            }
            if pit_neut_ridge is not None and pit_veto_mask is not None:
                row["p_g44_pit_neut_ridge"] = round(float(pit_neut_ridge[idx]), 6)
                row["p_g44_pit_veto_mask"] = float(pit_veto_mask[idx])
            ranking_rows.append(row)

        top10_doc = {
            "schema_version": SCHEMA_VERSION_V3,
            "asof": asof_str,
            "method": "v3_delivery",
            "primary_signal": primary_signal,
            "active_backbone": active_backbone,
            "hot_backup_signal": "G62_GBDT_TRI_G44_VETO10",
            "shield_status": shield_status,
            "pit_veto_status": pit_veto_status,
            "exec_rule": "CAP2_INVVOL_STEP10_K10",
            "max_per_sector": 2,
            "sizing_mode": "inv_vol20",
            "top10": basket,
        }
        summary = {
            "schema_version": SCHEMA_VERSION_V3,
            "status": "complete",
            "asof": asof_str,
            "method": "v3_delivery",
            "inference_backend": "modal_gpu",
            "device": self.device_str,
            "eligible_count": n_stocks,
            "primary_signal": primary_signal,
            "active_backbone": active_backbone,
            "hot_backup_signal": "G62_GBDT_TRI_G44_VETO10",
            "fallback_reason": fallback_reason,
            "shield_status": shield_status,
            "pit_veto_status": pit_veto_status,
            "top10_codes": [item["code"] for item in basket],
        }
        return {
            "summary": summary,
            "top10_doc": top10_doc,
            "ranking_rows": ranking_rows,
        }

    def fuse_c2_enhanced_cross_section(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Compute `C2 Best + val_1e4 + G44_PIT_Veto10` unified ranking & Top-10 basket inside Modal."""
        asof_str = str(payload.get("asof") or "").strip()
        codes = [str(c) for c in (payload.get("codes") or [])]
        n_stocks = len(codes)
        if not asof_str or n_stocks < 20:
            raise V3RequestError(f"fuse-c2-enhanced requires valid asof and >=20 symbols (got {n_stocks})")

        sec_np = np.asarray(payload.get("sector_ids") or [], dtype=np.int64)
        sector_labels = [str(s) for s in (payload.get("sector_labels") or [])]
        pct_np = np.asarray(payload.get("size_percentiles") or [], dtype=np.float32)
        closes = np.asarray(payload.get("close_asof") or [], dtype=np.float64)
        pred_d1 = np.asarray(payload.get("predicted_return_d1") or [], dtype=np.float64)
        pred_d10 = np.asarray(payload.get("predicted_return_d10") or [], dtype=np.float64)
        rev10_raw = np.asarray(payload.get("rev10") or np.zeros(n_stocks), dtype=np.float64)
        vol20 = np.clip(np.asarray(payload.get("vol20") or np.full(n_stocks, 0.025), dtype=np.float64), 0.005, 0.15)
        med_amt20 = np.asarray(payload.get("med_amt_20d") or np.full(n_stocks, 1e5), dtype=np.float64)

        if "hidden_f32_zlib_b64" in payload:
            hidden_mat = decode_f32_zlib_b64(payload["hidden_f32_zlib_b64"], (n_stocks, HIDDEN_DIM_C2), compressed=True)
        elif "hidden_vectors" in payload:
            hidden_mat = np.asarray(payload["hidden_vectors"], dtype=np.float32)
            if hidden_mat.shape != (n_stocks, HIDDEN_DIM_C2):
                raise V3RequestError(f"hidden_vectors shape {hidden_mat.shape} != ({n_stocks}, {HIDDEN_DIM_C2})")
        else:
            raise V3RequestError("Missing hidden_f32_zlib_b64 or hidden_vectors")

        xz = zscore_hidden_matrix(hidden_mat)
        scores_hidden = (xz @ self.val1e4_weights).astype(np.float64)
        r_c2 = rank_pct_average(pred_d10)
        r_hidden = rank_pct_average(scores_hidden)
        score_val1e4 = 0.5 * r_c2 + 0.5 * r_hidden

        rev10_z = -_pit_standardize_1d(_pit_rank_pct_centered(np.nan_to_num(rev10_raw, nan=0.0)))
        pit_index, pit_meta = build_pit_index_from_payload(payload.get("pit_data"), asof_cutoff=asof_str)
        pit_veto_mask: np.ndarray | None = None
        pit_neut_ridge: np.ndarray | None = None
        pit_veto_status: dict[str, Any] = {"enabled": False, "reason": "pit_data_empty"}

        if pit_index:
            pit_res = compute_g44_pit_signals_from_weights(
                asof_str,
                codes,
                closes,
                sec_np,
                pct_np,
                rev10_z,
                pit_index,
                self.g44_w_cvar,
                self.g44_w_fwd,
                veto_quantile=PIT_VETO_QUANTILE,
            )
            if pit_res["valid_ratio"] >= PIT_VETO_MIN_COVERAGE:
                pit_neut_ridge = pit_res["p_g44_pit_neut_ridge"]
                pit_veto_mask = pit_res["p_g44_pit_veto_mask"]
                score_enhanced = apply_pit_veto_to_score(score_val1e4, pit_veto_mask)
                method_name = "FUSE_VAL_1E4_G44_VETO10"
                pit_veto_status = {
                    "enabled": True,
                    "veto_quantile": pit_res["veto_quantile"],
                    "valid_count": pit_res["valid_count"],
                    "valid_ratio": round(pit_res["valid_ratio"], 6),
                    "veto_count": pit_res["veto_count"],
                    "veto_rate_pct": round(pit_res["veto_rate_pct"], 4),
                    "max_pub_date": pit_meta["max_pub_date"],
                    "max_stat_date": pit_meta["max_stat_date"],
                }
            else:
                score_enhanced = score_val1e4.copy()
                method_name = "FUSE_VAL_1E4"
                pit_veto_status = {
                    "enabled": False,
                    "reason": f"coverage_below_threshold ({pit_res['valid_ratio']:.3f})",
                    "valid_count": pit_res["valid_count"],
                    "valid_ratio": round(pit_res["valid_ratio"], 6),
                }
        else:
            score_enhanced = score_val1e4.copy()
            method_name = "FUSE_VAL_1E4"

        shield_status = compute_g_breadth_shield_status(asof_str, payload.get("breadth_history"))
        rank_c2_raw = pd.Series(pred_d10).rank(ascending=False, method="first").astype(int).to_numpy()
        rank_enhanced = pd.Series(score_enhanced).rank(ascending=False, method="first").astype(int).to_numpy()
        rank_pct_enhanced = rank_pct_average(score_enhanced)

        basket = build_top10_cap2_invvol_basket(
            codes,
            sec_np,
            sector_labels,
            score_enhanced,
            vol20,
            med_amt20,
            float(shield_status["target_exposure_ratio"]),
            closes=closes,
            pit_veto_mask=pit_veto_mask,
            pit_neut_ridge=pit_neut_ridge,
            extra_cols={
                "predicted_return_d1": pred_d1,
                "predicted_return_d10": pred_d10,
                "rank_d10": rank_c2_raw.astype(np.float64),
            },
        )

        order = np.argsort(rank_enhanced, kind="mergesort")
        rows: list[dict[str, Any]] = []
        for idx in order:
            rec: dict[str, Any] = {
                "code": codes[idx],
                "score_hidden": round(float(scores_hidden[idx]), 6),
                "score_val1e4": round(float(score_val1e4[idx]), 6),
                "score_fused": round(float(score_enhanced[idx]), 6),
                "rank_fused": int(rank_enhanced[idx]),
                "rank_percentile_fused": round(float(rank_pct_enhanced[idx]), 6),
            }
            if pit_neut_ridge is not None and pit_veto_mask is not None:
                rec["p_g44_pit_neut_ridge"] = round(float(pit_neut_ridge[idx]), 6)
                rec["p_g44_pit_veto_mask"] = float(pit_veto_mask[idx])
            rows.append(rec)

        return {
            "fusion_meta": {
                "enabled": True,
                "method": method_name,
                "inference_backend": "modal_gpu",
                "device": self.device_str,
                "pit_veto_status": pit_veto_status,
            },
            "shield_status": shield_status,
            "top10_doc": {
                "schema_version": SCHEMA_VERSION_V3,
                "asof": asof_str,
                "method": "c2_enhanced",
                "primary_signal": method_name,
                "shield_status": shield_status,
                "pit_veto_status": pit_veto_status,
                "exec_rule": "CAP2_INVVOL_STEP10_K10",
                "max_per_sector": 2,
                "sizing_mode": "inv_vol20",
                "top10": basket,
            },
            "rows": rows,
        }

"""Dual-Core V2 inference & multi-scale rank fusion engine (C2 512d + Mini 256d, Zero Base/PTS).

Standalone V2 module kept strictly isolated from live V1 (`serverless/service.py`).
Supports deterministic multi-scale (`L=20,30,45,90,120`) + `dep_s2` feature extraction across
G37 (8212d), G39 (7188d), and G40 FT-Mini (5918d), plus cross-sectional percentile rank fusion.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from serverless.service import (
        FEATURE_COLUMNS,
        NUM_SECTORS,
        REQUIRED_CONTEXT,
        REQUIRED_PRED_LEN,
    )
except ImportError:  # Allow standalone import cleanly
    FEATURE_COLUMNS = ("open", "high", "low", "close", "volume", "amount")
    REQUIRED_CONTEXT = 120
    REQUIRED_PRED_LEN = 10
    NUM_SECTORS = 86

SCHEMA_VERSION = 2
MAX_BATCH_SIZE_V2 = 64

# Zero-Base / Zero-PTS Dual-Core V2 ensemble recipes aligned with Wave 5 Master Evaluator
V2_ENSEMBLES: dict[str, list[str]] = {
    "ENS_W2F_C2_MINI29": ["r_c2", "r_p_g29_mini_l45_pool_regime"],
    "W4_LIGHT_MINIC2_DISTILL": [
        "r_c2",
        "r_p_g32_c2_l45_ar16_d10_mean",
        "r_p_g29_mini_l45_pool_regime",
        "r_p_g31_minic2_joint_regime",
        "r_p_g37_minic2_distill_resid",
        "r_p_g37_minic2_distill_xstock",
    ],
    "NOG32_LIGHT_MINIC2_DISTILL6": [
        "r_c2",
        "r_p_g29_mini_l45_pool_regime",
        "r_p_g31_minic2_joint_regime",
        "r_p_g31_mini_l45_dep_s2",
        "r_p_g37_minic2_distill_resid",
        "r_p_g37_minic2_distill_xstock",
    ],
    "W5_LIGHT_NOG32_G39_TAILFWD": [
        "r_c2",
        "r_p_g31_minic2_joint_regime",
        "r_p_g39_minic2_ridge_fwd5_10",
        "r_p_g39_minic2_mlp_cont_shield",
        "r_p_g39_minic2_xstock_tail",
        "r_p_g39_minic2_lgbm_cvar",
    ],
    "W5_LIGHT_NOG32_G40_FTMINI": [
        "r_c2",
        "r_p_g40_ftmini_l45_e2e",
        "r_p_g40_ftmini_ridge_nowhipsaw",
        "r_p_g40_joint_ridge_nowhipsaw",
        "r_p_g40_joint_ridge_fwd5_10",
        "r_p_g40_joint_xstock_tail",
        "r_p_g40_joint_lgbm_cvar10",
    ],
    "W5_LIGHT_NOG32_SUPER_MINIC2": [
        "r_c2",
        "r_p_g29_mini_l45_pool_regime",
        "r_p_g31_minic2_joint_regime",
        "r_p_g31_mini_l45_dep_s2",
        "r_p_g37_minic2_distill_xstock",
        "r_p_g39_minic2_ridge_fwd5_10",
        "r_p_g39_minic2_mlp_cont_shield",
        "r_p_g40_ftmini_l45_e2e",
        "r_p_g40_joint_ridge_nowhipsaw",
        "r_p_g40_joint_lgbm_cvar10",
    ],
}

PROFILE_DIMS: dict[str, int] = {
    "g37_light": 8212,
    "g39_compact": 7188,
    "g40_ftmini": 5918,
    "v21_micro36": 36,
}


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x0 = x - x.mean()
    y0 = y - y.mean()
    den = float(np.sqrt((x0 * x0).sum() * (y0 * y0).sum()))
    return float((x0 * y0).sum() / den) if den > 1e-12 else 0.0


def extract_36d_microstructure_batch(raw_b: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Strictly causal 36d OHLCVA microstructure & geometry extractor (`[N, >=91, 6]` -> `[N, 36]`).

    Uses only bars up to decision index `-1` (trailing 91 bars `[-91:]`), matching
    `g42_hetero_chronos_micro_entry.extract_36d_microstructure` feature-for-feature with zero Chronos.
    """
    arr = np.asarray(raw_b, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] < 91 or arr.shape[2] < 6:
        raise ValueError(f"Expected [N, >=91, >=6] OHLCVA array, got {arr.shape}")
    n = arr.shape[0]
    raw_f = np.zeros((n, 36), dtype=np.float64)
    eps = 1e-8
    for i in range(n):
        w = np.nan_to_num(arr[i, -91:, :6], nan=1.0)
        o = np.maximum(w[:, 0], eps)
        h = np.maximum(w[:, 1], eps)
        lo = np.maximum(w[:, 2], eps)
        c = np.maximum(w[:, 3], eps)
        v = np.maximum(w[:, 4], 0.0)
        amt = np.maximum(w[:, 5], 0.0)

        prev_c = c[:-1]
        ovn = np.log(o[1:] / prev_c)
        itd = np.log(c[1:] / o[1:])
        lret = np.diff(np.log(c))
        rng = np.maximum(h[1:] - lo[1:], eps)
        up_sh = (h[1:] - np.maximum(o[1:], c[1:])) / rng
        dn_sh = (np.minimum(o[1:], c[1:]) - lo[1:]) / rng
        body_ratio = (c[1:] - o[1:]) / rng
        close_loc = (c[1:] - lo[1:]) / rng
        amihud = np.abs(lret) / np.maximum(amt[1:], 1.0)
        dvol = np.diff(np.log1p(v))

        f: list[float] = []
        for lb in (5, 10, 20):
            f.append(float(ovn[-lb:].sum()))
            f.append(float(itd[-lb:].sum()))
        for lb in (5, 20):
            f.append(float(up_sh[-lb:].mean() - dn_sh[-lb:].mean()))
            f.append(float(body_ratio[-lb:].mean()))
            f.append(float(close_loc[-lb:].mean()))
        am20 = float(np.median(amihud[-20:]))
        am60 = float(np.median(amihud[-60:]))
        amt5 = float(np.mean(amt[-5:]))
        amt20 = float(np.mean(amt[-20:]))
        amt60 = float(np.mean(amt[-60:]))
        v5 = float(np.mean(v[-5:]))
        v45 = float(np.mean(v[-45:]))
        f.extend([
            float(np.log1p(am20 * 1e6)),
            float(np.log((am20 + 1e-12) / (am60 + 1e-12))),
            float(np.log((amt5 + 1.0) / (amt20 + 1.0))),
            float(np.log((amt20 + 1.0) / (amt60 + 1.0))),
            float(np.log((v5 + 1.0) / (v45 + 1.0))),
            float(np.std(np.log1p(amt[-20:]))),
        ])
        f.extend([
            _safe_corr(lret[-9:], dvol[-9:]),
            _safe_corr(lret[-20:], np.log1p(v[-20:])),
            _safe_corr(up_sh[-20:], np.log1p(v[-20:])),
            float(np.mean(itd[-10:] - ovn[-10:])),
            float(np.std(ovn[-20:]) / max(np.std(itd[-20:]), 1e-4)),
            float(np.mean(h[-10:] / lo[-10:] - 1.0)),
        ])
        for lb in (20, 45):
            lr = lret[-lb:]
            pos_sv = float(np.sqrt(np.mean(np.square(np.maximum(lr, 0.0)))))
            neg_sv = float(np.sqrt(np.mean(np.square(np.minimum(lr, 0.0)))))
            f.append(pos_sv - neg_sv)
            f.append(float(np.max(lr) + np.min(lr)))
            f.append(float(np.quantile(lr, 0.90) - abs(np.quantile(lr, 0.10))))
        for lb in (20, 45, 90):
            cw = c[-lb:]
            pk = np.maximum.accumulate(cw)
            f.append(float(cw[-1] / max(pk[-1], eps) - 1.0))
            eff = abs(cw[-1] - cw[0]) / max(float(np.abs(np.diff(cw)).sum()), eps)
            f.append(float(eff))
        raw_f[i] = f[:36]

    if not normalize:
        return raw_f.astype(np.float32)
    out = np.zeros_like(raw_f, dtype=np.float32)
    for col in range(36):
        out[:, col] = np.clip(standardize_1d(rank_pct_centered(raw_f[:, col])), -5.0, 5.0).astype(np.float32)
    return out


def rank_pct_average(values: np.ndarray) -> np.ndarray:
    """Exact cross-sectional percentile rank in (0, 1] matching fusion_analysis.ranks."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("values must be a non-empty 1D vector")
    return pd.Series(arr).rank(pct=True, method="average").to_numpy(dtype=np.float64)


def rank_pct_centered(values: np.ndarray) -> np.ndarray:
    """Centered rank in [-1, 1] matching training/inference linear & MLP heads."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    rk = pd.Series(arr).rank(method="average").to_numpy(dtype=np.float64)
    return 2.0 * (rk - 1.0) / float(len(arr) - 1) - 1.0


def standardize_1d(values: np.ndarray, clip_val: float = 5.0) -> np.ndarray:
    """Cross-sectionally z-score a 1D vector with safe std guard."""
    arr = np.asarray(values, dtype=np.float64)
    mu = float(np.mean(arr))
    sd = max(float(np.std(arr)), 1e-6)
    return np.clip((arr - mu) / sd, -clip_val, clip_val)


def zscore_cross_section(matrix: np.ndarray, clip_val: float = 5.0) -> np.ndarray:
    """Column-wise cross-sectional z-score matching offline extraction."""
    mat = np.asarray(matrix, dtype=np.float32)
    mu = mat.mean(axis=0, keepdims=True)
    sd = np.maximum(mat.std(axis=0, keepdims=True), 1e-6)
    return np.clip((mat - mu) / sd, -clip_val, clip_val).astype(np.float32)


def _extract_time_stamp_array(timestamps: list[str]) -> np.ndarray:
    """Convert ISO/date strings `[N_hist]` into `[N_hist, 5]` Kronos time features."""
    ts = pd.to_datetime(timestamps)
    return np.column_stack([
        ts.minute.to_numpy(dtype=np.float32),
        ts.hour.to_numpy(dtype=np.float32),
        ts.dayofweek.to_numpy(dtype=np.float32),
        ts.day.to_numpy(dtype=np.float32),
        ts.month.to_numpy(dtype=np.float32),
    ]).astype(np.float32)


@dataclass(frozen=True)
class ValidatedV2Item:
    item_id: str
    raw_history: np.ndarray      # [120, 6]
    time_stamps: np.ndarray      # [120, 5]
    sector_id: int
    size_percentile: float
    c2_pred_d10: float | None = None


def parse_v2_batch_request(payload: Any) -> tuple[list[ValidatedV2Item], dict[str, Any]]:
    """Validate and normalize a V2 Dual-Core batch inference payload."""
    if not isinstance(payload, dict):
        raise ValueError("Payload must be a JSON object")
    items = payload.get("items")
    if not isinstance(items, list) or not (1 <= len(items) <= MAX_BATCH_SIZE_V2):
        raise ValueError(f"`items` must be a list of length 1..{MAX_BATCH_SIZE_V2}")

    profiles = payload.get("profiles") or ["g39_compact"]
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("`profiles` must be a non-empty list")
    for p in profiles:
        if p not in PROFILE_DIMS:
            raise ValueError(f"Unsupported profile {p!r}; expected one of {sorted(PROFILE_DIMS)}")

    validated: list[ValidatedV2Item] = []
    seen_ids: set[str] = set()
    for idx, raw_item in enumerate(items):
        if not isinstance(raw_item, dict):
            raise ValueError(f"items[{idx}] must be an object")
        item_id = str(raw_item.get("id") or f"item_{idx}")
        if item_id in seen_ids:
            raise ValueError(f"Duplicate item id {item_id!r}")
        seen_ids.add(item_id)

        hist = raw_item.get("history")
        if not isinstance(hist, list) or len(hist) != REQUIRED_CONTEXT:
            raise ValueError(f"items[{idx}] history must have exactly {REQUIRED_CONTEXT} bars")
        mat = np.empty((REQUIRED_CONTEXT, len(FEATURE_COLUMNS)), dtype=np.float32)
        st_strs: list[str] = []
        for t, bar in enumerate(hist):
            if not isinstance(bar, dict):
                raise ValueError(f"items[{idx}].history[{t}] must be an object")
            for c_idx, col in enumerate(FEATURE_COLUMNS):
                val = float(bar[col])
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite {col} in items[{idx}].history[{t}]")
                mat[t, c_idx] = val
            st_strs.append(str(bar.get("timestamp") or raw_item.get("asof_date") or f"2026-01-{(t % 28) + 1:02d}"))

        sector_id = int(raw_item["sector_id"])
        if not (0 <= sector_id < NUM_SECTORS):
            raise ValueError(f"items[{idx}] sector_id must be in 0..{NUM_SECTORS - 1}")
        size_pct = float(raw_item["size_percentile"])
        if not (0.0 <= size_pct <= 1.0) or not math.isfinite(size_pct):
            raise ValueError(f"items[{idx}] size_percentile must be in [0, 1]")
        c2_pred = raw_item.get("c2_pred_d10")
        c2_val = None if c2_pred is None else float(c2_pred)
        validated.append(
            ValidatedV2Item(
                item_id=item_id,
                raw_history=mat,
                time_stamps=_extract_time_stamp_array(st_strs),
                sector_id=sector_id,
                size_percentile=size_pct,
                c2_pred_d10=c2_val,
            )
        )

    opts = {
        "schema_version": SCHEMA_VERSION,
        "profiles": list(profiles),
        "return_features": bool(payload.get("return_features", False)),
        "return_features_fp16_b64": bool(payload.get("return_features_fp16_b64", False)),
        "zscore_batch": bool(payload.get("zscore_batch", False)),
        "compute_cross_section_fusion": bool(payload.get("compute_cross_section_fusion", False)),
    }
    return validated, opts


class DualCoreEngineV2:
    """Zero-Base / Zero-PTS multi-scale C2 + Mini / FT-Mini extractor and rank-fusion scorer."""

    def __init__(self, extractors: dict[str, Any] | None = None, linear_heads: dict[str, np.ndarray] | None = None):
        self.extractors = dict(extractors or {})
        self.linear_heads = dict(linear_heads or {})

    @classmethod
    def from_local_checkpoints(
        cls,
        *,
        c2_dir: Path,
        mini_dir: Path,
        tok_base_dir: Path,
        tok2k_dir: Path,
        vault_dir: Path | None = None,
        device_str: str = "cuda:0",
        load_g37: bool = False,
        load_g39: bool = True,
        load_g40: bool = True,
    ) -> "DualCoreEngineV2":
        """Instantiate C2 + 4.1M Mini / G40 FT-Mini extractors + frozen <=2026-07-02 heads."""
        import sys
        import torch

        repo = Path(__file__).resolve().parents[1]
        for p in (repo, repo / "finetune" / "gpu_alpha"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        from model import Kronos, KronosTokenizer
        from g26_mini2k_pts_alllayers_entry import _load_pretrained_mini
        from g37_quad_to_light_distill_entry import LightStudentExtractor
        from g39_tailshield_fwd_light_distill_entry import LightStudentCompactExtractor
        from g40_mini_tailaware_gentle_ft_entry import JointFTMiniC2Extractor, apply_ft_top_to_mini

        device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        c2 = Kronos.from_pretrained(
            str(c2_dir), num_sectors=86, num_size_buckets=0, context_layer=6,
            use_size_percentile=True, size_mlp_hidden_dim=64,
        ).to(device).eval()
        mini = _load_pretrained_mini(str(mini_dir), device).eval()
        tok_base = KronosTokenizer.from_pretrained(str(tok_base_dir)).to(device).eval()
        tok2k = KronosTokenizer.from_pretrained(str(tok2k_dir)).to(device).eval()

        exts: dict[str, Any] = {}
        if load_g37:
            exts["g37_light"] = LightStudentExtractor(c2, tok_base, mini, tok2k, device)
        if load_g39:
            exts["g39_compact"] = LightStudentCompactExtractor(c2, tok_base, mini, tok2k, device)

        heads: dict[str, np.ndarray] = {}
        if vault_dir is not None and vault_dir.is_dir():
            g39_npz = vault_dir / "g39" / "g39_heads.npz"
            if g39_npz.is_file():
                d39 = np.load(g39_npz)
                for k in d39.files:
                    heads[f"g39/{k}"] = d39[k].astype(np.float32)

            if load_g40:
                l30_p = vault_dir / "g40" / "ft_mini_l30_top.pt"
                l45_p = vault_dir / "g40" / "ft_mini_l45_top.pt"
                g40_npz = vault_dir / "g40" / "g40_heads.npz"
                if l30_p.is_file() and l45_p.is_file():
                    sd30 = torch.load(l30_p, map_location="cpu", weights_only=False)["top_state"]
                    sd45 = torch.load(l45_p, map_location="cpu", weights_only=False)["top_state"]
                    ft30 = _load_pretrained_mini(str(mini_dir), device)
                    ft45 = _load_pretrained_mini(str(mini_dir), device)
                    apply_ft_top_to_mini(ft30, sd30)
                    apply_ft_top_to_mini(ft45, sd45)
                    exts["g40_ftmini"] = JointFTMiniC2Extractor(ft30.eval(), ft45.eval(), tok2k, c2, tok_base, device, sd45)
                if g40_npz.is_file():
                    d40 = np.load(g40_npz)
                    for k in d40.files:
                        heads[f"g40/{k}"] = d40[k].astype(np.float32)
        return cls(extractors=exts, linear_heads=heads)

    def extract_features(
        self,
        items: list[ValidatedV2Item],
        profile: str = "g39_compact",
        *,
        zscore_batch: bool = False,
        batch_size: int = 32,
    ) -> dict[str, np.ndarray]:
        """Run deterministic multi-scale + dep_s2 or v21_micro36 extractor (`[N, D]`)."""
        if profile == "v21_micro36":
            raw_b = np.stack([it.raw_history for it in items], axis=0).astype(np.float32)
            feats = extract_36d_microstructure_batch(raw_b, normalize=zscore_batch)
            return {"features": feats}
        if profile not in self.extractors:
            raise KeyError(f"Extractor for profile {profile!r} is not loaded")
        ext = self.extractors[profile]
        raw_b = np.stack([it.raw_history for it in items], axis=0).astype(np.float32)
        st_b = np.stack([it.time_stamps for it in items], axis=0).astype(np.float32)
        sec_b = np.asarray([it.sector_id for it in items], dtype=np.int64)
        pct_b = np.asarray([it.size_percentile for it in items], dtype=np.float32)

        feat_chunks, e2e_chunks = [], []
        for off in range(0, len(items), batch_size):
            sl = slice(off, min(off + batch_size, len(items)))
            if profile == "g40_ftmini":
                f_t, e2e_t = ext.extract_batch(raw_b[sl], st_b[sl], sec_b[sl], pct_b[sl], return_e2e=True)
                e2e_chunks.append(e2e_t.detach().float().cpu().numpy())
            else:
                f_t = ext.extract_batch(raw_b[sl], st_b[sl], sec_b[sl], pct_b[sl])
            feat_chunks.append(f_t.detach().float().cpu().numpy())

        feats = np.concatenate(feat_chunks, axis=0).astype(np.float32)
        if feats.shape != (len(items), PROFILE_DIMS[profile]):
            raise RuntimeError(f"Expected shape {(len(items), PROFILE_DIMS[profile])}, got {feats.shape}")
        if zscore_batch:
            feats = zscore_cross_section(feats, clip_val=5.0)
        out: dict[str, np.ndarray] = {"features": feats}
        if e2e_chunks:
            out["e2e_raw"] = np.concatenate(e2e_chunks, axis=0).astype(np.float32)
        return out

    @staticmethod
    def score_cross_section(
        pillar_scores: dict[str, np.ndarray],
        ensemble_defs: dict[str, list[str]] | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute cross-sectional percentile ranks (`r_<col>`) & equal-weight ensemble scores."""
        ensembles = ensemble_defs or V2_ENSEMBLES
        ranked: dict[str, np.ndarray] = {}
        for col, vec in pillar_scores.items():
            key = col if col.startswith("r_") else f"r_{col}"
            ranked[key] = rank_pct_average(np.asarray(vec, dtype=np.float64))

        fused: dict[str, np.ndarray] = {}
        for ens_name, members in ensembles.items():
            if all(m in ranked for m in members):
                fused[ens_name] = np.mean([ranked[m] for m in members], axis=0).astype(np.float64)
        return fused

    def predict_v2_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Execute end-to-end V2 request validation, feature extraction, & optional fusion."""
        items, opts = parse_v2_batch_request(payload)
        ext_map: dict[str, np.ndarray] = {}
        e2e_raw: np.ndarray | None = None
        for prof in opts["profiles"]:
            res_p = self.extract_features(items, profile=prof, zscore_batch=opts["zscore_batch"])
            ext_map[prof] = res_p["features"]
            if "e2e_raw" in res_p:
                e2e_raw = res_p["e2e_raw"]

        pillar_scores: dict[str, np.ndarray] = {}
        if any(it.c2_pred_d10 is not None for it in items):
            if not all(it.c2_pred_d10 is not None for it in items):
                raise ValueError("Either all or no items may provide `c2_pred_d10`")
            pillar_scores["c2"] = np.asarray([float(it.c2_pred_d10) for it in items], dtype=np.float64)

        if "g39_compact" in ext_map:
            x39 = zscore_cross_section(ext_map["g39_compact"]) if not opts["zscore_batch"] else ext_map["g39_compact"]
            if "g39/mc2_fwd5_10" in self.linear_heads:
                pillar_scores["p_g39_minic2_ridge_fwd5_10"] = standardize_1d(x39 @ self.linear_heads["g39/mc2_fwd5_10"])
        if "g40_ftmini" in ext_map:
            x40 = zscore_cross_section(ext_map["g40_ftmini"]) if not opts["zscore_batch"] else ext_map["g40_ftmini"]
            if e2e_raw is not None:
                pillar_scores["p_g40_ftmini_l45_e2e"] = standardize_1d(e2e_raw)
            if "g40/joint_nowhipsaw" in self.linear_heads:
                pillar_scores["p_g40_joint_ridge_nowhipsaw"] = standardize_1d(x40 @ self.linear_heads["g40/joint_nowhipsaw"])

        fused_scores = (
            self.score_cross_section(pillar_scores)
            if opts["compute_cross_section_fusion"] and pillar_scores
            else {}
        )

        results = []
        for idx, it in enumerate(items):
            rec: dict[str, Any] = {
                "id": it.item_id,
                "pillar_scores": {k: float(v[idx]) for k, v in pillar_scores.items()},
                "fused_scores": {k: float(v[idx]) for k, v in fused_scores.items()},
            }
            if opts["return_features"]:
                rec["features"] = {prof: mat[idx].tolist() for prof, mat in ext_map.items()}
            results.append(rec)

        resp: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_architecture": "dual_core_v2_c2_512d_plus_mini_256d_zero_base_pts",
            "profiles": opts["profiles"],
            "feature_dims": {p: int(ext_map[p].shape[1]) for p in opts["profiles"]},
            "results": results,
            "meta": {
                "batch_size": len(items),
                "max_batch_size": MAX_BATCH_SIZE_V2,
                "zero_base_pts": True,
            },
        }
        if opts["return_features_fp16_b64"]:
            resp["batch_features_fp16_b64"] = {
                prof: base64.b64encode(np.ascontiguousarray(mat, dtype=np.float16).tobytes()).decode("ascii")
                for prof, mat in ext_map.items()
            }
            if e2e_raw is not None:
                resp["e2e_raw_f32"] = [float(x) for x in e2e_raw]
        return resp

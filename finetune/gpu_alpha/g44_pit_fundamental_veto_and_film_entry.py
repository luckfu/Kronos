"""G44: 5-Year PIT Fundamentals (Sector+Size Neutralized) + FiLM Modulation + Causal Distress Veto on Dual-Core.

Strictly leak-free & physically free of Base (102M) and PT-Small (24.7M):
- PIT parquet strictly checked via `enforce_pit_cutoff_guard` (`pub_date <= 2026-10-23`, `stat_date <= 2026-09-30`).
- Train: 2021-04-15 .. 2026-04-30 (stride=2), VAL_SEL: 2026-05-18 .. 2026-07-02,
  Ridge refit <= 2026-07-02, OOS: 2026-07-17 .. 2026-10-23 (335,312 rows).
- Extractor: LightStudentCompactExtractor (C2 L=20,45,90 + Mini L=30,45; 7,188d)
  + causal 16d sector/size/rev10-neutralized PIT fundamental block + 2d PIT metadata (`18d`)
  + compute_quad_context_14d (`14d`).
- FiLM-conditioned `PITFiLMDualTailMLP` modulates Dual-Core features using `[mkt_regime(4), pit_neut(16)]`.
"""
from __future__ import annotations

import gc
import json
import math
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_pit_fundamentals_dataset import enforce_pit_cutoff_guard
from g1_kaggle_entry import build_oos_batches, find_dataset_file
from g1_multiscale_extract_and_fit import (
    FEATURES,
    TRAIN_FIT_END,
    VAL_SEL_END,
    VAL_SEL_START,
    build_fast_metadata_lookup,
    daily_spearman_ic,
    lookup_conditions_for_symbol,
    phase,
    rank_pct_centered,
    solve_ridge_subblock,
    standardize_1d,
    zscore_cross_section_torch,
)
from g2_rank_finetune import cosine_ic_loss_vec
from g39_tailshield_fwd_light_distill_entry import (
    ALPHAS_STU,
    K_PCA_C2,
    K_PCA_MINI,
    SL_C2,
    SL_MINI,
    SL_MINIC2,
    STUDENT_DIM,
    _fwd_ext,
    _load_student_only,
    build_g39_targets,
    tail_penalized_cosic_loss,
)
from short_probe_common import detect_gpu_count, find_c2_weights, run_gpu_workers_failfast
from wave4_common import (
    CTX_DIM,
    compute_quad_context_14d,
    compute_wave4_date_weights,
    extract_10d_path_targets,
    fit_lgbm_regressor_isolated,
)

OUTPUT = Path(os.environ.get("G44_OUTPUT", "/kaggle/working/g44_out"))
INPUT = Path(os.environ.get("G44_INPUT", "/kaggle/input"))
TMP_DIR = Path("/tmp/_tmp_g44")

TRAIN_START_G44 = "2021-04-15"
TRAIN_STRIDE_G44 = 2
STATIC_PCA_CUTOFF = "2026-04-30"
PIT_MAX_STALE_DAYS = 365
ALPHAS_PIT = (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5)

RAW_PIT_COLS = [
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
N_PIT_RATIOS = len(RAW_PIT_COLS)  # 16
PIT_DIM = N_PIT_RATIOS + 2  # + pit_valid, pit_freshness (18d)

ANCHOR_KEYS = [
    "mc2_cvar",
    "mc2_nowhipsaw",
    "mc2_fwd5_10",
    "mc2_liqcvar",
    "mc2_crashentry",
    "pit_neut_cvar",
    "pit_neut_fwd5_10",
]
N_ANC = len(ANCHOR_KEYS)  # 7
FILM_DIM = 4 + N_PIT_RATIOS  # 20 (regime 4d + PIT neutralized 16d)
IN_DIM = N_ANC + K_PCA_C2 + K_PCA_MINI + PIT_DIM + CTX_DIM  # 7 + 64 + 32 + 18 + 14 = 135


class PITFiLMDualTailMLP(nn.Module):
    """3-head DualTailMLP modulated jointly via FiLM from `[mkt_regime(4), pit_neut(16)]`."""

    def __init__(self, in_dim: int = IN_DIM, n_anc: int = N_ANC, film_dim: int = FILM_DIM, hidden: int = 128, dropout: float = 0.45):
        super().__init__()
        self.n_anc = n_anc
        self.film_dim = film_dim
        self.gate_cvar = nn.Sequential(nn.Linear(film_dim, 32), nn.SiLU(), nn.Linear(32, n_anc))
        self.gate_fwd = nn.Sequential(nn.Linear(film_dim, 32), nn.SiLU(), nn.Linear(32, n_anc))
        self.gate_fl = nn.Sequential(nn.Linear(film_dim, 32), nn.SiLU(), nn.Linear(32, n_anc))
        self.in_norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.film = nn.Linear(film_dim, hidden * 2)
        self.fc2 = nn.Linear(hidden, hidden // 2)
        self.head_cvar = nn.Linear(hidden // 2, 1)
        self.head_fwd = nn.Linear(hidden // 2, 1)
        self.head_fl = nn.Linear(hidden // 2, 1)
        self.res_cvar = nn.Parameter(torch.tensor(0.0))
        self.res_fwd = nn.Parameter(torch.tensor(0.0))
        self.res_fl = nn.Parameter(torch.tensor(0.0))

    def _film_cond(self, x: torch.Tensor) -> torch.Tensor:
        pit_slice = x[:, N_ANC + K_PCA_C2 + K_PCA_MINI : N_ANC + K_PCA_C2 + K_PCA_MINI + N_PIT_RATIOS]
        mkt = x[:, -4:]
        return torch.cat([mkt, pit_slice], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond = self._film_cond(x)
        anc = x[:, : self.n_anc]
        base_cvar = (anc * F.softmax(self.gate_cvar(cond), dim=1)).sum(dim=1)
        base_fwd = (anc * F.softmax(self.gate_fwd(cond), dim=1)).sum(dim=1)
        base_fl = (anc * F.softmax(self.gate_fl(cond), dim=1)).sum(dim=1)
        h = F.silu(self.fc1(self.drop(self.in_norm(x))))
        g, b = self.film(cond).chunk(2, dim=1)
        h = h * (1.0 + 0.25 * torch.tanh(g)) + 0.25 * b
        d = self.drop(F.silu(self.fc2(self.drop(h))))
        mu_cvar = base_cvar + torch.tanh(self.res_cvar) * self.head_cvar(d).squeeze(-1)
        mu_fwd = base_fwd + torch.tanh(self.res_fwd) * self.head_fwd(d).squeeze(-1)
        fl_tail = base_fl + torch.tanh(self.res_fl) * self.head_fl(d).squeeze(-1)
        return mu_cvar, mu_fwd, fl_tail


class PITCrossStockTailNet(nn.Module):
    """Induced set-attention network jointly attending over Dual-Core + neutralized PIT vectors."""

    def __init__(self, in_dim: int = IN_DIM, n_anc: int = N_ANC, d_attn: int = 64, n_factors: int = 8, dropout: float = 0.45):
        super().__init__()
        self.n_anc = n_anc
        self.d_attn = d_attn
        self.gate = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, n_anc))
        self.in_norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Sequential(nn.Linear(in_dim, d_attn), nn.SiLU(), nn.LayerNorm(d_attn))
        self.latent_q = nn.Parameter(torch.randn(n_factors, d_attn) * 0.08)
        self.k_stock = nn.Linear(d_attn, d_attn, bias=False)
        self.v_stock = nn.Linear(d_attn, d_attn, bias=False)
        self.q_stock = nn.Linear(d_attn, d_attn, bias=False)
        self.k_factor = nn.Linear(d_attn, d_attn, bias=False)
        self.v_factor = nn.Linear(d_attn, d_attn, bias=False)
        self.ctx_norm = nn.LayerNorm(d_attn)
        self.out_mlp = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_attn * 2, d_attn), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_attn, 1)
        )
        self.res_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mkt = x[:, -4:]
        base = (x[:, : self.n_anc] * F.softmax(self.gate(mkt), dim=1)).sum(dim=1)
        h = self.proj(self.drop(self.in_norm(x)))
        scale = float(self.d_attn) ** -0.5
        factors = F.softmax((self.latent_q @ self.k_stock(h).T) * scale, dim=-1) @ self.v_stock(h)
        ctx = self.ctx_norm(F.softmax((self.q_stock(h) @ self.k_factor(factors).T) * scale, dim=-1) @ self.v_factor(factors))
        return base + torch.tanh(self.res_scale) * self.out_mlp(torch.cat([h, h - ctx], dim=1)).squeeze(-1)


def load_pit_index(pit_parquet: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load bounded <=2026-10-23 PIT parquet into causal per-code lookup arrays."""
    df = enforce_pit_cutoff_guard(pd.read_parquet(pit_parquet))
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["pub_day"] = pd.to_datetime(df["pub_date"]).astype("datetime64[ns]").astype("int64") // 86_400_000_000_000
    df = df.sort_values(["code", "pub_day", "stat_date"]).drop_duplicates(subset=["code", "pub_day"], keep="last")
    index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for code, grp in df.groupby("code", sort=False):
        days = grp["pub_day"].to_numpy(dtype=np.int64)
        vals = grp[RAW_PIT_COLS].to_numpy(dtype=np.float64)
        vals[:, 13] = -vals[:, 13]  # -liability_to_asset (higher solvency = better)
        index[str(code)] = (days, vals)
    return index


def extract_pit_neut_18d(
    d_str: str,
    codes: list[str],
    closes: np.ndarray,
    sec_np: np.ndarray,
    pct_np: np.ndarray,
    rev10_z: np.ndarray,
    pit_index: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Strictly causal PIT backward lookup (`pub_date <= d_str`) + FWL sector/size/rev10 neutralization (`[N, 18]`)."""
    n = len(codes)
    asof_day = int(pd.Timestamp(d_str).as_unit("ns").value // 86_400_000_000_000)
    raw = np.full((n, N_PIT_RATIOS), np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    freshness = np.zeros(n, dtype=np.float64)

    for i, code in enumerate(codes):
        ent = pit_index.get(code)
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

    z_sz = standardize_1d(rank_pct_centered(pct_np.astype(np.float64)))
    z_rv = standardize_1d(rev10_z.astype(np.float64))
    z_mat = np.column_stack([_demean_sec(z_sz), _demean_sec(z_rv)])
    ztz = z_mat.T @ z_mat + 1e-4 * np.eye(2)

    neut = np.zeros((n, N_PIT_RATIOS), dtype=np.float64)
    for j in range(N_PIT_RATIOS):
        col = raw[:, j]
        fin = np.isfinite(col)
        col_z = np.zeros(n, dtype=np.float64)
        if fin.sum() >= 10:
            sub = col[fin]
            sub = np.clip(sub, np.quantile(sub, 0.01), np.quantile(sub, 0.99))
            col_z[fin] = np.clip(standardize_1d(rank_pct_centered(sub)), -5.0, 5.0)
        dm = _demean_sec(col_z)
        beta = np.linalg.solve(ztz, z_mat.T @ dm)
        neut[:, j] = np.clip(standardize_1d(dm - z_mat @ beta), -5.0, 5.0)

    valid_f = valid_mask.astype(np.float64) - float(valid_mask.mean())
    fresh_z = standardize_1d(freshness) if valid_mask.sum() >= 10 else np.zeros(n, dtype=np.float64)
    return np.column_stack([neut, valid_f, fresh_z]).astype(np.float32)


def build_g44_date_batches(
    pkl_path: Path,
    lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    date_from: str,
    date_to: str,
    min_cross_section: int = 100,
    default_sector: int = 85,
) -> tuple[list[tuple], list[str], list[tuple]]:
    """Match `build_g2_date_batches` while retaining `sym_codes` for causal PIT joining."""
    with pkl_path.open("rb") as f:
        raw_panel: dict[str, pd.DataFrame] = pickle.load(f)

    sym_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    sym_codes: list[str] = []
    date_records: dict[str, list[tuple[int, int, int, float, float, float, float, float]]] = {}

    for symbol, df in raw_panel.items():
        df = df.sort_index()
        if len(df) < 131:
            continue
        idx = pd.DatetimeIndex(df.index)
        raw_vals = df[FEATURES].to_numpy(dtype=np.float32)
        stamps = np.column_stack([idx.minute, idx.hour, idx.weekday, idx.day, idx.month]).astype(np.float32)
        dates_str = idx.strftime("%Y-%m-%d").to_numpy()
        dates_ns = idx.to_numpy(dtype="datetime64[ns]").view(np.int64)
        sec_arr, pct_arr = lookup_conditions_for_symbol(lookup, str(symbol), dates_ns, default_sector)
        if "size_percentile" in df.columns:
            inline_pct = pd.to_numeric(df["size_percentile"], errors="coerce").to_numpy(dtype=np.float32)
            pct_arr = np.where(np.isfinite(inline_pct), inline_pct, pct_arr)
        sym_arrays.append((raw_vals, stamps))
        sym_codes.append(str(symbol).split(".")[-1].zfill(6))
        s_i = len(sym_arrays) - 1
        closes = raw_vals[:, 3].astype(np.float64)

        valid_t = np.where((dates_str >= date_from) & (dates_str <= date_to))[0]
        for t in valid_t:
            if t < 119 or t + 10 >= len(df):
                continue
            c0, cp = closes[t], closes[t - 10]
            if c0 <= 1e-8 or cp <= 1e-8:
                continue
            r3 = float(closes[t + 3] / c0 - 1.0)
            r5 = float(closes[t + 5] / c0 - 1.0)
            r10 = float(closes[t + 10] / c0 - 1.0)
            if not (math.isfinite(r3) and math.isfinite(r5) and math.isfinite(r10)):
                continue
            rev10_past = float(-(c0 / cp - 1.0))
            date_records.setdefault(str(dates_str[t]), []).append((s_i, int(t), int(sec_arr[t]), float(pct_arr[t]), r3, r5, r10, rev10_past))

    batches = []
    for d_str in sorted(date_records.keys()):
        recs = date_records[d_str]
        if len(recs) < min_cross_section:
            continue
        s_idx = np.asarray([r[0] for r in recs], dtype=np.int32)
        t_idx = np.asarray([r[1] for r in recs], dtype=np.int32)
        sec_np = np.asarray([r[2] for r in recs], dtype=np.int64)
        pct_np = np.asarray([r[3] for r in recs], dtype=np.float32)
        r3 = np.asarray([r[4] for r in recs], dtype=np.float64)
        r5 = np.asarray([r[5] for r in recs], dtype=np.float64)
        r10 = np.asarray([r[6] for r in recs], dtype=np.float64)
        rev10_np = np.asarray([r[7] for r in recs], dtype=np.float64)
        y_multi = standardize_1d(0.20 * rank_pct_centered(r3) + 0.30 * rank_pct_centered(r5) + 0.50 * rank_pct_centered(r10))
        batches.append((d_str, s_idx, t_idx, sec_np, pct_np, y_multi, rev10_np, r10))
    return sym_arrays, sym_codes, batches


@torch.inference_mode()
def _pca_worker(args: tuple) -> str:
    rank, n_gpus, paths, sym_tr, sub_batches = args
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    device, stu = _load_student_only(rank, paths)
    try:
        gc2 = torch.zeros((SL_C2.stop - SL_C2.start, SL_C2.stop - SL_C2.start), dtype=torch.float64, device=device)
        gmn = torch.zeros((SL_MINI.stop - SL_MINI.start, SL_MINI.stop - SL_MINI.start), dtype=torch.float64, device=device)
        for b in [b for i, b in enumerate(sub_batches) if i % n_gpus == rank]:
            _, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            xs = _fwd_ext(stu, sym_tr, s_idx, t_idx, sec_np, pct_np).to(torch.float64)
            gc2.addmm_(xs[:, SL_C2].T, xs[:, SL_C2])
            gmn.addmm_(xs[:, SL_MINI].T, xs[:, SL_MINI])
        out = str(TMP_DIR / f"pca_r{rank}.pt")
        torch.save({"gc2": gc2.cpu().numpy(), "gmn": gmn.cpu().numpy()}, out)
        return out
    finally:
        stu.close()


@torch.inference_mode()
def _extract_worker(args: tuple) -> str:
    rank, n_gpus, paths, u_c2, u_mn, sym_tr, tr_codes, tr_batches, sym_val, val_codes, val_batches, pit_index = args
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    device, stu = _load_student_only(rank, paths)
    try:
        uc2_t = torch.as_tensor(u_c2, device=device, dtype=torch.float32)
        umn_t = torch.as_tensor(u_mn, device=device, dtype=torch.float32)
        targets = ("cvar", "nowhipsaw", "fwd5_10")
        schemes = ("regime", "crashentry", "liqcvar")

        g_tr = {s: torch.zeros((STUDENT_DIM, STUDENT_DIM), dtype=torch.float64, device=device) for s in schemes}
        r_tr = {s: {t: torch.zeros(STUDENT_DIM, dtype=torch.float64, device=device) for t in targets} for s in schemes}
        gp_tr = np.zeros((PIT_DIM, PIT_DIM), dtype=np.float64)
        rp_tr = {t: np.zeros(PIT_DIM, dtype=np.float64) for t in targets}

        tr_recs, n_rows = [], 0
        my_tr = [b for i, b in enumerate(tr_batches) if i % n_gpus == rank]
        for bi, b in enumerate(my_tr):
            d_str, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            path_d = extract_10d_path_targets(sym_tr, s_idx, t_idx)
            tgt = build_g39_targets(path_d)
            ctx_np, st = compute_quad_context_14d(sym_tr, s_idx, t_idx, pct_np)
            closes = np.asarray([float(sym_tr[s_idx[i]][0][t_idx[i], 3]) for i in range(len(s_idx))], dtype=np.float64)
            codes = [tr_codes[int(si)] for si in s_idx]
            pit_np = extract_pit_neut_18d(d_str, codes, closes, sec_np, pct_np, ctx_np[:, 2], pit_index)

            w_map = compute_wave4_date_weights(d_str, len(s_idx), st["b20"], float(np.mean(path_d["r10"])), float(np.mean(path_d["r5"])))
            w_liq = w_map["regime"] * (0.25 + 1.5 * st["amt_pct"].astype(np.float64))

            xs32 = _fwd_ext(stu, sym_tr, s_idx, t_idx, sec_np, pct_np)
            xs64 = xs32.to(torch.float64)
            yt = {t: torch.as_tensor(tgt[t], device=device, dtype=torch.float64) for t in targets}
            xx = xs64.T @ xs64
            xy = {t: xs64.T @ yt[t] for t in targets}
            for s in ("regime", "crashentry"):
                w = w_map[s]
                g_tr[s].add_(xx, alpha=w)
                for t in targets:
                    r_tr[s][t].add_(xy[t], alpha=w)
            wl_t = torch.as_tensor(w_liq, device=device, dtype=torch.float64)
            g_tr["liqcvar"].addmm_((xs64 * wl_t.unsqueeze(1)).T, xs64)
            r_tr["liqcvar"]["cvar"].addmv_(xs64.T, wl_t * yt["cvar"])

            pit64 = pit_np.astype(np.float64)
            gp_tr += w_map["regime"] * (pit64.T @ pit64)
            for t in targets:
                rp_tr[t] += w_map["regime"] * (pit64.T @ tgt[t].astype(np.float64))

            zc2 = zscore_cross_section_torch(xs32[:, SL_C2] @ uc2_t, clip_val=5.0).half().cpu().numpy()
            zmn = zscore_cross_section_torch(xs32[:, SL_MINI] @ umn_t, clip_val=5.0).half().cpu().numpy()
            tr_recs.append({
                "date": str(d_str), "zc2": zc2, "zmn": zmn, "pit": pit_np.astype(np.float16), "ctx": ctx_np,
                "y_cvar": tgt["cvar"].astype(np.float32), "y_fwd": tgt["fwd5_10"].astype(np.float32),
                "y_floor": tgt["floor10"].astype(np.float32), "w_crash": w_map["crashentry"],
            })
            n_rows += int(len(s_idx))
            if (bi + 1) % 80 == 0 or bi + 1 == len(my_tr):
                phase("g44_tr_ext", rank=rank, done=bi + 1, total=len(my_tr), rows=n_rows)

        p_gtr = {s: str(TMP_DIR / f"gtr_{s}_r{rank}.npy") for s in schemes}
        p_rtr = {s: {t: str(TMP_DIR / f"rtr_{s}_{t}_r{rank}.npy") for t in targets} for s in schemes}
        for s in schemes:
            np.save(p_gtr[s], g_tr[s].cpu().numpy())
            for t in targets:
                np.save(p_rtr[s][t], r_tr[s][t].cpu().numpy())

        g_va = {s: torch.zeros((STUDENT_DIM, STUDENT_DIM), dtype=torch.float64, device=device) for s in schemes}
        r_va = {s: {t: torch.zeros(STUDENT_DIM, dtype=torch.float64, device=device) for t in targets} for s in schemes}
        gp_va = np.zeros((PIT_DIM, PIT_DIM), dtype=np.float64)
        rp_va = {t: np.zeros(PIT_DIM, dtype=np.float64) for t in targets}
        val_recs = []
        for b in [b for i, b in enumerate(val_batches) if i % n_gpus == rank]:
            d_str, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            path_d = extract_10d_path_targets(sym_val, s_idx, t_idx)
            tgt = build_g39_targets(path_d)
            ctx_np, st = compute_quad_context_14d(sym_val, s_idx, t_idx, pct_np)
            closes = np.asarray([float(sym_val[s_idx[i]][0][t_idx[i], 3]) for i in range(len(s_idx))], dtype=np.float64)
            codes = [val_codes[int(si)] for si in s_idx]
            pit_np = extract_pit_neut_18d(d_str, codes, closes, sec_np, pct_np, ctx_np[:, 2], pit_index)

            w_map = compute_wave4_date_weights(d_str, len(s_idx), st["b20"], float(np.mean(path_d["r10"])), float(np.mean(path_d["r5"])))
            w_liq = w_map["regime"] * (0.25 + 1.5 * st["amt_pct"].astype(np.float64))

            xs32 = _fwd_ext(stu, sym_val, s_idx, t_idx, sec_np, pct_np)
            xs64 = xs32.to(torch.float64)
            yt = {t: torch.as_tensor(tgt[t], device=device, dtype=torch.float64) for t in targets}
            xx = xs64.T @ xs64
            xy = {t: xs64.T @ yt[t] for t in targets}
            for s in ("regime", "crashentry"):
                w = w_map[s]
                g_va[s].add_(xx, alpha=w)
                for t in targets:
                    r_va[s][t].add_(xy[t], alpha=w)
            wl_t = torch.as_tensor(w_liq, device=device, dtype=torch.float64)
            g_va["liqcvar"].addmm_((xs64 * wl_t.unsqueeze(1)).T, xs64)
            r_va["liqcvar"]["cvar"].addmv_(xs64.T, wl_t * yt["cvar"])

            pit64 = pit_np.astype(np.float64)
            gp_va += w_map["regime"] * (pit64.T @ pit64)
            for t in targets:
                rp_va[t] += w_map["regime"] * (pit64.T @ tgt[t].astype(np.float64))

            if VAL_SEL_START <= str(d_str) <= VAL_SEL_END:
                xp = str(TMP_DIR / f"vsel_{d_str}_r{rank}.npy")
                np.save(xp, xs32.half().cpu().numpy())
                zc2 = zscore_cross_section_torch(xs32[:, SL_C2] @ uc2_t, clip_val=5.0).half().cpu().numpy()
                zmn = zscore_cross_section_torch(xs32[:, SL_MINI] @ umn_t, clip_val=5.0).half().cpu().numpy()
                val_recs.append({
                    "date": str(d_str), "xp": xp, "zc2": zc2, "zmn": zmn, "pit": pit_np.astype(np.float16),
                    "ctx": ctx_np, "cvar_raw": tgt["cvar_raw"], "fwd_raw": tgt["fwd_raw"],
                })

        p_gva = {s: str(TMP_DIR / f"gva_{s}_r{rank}.npy") for s in schemes}
        p_rva = {s: {t: str(TMP_DIR / f"rva_{s}_{t}_r{rank}.npy") for t in targets} for s in schemes}
        for s in schemes:
            np.save(p_gva[s], g_va[s].cpu().numpy())
            for t in targets:
                np.save(p_rva[s][t], r_va[s][t].cpu().numpy())

        out = str(TMP_DIR / f"meta_r{rank}.pt")
        torch.save({
            "rank": rank, "n_rows": n_rows,
            "p_gtr": p_gtr, "p_rtr": p_rtr, "p_gva": p_gva, "p_rva": p_rva,
            "gp_tr": gp_tr, "rp_tr": rp_tr, "gp_va": gp_va, "rp_va": rp_va,
            "tr_recs": tr_recs, "val_sel_recs": val_recs,
        }, out)
        return out
    finally:
        stu.close()


@torch.inference_mode()
def _project_oof_worker(args: tuple) -> str:
    rank, n_gpus, paths, opp_heads, sym_tr, tr_batches = args
    device, stu = _load_student_only(rank, paths)
    try:
        ht = {k: (sl, torch.as_tensor(w, device=device, dtype=torch.float32)) for k, (sl, w) in opp_heads.items() if sl is not None}
        out_map = {}
        for b in [b for i, b in enumerate(tr_batches) if i % n_gpus == rank]:
            d_str, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            xs = _fwd_ext(stu, sym_tr, s_idx, t_idx, sec_np, pct_np)
            res = {}
            for k, (sl, wt) in ht.items():
                v = xs[:, sl] @ wt
                res[k] = ((v - v.mean()) / v.std(unbiased=False).clamp_min(1e-6)).cpu().numpy().astype(np.float32)
            out_map[str(d_str)] = res
        out = str(TMP_DIR / f"oof_r{rank}.pt")
        torch.save(out_map, out)
        return out
    finally:
        stu.close()


def _train_nn_worker(args: tuple) -> dict:
    rank, jobs, train_pt, val_pt = args
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    train_days = torch.load(train_pt, map_location="cpu", weights_only=False)
    val_days = torch.load(val_pt, map_location="cpu", weights_only=False)

    out = {}
    for name, kind, lr, wd in jobs:
        states, vics = [], []
        for seed in (42, 102, 202):
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = (PITFiLMDualTailMLP() if kind == "film" else PITCrossStockTailNet()).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=lr * 0.1)
            best_ic, best_sd = -1e9, None
            for _ep in range(18):
                m.train()
                for idx in np.random.permutation(len(train_days)):
                    x_np, yc_np, yf_np, yfl_np, wc = train_days[idx]
                    xt = torch.as_tensor(x_np, device=device, dtype=torch.float32)
                    yc = torch.as_tensor(yc_np, device=device, dtype=torch.float32)
                    yf = torch.as_tensor(yf_np, device=device, dtype=torch.float32)
                    yfl = torch.as_tensor(yfl_np, device=device, dtype=torch.float32)
                    opt.zero_grad(set_to_none=True)
                    if kind == "film":
                        mc, mf, mfl = m(xt)
                        loss = (
                            0.45 * tail_penalized_cosic_loss(mc, yc, yfl)
                            + 0.35 * cosine_ic_loss_vec(mf, yf)
                            + 0.20 * cosine_ic_loss_vec(mfl, yfl)
                        ) * min(float(wc), 2.5)
                    else:
                        pred = m(xt)
                        bl = 0.55 * yc + 0.45 * yf
                        bl = (bl - bl.mean()) / bl.std(unbiased=False).clamp_min(1e-6)
                        loss = tail_penalized_cosic_loss(pred, bl, yfl) * min(float(wc), 2.5)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()
                m.eval()
                with torch.inference_mode():
                    p1, p2, ds, cv, fw = [], [], [], [], []
                    for d_str, xvn, cr, fr in val_days:
                        xv = torch.as_tensor(xvn, device=device, dtype=torch.float32)
                        if kind == "film":
                            mc, mf, _ = m(xv)
                            p1.append(mc.cpu().numpy())
                            p2.append(mf.cpu().numpy())
                        else:
                            pr = m(xv).cpu().numpy()
                            p1.append(pr)
                            p2.append(pr)
                        ds.append(np.full(len(cr), d_str))
                        cv.append(cr)
                        fw.append(fr)
                    dc = np.concatenate(ds)
                    ic = 0.5 * daily_spearman_ic(dc, np.concatenate(p1), np.concatenate(cv)) + 0.5 * daily_spearman_ic(dc, np.concatenate(p2), np.concatenate(fw))
                if ic > best_ic:
                    best_ic = ic
                    best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            assert best_sd is not None
            states.append(best_sd)
            vics.append(best_ic)
        out[name] = {"kind": kind, "states": states, "val_ic": float(np.mean(vics))}
    return out


@torch.inference_mode()
def _score_oos_worker(args: tuple) -> str:
    rank, n_gpus, paths, u_c2, u_mn, stu_heads, pit_heads, nn_specs, lgbm_paths, pit_index, sym_oos, oos_batches = args
    import lightgbm as lgb

    device, stu = _load_student_only(rank, paths)
    try:
        uc2_t = torch.as_tensor(u_c2, device=device, dtype=torch.float32)
        umn_t = torch.as_tensor(u_mn, device=device, dtype=torch.float32)
        ht = {k: (sl, torch.as_tensor(w, device=device, dtype=torch.float32)) for k, (sl, w) in stu_heads.items()}
        nn_loaded = {}
        for name, spec in nn_specs.items():
            mods = []
            for sd in spec["states"]:
                m = (PITFiLMDualTailMLP() if spec["kind"] == "film" else PITCrossStockTailNet()).to(device)
                m.load_state_dict(sd)
                m.eval()
                mods.append(m)
            nn_loaded[name] = (spec["kind"], mods)
        boosters = {k: lgb.Booster(model_file=p) for k, p in lgbm_paths.items()}

        frames = []
        for d_str, recs in [b for i, b in enumerate(oos_batches) if i % n_gpus == rank]:
            s_idx = np.asarray([r[0] for r in recs], dtype=np.int32)
            t_idx = np.asarray([r[1] for r in recs], dtype=np.int32)
            sec_b = np.asarray([r[2] for r in recs], dtype=np.int64)
            pct_b = np.asarray([r[3] for r in recs], dtype=np.float32)
            ctx_np, _ = compute_quad_context_14d(sym_oos, s_idx, t_idx, pct_b)
            closes = np.asarray([float(sym_oos[s_idx[i]][0][t_idx[i], 3]) for i in range(len(s_idx))], dtype=np.float64)
            codes = [str(r[5]).split(".")[-1].zfill(6) for r in recs]
            pit_np = extract_pit_neut_18d(d_str, codes, closes, sec_b, pct_b, ctx_np[:, 2], pit_index)

            xs = _fwd_ext(stu, sym_oos, s_idx, t_idx, sec_b, pct_b)
            raw_s = {}
            for k, (sl, wt) in ht.items():
                v = xs[:, sl] @ wt
                raw_s[k] = ((v - v.mean()) / v.std(unbiased=False).clamp_min(1e-6)).cpu().numpy().astype(np.float32)
            for k, w_np in pit_heads.items():
                raw_s[k] = standardize_1d(pit_np @ w_np).astype(np.float32)

            zc2 = zscore_cross_section_torch(xs[:, SL_C2] @ uc2_t, clip_val=5.0).cpu().numpy().astype(np.float32)
            zmn = zscore_cross_section_torch(xs[:, SL_MINI] @ umn_t, clip_val=5.0).cpu().numpy().astype(np.float32)
            x_in = np.concatenate([np.column_stack([raw_s[k] for k in ANCHOR_KEYS]), zc2, zmn, pit_np, ctx_np], axis=1).astype(np.float32)
            xt = torch.as_tensor(x_in, device=device, dtype=torch.float32)

            pit_comb = 0.5 * raw_s["pit_neut_cvar"] + 0.5 * raw_s["pit_neut_fwd5_10"]
            pit_pct = pd.Series(pit_comb).rank(pct=True, method="average").to_numpy(dtype=np.float32)
            veto_mask = ((pit_np[:, 16] > 0.0) & (pit_pct <= 0.10)).astype(np.float32)

            df_d = pd.DataFrame({
                "identity": [r[4] for r in recs],
                "symbol": [r[5] for r in recs],
                "asof_date": d_str,
                "p_g44_pit_neut_ridge": standardize_1d(pit_comb).astype(np.float32),
                "p_g44_mc2_ridge_fwd5_10": raw_s["mc2_fwd5_10"],
                "p_g44_pit_veto_mask": veto_mask,
            })
            for _name, (kind, mods) in nn_loaded.items():
                if kind == "film":
                    mc = standardize_1d(np.mean([m(xt)[0].cpu().numpy() for m in mods], axis=0))
                    mf = standardize_1d(np.mean([m(xt)[1].cpu().numpy() for m in mods], axis=0))
                    mfl = standardize_1d(np.mean([m(xt)[2].cpu().numpy() for m in mods], axis=0))
                    df_d["p_g44_film_cvar_shield"] = standardize_1d(mc + 0.35 * mfl).astype(np.float32)
                    df_d["p_g44_film_cont_shield"] = standardize_1d(0.55 * mc + 0.45 * mf + 0.25 * mfl).astype(np.float32)
                else:
                    df_d["p_g44_xstock_tail"] = standardize_1d(np.mean([m(xt).cpu().numpy() for m in mods], axis=0)).astype(np.float32)
            df_d["p_g44_lgbm_cvar"] = standardize_1d(boosters["cvar"].predict(x_in, num_threads=1)).astype(np.float32)
            df_d["p_g44_lgbm_fwd5_10"] = standardize_1d(boosters["fwd"].predict(x_in, num_threads=1)).astype(np.float32)
            frames.append(df_d)

        out_csv = str(TMP_DIR / f"oos_r{rank}.csv.gz")
        pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False, compression="gzip")
        return out_csv
    finally:
        stu.close()


def main() -> None:
    from huggingface_hub import snapshot_download

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "finetune" / "oos_eval" / "base_clean_sealed_oos"))
    import evaluate_base_sealed as ev

    OUTPUT.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_gpus = detect_gpu_count()
    phase("g44_started", gpus=n_gpus, zero_base_pts=True)

    pit_parquet = find_dataset_file(INPUT, "pit-fundamentals", "pit_fundamentals_2021_20261023.parquet")
    pit_index = load_pit_index(pit_parquet)
    phase("g44_pit_loaded", codes=len(pit_index))

    paths = {
        "c2": str(find_c2_weights(INPUT).parent),
        "mini": snapshot_download("NeoQuasar/Kronos-mini", local_dir="/tmp/hf_kronos_mini"),
        "tok2k": snapshot_download("NeoQuasar/Kronos-Tokenizer-2k", local_dir="/tmp/hf_tok2k"),
        "tok_base": snapshot_download("NeoQuasar/Kronos-Tokenizer-base", local_dir="/tmp/hf_tok_base"),
    }
    train_pkl = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "train_data.pkl")
    val_pkl = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "val_data.pkl")
    meta_csv = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "asset_metadata.csv")
    oos_raw = find_dataset_file(INPUT, "a-share-120d-oos-20260717-20261023-v2", "combined_raw.csv")

    lookup = build_fast_metadata_lookup(meta_csv, ev.SECTOR_MAP)
    sym_tr, tr_codes, tr_batches = build_g44_date_batches(train_pkl, lookup, TRAIN_START_G44, TRAIN_FIT_END, min_cross_section=200)
    tr_batches = tr_batches[::TRAIN_STRIDE_G44]
    sym_val, val_codes, val_batches = build_g44_date_batches(val_pkl, lookup, "2025-07-01", VAL_SEL_END, min_cross_section=100)

    pca_tr = [b for b in tr_batches if b[0] <= STATIC_PCA_CUTOFF]
    step = max(1, len(pca_tr) // 36)
    pca_pts = run_gpu_workers_failfast(_pca_worker, [(r, n_gpus, paths, sym_tr, pca_tr[::step][:36]) for r in range(n_gpus)], tag="g44_pca")
    gc2 = sum(torch.load(p, map_location="cpu", weights_only=False)["gc2"] for p in pca_pts)
    gmn = sum(torch.load(p, map_location="cpu", weights_only=False)["gmn"] for p in pca_pts)
    for p in pca_pts:
        Path(p).unlink(missing_ok=True)
    def _evec(mat, k):
        _, v = np.linalg.eigh(mat)
        return v[:, -k:][:, ::-1].astype(np.float32).copy()
    u_c2, u_mn = _evec(gc2, K_PCA_C2), _evec(gmn, K_PCA_MINI)
    del gc2, gmn

    meta_pts = run_gpu_workers_failfast(
        _extract_worker,
        [(r, n_gpus, paths, u_c2, u_mn, sym_tr, tr_codes, tr_batches, sym_val, val_codes, val_batches, pit_index) for r in range(n_gpus)],
        tag="g44_ext",
    )
    metas = sorted([torch.load(p, map_location="cpu", weights_only=False) for p in meta_pts], key=lambda d: d["rank"])
    for p in meta_pts:
        Path(p).unlink(missing_ok=True)
    del sym_val, val_codes, val_batches
    gc.collect()

    n_tr_rows = sum(d["n_rows"] for d in metas)
    tr_recs = sorted([r for d in metas for r in d["tr_recs"]], key=lambda r: r["date"])
    vs_recs = sorted([r for d in metas for r in d["val_sel_recs"]], key=lambda r: r["date"])

    xs_sel = np.concatenate([np.load(r["xp"]).astype(np.float32) for r in vs_recs], axis=0)
    pit_sel = np.concatenate([r["pit"].astype(np.float32) for r in vs_recs], axis=0)
    d_sel = np.concatenate([np.full(len(r["cvar_raw"]), r["date"]) for r in vs_recs])
    sel_eval = {
        "cvar": np.concatenate([r["cvar_raw"] for r in vs_recs]),
        "nowhipsaw": np.concatenate([r["cvar_raw"] for r in vs_recs]),
        "fwd5_10": np.concatenate([r["fwd_raw"] for r in vs_recs]),
    }

    stu_specs = [
        ("mc2_cvar", SL_MINIC2, "regime", "cvar"),
        ("mc2_nowhipsaw", SL_MINIC2, "regime", "nowhipsaw"),
        ("mc2_fwd5_10", SL_MINIC2, "regime", "fwd5_10"),
        ("mc2_liqcvar", SL_MINIC2, "liqcvar", "cvar"),
        ("mc2_crashentry", SL_MINIC2, "crashentry", "cvar"),
    ]
    stu_full_heads, stu_tr_heads, stu_opp_heads, selection = {}, {}, [{} for _ in range(n_gpus)], {}
    for sch in ("regime", "crashentry", "liqcvar"):
        g_tr = [np.load(d["p_gtr"][sch]) for d in metas]
        g_va = [np.load(d["p_gva"][sch]) for d in metas]
        g_tr_s, g_all_s = sum(g_tr), sum(g_tr) + sum(g_va)
        for name, sl, _s, tkey in [sp for sp in stu_specs if sp[2] == sch]:
            r_tr = [np.load(d["p_rtr"][sch][tkey]) for d in metas]
            r_va = [np.load(d["p_rva"][sch][tkey]) for d in metas]
            r_tr_s, r_all_s = sum(r_tr), sum(r_tr) + sum(r_va)
            xv = xs_sel[:, sl].astype(np.float64)
            best_a, best_ic = None, -1e9
            for a in ALPHAS_STU:
                w = solve_ridge_subblock(g_tr_s, r_tr_s, sl, a)
                ic = daily_spearman_ic(d_sel, xv @ w, sel_eval[tkey])
                if ic > best_ic:
                    best_ic, best_a = ic, a
            assert best_a is not None
            stu_tr_heads[name] = (sl, solve_ridge_subblock(g_tr_s, r_tr_s, sl, best_a).astype(np.float32))
            stu_full_heads[name] = (sl, solve_ridge_subblock(g_all_s, r_all_s, sl, best_a).astype(np.float32))
            for r in range(n_gpus):
                opp = (r + 1) % n_gpus if n_gpus > 1 else 0
                stu_opp_heads[r][name] = (sl, solve_ridge_subblock(g_tr[opp], r_tr[opp], sl, best_a * (0.5 if n_gpus > 1 else 1.0)).astype(np.float32))
            selection[f"stu_{name}"] = {"alpha": float(best_a), "val_ic": float(best_ic)}
        for d in metas:
            Path(d["p_gtr"][sch]).unlink(missing_ok=True)
            Path(d["p_gva"][sch]).unlink(missing_ok=True)
            for t in ("cvar", "nowhipsaw", "fwd5_10"):
                Path(d["p_rtr"][sch][t]).unlink(missing_ok=True)
                Path(d["p_rva"][sch][t]).unlink(missing_ok=True)

    # Solve Sector+Size Neutralized 18d PIT Ridge anchors
    gp_tr_l = [d["gp_tr"] for d in metas]
    gp_tr_s = sum(gp_tr_l)
    gp_all = gp_tr_s + sum(d["gp_va"] for d in metas)
    pit_full, pit_tr, pit_opp = {}, {}, [{} for _ in range(n_gpus)]
    for p_name, tkey in [("pit_neut_cvar", "cvar"), ("pit_neut_fwd5_10", "fwd5_10")]:
        rp_tr_l = [d["rp_tr"][tkey] for d in metas]
        rp_tr_s = sum(rp_tr_l)
        rp_all = rp_tr_s + sum(d["rp_va"][tkey] for d in metas)
        best_a, best_ic = None, -1e9
        for a in ALPHAS_PIT:
            w = np.linalg.solve(gp_tr_s + a * np.eye(PIT_DIM), rp_tr_s)
            ic = daily_spearman_ic(d_sel, pit_sel @ w, sel_eval[tkey])
            if ic > best_ic:
                best_ic, best_a = ic, a
        assert best_a is not None
        pit_tr[p_name] = np.linalg.solve(gp_tr_s + best_a * np.eye(PIT_DIM), rp_tr_s).astype(np.float32)
        pit_full[p_name] = np.linalg.solve(gp_all + best_a * np.eye(PIT_DIM), rp_all).astype(np.float32)
        for r in range(n_gpus):
            opp = (r + 1) % n_gpus if n_gpus > 1 else 0
            a_o = best_a * (0.5 if n_gpus > 1 else 1.0)
            pit_opp[r][p_name] = np.linalg.solve(gp_tr_l[opp] + a_o * np.eye(PIT_DIM), rp_tr_l[opp]).astype(np.float32)
        selection[p_name] = {"alpha": float(best_a), "val_ic": float(best_ic)}
    del metas, pit_sel
    gc.collect()

    oof_pts = run_gpu_workers_failfast(_project_oof_worker, [(r, n_gpus, paths, stu_opp_heads[r], sym_tr, tr_batches) for r in range(n_gpus)], tag="g44_oof")
    oof_map = {}
    for p in oof_pts:
        oof_map.update(torch.load(p, map_location="cpu", weights_only=False))
        Path(p).unlink(missing_ok=True)
    del sym_tr, tr_codes, tr_batches
    gc.collect()

    train_days = []
    for i, rec in enumerate(tr_recs):
        fold = (0 if i % 2 == 0 else 1) if n_gpus >= 2 else 0
        om = oof_map[rec["date"]]
        pit32 = rec["pit"].astype(np.float32)
        p_anc = {k: standardize_1d(pit32 @ pit_opp[fold][k]).astype(np.float32) for k in ("pit_neut_cvar", "pit_neut_fwd5_10")}
        anc = np.column_stack([om[k] if k in om else p_anc[k] for k in ANCHOR_KEYS]).astype(np.float32)
        xin = np.concatenate([anc, rec["zc2"].astype(np.float32), rec["zmn"].astype(np.float32), pit32, rec["ctx"]], axis=1).astype(np.float32)
        train_days.append((xin, rec["y_cvar"], rec["y_fwd"], rec["y_floor"], rec["w_crash"]))

    val_days = []
    for rec in vs_recs:
        xf = np.load(rec["xp"]).astype(np.float32)
        Path(rec["xp"]).unlink(missing_ok=True)
        pit32 = rec["pit"].astype(np.float32)
        s_anc = {k: standardize_1d(xf[:, sl] @ w).astype(np.float32) for k, (sl, w) in stu_tr_heads.items()}
        s_anc.update({k: standardize_1d(pit32 @ w).astype(np.float32) for k, w in pit_tr.items()})
        anc = np.column_stack([s_anc[k] for k in ANCHOR_KEYS]).astype(np.float32)
        xvn = np.concatenate([anc, rec["zc2"].astype(np.float32), rec["zmn"].astype(np.float32), pit32, rec["ctx"]], axis=1).astype(np.float32)
        val_days.append((rec["date"], xvn, rec["cvar_raw"], rec["fwd_raw"]))
    del xs_sel, d_sel, sel_eval

    train_pt, val_pt = str(TMP_DIR / "tr.pt"), str(TMP_DIR / "va.pt")
    torch.save(train_days, train_pt)
    torch.save(val_days, val_pt)

    nn_jobs = (
        [(0, [("g44_film", "film", 1.4e-3, 2e-2)], train_pt, val_pt), (1, [("g44_xstock", "xstock", 1.2e-3, 2e-2)], train_pt, val_pt)]
        if n_gpus >= 2
        else [(0, [("g44_film", "film", 1.4e-3, 2e-2), ("g44_xstock", "xstock", 1.2e-3, 2e-2)], train_pt, val_pt)]
    )
    nn_specs = {}
    for part in run_gpu_workers_failfast(_train_nn_worker, nn_jobs, tag="g44_nn"):
        for k, v in part.items():
            nn_specs[k] = {"kind": v["kind"], "states": v["states"]}
            selection[k] = {"val_ic": v["val_ic"]}
    Path(train_pt).unlink(missing_ok=True)
    Path(val_pt).unlink(missing_ok=True)

    x_tr_lg = np.concatenate([d[0] for d in train_days], axis=0)
    yc_tr_lg = np.concatenate([d[1] for d in train_days], axis=0)
    yf_tr_lg = np.concatenate([d[2] for d in train_days], axis=0)
    x_va_lg = np.concatenate([d[1] for d in val_days], axis=0)
    d_va_lg = np.concatenate([np.full(len(d[2]), d[0]) for d in val_days])
    rc_va_lg = np.concatenate([d[2] for d in val_days])
    rf_va_lg = np.concatenate([d[3] for d in val_days])
    yc_va_z = np.concatenate([standardize_1d(rank_pct_centered(d[2])) for d in val_days], axis=0)
    yf_va_z = np.concatenate([standardize_1d(rank_pct_centered(d[3])) for d in val_days], axis=0)

    lgbm_paths = {"cvar": str(OUTPUT / "g44_lgbm_cvar.txt"), "fwd": str(OUTPUT / "g44_lgbm_fwd5_10.txt")}
    selection["g44_lgbm_cvar"] = fit_lgbm_regressor_isolated(x_tr_lg, yc_tr_lg, x_va_lg, yc_va_z, d_va_lg, rc_va_lg, lgbm_paths["cvar"], seed=20261205)
    selection["g44_lgbm_fwd5_10"] = fit_lgbm_regressor_isolated(x_tr_lg, yf_tr_lg, x_va_lg, yf_va_z, d_va_lg, rf_va_lg, lgbm_paths["fwd"], seed=20261206)
    del train_days, val_days, x_tr_lg, x_va_lg
    gc.collect()

    np.savez(OUTPUT / "g44_heads.npz", u_c2=u_c2, u_mn=u_mn, **{k: v[1] for k, v in stu_full_heads.items()}, **pit_full)
    torch.save({"nn_specs": nn_specs, "anchor_keys": ANCHOR_KEYS}, OUTPUT / "g44_models.pt")

    sym_oos, oos_batches = build_oos_batches(oos_raw.parent, ev.SECTOR_MAP)
    oos_csvs = run_gpu_workers_failfast(
        _score_oos_worker,
        [(r, n_gpus, paths, u_c2, u_mn, stu_full_heads, pit_full, nn_specs, lgbm_paths, pit_index, sym_oos, oos_batches) for r in range(n_gpus)],
        tag="g44_oos",
    )
    oos_df = pd.concat([pd.read_csv(p) for p in oos_csvs], ignore_index=True).sort_values(["asof_date", "symbol"])
    for p in oos_csvs:
        Path(p).unlink(missing_ok=True)
    if len(oos_df) != 335312:
        raise RuntimeError(f"Expected 335312 OOS rows, got {len(oos_df)}")
    oos_df.to_csv(OUTPUT / "oos_g44_scores.csv.gz", index=False, compression="gzip")

    summary = {"pit_codes": len(pit_index), "zero_base_pts": True, "n_train_rows": n_tr_rows, "selection": selection, "elapsed_sec": round(time.time() - t0, 1)}
    (OUTPUT / "g44_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    for k in ("mini", "tok2k", "tok_base"):
        shutil.rmtree(paths[k], ignore_errors=True)
    phase("g44_finished", oos_rows=len(oos_df), elapsed_sec=summary["elapsed_sec"])


if __name__ == "__main__":
    main()

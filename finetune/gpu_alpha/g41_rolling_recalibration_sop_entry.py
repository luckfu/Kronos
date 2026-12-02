"""G41: Production Rolling Recalibration SOP & Staleness Half-Life Study (<= 2026-10-23 ONLY).

Strictly zero-leakage with >= 20-calendar-day (>= 12 trading-day) D10 purge embargoes:
- Extractor: LightStudentCompactExtractor (C2 L=20,45,90 + 4.1M Mini L=30,45; 7,188d, Zero Base/PTS).
- Part A (4-Era Purged Walk-Forward, 2025-07-01 .. 2026-07-02):
  Static Frozen (fit <= 2025-06-10) vs Purged Expanding Recalibration across exponential decay
  half-lives HL in {inf, 360, 180, 90} trading days (alphas chosen inside each pre-embargo val window).
- Part B (Clean Seg B 2026-09-15 .. 2026-10-23, 25 dates):
  FROZEN_0702 (fit <= 2026-07-02) vs Purged Mid-OOS Recalibration (asof <= 2026-08-26, strictly verifying
  every label horizon t+10 <= 2026-09-11 < 2026-09-15) across HL in {inf, 180, 90} for Ridge,
  3-seed DualTailMLP, and isolated LightGBM.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from g1_kaggle_entry import build_oos_batches, find_dataset_file
from g1_multiscale_extract_and_fit import (
    OOS_END,
    OOS_START,
    TRAIN_FIT_END,
    VAL_SEL_END,
    VAL_SEL_START,
    build_fast_metadata_lookup,
    daily_spearman_ic,
    phase,
    rank_pct_centered,
    solve_ridge_subblock,
    standardize_1d,
    zscore_cross_section_torch,
)
from g2_rank_finetune import build_g2_date_batches, cosine_ic_loss_vec
from g39_tailshield_fwd_light_distill_entry import (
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

OUTPUT = Path(os.environ.get("G41_OUTPUT", "/kaggle/working/g41_out"))
INPUT = Path(os.environ.get("G41_INPUT", "/kaggle/input"))
TMP_DIR = Path("/tmp/_tmp_g41")

TRAIN_START_G41 = "2021-01-01"
TRAIN_STRIDE_G41 = 3
TRIU_R, TRIU_C = np.triu_indices(STUDENT_DIM)


def _pack_sym_fp32(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric [D, D] matrix into compact upper-triangular float32 1D vector."""
    return mat[TRIU_R, TRIU_C].astype(np.float32)


def _unpack_sym_fp64(vec: np.ndarray) -> np.ndarray:
    """Unpack upper-triangular vector into symmetric [D, D] float64 matrix."""
    mat = np.zeros((STUDENT_DIM, STUDENT_DIM), dtype=np.float64)
    mat[TRIU_R, TRIU_C] = vec
    mat[TRIU_C, TRIU_R] = vec
    return mat
STATIC_PCA_CUTOFF = "2025-06-10"
SEGB_START = "2026-09-15"
SEGB_RECAL_END = "2026-08-26"
PARTB_SEEDS = (42, 102, 202)
ALPHAS_SOP = (1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 1e10)

ERAS_PARTA = [
    ("Q3_25", "2025-07-01", "2025-09-30", "2025-06-10", "2025-04-20"),
    ("Q4_25", "2025-10-01", "2025-12-31", "2025-09-10", "2025-07-20"),
    ("Q1_26", "2026-01-01", "2026-03-31", "2025-12-10", "2025-10-20"),
    ("Q2_26", "2026-04-01", "2026-07-02", "2026-03-10", "2026-01-20"),
]

HALF_LIVES = ("inf", "360", "180", "90")
TARGETS_SOP = ("cvar", "nowhipsaw", "fwd5_10")

# Fine-grained chronological Gram buckets so >=12 trading-day purge cutoffs are bit-exact
# and exponential HL weights apply accurately without keeping 900x200MB matrices in RAM.
GRAM_BUCKETS = [
    ("B00_pre24", "2000-01-01", "2023-12-31"),
    ("B01_24h1", "2024-01-01", "2024-06-30"),
    ("B02_24h2", "2024-07-01", "2024-12-31"),
    ("B03_25q1", "2025-01-01", "2025-04-20"),
    ("B04_25p1", "2025-04-21", "2025-06-10"),
    ("B05_25p2", "2025-06-11", "2025-07-20"),
    ("B06_25q3a", "2025-07-21", "2025-09-10"),
    ("B07_25q3b", "2025-09-11", "2025-10-20"),
    ("B08_25q4", "2025-10-21", "2025-12-10"),
    ("B09_26p0", "2025-12-11", "2026-01-20"),
    ("B10_26q1", "2026-01-21", "2026-03-10"),
    ("B11_26q2a", "2026-03-11", "2026-04-30"),
    ("B12_26q2b", "2026-05-01", "2026-07-02"),
    ("B13_sega", "2026-07-17", "2026-08-26"),
]


def _bucket_for_date(d_str: str) -> str:
    for name, s, e in GRAM_BUCKETS:
        if s <= d_str <= e:
            return name
    raise RuntimeError(f"Date {d_str} outside configured GRAM_BUCKETS")


def exp_hl_weight(d_str: str, ref_date: str, hl_label: str) -> float:
    """Strictly causal sample-age decay weight anchored at `ref_date` (`age >= 0`)."""
    if hl_label == "inf":
        return 1.0
    hl_cal = float(hl_label) * 365.0 / 252.0
    age = max(0.0, float((datetime.strptime(ref_date, "%Y-%m-%d") - datetime.strptime(d_str, "%Y-%m-%d")).days))
    return float(0.5 ** (age / hl_cal))


class G41DualTailMLP(nn.Module):
    """Lightweight joint (cvar, fwd5_10, floor10) student MLP for Part B recalibration."""

    def __init__(self, in_dim: int, n_anc: int):
        super().__init__()
        self.n_anc = n_anc
        self.anc_scale = nn.Parameter(torch.zeros(max(1, n_anc)))
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.h_cvar = nn.Linear(128, 1)
        self.h_fwd = nn.Linear(128, 1)
        self.h_fl = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        if self.n_anc > 0:
            w = torch.softmax(self.anc_scale[: self.n_anc], dim=0)
            lin = (x[:, : self.n_anc] * w).sum(dim=1)
            mc_raw = lin + 0.55 * self.h_cvar(h).squeeze(-1)
            mf_raw = lin + 0.55 * self.h_fwd(h).squeeze(-1)
        else:
            mc_raw = self.h_cvar(h).squeeze(-1)
            mf_raw = self.h_fwd(h).squeeze(-1)
        mc = zscore_cross_section_torch(mc_raw.unsqueeze(1)).squeeze(1)
        mf = zscore_cross_section_torch(mf_raw.unsqueeze(1)).squeeze(1)
        mfl = zscore_cross_section_torch(self.h_fl(h).squeeze(-1).unsqueeze(1)).squeeze(1)
        return mc, mf, mfl


def fit_weighted_lgbm_top(xtr, ytr, wtr, xva, yva, dva, rva, outp: str, sd: int) -> float:
    """Top-level helper for isolated subprocess weighted LightGBM training."""
    import lightgbm as lgb

    m = lgb.LGBMRegressor(
        n_estimators=550,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=800,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=250.0,
        reg_alpha=10.0,
        random_state=sd,
        n_jobs=-1,
        verbose=-1,
    )
    m.fit(xtr, ytr, sample_weight=wtr, eval_set=[(xva, yva)], callbacks=[lgb.early_stopping(45, verbose=False)])
    m.booster_.save_model(outp)
    return float(daily_spearman_ic(dva, m.predict(xva), rva))


@torch.inference_mode()
def _pca_worker(args: tuple) -> str:
    rank, n_gpus, paths, sym_tr, sub_batches = args
    device, stu = _load_student_only(rank, paths)
    try:
        g_c2 = torch.zeros((SL_C2.stop, SL_C2.stop), dtype=torch.float64, device=device)
        g_mn = torch.zeros((SL_MINI.stop - SL_MINI.start, SL_MINI.stop - SL_MINI.start), dtype=torch.float64, device=device)
        for b in [b for i, b in enumerate(sub_batches) if i % n_gpus == rank]:
            _, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            xs = _fwd_ext(stu, sym_tr, s_idx, t_idx, sec_np, pct_np).to(torch.float64)
            g_c2.addmm_(xs[:, SL_C2].T, xs[:, SL_C2])
            g_mn.addmm_(xs[:, SL_MINI].T, xs[:, SL_MINI])
        out = str(TMP_DIR / f"pca_r{rank}.pt")
        torch.save({"gc2": g_c2.cpu().numpy(), "gmn": g_mn.cpu().numpy()}, out)
        return out
    finally:
        stu.close()


def _verify_partb_oos_calendar(oos_raw_path: Path) -> None:
    raw = pd.read_csv(oos_raw_path, usecols=["date", "volume"])
    raw["date"] = raw["date"].astype(str)
    cal = sorted(raw.loc[raw["volume"] > 0, "date"].unique())
    idx_recal = cal.index(SEGB_RECAL_END)
    mature_d = cal[idx_recal + 10]
    if mature_d >= SEGB_START:
        raise RuntimeError(f"Embargo violated: {SEGB_RECAL_END} + 10td = {mature_d} >= {SEGB_START}")
    phase("g41_embargo_verified", recal_end=SEGB_RECAL_END, recal_d10_mature=mature_d, segb_start=SEGB_START)


@torch.inference_mode()
def _extract_sop_worker(args: tuple) -> str:
    rank, n_gpus, paths, u_c2, u_mn, sym_tr, tr_batches, sym_val, val_batches, sym_oos, oos_batches = args
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    device, stu = _load_student_only(rank, paths)
    try:
        uc2_t = torch.as_tensor(u_c2, device=device, dtype=torch.float32)
        umn_t = torch.as_tensor(u_mn, device=device, dtype=torch.float32)

        bkt_files: dict[str, dict[str, str]] = {}
        cur_bkt = None
        g_tr_acc = torch.zeros((STUDENT_DIM, STUDENT_DIM), dtype=torch.float64, device=device)
        r_tr_acc = {t: torch.zeros(STUDENT_DIM, dtype=torch.float64, device=device) for t in TARGETS_SOP}
        g_val_acc = torch.zeros((STUDENT_DIM, STUDENT_DIM), dtype=torch.float64, device=device)
        r_val_acc = {t: torch.zeros(STUDENT_DIM, dtype=torch.float64, device=device) for t in TARGETS_SOP}
        tr_cnt, val_cnt = 0, 0

        def _flush_clean(bname: str) -> None:
            nonlocal tr_cnt, val_cnt
            entry: dict[str, str] = {}
            if tr_cnt > 0:
                gp_tr = str(TMP_DIR / f"Gtr_{bname}_r{rank}.npy")
                np.save(gp_tr, _pack_sym_fp32(g_tr_acc.cpu().numpy()))
                entry["G_tr"] = gp_tr
                for t in TARGETS_SOP:
                    rp_tr = str(TMP_DIR / f"Rtr_{bname}_{t}_r{rank}.npy")
                    np.save(rp_tr, r_tr_acc[t].cpu().numpy().astype(np.float64))
                    entry[f"R_tr_{t}"] = rp_tr
            if val_cnt > 0:
                gp_va = str(TMP_DIR / f"Gva_{bname}_r{rank}.npy")
                np.save(gp_va, _pack_sym_fp32(g_val_acc.cpu().numpy()))
                entry["G_val"] = gp_va
                for t in TARGETS_SOP:
                    rp_va = str(TMP_DIR / f"Rva_{bname}_{t}_r{rank}.npy")
                    np.save(rp_va, r_val_acc[t].cpu().numpy().astype(np.float64))
                    entry[f"R_val_{t}"] = rp_va
            g_tr_acc.zero_()
            g_val_acc.zero_()
            for t in TARGETS_SOP:
                r_tr_acc[t].zero_()
                r_val_acc[t].zero_()
            tr_cnt, val_cnt = 0, 0
            bkt_files[bname] = entry

        # Assemble unified sorted timeline of pre-SegB batches across train_pkl, val_pkl, oos_pre0826
        timeline = []
        for b in tr_batches:
            timeline.append(("tr", b[0], sym_tr, b[1], b[2], b[3], b[4]))
        for b in val_batches:
            timeline.append(("val", b[0], sym_val, b[1], b[2], b[3], b[4]))
        for d_str, recs in oos_batches:
            if d_str <= SEGB_RECAL_END:
                s_idx = np.asarray([r[0] for r in recs], dtype=np.int32)
                t_idx = np.asarray([r[1] for r in recs], dtype=np.int32)
                sec_np = np.asarray([r[2] for r in recs], dtype=np.int64)
                pct_np = np.asarray([r[3] for r in recs], dtype=np.float32)
                timeline.append(("oos_recal", d_str, sym_oos, s_idx, t_idx, sec_np, pct_np))
        timeline.sort(key=lambda item: (item[1], item[0]))

        my_items = [it for i, it in enumerate(timeline) if i % n_gpus == rank]
        val_era_eval_recs = []
        partb_days = []

        for ii, (src, d_str, sym_ref, s_idx, t_idx, sec_np, pct_np) in enumerate(my_items):
            bname = _bucket_for_date(d_str)
            if cur_bkt is not None and bname != cur_bkt:
                _flush_clean(cur_bkt)
            cur_bkt = bname

            path_d = extract_10d_path_targets(sym_ref, s_idx, t_idx)
            tgt = build_g39_targets(path_d)
            ctx_np, st = compute_quad_context_14d(sym_ref, s_idx, t_idx, pct_np)
            w_reg = compute_wave4_date_weights(
                d_str, len(s_idx), st["b20"], float(np.mean(path_d["r10"])), float(np.mean(path_d["r5"])),
            )["regime"]

            xs32 = _fwd_ext(stu, sym_ref, s_idx, t_idx, sec_np, pct_np)
            xs64 = xs32.to(torch.float64)
            if src == "val":
                val_cnt += 1
                tgt_g, tgt_r = g_val_acc, r_val_acc
            else:
                tr_cnt += 1
                tgt_g, tgt_r = g_tr_acc, r_tr_acc
            tgt_g.add_(xs64.T @ xs64, alpha=w_reg)
            for t in TARGETS_SOP:
                yt = torch.as_tensor(tgt[t], device=device, dtype=torch.float64)
                tgt_r[t].add_(xs64.T @ yt, alpha=w_reg)

            zc2 = zscore_cross_section_torch(xs32[:, SL_C2] @ uc2_t, clip_val=5.0).half().cpu().numpy()
            zmn = zscore_cross_section_torch(xs32[:, SL_MINI] @ umn_t, clip_val=5.0).half().cpu().numpy()

            # Save compact raw slice (2021-01-01 .. 2026-08-26) for Part B MLP & LGBM
            if d_str >= "2021-01-01":
                partb_days.append({
                    "src": src, "date": d_str,
                    "zc2": zc2, "zmn": zmn, "ctx": ctx_np,
                    "y_cvar": tgt["cvar"], "y_nowhipsaw": tgt["nowhipsaw"], "y_fwd": tgt["fwd5_10"], "y_floor": tgt["floor10"],
                    "cvar_raw": tgt["cvar_raw"], "fwd_raw": tgt["fwd_raw"],
                    "w_reg": float(w_reg),
                })

            # Save compact eval slices ONLY where needed (val >= 2025-04-21, tr fallback 2025-04-21..06-10, oos_recal <= 08-26)
            if (src == "val" and d_str >= "2025-04-21") or (src == "tr" and "2025-04-21" <= d_str <= STATIC_PCA_CUTOFF) or (src == "oos_recal"):
                xp = str(TMP_DIR / f"x_{src}_{d_str}_r{rank}.npy")
                np.save(xp, xs32.half().cpu().numpy())
                val_era_eval_recs.append({
                    "src": src, "date": d_str, "x_path": xp,
                    "cvar_raw": tgt["cvar_raw"], "nowhipsaw_raw": (path_d["r10"] - 0.60 * np.maximum(0.0, path_d["r5"] - path_d["r10"])).astype(np.float64),
                    "fwd5_10_raw": tgt["fwd_raw"], "r10_raw": path_d["r10"].astype(np.float64),
                })

            if (ii + 1) % 120 == 0 or ii + 1 == len(my_items):
                phase("g41_extract_progress", rank=rank, done=ii + 1, total=len(my_items))

        if cur_bkt is not None:
            _flush_clean(cur_bkt)

        # Also extract Seg B (2026-09-15 .. 2026-10-23, 25 dates) student matrices directly to disk once
        segb_recs = []
        segb_batches = [b for b in oos_batches if SEGB_START <= b[0] <= OOS_END]
        for d_str, recs in [b for i, b in enumerate(segb_batches) if i % n_gpus == rank]:
            s_idx = np.asarray([r[0] for r in recs], dtype=np.int32)
            t_idx = np.asarray([r[1] for r in recs], dtype=np.int32)
            sec_np = np.asarray([r[2] for r in recs], dtype=np.int64)
            pct_np = np.asarray([r[3] for r in recs], dtype=np.float32)
            ctx_np, _ = compute_quad_context_14d(sym_oos, s_idx, t_idx, pct_np)
            xs32 = _fwd_ext(stu, sym_oos, s_idx, t_idx, sec_np, pct_np)
            zc2 = zscore_cross_section_torch(xs32[:, SL_C2] @ uc2_t, clip_val=5.0).cpu().numpy().astype(np.float32)
            zmn = zscore_cross_section_torch(xs32[:, SL_MINI] @ umn_t, clip_val=5.0).cpu().numpy().astype(np.float32)
            xp = str(TMP_DIR / f"segb_{d_str}_r{rank}.npy")
            np.save(xp, xs32.half().cpu().numpy())
            segb_recs.append({
                "date": d_str, "x_path": xp, "zc2": zc2, "zmn": zmn, "ctx": ctx_np,
                "identities": [r[4] for r in recs], "symbols": [r[5] for r in recs],
            })

        out = str(TMP_DIR / f"sop_meta_r{rank}.pt")
        torch.save({
            "rank": rank, "bkt_files": bkt_files, "val_era_eval_recs": val_era_eval_recs,
            "partb_days": partb_days, "segb_recs": segb_recs,
        }, out)
        return out
    finally:
        stu.close()


def _bucket_mid_date(s: str, e: str) -> str:
    d0 = datetime.strptime("2021-01-01" if s < "2021-01-01" else s, "%Y-%m-%d")
    d1 = datetime.strptime(e, "%Y-%m-%d")
    mid = d0 + (d1 - d0) / 2
    return mid.strftime("%Y-%m-%d")


def _combine_buckets(
    bkt_cache: dict, bucket_names: list[str], ref_date: str, hl_label: str, *, include_val: bool = True
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    g_triu = np.zeros(len(TRIU_R), dtype=np.float64)
    r = {t: np.zeros(STUDENT_DIM, dtype=np.float64) for t in TARGETS_SOP}
    b_map = {n: (s, e) for n, s, e in GRAM_BUCKETS}
    for bn in bucket_names:
        if bn not in bkt_cache:
            continue
        mid = _bucket_mid_date(*b_map[bn])
        w = exp_hl_weight(mid, ref_date, hl_label)
        if bkt_cache[bn]["G_tr"] is not None:
            g_triu += w * bkt_cache[bn]["G_tr"]
            for t in TARGETS_SOP:
                r[t] += w * bkt_cache[bn][f"R_tr_{t}"]
        if include_val and bkt_cache[bn]["G_val"] is not None:
            g_triu += w * bkt_cache[bn]["G_val"]
            for t in TARGETS_SOP:
                r[t] += w * bkt_cache[bn][f"R_val_{t}"]
    return _unpack_sym_fp64(g_triu), r


def _train_mlp_worker(args: tuple) -> dict:
    rank, jobs, data_pt, val_pt = args
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    all_days = torch.load(data_pt, map_location="cpu", weights_only=False)
    val_days = torch.load(val_pt, map_location="cpu", weights_only=False)
    out = {}
    for name, max_date, hl_label, anc_key_set, in_dim, n_anc in jobs:
        if max_date <= TRAIN_FIT_END:
            fit_days = [d for d in all_days if d["src"] == "tr" and d["date"] <= max_date]
            ev_days = val_days
        else:
            fit_days = [d for d in all_days if d["date"] <= max_date]
            ev_days = [d for d in fit_days if d["date"] >= "2026-08-05"]
        states, vics = [], []
        for seed in PARTB_SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = G41DualTailMLP(in_dim, n_anc).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1.4e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1.4e-4)
            best_ic, best_sd = -1e9, None
            for _ep in range(16):
                m.train()
                for idx in np.random.permutation(len(fit_days)):
                    rec = fit_days[idx]
                    if max_date > TRAIN_FIT_END and rec["date"] >= "2026-08-05":
                        # Reserve final ~15d inside <= 08-26 for clean early-stopping in RECAL_0826
                        continue
                    x = torch.as_tensor(rec[anc_key_set], device=device, dtype=torch.float32)
                    yc = torch.as_tensor(rec["y_cvar"], device=device, dtype=torch.float32)
                    yf = torch.as_tensor(rec["y_fwd"], device=device, dtype=torch.float32)
                    yfl = torch.as_tensor(rec["y_floor"], device=device, dtype=torch.float32)
                    wt = min(rec["w_reg"], 2.5) * exp_hl_weight(rec["date"], max_date, hl_label)
                    opt.zero_grad(set_to_none=True)
                    mc, mf, mfl = m(x)
                    loss = (0.45 * tail_penalized_cosic_loss(mc, yc, yfl) + 0.35 * cosine_ic_loss_vec(mf, yf) + 0.20 * cosine_ic_loss_vec(mfl, yfl)) * wt
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()
                m.eval()
                with torch.inference_mode():
                    pcs, pfs, ds, cvs, fws = [], [], [], [], []
                    ev_slice = ev_days if max_date <= TRAIN_FIT_END else [d for d in fit_days if d["date"] >= "2026-08-05"]
                    for rec in ev_slice:
                        xv = torch.as_tensor(rec[anc_key_set], device=device, dtype=torch.float32)
                        mc, mf, _ = m(xv)
                        pcs.append(mc.cpu().numpy())
                        pfs.append(mf.cpu().numpy())
                        ds.append(np.full(len(rec["cvar_raw"]), rec["date"]))
                        cvs.append(rec["cvar_raw"])
                        fws.append(rec["fwd_raw"])
                    dcat = np.concatenate(ds)
                    ic = 0.5 * daily_spearman_ic(dcat, np.concatenate(pcs), np.concatenate(cvs)) + 0.5 * daily_spearman_ic(dcat, np.concatenate(pfs), np.concatenate(fws))
                if ic > best_ic:
                    best_ic = ic
                    best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            assert best_sd is not None
            states.append(best_sd)
            vics.append(best_ic)
        out[name] = {"in_dim": in_dim, "n_anc": n_anc, "states": states, "val_ic": float(np.mean(vics))}
    return out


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
    phase("g41_started", gpus=n_gpus)

    train_pkl = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "train_data.pkl")
    val_pkl = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "val_data.pkl")
    meta_csv = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "asset_metadata.csv")
    oos_raw = find_dataset_file(INPUT, "a-share-120d-oos-20260717-20261023-v2", "combined_raw.csv")
    c2_dir = str(find_c2_weights(INPUT).parent)
    _verify_partb_oos_calendar(oos_raw)

    paths = {
        "mini": snapshot_download(repo_id="NeoQuasar/Kronos-mini", local_dir="/tmp/hf_kronos_mini"),
        "tok2k": snapshot_download(repo_id="NeoQuasar/Kronos-Tokenizer-2k", local_dir="/tmp/hf_tok2k"),
        "tok_base": snapshot_download(repo_id="NeoQuasar/Kronos-Tokenizer-base", local_dir="/tmp/hf_tok_base"),
        "c2": c2_dir,
    }

    lookup = build_fast_metadata_lookup(meta_csv, ev.SECTOR_MAP)
    sym_tr, tr_batches = build_g2_date_batches(train_pkl, lookup, TRAIN_START_G41, TRAIN_FIT_END, min_cross_section=200)
    tr_batches = tr_batches[::TRAIN_STRIDE_G41]
    sym_val, val_batches = build_g2_date_batches(val_pkl, lookup, "2025-04-21", VAL_SEL_END, min_cross_section=100)
    sym_oos, oos_batches = build_oos_batches(oos_raw.parent, ev.SECTOR_MAP)

    pca_tr = [b for b in tr_batches if b[0] <= STATIC_PCA_CUTOFF]
    step = max(1, len(pca_tr) // 36)
    pca_pts = run_gpu_workers_failfast(_pca_worker, [(r, n_gpus, paths, sym_tr, pca_tr[::step][:36]) for r in range(n_gpus)], tag="g41_pca")
    gc2 = sum(torch.load(p, map_location="cpu", weights_only=False)["gc2"] for p in pca_pts)
    gmn = sum(torch.load(p, map_location="cpu", weights_only=False)["gmn"] for p in pca_pts)
    for p in pca_pts:
        Path(p).unlink(missing_ok=True)
    _, vc2 = np.linalg.eigh(gc2)
    _, vmn = np.linalg.eigh(gmn)
    u_c2 = vc2[:, -K_PCA_C2:][:, ::-1].astype(np.float32).copy()
    u_mn = vmn[:, -K_PCA_MINI:][:, ::-1].astype(np.float32).copy()
    del gc2, gmn

    meta_pts = run_gpu_workers_failfast(
        _extract_sop_worker,
        [(r, n_gpus, paths, u_c2, u_mn, sym_tr, tr_batches, sym_val, val_batches, sym_oos, oos_batches) for r in range(n_gpus)],
        tag="g41_ext",
    )
    metas = [torch.load(p, map_location="cpu", weights_only=False) for p in meta_pts]
    for p in meta_pts:
        Path(p).unlink(missing_ok=True)
    del sym_tr, tr_batches, sym_val, val_batches, sym_oos, oos_batches
    gc.collect()

    # Load and sum compact symmetric Gram buckets across GPU workers once (keeping tr+oos vs val separate)
    bkt_cache: dict[str, dict[str, Any]] = {}
    all_bnames = sorted({bn for m in metas for bn in m["bkt_files"]})
    for bn in all_bnames:
        files_b = [m["bkt_files"][bn] for m in metas if bn in m["bkt_files"]]
        tr_fb = [f for f in files_b if "G_tr" in f]
        va_fb = [f for f in files_b if "G_val" in f]
        g_tr_sum = sum(np.load(f["G_tr"]).astype(np.float64) for f in tr_fb).astype(np.float32) if tr_fb else None
        g_va_sum = sum(np.load(f["G_val"]).astype(np.float64) for f in va_fb).astype(np.float32) if va_fb else None
        r_tr_sum = {t: sum(np.load(f[f"R_tr_{t}"]).astype(np.float64) for f in tr_fb) for t in TARGETS_SOP} if tr_fb else {}
        r_va_sum = {t: sum(np.load(f[f"R_val_{t}"]).astype(np.float64) for f in va_fb) for t in TARGETS_SOP} if va_fb else {}
        for f in files_b:
            for key in list(f.values()):
                Path(key).unlink(missing_ok=True)
        bkt_cache[bn] = {
            "G_tr": g_tr_sum,
            "G_val": g_va_sum,
            **{f"R_tr_{t}": r_tr_sum[t] for t in r_tr_sum},
            **{f"R_val_{t}": r_va_sum[t] for t in r_va_sum},
        }
    gc.collect()

    eval_recs_by_src = {}
    for m in metas:
        for rec in m["val_era_eval_recs"]:
            eval_recs_by_src.setdefault(rec["src"], []).append(rec)

    def _load_slice(recs: list[dict], d_lo: str, d_hi: str):
        sub_r = sorted([r for r in recs if d_lo <= r["date"] <= d_hi], key=lambda r: r["date"])
        if not sub_r:
            return None
        x = np.concatenate([np.load(r["x_path"]).astype(np.float32) for r in sub_r], axis=0)
        d = np.concatenate([np.full(len(r["cvar_raw"]), r["date"]) for r in sub_r])
        ev_map = {t: np.concatenate([r[f"{t}_raw"] for r in sub_r]) for t in TARGETS_SOP}
        ev_map["r10"] = np.concatenate([r["r10_raw"] for r in sub_r])
        return x, d, ev_map

    def _pick_eval_slice(d_lo: str, d_hi: str):
        res = _load_slice(eval_recs_by_src.get("val", []), d_lo, d_hi)
        if res is not None:
            return res
        res = _load_slice(eval_recs_by_src.get("tr", []), d_lo, d_hi)
        if res is not None:
            return res
        raise RuntimeError(f"Empty eval slice for {d_lo}..{d_hi}")

    # Part A: 4-Era Purged Walk-Forward
    part_a_results = {}
    val_hold_recs = eval_recs_by_src.get("val", [])
    tr_eval_recs = eval_recs_by_src.get("tr", [])

    def _buckets_up_to(max_d: str) -> list[str]:
        return [n for n, _s, e in GRAM_BUCKETS if e <= max_d]

    static_train_bkts = _buckets_up_to("2025-04-20")
    static_val_bkts = _buckets_up_to(STATIC_PCA_CUTOFF)
    x_sv, d_sv, ev_sv = _pick_eval_slice("2025-04-21", STATIC_PCA_CUTOFF)
    g_st_tr, r_st_tr = _combine_buckets(bkt_cache, static_train_bkts, STATIC_PCA_CUTOFF, "inf", include_val=False)
    g_st_all, r_st_all = _combine_buckets(bkt_cache, static_val_bkts, STATIC_PCA_CUTOFF, "inf", include_val=True)
    static_heads = {}
    for t in TARGETS_SOP:
        best_a, best_ic = None, -1e9
        for a in ALPHAS_SOP:
            w = solve_ridge_subblock(g_st_tr, r_st_tr[t], SL_MINIC2, a)
            ic = daily_spearman_ic(d_sv, x_sv @ w, ev_sv[t])
            if ic > best_ic:
                best_ic, best_a = ic, a
        static_heads[t] = solve_ridge_subblock(g_st_all, r_st_all[t], SL_MINIC2, best_a).astype(np.float32)
    del x_sv, d_sv, ev_sv, g_st_tr, r_st_tr, g_st_all, r_st_all

    for era_name, t_start, t_end, purge_end, iv_cutoff in ERAS_PARTA:
        iv_start = (datetime.strptime(iv_cutoff, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
        x_te, d_te, ev_te = _pick_eval_slice(t_start, t_end)
        x_iv, d_iv, ev_iv = _pick_eval_slice(iv_start, purge_end)
        tr_iv_bkts = _buckets_up_to(iv_cutoff)
        all_er_bkts = _buckets_up_to(purge_end)
        era_out = {"test_range": [t_start, t_end], "purge_end": purge_end, "n_test_dates": int(len(set(d_te))), "n_test_rows": int(len(d_te)), "models": {}}

        for t in TARGETS_SOP:
            ic_st = daily_spearman_ic(d_te, x_te @ static_heads[t], ev_te["r10"])
            era_out["models"][f"STATIC_0610_{t}"] = {"ic_r10": float(ic_st), "hl": "static"}

        for hl in HALF_LIVES:
            g_itr, r_itr = _combine_buckets(bkt_cache, tr_iv_bkts, purge_end, hl, include_val=False)
            g_all, r_all = _combine_buckets(bkt_cache, all_er_bkts, purge_end, hl, include_val=True)
            for t in TARGETS_SOP:
                best_a, best_vic = None, -1e9
                for a in ALPHAS_SOP:
                    w = solve_ridge_subblock(g_itr, r_itr[t], SL_MINIC2, a)
                    ic_v = daily_spearman_ic(d_iv, x_iv @ w, ev_iv[t])
                    if ic_v > best_vic:
                        best_vic, best_a = ic_v, a
                w_er = solve_ridge_subblock(g_all, r_all[t], SL_MINIC2, best_a).astype(np.float32)
                ic_te = daily_spearman_ic(d_te, x_te @ w_er, ev_te["r10"])
                era_out["models"][f"RECAL_HL_{hl}_{t}"] = {"ic_r10": float(ic_te), "alpha": float(best_a), "hl": hl}
            del g_itr, r_itr, g_all, r_all
        part_a_results[era_name] = era_out
        phase("g41_partA_era_done", era=era_name)

    # Part B: Clean Seg B (2026-09-15 .. 2026-10-23) FROZEN_0702 vs RECAL_0826 (HL in {inf, 180, 90})
    bkts_0430 = _buckets_up_to("2026-04-30")
    bkts_0702 = _buckets_up_to("2026-07-02")
    bkts_0826 = _buckets_up_to("2026-08-26")

    x_vs07, d_vs07, ev_vs07 = _pick_eval_slice(VAL_SEL_START, VAL_SEL_END)
    x_vs08, d_vs08, ev_vs08 = _load_slice(eval_recs_by_src["oos_recal"], OOS_START, SEGB_RECAL_END)

    partb_ridge_heads = {}
    partb_tr_heads = {}
    for arm_tag, pre_bkts, ref_bkts, ref_d, inc_val_pre, xv, dv, evv, hls in [
        ("FROZEN_0702", bkts_0430, bkts_0702, VAL_SEL_END, False, x_vs07, d_vs07, ev_vs07, ("inf",)),
        ("RECAL_0826", bkts_0702, bkts_0826, SEGB_RECAL_END, True, x_vs08, d_vs08, ev_vs08, ("inf", "180", "90")),
    ]:
        for hl in hls:
            g_pre, r_pre = _combine_buckets(bkt_cache, pre_bkts, ref_d, hl, include_val=inc_val_pre)
            g_ref, r_ref = _combine_buckets(bkt_cache, ref_bkts, ref_d, hl, include_val=True)
            for t in TARGETS_SOP:
                best_a, best_v = None, -1e9
                for a in ALPHAS_SOP:
                    w = solve_ridge_subblock(g_pre, r_pre[t], SL_MINIC2, a)
                    ic = daily_spearman_ic(dv, xv @ w, evv[t])
                    if ic > best_v:
                        best_v, best_a = ic, a
                key = f"{arm_tag}_hl{hl}_{t}" if arm_tag == "RECAL_0826" else f"{arm_tag}_{t}"
                partb_tr_heads[key] = solve_ridge_subblock(g_pre, r_pre[t], SL_MINIC2, best_a).astype(np.float32)
                partb_ridge_heads[key] = solve_ridge_subblock(g_ref, r_ref[t], SL_MINIC2, best_a).astype(np.float32)
            del g_pre, r_pre, g_ref, r_ref

    bkt_cache.clear()
    for r in val_hold_recs + tr_eval_recs + eval_recs_by_src["oos_recal"]:
        Path(r["x_path"]).unlink(missing_ok=True)
    del x_vs07, x_vs08
    gc.collect()

    # Build compact [116d = 6 anchors + 96 PCA + 14 CTX] training matrix for Part B MLP & LGBM
    all_pb_days = sorted([rec for m in metas for rec in m["partb_days"]], key=lambda r: r["date"])
    segb_recs = sorted([rec for m in metas for rec in m["segb_recs"]], key=lambda r: r["date"])

    # Compute deterministic in-sample / causal anchor projection via w_tr or w_ref
    # Note: for FROZEN_0702 (train<=04-30, val 05-18..07-02) we use exact frozen VAL_SEL heads for anchors in MLP/LGBM,
    # and for RECAL_0826 we use FROZEN_0702 anchors (fitted <= 07-02) + recalibrated <= 08-26 MLP/LGBM features!
    # Wait: using identical 6 FROZEN_0702 Ridge anchors as inputs + recalibrated PCA/CTX? Even cleaner: use OOF/pre-val Ridge anchors per date!
    # Actually using FROZEN_0702 pre-04-30 anchors on all dates <=07-02 and FROZEN_0702 full anchors on 07-17..10-23 guarantees zero in-sample shrinkage distortion!
    for rec in all_pb_days:
        z_all = np.concatenate([rec["zc2"].astype(np.float32), rec["zmn"].astype(np.float32), rec["ctx"]], axis=1).astype(np.float32)
        rec["feat"] = z_all
    val_sel_pb = [d for d in all_pb_days if d["src"] == "val" and VAL_SEL_START <= d["date"] <= VAL_SEL_END]
    in_dim_pb = 96 + CTX_DIM

    data_pt, val_pt = str(TMP_DIR / "pb_all.pt"), str(TMP_DIR / "pb_val.pt")
    torch.save(all_pb_days, data_pt)
    torch.save(val_sel_pb, val_pt)

    mlp_jobs = [
        ("frozen_0702_mlp", TRAIN_FIT_END, "inf", "feat", in_dim_pb, 0),
        ("recal_0826_hlinf_mlp", SEGB_RECAL_END, "inf", "feat", in_dim_pb, 0),
        ("recal_0826_hl180_mlp", SEGB_RECAL_END, "180", "feat", in_dim_pb, 0),
        ("recal_0826_hl90_mlp", SEGB_RECAL_END, "90", "feat", in_dim_pb, 0),
    ]
    g0_jobs = [(0, mlp_jobs[:2], data_pt, val_pt)]
    g1_jobs = [(1 % n_gpus, mlp_jobs[2:], data_pt, val_pt)]
    mlp_res = {}
    for d_out in run_gpu_workers_failfast(_train_mlp_worker, g0_jobs + g1_jobs if n_gpus >= 2 else [(0, mlp_jobs, data_pt, val_pt)], tag="g41_mlp"):
        mlp_res.update(d_out)
    Path(data_pt).unlink(missing_ok=True)
    Path(val_pt).unlink(missing_ok=True)

    # Train 4 isolated LightGBM models (FROZEN_0702 vs RECAL_0826 x {inf, 180, 90} sample weights)
    from wave4_common import run_in_isolated_process

    lgbm_paths = {}
    tr_f0 = [d for d in all_pb_days if d["src"] == "tr" and d["date"] <= TRAIN_FIT_END]
    x_tr_f0 = np.concatenate([d["feat"] for d in tr_f0], axis=0)
    y_tr_f0 = np.concatenate([d["y_nowhipsaw"] for d in tr_f0], axis=0)
    x_va_f0 = np.concatenate([d["feat"] for d in val_sel_pb], axis=0)
    d_va_f0 = np.concatenate([np.full(len(d["cvar_raw"]), d["date"]) for d in val_sel_pb])
    r_va_f0 = np.concatenate([d["cvar_raw"] for d in val_sel_pb])
    y_va_f0 = np.concatenate([d["y_nowhipsaw"] for d in val_sel_pb], axis=0)
    lgbm_paths["frozen_0702_lgbm"] = str(OUTPUT / "g41_frozen_0702_lgbm.txt")
    fit_lgbm_regressor_isolated(x_tr_f0, y_tr_f0, x_va_f0, y_va_f0, d_va_f0, r_va_f0, lgbm_paths["frozen_0702_lgbm"], seed=20261141)

    rec_fit = [d for d in all_pb_days if d["date"] < "2026-08-05"]
    rec_val = [d for d in all_pb_days if "2026-08-05" <= d["date"] <= SEGB_RECAL_END]
    x_tr_rec = np.concatenate([d["feat"] for d in rec_fit], axis=0)
    y_tr_rec = np.concatenate([d["y_nowhipsaw"] for d in rec_fit], axis=0)
    x_va_rec = np.concatenate([d["feat"] for d in rec_val], axis=0)
    d_va_rec = np.concatenate([np.full(len(d["cvar_raw"]), d["date"]) for d in rec_val])
    r_va_rec = np.concatenate([d["cvar_raw"] for d in rec_val])
    y_va_rec = np.concatenate([d["y_nowhipsaw"] for d in rec_val], axis=0)
    for hl in ("inf", "180", "90"):
        sw = np.concatenate([np.full(len(d["feat"]), exp_hl_weight(d["date"], SEGB_RECAL_END, hl)) for d in rec_fit]).astype(np.float32)
        p_lg = str(OUTPUT / f"g41_recal_0826_hl{hl}_lgbm.txt")
        lgbm_paths[f"recal_0826_hl{hl}_lgbm"] = p_lg
        run_in_isolated_process(fit_weighted_lgbm_top, x_tr_rec, y_tr_rec, sw, x_va_rec, y_va_rec, d_va_rec, r_va_rec, p_lg, 20261142)

    del all_pb_days, rec_fit, rec_val, x_tr_f0, x_tr_rec
    gc.collect()

    # Score clean Seg B (2026-09-15 .. 2026-10-23, 25 dates)
    import lightgbm as lgb
    boosters = {k: lgb.Booster(model_file=p) for k, p in lgbm_paths.items()}
    mlp_loaded = {}
    for mname, spec in mlp_res.items():
        mods = []
        for sd in spec["states"]:
            mod = G41DualTailMLP(spec["in_dim"], spec["n_anc"]).to("cpu")
            mod.load_state_dict(sd)
            mod.eval()
            mods.append(mod)
        mlp_loaded[mname] = mods

    segb_frames = []
    with torch.inference_mode():
        for rec in segb_recs:
            xs = np.load(rec["x_path"]).astype(np.float32)
            Path(rec["x_path"]).unlink(missing_ok=True)
            df_d = pd.DataFrame({"identity": rec["identities"], "symbol": rec["symbols"], "asof_date": rec["date"]})
            for hk, w in partb_ridge_heads.items():
                df_d[f"p_g41_{hk.lower()}"] = standardize_1d(xs @ w).astype(np.float32)
            xf = np.concatenate([rec["zc2"], rec["zmn"], rec["ctx"]], axis=1).astype(np.float32)
            xt = torch.from_numpy(xf)
            for mk, mods in mlp_loaded.items():
                mc = np.mean([m(xt)[0].numpy() for m in mods], axis=0)
                mf = np.mean([m(xt)[1].numpy() for m in mods], axis=0)
                df_d[f"p_g41_{mk}_cvar"] = standardize_1d(mc).astype(np.float32)
                df_d[f"p_g41_{mk}_fwd"] = standardize_1d(mf).astype(np.float32)
            for lk, bst in boosters.items():
                df_d[f"p_g41_{lk}"] = standardize_1d(bst.predict(xf, num_threads=1)).astype(np.float32)
            segb_frames.append(df_d)

    segb_df = pd.concat(segb_frames, ignore_index=True).sort_values(["asof_date", "symbol"])
    assert segb_df["asof_date"].min() >= SEGB_START and segb_df["asof_date"].max() <= OOS_END
    segb_df.to_csv(OUTPUT / "segb_g41_scores.csv.gz", index=False, compression="gzip")

    summary = {
        "part_a_walkforward": part_a_results,
        "segb_rows": int(len(segb_df)),
        "segb_dates": int(segb_df["asof_date"].nunique()),
        "segb_cols": [c for c in segb_df.columns if c.startswith("p_")],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT / "g41_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    for key in ("mini", "tok2k", "tok_base"):
        shutil.rmtree(paths[key], ignore_errors=True)
    phase("g41_finished", segb_rows=len(segb_df), elapsed_sec=summary["elapsed_sec"])


if __name__ == "__main__":
    main()

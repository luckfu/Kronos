"""G43: V2.1 Zero-Chronos Dual-Core (Frozen C2 + 4.1M Mini + 36d Raw OHLCVA Microstructure).

Strictly leak-free & physically free of Base (102M), PT-Small (24.7M), and Chronos:
- Train <= 2026-04-30 (stride=2), hyperparams/early-stop strictly on VAL_SEL (2026-05-18 .. 2026-07-02),
  Ridge heads refit <= 2026-07-02, OOS strictly 2026-07-17 .. 2026-10-23 (335,312 rows).
- Extractor: LightStudentCompactExtractor (C2 L=20,45,90 + Mini L=30,45; 7,188d)
  + extract_36d_microstructure (36d causal OHLCVA microstructure/geometry)
  + compute_quad_context_14d (14d liquidity & regime context).
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from g1_kaggle_entry import build_oos_batches, find_dataset_file
from g1_multiscale_extract_and_fit import (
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
from g42_hetero_chronos_micro_entry import MICRO_DIM, extract_36d_microstructure
from short_probe_common import detect_gpu_count, find_c2_weights, run_gpu_workers_failfast
from wave4_common import (
    CTX_DIM,
    compute_quad_context_14d,
    compute_wave4_date_weights,
    extract_10d_path_targets,
    fit_lgbm_regressor_isolated,
)

OUTPUT = Path(os.environ.get("G43_OUTPUT", "/kaggle/working/g43_out"))
INPUT = Path(os.environ.get("G43_INPUT", "/kaggle/input"))
TMP_DIR = Path("/tmp/_tmp_g43")

TRAIN_START_G43 = "2021-01-01"
TRAIN_STRIDE_G43 = 2
STATIC_PCA_CUTOFF = "2026-04-30"
ALPHAS_MICRO = (3e3, 1e4, 3e4, 1e5, 3e5, 1e6)

ANCHOR_KEYS = [
    "mc2_cvar",
    "mc2_nowhipsaw",
    "mc2_fwd5_10",
    "mc2_liqcvar",
    "mc2_crashentry",
    "micro_cvar",
    "micro_fwd5_10",
]
N_ANC = len(ANCHOR_KEYS)  # 7
IN_DIM = N_ANC + K_PCA_C2 + K_PCA_MINI + MICRO_DIM + CTX_DIM  # 7 + 64 + 32 + 36 + 14 = 153


class V21DualTailMLP(nn.Module):
    """Regime-modulated Dual-Core + 36d Microstructure 3-head MLP."""

    def __init__(self, in_dim: int = IN_DIM, n_anc: int = N_ANC, hidden: int = 128, dropout: float = 0.45):
        super().__init__()
        self.n_anc = n_anc
        self.gate_cvar = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, n_anc))
        self.gate_fwd = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, n_anc))
        self.gate_fl = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, n_anc))
        self.in_norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.film = nn.Linear(4, hidden * 2)
        self.fc2 = nn.Linear(hidden, hidden // 2)
        self.head_cvar = nn.Linear(hidden // 2, 1)
        self.head_fwd = nn.Linear(hidden // 2, 1)
        self.head_fl = nn.Linear(hidden // 2, 1)
        self.res_cvar = nn.Parameter(torch.tensor(0.0))
        self.res_fwd = nn.Parameter(torch.tensor(0.0))
        self.res_fl = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mkt = x[:, -4:]
        anc = x[:, : self.n_anc]
        base_cvar = (anc * F.softmax(self.gate_cvar(mkt), dim=1)).sum(dim=1)
        base_fwd = (anc * F.softmax(self.gate_fwd(mkt), dim=1)).sum(dim=1)
        base_fl = (anc * F.softmax(self.gate_fl(mkt), dim=1)).sum(dim=1)
        h = F.silu(self.fc1(self.drop(self.in_norm(x))))
        g, b = self.film(mkt).chunk(2, dim=1)
        h = h * (1.0 + 0.25 * torch.tanh(g)) + 0.25 * b
        d = self.drop(F.silu(self.fc2(self.drop(h))))
        mu_cvar = base_cvar + torch.tanh(self.res_cvar) * self.head_cvar(d).squeeze(-1)
        mu_fwd = base_fwd + torch.tanh(self.res_fwd) * self.head_fwd(d).squeeze(-1)
        fl_tail = base_fl + torch.tanh(self.res_fl) * self.head_fl(d).squeeze(-1)
        return mu_cvar, mu_fwd, fl_tail


class V21CrossStockTailNet(nn.Module):
    """Induced set-attention network jointly combining Dual-Core + Micro36."""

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
    rank, n_gpus, paths, u_c2, u_mn, sym_tr, tr_batches, sym_val, val_batches = args
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    device, stu = _load_student_only(rank, paths)
    try:
        uc2_t = torch.as_tensor(u_c2, device=device, dtype=torch.float32)
        umn_t = torch.as_tensor(u_mn, device=device, dtype=torch.float32)
        targets = ("cvar", "nowhipsaw", "fwd5_10")
        schemes = ("regime", "crashentry", "liqcvar")

        g_tr = {s: torch.zeros((STUDENT_DIM, STUDENT_DIM), dtype=torch.float64, device=device) for s in schemes}
        r_tr = {s: {t: torch.zeros(STUDENT_DIM, dtype=torch.float64, device=device) for t in targets} for s in schemes}
        gm_tr = np.zeros((MICRO_DIM, MICRO_DIM), dtype=np.float64)
        rm_tr = {t: np.zeros(MICRO_DIM, dtype=np.float64) for t in targets}

        tr_recs, n_rows = [], 0
        my_tr = [b for i, b in enumerate(tr_batches) if i % n_gpus == rank]
        for bi, b in enumerate(my_tr):
            d_str, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            path_d = extract_10d_path_targets(sym_tr, s_idx, t_idx)
            tgt = build_g39_targets(path_d)
            ctx_np, st = compute_quad_context_14d(sym_tr, s_idx, t_idx, pct_np)
            mic_np = extract_36d_microstructure(sym_tr, s_idx, t_idx, ctx_np)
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

            mic64 = mic_np.astype(np.float64)
            gm_tr += w_map["regime"] * (mic64.T @ mic64)
            for t in targets:
                rm_tr[t] += w_map["regime"] * (mic64.T @ tgt[t].astype(np.float64))

            zc2 = zscore_cross_section_torch(xs32[:, SL_C2] @ uc2_t, clip_val=5.0).half().cpu().numpy()
            zmn = zscore_cross_section_torch(xs32[:, SL_MINI] @ umn_t, clip_val=5.0).half().cpu().numpy()
            tr_recs.append({
                "date": str(d_str),
                "zc2": zc2,
                "zmn": zmn,
                "mic": mic_np.astype(np.float16),
                "ctx": ctx_np,
                "y_cvar": tgt["cvar"].astype(np.float32),
                "y_fwd": tgt["fwd5_10"].astype(np.float32),
                "y_floor": tgt["floor10"].astype(np.float32),
                "w_crash": w_map["crashentry"],
            })
            n_rows += int(len(s_idx))
            if (bi + 1) % 80 == 0 or bi + 1 == len(my_tr):
                phase("g43_tr_ext", rank=rank, done=bi + 1, total=len(my_tr), rows=n_rows)

        p_gtr = {s: str(TMP_DIR / f"gtr_{s}_r{rank}.npy") for s in schemes}
        p_rtr = {s: {t: str(TMP_DIR / f"rtr_{s}_{t}_r{rank}.npy") for t in targets} for s in schemes}
        for s in schemes:
            np.save(p_gtr[s], g_tr[s].cpu().numpy())
            for t in targets:
                np.save(p_rtr[s][t], r_tr[s][t].cpu().numpy())

        g_va = {s: torch.zeros((STUDENT_DIM, STUDENT_DIM), dtype=torch.float64, device=device) for s in schemes}
        r_va = {s: {t: torch.zeros(STUDENT_DIM, dtype=torch.float64, device=device) for t in targets} for s in schemes}
        gm_va = np.zeros((MICRO_DIM, MICRO_DIM), dtype=np.float64)
        rm_va = {t: np.zeros(MICRO_DIM, dtype=np.float64) for t in targets}
        val_recs = []
        for b in [b for i, b in enumerate(val_batches) if i % n_gpus == rank]:
            d_str, s_idx, t_idx, sec_np, pct_np, _, _, _ = b
            path_d = extract_10d_path_targets(sym_val, s_idx, t_idx)
            tgt = build_g39_targets(path_d)
            ctx_np, st = compute_quad_context_14d(sym_val, s_idx, t_idx, pct_np)
            mic_np = extract_36d_microstructure(sym_val, s_idx, t_idx, ctx_np)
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

            mic64 = mic_np.astype(np.float64)
            gm_va += w_map["regime"] * (mic64.T @ mic64)
            for t in targets:
                rm_va[t] += w_map["regime"] * (mic64.T @ tgt[t].astype(np.float64))

            if VAL_SEL_START <= str(d_str) <= VAL_SEL_END:
                xp = str(TMP_DIR / f"vsel_{d_str}_r{rank}.npy")
                np.save(xp, xs32.half().cpu().numpy())
                zc2 = zscore_cross_section_torch(xs32[:, SL_C2] @ uc2_t, clip_val=5.0).half().cpu().numpy()
                zmn = zscore_cross_section_torch(xs32[:, SL_MINI] @ umn_t, clip_val=5.0).half().cpu().numpy()
                val_recs.append({
                    "date": str(d_str), "xp": xp, "zc2": zc2, "zmn": zmn, "mic": mic_np.astype(np.float16),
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
            "gm_tr": gm_tr, "rm_tr": rm_tr, "gm_va": gm_va, "rm_va": rm_va,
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
        for bi, b in enumerate([b for i, b in enumerate(tr_batches) if i % n_gpus == rank]):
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
            m = (V21DualTailMLP() if kind == "dual" else V21CrossStockTailNet()).to(device)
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
                    if kind == "dual":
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
                        if kind == "dual":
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
    rank, n_gpus, paths, u_c2, u_mn, stu_heads, micro_heads, nn_specs, lgbm_paths, sym_oos, oos_batches = args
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
                m = (V21DualTailMLP() if spec["kind"] == "dual" else V21CrossStockTailNet()).to(device)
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
            mic_np = extract_36d_microstructure(sym_oos, s_idx, t_idx, ctx_np)
            xs = _fwd_ext(stu, sym_oos, s_idx, t_idx, sec_b, pct_b)

            raw_s = {}
            for k, (sl, wt) in ht.items():
                v = xs[:, sl] @ wt
                raw_s[k] = ((v - v.mean()) / v.std(unbiased=False).clamp_min(1e-6)).cpu().numpy().astype(np.float32)
            for k, w_np in micro_heads.items():
                raw_s[k] = standardize_1d(mic_np @ w_np).astype(np.float32)

            zc2 = zscore_cross_section_torch(xs[:, SL_C2] @ uc2_t, clip_val=5.0).cpu().numpy().astype(np.float32)
            zmn = zscore_cross_section_torch(xs[:, SL_MINI] @ umn_t, clip_val=5.0).cpu().numpy().astype(np.float32)
            x_in = np.concatenate([np.column_stack([raw_s[k] for k in ANCHOR_KEYS]), zc2, zmn, mic_np, ctx_np], axis=1).astype(np.float32)
            xt = torch.as_tensor(x_in, device=device, dtype=torch.float32)

            df_d = pd.DataFrame({
                "identity": [r[4] for r in recs],
                "symbol": [r[5] for r in recs],
                "asof_date": d_str,
                "p_g43_mc2_ridge_cvar": raw_s["mc2_cvar"],
                "p_g43_mc2_ridge_fwd5_10": raw_s["mc2_fwd5_10"],
                "p_g43_micro36_ridge_cvar": raw_s["micro_cvar"],
                "p_g43_micro36_ridge_fwd5_10": raw_s["micro_fwd5_10"],
            })
            for _name, (kind, mods) in nn_loaded.items():
                if kind == "dual":
                    mc = standardize_1d(np.mean([m(xt)[0].cpu().numpy() for m in mods], axis=0))
                    mf = standardize_1d(np.mean([m(xt)[1].cpu().numpy() for m in mods], axis=0))
                    mfl = standardize_1d(np.mean([m(xt)[2].cpu().numpy() for m in mods], axis=0))
                    df_d["p_g43_dual_cvar_shield"] = standardize_1d(mc + 0.35 * mfl).astype(np.float32)
                    df_d["p_g43_dual_cont_shield"] = standardize_1d(0.55 * mc + 0.45 * mf + 0.25 * mfl).astype(np.float32)
                else:
                    df_d["p_g43_xstock_tail"] = standardize_1d(np.mean([m(xt).cpu().numpy() for m in mods], axis=0)).astype(np.float32)
            df_d["p_g43_lgbm_cvar"] = standardize_1d(boosters["cvar"].predict(x_in, num_threads=1)).astype(np.float32)
            df_d["p_g43_lgbm_fwd5_10"] = standardize_1d(boosters["fwd"].predict(x_in, num_threads=1)).astype(np.float32)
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
    phase("g43_started", gpus=n_gpus, zero_chronos=True, zero_base_pts=True)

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
    sym_tr, tr_batches = build_g2_date_batches(train_pkl, lookup, TRAIN_START_G43, TRAIN_FIT_END, min_cross_section=200)
    tr_batches = tr_batches[::TRAIN_STRIDE_G43]
    sym_val, val_batches = build_g2_date_batches(val_pkl, lookup, "2025-07-01", VAL_SEL_END, min_cross_section=100)

    pca_tr = [b for b in tr_batches if b[0] <= STATIC_PCA_CUTOFF]
    step = max(1, len(pca_tr) // 36)
    pca_pts = run_gpu_workers_failfast(_pca_worker, [(r, n_gpus, paths, sym_tr, pca_tr[::step][:36]) for r in range(n_gpus)], tag="g43_pca")
    gc2 = sum(torch.load(p, map_location="cpu", weights_only=False)["gc2"] for p in pca_pts)
    gmn = sum(torch.load(p, map_location="cpu", weights_only=False)["gmn"] for p in pca_pts)
    for p in pca_pts:
        Path(p).unlink(missing_ok=True)
    def _evec(mat, k):
        _, v = np.linalg.eigh(mat)
        return v[:, -k:][:, ::-1].astype(np.float32).copy()
    u_c2, u_mn = _evec(gc2, K_PCA_C2), _evec(gmn, K_PCA_MINI)
    del gc2, gmn

    meta_pts = run_gpu_workers_failfast(_extract_worker, [(r, n_gpus, paths, u_c2, u_mn, sym_tr, tr_batches, sym_val, val_batches) for r in range(n_gpus)], tag="g43_ext")
    metas = sorted([torch.load(p, map_location="cpu", weights_only=False) for p in meta_pts], key=lambda d: d["rank"])
    for p in meta_pts:
        Path(p).unlink(missing_ok=True)
    del sym_val, val_batches
    gc.collect()

    n_tr_rows = sum(d["n_rows"] for d in metas)
    tr_recs = sorted([r for d in metas for r in d["tr_recs"]], key=lambda r: r["date"])
    vs_recs = sorted([r for d in metas for r in d["val_sel_recs"]], key=lambda r: r["date"])

    xs_sel = np.concatenate([np.load(r["xp"]).astype(np.float32) for r in vs_recs], axis=0)
    mic_sel = np.concatenate([r["mic"].astype(np.float32) for r in vs_recs], axis=0)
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

    # Solve 36d microstructure linear Ridge anchors
    gm_tr_l = [d["gm_tr"] for d in metas]
    gm_all = sum(gm_tr_l) + sum(d["gm_va"] for d in metas)
    gm_tr_s = sum(gm_tr_l)
    micro_full, micro_tr, micro_opp = {}, {}, [{} for _ in range(n_gpus)]
    sl_mic = slice(0, MICRO_DIM)
    for m_name, tkey in [("micro_cvar", "cvar"), ("micro_fwd5_10", "fwd5_10")]:
        rm_tr_l = [d["rm_tr"][tkey] for d in metas]
        rm_tr_s = sum(rm_tr_l)
        rm_all = rm_tr_s + sum(d["rm_va"][tkey] for d in metas)
        best_a, best_ic = None, -1e9
        for a in ALPHAS_MICRO:
            w = np.linalg.solve(gm_tr_s + a * np.eye(MICRO_DIM), rm_tr_s)
            ic = daily_spearman_ic(d_sel, mic_sel @ w, sel_eval[tkey])
            if ic > best_ic:
                best_ic, best_a = ic, a
        assert best_a is not None
        micro_tr[m_name] = np.linalg.solve(gm_tr_s + best_a * np.eye(MICRO_DIM), rm_tr_s).astype(np.float32)
        micro_full[m_name] = np.linalg.solve(gm_all + best_a * np.eye(MICRO_DIM), rm_all).astype(np.float32)
        for r in range(n_gpus):
            opp = (r + 1) % n_gpus if n_gpus > 1 else 0
            a_o = best_a * (0.5 if n_gpus > 1 else 1.0)
            micro_opp[r][m_name] = np.linalg.solve(gm_tr_l[opp] + a_o * np.eye(MICRO_DIM), rm_tr_l[opp]).astype(np.float32)
        selection[f"mic_{m_name}"] = {"alpha": float(best_a), "val_ic": float(best_ic)}
    del metas, mic_sel
    gc.collect()

    oof_pts = run_gpu_workers_failfast(_project_oof_worker, [(r, n_gpus, paths, stu_opp_heads[r], sym_tr, tr_batches) for r in range(n_gpus)], tag="g43_oof")
    oof_map = {}
    for p in oof_pts:
        oof_map.update(torch.load(p, map_location="cpu", weights_only=False))
        Path(p).unlink(missing_ok=True)
    del sym_tr, tr_batches
    gc.collect()

    train_days = []
    for i, rec in enumerate(tr_recs):
        fold = (0 if i % 2 == 0 else 1) if n_gpus >= 2 else 0
        om = oof_map[rec["date"]]
        mic32 = rec["mic"].astype(np.float32)
        m_anc = {k: standardize_1d(mic32 @ micro_opp[fold][k]).astype(np.float32) for k in ("micro_cvar", "micro_fwd5_10")}
        anc = np.column_stack([om[k] if k in om else m_anc[k] for k in ANCHOR_KEYS]).astype(np.float32)
        xin = np.concatenate([anc, rec["zc2"].astype(np.float32), rec["zmn"].astype(np.float32), mic32, rec["ctx"]], axis=1).astype(np.float32)
        train_days.append((xin, rec["y_cvar"], rec["y_fwd"], rec["y_floor"], rec["w_crash"]))

    val_days = []
    for rec in vs_recs:
        xf = np.load(rec["xp"]).astype(np.float32)
        Path(rec["xp"]).unlink(missing_ok=True)
        mic32 = rec["mic"].astype(np.float32)
        s_anc = {k: standardize_1d(xf[:, sl] @ w).astype(np.float32) for k, (sl, w) in stu_tr_heads.items()}
        s_anc.update({k: standardize_1d(mic32 @ w).astype(np.float32) for k, w in micro_tr.items()})
        anc = np.column_stack([s_anc[k] for k in ANCHOR_KEYS]).astype(np.float32)
        xvn = np.concatenate([anc, rec["zc2"].astype(np.float32), rec["zmn"].astype(np.float32), mic32, rec["ctx"]], axis=1).astype(np.float32)
        val_days.append((rec["date"], xvn, rec["cvar_raw"], rec["fwd_raw"]))
    del xs_sel, d_sel, sel_eval

    train_pt, val_pt = str(TMP_DIR / "tr.pt"), str(TMP_DIR / "va.pt")
    torch.save(train_days, train_pt)
    torch.save(val_days, val_pt)

    nn_jobs = (
        [(0, [("g43_dual", "dual", 1.4e-3, 2e-2)], train_pt, val_pt), (1, [("g43_xstock", "xstock", 1.2e-3, 2e-2)], train_pt, val_pt)]
        if n_gpus >= 2
        else [(0, [("g43_dual", "dual", 1.4e-3, 2e-2), ("g43_xstock", "xstock", 1.2e-3, 2e-2)], train_pt, val_pt)]
    )
    nn_specs = {}
    for part in run_gpu_workers_failfast(_train_nn_worker, nn_jobs, tag="g43_nn"):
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

    lgbm_paths = {"cvar": str(OUTPUT / "g43_lgbm_cvar.txt"), "fwd": str(OUTPUT / "g43_lgbm_fwd5_10.txt")}
    selection["g43_lgbm_cvar"] = fit_lgbm_regressor_isolated(x_tr_lg, yc_tr_lg, x_va_lg, yc_va_z, d_va_lg, rc_va_lg, lgbm_paths["cvar"], seed=20261203)
    selection["g43_lgbm_fwd5_10"] = fit_lgbm_regressor_isolated(x_tr_lg, yf_tr_lg, x_va_lg, yf_va_z, d_va_lg, rf_va_lg, lgbm_paths["fwd"], seed=20261204)
    del train_days, val_days, x_tr_lg, x_va_lg
    gc.collect()

    np.savez(OUTPUT / "g43_heads.npz", u_c2=u_c2, u_mn=u_mn, **{k: v[1] for k, v in stu_full_heads.items()}, **micro_full)
    torch.save({"nn_specs": nn_specs, "anchor_keys": ANCHOR_KEYS}, OUTPUT / "g43_models.pt")

    sym_oos, oos_batches = build_oos_batches(oos_raw.parent, ev.SECTOR_MAP)
    oos_csvs = run_gpu_workers_failfast(_score_oos_worker, [(r, n_gpus, paths, u_c2, u_mn, stu_full_heads, micro_full, nn_specs, lgbm_paths, sym_oos, oos_batches) for r in range(n_gpus)], tag="g43_oos")
    oos_df = pd.concat([pd.read_csv(p) for p in oos_csvs], ignore_index=True).sort_values(["asof_date", "symbol"])
    for p in oos_csvs:
        Path(p).unlink(missing_ok=True)
    if len(oos_df) != 335312:
        raise RuntimeError(f"Expected 335312 OOS rows, got {len(oos_df)}")
    oos_df.to_csv(OUTPUT / "oos_g43_scores.csv.gz", index=False, compression="gzip")

    summary = {"zero_chronos": True, "zero_base_pts": True, "n_train_rows": n_tr_rows, "selection": selection, "elapsed_sec": round(time.time() - t0, 1)}
    (OUTPUT / "g43_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    for k in ("mini", "tok2k", "tok_base"):
        shutil.rmtree(paths[k], ignore_errors=True)
    phase("g43_finished", oos_rows=len(oos_df), elapsed_sec=summary["elapsed_sec"])


if __name__ == "__main__":
    main()

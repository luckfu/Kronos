"""G42: 100% Zero-Kronos Heterogeneous Orthogonality Reserve (Chronos-Bolt-Small + 36d Raw OHLCVA Microstructure).

Strictly leak-free:
- Train <= 2026-04-30 (stride=2), hyperparams/early-stop strictly on VAL_SEL (2026-05-18 .. 2026-07-02),
  linear Ridge heads refit <= 2026-07-02.
- Loads ZERO Kronos backbones and ZERO Kronos tokenizers.
- Combines non-Kronos TSFM `amazon/chronos-bolt-small` (zero-shot quantile forecasts + encoder patch embeddings)
  with 36d causal raw OHLCVA microstructure geometry + 14d cross-sectional context.
- Scores full 65-day OOS (2026-07-17 .. 2026-10-23, 335,312 rows); 2026-10-24+ untouched.
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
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
from g39_tailshield_fwd_light_distill_entry import build_g39_targets, tail_penalized_cosic_loss
from short_probe_common import detect_gpu_count, run_gpu_workers_failfast
from wave4_common import (
    CTX_DIM,
    compute_quad_context_14d,
    compute_wave4_date_weights,
    extract_10d_path_targets,
    fit_lgbm_regressor_isolated,
)

OUTPUT = Path(os.environ.get("G42_OUTPUT", "/kaggle/working/g42_out"))
INPUT = Path(os.environ.get("G42_INPUT", "/kaggle/input"))
TMP_DIR = Path("/tmp/_tmp_g42")

CHRONOS_MODEL_ID = "amazon/chronos-bolt-small"
D_CHRONOS_ENC = 512
CHRONOS_FEAT_DIM = D_CHRONOS_ENC * 2 + 10  # 1024 enc + 10 zero-shot quantile path stats = 1034
MICRO_DIM = 36
FEAT_DIM = CHRONOS_FEAT_DIM + MICRO_DIM    # 1070
SL_CHR = slice(0, CHRONOS_FEAT_DIM)
SL_MIC = slice(CHRONOS_FEAT_DIM, FEAT_DIM)
SL_ALL = slice(0, FEAT_DIM)

K_PCA_CHR = 64
ANCHOR_KEYS = [
    "chronos_cvar",
    "chronos_fwd5_10",
    "micro_cvar",
    "joint_cvar",
    "joint_nowhipsaw",
    "joint_fwd5_10",
]
N_ANC = len(ANCHOR_KEYS)  # 6
IN_DIM = N_ANC + K_PCA_CHR + MICRO_DIM + CTX_DIM  # 6 + 64 + 36 + 14 = 120

TRAIN_START_G42 = "2021-01-01"
TRAIN_STRIDE_G42 = 2
ALPHAS_G42 = (1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8, 1e9)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x0 = x - x.mean()
    y0 = y - y.mean()
    den = float(np.sqrt((x0 * x0).sum() * (y0 * y0).sum()))
    return float((x0 * y0).sum() / den) if den > 1e-12 else 0.0


def extract_36d_microstructure(sym_arr, s_idx: np.ndarray, t_idx: np.ndarray, ctx_np: np.ndarray) -> np.ndarray:
    """Strictly causal per-stock OHLCVA microstructure & geometry panel [N, 36] over L<=90."""
    n = len(s_idx)
    raw_f = np.zeros((n, MICRO_DIM), dtype=np.float64)
    eps = 1e-8
    for i in range(n):
        vals = sym_arr[int(s_idx[i])][0]
        ti = int(t_idx[i])
        w = np.nan_to_num(vals[ti - 90 : ti + 1].astype(np.float64), nan=1.0)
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

        f = []
        # 0..5: overnight vs intraday momentum split (5, 10, 20)
        for lb in (5, 10, 20):
            f.append(float(ovn[-lb:].sum()))
            f.append(float(itd[-lb:].sum()))
        # 6..11: candlestick rejection & closing position (5, 20)
        for lb in (5, 20):
            f.append(float(up_sh[-lb:].mean() - dn_sh[-lb:].mean()))
            f.append(float(body_ratio[-lb:].mean()))
            f.append(float(close_loc[-lb:].mean()))
        # 12..17: Amihud illiquidity & liquidity shocks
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
        # 18..23: volume-return concordance & intraday reversal pressure
        f.extend([
            _safe_corr(lret[-9:], dvol[-9:]),
            _safe_corr(lret[-20:], np.log1p(v[-20:])),
            _safe_corr(up_sh[-20:], np.log1p(v[-20:])),
            float(np.mean(itd[-10:] - ovn[-10:])),
            float(np.std(ovn[-20:]) / max(np.std(itd[-20:]), 1e-4)),
            float(np.mean(h[-10:] / lo[-10:] - 1.0)),
        ])

        # 24..30: upside vs downside semivariance + tail asymmetry (20, 45)
        for lb in (20, 45):
            lr = lret[-lb:]
            pos_sv = float(np.sqrt(np.mean(np.square(np.maximum(lr, 0.0)))))
            neg_sv = float(np.sqrt(np.mean(np.square(np.minimum(lr, 0.0)))))
            f.append(pos_sv - neg_sv)
            f.append(float(np.max(lr) + np.min(lr)))
            f.append(float(np.quantile(lr, 0.90) - abs(np.quantile(lr, 0.10))))
        # 30..35: path drawdown & trend efficiency (20, 45, 90)
        for lb in (20, 45, 90):
            cw = c[-lb:]
            pk = np.maximum.accumulate(cw)
            f.append(float(cw[-1] / max(pk[-1], eps) - 1.0))
            eff = abs(cw[-1] - cw[0]) / max(float(np.abs(np.diff(cw)).sum()), eps)
            f.append(float(eff))
        raw_f[i] = f[:MICRO_DIM]

    out = np.zeros_like(raw_f, dtype=np.float32)
    for col in range(MICRO_DIM):
        out[:, col] = np.clip(standardize_1d(rank_pct_centered(raw_f[:, col])), -5.0, 5.0).astype(np.float32)
    return out


class HeteroChronosExtractor:
    """Zero-Kronos non-parametric TSFM (Chronos-Bolt-Small) + 36d microstructure extractor."""

    def __init__(self, device: torch.device):
        from chronos import BaseChronosPipeline

        self.device = device
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        try:
            self.pipe = BaseChronosPipeline.from_pretrained(CHRONOS_MODEL_ID, device_map=str(device), dtype=dtype)
        except TypeError:
            self.pipe = BaseChronosPipeline.from_pretrained(CHRONOS_MODEL_ID, device_map=str(device), torch_dtype=dtype)
        self.pipe.model.eval()
        sig = inspect.signature(self.pipe.predict_quantiles).parameters
        self._pq_kw = "inputs" if "inputs" in sig else "context"
        self.d_model = None

    @torch.inference_mode()
    def extract_batch(self, sym_arr, s_idx: np.ndarray, t_idx: np.ndarray, ctx_np: np.ndarray, batch_size: int = 384) -> np.ndarray:
        n = len(s_idx)
        chr_feats = np.zeros((n, CHRONOS_FEAT_DIM), dtype=np.float32)
        for off in range(0, n, batch_size):
            sl = slice(off, min(off + batch_size, n))
            b_len = sl.stop - sl.start
            c90 = np.empty((b_len, 90), dtype=np.float32)
            for j, i in enumerate(range(sl.start, sl.stop)):
                vals = sym_arr[int(s_idx[i])][0]
                ti = int(t_idx[i])
                cw = np.maximum(np.nan_to_num(vals[ti - 89 : ti + 1, 3].astype(np.float32), nan=1.0), 1e-6)
                c90[j] = np.log(cw / cw[-1]) * 100.0

            inp_t = torch.from_numpy(c90).to("cpu", dtype=torch.float32)
            q_out, _mean = self.pipe.predict_quantiles(
                **{self._pq_kw: inp_t},
                prediction_length=10,
                quantile_levels=[0.1, 0.5, 0.9],
            )
            if isinstance(q_out, (list, tuple)):
                q_np = torch.stack([torch.as_tensor(x) for x in q_out], dim=0).detach().float().cpu().numpy()
            else:
                q_np = q_out.detach().float().cpu().numpy()
            if q_np.ndim == 3 and q_np.shape[1] == 3 and q_np.shape[2] == 10:
                q_np = np.transpose(q_np, (0, 2, 1))
            if q_np.shape != (b_len, 10, 3):
                raise RuntimeError(f"Unexpected predict_quantiles shape {q_np.shape} for batch={b_len}")
            q10, q50, q90 = q_np[:, :, 0] / 100.0, q_np[:, :, 1] / 100.0, q_np[:, :, 2] / 100.0
            zeroshot_10 = np.column_stack([
                q50[:, 4],
                q50[:, 9],
                q50[:, 9] - q50[:, 4],
                q10[:, 9],
                q90[:, 9],
                q90[:, 9] - q10[:, 9],
                (q90[:, 9] - q50[:, 9]) - (q50[:, 9] - q10[:, 9]),
                np.min(q10, axis=1),
                np.mean(q50[:, 5:] - q50[:, :5], axis=1),
                q90[:, 4] - q10[:, 4],
            ]).astype(np.float32)

            emb_out, _ = self.pipe.embed(inp_t)
            emb = emb_out.detach().float()  # [B, P(+1), d_model]
            if self.d_model is None:
                self.d_model = int(emb.shape[-1])
                phase("g42_chronos_dims", enc_shape=list(emb.shape), pq_kw=self._pq_kw)
            e_last = emb[:, -1, : D_CHRONOS_ENC].cpu().numpy()
            e_mean = emb[:, max(0, emb.shape[1] - 3) :, : D_CHRONOS_ENC].mean(dim=1).cpu().numpy()
            chr_feats[sl, : 2 * D_CHRONOS_ENC] = np.concatenate([e_last, e_mean], axis=1).astype(np.float32)
            chr_feats[sl, 2 * D_CHRONOS_ENC :] = zeroshot_10

        mic = extract_36d_microstructure(sym_arr, s_idx, t_idx, ctx_np)
        full = np.concatenate([chr_feats, mic], axis=1).astype(np.float32)
        ft = zscore_cross_section_torch(torch.from_numpy(full).to(self.device), clip_val=5.0)
        return ft.cpu().numpy().astype(np.float32)


class HeteroDualTailMLP(nn.Module):
    """Dual (cvar, fwd5_10, floor10) MLP over Chronos + 36d microstructure."""

    def __init__(self):
        super().__init__()
        self.anc_scale = nn.Parameter(torch.zeros(N_ANC))
        self.net = nn.Sequential(
            nn.Linear(IN_DIM, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.h_cv = nn.Linear(128, 1)
        self.h_fw = nn.Linear(128, 1)
        self.h_fl = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = torch.softmax(self.anc_scale, dim=0)
        lin = (x[:, :N_ANC] * w).sum(dim=1)
        h = self.net(x)
        mc = zscore_cross_section_torch((lin + 0.55 * self.h_cv(h).squeeze(-1)).unsqueeze(1)).squeeze(1)
        mf = zscore_cross_section_torch((lin + 0.55 * self.h_fw(h).squeeze(-1)).unsqueeze(1)).squeeze(1)
        mfl = zscore_cross_section_torch(self.h_fl(h).squeeze(-1).unsqueeze(1)).squeeze(1)
        return mc, mf, mfl


class HeteroCrossStockTailNet(nn.Module):
    """Compact self-attention across stocks on non-Kronos representation."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(IN_DIM, 128), nn.LayerNorm(128), nn.SiLU())
        self.attn = nn.MultiheadAttention(128, num_heads=4, dropout=0.20, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, 1)
        self.anc_w = nn.Parameter(torch.zeros(N_ANC))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.anc_w, dim=0)
        lin = (x[:, :N_ANC] * w).sum(dim=1)
        h = self.proj(x)
        if x.shape[0] <= 2500:
            a_out, _ = self.attn(h.unsqueeze(0), h.unsqueeze(0), h.unsqueeze(0), need_weights=False)
            h = self.norm(h + a_out.squeeze(0))
        else:
            perm = torch.randperm(x.shape[0], device=x.device)
            inv = torch.argsort(perm)
            hp = h[perm]
            mid = (hp.shape[0] // 2 // 4) * 4
            if mid > 0:
                chunks = []
                for sub_h in (hp[:mid], hp[mid:]):
                    a_o, _ = self.attn(sub_h.unsqueeze(0), sub_h.unsqueeze(0), sub_h.unsqueeze(0), need_weights=False)
                    chunks.append(self.norm(sub_h + a_o.squeeze(0)))
                h = torch.cat(chunks, dim=0)[inv]
        return zscore_cross_section_torch((lin + 0.50 * self.head(h).squeeze(-1)).unsqueeze(1)).squeeze(1)


@torch.inference_mode()
def _pca_worker(args: tuple) -> str:
    rank, n_gpus, sym_tr, sub_batches = args
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ext = HeteroChronosExtractor(device)
    g_chr = np.zeros((CHRONOS_FEAT_DIM, CHRONOS_FEAT_DIM), dtype=np.float64)
    for b in [b for i, b in enumerate(sub_batches) if i % n_gpus == rank]:
        _, s_idx, t_idx, _sec, pct_np, _, _, _ = b
        ctx_np, _ = compute_quad_context_14d(sym_tr, s_idx, t_idx, pct_np)
        xf = ext.extract_batch(sym_tr, s_idx, t_idx, ctx_np).astype(np.float64)
        xc = xf[:, SL_CHR]
        g_chr += xc.T @ xc
    out = str(TMP_DIR / f"pca_r{rank}.npy")
    np.save(out, g_chr)
    return out


@torch.inference_mode()
def _extract_worker(args: tuple) -> str:
    rank, n_gpus, u_chr, sym_tr, tr_batches, sym_val, val_batches = args
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ext = HeteroChronosExtractor(device)

    schemes = ("regime", "crashentry")
    targets = ("cvar", "nowhipsaw", "fwd5_10")
    g_tr = {s: np.zeros((FEAT_DIM, FEAT_DIM), dtype=np.float64) for s in schemes}
    g_va = {s: np.zeros((FEAT_DIM, FEAT_DIM), dtype=np.float64) for s in schemes}
    r_tr = {s: {t: np.zeros(FEAT_DIM, dtype=np.float64) for t in targets} for s in schemes}
    r_va = {s: {t: np.zeros(FEAT_DIM, dtype=np.float64) for t in targets} for s in schemes}

    tr_recs, val_sel_recs = [], []
    n_rows = 0
    for split, sym_ref, batches in [("tr", sym_tr, tr_batches), ("val", sym_val, val_batches)]:
        my_b = [b for i, b in enumerate(batches) if i % n_gpus == rank]
        for bi, b in enumerate(my_b):
            d_str, s_idx, t_idx, _sec, pct_np, _, _, _ = b
            path_d = extract_10d_path_targets(sym_ref, s_idx, t_idx)
            tgt = build_g39_targets(path_d)
            ctx_np, st = compute_quad_context_14d(sym_ref, s_idx, t_idx, pct_np)
            w_map = compute_wave4_date_weights(
                str(d_str), len(s_idx), st["b20"], float(np.mean(path_d["r10"])), float(np.mean(path_d["r5"])),
            )
            xf32 = ext.extract_batch(sym_ref, s_idx, t_idx, ctx_np)
            xf64 = xf32.astype(np.float64)
            xx = xf64.T @ xf64
            xty = {t: xf64.T @ tgt[t].astype(np.float64) for t in targets}
            g_tgt, r_tgt = (g_tr, r_tr) if split == "tr" else (g_va, r_va)
            for s in schemes:
                g_tgt[s] += w_map[s] * xx
                for t in targets:
                    r_tgt[s][t] += w_map[s] * xty[t]

            zchr = zscore_cross_section_torch(torch.from_numpy(xf32[:, SL_CHR] @ u_chr)).numpy().astype(np.float16)
            mic16 = xf32[:, SL_MIC].astype(np.float16)
            if split == "tr":
                n_rows += int(len(xf32))
                xp = str(TMP_DIR / f"x_tr_{d_str}_r{rank}.npy")
                np.save(xp, xf32.astype(np.float16))
                tr_recs.append({
                    "date": str(d_str), "xp": xp, "zchr": zchr, "mic": mic16, "ctx": ctx_np,
                    "y_cvar": tgt["cvar"], "y_fwd": tgt["fwd5_10"], "y_floor": tgt["floor10"], "w_crash": float(w_map["crashentry"]),
                })
                if (bi + 1) % 80 == 0 or bi + 1 == len(my_b):
                    phase("g42_tr_progress", rank=rank, done=bi + 1, total=len(my_b), rows=n_rows)
            elif VAL_SEL_START <= str(d_str) <= VAL_SEL_END:
                xp = str(TMP_DIR / f"x_va_{d_str}_r{rank}.npy")
                np.save(xp, xf32.astype(np.float16))
                val_sel_recs.append({
                    "date": str(d_str), "xp": xp, "zchr": zchr, "mic": mic16, "ctx": ctx_np,
                    "cvar_raw": tgt["cvar_raw"], "fwd_raw": tgt["fwd_raw"],
                })

    p_gtr, p_gva, p_rtr, p_rva = {}, {}, {}, {}
    for s in schemes:
        p_gtr[s] = str(TMP_DIR / f"g_tr_{s}_r{rank}.npy")
        p_gva[s] = str(TMP_DIR / f"g_va_{s}_r{rank}.npy")
        np.save(p_gtr[s], g_tr[s])
        np.save(p_gva[s], g_va[s])
        p_rtr[s], p_rva[s] = {}, {}
        for t in targets:
            p_rtr[s][t] = str(TMP_DIR / f"r_tr_{s}_{t}_r{rank}.npy")
            p_rva[s][t] = str(TMP_DIR / f"r_va_{s}_{t}_r{rank}.npy")
            np.save(p_rtr[s][t], r_tr[s][t])
            np.save(p_rva[s][t], r_va[s][t])

    out = str(TMP_DIR / f"ext_meta_r{rank}.pt")
    torch.save({"rank": rank, "n_rows": n_rows, "p_gtr": p_gtr, "p_gva": p_gva, "p_rtr": p_rtr, "p_rva": p_rva, "tr_recs": tr_recs, "val_sel_recs": val_sel_recs}, out)
    return out


def _train_nn_worker(args: tuple) -> dict:
    rank, jobs, data_pt, val_pt = args
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    train_days = torch.load(data_pt, map_location="cpu", weights_only=False)
    val_days = torch.load(val_pt, map_location="cpu", weights_only=False)
    res = {}
    for name, kind, lr, wd in jobs:
        best_states, val_ics = [], []
        for seed in (42, 102, 202):
            torch.manual_seed(seed)
            np.random.seed(seed)
            m = (HeteroDualTailMLP() if kind == "dual" else HeteroCrossStockTailNet()).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=lr * 0.1)
            best_ic, best_sd = -1e9, None
            for _ep in range(18):
                m.train()
                for idx in np.random.permutation(len(train_days)):
                    x_np, yc_np, yfw_np, yfl_np, wc = train_days[idx]
                    xt = torch.as_tensor(x_np, device=device, dtype=torch.float32)
                    yc = torch.as_tensor(yc_np, device=device, dtype=torch.float32)
                    yfw = torch.as_tensor(yfw_np, device=device, dtype=torch.float32)
                    yfl = torch.as_tensor(yfl_np, device=device, dtype=torch.float32)
                    opt.zero_grad(set_to_none=True)
                    if kind == "dual":
                        mc, mf, mfl = m(xt)
                        loss = (0.45 * tail_penalized_cosic_loss(mc, yc, yfl) + 0.35 * cosine_ic_loss_vec(mf, yfw) + 0.20 * cosine_ic_loss_vec(mfl, yfl)) * min(float(wc), 2.5)
                    else:
                        pred = m(xt)
                        bl = 0.55 * yc + 0.45 * yfw
                        bl = (bl - bl.mean()) / bl.std(unbiased=False).clamp_min(1e-6)
                        loss = tail_penalized_cosic_loss(pred, bl, yfl) * min(float(wc), 2.5)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()
                m.eval()
                with torch.inference_mode():
                    pcs, pfs, ds, cvs, fws = [], [], [], [], []
                    for d_str, xv_np, cv_r, fw_r in val_days:
                        xv = torch.as_tensor(xv_np, device=device, dtype=torch.float32)
                        if kind == "dual":
                            mc, mf, _ = m(xv)
                            pcs.append(mc.cpu().numpy())
                            pfs.append(mf.cpu().numpy())
                        else:
                            o = m(xv).cpu().numpy()
                            pcs.append(o)
                            pfs.append(o)
                        ds.append(np.full(len(cv_r), d_str))
                        cvs.append(cv_r)
                        fws.append(fw_r)
                    dcat = np.concatenate(ds)
                    ic = 0.5 * daily_spearman_ic(dcat, np.concatenate(pcs), np.concatenate(cvs)) + 0.5 * daily_spearman_ic(dcat, np.concatenate(pfs), np.concatenate(fws))
                if ic > best_ic:
                    best_ic = ic
                    best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            assert best_sd is not None
            best_states.append(best_sd)
            val_ics.append(best_ic)
        res[name] = {"kind": kind, "states": best_states, "val_ic": float(np.mean(val_ics))}
        phase("g42_nn_done", rank=rank, model_name=name, val_ic=round(float(np.mean(val_ics)), 4))
    return res


@torch.inference_mode()
def _score_oos_worker(args: tuple) -> str:
    rank, n_gpus, u_chr, full_heads, nn_specs, lgbm_paths, sym_oos, oos_batches = args
    import lightgbm as lgb

    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    ext = HeteroChronosExtractor(device)
    nn_loaded = {}
    for name, spec in nn_specs.items():
        mods = []
        for sd in spec["states"]:
            m = (HeteroDualTailMLP() if spec["kind"] == "dual" else HeteroCrossStockTailNet()).to(device)
            m.load_state_dict(sd)
            m.eval()
            mods.append(m)
        nn_loaded[name] = (spec["kind"], mods)
    boosters = {k: lgb.Booster(model_file=p) for k, p in lgbm_paths.items()}

    frames = []
    for d_str, recs in [b for i, b in enumerate(oos_batches) if i % n_gpus == rank]:
        s_idx = np.asarray([r[0] for r in recs], dtype=np.int32)
        t_idx = np.asarray([r[1] for r in recs], dtype=np.int32)
        pct_b = np.asarray([r[3] for r in recs], dtype=np.float32)
        ctx_np, _ = compute_quad_context_14d(sym_oos, s_idx, t_idx, pct_b)
        xf = ext.extract_batch(sym_oos, s_idx, t_idx, ctx_np)
        raw_s = {k: standardize_1d(xf[:, sl] @ w).astype(np.float32) for k, (sl, w) in full_heads.items()}
        zchr = zscore_cross_section_torch(torch.from_numpy(xf[:, SL_CHR] @ u_chr)).numpy().astype(np.float32)
        mic = xf[:, SL_MIC]
        x_in = np.concatenate([np.column_stack([raw_s[k] for k in ANCHOR_KEYS]), zchr, mic, ctx_np], axis=1).astype(np.float32)
        xt = torch.as_tensor(x_in, device=device, dtype=torch.float32)

        df_d = pd.DataFrame({
            "identity": [r[4] for r in recs], "symbol": [r[5] for r in recs], "asof_date": d_str,
            "p_g42_chronos_cvar": raw_s["chronos_cvar"],
            "p_g42_chronos_fwd5_10": raw_s["chronos_fwd5_10"],
            "p_g42_micro_cvar": raw_s["micro_cvar"],
            "p_g42_joint_cvar": raw_s["joint_cvar"],
            "p_g42_joint_nowhipsaw": raw_s["joint_nowhipsaw"],
            "p_g42_joint_fwd5_10": raw_s["joint_fwd5_10"],
        })
        for name, (kind, mods) in nn_loaded.items():
            if kind == "dual":
                mc = standardize_1d(np.mean([m(xt)[0].cpu().numpy() for m in mods], axis=0))
                mf = standardize_1d(np.mean([m(xt)[1].cpu().numpy() for m in mods], axis=0))
                mfl = standardize_1d(np.mean([m(xt)[2].cpu().numpy() for m in mods], axis=0))
                df_d["p_g42_dual_cvar_shield"] = standardize_1d(mc + 0.35 * mfl).astype(np.float32)
                df_d["p_g42_dual_cont_shield"] = standardize_1d(0.55 * mc + 0.45 * mf + 0.25 * mfl).astype(np.float32)
            else:
                df_d["p_g42_xstock_tail"] = standardize_1d(np.mean([m(xt).cpu().numpy() for m in mods], axis=0)).astype(np.float32)
        df_d["p_g42_lgbm_cvar"] = standardize_1d(boosters["cvar"].predict(x_in, num_threads=1)).astype(np.float32)
        df_d["p_g42_lgbm_fwd5_10"] = standardize_1d(boosters["fwd"].predict(x_in, num_threads=1)).astype(np.float32)
        frames.append(df_d)

    out_csv = str(TMP_DIR / f"oos_r{rank}.csv.gz")
    pd.concat(frames, ignore_index=True).to_csv(out_csv, index=False, compression="gzip")
    return out_csv


def main() -> None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "chronos-forecasting"])
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "finetune" / "oos_eval" / "base_clean_sealed_oos"))
    import evaluate_base_sealed as ev

    OUTPUT.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_gpus = detect_gpu_count()
    phase("g42_started", gpus=n_gpus, chronos=CHRONOS_MODEL_ID)

    train_pkl = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "train_data.pkl")
    val_pkl = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "val_data.pkl")
    meta_csv = find_dataset_file(INPUT, "a-share-120d-temporal-symbol-holdout", "asset_metadata.csv")
    oos_raw = find_dataset_file(INPUT, "a-share-120d-oos-20260717-20261023-v2", "combined_raw.csv")

    lookup = build_fast_metadata_lookup(meta_csv, ev.SECTOR_MAP)
    sym_tr, tr_batches = build_g2_date_batches(train_pkl, lookup, TRAIN_START_G42, TRAIN_FIT_END, min_cross_section=200)
    tr_batches = tr_batches[::TRAIN_STRIDE_G42]
    sym_val, val_batches = build_g2_date_batches(val_pkl, lookup, "2025-07-01", VAL_SEL_END, min_cross_section=100)

    # Pre-warm HuggingFace snapshot once in parent process so child GPUs load cleanly offline
    from chronos import BaseChronosPipeline
    _warm = BaseChronosPipeline.from_pretrained(CHRONOS_MODEL_ID, device_map="cpu")
    del _warm
    gc.collect()

    step = max(1, len(tr_batches) // 36)
    pca_pts = run_gpu_workers_failfast(_pca_worker, [(r, n_gpus, sym_tr, tr_batches[::step][:36]) for r in range(n_gpus)], tag="g42_pca")
    g_chr = sum(np.load(p) for p in pca_pts)
    for p in pca_pts:
        Path(p).unlink(missing_ok=True)
    _, vc = np.linalg.eigh(g_chr)
    u_chr = vc[:, -K_PCA_CHR:][:, ::-1].astype(np.float32).copy()
    del g_chr

    meta_pts = run_gpu_workers_failfast(_extract_worker, [(r, n_gpus, u_chr, sym_tr, tr_batches, sym_val, val_batches) for r in range(n_gpus)], tag="g42_ext")
    metas = sorted([torch.load(p, map_location="cpu", weights_only=False) for p in meta_pts], key=lambda d: d["rank"])
    for p in meta_pts:
        Path(p).unlink(missing_ok=True)
    del sym_tr, tr_batches, sym_val, val_batches
    gc.collect()

    n_tr_rows = sum(d["n_rows"] for d in metas)
    tr_recs = sorted([r for d in metas for r in d["tr_recs"]], key=lambda r: r["date"])
    vs_recs = sorted([r for d in metas for r in d["val_sel_recs"]], key=lambda r: r["date"])

    xs_sel = np.concatenate([np.load(r["xp"]).astype(np.float32) for r in vs_recs], axis=0)
    d_sel = np.concatenate([np.full(len(r["cvar_raw"]), r["date"]) for r in vs_recs])
    sel_eval = {
        "cvar": np.concatenate([r["cvar_raw"] for r in vs_recs]),
        "nowhipsaw": np.concatenate([r["cvar_raw"] for r in vs_recs]),
        "fwd5_10": np.concatenate([r["fwd_raw"] for r in vs_recs]),
    }

    specs = [
        ("chronos_cvar", SL_CHR, "regime", "cvar"),
        ("chronos_fwd5_10", SL_CHR, "regime", "fwd5_10"),
        ("micro_cvar", SL_MIC, "regime", "cvar"),
        ("joint_cvar", SL_ALL, "regime", "cvar"),
        ("joint_nowhipsaw", SL_ALL, "regime", "nowhipsaw"),
        ("joint_fwd5_10", SL_ALL, "regime", "fwd5_10"),
    ]
    full_heads, tr_heads, opp_heads, selection = {}, {}, [{} for _ in range(n_gpus)], {}
    for sch in ("regime",):
        g_tr_l = [np.load(d["p_gtr"][sch]) for d in metas]
        g_va_l = [np.load(d["p_gva"][sch]) for d in metas]
        g_tr_s, g_all_s = sum(g_tr_l), sum(g_tr_l) + sum(g_va_l)
        for name, sl, _s, tkey in specs:
            r_tr_l = [np.load(d["p_rtr"][sch][tkey]) for d in metas]
            r_va_l = [np.load(d["p_rva"][sch][tkey]) for d in metas]
            r_tr_s, r_all_s = sum(r_tr_l), sum(r_tr_l) + sum(r_va_l)
            xv = xs_sel[:, sl].astype(np.float64)
            best_a, best_ic = None, -1e9
            for a in ALPHAS_G42:
                w = solve_ridge_subblock(g_tr_s, r_tr_s, sl, a)
                ic = daily_spearman_ic(d_sel, xv @ w, sel_eval[tkey])
                if ic > best_ic:
                    best_ic, best_a = ic, a
            tr_heads[name] = (sl, solve_ridge_subblock(g_tr_s, r_tr_s, sl, best_a).astype(np.float32))
            full_heads[name] = (sl, solve_ridge_subblock(g_all_s, r_all_s, sl, best_a).astype(np.float32))
            for r in range(n_gpus):
                opp = (r + 1) % n_gpus if n_gpus > 1 else 0
                opp_heads[r][name] = (sl, solve_ridge_subblock(g_tr_l[opp], r_tr_l[opp], sl, best_a * (0.5 if n_gpus > 1 else 1.0)).astype(np.float32))
            selection[f"ridge_{name}"] = {"alpha": float(best_a), "val_ic": float(best_ic)}
    for d in metas:
        for s in ("regime", "crashentry"):
            Path(d["p_gtr"][s]).unlink(missing_ok=True)
            Path(d["p_gva"][s]).unlink(missing_ok=True)
            for t in ("cvar", "nowhipsaw", "fwd5_10"):
                Path(d["p_rtr"][s][t]).unlink(missing_ok=True)
                Path(d["p_rva"][s][t]).unlink(missing_ok=True)
    del metas, xs_sel, d_sel, sel_eval
    gc.collect()

    train_days = []
    for i, rec in enumerate(tr_recs):
        xf = np.load(rec["xp"]).astype(np.float32)
        Path(rec["xp"]).unlink(missing_ok=True)
        fold = (0 if i % 2 == 0 else 1) if n_gpus >= 2 else 0
        anc = np.column_stack([standardize_1d(xf[:, opp_heads[fold][k][0]] @ opp_heads[fold][k][1]) for k in ANCHOR_KEYS]).astype(np.float32)
        xin = np.concatenate([anc, rec["zchr"].astype(np.float32), rec["mic"].astype(np.float32), rec["ctx"]], axis=1).astype(np.float32)
        train_days.append((xin, rec["y_cvar"], rec["y_fwd"], rec["y_floor"], rec["w_crash"]))

    val_days = []
    for rec in vs_recs:
        xf = np.load(rec["xp"]).astype(np.float32)
        Path(rec["xp"]).unlink(missing_ok=True)
        anc = np.column_stack([standardize_1d(xf[:, tr_heads[k][0]] @ tr_heads[k][1]) for k in ANCHOR_KEYS]).astype(np.float32)
        xvn = np.concatenate([anc, rec["zchr"].astype(np.float32), rec["mic"].astype(np.float32), rec["ctx"]], axis=1).astype(np.float32)
        val_days.append((rec["date"], xvn, rec["cvar_raw"], rec["fwd_raw"]))

    train_pt, val_pt = str(TMP_DIR / "tr.pt"), str(TMP_DIR / "va.pt")
    torch.save(train_days, train_pt)
    torch.save(val_days, val_pt)

    nn_jobs = (
        [(0, [("g42_dual", "dual", 1.4e-3, 2e-2)], train_pt, val_pt), (1, [("g42_xstock", "xstock", 1.2e-3, 2e-2)], train_pt, val_pt)]
        if n_gpus >= 2
        else [(0, [("g42_dual", "dual", 1.4e-3, 2e-2), ("g42_xstock", "xstock", 1.2e-3, 2e-2)], train_pt, val_pt)]
    )
    nn_specs = {}
    for part in run_gpu_workers_failfast(_train_nn_worker, nn_jobs, tag="g42_nn"):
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

    lgbm_paths = {"cvar": str(OUTPUT / "g42_lgbm_cvar.txt"), "fwd": str(OUTPUT / "g42_lgbm_fwd5_10.txt")}
    selection["g42_lgbm_cvar"] = fit_lgbm_regressor_isolated(x_tr_lg, yc_tr_lg, x_va_lg, yc_va_z, d_va_lg, rc_va_lg, lgbm_paths["cvar"], seed=20261143)
    selection["g42_lgbm_fwd5_10"] = fit_lgbm_regressor_isolated(x_tr_lg, yf_tr_lg, x_va_lg, yf_va_z, d_va_lg, rf_va_lg, lgbm_paths["fwd"], seed=20261144)
    del train_days, val_days, x_tr_lg, x_va_lg
    gc.collect()

    np.savez(OUTPUT / "g42_heads.npz", u_chr=u_chr, **{k: v[1] for k, v in full_heads.items()})
    torch.save({"nn_specs": nn_specs, "anchor_keys": ANCHOR_KEYS}, OUTPUT / "g42_models.pt")

    sym_oos, oos_batches = build_oos_batches(oos_raw.parent, ev.SECTOR_MAP)
    oos_csvs = run_gpu_workers_failfast(_score_oos_worker, [(r, n_gpus, u_chr, full_heads, nn_specs, lgbm_paths, sym_oos, oos_batches) for r in range(n_gpus)], tag="g42_oos")
    oos_df = pd.concat([pd.read_csv(p) for p in oos_csvs], ignore_index=True).sort_values(["asof_date", "symbol"])
    for p in oos_csvs:
        Path(p).unlink(missing_ok=True)
    if len(oos_df) != 335312:
        raise RuntimeError(f"Expected 335312 OOS rows, got {len(oos_df)}")
    oos_df.to_csv(OUTPUT / "oos_g42_scores.csv.gz", index=False, compression="gzip")

    summary = {"chronos_model": CHRONOS_MODEL_ID, "n_train_rows": n_tr_rows, "selection": selection, "elapsed_sec": round(time.time() - t0, 1)}
    (OUTPUT / "g42_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    phase("g42_finished", n_train_rows=n_tr_rows, elapsed_sec=summary["elapsed_sec"])


if __name__ == "__main__":
    main()

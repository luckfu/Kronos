#!/usr/bin/env python3
"""Backfill historical `<output-root>/<asof>/v3_delivery/` from pre-computed Kaggle sealed parquets.

ZERO model imports or local inference: purely formats the 43-day (`2026-10-26..2026-12-28`)
Kaggle-scored artifacts in `scratch/sealed_dec29_midterm/` into the exact `v3_delivery/`
directory layout consumed by the Kronos Web UI (`ranking_v3.csv`, `top10_cap2_invvol.json`, `summary.json`),
and optionally attaches the pre-computed `G44_PIT_Veto10` column onto existing `full_market/ranking.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serverless.v3_delivery import (  # noqa: E402
    SCHEMA_VERSION_V3,
    apply_pit_veto_to_score,
    build_top10_cap2_invvol_basket,
    compute_g_breadth_shield_status,
    rank_pct_average,
)

DEFAULT_BUNDLE_DIR = REPO_ROOT / "scratch" / "sealed_dec29_midterm"
DEFAULT_OUTPUT_ROOT = Path("/opt/kronos-web/data/prediction_shadow")


def _compute_daily_kline_metrics(kline: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    kl = kline.copy()
    kl["date"] = kl["date"].astype(str)
    kl["code"] = kl["code"].astype(str)
    kl = kl.sort_values(["code", "date"]).reset_index(drop=True)
    kl["adj_close"] = kl["close"].astype(np.float64) * kl["adj_factor"].astype(np.float64)
    kl["ret1"] = kl.groupby("code")["adj_close"].pct_change()
    kl["vol20"] = (
        kl.groupby("code")["ret1"]
        .transform(lambda s: s.rolling(20, min_periods=10).std())
        .fillna(0.025)
        .clip(0.005, 0.15)
    )
    kl["med_amt_20d"] = (
        kl.groupby("code")["amount"]
        .transform(lambda s: s.rolling(20, min_periods=5).median())
        .fillna(0.0)
    )
    kl["ma20"] = kl.groupby("code")["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())

    valid_b = kl[(kl["volume"] > 0) & kl["ma20"].notna()]
    b_map = {
        str(d): round(float((g["adj_close"] > g["ma20"]).mean()), 6)
        for d, g in valid_b.groupby("date", sort=True)
    }
    metrics = kl[["date", "code", "close", "vol20", "med_amt_20d"]].rename(columns={"date": "asof"})
    return b_map, metrics


def backfill_from_bundle(
    bundle_dir: Path,
    output_root: Path,
    *,
    overwrite: bool = False,
    enrich_c2: bool = True,
) -> dict[str, int]:
    kline = pd.read_parquet(bundle_dir / "sealed_kline_150d.parquet")
    ranks = pd.read_parquet(bundle_dir / "sealed_shadow_rankings.parquet")
    sab = pd.read_parquet(bundle_dir / "sealed_studyab_luckfu_scores.parquet")
    smm = pd.read_parquet(bundle_dir / "sealed_zeropit_smmt_scores.parquet")

    b_map, k_metrics = _compute_daily_kline_metrics(kline)

    df = ranks[["asof", "code", "sector_id", "sector_label", "size_percentile"]].copy()
    df["asof"] = df["asof"].astype(str)
    df["code"] = df["code"].astype(str)
    df["identity"] = df["asof"] + "|" + df["code"]

    df = df.merge(
        sab[["identity", "p_g44_pit_neut_ridge", "p_g44_pit_veto_mask"]],
        on="identity",
        how="inner",
    )
    df = df.merge(
        smm[["identity", "p_g62_inst_full_ens", "p_g62_inst_gbdt_tri_ens", "p_g62_inst_dcn_ens"]],
        on="identity",
        how="inner",
    )
    df = df.merge(k_metrics, on=["asof", "code"], how="left")

    written_v3 = 0
    enriched_c2 = 0
    for asof_str, grp in df.groupby("asof", sort=True):
        out_dir = output_root / str(asof_str) / "v3_delivery"
        sum_file = out_dir / "summary.json"
        if not overwrite and sum_file.is_file():
            pass
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            g = grp.reset_index(drop=True)
            codes = g["code"].astype(str).tolist()
            sec_np = g["sector_id"].to_numpy(dtype=np.int64)
            sec_lbl = g["sector_label"].astype(str).tolist()
            pct_np = g["size_percentile"].to_numpy(dtype=np.float64)
            closes = g["close"].fillna(0.0).to_numpy(dtype=np.float64)
            vol20 = g["vol20"].fillna(0.025).to_numpy(dtype=np.float64)
            med_amt = g["med_amt_20d"].fillna(0.0).to_numpy(dtype=np.float64)

            full_ens = g["p_g62_inst_full_ens"].to_numpy(dtype=np.float64)
            gbdt_tri = g["p_g62_inst_gbdt_tri_ens"].to_numpy(dtype=np.float64)
            dcn_ens = g["p_g62_inst_dcn_ens"].to_numpy(dtype=np.float64)
            pit_ridge = g["p_g44_pit_neut_ridge"].to_numpy(dtype=np.float64)
            pit_veto = g["p_g44_pit_veto_mask"].to_numpy(dtype=np.float64)

            primary_score = apply_pit_veto_to_score(full_ens, pit_veto)
            backup_score = apply_pit_veto_to_score(gbdt_tri, pit_veto)
            rank_primary = pd.Series(primary_score).rank(ascending=False, method="first").astype(int).to_numpy()
            rank_pct = rank_pct_average(primary_score)
            rank_backup = pd.Series(backup_score).rank(ascending=False, method="first").astype(int).to_numpy()

            b_hist = {k: v for k, v in b_map.items() if k <= str(asof_str)}
            shield_status = compute_g_breadth_shield_status(str(asof_str), b_hist)
            veto_cnt = int((pit_veto > 0.5).sum())
            pit_status = {
                "enabled": True,
                "veto_quantile": 0.10,
                "valid_count": len(codes),
                "valid_ratio": 1.0,
                "veto_count": veto_cnt,
                "veto_rate_pct": round(veto_cnt * 100.0 / max(len(codes), 1), 4),
            }

            basket = build_top10_cap2_invvol_basket(
                codes,
                sec_np,
                sec_lbl,
                primary_score,
                vol20,
                med_amt,
                float(shield_status["target_exposure_ratio"]),
                closes=closes,
                pit_veto_mask=pit_veto,
                pit_neut_ridge=pit_ridge,
                extra_cols={
                    "g62_full_score": full_ens,
                    "g62_gbdt_tri_score": gbdt_tri,
                    "rank_backup": rank_backup.astype(np.float64),
                },
            )

            out_df = pd.DataFrame({
                "asof": str(asof_str),
                "rank_primary": rank_primary,
                "code": codes,
                "sector_id": sec_np,
                "sector_label": sec_lbl,
                "size_percentile": np.round(pct_np, 6),
                "close": np.round(closes, 4),
                "vol20": np.round(vol20, 6),
                "med_amt_20d": np.round(med_amt, 3),
                "primary_score": np.round(primary_score, 6),
                "rank_percentile_primary": np.round(rank_pct, 6),
                "p_g62_inst_full_ens": np.round(full_ens, 6),
                "p_g62_inst_gbdt_tri_ens": np.round(gbdt_tri, 6),
                "p_g62_inst_dcn_ens": np.round(dcn_ens, 6),
                "rank_backup": rank_backup,
                "p_g44_pit_neut_ridge": np.round(pit_ridge, 6),
                "p_g44_pit_veto_mask": pit_veto,
            }).sort_values("rank_primary").reset_index(drop=True)

            out_df.to_csv(out_dir / "ranking_v3.csv", index=False)
            (out_dir / "top10_cap2_invvol.json").write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION_V3,
                        "asof": str(asof_str),
                        "method": "v3_delivery",
                        "primary_signal": "G62_FULL_G44_VETO10",
                        "active_backbone": "G62_FULL",
                        "hot_backup_signal": "G62_GBDT_TRI_G44_VETO10",
                        "shield_status": shield_status,
                        "pit_veto_status": pit_status,
                        "exec_rule": "CAP2_INVVOL_STEP10_K10",
                        "max_per_sector": 2,
                        "sizing_mode": "inv_vol20",
                        "top10": basket,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (out_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "schema_version": SCHEMA_VERSION_V3,
                        "status": "complete",
                        "asof": str(asof_str),
                        "method": "v3_delivery",
                        "inference_backend": "kaggle_sealed_backfill",
                        "eligible_count": len(codes),
                        "primary_signal": "G62_FULL_G44_VETO10",
                        "active_backbone": "G62_FULL",
                        "hot_backup_signal": "G62_GBDT_TRI_G44_VETO10",
                        "shield_status": shield_status,
                        "pit_veto_status": pit_status,
                        "top10_codes": [x["code"] for x in basket],
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            written_v3 += 1

        # Optional C2-Enhanced enrichment (`FUSE_VAL_1E4 + G44_PIT_Veto10` Top-10 doc) without overwriting raw C2 predictions
        c2_dir = output_root / str(asof_str) / "full_market"
        c2_csv = c2_dir / "ranking.csv"
        if enrich_c2 and c2_csv.is_file():
            c2_df = pd.read_csv(c2_csv)
            if "score_fused" in c2_df.columns and ("p_g44_pit_veto_mask" not in c2_df.columns or overwrite):
                pit_sub = grp[["code", "p_g44_pit_neut_ridge", "p_g44_pit_veto_mask", "vol20", "med_amt_20d"]].copy()
                base_col = "score_val1e4" if "score_val1e4" in c2_df.columns else "score_fused"
                if "score_val1e4" not in c2_df.columns:
                    c2_df["score_val1e4"] = pd.to_numeric(c2_df["score_fused"], errors="coerce")
                c2_m = c2_df.drop(
                    columns=[c for c in ("p_g44_pit_neut_ridge", "p_g44_pit_veto_mask") if c in c2_df.columns]
                ).merge(pit_sub, on="code", how="left")
                veto_vec = pd.to_numeric(c2_m["p_g44_pit_veto_mask"], errors="coerce").fillna(0.0).to_numpy()
                base_vec = pd.to_numeric(c2_m[base_col], errors="coerce").fillna(0.0).to_numpy()
                enh_score = apply_pit_veto_to_score(base_vec, veto_vec)
                c2_m["score_fused"] = np.round(enh_score, 6)
                c2_m = c2_m.sort_values(["score_fused", "code"], ascending=[False, True], kind="stable").reset_index(drop=True)
                c2_m["rank_fused"] = np.arange(1, len(c2_m) + 1)
                c2_m["rank_percentile_fused"] = np.round(rank_pct_average(c2_m["score_fused"].to_numpy()), 6)
                c2_m.to_csv(c2_csv, index=False)
                enriched_c2 += 1

    return {"v3_dates_written": written_v3, "c2_dates_enriched": enriched_c2}


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill v3_delivery/ rankings from pre-computed Kaggle sealed parquets.")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-enrich-c2", action="store_true")
    args = parser.parse_args()

    stats = backfill_from_bundle(
        args.bundle_dir,
        args.output_root,
        overwrite=args.overwrite,
        enrich_c2=not args.no_enrich_c2,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

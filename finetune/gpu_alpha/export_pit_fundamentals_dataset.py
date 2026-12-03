#!/usr/bin/env python3
"""Export strictly zero-leakage Point-in-Time (PIT) 5-year fundamentals <= 2026-10-23.

Reads `public.stock_fundamental_history` strictly bounded by:
  pub_date IS NOT NULL AND pub_date <= '2026-10-23'::date AND stat_date <= '2026-09-30'::date
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from check_sealed_readiness import resolve_db_url  # noqa: E402

SEALED_PUB_CUTOFF = "2026-10-23"
SEALED_STAT_CUTOFF = "2026-09-30"
DEFAULT_OUT_PARQUET = ROOT / "scratch" / "pit_fundamentals_pkg" / "pit_fundamentals_2021_20261023.parquet"
DEFAULT_MANIFEST = ROOT / "finetune" / "reports" / "20261203_pit_fundamentals_export_manifest.json"

NUMERIC_COLS = [
    "roe_avg",
    "np_margin",
    "gp_margin",
    "net_profit",
    "eps_ttm",
    "mb_revenue",
    "total_share",
    "liqa_share",
    "yoy_equity",
    "yoy_asset",
    "yoy_ni",
    "yoy_eps_basic",
    "yoy_pni",
    "current_ratio",
    "quick_ratio",
    "cash_ratio",
    "yoy_liability",
    "liability_to_asset",
    "asset_to_equity",
    "ca_to_asset",
    "nca_to_asset",
    "tangible_asset_to_asset",
    "ebit_to_interest",
    "cfo_to_or",
    "cfo_to_np",
    "cfo_to_gr",
    "dupont_roe",
    "dupont_asset_sto_equity",
    "dupont_asset_turn",
    "dupont_pnitoni",
    "dupont_nitogr",
    "dupont_tax_burden",
    "dupont_intburden",
    "dupont_ebittogr",
]


def enforce_pit_cutoff_guard(df: pd.DataFrame, pub_cutoff: str = SEALED_PUB_CUTOFF, stat_cutoff: str = SEALED_STAT_CUTOFF) -> pd.DataFrame:
    """Strictly verify zero post-cutoff fundamental leakage before saving or modeling."""
    if df.empty:
        raise RuntimeError("PIT fundamentals DataFrame is empty")
    work = df.copy()
    work["pub_date"] = work["pub_date"].astype(str)
    work["stat_date"] = work["stat_date"].astype(str)
    max_pub = str(work["pub_date"].max())
    max_stat = str(work["stat_date"].max())
    if max_pub > pub_cutoff:
        raise RuntimeError(f"PIT pub_date leakage detected: {max_pub} > {pub_cutoff}")
    if max_stat > stat_cutoff:
        raise RuntimeError(f"PIT stat_date leakage detected: {max_stat} > {stat_cutoff}")
    return work


def fetch_pit_fundamentals(db_url: str, pub_cutoff: str = SEALED_PUB_CUTOFF, stat_cutoff: str = SEALED_STAT_CUTOFF) -> pd.DataFrame:
    """Fetch bounded PIT fundamentals from PostgreSQL."""
    import psycopg2

    cols_sql = ", ".join(
        ["code::text", "to_char(pub_date, 'YYYY-MM-DD') AS pub_date", "to_char(stat_date, 'YYYY-MM-DD') AS stat_date",
         "report_year::int", "report_quarter::int", "COALESCE(is_annual, false) AS is_annual"]
        + [f"{c}::double precision AS {c}" for c in NUMERIC_COLS]
    )
    sql = f"""
        SELECT {cols_sql}
        FROM public.stock_fundamental_history
        WHERE pub_date IS NOT NULL
          AND pub_date <= %s::date
          AND stat_date IS NOT NULL
          AND stat_date <= %s::date
        ORDER BY code, pub_date, stat_date
    """
    with psycopg2.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (pub_cutoff, stat_cutoff))
            rows = cur.fetchall()
            col_names = [desc[0] for desc in cur.description]
    df = pd.DataFrame(rows, columns=col_names)
    df["code"] = df["code"].astype(str).str.zfill(6)
    return enforce_pit_cutoff_guard(df, pub_cutoff=pub_cutoff, stat_cutoff=stat_cutoff)


def export_pit_package(
    out_parquet: Path = DEFAULT_OUT_PARQUET,
    manifest_path: Path = DEFAULT_MANIFEST,
    db_url: str | None = None,
) -> dict[str, Any]:
    url = resolve_db_url(db_url)
    df = fetch_pit_fundamentals(url)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)

    h = hashlib.sha256()
    with out_parquet.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)

    manifest = {
        "schema_version": 1,
        "source_table": "public.stock_fundamental_history",
        "pub_date_cutoff": SEALED_PUB_CUTOFF,
        "stat_date_cutoff": SEALED_STAT_CUTOFF,
        "row_count": int(len(df)),
        "unique_codes": int(df["code"].nunique()),
        "min_pub_date": str(df["pub_date"].min()),
        "max_pub_date": str(df["pub_date"].max()),
        "min_stat_date": str(df["stat_date"].min()),
        "max_stat_date": str(df["stat_date"].max()),
        "columns": list(df.columns),
        "parquet_relpath": out_parquet.relative_to(ROOT).as_posix() if out_parquet.is_relative_to(ROOT) else str(out_parquet),
        "parquet_bytes": int(out_parquet.stat().st_size),
        "parquet_sha256": h.hexdigest(),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export <=2026-10-23 PIT fundamentals parquet")
    parser.add_argument("--out-parquet", type=Path, default=DEFAULT_OUT_PARQUET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--db-url", default=None)
    args = parser.parse_args()

    manifest = export_pit_package(args.out_parquet, args.manifest, db_url=args.db_url)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

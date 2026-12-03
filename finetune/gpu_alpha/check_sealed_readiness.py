#!/usr/bin/env python3
"""Zero-Peek Sealed Review Readiness Gatekeeper (pure market-data + shadow summary.json status).

STRICT ZERO-PEEK INVARIANT:
- NEVER opens, globs, or reads `ranking.csv`, `predictions.jsonl`, or any post-2026-10-23 prediction score/rank.
- Evaluates Dec Sealed Protocol maturity strictly from DB market closes (`public.ashare_daily_k`,
  `public.ashare_adj_factor`) and `<shadow_dir>/<date>/full_market/summary.json` completion flags.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_sealed_review_dec import (  # noqa: E402
    ProtocolConfig,
    classify_dates_by_regime,
    compute_breadth_map,
)

DEFAULT_ENV_FILE = Path("/home/opc/.kronos.env")
DEFAULT_SHADOW_ROOT = Path("/opt/kronos-web/data/prediction_shadow")
DEFAULT_OUT_JSON = ROOT / "finetune" / "reports" / "20261130_sealed_readiness_status.json"
FORBIDDEN_PEEK_FILES = ("ranking.csv", "predictions.jsonl", "batches")


def resolve_db_url(explicit_url: str | None = None, env_file: Path = DEFAULT_ENV_FILE) -> str:
    """Resolve DB URL from CLI, env, or .kronos.env without logging secret credentials."""
    if explicit_url:
        return explicit_url.strip()
    for key in ("DB_URL", "DATABASE_URL"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k in ("DB_URL", "DATABASE_URL"):
                return v.strip().strip('"').strip("'")
    raise RuntimeError("Neither DB_URL nor DATABASE_URL found cleanly in env or /home/opc/.kronos.env")


def load_market_kline_from_db(db_url: str, start_date: str = "2026-09-01", end_date: str | None = None) -> pd.DataFrame:
    """Fetch strictly market OHLC + adj_factor from DB (zero prediction tables)."""
    try:
        import psycopg2 as db_mod
    except ImportError:
        import psycopg as db_mod

    end_clause = f"AND k.date <= '{end_date}'::date" if end_date else ""
    sql = f"""
        SELECT
            k.code::text AS code,
            to_char(k.date, 'YYYY-MM-DD') AS date,
            k.close::double precision AS close,
            COALESCE(f.adj_factor, 1.0)::double precision AS adj_factor
        FROM public.ashare_daily_k k
        LEFT JOIN public.ashare_adj_factor f
          ON k.code = f.code AND k.date = f.date
        WHERE k.date >= '{start_date}'::date
          {end_clause}
          AND k.close IS NOT NULL
          AND k.close > 0
        ORDER BY k.date, k.code
    """
    with db_mod.connect(db_url) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=["code", "date", "close", "adj_factor"])
    df["adj_close"] = df["close"] * df["adj_factor"]
    return df


def read_shadow_completion_statuses(shadow_root: Path, signal_dates: list[str]) -> dict[str, Any]:
    """Read ONLY `<date>/full_market/summary.json` status flags (strict zero-peek guard)."""
    completed: list[str] = []
    incomplete: list[str] = []
    missing: list[str] = []
    latest_regime: dict[str, Any] | None = None

    for d_str in signal_dates:
        summary_path = shadow_root / d_str / "full_market" / "summary.json"
        if summary_path.name != "summary.json":
            raise AssertionError(f"Zero-peek violation attempt: {summary_path}")
        if not summary_path.is_file():
            missing.append(d_str)
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        if payload.get("status") == "complete":
            completed.append(d_str)
            latest_regime = {"date": d_str, "prediction_count": payload.get("prediction_count"), "regime": payload.get("regime")}
        else:
            incomplete.append(d_str)

    return {
        "shadow_completed_dates": completed,
        "shadow_incomplete_dates": incomplete,
        "shadow_missing_dates": missing,
        "latest_completed_shadow": latest_regime,
    }


def _generate_future_ashare_bdays(after_date_str: str, count: int = 60) -> list[str]:
    """Generate future A-share weekday calendar dates strictly after `after_date_str`."""
    cur = date.fromisoformat(after_date_str)
    out: list[str] = []
    while len(out) < count:
        cur = cur + timedelta(days=1)
        if cur.weekday() < 5 and cur.isoformat() != "2027-01-01":
            out.append(cur.isoformat())
    return out


def project_earliest_adjudication(
    cal: list[str],
    b_map: dict[str, float],
    scope_a: dict[str, Any],
    scope_b: dict[str, Any],
    cfg: ProtocolConfig,
) -> dict[str, Any]:
    """Project true earliest adjudication date factoring breadth-eligible pending days & +10td lag."""
    pending_sigs = list(scope_a["pending_signal_dates"])
    pending_active = [d for d in pending_sigs if float(b_map.get(d, 0.0)) >= cfg.breadth_active_threshold]
    pending_defensive = [d for d in pending_sigs if float(b_map.get(d, 0.0)) < cfg.breadth_active_threshold]

    n_cum = int(scope_a["matured_count"])
    n_strict = int(scope_b["matured_count"])
    n_cum_norm = int(scope_a["regime_counts"]["NORMAL_ACTIVE"])

    additional_active_needed = max(0, cfg.min_normal_active_d10_dates - n_cum_norm - len(pending_active))

    future_bdays = _generate_future_ashare_bdays(cal[-1], count=60)
    extended_cal = list(cal) + future_bdays
    ext_idx = {d: i for i, d in enumerate(extended_cal)}
    cur_idx = len(cal) - 1

    cum_sigs_all = [d for d in extended_cal if d >= cfg.cumulative_start]
    if n_cum >= cfg.min_cum_d10_dates:
        cum_ready_idx = cur_idx
    else:
        cum_ready_idx = ext_idx[cum_sigs_all[cfg.min_cum_d10_dates - 1]] + 10

    strict_sigs_all = [d for d in extended_cal if d >= cfg.strict_d10_start]
    if n_strict >= cfg.min_strict_d10_dates:
        strict_ready_idx = cur_idx
    else:
        strict_ready_idx = ext_idx[strict_sigs_all[cfg.min_strict_d10_dates - 1]] + 10

    optimistic_active_pool = pending_active + future_bdays
    need_norm_rem = max(0, cfg.min_normal_active_d10_dates - n_cum_norm)
    if need_norm_rem == 0:
        optimistic_nth_sig = None
        norm_ready_idx = cur_idx
    else:
        optimistic_nth_sig = optimistic_active_pool[need_norm_rem - 1]
        norm_ready_idx = ext_idx[optimistic_nth_sig] + 10

    earliest_idx = max(cur_idx, cum_ready_idx, strict_ready_idx, norm_ready_idx)
    earliest_date = extended_cal[earliest_idx]
    true_extra = max(0, earliest_idx - cur_idx)
    return {
        "pending_active_candidates": pending_active,
        "pending_locked_defensive": pending_defensive,
        "additional_active_signal_days_needed": int(additional_active_needed),
        "optimistic_8th_active_signal_date": optimistic_nth_sig,
        "earliest_possible_adjudication_date": earliest_date,
        "true_min_extra_trading_days_needed": int(true_extra),
    }


def evaluate_readiness_from_kline(
    kline: pd.DataFrame,
    shadow_status: dict[str, Any],
    cfg: ProtocolConfig | None = None,
) -> dict[str, Any]:
    """Compute zero-peek Dec Sealed maturity & regime readiness strictly from market closes."""
    cfg = cfg or ProtocolConfig()
    df = kline.copy()
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"] * df["adj_factor"]
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    cal = sorted(df["date"].astype(str).unique())
    if not cal:
        raise RuntimeError("Empty market calendar in kline DataFrame")
    cal_idx = {d: i for i, d in enumerate(cal)}
    b_map = compute_breadth_map(df)

    # Equal-weight daily 10-day and 5-day market returns across active stocks (strictly market-level, zero scores!)
    ac_map = df.set_index(["code", "date"])["adj_close"]

    def _matured_horizon_info(start_date: str, horizon: int) -> dict[str, Any]:
        sig_dates = [d for d in cal if d >= start_date]
        matured = [d for d in sig_dates if cal_idx[d] + horizon < len(cal) and d in b_map]
        pending = [d for d in sig_dates if cal_idx[d] + horizon >= len(cal)]
        if not matured:
            return {
                "horizon_days": horizon,
                "start_date": start_date,
                "matured_count": 0,
                "matured_dates": [],
                "pending_signal_dates": pending,
                "regime_counts": {"NORMAL_ACTIVE": 0, "EXTREME_ACTIVE": 0, "DEFENSIVE_LT30": 0},
                "by_date": {},
            }
        sub = df[df["date"].isin(matured)][["code", "date", "adj_close"]].copy()
        tgt_dates = [cal[cal_idx[d] + horizon] for d in sub["date"]]
        k1 = pd.MultiIndex.from_arrays([sub["code"], tgt_dates])
        c1 = ac_map.reindex(k1).to_numpy(dtype=np.float64)
        sub["ret"] = c1 / sub["adj_close"].to_numpy(dtype=np.float64) - 1.0
        univ_ret = sub.groupby("date")["ret"].mean().dropna().to_dict()
        reg = classify_dates_by_regime(
            valid_dates=[d for d in matured if d in univ_ret],
            univ_ret_by_date=univ_ret,
            cal=cal,
            cal_idx=cal_idx,
            b_map=b_map,
            horizon=horizon,
            cfg=cfg,
        )
        counts = {k: len(v) for k, v in reg["buckets"].items()}
        return {
            "horizon_days": horizon,
            "start_date": start_date,
            "matured_count": len(reg["by_date"]),
            "matured_dates": list(reg["by_date"].keys()),
            "pending_signal_dates": pending,
            "regime_counts": counts,
            "by_date": reg["by_date"],
        }

    scope_a = _matured_horizon_info(cfg.cumulative_start, 10)
    scope_b = _matured_horizon_info(cfg.strict_d10_start, 10)
    scope_d5 = _matured_horizon_info(cfg.strict_d5_start, 5)

    n_cum = int(scope_a["matured_count"])
    n_strict = int(scope_b["matured_count"])
    n_cum_norm = int(scope_a["regime_counts"]["NORMAL_ACTIVE"])
    n_strict_norm = int(scope_b["regime_counts"]["NORMAL_ACTIVE"])

    checks = {
        "cum_d10_ok": n_cum >= cfg.min_cum_d10_dates,
        "strict_d10_ok": n_strict >= cfg.min_strict_d10_dates,
        "normal_active_d10_ok": n_cum_norm >= cfg.min_normal_active_d10_dates,
        "shadow_complete_for_matured_cum": all(
            d in set(shadow_status["shadow_completed_dates"]) for d in scope_a["matured_dates"]
        ),
    }
    all_ready = all(checks.values())
    projection = project_earliest_adjudication(cal, b_map, scope_a, scope_b, cfg)

    latest_date = cal[-1]
    return {
        "schema_version": 1,
        "zero_peek_enforced": True,
        "latest_market_date": latest_date,
        "latest_market_breadth_ma20": round(float(b_map[latest_date]), 4) if latest_date in b_map else None,
        "prerequisites_ready": all_ready,
        "checks": checks,
        "thresholds": {
            "min_cum_d10_dates": cfg.min_cum_d10_dates,
            "min_strict_d10_dates": cfg.min_strict_d10_dates,
            "min_normal_active_d10_dates": cfg.min_normal_active_d10_dates,
        },
        "progress": {
            "cum_matured_d10": n_cum,
            "strict_matured_d10": n_strict,
            "cum_normal_active_d10": n_cum_norm,
            "strict_normal_active_d10": n_strict_norm,
            "strict_matured_d5": int(scope_d5["matured_count"]),
            "min_extra_trading_days_needed": projection["true_min_extra_trading_days_needed"],
            "true_min_extra_trading_days_needed": projection["true_min_extra_trading_days_needed"],
            "earliest_possible_adjudication_date": projection["earliest_possible_adjudication_date"],
        },
        "projection": projection,
        "scope_a_cum_d10": scope_a,
        "scope_b_strict_d10": scope_b,
        "scope_d5_strict": scope_d5,
        "shadow_status": shadow_status,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-Peek December Sealed Review Readiness Gatekeeper")
    parser.add_argument("--asof", default=None, help="Optional YYYY-MM-DD market cutoff")
    parser.add_argument("--db-url", default=None)
    parser.add_argument("--shadow-root", type=Path, default=DEFAULT_SHADOW_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    cfg = ProtocolConfig()
    db_url = resolve_db_url(args.db_url)
    kline = load_market_kline_from_db(db_url, start_date="2026-09-01", end_date=args.asof)
    sig_dates = sorted(d for d in kline["date"].astype(str).unique() if d >= cfg.cumulative_start)
    shadow_st = read_shadow_completion_statuses(args.shadow_root, sig_dates)
    report = evaluate_readiness_from_kline(kline, shadow_st, cfg=cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    concise = {
        "latest_market_date": report["latest_market_date"],
        "latest_market_breadth_ma20": report["latest_market_breadth_ma20"],
        "prerequisites_ready": report["prerequisites_ready"],
        "progress": report["progress"],
        "projection": report["projection"],
        "checks": report["checks"],
        "shadow_completed_count": len(shadow_st["shadow_completed_dates"]),
        "shadow_missing_dates": shadow_st["shadow_missing_dates"],
    }
    print(json.dumps(concise, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

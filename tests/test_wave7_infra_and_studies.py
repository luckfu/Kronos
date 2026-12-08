"""Unit and parity regression suite for Wave 7: E3 execution, V2.1 Micro36, PIT fundamentals, G43/G44, and Cockpit."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
GPU_ALPHA = ROOT / "finetune" / "gpu_alpha"
ORACLE_DIR = ROOT / "deploy" / "oracle-kronos"
for _p in (ROOT, GPU_ALPHA, ORACLE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def test_e3_sector_cap_inv_vol_and_backward_parity() -> None:
    import causal_shield_ledger as csl
    import eval_no_g32_and_midcycle_shield as e2
    import eval_wave5_master_ensembles as ew5
    import nonpv_and_regime_study as nrs

    rng = np.random.default_rng(20261203)
    n_days, n_syms = 30, 24
    dates = [f"2026-08-{(i % 28) + 1:02d}_{i:02d}" for i in range(n_days)]
    symbols = [f"sz.{i:06d}" for i in range(n_syms)]
    close = 10.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=(n_days, n_syms)), axis=0)
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=(n_days, n_syms)))
    market = SimpleNamespace(
        dates=dates,
        symbols=symbols,
        close=close,
        open=open_p,
        traded=np.ones((n_days, n_syms), dtype=bool),
        one_up=np.zeros((n_days, n_syms), dtype=bool),
        one_down=np.zeros((n_days, n_syms), dtype=bool),
        liquid=np.ones((n_days, n_syms), dtype=bool),
        side_cost=np.full((n_days, n_syms), 0.001, dtype=np.float64),
    )
    scores = rng.normal(0.0, 1.0, size=(n_days, n_syms))
    # Force top 5 stocks on day 5 to share sector 1
    scores[5, :5] = np.array([10.0, 9.9, 9.8, 9.7, 9.6])
    sector_ids = np.array([1 if i < 6 else (i % 5 + 2) for i in range(n_syms)], dtype=int)
    vol20_mat = np.full((n_days, n_syms), 0.02, dtype=np.float64)
    vol20_mat[:, :3] = 0.08  # high vol -> smaller inv-vol weight

    gate = np.full(n_days, 2, dtype=int)
    reb = list(range(5, n_days - 1, 5))

    # Backward-compatible default parity vs run_mcb_gated_slots
    ledger_default = csl.SlotPortfolioLedger(k=6)
    res_new = ledger_default.run_backtest(
        market, scores, gate, reb, n_days - 1, use_gate=True, max_decision_day=max(reb)
    )
    res_ref = e2.run_mcb_gated_slots(
        market,
        nrs.gated_plan(market, scores, 6, gate, True),
        reb,
        6,
        n_days - 1,
        mcb_tier=gate,
        enable_mcb=False,
        max_decision_day=max(reb),
    )
    assert np.max(np.abs(res_new["daily"]["ret"].to_numpy() - res_ref["daily"]["ret"].to_numpy())) < 1e-12

    # Sector cap=2 & inv_vol20 sizing check on single step_day
    ledger_e3 = csl.SlotPortfolioLedger(k=6, max_per_sector=2, sizing_mode="inv_vol20")
    st = csl.LedgerState(symbols=symbols, value=np.zeros(n_syms, dtype=np.float64))
    plan = ledger_e3.build_plan_from_arrays(market.liquid[5], scores[5], 2, True)
    ledger_e3.step_day(
        st,
        prev_close=market.close[5],
        day_open=market.open[6],
        day_close=market.close[6],
        traded=market.traded[6],
        one_up=market.one_up[6],
        one_down=market.one_down[6],
        side_cost=market.side_cost[6],
        is_rebalance=True,
        plan_tuple=plan,
        sector_ids=sector_ids,
        vol20_row=vol20_mat[5],
    )
    held_idx = np.flatnonzero(st.value > 0)
    assert len(held_idx) == 6
    assert int((sector_ids[held_idx] == 1).sum()) == 2
    assert st.cash >= -1e-9

    with pytest.raises(ValueError):
        csl.SlotPortfolioLedger(k=10, sizing_mode="bad_mode")
    with pytest.raises(ValueError):
        csl.SlotPortfolioLedger(k=10, max_per_sector=0)
    assert len(ew5.ENSEMBLES["W5_LIGHT_NOG32_SUPER_MINIC2"]) == 10


def test_check_sealed_readiness_exact_calendar_projection() -> None:
    import check_sealed_readiness as csr

    # Generate business days from 2026-09-25 through 2026-12-03
    bdays = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-09-25", "2026-12-03")]
    codes = ["000001", "000002", "000003", "000004"]
    rows = []
    for di, d_str in enumerate(bdays):
        for ci, code in enumerate(codes):
            # Keep 2026-11-30, 2026-12-02, 2026-12-03 above MA20 (active >= 30%),
            # and earlier Nov/Oct dates below MA20 (defensive < 30%).
            if d_str in ("2026-11-30", "2026-12-02", "2026-12-03"):
                close = 20.0 + di * 0.2
            elif d_str >= "2026-10-26":
                close = max(5.0, 15.0 - di * 0.15)
            else:
                close = 15.0
            rows.append({
                "code": code,
                "date": d_str,
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1000.0,
                "amount": close * 1000.0,
                "adj_factor": 1.0,
            })
    kline = pd.DataFrame(rows)
    shadow_st = {"shadow_completed_dates": [d for d in bdays if d >= "2026-10-26"], "shadow_missing_dates": []}
    res = csr.evaluate_readiness_from_kline(kline, shadow_st)
    assert res["zero_peek_enforced"] is True
    assert res["latest_market_date"] == "2026-12-03"
    assert res["prerequisites_ready"] is False
    proj = res["projection"]
    assert proj["pending_active_candidates"] == ["2026-11-30", "2026-12-02", "2026-12-03"]
    assert proj["additional_active_signal_days_needed"] == 5
    assert proj["optimistic_8th_active_signal_date"] == "2026-12-10"
    assert proj["earliest_possible_adjudication_date"] == "2026-12-24"
    assert proj["true_min_extra_trading_days_needed"] == 15


def test_dual_core_v21_micro36_and_shadow_basket() -> None:
    import serverless.dual_core_v2 as dcv2
    import shadow_v2_drill as sv2

    rng = np.random.default_rng(77)
    raw = np.zeros((8, 120, 6), dtype=np.float32)
    for i in range(8):
        px = 10.0 + i
        for t in range(120):
            c = max(1.0, px * (1.0 + float(rng.normal(0.0, 0.01))))
            raw[i, t] = [px, max(px, c) * 1.01, min(px, c) * 0.99, c, 1e5 + i * 1e3, c * 1e5]
            px = c

    f1 = dcv2.extract_36d_microstructure_batch(raw, normalize=True)
    raw_early_mut = raw.copy()
    raw_early_mut[:, :29, :] *= 3.0  # bars outside trailing 91 [-91:] must have 0 effect
    f2 = dcv2.extract_36d_microstructure_batch(raw_early_mut, normalize=True)
    assert f1.shape == (8, 36)
    assert np.isfinite(f1).all()
    assert float(np.max(np.abs(f1 - f2))) == 0.0

    # Batch request + fp16_b64 decode roundtrip
    bars = [
        {
            "timestamp": f"2026-06-{(t % 28) + 1:02d}",
            "open": float(raw[0, t, 0]),
            "high": float(raw[0, t, 1]),
            "low": float(raw[0, t, 2]),
            "close": float(raw[0, t, 3]),
            "volume": float(raw[0, t, 4]),
            "amount": float(raw[0, t, 5]),
        }
        for t in range(120)
    ]
    payload = {
        "items": [
            {"id": f"S{i}", "sector_id": i % 10, "size_percentile": 0.5, "history": bars}
            for i in range(4)
        ],
        "profiles": ["v21_micro36"],
        "return_features_fp16_b64": True,
    }
    eng = dcv2.DualCoreEngineV2()
    resp = eng.predict_v2_batch(payload)
    dec = sv2.decode_fp16_b64_matrix(resp["batch_features_fp16_b64"]["v21_micro36"], 4, 36)
    assert dec.shape == (4, 36)
    assert np.isfinite(dec).all()

    # Top10 sector-cap=2 & inv-vol basket builder
    codes = [f"{i:06d}" for i in range(20)]
    sec_ids = np.array([1 if i < 6 else i for i in range(20)], dtype=int)
    sec_lbls = [f"SEC_{s}" for s in sec_ids]
    scores = np.linspace(2.0, 0.1, 20)
    vol20 = np.full(20, 0.02)
    med_amt = np.full(20, 1e8)
    basket = sv2._build_top10_cap2_invvol_basket(codes, sec_ids, sec_lbls, scores, vol20, med_amt, target_exposure_ratio=0.5)
    assert len(basket) == 10
    assert sum(1 for b in basket if b["sector_id"] == 1) == 2
    assert abs(sum(b["target_weight"] for b in basket) - 0.5) < 1e-4


def test_pit_cutoff_guard_fwl_neutralize_and_g43_g44_causality() -> None:
    import export_pit_fundamentals_dataset as epf
    import eval_wave7_v21_micro_and_pit_study as ew7
    import g43_dualcore_micro36_v21_entry as g43
    import g44_pit_fundamental_veto_and_film_entry as g44

    ok_df = pd.DataFrame({
        "code": ["000001", "000002"],
        "pub_date": ["2026-08-30", "2026-10-23"],
        "stat_date": ["2026-06-30", "2026-09-30"],
    })
    assert len(epf.enforce_pit_cutoff_guard(ok_df)) == 2
    with pytest.raises(RuntimeError):
        epf.enforce_pit_cutoff_guard(pd.DataFrame({"code": ["000001"], "pub_date": ["2026-10-24"], "stat_date": ["2026-09-30"]}))
    with pytest.raises(RuntimeError):
        epf.enforce_pit_cutoff_guard(pd.DataFrame({"code": ["000001"], "pub_date": ["2026-10-23"], "stat_date": ["2026-12-31"]}))

    # FWL residualization orthogonality check
    rng = np.random.default_rng(123)
    n_obs = 120
    df_fwl = pd.DataFrame({
        "asof_date": ["2026-08-03"] * n_obs,
        "sector": [f"S{i % 4}" for i in range(n_obs)],
        "log_mcap": rng.normal(22.0, 1.0, size=n_obs),
        "rev10": rng.normal(0.0, 0.05, size=n_obs),
        "f1": rng.normal(0.0, 1.0, size=n_obs),
    })
    df_fwl["f1"] = df_fwl["f1"] + 2.0 * df_fwl["log_mcap"] - 3.0 * df_fwl["rev10"]
    x_n, _ = ew7._fwl_sector_size_rev10_neutralize(df_fwl, ["f1"], target_col=None)
    assert abs(np.corrcoef(x_n[:, 0], df_fwl["log_mcap"])[0, 1]) < 0.08
    assert abs(np.corrcoef(x_n[:, 0], df_fwl["rev10"])[0, 1]) < 0.08

    # G43 model forward shape check
    m43_d = g43.V21DualTailMLP()
    m43_x = g43.V21CrossStockTailNet()
    x43 = torch.randn(16, g43.IN_DIM)
    c43, f43, fl43 = m43_d(x43)
    assert c43.shape == (16,) and f43.shape == (16,) and fl43.shape == (16,)
    assert m43_x(x43).shape == (16,)

    # G44 model forward & PIT strict backward causality check
    m44_d = g44.PITFiLMDualTailMLP()
    m44_x = g44.PITCrossStockTailNet()
    x44 = torch.randn(16, g44.IN_DIM)
    c44, f44, fl44 = m44_d(x44)
    assert c44.shape == (16,) and f44.shape == (16,) and fl44.shape == (16,)
    assert m44_x(x44).shape == (16,)

    n_codes = 20
    codes = [f"{i:06d}" for i in range(n_codes)]
    closes = np.linspace(10.0, 30.0, n_codes)
    sec_np = np.array([i % 3 for i in range(n_codes)], dtype=np.int64)
    pct_np = np.linspace(0.1, 0.9, n_codes, dtype=np.float32)
    rev10_z = np.linspace(-1.0, 1.0, n_codes)

    base_days = np.array([int(pd.Timestamp("2026-04-20").as_unit("ns").value // 86_400_000_000_000)])
    fut_days = np.array([
        int(pd.Timestamp("2026-04-20").as_unit("ns").value // 86_400_000_000_000),
        int(pd.Timestamp("2026-07-03").as_unit("ns").value // 86_400_000_000_000),
    ])
    idx_clean = {c: (base_days, np.full((1, g44.N_PIT_RATIOS), float(i + 1))) for i, c in enumerate(codes)}
    idx_future = {
        c: (fut_days, np.vstack([np.full((1, g44.N_PIT_RATIOS), float(i + 1)), np.full((1, g44.N_PIT_RATIOS), 999.0)]))
        for i, c in enumerate(codes)
    }
    p1 = g44.extract_pit_neut_18d("2026-07-02", codes, closes, sec_np, pct_np, rev10_z, idx_clean)
    p2 = g44.extract_pit_neut_18d("2026-07-02", codes, closes, sec_np, pct_np, rev10_z, idx_future)
    assert p1.shape == (n_codes, 18)
    assert float(np.max(np.abs(p1 - p2))) == 0.0


def test_webui_shield_and_readiness_zero_peek(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if importlib.util.find_spec("flask") is None:
        pytest.skip("flask not installed in active Python environment")
    if importlib.util.find_spec("plotly") is None:
        plotly_stub = types.ModuleType("plotly")
        plotly_go = types.ModuleType("plotly.graph_objects")
        plotly_go.Figure = object
        plotly_stub.graph_objects = plotly_go
        monkeypatch.setitem(sys.modules, "plotly", plotly_stub)
        monkeypatch.setitem(sys.modules, "plotly.graph_objects", plotly_go)

    monkeypatch.setenv("KRONOS_SECRET_KEY", "test-wave7-secret")
    from webui import app as web_app

    web_app.configure_auth(web_app.app)

    shadow_root = tmp_path / "prediction_shadow"
    for dt, b20 in [("2026-11-27", 0.18), ("2026-11-30", 0.34), ("2026-12-01", 0.295), ("2026-12-02", 0.374), ("2026-12-03", 0.486)]:
        d_full = shadow_root / dt / "full_market"
        d_full.mkdir(parents=True)
        (d_full / "summary.json").write_text(json.dumps({
            "status": "complete",
            "prediction_count": 4500,
            "regime": {"breadth_ma20": b20},
        }), encoding="utf-8")
        # Poison ranking.csv that must NEVER be touched by /api/system/shield-and-readiness
        (d_full / "ranking.csv").write_text("CORRUPT_IF_READ", encoding="utf-8")

    v2_dir = shadow_root / "2026-12-02" / "v2_dual_core"
    v2_dir.mkdir(parents=True)
    (v2_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "eligible_count": 4500,
        "primary_signal": "W7_G40_G44_VETO10",
        "profiles": ["g39_compact", "g40_ftmini", "v21_micro36", "g44_pit_veto10"],
        "ensembles": ["W7_G40_G44_VETO10", "V21_G40_FTMINI_PLUS_MICRO36_10PCT"],
        "shield_status": {"G_HYBRID_MIN": 1},
        "pit_veto_status": {"enabled": True, "veto_rate_pct": 9.85},
    }), encoding="utf-8")

    rd_json = tmp_path / "readiness.json"
    rd_json.write_text(json.dumps({
        "zero_peek_enforced": True,
        "latest_market_date": "2026-12-03",
        "latest_market_breadth_ma20": 0.486,
        "prerequisites_ready": False,
        "progress": {"cum_normal_active_d10": 0, "earliest_possible_adjudication_date": "2026-12-24"},
        "projection": {"pending_active_candidates": ["2026-11-30", "2026-12-02", "2026-12-03"]},
    }), encoding="utf-8")

    monkeypatch.setattr(web_app, "DAILY_PREDICTION_ROOT", shadow_root)
    monkeypatch.setattr(web_app, "WEBUI_READINESS_JSON_PATH", rd_json)

    client = web_app.app.test_client()
    with client.session_transaction() as sess:
        sess[web_app.SESSION_USER_KEY] = "tester"
    resp = client.get("/api/system/shield-and-readiness")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["zero_peek_enforced"] is True
    assert body["shield"]["available"] is True
    assert body["readiness"]["progress"]["earliest_possible_adjudication_date"] == "2026-12-24"
    assert body["v2_canary"]["available"] is True
    assert body["v2_canary"]["latest"]["asof"] == "2026-12-02"
    assert body["v2_canary"]["latest"]["shield_tier"] == 1
    assert body["v2_canary"]["latest"]["primary_signal"] == "W7_G40_G44_VETO10"
    assert body["v2_canary"]["latest"]["pit_veto_enabled"] is True

    # Verify read-only V2 shadow endpoints (/api/v2-shadow/dates and /api/v2-shadow)
    (v2_dir / "ranking_v2.csv").write_text(
        "rank_primary,code,sector_label,size_percentile,vol20,med_amt_20d,primary_score,rank_percentile_primary,p_g44_pit_neut_ridge,p_g44_pit_veto_mask\n"
        "1,sh.600022,C31黑色金属,0.75,0.021,120000000,0.985,0.999,0.62,0.0\n"
        "2,sz.002662,C36汽车制造业,0.60,0.025,95000000,0.972,0.990,0.18,0.0\n"
        "3,sz.000001,J66货币金融,0.95,0.015,500000000,-0.210,0.050,-1.85,1.0\n",
        encoding="utf-8",
    )
    (v2_dir / "top10_cap2_invvol.json").write_text(json.dumps({
        "schema_version": 2,
        "asof": "2026-12-02",
        "primary_signal": "W7_G40_G44_VETO10",
        "exec_rule": "CAP2_INVVOL_STEP5_K10",
        "max_per_sector": 2,
        "sizing_mode": "inv_vol20",
        "top10": [
            {
                "rank": 1,
                "code": "sh.600022",
                "sector_id": 12,
                "sector_label": "C31黑色金属",
                "score": 0.985,
                "vol20": 0.021,
                "weight_inv_vol_unscaled": 0.55,
                "target_weight": 0.275,
                "pit_vetoed": False,
                "pit_neut_ridge": 0.62,
            },
        ],
    }), encoding="utf-8")

    r_dates = client.get("/api/v2-shadow/dates")
    assert r_dates.status_code == 200
    d_body = r_dates.get_json()
    assert d_body["latest"] == "2026-12-02"
    assert len(d_body["dates"]) == 1

    r_v2 = client.get("/api/v2-shadow?asof=2026-12-02")
    assert r_v2.status_code == 200
    v2_body = r_v2.get_json()
    assert v2_body["primary_signal"] == "W7_G40_G44_VETO10"
    assert len(v2_body["top10"]) == 1
    assert v2_body["top10"][0]["code"] == "sh.600022"
    assert v2_body["total"] == 3
    assert v2_body["rows"][2]["pit_vetoed"] is True

    r_v2_noveto = client.get("/api/v2-shadow?asof=2026-12-02&exclude_veto=1")
    assert r_v2_noveto.status_code == 200
    assert r_v2_noveto.get_json()["total"] == 2
    assert all(not r["pit_vetoed"] for r in r_v2_noveto.get_json()["rows"])

    r_v2_pool = client.get("/api/v2-shadow?asof=2026-12-02&pool=600022,000001")
    assert r_v2_pool.status_code == 200
    pool_rows = r_v2_pool.get_json()["rows"]
    assert len(pool_rows) == 2
    assert {r["code"] for r in pool_rows} == {"sh.600022", "sz.000001"}

    r_v2_size = client.get("/api/v2-shadow?asof=2026-12-02&size_group=large")
    assert r_v2_size.status_code == 200
    assert r_v2_size.get_json()["total"] == 1
    assert r_v2_size.get_json()["rows"][0]["code"] == "sz.000001"


def test_shadow_v2_g44_pit_veto_parity_causality_and_basket() -> None:
    import g44_pit_fundamental_veto_and_film_entry as g44
    import shadow_v2_drill as sv2

    assert sv2.DEFAULT_G44_VETO_HEADS.is_file()
    assert sv2.PIT_VETO_RAW_COLS == g44.RAW_PIT_COLS

    rng = np.random.default_rng(20261207)
    n_codes = 40
    codes_plain = [f"{i:06d}" for i in range(n_codes)]
    codes_prefixed = [f"{'sh' if i % 2 == 0 else 'sz'}.{c}" for i, c in enumerate(codes_plain)]
    closes = np.linspace(8.0, 50.0, n_codes)
    sec_np = np.array([i % 5 for i in range(n_codes)], dtype=np.int64)
    pct_np = np.linspace(0.05, 0.95, n_codes, dtype=np.float32)
    rev10_z = rng.normal(0.0, 1.0, size=n_codes)

    rows = []
    for i, c in enumerate(codes_plain[:-2]):  # leave 2 missing to verify valid_mask handling
        vals = rng.normal(0.1, 0.5, size=len(sv2.PIT_VETO_RAW_COLS))
        vals[13] = float(rng.uniform(0.1, 0.9))  # liability_to_asset
        rec = {"code": c, "pub_date": "2026-08-25", "stat_date": "2026-06-30"}
        for col, v in zip(sv2.PIT_VETO_RAW_COLS, vals):
            rec[col] = float(v)
        rows.append(rec)
    pit_df = pd.DataFrame(rows)

    # Strict causal cutoff guard must reject future pub_date / stat_date
    pit_bad = pd.concat(
        [pit_df, pd.DataFrame([{**rows[0], "pub_date": "2026-10-25", "stat_date": "2026-09-30"}])],
        ignore_index=True,
    )
    with pytest.raises(RuntimeError):
        sv2.build_pit_index_from_df(pit_bad, asof_cutoff="2026-10-23")

    pit_idx, meta = sv2.build_pit_index_from_df(pit_df, asof_cutoff="2026-10-23")
    assert meta["unique_codes"] == n_codes - 2
    assert meta["max_pub_date"] == "2026-08-25"

    # Exact bit-level parity vs g44_pit_fundamental_veto_and_film_entry.extract_pit_neut_18d
    p_shadow, valid_mask = sv2.extract_pit_neut_18d_causal(
        "2026-10-23", codes_prefixed, closes, sec_np, pct_np, rev10_z, pit_idx
    )
    p_ref = g44.extract_pit_neut_18d("2026-10-23", codes_plain, closes, sec_np, pct_np, rev10_z, pit_idx)
    assert float(np.max(np.abs(p_shadow - p_ref))) == 0.0
    assert int(valid_mask.sum()) == n_codes - 2

    res = sv2.compute_g44_pit_veto_signals(
        "2026-10-23", codes_prefixed, closes, sec_np, pct_np, rev10_z, pit_idx, sv2.DEFAULT_G44_VETO_HEADS
    )
    veto_mask = res["p_g44_pit_veto_mask"]
    assert res["valid_count"] == n_codes - 2
    assert 1 <= res["veto_count"] <= 5
    # Missing-PIT symbols must NEVER be vetoed
    assert veto_mask[-1] == 0.0 and veto_mask[-2] == 0.0

    # Vetoed top-ranked stocks must be demoted and excluded from Top-10 basket
    base_scores = np.linspace(5.0, 1.0, n_codes)
    vetoed_indices = np.flatnonzero(veto_mask > 0.5)
    base_scores[vetoed_indices] = 99.0  # force vetoed stocks to top of raw signal
    vetoed_scores = sv2.apply_pit_veto_to_score(base_scores, veto_mask)
    assert float(vetoed_scores[vetoed_indices].max()) <= 0.0

    basket = sv2._build_top10_cap2_invvol_basket(
        codes_prefixed,
        sec_np,
        [f"SEC_{s}" for s in sec_np],
        vetoed_scores,
        np.full(n_codes, 0.02),
        np.full(n_codes, 1e8),
        target_exposure_ratio=1.0,
        pit_veto_mask=veto_mask,
        pit_neut_ridge=res["p_g44_pit_neut_ridge"],
    )
    assert len(basket) == 10
    vetoed_code_set = {codes_prefixed[i] for i in vetoed_indices}
    assert not any(item["code"] in vetoed_code_set for item in basket)
    assert all(item["pit_vetoed"] is False for item in basket)

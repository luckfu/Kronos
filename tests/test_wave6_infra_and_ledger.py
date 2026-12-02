"""Unit and parity regression suite for Wave 6 infrastructure, Vault, Zero-Peek Gatekeeper, Causal Shield Ledger, and G41-G42."""
from __future__ import annotations

import ast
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
for _p in (ROOT, ROOT / "finetune" / "gpu_alpha", ROOT / "finetune" / "oos_eval" / "base_clean_sealed_oos", ROOT / "deploy" / "oracle-kronos"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

for _mod in ("sklearn", "sklearn.linear_model", "xgboost"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        if _mod == "sklearn.linear_model":
            _m.Ridge = object
        if _mod == "xgboost":
            _m.XGBRegressor = object
        sys.modules[_mod] = _m


def test_check_sealed_readiness_ast_and_runtime_zero_peek(tmp_path: Path) -> None:
    src_path = ROOT / "finetune" / "gpu_alpha" / "check_sealed_readiness.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    # Verify check_sealed_readiness NEVER imports evaluate_horizon_scope or main from eval_sealed_review_dec
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "eval_sealed_review_dec" in node.module:
            imported_names.update(alias.name for alias in node.names)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("read_csv", "read_json"):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    assert "ranking" not in arg.value and "predictions" not in arg.value
    assert "evaluate_horizon_scope" not in imported_names
    assert "main" not in imported_names

    import check_sealed_readiness as csr

    # Create mock shadow dir with poisoned ranking.csv/predictions.jsonl directories that would crash if opened as files
    dates = pd.bdate_range("2026-09-25", "2026-11-30").strftime("%Y-%m-%d").tolist()
    shadow_root = tmp_path / "shadow"
    for d in dates:
        if d >= "2026-10-26":
            fm = shadow_root / d / "full_market"
            fm.mkdir(parents=True, exist_ok=True)
            (fm / "summary.json").write_text(
                json.dumps({"status": "complete", "prediction_count": 4300, "regime": {"breadth_ma20": 0.42}}),
                encoding="utf-8",
            )
            (fm / "ranking.csv").mkdir()
            (fm / "predictions.jsonl").mkdir()

    # Build deterministic synthetic kline (close rising gently)
    rows = []
    for sym_i, code in enumerate(["000001.SZ", "000002.SZ", "600000.SH"]):
        for ti, d_str in enumerate(dates):
            px = 10.0 + 0.05 * ti + sym_i
            rows.append({"code": code, "date": d_str, "close": px, "adj_factor": 1.0, "adj_close": px})
    kline = pd.DataFrame(rows)

    sig_dates = [d for d in dates if d >= "2026-10-26"]
    st = csr.read_shadow_completion_statuses(shadow_root, sig_dates)
    assert st["shadow_missing_dates"] == []
    assert len(st["shadow_completed_dates"]) == len(sig_dates)

    rep = csr.evaluate_readiness_from_kline(kline, st)
    assert rep["zero_peek_enforced"] is True
    assert rep["latest_market_date"] == "2026-11-30"
    assert rep["progress"]["cum_matured_d10"] == len([d for d in sig_dates if dates.index(d) + 10 < len(dates)])
    assert rep["checks"]["shadow_complete_for_matured_cum"] is True


def test_frozen_weights_vault_staging_and_live_manifest(tmp_path: Path) -> None:
    import pack_frozen_weights_vault as vault

    # 1. Synthetic isolated staging + poison exclusion test
    repo = tmp_path / "repo"
    (repo / "deploy" / "oracle-kronos").mkdir(parents=True)
    np.save(repo / "deploy" / "oracle-kronos" / "head_val_alpha1e4.npy", np.ones(512, dtype=np.float32))
    for g in range(25, 41):
        d = repo / "scratch" / f"gpu_alpha_g{g}_out"
        d.mkdir(parents=True)
        np.savez(d / f"g{g}_heads.npz", w=np.zeros(4, dtype=np.float32))
        (d / f"g{g}_summary.json").write_text("{}", encoding="utf-8")
        # Poison files that MUST be skipped by discover_clean_weight_sources
        (d / f"oos_g{g}_scores.csv.gz").write_bytes(b"secret_oos")
        (d / "predictions.jsonl").write_text("{}", encoding="utf-8")
        (d / "run.log").write_text("log", encoding="utf-8")

    st_dir = tmp_path / "vault_stage"
    man_path = tmp_path / "manifest.json"
    man = vault.stage_frozen_vault(repo_root=repo, stage_dir=st_dir, manifest_path=man_path)
    assert man["file_count"] == 1 + 16 * 2
    v_res = vault.verify_manifest(man_path, st_dir)
    assert v_res["verified_files"] == man["file_count"]

    # 2. Verify live repo vault manifest if staged on disk
    live_man = ROOT / "finetune" / "reports" / "20261130_frozen_weights_vault_manifest.json"
    live_stage = ROOT / "scratch" / "frozen_weights_vault_w2w5"
    if live_man.is_file() and live_stage.is_dir():
        live_v = vault.verify_manifest(live_man, live_stage)
        assert live_v["verified_files"] >= 60


def test_dual_core_v2_schema_extractor_and_shadow_parity(tmp_path: Path) -> None:
    from serverless.dual_core_v2 import DualCoreEngineV2, MAX_BATCH_SIZE_V2, PROFILE_DIMS, parse_v2_batch_request
    import shadow_v2_drill as sv2

    # Valid V2 payload parsing
    bars = [
        {
            "timestamp": f"2026-01-{(t % 28) + 1:02d}",
            "open": 10.0,
            "high": 10.2,
            "low": 9.8,
            "close": 10.1,
            "volume": 1000.0,
            "amount": 10100.0,
        }
        for t in range(120)
    ]
    payload = {
        "items": [
            {"id": "000001.SZ", "sector_id": 12, "size_percentile": 0.65, "history": bars, "c2_pred_d10": 0.03},
            {"id": "600000.SH", "sector_id": 3, "size_percentile": 0.90, "history": bars, "c2_pred_d10": -0.01},
        ],
        "profiles": ["g39_compact"],
        "compute_cross_section_fusion": True,
    }
    items, opts = parse_v2_batch_request(payload)
    assert len(items) == 2 and opts["schema_version"] == 2

    # Reject > MAX_BATCH_SIZE_V2 or invalid history length
    with pytest.raises(ValueError):
        parse_v2_batch_request({"items": [payload["items"][0]] * (MAX_BATCH_SIZE_V2 + 1)})
    bad_item = dict(payload["items"][0], history=bars[:100])
    with pytest.raises(ValueError):
        parse_v2_batch_request({"items": [bad_item]})

    # Deterministic extractor parity (<1e-5) with mock deterministic module
    class _StubCompactExt:
        def extract_batch(self, raw_b, st_b, sec_b, pct_b):
            rng = np.random.default_rng(123)
            base = np.column_stack([raw_b[:, -1, :], st_b[:, -1, :]]).astype(np.float32)
            proj = torch.from_numpy(rng.normal(0.0, 0.1, size=(base.shape[1], PROFILE_DIMS["g39_compact"])).astype(np.float32))
            return torch.from_numpy(base) @ proj

    stub = _StubCompactExt()
    w39 = np.ones(PROFILE_DIMS["g39_compact"], dtype=np.float32) * 0.01
    eng = DualCoreEngineV2(
        extractors={"g39_compact": stub},
        linear_heads={"g39/mc2_fwd5_10": w39},
    )
    out1 = eng.predict_v2_batch(payload)
    out2 = eng.predict_v2_batch(payload)
    for r1, r2 in zip(out1["results"], out2["results"]):
        assert abs(r1["pillar_scores"]["p_g39_minic2_ridge_fwd5_10"] - r2["pillar_scores"]["p_g39_minic2_ridge_fwd5_10"]) < 1e-6

    # Shadow V2 safety checks: refuse full_market & sealed dates > 2026-10-23
    with pytest.raises(RuntimeError):
        sv2.resolve_v2_output_dir(tmp_path / "full_market", "2026-10-23")
    with pytest.raises(RuntimeError):
        sv2.run_offline_parity_check("2026-10-26", repo_root=ROOT, output_root=tmp_path)


def test_slot_portfolio_ledger_exact_parity_lt_1e12() -> None:
    import eval_no_g32_and_midcycle_shield as e2
    import nonpv_and_regime_study as nrs
    from causal_shield_ledger import CausalRegimeShield, SlotPortfolioLedger

    rng = np.random.default_rng(20261130)
    n_days, n_syms = 18, 16
    dates = pd.bdate_range("2026-08-03", periods=n_days).strftime("%Y-%m-%d").tolist()
    symbols = [f"{i:06d}.SZ" for i in range(n_syms)]

    close = np.full((n_days, n_syms), 10.0)
    open_ = np.full((n_days, n_syms), 10.0)
    for t in range(1, n_days):
        rets = rng.normal(0.0, 0.02, size=n_syms)
        open_[t] = close[t - 1] * (1.0 + rng.normal(0.0, 0.005, size=n_syms))
        close[t] = open_[t] * (1.0 + rets)

    traded = np.ones((n_days, n_syms), dtype=bool)
    one_up = np.zeros((n_days, n_syms), dtype=bool)
    one_down = np.zeros((n_days, n_syms), dtype=bool)
    # Inject halt, one-word limit-up buy lock, and one-word limit-down sell lock
    traded[4, 2] = False
    one_up[6, 1] = True
    one_down[8, 0] = True
    one_down[11, 3] = True

    liquid = traded.copy()
    side_cost = np.full((n_days, n_syms), 0.00175)
    scores = rng.normal(0.0, 1.0, size=(n_days, n_syms))
    scores[5, 4] = np.nan  # Missing prediction day -> keep rule

    mock_market = SimpleNamespace(
        dates=dates,
        symbols=symbols,
        open=open_,
        close=close,
        traded=traded,
        one_up=one_up,
        one_down=one_down,
        liquid=liquid,
        side_cost=side_cost,
    )
    gate_scores = np.array([2, 2, 2, 1, 1, 2, 2, 1, 1, 0, 1, 2, 2, 2, 1, 2, 2, 2], dtype=int)
    mcb_tier = np.array([2, 2, 2, 2, 2, 1, 1, 0, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2], dtype=int)
    reb_days = [0, 5, 10]
    last_day = n_days - 1

    ledger = SlotPortfolioLedger(k=4, keep_fraction=0.30, extra_side_cost=0.001)
    for enable_mcb in (False, True):
        ref = e2.run_mcb_gated_slots(
            mock_market,
            nrs.gated_plan(mock_market, scores, 4, gate_scores, True),
            reb_days,
            4,
            last_day,
            mcb_tier=mcb_tier,
            enable_mcb=enable_mcb,
            max_decision_day=last_day - 1,
            extra_side_cost=0.001,
        )
        got = ledger.run_backtest(
            mock_market,
            scores,
            gate_scores,
            reb_days,
            last_day,
            use_gate=True,
            mcb_tier=mcb_tier,
            enable_mcb=enable_mcb,
            max_decision_day=last_day - 1,
        )
        diff = float(np.max(np.abs(got["daily"]["ret"].to_numpy() - ref["daily"]["ret"].to_numpy())))
        assert diff < 1e-12, f"enable_mcb={enable_mcb} return max diff {diff}"
        assert got["orders"] == ref["orders"]
        assert got["mcb_triggers"] == ref["mcb_triggers"]
        assert got["mcb_sells"] == ref["mcb_sells"]
        assert got["cash_rebalances"] == ref["cash_rebalances"]

    # Check CausalRegimeShield as-of helper
    b_s = pd.Series([0.50, 0.48, 0.42, 0.38, 0.34, 0.27], index=dates[:6])
    sig = CausalRegimeShield.decide_asof_tier(b_s, p_crash_hazard=0.72)
    assert sig["G_BREADTH"] == 0 and sig["MCB_PANIC_TIER"] == 0 and sig["target_exposure_ratio"] == 0.0


def test_g41_g42_bundles_and_strict_causality() -> None:
    import g41_rolling_recalibration_sop_entry as g41
    import g42_hetero_chronos_micro_entry as g42
    import push_g41
    import push_g42

    # Verify dry-run bundle builds & Python compilation succeed cleanly
    meta41 = push_g41.push_kernel(
        owner="wynstonliu", slug=push_g41.SLUG, title=push_g41.TITLE, datasets=push_g41.DATASETS,
        entry_filename="g41_rolling_recalibration_sop_entry.py", work_tag="g41",
        extra_gpu_files=["wave4_common.py", "g39_tailshield_fwd_light_distill_entry.py"],
        push=False,
    )
    meta42 = push_g42.push_kernel(
        owner="user281434", slug=push_g42.SLUG, title=push_g42.TITLE, datasets=push_g42.DATASETS,
        entry_filename="g42_hetero_chronos_micro_entry.py", work_tag="g42",
        extra_gpu_files=["wave4_common.py", "g39_tailshield_fwd_light_distill_entry.py"],
        push=False,
    )
    assert meta41["bundle_bytes"] > 50_000 and meta42["bundle_bytes"] > 50_000

    # Verify exponential decay half-life math & monotonicity
    assert g41.exp_hl_weight("2026-08-26", "2026-08-26", "90") == 1.0
    assert g41.exp_hl_weight("2025-01-01", "2026-08-26", "inf") == 1.0
    w_90 = g41.exp_hl_weight("2026-03-01", "2026-08-26", "90")
    w_180 = g41.exp_hl_weight("2026-03-01", "2026-08-26", "180")
    assert 0.0 < w_90 < w_180 < 1.0

    # Verify G42 36d microstructure causality: future shock at ti+1..ti+10 causes 0.0 diff at ti!
    rng = np.random.default_rng(99)
    n_syms, n_bars, ti = 12, 120, 100
    sym_clean = []
    sym_future_shock = []
    for _ in range(n_syms):
        c = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n_bars)))
        o = c * (1.0 + rng.normal(0.0, 0.004, size=n_bars))
        h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=n_bars)))
        lo = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=n_bars)))
        v = rng.uniform(1e5, 1e6, size=n_bars)
        a = v * c
        arr1 = np.column_stack([o, h, lo, c, v, a]).astype(np.float32)
        arr2 = arr1.copy()
        arr2[ti + 1 :] *= 3.5  # Severe post-decision future shock
        sym_clean.append((arr1, None))
        sym_future_shock.append((arr2, None))

    s_idx = np.arange(n_syms, dtype=np.int32)
    t_idx = np.full(n_syms, ti, dtype=np.int32)
    ctx_dummy = np.zeros((n_syms, 14), dtype=np.float32)
    f1 = g42.extract_36d_microstructure(sym_clean, s_idx, t_idx, ctx_dummy)
    f2 = g42.extract_36d_microstructure(sym_future_shock, s_idx, t_idx, ctx_dummy)
    assert f1.shape == (n_syms, 36)
    assert np.max(np.abs(f1 - f2)) == 0.0


def test_eval_wave6_orthogonality_and_sop_synthetic() -> None:
    import eval_wave6_orthogonality_and_sop as ew6

    rng = np.random.default_rng(7)
    dates = ["2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18"]
    syms = [f"{i:06d}.SZ" for i in range(18)]

    raw_rows, c2_rows, g41_rows, g42_rows = [], [], [], []
    # Build >20 earlier dates so rolling(20) med_amt_20d & rev10 are finite in Seg B
    hist_dates = pd.bdate_range("2026-08-10", periods=30).strftime("%Y-%m-%d").tolist()
    for si, sym in enumerate(syms):
        for ti, d in enumerate(hist_dates):
            px = 10.0 + 0.02 * ti + 0.1 * si
            raw_rows.append({"symbol": sym, "date": d, "close": px, "volume": 1e5, "amount": 1e8})

    for d in dates:
        for si, sym in enumerate(syms):
            ident = f"{sym}_{d}"
            sig = rng.normal(0.0, 1.0)
            sig_g42 = rng.normal(0.0, 1.0)
            y = 0.02 * sig + 0.01 * sig_g42 + rng.normal(0.0, 0.05)
            c2_rows.append({
                "identity": ident,
                "symbol": sym,
                "asof_date": d,
                "sector": si % 4,
                "size_decile": (si % 5) + 1,
                "predicted_return_d10": sig,
                "actual_return_d10": y,
                "rev10": 0.01 * si,
                "med_amt_20d": 1e8,
                "p_g39_minic2_mlp_cont_shield": sig + rng.normal(0.0, 0.2),
                "p_g40_ftmini_l45_e2e": sig + rng.normal(0.0, 0.2),
                "W5_LIGHT_NOG32_SUPER_MINIC2": sig,
                "W5_NOG32_CRASH_SHIELD_APEX": sig,
            })
            g41_rows.append({
                "identity": ident,
                "symbol": sym,
                "asof_date": d,
                "p_g41_frozen_0702_nowhipsaw": sig,
                "p_g41_frozen_0702_fwd5_10": sig,
                "p_g41_frozen_0702_mlp_cvar": sig,
                "p_g41_frozen_0702_mlp_fwd": sig,
                "p_g41_frozen_0702_lgbm": sig,
                "p_g41_recal_0826_hl180_nowhipsaw": sig + 0.25 * sig_g42,
                "p_g41_recal_0826_hl180_fwd5_10": sig + 0.25 * sig_g42,
                "p_g41_recal_0826_hl180_mlp_cvar": sig + 0.25 * sig_g42,
                "p_g41_recal_0826_hl180_mlp_fwd": sig + 0.25 * sig_g42,
                "p_g41_recal_0826_hl180_lgbm": sig + 0.25 * sig_g42,
            })
            g42_rows.append({
                "identity": ident,
                "symbol": sym,
                "asof_date": d,
                "p_g42_chronos_cvar": sig_g42,
                "p_g42_micro_cvar": sig_g42 * 0.9,
                "p_g42_joint_nowhipsaw": sig_g42,
                "p_g42_dual_cont_shield": sig_g42,
                "p_g42_xstock_tail": sig_g42,
                "p_g42_lgbm_cvar": sig_g42,
            })

    raw_df = pd.DataFrame(raw_rows)
    c2_df = pd.DataFrame(c2_rows)
    g41_res = ew6.evaluate_g41_segb(pd.DataFrame(g41_rows), c2_df, raw_df, {"part_a_walkforward": {"Q3_25": {}}})
    assert "G41_FROZEN_0702_ENS" in g41_res["segb_cross_section"]
    assert "G41_RECAL_0826_HL180_ENS" in g41_res["segb_cross_section"]

    g42_res = ew6.evaluate_g42_orthogonality_and_blends(c2_df, pd.DataFrame(g42_rows), None, None, run_portfolio=False)
    assert "G42_HETERO_ENS" in g42_res["cross_section"]
    assert "W5_NOG32_CRASH_SHIELD_APEX_PLUS_G42_10PCT" in g42_res["cross_section"]
    assert abs(g42_res["rank_correlation_matrix"]["G42_HETERO_ENS"]["W5_NOG32_CRASH_SHIELD_APEX"]) < 0.6


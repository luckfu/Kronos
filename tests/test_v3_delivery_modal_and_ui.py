"""Unit & contract tests for the 2027-01 V3 Modal GPU Delivery & Dual-Method Web UI refactor."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_v3_push_pull_client_has_zero_local_model_imports() -> None:
    """Verify Oracle push/pull client strictly avoids any local ML runtime or weight loading."""
    src_path = ROOT / "deploy" / "oracle-kronos" / "v3_push_pull_drill.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))

    forbidden_modules = {"torch", "lightgbm", "xgboost", "catboost", "sklearn", "safetensors", "model"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert imported.isdisjoint(forbidden_modules), f"Forbidden local ML imports found: {imported & forbidden_modules}"
    assert "/predict-v3" in src


def test_modal_v3_app_contract_and_13_frozen_weights_present() -> None:
    """Verify Modal T4 GPU deployment script and all 13 frozen weights exist for image baking."""
    modal_path = ROOT / "deploy" / "modal" / "modal_app_v3_delivery.py"
    src = modal_path.read_text(encoding="utf-8")
    ast.parse(src, filename=str(modal_path))

    assert 'APP_NAME = "kronos-v3-delivery-inference"' in src
    assert 'gpu="T4"' in src
    assert '"/predict-v3"' in src
    assert '"/fuse-c2-enhanced"' in src
    assert '"/health"' in src

    g62_dir = ROOT / "scratch" / "gpu_alpha_g62_out"
    required_g62 = [
        "g62_models.pt",
        "g62_summary.json",
        "g62_cb_cvar10.cbm",
        "g62_cb_nowhip10.cbm",
        "g62_cb_d1_cvar.cbm",
        "g62_xgb_cvar10_l2.ubj",
        "g62_xgb_cvar10_huber.ubj",
        "g62_xgb_d1_cvar.ubj",
        "g62_lgb_cvar10_l2.txt",
        "g62_lgb_cvar10_huber.txt",
        "g62_lgb_d1_cvar.txt",
    ]
    for fn in required_g62:
        assert (g62_dir / fn).is_file(), f"Missing G62 frozen weight: {fn}"
    assert (ROOT / "deploy" / "oracle-kronos" / "g44_pit_veto_heads.npz").is_file()
    assert (ROOT / "deploy" / "oracle-kronos" / "head_val_alpha1e4.npy").is_file()


def test_v3_serverless_pure_helpers_codec_shield_and_basket() -> None:
    """Verify zlib+b64 tensor transport, G_BREADTH shield, PIT veto, and unit-safe Top-10 basket."""
    from serverless import v3_delivery as v3

    arr = np.linspace(-2.5, 3.5, 24 * 120 * 6, dtype=np.float32).reshape(24, 120, 6)
    packed = v3.encode_f32_zlib_b64(arr)
    unpacked = v3.decode_f32_zlib_b64(packed, (24, 120, 6), compressed=True)
    assert np.allclose(arr, unpacked)

    sh0 = v3.compute_g_breadth_shield_status("2026-12-28", {"2026-12-25": 0.24, "2026-12-28": 0.2226})
    assert sh0["G_BREADTH"] == 0
    assert sh0["target_exposure_ratio"] == 0.0

    sh1 = v3.compute_g_breadth_shield_status("2027-01-06", {"2027-01-06": 0.36})
    assert sh1["G_BREADTH"] == 1
    assert sh1["target_exposure_ratio"] == 0.5

    sh2 = v3.compute_g_breadth_shield_status("2027-01-15", {"2027-01-15": 0.52})
    assert sh2["G_BREADTH"] == 2
    assert sh2["target_exposure_ratio"] == 1.0

    # Verify thousand-CNY (`千元`) amount normalization enforces ADV20 >= 50M CNY (`50,000 千元`)
    n = 30
    codes = [f"sh.600{i:03d}" for i in range(n)]
    sec_ids = np.array([i % 6 for i in range(n)], dtype=np.int64)
    sec_lbls = [f"C3{i % 6}行业" for i in range(n)]
    scores = np.linspace(1.0, 0.1, n)
    vol20 = np.full(n, 0.02)
    med_amt_kcny = np.full(n, 120_000.0)  # 120M CNY in thousand-CNY units
    med_amt_kcny[0] = 15_000.0  # 15M CNY (< 50M CNY floor -> must be skipped!)
    veto_mask = np.zeros(n)
    veto_mask[1] = 1.0  # Vetoed -> must be skipped!

    basket = v3.build_top10_cap2_invvol_basket(
        codes,
        sec_ids,
        sec_lbls,
        scores,
        vol20,
        med_amt_kcny,
        target_exposure_ratio=0.5,
        pit_veto_mask=veto_mask,
    )
    picked = [b["code"] for b in basket]
    assert len(basket) == 10
    assert "sh.600000" not in picked  # illiquid (<50M CNY) excluded
    assert "sh.600001" not in picked  # G44 vetoed excluded
    assert pytest.approx(sum(b["weight_inv_vol_unscaled"] for b in basket), abs=1e-4) == 1.0
    assert pytest.approx(sum(b["target_weight"] for b in basket), abs=1e-4) == 0.5


def test_frontend_template_exposes_strictly_two_prediction_methods() -> None:
    """Verify frontend UI strictly retains only `V3 正式交付版` and `C2 预测增强版`."""
    tpl = (ROOT / "webui" / "templates" / "daily_rankings.html").read_text(encoding="utf-8")

    assert "V3 正式交付版" in tpl
    assert "C2 预测增强版" in tpl
    assert 'data-method="v3"' in tpl
    assert 'data-method="c2_enhanced"' in tpl
    # Only ONE unified topbar method switcher (no duplicate card-level V3/C2 switchers)
    assert len(re.findall(r'<button[^>]+data-method="v3"', tpl)) == 1
    assert len(re.findall(r'<button[^>]+data-method="c2_enhanced"', tpl)) == 1
    assert 'id="today-strategy-seg"' not in tpl
    assert 'id="consensus-method"' not in tpl

    # Retired transitional V2 Dual-Core & pure raw C2 toggles must be completely absent
    assert "V2 双核风控版" not in tpl
    assert "V1 原版 C2" not in tpl
    assert 'data-mode="v1_c2"' not in tpl
    assert 'data-strategy="v2"' not in tpl


def test_webui_v3_delivery_and_dual_method_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Flask `/api/v3-delivery`, V3 consensus, V3-only detail drawer, and zero-peek cockpit."""
    import importlib.util
    import types

    if importlib.util.find_spec("flask") is None:
        pytest.skip("flask not installed in active Python environment")
    if importlib.util.find_spec("plotly") is None:
        plotly_stub = types.ModuleType("plotly")
        plotly_go = types.ModuleType("plotly.graph_objects")
        plotly_io = types.ModuleType("plotly.io")
        plotly_sub = types.ModuleType("plotly.subplots")
        plotly_go.Figure = object
        plotly_sub.make_subplots = lambda *a, **kw: None
        plotly_stub.graph_objects = plotly_go
        plotly_stub.io = plotly_io
        monkeypatch.setitem(sys.modules, "plotly", plotly_stub)
        monkeypatch.setitem(sys.modules, "plotly.graph_objects", plotly_go)
        monkeypatch.setitem(sys.modules, "plotly.io", plotly_io)
        monkeypatch.setitem(sys.modules, "plotly.subplots", plotly_sub)

    from webui import app as web_app

    monkeypatch.setattr(web_app, "DAILY_PREDICTION_ROOT", tmp_path)
    monkeypatch.setattr(
        web_app,
        "_fetch_ranking_history_remote",
        lambda *args, **kwargs: (pd.DataFrame(columns=web_app.MARKET_DATA_COLUMNS), None),
    )
    monkeypatch.setattr(web_app, "query_remote_stock_name", lambda symbol, **kwargs: {"sh.600519": "贵州茅台", "sz.000858": "五粮液"}.get(symbol))

    # Populate 2 V3-only dates (simulating V3 finishing on Modal GPU before C2 finishes)
    for dt, rk_519 in [("2026-12-25", 2), ("2026-12-28", 1)]:
        v3_dir = tmp_path / dt / "v3_delivery"
        v3_dir.mkdir(parents=True)
        (v3_dir / "summary.json").write_text(json.dumps({
            "schema_version": 3,
            "status": "complete",
            "asof": dt,
            "eligible_count": 3,
            "primary_signal": "G62_FULL_G44_VETO10",
            "active_backbone": "G62_FULL",
            "shield_status": {"G_BREADTH": 1, "breadth_ma20": 0.36, "target_exposure_ratio": 0.5},
            "pit_veto_status": {"enabled": True, "veto_count": 1, "veto_rate_pct": 10.0, "valid_ratio": 1.0},
        }), encoding="utf-8")
        pd.DataFrame([
            {
                "asof": dt, "rank_primary": rk_519, "code": "sh.600519", "sector_id": 15,
                "sector_label": "C15酒、饮料", "size_percentile": 0.99, "close": 1520.0,
                "vol20": 0.014, "med_amt_20d": 450000.0, "primary_score": 0.98,
                "rank_percentile_primary": 0.99, "rank_backup": 1,
                "p_g44_pit_neut_ridge": 1.25, "p_g44_pit_veto_mask": 0.0,
            },
            {
                "asof": dt, "rank_primary": 3 - rk_519, "code": "sz.000858", "sector_id": 15,
                "sector_label": "C15酒、饮料", "size_percentile": 0.95, "close": 138.0,
                "vol20": 0.018, "med_amt_20d": 310000.0, "primary_score": 0.95,
                "rank_percentile_primary": 0.92, "rank_backup": 2,
                "p_g44_pit_neut_ridge": 0.85, "p_g44_pit_veto_mask": 0.0,
            },
            {
                "asof": dt, "rank_primary": 3, "code": "sz.000001", "sector_id": 66,
                "sector_label": "J66货币金融", "size_percentile": 0.90, "close": 11.2,
                "vol20": 0.016, "med_amt_20d": 280000.0, "primary_score": -0.50,
                "rank_percentile_primary": 0.05, "rank_backup": 3,
                "p_g44_pit_neut_ridge": -1.90, "p_g44_pit_veto_mask": 1.0,
            },
        ]).sort_values("rank_primary").to_csv(v3_dir / "ranking_v3.csv", index=False)
        (v3_dir / "top10_cap2_invvol.json").write_text(json.dumps({
            "asof": dt,
            "top10": [
                {"rank": 1, "code": "sh.600519", "sector_label": "C15酒、饮料", "close": 1520.0, "vol20": 0.014, "weight_inv_vol_unscaled": 0.54, "target_weight": 0.27, "pit_vetoed": False, "pit_neut_ridge": 1.25},
                {"rank": 2, "code": "sz.000858", "sector_label": "C15酒、饮料", "close": 138.0, "vol20": 0.018, "weight_inv_vol_unscaled": 0.46, "target_weight": 0.23, "pit_vetoed": False, "pit_neut_ridge": 0.85},
            ],
        }), encoding="utf-8")

    client = web_app.app.test_client()

    # 1. Unified dates endpoint includes V3-only dates immediately
    r_dates = client.get("/api/daily-rankings/dates")
    assert r_dates.status_code == 200
    d_json = r_dates.get_json()
    assert d_json["latest"] == "2026-12-28"
    assert d_json["dates"][0]["has_v3"] is True
    assert d_json["dates"][0]["has_c2"] is False

    # 2. V3 rankings + Chinese stock name search + exclude_veto
    r_v3 = client.get("/api/v3-delivery?asof=2026-12-28&exclude_veto=1")
    assert r_v3.status_code == 200
    assert r_v3.get_json()["total"] == 2
    assert len(r_v3.get_json()["top10"]) == 2

    r_name = client.get("/api/v3-delivery?asof=2026-12-28&query=茅台")
    assert r_name.status_code == 200
    assert r_name.get_json()["total"] == 1
    assert r_name.get_json()["rows"][0]["code"] == "sh.600519"

    # 3. V3 multi-day consensus
    r_cons = client.get("/api/daily-rankings/consensus?days=2&top=10&method=v3")
    assert r_cons.status_code == 200
    assert r_cons.get_json()["method"] == "v3"
    assert r_cons.get_json()["total"] == 3

    # 4. Detail drawer works gracefully on V3-only date without C2 predictions.jsonl
    r_det = client.get("/api/daily-rankings/2026-12-28/600519")
    assert r_det.status_code == 200
    det_json = r_det.get_json()
    assert det_json["has_c2_forecast"] is False
    assert det_json["v3_delivery"]["rank_primary"] == 1
    assert det_json["close_asof"] == pytest.approx(1520.0)


def test_daily_ranking_detail_sanitizes_nan_and_falls_back_to_v3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import types

    if importlib.util.find_spec("flask") is None:
        pytest.skip("flask not installed in active Python environment")
    if importlib.util.find_spec("plotly") is None:
        plotly_stub = types.ModuleType("plotly")
        plotly_go = types.ModuleType("plotly.graph_objects")
        plotly_io = types.ModuleType("plotly.io")
        plotly_sub = types.ModuleType("plotly.subplots")
        plotly_go.Figure = object
        plotly_sub.make_subplots = lambda *a, **kw: None
        plotly_stub.graph_objects = plotly_go
        plotly_stub.io = plotly_io
        monkeypatch.setitem(sys.modules, "plotly", plotly_stub)
        monkeypatch.setitem(sys.modules, "plotly.graph_objects", plotly_go)
        monkeypatch.setitem(sys.modules, "plotly.io", plotly_io)
        monkeypatch.setitem(sys.modules, "plotly.subplots", plotly_sub)

    from webui import app as web_app

    monkeypatch.setattr(web_app, "DAILY_PREDICTION_ROOT", tmp_path)
    monkeypatch.setattr(
        web_app,
        "_fetch_ranking_history_remote",
        lambda *args, **kwargs: (pd.DataFrame(columns=web_app.MARKET_DATA_COLUMNS), None),
    )
    monkeypatch.setattr(web_app, "query_remote_stock_name", lambda symbol, **kwargs: None)

    dt = "2026-12-28"
    c2_dir = tmp_path / dt / "full_market"
    c2_dir.mkdir(parents=True)
    (c2_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "prediction_count": 1,
        "batch_count": 1,
        "fusion": {"enabled": True, "method": "FUSE_VAL_1E4_G44_VETO10"},
    }), encoding="utf-8")
    pd.DataFrame([{
        "asof": dt, "code": "sh.600519", "sector_id": 15, "sector_label": "C15酒、饮料",
        "size_percentile": 0.99, "close_asof": 1520.0, "predicted_return_d1": 0.01,
        "predicted_return_d10": 0.05, "rank_d10": 1, "rank_fused": 1,
        "score_fused": 0.95, "score_hidden": float("nan"), "p_g44_pit_neut_ridge": float("nan"),
    }]).to_csv(c2_dir / "ranking.csv", index=False)
    (c2_dir / "predictions.jsonl").write_text(json.dumps({
        "asof": dt, "code": "sh.600519", "close_asof": 1520.0, "predictions": [],
    }) + "\n", encoding="utf-8")

    v3_dir = tmp_path / dt / "v3_delivery"
    v3_dir.mkdir(parents=True)
    (v3_dir / "summary.json").write_text(json.dumps({
        "schema_version": 3, "status": "complete", "asof": dt, "eligible_count": 2,
    }), encoding="utf-8")
    pd.DataFrame([
        {
            "asof": dt, "rank_primary": 1, "code": "sh.600519", "sector_id": 15,
            "sector_label": "C15酒、饮料", "size_percentile": 0.99, "close": 1520.0,
            "vol20": 0.014, "primary_score": 0.98, "rank_percentile_primary": 1.0,
            "p_g44_pit_neut_ridge": float("nan"), "p_g44_pit_veto_mask": 0.0,
        },
        {
            "asof": dt, "rank_primary": 2, "code": "sz.000858", "sector_id": 15,
            "sector_label": "C15酒、饮料", "size_percentile": 0.95, "close": 138.0,
            "vol20": 0.018, "primary_score": 0.90, "rank_percentile_primary": 0.5,
            "p_g44_pit_neut_ridge": 0.4, "p_g44_pit_veto_mask": 0.0,
        },
    ]).to_csv(v3_dir / "ranking_v3.csv", index=False)

    def _reject_constant(token: str):
        raise AssertionError(f"Non-standard JSON constant emitted: {token}")

    client = web_app.app.test_client()
    resp = client.get(f"/api/daily-rankings/{dt}/sh.600519")
    assert resp.status_code == 200
    parsed = json.loads(resp.get_data(as_text=True), parse_constant=_reject_constant)
    assert parsed["ranking"]["score_hidden"] is None
    assert parsed["ranking"]["p_g44_pit_neut_ridge"] is None
    assert parsed["v3_delivery"]["pit_neut_ridge"] is None

    # Symbol present in V3 but missing from C2 ranking.csv gracefully falls back to V3-only detail
    resp_v3_only = client.get(f"/api/daily-rankings/{dt}/sz.000858")
    assert resp_v3_only.status_code == 200
    parsed_v3 = json.loads(resp_v3_only.get_data(as_text=True), parse_constant=_reject_constant)
    assert parsed_v3["has_c2_forecast"] is False
    assert parsed_v3["v3_delivery"]["rank_primary"] == 2


def test_daily_rankings_top10_c2_handles_null_veto_and_keeps_sectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import types

    if importlib.util.find_spec("flask") is None:
        pytest.skip("flask not installed in active Python environment")
    if importlib.util.find_spec("plotly") is None:
        plotly_stub = types.ModuleType("plotly")
        plotly_go = types.ModuleType("plotly.graph_objects")
        plotly_io = types.ModuleType("plotly.io")
        plotly_sub = types.ModuleType("plotly.subplots")
        plotly_go.Figure = object
        plotly_sub.make_subplots = lambda *a, **kw: None
        plotly_stub.graph_objects = plotly_go
        plotly_stub.io = plotly_io
        monkeypatch.setitem(sys.modules, "plotly", plotly_stub)
        monkeypatch.setitem(sys.modules, "plotly.graph_objects", plotly_go)
        monkeypatch.setitem(sys.modules, "plotly.io", plotly_io)
        monkeypatch.setitem(sys.modules, "plotly.subplots", plotly_sub)

    from webui import app as web_app

    monkeypatch.setattr(web_app, "DAILY_PREDICTION_ROOT", tmp_path)
    monkeypatch.setattr(web_app, "query_remote_stock_name", lambda symbol, **kwargs: None)

    dt = "2026-12-28"
    c2_dir = tmp_path / dt / "full_market"
    c2_dir.mkdir(parents=True)
    (c2_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "prediction_count": 2,
        "batch_count": 1,
        "fusion": {"enabled": True, "method": "FUSE_VAL_1E4_G44_VETO10"},
    }), encoding="utf-8")
    pd.DataFrame([
        {
            "asof": dt, "code": "sh.600519", "sector_id": 15, "sector_label": "C15酒、饮料",
            "size_percentile": 0.99, "close_asof": 1520.0, "predicted_return_d1": 0.01,
            "predicted_return_d10": 0.05, "rank_d10": 1, "rank_fused": 1,
            "score_fused": 0.95, "score_val1e4": 0.95, "p_g44_pit_veto_mask": None,
        },
        {
            "asof": dt, "code": "sz.000001", "sector_id": 66, "sector_label": "J66货币金融",
            "size_percentile": 0.90, "close_asof": 11.2, "predicted_return_d1": -0.01,
            "predicted_return_d10": -0.02, "rank_d10": 2, "rank_fused": 2,
            "score_fused": 0.50, "score_val1e4": 0.50, "p_g44_pit_veto_mask": 0.0,
        },
    ]).to_csv(c2_dir / "ranking.csv", index=False)
    (c2_dir / "top10_c2_enhanced.json").write_text(json.dumps({
        "asof": dt,
        "top10": [
            {"rank": 1, "code": "sh.600519", "p_g44_pit_veto_mask": None, "note": "null-safe"},
            {"rank": 2, "code": "sz.000001", "p_g44_pit_veto_mask": "not-a-number"},
        ],
    }), encoding="utf-8")

    client = web_app.app.test_client()
    resp = client.get(f"/api/daily-rankings?asof={dt}&sector=C15酒、饮料")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["total"] == 1
    assert payload["sectors"] == ["C15酒、饮料", "J66货币金融"]
    assert len(payload["top10"]) == 2
    assert payload["top10"][0]["rank_d10_market"] == 1


def test_system_shield_aligns_exposure_to_g_breadth_on_rapid_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import types

    if importlib.util.find_spec("flask") is None:
        pytest.skip("flask not installed in active Python environment")
    if importlib.util.find_spec("plotly") is None:
        plotly_stub = types.ModuleType("plotly")
        plotly_go = types.ModuleType("plotly.graph_objects")
        plotly_io = types.ModuleType("plotly.io")
        plotly_sub = types.ModuleType("plotly.subplots")
        plotly_go.Figure = object
        plotly_sub.make_subplots = lambda *a, **kw: None
        plotly_stub.graph_objects = plotly_go
        plotly_stub.io = plotly_io
        monkeypatch.setitem(sys.modules, "plotly", plotly_stub)
        monkeypatch.setitem(sys.modules, "plotly.graph_objects", plotly_go)
        monkeypatch.setitem(sys.modules, "plotly.io", plotly_io)
        monkeypatch.setitem(sys.modules, "plotly.subplots", plotly_sub)

    from webui import app as web_app

    monkeypatch.setattr(web_app, "DAILY_PREDICTION_ROOT", tmp_path)
    monkeypatch.setattr(web_app, "WEBUI_READINESS_JSON_PATH", tmp_path / "missing_readiness.json")
    for dt, b20 in [
        ("2026-12-18", 0.55),
        ("2026-12-21", 0.54),
        ("2026-12-22", 0.52),
        ("2026-12-23", 0.48),
        ("2026-12-24", 0.43),
        ("2026-12-25", 0.38),
    ]:
        d_full = tmp_path / dt / "full_market"
        d_full.mkdir(parents=True)
        (d_full / "summary.json").write_text(json.dumps({
            "status": "complete",
            "prediction_count": 100,
            "regime": {"breadth_ma20": b20},
        }), encoding="utf-8")

    resp = web_app.app.test_client().get("/api/system/shield-and-readiness")
    assert resp.status_code == 200
    shield = resp.get_json()["shield"]
    assert shield["G_BREADTH"] == 1
    assert shield["G_HYBRID_MIN"] == 0
    assert shield["active_rule"] == "G_BREADTH"
    assert shield["target_exposure_ratio"] == 0.5


def test_no_secrets_or_file_urls_in_new_files() -> None:
    kg_prefix = "KGAT" + "_"
    pg_prefix = "postgresql" + "://"
    file_prefix = "file" + ":///"
    pat = re.compile(rf"({kg_prefix}[A-Za-z0-9_-]{{10,}}|{pg_prefix}[^\s'\"`]+|{file_prefix})")
    targets = [
        ROOT / "serverless" / "v3_delivery.py",
        ROOT / "deploy" / "modal" / "modal_app_v3_delivery.py",
        ROOT / "deploy" / "modal" / "curl_test_v3.sh",
        ROOT / "deploy" / "oracle-kronos" / "v3_push_pull_drill.py",
        ROOT / "deploy" / "oracle-kronos" / "v3_daily_scheduler.sh",
        ROOT / "deploy" / "oracle-kronos" / "backfill_v3_from_kaggle_sealed.py",
        ROOT / "webui" / "templates" / "daily_rankings.html",
    ]
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        assert pat.search(txt) is None, f"Secret or file:// URL found in {p}"

"""Optional Chromium regression tests. All requests use local fixtures, never production data."""

from pathlib import Path
from shutil import which
from urllib.parse import parse_qs, urlsplit

import pytest
from jinja2 import Environment, FileSystemLoader

pw = pytest.importorskip("playwright.sync_api")
WEB = Path(__file__).resolve().parents[1] / "webui"
DAY = "2026-12-30"
OLD = "2026-12-29"


def home_html():
    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=True)
    return env.get_template("daily_rankings.html").render(
        request={"headers": {}},
        kronos_auth_enabled=True,
        kronos_logout_url="/kronos/logout",
        url_for=lambda endpoint, **kwargs: "/static/" + kwargs.get("filename", endpoint),
    )


def sample():
    stock = {
        "name": "云岚精工", "code": "sz.000001", "sector_label": "机械设备", "rank": 1,
        "target_weight": 0.062, "weight_inv_vol_unscaled": 0.124, "close": 36.82,
        "vol20": 0.013, "c2_rank": 4, "pit_neut_ridge": 0.43,
        "predicted_return_d1": 0.012, "predicted_return_d10": -0.034,
    }
    return {
        "dates": [{"asof": day, "has_v3": True, "has_c2": True} for day in (DAY, OLD)],
        "v3-delivery": {
            "shield_status": {"available": True, "G_BREADTH": 1, "target_exposure_ratio": 0.5,
                              "breadth_ma20": 0.386, "delta_b20_3d": 0.024},
            "pit_veto_status": {"enabled": True, "veto_count": 0},
            "top10": [stock],
        },
        "daily-rankings": {
            "regime": {"available": True, "level": 2},
            "fusion": {"pit_veto_status": {"enabled": True, "veto_count": 23}},
            "top10": [dict(stock, name="松屿电子")],
        },
    }


def respond(route, data, html):
    url = urlsplit(route.request.url)
    path = url.path.removeprefix("/kronos/api/")
    if url.path == "/kronos/":
        return route.fulfill(content_type="text/html; charset=utf-8", body=html)
    if path == "daily-rankings/dates":
        return route.fulfill(json={"dates": data["dates"], "latest": DAY})
    if path in ("daily-rankings", "v3-delivery"):
        if data[path] is None:
            return route.fulfill(status=503, json={"error": "测试请求失败"})
        day = parse_qs(url.query)["asof"][0]
        return route.fulfill(json={"asof": day, **data[path]})
    if path.startswith("daily-rankings/"):
        return route.fulfill(json={
            "asof": DAY, "code": "sz.000001", "close_asof": 10,
            "history": [{"open": 9, "close": 10, "high": 11, "low": 8}],
            "predictions": [{"close_p10": 9, "close_p50": 10, "close_p90": 11}],
            **data.get("detail", {}),
        })
    if url.path.startswith("/kronos/api/"):
        return route.fulfill(json={})
    return route.abort()


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as context:
        try:
            chromium = context.chromium.launch()
        except pw.Error as exc:
            if "Executable doesn't exist" not in str(exc):
                raise
            system_chromium = which("chromium") or which("chromium-browser")
            if not system_chromium:
                pytest.skip("Install Playwright Chromium to run the UI tests")
            chromium = context.chromium.launch(executable_path=system_chromium)
        yield chromium
        chromium.close()


@pytest.fixture
def home(browser):
    data, html = sample(), home_html()
    page = browser.new_page(service_workers="block", viewport={"width": 1440, "height": 900})
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("**/*", lambda route: respond(route, data, html))
    page.goto("https://kronos.test/kronos/")
    page.wait_for_selector('#today-basket[aria-busy="false"]')
    yield page, data
    page.close()
    assert not errors


def test_risk_and_missing_values(home):
    page, data = home
    assert page.is_hidden("#today-notice")
    assert page.inner_text("#basket-count") == "Top 1"
    assert page.inner_text("#hero-headline") == "50%"
    assert page.inner_text("#hero-vel") == "+2.4"
    assert page.inner_text("#hero-veto") == "0"
    assert page.inner_text(".weight-cell") == "6.20%"
    assert page.inner_text("tr[data-code] td:nth-child(6)") == "12.40%"
    shield = data["v3-delivery"]["shield_status"]
    stock = data["v3-delivery"]["top10"][0]
    for breadth, tier in [(0.299, 0), (0.300, 1), (0.449, 1), (0.45, 2)]:
        shield.update(G_BREADTH=tier, target_exposure_ratio=tier / 2, breadth_ma20=breadth)
        stock["target_weight"] = 0.124 * tier / 2
        page.evaluate("loadTodayPage()")
        assert page.inner_text("#hero-headline") == f"{tier * 50}%"
        if not tier:
            assert "目标为零" in page.inner_text("#today-notice")
            assert page.inner_text(".weight-cell") == "0.00%"
    for invalid in [None, {"available": False, "target_exposure_ratio": 0.5, "G_BREADTH": 1},
                    {"G_BREADTH": 1, "target_exposure_ratio": 1}, {"G_BREADTH": 0},
                    {"asof_date": OLD, "G_BREADTH": 1}]:
        data["v3-delivery"]["shield_status"] = invalid
        page.evaluate("loadTodayPage()")
        assert page.inner_text("#hero-headline") == "—"
        assert page.is_hidden("#hero-gauge-pin")
        assert page.inner_text("tr[data-code] td:nth-child(5)") == "—"
    data["v3-delivery"]["shield_status"] = {"G_HYBRID_MIN": 1, "delta_b20_3d": 0}
    stock.update(target_weight=None, pit_neut_ridge=None)
    page.evaluate("loadTodayPage()")
    assert page.inner_text("#hero-vel") == "0.0"
    assert page.inner_text("#hero-breadth") == "—"
    assert page.inner_text("tr[data-code] td:nth-child(5)") == "—"
    assert page.inner_text("tr[data-code] td:last-child") == "—"


def test_independent_results_retry_and_dates(home):
    page, data = home
    c2 = data["daily-rankings"]
    data["daily-rankings"] = None
    page.evaluate("refreshView()")
    assert page.is_visible("#today-retry") and page.is_hidden("#toast")
    assert "云岚精工" in page.inner_text("#today-basket-body")
    page.click('[data-method="c2_enhanced"]')
    page.wait_for_selector('#today-basket[aria-busy="false"]')
    assert not page.locator(".stock-link").count()
    data["daily-rankings"] = c2
    data["v3-delivery"] = None
    page.click("#today-retry")
    page.wait_for_selector(".stock-link")
    assert "松屿电子" in page.inner_text("#today-basket-body")
    assert page.inner_text("#hero-headline") == "100%"
    assert page.inner_text("#hero-veto") == "23"
    assert "目标仓位" not in page.inner_text("#today-basket-thead")
    data["dates"][1].update(has_v3=False, has_c2=False)
    page.evaluate("refreshView(false)")
    page.select_option("#date-select", OLD)
    page.wait_for_selector("#today-basket .empty")
    assert "历史信号" in page.inner_text("#page-subtitle")
    assert "暂无数据" in page.inner_text("#today-basket-body")
    data["dates"][1].update(has_v3=True)
    data["v3-delivery"] = sample()["v3-delivery"]
    page.evaluate("refreshView(false)")
    assert page.is_disabled('[data-method="c2_enhanced"]')
    assert page.inner_text("#today-basket-title") == "当日精选"
    assert "云岚精工" in page.inner_text("#today-basket-body")


def test_c2_market_rank_is_not_basket_position(home):
    page, data = home
    c2 = data["daily-rankings"]
    data["dates"][0]["has_v3"] = False
    c2["top10"][0].update(predicted_return_d1=None, rank_d10=8)
    page.evaluate("refreshView(false)")
    assert page.is_disabled('[data-method="v3"]')
    assert page.inner_text("#hero-exposure-label") == "市场风控参考"
    assert page.inner_text("tr[data-code] td:nth-child(5)") == "—"
    assert page.inner_text("tr[data-code] td:nth-child(7)") == "—"
    c2["rows"] = [{"code": "sz.000001", "rank_fused": 6, "rank_percentile_fused": 0.98}]
    page.evaluate("loadTodayPage()")
    assert page.inner_text("tr[data-code] td:nth-child(7)") == "前 2.0%"
    c2["asof"] = OLD
    page.evaluate("loadTodayPage()")
    assert page.is_visible("#today-retry")
    assert not page.locator(".stock-link").count()


def test_c2_factor_columns_and_health_are_consistent_across_views(home):
    page, data = home
    c2 = data["daily-rankings"]
    row = dict(c2["top10"][0], rank_d10=2, rank_d10_market=74, rank_hidden=5,
               rank_fused=3887, score_fused=-0.001853, score_composite=0.99108177, pit_vetoed=True)
    c2.update(top10=[], rows=[row], prediction_count=4317, sort="fused",
              c2_ranking={"g44_applied": True, "veto_count": 431, "health_source": "c2"})
    page.click('[data-method="c2_enhanced"]')
    page.wait_for_selector("#basket-c2-info")
    assert page.inner_text("#hero-veto") == "431"
    assert "排至榜尾" in page.inner_text("#hero-veto-unit")
    assert "G44 已参与排序" in page.inner_text("#basket-c2-info")
    assert page.locator("#today-basket-body .c2-factor").all_inner_texts() == ["74", "5", "99.11"]
    assert page.inner_text("#today-basket-body tr[data-code] td:first-child") == "3887"
    page.click('.nav [data-view="screener"]')
    page.wait_for_selector("#scr-c2-info")
    assert "G44 已参与排序" in page.inner_text("#scr-c2-info")
    assert page.locator("#scr-tbody .c2-factor").all_inner_texts() == ["74", "5", "99.11"]
    for width in [1024, 390, 360]:
        page.set_viewport_size({"width": width, "height": 800})
        assert page.is_visible("#scr-tbody .c2-parts")
        assert page.locator("#scr-tbody .c2-parts b").all_inner_texts() == ["74", "5", "99.11"]
        assert page.locator("#page-screener .table-wrap").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#scr-tbody .c2-parts b.c2-score")
    page.wait_for_selector("#path-chart rect")
    page.keyboard.press("Escape")
    c2["c2_ranking"] = {"g44_applied": False, "health_source": "v3"}
    page.evaluate("loadScreener()")
    assert "未参与排序" in page.inner_text("#scr-c2-info")
    assert "仅作提示" in page.inner_text("#scr-c2-info")
    page.click('.nav [data-view="today"]')
    page.wait_for_selector("#basket-c2-info")
    assert page.inner_text("#hero-veto") == "仅提示"
    assert page.is_hidden("#hero-veto-unit")
    assert page.is_visible(".c2-mobile-warning")
    assert page.locator("#today-basket .c2-parts b").all_inner_texts() == ["74", "5", "99.11"]
    assert page.locator("#basket-card .table-wrap").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
    c2["c2_ranking"]["g44_applied"] = None
    page.evaluate("loadTodayPage()")
    assert "排序状态未知" in page.inner_text("#basket-c2-info")
    assert page.inner_text("#hero-veto") == "—"
    page.click('[data-method="v3"]')
    page.wait_for_selector(".weight-cell")
    assert page.is_hidden("#basket-c2-info")
    assert not page.locator("#today-basket .c2-parts").count()


def test_legacy_c2_uses_market_percentiles_not_visible_page_or_v3_warning_count(home):
    page, data = home
    c2 = data["daily-rankings"]
    row = dict(c2["top10"][0], rank_d10=196, rank_percentile_d10=1 - 195 / 4317,
               rank_fused=25, score_hidden=0.08, score_fused=1 - 106 / 4317,
               p_g44_pit_veto_mask=1, pit_vetoed=True)
    c2.update(fusion={"method": "FUSE_RIDGE_C2"}, sort="fused", prediction_count=4317, top10=[], rows=[row])
    page.click('[data-method="c2_enhanced"]')
    page.wait_for_selector("#basket-c2-info")
    assert page.inner_text("#hero-veto") == "仅提示"
    assert "同日 V3" in page.inner_text("#basket-c2-info")
    assert page.locator("#today-basket-body .c2-factor").all_inner_texts() == ["196", "18", "97.54"]
    row.update(rank_d10=1, rank_fused=1)
    c2["pool_count"] = 1
    page.click('.nav [data-view="screener"]')
    page.wait_for_selector("#scr-tbody .c2-score")
    assert page.locator("#scr-tbody .c2-factor").all_inner_texts() == ["196", "18", "97.54"]
    c2.update(fusion_available=False, sort="c2")
    row.update(score_hidden=None)
    page.evaluate("loadScreener()")
    assert "50%" not in page.inner_text("#scr-c2-info")
    assert page.locator("#scr-tbody .c2-factor").all_inner_texts() == ["196", "—", "—"]


def test_legacy_g44_backfill_requires_evidence_from_the_unfiltered_list(home):
    page, data = home
    c2 = data["daily-rankings"]
    row = dict(c2["top10"][0], rank_d10=1, rank_percentile_d10=1, rank_fused=1,
               score_hidden=0.17, score_val1e4=1 - 3.5 / 4317, score_fused=1, pit_vetoed=False)
    c2.update(fusion={"method": "FUSE_RIDGE_C2"}, sort="fused", prediction_count=4317, top10=[], rows=[row])
    boundary = dict(row, rank_fused=3887, score_fused=-0.001853, pit_vetoed=True)
    page.route("**/daily-rankings?**&exclude_veto=1", lambda r: r.fulfill(json={"asof": DAY, "total": 3886}))
    page.route("**/daily-rankings?**&page=389", lambda r: r.fulfill(json={"asof": DAY, "total": 4317, "rows": [boundary]}))
    page.click('[data-method="c2_enhanced"]')
    page.wait_for_selector("#basket-c2-info")
    assert page.inner_text("#hero-veto") == "431"
    assert page.locator("#today-basket-body .c2-factor").all_inner_texts() == ["1", "8", "99.92"]
    boundary["score_fused"] = 0.8
    page.evaluate("refreshView(false)")
    assert "排序状态未知" in page.inner_text("#basket-c2-info")
    assert page.inner_text("#hero-veto") == "—"
    assert page.is_visible(".stock-link")


def test_rank_bands_and_missing_data(home):
    page, _ = home
    for value, expected in [(1, "strong"), (.9, "strong"), (.89999, "hold"), (.8, "hold"),
                            (.79999, "buffer"), ("0.70", "buffer"), (.69999, "rotate"), (0, "rotate"),
                            (None, "missing"), ("", "missing"), (-1, "missing"), (1.1, "missing")]:
        assert page.evaluate("p => rankAssessment('v3', {rank_percentile_primary:p}, {rank_percentile_fused:1}).band", value) == expected
    assert page.evaluate("rankAssessment('c2_enhanced', {rank_percentile_primary:1}, null).band") == "missing"
    assert page.evaluate("rankAssessment('c2_enhanced', null, {rank_fused:1, rank_percentile_d10:1}).band") == "missing"
    assert page.evaluate("rankAssessment('v3', {rank_percentile_primary:1}, {p_g44_pit_veto_mask:1}).band") == "risk"
    assert page.evaluate("rankAssessment('c2_enhanced', {pit_vetoed:true}, {rank_percentile_fused:1}).band") == "risk"
    for boundary in (10, 20, 30):
        text = page.evaluate("b => topRankPctText(null, null, 1 - b / 100 - .00001)", boundary)
        assert text == f"前 {boundary}.1%"


def test_watchlist_and_drawer_share_market_band(home):
    page, data = home
    code = "sz.301228"
    v3 = dict(code=code, rank_primary=2608, rank_percentile_primary=.396108, pit_vetoed=False)
    c2 = dict(code=code, rank_fused=1, rank_percentile_fused=1, rank_d10=3, rank_percentile_d10=.999537)
    data["detail"] = dict(code=code, ranking=c2, v3_delivery=v3)
    data["v3-delivery"]["rows"] = [dict(v3, rank_primary=1, rank_full_market=2608)]
    data["daily-rankings"]["rows"] = [c2]
    page.evaluate("() => { state.pool='示例'; state.pools={'示例':['sz.301228']}; return loadWatchlistHealth(); }")

    def compare(source, label):
        row = page.locator("#watchlist-content tr[data-code]")
        badge = row.locator(".rank-band")
        pw.expect(badge).to_contain_text(source)
        assert label in badge.inner_text()
        assert f"{label} 1 只" in page.inner_text("#watchlist-health-bar")
        row.click()
        drawer = page.locator("#detail-buffer .rank-band")
        pw.expect(drawer).to_be_visible()
        assert drawer.inner_text() == badge.inner_text()
        assert page.inner_text("#detail-buffer-note") == badge.get_attribute("title")
        assert "#2608" in row.inner_text() and "前 60.4%" in row.inner_text()
        assert page.inner_text("#detail-v3-rank") == "#2608（前 60.4%）"
        assert drawer.evaluate("e => e.getBoundingClientRect().right <= innerWidth")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.keyboard.press("Escape")

    compare("V3", "轮换观察区")
    page.click('[data-method="c2_enhanced"]')
    compare("C2 增强", "强势区")
    page.set_viewport_size({"width": 360, "height": 800})
    c2.pop("rank_fused")
    c2.pop("rank_percentile_fused")
    c2.update(rank_percentile_d10=.71)
    page.evaluate("loadWatchlistHealth()")
    compare("C2 原始 D10", "缓冲观察区")
    c2.update(p_g44_pit_veto_mask=1)
    page.evaluate("loadWatchlistHealth()")
    compare("C2 原始 D10", "财务风险")
    c2.update(p_g44_pit_veto_mask=0, rank_percentile_d10=None)
    page.evaluate("loadWatchlistHealth()")
    compare("C2 原始 D10", "暂无排名")
    data["daily-rankings"]["asof"] = OLD
    page.evaluate("loadWatchlistHealth()")
    assert page.is_hidden("#watchlist-health-bar")
    assert "信号日不匹配" in page.inner_text("#watchlist-content")


def test_watchlist_joins_models_across_pages_and_sorts_by_selected_model(home):
    page, data = home
    code = "sz.301228"
    others = [f"sz.{i:06d}" for i in range(1, 101)]
    v3 = [dict(code=c, rank_percentile_primary=.85) for c in others]
    c2 = [dict(code=c, rank_percentile_fused=.75) for c in others]
    data["v3-delivery"].update(pages=2, rows=v3)
    data["daily-rankings"].update(pages=2, rows=[dict(code=code, rank_percentile_fused=1), *c2[:-1]])
    page.route("**/v3-delivery?**&page=2", lambda r: r.fulfill(json={
        "asof": DAY, "rows": [dict(code=code, rank_full_market=2608, rank_percentile_primary=.396108)]}))
    page.route("**/daily-rankings?**&page=2&sort=fused", lambda r: r.fulfill(json={"asof": DAY, "rows": c2[-1:]}))
    page.evaluate("symbols => { state.pool='大池'; state.pools={'大池':symbols}; return loadWatchlistHealth(); }", [*others, code])
    rows = page.locator("#watchlist-content tr[data-code]")
    assert rows.count() == 101 and rows.last.get_attribute("data-code") == code
    assert "轮换观察区" in rows.last.inner_text()
    page.click('[data-method="c2_enhanced"]')
    pw.expect(rows.first).to_have_attribute("data-code", code)
    assert "强势区" in rows.first.inner_text()
    assert "缓冲观察区 100 只" in page.inner_text("#watchlist-health-bar")


def test_stale_response_is_ignored(home):
    page, _ = home
    page.evaluate('''() => {
      const original = window.fetch;
      let release;
      const pending = new Promise(resolve => { release = resolve; });
      window.fetch = async (...args) => {
        const res = await original(...args);
        if (args[0].includes('asof=2026-12-29')) await pending;
        return res;
      };
      window.releaseOld = release;
      state.date = '2026-12-29';
      window.oldRequest = loadTodayPage();
    }''')
    assert page.inner_text("#hero-headline") == "—"
    assert not page.locator(".stock-link").count()
    page.evaluate("async () => { state.date='2026-12-30'; state.method='c2_enhanced'; await loadTodayPage(); releaseOld(); await oldRequest; }")
    assert "松屿电子" in page.inner_text("#today-basket-body")
    assert page.inner_text("#today-basket-title") == "今日精选"


def test_layout_and_keyboard_detail(home):
    page, data = home
    stock = data["v3-delivery"]["top10"][0]
    data["v3-delivery"]["top10"] = [dict(stock, rank=i + 1, code=f"sz.{i:06d}") for i in range(10)]
    page.evaluate("loadTodayPage()")
    assert page.locator("tr[data-code]").nth(4).evaluate("row => row.getBoundingClientRect().bottom <= innerHeight")
    page.click("#basket-more")
    assert page.locator(".basket-extra").first.is_visible() and page.is_hidden("#detail-panel")
    page.click("#basket-more")
    page.click("#basket-rules-button")
    assert page.is_visible("#basket-rules")
    page.click("#basket-rules-button")
    for width, height in [(1440, 900), (1024, 768), (390, 844), (360, 800)]:
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert page.locator("#today-basket").evaluate("t => t.offsetWidth <= t.parentElement.clientWidth")
        first = page.locator(".stock-link").first
        first.press("Enter")
        page.wait_for_selector("#path-chart rect")
        assert page.is_visible("#close-detail")
        page.keyboard.press("Escape")
        assert first.evaluate("button => document.activeElement === button")
    page.click('[data-method="c2_enhanced"]')
    page.wait_for_selector(".stock-link")
    assert "+1.20%" in page.inner_text("#today-basket-body")
    assert "-3.40%" in page.inner_text("#today-basket-body")
    assert page.locator("#today-basket").evaluate("t => t.offsetWidth <= t.parentElement.clientWidth")


def test_watchlist_partial_failure_velocity_zero_and_legacy_shield(home):
    page, data = home
    stock = data["v3-delivery"]["top10"][0]
    data["v3-delivery"]["rows"] = [dict(stock, rank_primary=1, rank_full_market=1, rank_percentile_primary=0.95)]
    data["v3-delivery"]["shield_status"]["delta_b20_3d"] = -0.0002
    data["daily-rankings"] = None
    page.evaluate("() => { state.pool='示例'; state.pools={'示例':['sz.000001']}; return loadTodayPage(); }")
    pw.expect(page.locator("#watchlist-content tr[data-code]")).to_have_count(1)
    assert "C2 暂不可用" in page.inner_text("#watchlist-health-bar")
    assert page.inner_text("#hero-vel") == "0.0"

    # Legacy cockpit.shield without active_rule derives ratio from G_HYBRID_MIN; C2 reference aligns to G_BREADTH.
    data["dates"][0]["has_v3"] = False
    data["daily-rankings"] = sample()["daily-rankings"]
    data["daily-rankings"]["regime"] = {"available": False}
    page.route("**/system/shield-and-readiness", lambda r: r.fulfill(json={
        "shield": {"available": True, "asof_date": DAY, "G_BREADTH": 2, "G_HYBRID_MIN": 1, "target_exposure_ratio": 0.5, "breadth_ma20": 0.48},
    }))
    page.evaluate("refreshView(false)")
    pw.expect(page.locator("#hero-headline")).to_have_text("100%")


def test_responsive_c2_1280_and_all_views_360(home):
    page, data = home
    stock = data["v3-delivery"]["top10"][0]
    v3_rows = [dict(stock, rank_primary=i + 1, rank_full_market=i + 1, code=f"sz.{i:06d}", rank_percentile_primary=0.95 - i * 0.05) for i in range(5)]
    c2_rows = [dict(stock, rank_d10=i + 1, rank_d10_market=i + 1, rank_hidden=i + 2, rank_fused=i + 1, score_composite=0.9 - i * 0.05, code=f"sz.{i:06d}") for i in range(5)]
    data["v3-delivery"].update(top10=[dict(r, rank=i + 1) for i, r in enumerate(v3_rows)], rows=v3_rows, eligible_count=5)
    data["daily-rankings"].update(top10=c2_rows, rows=c2_rows, prediction_count=5, sort="fused", c2_ranking={"g44_applied": True, "veto_count": 0, "health_source": "c2"})
    page.route("**/daily-rankings/consensus?**", lambda r: r.fulfill(json={
        "days": 3, "top": 10, "method": "v3", "dates": [DAY, OLD], "total": 1,
        "rows": [dict(stock, latest_asof=DAY, latest_rank=1, average_rank=1.5, ranks=[{"asof": DAY, "rank": 1}, {"asof": OLD, "rank": 2}])],
    }))
    page.route("**/system/shield-and-readiness", lambda r: r.fulfill(json={
        "zero_peek_enforced": True,
        "shield": {"available": True, "asof_date": DAY, "active_rule": "G_BREADTH", "G_BREADTH": 1, "target_exposure_ratio": 0.5, "breadth_ma20": 0.386},
        "v3_delivery": {"available": True, "completed_count": 2, "latest": {"primary_signal": "G62_FULL_G44_VETO10"}},
    }))

    page.set_viewport_size({"width": 1280, "height": 800})
    page.click('[data-method="c2_enhanced"]')
    page.wait_for_selector("#today-basket .c2-parts")
    assert page.locator("#basket-card .table-wrap").evaluate("e => e.scrollWidth <= e.clientWidth + 1")

    page.set_viewport_size({"width": 360, "height": 800})
    page.click('[data-method="v3"]')
    page.wait_for_selector(".weight-cell")
    for view in ("today", "screener", "consensus", "system"):
        page.click(f'.nav [data-view="{view}"]')
        if view == "screener":
            page.wait_for_selector("#scr-tbody .v3-parts")
            assert page.locator("#page-screener .table-wrap").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
            page.click("#scr-tbody .v3-parts")
            page.wait_for_selector("#path-chart rect")
            page.keyboard.press("Escape")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), f"overflow on {view}"

"""Empty and error states of the call console, in a real browser.

The page must say what happened in plain words, never leave the Run button stuck
disabled after a failed call, and recover on the next successful call.

Skipped when Playwright or its Chromium is not installed (CI installs neither).
"""

from __future__ import annotations

import json
import threading
from wsgiref.simple_server import make_server

import pytest

from voice_agent_lab.web import App
from test_browser_xss import _Quiet, _call, _wait_idle  # noqa: F401  (shared helpers)

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def site():
    app = App()
    server = make_server("127.0.0.1", 0, app, handler_class=_Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _, scenarios = _call(app, "GET", "/api/scenarios")
    _, sim = _call(app, "POST", "/api/simulate", {"scenario": scenarios["scenarios"][0]["id"]})
    yield f"http://127.0.0.1:{server.server_port}", scenarios, sim
    server.shutdown()


@pytest.fixture(scope="module")
def browser(site):
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:
            pytest.skip(f"Chromium not available: {exc}")
        yield b
        b.close()


def _json(status, body):
    return lambda r: r.fulfill(status=status, content_type="application/json", body=json.dumps(body))


def _page(browser, scenarios_route, simulate_route):
    ctx = browser.new_context(viewport={"width": 390, "height": 800})
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("**/api/scenarios", scenarios_route)
    page.route("**/api/simulate", simulate_route)
    return ctx, page, errors


def test_before_any_run_the_page_shows_a_calm_empty_state(browser, site):
    base, scenarios, sim = site
    ctx, page, errors = _page(browser, _json(200, scenarios), _json(200, sim))
    try:
        page.goto(base + "/")
        page.wait_for_selector("input[name=scenario]")
        assert page.is_enabled("#run")
        assert page.is_disabled("#replay")
        assert page.is_hidden("#error")
        assert errors == []
    finally:
        ctx.close()


@pytest.mark.parametrize("route", [_json(500, {"error": "internal"}), _json(200, {"scenarios": []})])
def test_scenario_list_failure_or_emptiness_keeps_run_disabled_and_explains(browser, site, route):
    base, _, sim = site
    ctx, page, errors = _page(browser, route, _json(200, sim))
    try:
        page.goto(base + "/")
        page.wait_for_timeout(600)
        assert page.is_disabled("#run")
        assert errors == []
        assert page.is_visible("#error")
        assert page.inner_text("#error").strip() != ""
        assert page.inner_text("#scenario-list").strip() != ""
    finally:
        ctx.close()


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (429, {"error": "rate limited"}, "too many runs"),
        (503, {"error": "busy"}, "busy"),
        (400, {"error": "noise_db must be a number"}, "noise_db must be a number"),
        (500, {}, "status 500"),
    ],
)
def test_failed_call_shows_a_plain_message_and_run_stays_usable(browser, site, status, body, expected):
    base, scenarios, _ = site
    ctx, page, errors = _page(browser, _json(200, scenarios), _json(status, body))
    try:
        page.goto(base + "/")
        page.wait_for_selector("input[name=scenario]")
        page.click("#run")
        page.wait_for_selector("#error:not([hidden])")
        assert expected in page.inner_text("#error").lower()
        _wait_idle(page)
        assert page.is_enabled("#run")
        assert page.is_disabled("#replay")
        assert errors == []
    finally:
        ctx.close()


def test_non_json_failure_body_and_dropped_connection_are_handled(browser, site):
    base, scenarios, _ = site
    for route in (
        lambda r: r.fulfill(status=502, content_type="text/html", body="<html>Bad gateway</html>"),
        lambda r: r.abort("connectionreset"),
    ):
        ctx, page, errors = _page(browser, _json(200, scenarios), route)
        try:
            page.goto(base + "/")
            page.wait_for_selector("input[name=scenario]")
            page.click("#run")
            page.wait_for_selector("#error:not([hidden])")
            assert page.inner_text("#error").strip() != ""
            _wait_idle(page)
            assert page.is_enabled("#run")
            assert errors == []
        finally:
            ctx.close()


def test_error_clears_and_the_next_call_succeeds(browser, site):
    base, scenarios, sim = site
    calls = {"n": 0}

    def flaky(route):
        calls["n"] += 1
        if calls["n"] == 1:
            route.fulfill(status=503, content_type="application/json", body='{"error":"busy"}')
        else:
            route.fulfill(status=200, content_type="application/json", body=json.dumps(sim))

    ctx, page, errors = _page(browser, _json(200, scenarios), flaky)
    try:
        page.goto(base + "/")
        page.wait_for_selector("input[name=scenario]")
        page.click("#run")
        page.wait_for_selector("#error:not([hidden])")
        _wait_idle(page)
        page.click("#run")
        page.wait_for_selector("#error", state="hidden")
        _wait_idle(page)
        assert page.is_enabled("#replay")
        assert page.inner_text("#status").startswith("Done")
        assert errors == []
    finally:
        ctx.close()

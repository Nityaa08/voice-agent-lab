"""Hostile text pushed through every field the call console renders, in a real browser.

The service never sends markup, but the page must stay safe even if a response
were tampered with (a compromised proxy, a bug, a future endpoint). The test
serves the real page from the real app, then replaces the API responses with
copies in which every string is an attack payload, and checks that nothing runs
and no element is created from the text.

Skipped when Playwright or its Chromium is not installed (CI installs neither).
"""

from __future__ import annotations

import copy
import io
import json
import threading
from wsgiref.simple_server import WSGIRequestHandler, make_server

import pytest

from voice_agent_lab.web import App

sync_api = pytest.importorskip("playwright.sync_api")

PAYLOADS = [
    '<img src=x onerror="window.__xss=1">',
    '<script>window.__xss=2</script>',
    '"><svg onload="window.__xss=3">',
    "'><iframe srcdoc='<script>parent.__xss=4</script>'>",
    "javascript:window.__xss=5",
    "</textarea></style></title><b id=injected>x</b>",
    "${window.__xss=6}{{constructor.constructor('window.__xss=7')()}}",
    "\u202e\x00\x1b[31m<a href=//evil.example>click</a>",
]


class _Quiet(WSGIRequestHandler):
    def log_message(self, *args):  # keep test output clean
        pass


def _call(app, method, path, body=None):
    raw = json.dumps(body).encode() if body is not None else b""
    env = {
        "REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": "",
        "wsgi.input": io.BytesIO(raw), "CONTENT_LENGTH": str(len(raw)),
        "CONTENT_TYPE": "application/json", "REMOTE_ADDR": "203.0.113.9",
        "SERVER_NAME": "t", "SERVER_PORT": "80",
    }
    box = {}

    def start(status, headers, exc=None):
        box["status"] = status

    out = b"".join(app(env, start))
    return int(box["status"].split()[0]), json.loads(out)


def _poison(value, n=[0]):
    """Replace every string with a payload, keeping the shape (and numbers) intact."""
    if isinstance(value, str):
        n[0] += 1
        return PAYLOADS[n[0] % len(PAYLOADS)]
    if isinstance(value, dict):
        return {k: _poison(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_poison(v) for v in value]
    return value


@pytest.fixture(scope="module")
def site():
    app = App()
    server = make_server("127.0.0.1", 0, app, handler_class=_Quiet)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    status, scenarios = _call(app, "GET", "/api/scenarios")
    assert status == 200
    status, sim = _call(app, "POST", "/api/simulate", {"scenario": scenarios["scenarios"][0]["id"]})
    assert status == 200
    yield f"http://127.0.0.1:{server.server_port}", scenarios, sim
    server.shutdown()


@pytest.fixture(scope="module")
def browser(site):
    # `site` first: Playwright's sync API runs an event loop on this thread, and the real
    # simulation uses asyncio.run, which refuses to start inside a running loop.
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as exc:  # no browser binary on this machine
            pytest.skip(f"Chromium not available: {exc}")
        yield b
        b.close()


def _open(browser, base, scenarios, sim, viewport=None):
    ctx = browser.new_context(viewport=viewport or {"width": 1280, "height": 900})
    page = ctx.new_page()
    seen = {"dialogs": [], "errors": []}
    page.on("dialog", lambda d: (seen["dialogs"].append(d.message), d.dismiss()))
    page.on("pageerror", lambda e: seen["errors"].append(str(e)))
    page.add_init_script("window.__xss = undefined;")
    # Count elements that only markup injection could add.
    page.route("**/api/scenarios", lambda r: r.fulfill(
        status=200, content_type="application/json", body=json.dumps(scenarios)))
    page.route("**/api/simulate", lambda r: r.fulfill(
        status=200, content_type="application/json", body=json.dumps(sim)))
    page.goto(base + "/")
    return ctx, page, seen


def _wait_idle(page):
    # Poll with evaluate: the page's CSP forbids the string eval wait_for_function uses.
    for _ in range(100):
        if page.text_content("#run-label") == "Run call" and page.get_attribute("#display", "aria-busy") == "false":
            return
        page.wait_for_timeout(100)
    raise AssertionError("the run never finished")


def _assert_inert(page, seen):
    assert page.evaluate("window.__xss") is None
    assert seen["dialogs"] == []
    assert page.evaluate("document.getElementById('injected')") is None
    # No element a payload could have created exists anywhere in the page body.
    assert page.evaluate("document.querySelectorAll('body img, body iframe, body svg, body object, body embed').length") == 0
    # Only the page's own script tags exist.
    srcs = page.evaluate("Array.from(document.scripts).map(s => s.getAttribute('src'))")
    assert all(s and s.startswith("/") for s in srcs), srcs
    # No link was created from text.
    hrefs = page.evaluate("Array.from(document.querySelectorAll('a')).map(a => a.getAttribute('href'))")
    assert not any("evil.example" in (h or "") or (h or "").startswith("javascript") for h in hrefs), hrefs


@pytest.mark.parametrize("viewport", [{"width": 1280, "height": 900}, {"width": 390, "height": 800}])
def test_hostile_strings_in_every_response_field_render_as_text_only(browser, site, viewport):
    base, scenarios, sim = site
    bad_scenarios = _poison(copy.deepcopy(scenarios))
    # Keep ids usable as form values but still hostile.
    bad_sim = _poison(copy.deepcopy(sim))
    ctx, page, seen = _open(browser, base, bad_scenarios, bad_sim, viewport)
    try:
        page.wait_for_selector("input[name=scenario]")
        page.click("#run")
        _wait_idle(page)
        page.wait_for_timeout(500)
        _assert_inert(page, seen)
        # The payloads are visible as plain text (rendered, not interpreted).
        body_text = page.evaluate("document.body.innerText")
        assert "<img src=x" in body_text or "<script>" in body_text
        assert seen["errors"] == []
    finally:
        ctx.close()


def test_hostile_error_message_renders_as_text_only(browser, site):
    base, scenarios, sim = site
    ctx = browser.new_context()
    page = ctx.new_page()
    seen = {"dialogs": []}
    page.on("dialog", lambda d: (seen["dialogs"].append(d.message), d.dismiss()))
    page.add_init_script("window.__xss = undefined;")
    page.route("**/api/scenarios", lambda r: r.fulfill(
        status=200, content_type="application/json", body=json.dumps(scenarios)))
    page.route("**/api/simulate", lambda r: r.fulfill(
        status=400, content_type="application/json", body=json.dumps({"error": PAYLOADS[0] + PAYLOADS[1]})))
    try:
        page.goto(base + "/")
        page.wait_for_selector("input[name=scenario]")
        page.click("#run")
        page.wait_for_selector("#error:not([hidden])")
        assert "<img src=x" in page.inner_text("#error")
        _assert_inert(page, seen)
    finally:
        ctx.close()


def test_wrong_types_and_missing_fields_do_not_break_the_page(browser, site):
    """A malformed success body must fail soft: no uncaught exception, no markup."""
    base, scenarios, sim = site
    weird = [
        {},
        {"turns": "x", "timeline": 5, "vad": None, "waveform": "<b>", "latency": [], "cost": "y"},
        {**sim, "turns": [None, 1, "<img src=x onerror=window.__xss=1>"], "timeline": [None, {}], "waveform": {"points": "z"}},
        {**sim, "latency": {"stages": {"total": {"p50": "<b>", "p95": None}}}, "cost": {"per_minute": "<i>"}},
    ]
    for body in weird:
        ctx, page, seen = _open(browser, base, scenarios, body)
        try:
            page.wait_for_selector("input[name=scenario]")
            page.click("#run")
            _wait_idle(page)
            page.wait_for_timeout(300)
            _assert_inert(page, seen)
        finally:
            ctx.close()

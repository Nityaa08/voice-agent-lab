"""Attacks against the web service, kept as regression tests.

Each test sends hostile input to the real WSGI app (real pipeline, fake
providers) and checks what a client or a log reader could observe.
"""

import io
import json
import threading
import time

import pytest

from voice_agent_lab.web import App, RateLimiter


def make_app():
    return App(limiter=RateLimiter(per_key=10**6, everyone_per_minute=10**7))


def call(app, method="GET", path="/", body=b"", headers=None, content_type="application/json",
         query="", **extra):
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "wsgi.input": io.BytesIO(body),
        "CONTENT_LENGTH": str(len(body)),
        "REMOTE_ADDR": "203.0.113.9",
        "HTTP_HOST": "demo.test",
    }
    if content_type and (body or method == "POST"):
        environ["CONTENT_TYPE"] = content_type
    for name, value in (headers or {}).items():
        environ["HTTP_" + name.upper().replace("-", "_")] = value
    environ.update(extra)
    captured = {}

    def start_response(status, response_headers):
        captured["status"] = int(status.split()[0])
        captured["headers"] = list(response_headers)

    chunks = app(environ, start_response)
    return captured["status"], captured["headers"], b"".join(chunks)


def simulate(app, raw):
    body = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
    return call(app, "POST", "/api/simulate", body)


def assert_headers_clean(headers):
    for name, value in headers:
        assert "\r" not in name + value and "\n" not in name + value, (name, value)


@pytest.fixture(scope="module")
def app():
    return make_app()


# -------------------------------------------------------------- malformed JSON

@pytest.mark.parametrize("raw", [
    b'{"scenario": "order-status", "scenario": "x"}',            # duplicate key
    b'{"noise_db": NaN}', b'{"noise_db": Infinity}', b'{"noise_db": -Infinity}',
    b'{"noise_db": 1e999}', b'{"noise_db": -1e999}',
    b'{"noise_db": true}', b'{"noise_db": false}', b'{"noise_db": "-30"}',
    b'{"noise_db": [-30]}', b'{"noise_db": {"a": 1}}',
    b'{"noise_db": 99999999999999999999999999999999999999999999999999}',
    b'{"noise_db": -99999999999999999999999999999999999999999999999999}',
    b'{"noise_db": 0}', b'{"noise_db": -81}', b'{"noise_db": -11.9}',
    b'{"scenario": null}', b'{"scenario": 5}', b'{"scenario": ["order-status"]}',
    b'{"detector": "adaptive\\u0000"}', b'{"detector": "ADAPTIVE"}',
    b'[' * 5000, b'{"a":' * 5000, b'\xff\xfe{}', b'\xef\xbb\xbf{}', b'{} {}', b'{}\x00',
    b'"just a string"', b'123', b'null', b'true', b'[]',
    b'{"scenario": "' + b'A' * 1500 + b'"}',
    b'{"__proto__": {"x": 1}}', b'{"constructor": 1}',
])
def test_hostile_bodies_are_refused_without_a_server_error(app, raw):
    status, headers, body = simulate(app, raw)
    assert status in (200, 400, 413), (status, body[:200])
    assert_headers_clean(headers)
    if status != 200:
        text = body.decode("utf-8", "replace")
        assert "Traceback" not in text and "File \"" not in text
        assert "AAAAAAAA" not in text   # no echo of long input


def test_values_outside_the_documented_range_are_not_accepted(app):
    for noise in (-81, -11.9, 0, 1e308, True):
        assert simulate(app, {"scenario": "order-status", "noise_db": noise})[0] == 400, noise


def test_errors_never_reflect_the_submitted_text(app):
    marker = "<img src=x onerror=alert(1)>"
    for field in ("scenario", "detector"):
        status, _, body = simulate(app, {"scenario": "order-status", field: marker})
        assert status == 400
        assert marker not in body.decode() and "onerror" not in body.decode()
    status, _, body = simulate(app, {"scenario": "order-status", marker: 1})
    assert status == 400 and "onerror" not in body.decode()


# ------------------------------------------------------------ transport level

def test_content_length_lies_do_not_hang_or_crash(app):
    big = {"CONTENT_LENGTH": "999999999"}
    status, _, _ = call(app, "POST", "/api/simulate", b"{}", **big)
    assert status in (400, 411, 413)
    status, _, _ = call(app, "POST", "/api/simulate", b"{}", CONTENT_LENGTH="-1")
    assert status in (400, 411, 413)
    status, _, _ = call(app, "POST", "/api/simulate", b"{}", CONTENT_LENGTH="1e3")
    assert status in (400, 411, 413)
    status, _, _ = call(app, "POST", "/api/simulate", b"{}", CONTENT_LENGTH="0x10")
    assert status in (400, 411, 413)


def test_a_body_shorter_than_declared_is_refused(app):
    status, _, _ = call(app, "POST", "/api/simulate", b'{"scenario"', CONTENT_LENGTH="500")
    assert status in (400, 411, 413)


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "TRACE", "CONNECT", "PROPFIND", "get", "POST "])
def test_unexpected_methods_get_405_or_404(app, method):
    for path in ("/api/health", "/api/simulate", "/", "/console.js"):
        status, headers, _ = call(app, method, path)
        assert status in (404, 405), (method, path, status)
        assert_headers_clean(headers)


def test_options_gives_no_cors_permission(app):
    status, headers, _ = call(app, "OPTIONS", "/api/simulate",
                              headers={"Origin": "https://evil.example",
                                       "Access-Control-Request-Method": "POST"})
    names = {name.lower() for name, _ in headers}
    assert "access-control-allow-origin" not in names
    assert status in (204, 404, 405)


def test_cross_origin_post_is_refused_for_every_origin_spelling(app):
    for origin in ("https://evil.example", "null", "http://demo.test.evil.example",
                   "https://demo.test@evil.example", "http://demo.test:99999"):
        status, _, _ = call(app, "POST", "/api/simulate", b"{}", headers={"Origin": origin})
        assert status in (403, 400), origin


@pytest.mark.parametrize("value", ["a\r\nSet-Cookie: x=1", "a\nX-Injected: 1", "\r\n\r\n<script>"])
def test_header_injection_through_request_headers_never_reaches_responses(app, value):
    for headers in ({"Origin": value}, {"Host": value}, {"X-Forwarded-For": value},
                    {"User-Agent": value}, {"Referer": value}):
        for path in ("/api/health", "/", "/api/nothing"):
            status, response_headers, _ = call(app, "GET", path, headers=headers)
            assert_headers_clean(response_headers)
            assert not any(n.lower() in ("set-cookie", "x-injected") for n, _ in response_headers)
            assert status < 500


# ------------------------------------------------------------- static files

@pytest.mark.parametrize("path", [
    "/../app.py", "/..%2fapp.py", "/%2e%2e/app.py", "/%2e%2e%2fapp.py", "/%252e%252e/app.py",
    "/..\\app.py", "/public/../app.py", "//etc/passwd", "/\x00", "/index.html%00.png",
    "/console.js/", "/console.js/../../app.py", "/.git/config", "/.env", "/pyproject.toml",
    "/src/voice_agent_lab/web.py", "/tests/test_web.py", "/vercel.json", "/CON", "/index.html::$DATA",
    "/" + "a" * 5000, "/%", "/%zz", "/\u202e", "/.", "/..",
])
def test_static_path_attacks_are_404(app, path):
    status, headers, body = call(app, "GET", path)
    assert status in (400, 404), (path, status)
    text = body.decode("utf-8", "replace")
    assert "def " not in text and "[core]" not in text and "root:" not in text
    assert_headers_clean(headers)


def test_query_strings_do_not_change_what_is_served(app):
    status, _, body = call(app, "GET", "/api/health", query="x=" + "a" * 100000)
    assert status in (200, 400, 414) and b"Traceback" not in body


# --------------------------------------------------------- resource exhaustion

def test_the_slowest_allowed_request_finishes_quickly(app):
    worst = 0.0
    for scenario in ("order-status", "barge-in", "quiet-caller"):
        for detector in ("fixed", "adaptive"):
            for noise in (-80, -12):
                started = time.perf_counter()
                status, _, _ = simulate(app, {"scenario": scenario, "detector": detector, "noise_db": noise})
                worst = max(worst, time.perf_counter() - started)
                assert status in (200, 429, 503)
    assert worst < 5.0, worst


def test_a_concurrent_burst_is_served_or_shed_never_broken():
    app = make_app()
    results, lock = [], threading.Lock()

    def worker():
        status, headers, body = simulate(app, {"scenario": "order-status", "noise_db": -30})
        with lock:
            results.append((status, body))

    threads = [threading.Thread(target=worker) for _ in range(40)]
    started = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    assert len(results) == 40
    assert {s for s, _ in results} <= {200, 429, 503}
    assert any(s == 200 for s, _ in results)
    for status, body in results:
        json.loads(body)
    assert time.perf_counter() - started < 60


def test_a_flood_from_one_address_is_limited_with_the_default_limits():
    app = App()
    codes = [simulate(app, {"scenario": "quiet-caller"})[0] for _ in range(60)]
    assert 429 in codes


# ---------------------------------------------------------------- secrets

def test_no_secret_shaped_strings_in_tracked_files():
    import re
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    files = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True).stdout.split()
    pattern = re.compile(r"(sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|"
                         r"-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[abp]-[A-Za-z0-9-]{10,})")
    for name in files:
        path = root / name
        if not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        assert not pattern.search(path.read_text("utf-8", "ignore")), name


def test_dot_segments_inside_the_site_only_reach_the_same_listed_file(app):
    status, _, body = call(app, "GET", "/./index.html/.")
    reference = call(app, "GET", "/index.html")[2]
    assert status == 404 or body == reference

import io
import json
import threading

import pytest

from voice_agent_lab import web
from voice_agent_lab.web import App, RateLimiter, RequestError, SimulationRequest, parse_request


def call(app, method="GET", path="/", body=b"", headers=None, content_type="application/json", **extra):
    """Make one request to a WSGI app. Returns (status, headers dict, body bytes)."""
    environ = {
        "REQUEST_METHOD": method,
        "PATH_INFO": path,
        "wsgi.input": io.BytesIO(body),
        "CONTENT_LENGTH": str(len(body)),
        "REMOTE_ADDR": "203.0.113.7",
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
        captured["headers"] = dict(response_headers)

    chunks = app(environ, start_response)
    return captured["status"], captured["headers"], b"".join(chunks)


def post(app, payload, **options):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return call(app, "POST", "/api/simulate", body, **options)


def fake_runner(request):
    return {"ok": True, "scenario": request.scenario, "noise_db": request.noise_db,
            "detector": request.detector}


@pytest.fixture
def app():
    return App(runner=fake_runner, limiter=RateLimiter(per_key=1000, everyone_per_minute=10**6))


# ----------------------------------------------------------------- endpoints

def test_health(app):
    status, headers, body = call(app, path="/api/health")
    assert status == 200
    assert json.loads(body) == {"status": "ok", "fake_providers": True, "live_chat": False}
    assert headers["Cache-Control"] == "no-store"


def test_scenarios_lists_the_scripted_calls(app):
    status, _, body = call(app, path="/api/scenarios")
    data = json.loads(body)
    assert status == 200
    assert [s["id"] for s in data["scenarios"]] == list(web.SCENARIOS)
    assert data["detectors"] == ["fixed", "adaptive"]
    assert "fake" in data["notice"]


def test_simulate_runs_the_real_pipeline_with_fake_providers():
    status, _, body = post(App(), {"scenario": "order-status"})
    result = json.loads(body)
    assert status == 200
    assert result["ok"] and result["fake_providers"]
    assert [t["outcome"] for t in result["turns"]] == ["response_finished"] * 2
    assert result["turns"][0]["agent_said"] == "It shipped yesterday and arrives on Friday."
    first, second = result["vad"]["segments"]
    assert first["start_ms"] == 400  # after the lead-in
    # the second line starts when the first reply ends, which varies by a few frames
    assert 2000 < second["start_ms"] < 3500
    kinds = [e["kind"] for e in result["timeline"]]
    assert kinds.count("response_finished") == 2
    assert set(result["latency"]) >= {"endpoint", "stt", "total"}
    assert result["latency"]["endpoint"]["p50_ms"] == 300.0  # the VAD's min_silence_ms
    assert result["cost"]["illustrative_rates"] and result["cost"]["per_minute"] > 0
    assert 0 < len(result["waveform"]["level_db"]) <= web.MAX_WAVEFORM_POINTS
    assert all(-121 <= v <= 0 for v in result["waveform"]["level_db"])


def test_downsampled_series_report_the_time_step_of_each_point():
    """The chart maps point i to time i * step_ms, so the step must cover the whole call."""
    result = json.loads(post(App(), {"scenario": "barge-in"})[2])  # longer than 240 frames
    for series in (result["waveform"]["level_db"], result["vad"]["threshold_db"]):
        step = result["waveform"]["step_ms"] if series is result["waveform"]["level_db"] else result["vad"]["step_ms"]
        assert step % result["waveform"]["frame_ms"] == 0
        assert len(series) * step >= result["duration_ms"] - step
        assert len(series) * step < result["duration_ms"] + 2 * step
    assert result["waveform"]["step_ms"] > result["waveform"]["frame_ms"]


def test_a_noisy_line_defeats_the_fixed_detector_and_not_the_adaptive_one():
    fixed = json.loads(post(App(), {"scenario": "order-status", "noise_db": -35})[2])
    adaptive = json.loads(
        post(App(), {"scenario": "order-status", "noise_db": -35, "detector": "adaptive"})[2]
    )
    assert not fixed["ok"]
    assert [t["outcome"] for t in fixed["turns"]] == ["ignored", "ignored"]
    assert fixed["vad"]["segments"] == [{"start_ms": 0, "end_ms": fixed["duration_ms"]}]
    assert adaptive["ok"]
    assert len(adaptive["vad"]["segments"]) == 2


def test_the_interruption_scenario_reports_the_interrupted_reply():
    result = json.loads(post(App(), {"scenario": "barge-in"})[2])
    assert [t["outcome"] for t in result["turns"]] == ["interrupted", "response_finished"]
    assert result["ok"]
    assert "interrupted" in [e["kind"] for e in result["timeline"]]


def test_the_quiet_caller_is_missed_by_the_fixed_detector_only():
    fixed = json.loads(post(App(), {"scenario": "quiet-caller"})[2])
    adaptive = json.loads(post(App(), {"scenario": "quiet-caller", "detector": "adaptive"})[2])
    assert not fixed["ok"] and fixed["vad"]["segments"] == []
    assert adaptive["ok"]


# ---------------------------------------------------------------- validation

BAD_BODIES = [
    b"",
    b"not json",
    b"[]",
    b"null",
    b"1",
    b'"order-status"',
    b"{",
    b"\xff\xfe",
    b'{"scenario": "nope"}',
    b'{"scenario": 1}',
    b'{"scenario": ["order-status"]}',
    b'{"scenario": null}',
    b"{}",
    b'{"scenario": "order-status", "extra": 1}',
    b'{"scenario": "order-status", "detector": "magic"}',
    b'{"scenario": "order-status", "detector": 1}',
    b'{"scenario": "order-status", "detector": null}',
    b'{"scenario": "order-status", "noise_db": "loud"}',
    b'{"scenario": "order-status", "noise_db": true}',
    b'{"scenario": "order-status", "noise_db": [1]}',
    b'{"scenario": "order-status", "noise_db": NaN}',
    b'{"scenario": "order-status", "noise_db": Infinity}',
    b'{"scenario": "order-status", "noise_db": -Infinity}',
    b'{"scenario": "order-status", "noise_db": 1e999}',
    b'{"scenario": "order-status", "noise_db": 0}',
    b'{"scenario": "order-status", "noise_db": 10}',
    b'{"scenario": "order-status", "noise_db": -200}',
    b'{"scenario": "order-status", "noise_db": -1e308}',
    b"[" * 1000 + b"]" * 1000,
    b'{"scenario": "order-status", "scenario": "x"}',
    b'{"__proto__": {"scenario": "order-status"}}',
]


@pytest.mark.parametrize("body", BAD_BODIES)
def test_bad_bodies_are_rejected_with_400(app, body):
    status, _, response = post(app, body)
    assert status == 400, body
    assert set(json.loads(response)) == {"error"}


def test_valid_noise_levels_are_accepted_at_the_edges(app):
    for noise in (-80, -12, -35.5, None):
        assert post(app, {"scenario": "order-status", "noise_db": noise})[0] == 200


def test_unicode_and_control_characters_in_strings_are_just_unknown_values(app):
    for text in ("é" * 50, "\u0000", "<script>alert(1)</script>", "\ud83d\ude00", "a\r\nSet-Cookie: x=1"):
        status, headers, body = post(app, {"scenario": text})
        assert status == 400
        assert text not in body.decode()  # never echoed back
        assert "Set-Cookie" not in headers


def test_oversized_bodies_are_refused_before_they_are_read(app):
    big = b'{"scenario":"order-status","pad":"' + b"a" * 5000 + b'"}'
    assert post(app, big)[0] == 413
    # a lying Content-Length cannot make the app read more than the limit
    status, _, _ = call(app, "POST", "/api/simulate", b"{}", CONTENT_LENGTH="99999999999")
    assert status == 413


@pytest.mark.parametrize("length", ["-1", "abc", "1e3", "0x10"])
def test_bad_content_lengths(app, length):
    status, _, _ = call(app, "POST", "/api/simulate", b"{}", CONTENT_LENGTH=length)
    assert status == 400


def test_content_type_must_be_json(app):
    for kind in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data", ""):
        assert post(app, {"scenario": "order-status"}, content_type=kind)[0] == 415
    ok = post(app, {"scenario": "order-status"}, content_type="application/json; charset=utf-8")
    assert ok[0] == 200


def test_parse_request_returns_clean_values():
    parsed = parse_request(b'{"scenario": "barge-in", "noise_db": -40, "detector": "adaptive"}')
    assert parsed == SimulationRequest("barge-in", -40.0, "adaptive")
    assert isinstance(parsed.noise_db, float)
    with pytest.raises(RequestError):
        parse_request(b"x" * (web.MAX_BODY_BYTES + 1))


# ----------------------------------------------------- methods, paths, headers

def test_method_confusion(app):
    for method in ("GET", "PUT", "DELETE", "PATCH", "OPTIONS"):
        status, headers, _ = call(app, method, "/api/simulate")
        assert status == 405 and headers["Allow"] == "POST"
    for method in ("POST", "PUT", "DELETE"):
        status, headers, _ = call(app, method, "/api/health")
        assert status == 405 and headers["Allow"] == "GET"
    assert call(app, "POST", "/index.html")[0] == 405


def test_head_has_no_body(app):
    status, headers, body = call(app, "HEAD", "/api/health")
    assert status == 200 and body == b""


def test_unknown_api_paths_are_404(app):
    for path in ("/api/", "/api/nope", "/api/health/", "/api/simulate/x", "/api/%2e%2e/health"):
        assert call(app, path=path)[0] == 404


def test_responses_carry_security_headers_and_no_cors(app):
    for status, headers, _ in (call(app, path="/api/health"), call(app, path="/nothing")):
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["X-Frame-Options"] == "DENY"
        assert "default-src 'none'" in headers["Content-Security-Policy"]
        assert not any(name.lower().startswith("access-control") for name in headers)


def test_cross_origin_posts_are_refused(app):
    body = {"scenario": "order-status"}
    assert post(app, body, headers={"Origin": "https://evil.example"})[0] == 403
    assert post(app, body, headers={"Origin": "null"})[0] == 403
    assert post(app, body, headers={"Origin": "https://demo.test"})[0] == 200
    assert post(app, body)[0] == 200  # no Origin: not a browser cross-site request


def test_an_internal_error_is_not_leaked():
    def broken(request):
        raise RuntimeError("secret path /home/x and a key sk-123")

    status, _, body = post(App(runner=broken), {"scenario": "order-status"})
    assert status == 500
    assert json.loads(body) == {"error": "internal error"}


# ------------------------------------------------------------- static files

@pytest.fixture
def site(tmp_path):
    root = tmp_path / "public"
    root.mkdir()
    (root / "index.html").write_text("<h1>hi</h1>")
    (root / "app.js").write_text("1")
    (root / "notes.py").write_text("secret = 1")
    (tmp_path / "outside.html").write_text("outside")
    return App(static_dir=root, runner=fake_runner)


def test_static_files_are_served_with_the_right_type(site):
    status, headers, body = call(site, path="/")
    assert (status, body) == (200, b"<h1>hi</h1>")
    assert headers["Content-Type"].startswith("text/html")
    assert call(site, path="/app.js")[1]["Content-Type"].startswith("text/javascript")


@pytest.mark.parametrize(
    "path",
    [
        "/../outside.html",
        "/..%2foutside.html",
        "/%2e%2e/outside.html",
        "/./../outside.html",
        "//etc/passwd",
        "/\\..\\outside.html",
        "/app.js\x00.html",
        "/notes.py",
        "/missing.html",
        "/.git/config",
        "/index.html/",
    ],
)
def test_path_traversal_and_unlisted_files_are_404(site, path):
    status, _, body = call(site, path=path)
    assert status == 404
    assert b"outside" not in body and b"secret" not in body


def test_a_symlink_out_of_the_site_is_not_followed(tmp_path):
    root = tmp_path / "public"
    root.mkdir()
    (tmp_path / "private.html").write_text("private")
    (root / "link.html").symlink_to(tmp_path / "private.html")
    assert call(App(static_dir=root), path="/link.html")[0] == 404


# -------------------------------------------------------- limits and floods

def test_the_rate_limiter_allows_a_burst_then_refills():
    now = [0.0]
    limiter = RateLimiter(per_key=3, per_minute_each=60, everyone_per_minute=10**6, clock=lambda: now[0])
    assert [limiter.allow("a") for _ in range(4)] == [True, True, True, False]
    assert limiter.allow("b")  # another client has its own bucket
    now[0] += 1.0  # 60 per minute = one token a second
    assert limiter.allow("a") and not limiter.allow("a")


def test_the_everyone_bucket_stops_a_flood_from_many_addresses():
    now = [0.0]
    limiter = RateLimiter(per_key=5, per_minute_each=60, everyone_per_minute=12, clock=lambda: now[0])
    allowed = sum(limiter.allow(f"ip-{n}") for n in range(100))
    assert allowed == 2  # everyone_per_minute / 6


def test_the_rate_limiter_forgets_old_keys_to_bound_memory():
    limiter = RateLimiter(per_key=5, everyone_per_minute=10**9, max_keys=50)
    for n in range(500):
        limiter.allow(f"ip-{n}")
    assert len(limiter._buckets) <= 50


def test_a_flood_gets_429_with_retry_after():
    app = App(runner=fake_runner, limiter=RateLimiter(per_key=2, per_minute_each=1))
    statuses = [post(app, {"scenario": "order-status"}) for _ in range(5)]
    assert [s[0] for s in statuses] == [200, 200, 429, 429, 429]
    assert statuses[2][1]["Retry-After"]


def test_invalid_requests_do_not_spend_rate_limit_tokens():
    app = App(runner=fake_runner, limiter=RateLimiter(per_key=2, per_minute_each=1))
    for _ in range(10):
        assert post(app, b"nope")[0] == 400
    assert post(app, {"scenario": "order-status"})[0] == 200


def test_forwarded_for_is_ignored_unless_the_proxy_is_trusted():
    limiter = RateLimiter(per_key=1, per_minute_each=1, everyone_per_minute=10**6)
    app = App(runner=fake_runner, limiter=limiter, trust_proxy=False)
    first = post(app, {"scenario": "order-status"}, headers={"X-Forwarded-For": "1.1.1.1"})
    second = post(app, {"scenario": "order-status"}, headers={"X-Forwarded-For": "2.2.2.2"})
    assert (first[0], second[0]) == (200, 429)


def test_only_the_last_forwarded_address_is_used_behind_a_trusted_proxy():
    limiter = RateLimiter(per_key=1, per_minute_each=1, everyone_per_minute=10**6)
    app = App(runner=fake_runner, limiter=limiter, trust_proxy=True)
    body = {"scenario": "order-status"}
    # the client forges the first entries; the proxy appends the real address last
    one = post(app, body, headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.1"})
    two = post(app, body, headers={"X-Forwarded-For": "8.8.8.8, 198.51.100.1"})
    assert (one[0], two[0]) == (200, 429)


def test_too_many_simulations_at_once_get_503():
    entered, release = threading.Event(), threading.Event()

    def slow(request):
        entered.set()
        release.wait(5)
        return {"ok": True}

    app = App(runner=slow, max_concurrent=1, limiter=RateLimiter(per_key=100, everyone_per_minute=10**6))
    first = []
    worker = threading.Thread(target=lambda: first.append(post(app, {"scenario": "order-status"})))
    worker.start()
    assert entered.wait(5)
    status, headers, _ = post(app, {"scenario": "order-status"})
    release.set()
    worker.join(5)
    assert status == 503 and headers["Retry-After"]
    assert first[0][0] == 200
    assert post(app, {"scenario": "order-status"}, headers={})[0] == 200  # the slot was freed


def test_the_slot_is_freed_when_a_simulation_fails():
    def broken(request):
        raise RuntimeError("boom")

    app = App(runner=broken, max_concurrent=1, limiter=RateLimiter(per_key=100, everyone_per_minute=10**6))
    assert [post(app, {"scenario": "order-status"})[0] for _ in range(3)] == [500, 500, 500]


# -------------------------------------------------------------- the entrypoint

def test_the_vercel_entrypoint_exposes_a_working_wsgi_app():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "app.py"
    spec = importlib.util.spec_from_file_location("entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    status, _, body = call(module.app, path="/api/health")
    assert status == 200 and json.loads(body)["status"] == "ok"
    status, _, body = call(module.app, path="/")
    assert status == 200 and b"voice-agent-lab" in body


def test_the_real_pipeline_taps_see_every_frame_and_event():
    import asyncio

    from voice_agent_lab import FakeLLM, FakeSTT, FakeTTS
    from voice_agent_lab.simulate import Agent, CallerTurn, Scenario, simulate_call

    frames, events = [], []
    record = asyncio.run(
        simulate_call(
            Scenario("tap", (CallerTurn("hello there"),)),
            Agent(FakeSTT(["hello there"]), FakeLLM(["Hi."]), FakeTTS(ms_per_char=10)),
            speed=20,
            on_frame=frames.append,
            on_event=events.append,
        )
    )
    assert record.error is None
    assert all(len(frame) == 320 for frame in frames) and len(frames) > 20
    assert [e.kind for e in events][-1] == "response_finished"

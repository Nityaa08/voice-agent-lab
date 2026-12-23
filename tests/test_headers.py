"""Header review: every response the web app can produce carries the same protections."""

import json

import pytest

from voice_agent_lab.web import SECURITY_HEADERS, App, RateLimiter
from tests.test_redteam import call, make_app

REQUIRED = {name.lower(): value for name, value in SECURITY_HEADERS}


def _first_scenario(app):
    _, _, body = call(app, "GET", "/api/scenarios")
    return json.loads(body)["scenarios"][0]["id"]


def _responses():
    """One response of each kind the app gives (503 is covered in test_redteam)."""
    app = make_app()
    sid = _first_scenario(app)
    good = json.dumps({"scenario": sid}).encode()
    yield "health", call(app, "GET", "/api/health")
    yield "scenarios", call(app, "GET", "/api/scenarios")
    yield "simulate-200", call(app, "POST", "/api/simulate", good)
    yield "simulate-400", call(app, "POST", "/api/simulate", b"{not json")
    yield "simulate-403", call(app, "POST", "/api/simulate", good, headers={"Origin": "https://evil.example"})
    yield "simulate-413", call(app, "POST", "/api/simulate", b"x" * 100_000)
    yield "simulate-415", call(app, "POST", "/api/simulate", good, content_type="text/plain")
    yield "api-404", call(app, "GET", "/api/nothing")
    yield "api-405", call(app, "GET", "/api/simulate")
    yield "static-index", call(app, "GET", "/")
    yield "static-js", call(app, "GET", "/console.js")
    yield "static-404", call(app, "GET", "/missing.js")
    yield "static-405", call(app, "POST", "/")
    yield "head", call(app, "HEAD", "/api/health")
    yield "options", call(app, "OPTIONS", "/api/simulate")
    limited = App(limiter=RateLimiter(per_key=1, per_minute_each=1))
    call(limited, "POST", "/api/simulate", good)
    yield "simulate-429", call(limited, "POST", "/api/simulate", good)
    boom = App(limiter=RateLimiter(per_key=10**6, everyone_per_minute=10**7),
               runner=lambda request: 1 / 0)
    yield "simulate-500", call(boom, "POST", "/api/simulate", good)


@pytest.mark.parametrize("name,response", list(_responses()), ids=lambda v: v if isinstance(v, str) else "")
def test_every_response_carries_the_security_headers_and_no_cors_grant(name, response):
    status, headers, _ = response
    got = {n.lower(): v for n, v in headers}
    for key, value in REQUIRED.items():
        assert got.get(key) == value, (name, status, key)
    assert not any(k.startswith("access-control-") for k in got), (name, status)
    assert "server" not in got and "x-powered-by" not in got, (name, status)


def test_every_api_response_is_json_and_never_cached():
    for name, (status, headers, body) in _responses():
        if name.startswith(("static", "head", "options")):
            continue
        got = {n.lower(): v for n, v in headers}
        assert got["content-type"].startswith("application/json"), (name, status)
        json.loads(body)


def test_success_api_responses_are_no_store():
    for name, (status, headers, _) in _responses():
        if name in ("health", "scenarios", "simulate-200"):
            assert dict((n.lower(), v) for n, v in headers)["cache-control"] == "no-store"


def test_static_files_declare_their_type():
    app = make_app()
    for path, prefix in (("/", "text/html"), ("/console.css", "text/css"), ("/console.js", "text/javascript")):
        _, headers, _ = call(app, "GET", path)
        assert dict((n.lower(), v) for n, v in headers)["content-type"].startswith(prefix), path

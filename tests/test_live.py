"""Live mode is off by default and, when on, is tested with a fake transport only."""

import datetime
import json

import pytest

from test_web import call
from voice_agent_lab import live
from voice_agent_lab.live import LiveChat, LiveConfig, LiveError
from voice_agent_lab.web import App, RateLimiter

TOKEN = "t" * 40
ENV = {
    "LIVE_MODE": "1",
    "LIVE_ACCESS_TOKEN": TOKEN,
    "LLM_API_KEY": "sk-fake-key-for-tests",
    "LLM_MODEL": "test-model",
}


def sse(text):
    chunks = [{"choices": [{"delta": {"content": text}, "finish_reason": None}]},
              {"choices": [{"delta": {}, "finish_reason": "stop"}]}]
    return [f"data: {json.dumps(c)}\n".encode() for c in chunks] + [b"data: [DONE]\n"]


class Resp:
    def __init__(self, lines):
        self.lines = lines

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        pass


class Transport:
    def __init__(self, text="Hello from the fake model."):
        self.text, self.calls = text, []

    def __call__(self, url, headers, body, timeout_s):
        self.calls.append((url, headers, json.loads(body), timeout_s))
        return Resp(sse(self.text))


def make_app(env=ENV, send=None, **kw):
    chat = LiveChat(LiveConfig.from_env(env), env, send=send or Transport(), **kw)
    return App(live=chat, limiter=RateLimiter(per_key=1000, everyone_per_minute=10**6)), chat


def ask(app, payload, token=TOKEN, **extra):
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    return call(app, "POST", "/api/live-chat", body, headers=headers, **extra)


# off by default ----------------------------------------------------------
def test_default_app_has_no_live_route():
    app = App()
    status, _, body = call(app, "POST", "/api/live-chat", b'{"text":"hi"}')
    assert status == 404
    status, _, body = call(app, "GET", "/api/health")
    assert json.loads(body)["live_chat"] is False


@pytest.mark.parametrize("drop", ["LIVE_MODE", "LIVE_ACCESS_TOKEN", "LLM_API_KEY", "LLM_MODEL"])
def test_any_missing_variable_turns_it_off(drop):
    env = {k: v for k, v in ENV.items() if k != drop}
    assert LiveConfig.from_env(env) is None
    assert LiveChat.from_env(env) is None


@pytest.mark.parametrize(
    "change",
    [
        {"LIVE_MODE": "true"}, {"LIVE_MODE": "0"}, {"LIVE_MODE": ""},
        {"LIVE_ACCESS_TOKEN": "short"}, {"LIVE_ACCESS_TOKEN": "x" * 31},
        {"LIVE_ACCESS_TOKEN": "é" * 40}, {"LIVE_ACCESS_TOKEN": "a" * 40 + "\n"},
        {"LLM_API_KEY": "   "}, {"LLM_MODEL": "  "},
        {"LIVE_MAX_REQUESTS_PER_DAY": "0"}, {"LIVE_MAX_REQUESTS_PER_DAY": "-3"},
        {"LIVE_MAX_REQUESTS_PER_DAY": "abc"}, {"LIVE_MAX_REQUESTS_PER_DAY": "100000"},
        {"LLM_BASE_URL": "http://api.example.com/v1"},
    ],
)
def test_invalid_configuration_fails_closed(change):
    assert LiveChat.from_env({**ENV, **change}) is None


def test_valid_environment_enables_it():
    chat = LiveChat.from_env(ENV)
    assert chat is not None
    assert "ttt" not in repr(chat._config)  # the token is not in the repr


def test_module_level_application_is_fake_only_without_env(monkeypatch):
    from voice_agent_lab import web
    assert web.application._live is None


# authentication ----------------------------------------------------------
def test_missing_or_wrong_token_is_401_and_never_reaches_the_model():
    transport = Transport()
    app, _ = make_app(send=transport)
    for token in (None, "", "wrong", TOKEN[:-1], TOKEN + "x", "t" * 100):
        status, headers, body = ask(app, {"text": "hi"}, token=token)
        assert status == 401, token
        assert headers["WWW-Authenticate"] == "Bearer"
        assert json.loads(body) == {"error": "unauthorized"}
    status, *_ = call(app, "POST", "/api/live-chat", b'{"text":"hi"}',
                      headers={"Authorization": f"Basic {TOKEN}"})
    assert status == 401
    assert transport.calls == []


def test_token_check_is_constant_time_compare(monkeypatch):
    used = []
    real = live.hmac.compare_digest
    monkeypatch.setattr(live.hmac, "compare_digest", lambda a, b: used.append(1) or real(a, b))
    app, _ = make_app()
    ask(app, {"text": "hi"}, token="nope")
    assert used


def test_guessing_tokens_is_rate_limited():
    chat = LiveChat(LiveConfig.from_env(ENV), ENV, send=Transport())
    app = App(live=chat, limiter=RateLimiter(per_key=3, everyone_per_minute=1000))
    codes = [ask(app, {"text": "hi"}, token="bad")[0] for _ in range(6)]
    assert codes[:3] == [401] * 3 and 429 in codes[3:]


def test_cross_origin_request_is_refused():
    app, _ = make_app()
    status, *_ = ask(app, {"text": "hi"}, HTTP_ORIGIN="https://evil.test")
    assert status == 403


# the happy path and its caps ----------------------------------------------
def test_reply_and_what_is_sent_to_the_model():
    transport = Transport()
    app, _ = make_app(send=transport)
    status, headers, body = ask(app, {"text": "  what are your hours?  "})
    assert status == 200
    assert json.loads(body) == {"reply": "Hello from the fake model.", "remaining_today": 49}
    assert headers["Cache-Control"] == "no-store"
    url, sent_headers, payload, timeout = transport.calls[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert payload["model"] == "test-model"
    assert payload["max_completion_tokens"] == live.MAX_TOKENS
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert payload["messages"][1]["content"] == "what are your hours?"
    assert timeout == live.TIMEOUT_S


def test_reply_is_capped_in_length():
    app, _ = make_app(send=Transport("x" * 5000))
    _, _, body = ask(app, {"text": "hi"})
    assert len(json.loads(body)["reply"]) == live.MAX_REPLY_CHARS


def test_daily_cap_and_reset():
    day = [datetime.date(2026, 12, 22)]
    env = {**ENV, "LIVE_MAX_REQUESTS_PER_DAY": "2"}
    transport = Transport()
    app, _ = make_app(env, send=transport, today=lambda: day[0])
    assert [ask(app, {"text": "hi"})[0] for _ in range(4)] == [200, 200, 429, 429]
    assert len(transport.calls) == 2  # the cap stops calls before they reach the model
    day[0] += datetime.timedelta(days=1)
    assert ask(app, {"text": "hi"})[0] == 200


def test_failed_model_calls_still_use_budget_and_hide_details():
    def broken(url, headers, body, timeout_s):
        raise OSError("secret-host.internal refused sk-fake-key-for-tests")

    env = {**ENV, "LIVE_MAX_REQUESTS_PER_DAY": "2"}
    app, _ = make_app(env, send=broken)
    status, _, body = ask(app, {"text": "hi"})
    assert status == 502
    assert json.loads(body) == {"error": "the model is unavailable"}
    assert b"secret-host" not in body and b"sk-fake" not in body
    ask(app, {"text": "hi"})
    assert ask(app, {"text": "hi"})[0] == 429


# validation --------------------------------------------------------------
@pytest.mark.parametrize(
    "payload",
    [
        b"", b"not json", b"[]", b"null", b'"text"', b"{}", b'{"text": 5}', b'{"text": null}',
        b'{"text": ""}', b'{"text": "   "}', b'{"text": ["a"]}', b'{"text": "hi", "extra": 1}',
        b'{"text": NaN}', b'{"text": "a\\u0000b"}', b'{"text": "a\\u001bb"}',
        b"\xff\xfe", ("[" * 1500).encode(),
        json.dumps({"text": "x" * (live.MAX_TEXT_CHARS + 1)}).encode(),
    ],
)
def test_bad_bodies_are_400_and_cost_no_budget(payload):
    transport = Transport()
    app, chat = make_app(send=transport)
    status, _, _ = ask(app, payload)
    assert status == 400
    assert transport.calls == [] and chat._used == 0


def test_text_at_the_limit_unicode_and_newlines_are_fine():
    app, _ = make_app()
    assert ask(app, {"text": "é" * live.MAX_TEXT_CHARS})[0] == 200
    assert ask(app, {"text": "line one\nline two\t🙂"})[0] == 200


def test_wrong_content_type_and_oversized_body():
    app, _ = make_app()
    assert ask(app, b'{"text":"hi"}', content_type="text/plain")[0] == 415
    assert ask(app, b"x" * 5000)[0] == 413


def test_only_post_is_allowed():
    app, _ = make_app()
    for method in ("GET", "PUT", "DELETE", "PATCH"):
        status, headers, _ = call(app, method, "/api/live-chat",
                                  headers={"Authorization": f"Bearer {TOKEN}"})
        assert status == 405 and headers["Allow"] == "POST"


def test_token_never_appears_in_responses():
    app, _ = make_app()
    for response in (ask(app, {"text": "hi"}), ask(app, b"junk"), ask(app, {"text": "hi"}, token="x")):
        text = repr(response)
        assert TOKEN not in text and "sk-fake-key-for-tests" not in text
    _, _, body = call(app, "GET", "/api/health")
    assert TOKEN.encode() not in body


def test_simulation_endpoint_still_fake_when_live_is_on():
    app, _ = make_app()
    status, _, body = call(app, "GET", "/api/health")
    assert json.loads(body) == {"status": "ok", "fake_providers": True, "live_chat": True}

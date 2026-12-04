import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voice_agent_lab import LLMError, LLMProvider, Message
from voice_agent_lab.chat_completions import ChatCompletionsConfig, ChatCompletionsLLM

HELLO = [Message("system", "Be brief."), Message("user", "hello")]


def event(content=None, finish=None, role=None):
    delta = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    return f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': finish}]})}"


DONE = "data: [DONE]"
REPLY = [event("", role="assistant"), event("Hi "), event("there."), event(finish="stop"), DONE]


class FakeResponse:
    def __init__(self, lines, fail_with=None):
        self.lines = [f"{line}\n".encode() for line in lines]
        self.fail_with = fail_with
        self.read = 0
        self.closed = False

    def __iter__(self):
        for line in self.lines:
            self.read += 1
            yield line
            yield b"\n"
        if self.fail_with:
            raise self.fail_with

    def close(self):
        self.closed = True


def make(response, seen=None, **settings):
    def send(url, headers, body, timeout_s):
        if seen is not None:
            seen.update(url=url, headers=headers, body=json.loads(body), timeout_s=timeout_s)
        return response

    config = ChatCompletionsConfig(model="test-model", **settings)
    return ChatCompletionsLLM(config, api_key="test-key", send=send)


def test_request_shape():
    seen = {}
    list(make(FakeResponse(REPLY), seen).stream(HELLO))
    assert seen == {
        "url": "https://api.openai.com/v1/chat/completions",
        "headers": {"Authorization": "Bearer test-key", "Content-Type": "application/json"},
        "body": {
            "model": "test-model",
            "stream": True,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "hello"},
            ],
        },
        "timeout_s": 10.0,
    }


@pytest.mark.parametrize("field", ["max_completion_tokens", "max_tokens"])
def test_reply_length_limit_uses_the_configured_field(field):
    seen = {}
    extra = {} if field == "max_completion_tokens" else {"max_tokens_field": field}
    list(make(FakeResponse(REPLY), seen, max_tokens=80, **extra).stream(HELLO))
    assert seen["body"][field] == 80


def test_yields_text_deltas_and_closes_the_connection():
    response = FakeResponse(REPLY)
    assert list(make(response).stream(HELLO)) == ["Hi ", "there."]
    assert response.closed


def test_ignores_comments_other_fields_and_chunks_without_choices():
    usage = 'data: {"choices": [], "usage": {"total_tokens": 3}}'
    response = FakeResponse([": keep-alive", "event: message", event("ok"), usage, DONE])
    assert list(make(response).stream(HELLO)) == ["ok"]


def test_finish_reason_is_enough_when_done_line_is_missing():
    response = FakeResponse([event("ok"), event(finish="stop")])
    assert list(make(response).stream(HELLO)) == ["ok"]


@pytest.mark.parametrize(
    "lines, message",
    [
        ([event("Your balance is")], "ended early"),
        ([event("Your balance is"), event(finish="length"), DONE], "length"),
        ([event(finish="content_filter"), DONE], "content_filter"),
        (['data: {"error": {"message": "overloaded"}}'], "overloaded"),
        (["data: not json"], "unreadable"),
        (['data: {"choices": [5]}'], "unreadable"),
    ],
)
def test_incomplete_or_broken_replies_raise(lines, message):
    response = FakeResponse(lines)
    with pytest.raises(LLMError, match=message):
        list(make(response).stream(HELLO))
    assert response.closed


def test_stalled_stream_is_an_llm_error():
    response = FakeResponse([event("Hi")], fail_with=TimeoutError("timed out"))
    stream = make(response).stream(HELLO)
    assert next(stream) == "Hi"
    with pytest.raises(LLMError, match="timed out"):
        next(stream)
    assert response.closed


def test_closing_the_stream_stops_reading_and_closes_the_connection():
    response = FakeResponse(REPLY)
    stream = make(response).stream(HELLO)
    assert next(stream) == "Hi "
    stream.close()
    assert response.closed
    assert response.read == 2


def test_connect_failure_is_an_llm_error():
    def send(url, headers, body, timeout_s):
        raise OSError("no route")

    llm = ChatCompletionsLLM(ChatCompletionsConfig(model="m"), api_key="k", send=send)
    with pytest.raises(LLMError, match="no route"):
        list(llm.stream(HELLO))


def test_key_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "from-env")
    seen = {}

    def send(url, headers, body, timeout_s):
        seen.update(headers)
        return FakeResponse(REPLY)

    list(ChatCompletionsLLM(ChatCompletionsConfig(model="m"), send=send).stream(HELLO))
    assert seen["Authorization"] == "Bearer from-env"


def test_missing_key_is_reported_for_a_remote_server(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        ChatCompletionsLLM(ChatCompletionsConfig(model="m"))


def test_local_server_needs_no_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    seen = {}

    def send(url, headers, body, timeout_s):
        seen.update(url=url, headers=headers)
        return FakeResponse(REPLY)

    config = ChatCompletionsConfig(model="m", base_url="http://localhost:11434/v1/")
    list(ChatCompletionsLLM(config, send=send).stream(HELLO))
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in seen["headers"]


@pytest.mark.parametrize("url", ["http://api.example.com/v1", "api.example.com/v1", "ftp://x/v1"])
def test_refuses_to_send_the_key_without_tls(url):
    with pytest.raises(ValueError, match="https"):
        ChatCompletionsConfig(model="m", base_url=url)


def test_satisfies_the_provider_interface():
    assert isinstance(make(FakeResponse(REPLY)), LLMProvider)


@contextmanager
def local_server(status, body, headers=()):
    """A real HTTP server on this machine, to exercise the default transport."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            requests.append((self.path, json.loads(self.rfile.read(length))))
            self.send_response(status)
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body.encode())

        do_GET = do_POST

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()


def local_llm(base_url):
    config = ChatCompletionsConfig(model="m", base_url=base_url, timeout_s=5)
    return ChatCompletionsLLM(config, api_key="secret")


def test_default_transport_streams_over_http(monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")  # must not be used for localhost
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    body = "".join(f"{line}\n\n" for line in REPLY)
    with local_server(200, body) as (url, requests):
        assert list(local_llm(url).stream(HELLO)) == ["Hi ", "there."]
    assert requests[0][0] == "/v1/chat/completions"


def test_http_error_reports_status_and_server_message():
    with local_server(401, '{"error": {"message": "bad key"}}') as (url, _):
        with pytest.raises(LLMError, match="401.*bad key"):
            list(local_llm(url).stream(HELLO))


def test_redirects_are_not_followed():
    with local_server(302, "", headers=[("Location", "/elsewhere")]) as (url, requests):
        with pytest.raises(LLMError, match="302"):
            list(local_llm(url).stream(HELLO))
    assert len(requests) == 1


def test_a_malformed_key_is_rejected_without_echoing_it():
    with pytest.raises(LLMError) as caught:
        ChatCompletionsLLM(ChatCompletionsConfig(model="m"), api_key="sk-abc\nX-Evil: 1")
    assert "sk-abc" not in str(caught.value)


def test_surrounding_whitespace_is_removed_from_the_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "from-file\n")
    seen = {}

    def send(url, headers, body, timeout_s):
        seen.update(headers)
        return FakeResponse(REPLY)

    list(ChatCompletionsLLM(ChatCompletionsConfig(model="m"), send=send).stream(HELLO))
    assert seen["Authorization"] == "Bearer from-file"


def test_messages_are_captured_when_the_stream_is_requested():
    seen = {}
    history = list(HELLO)
    stream = make(FakeResponse(REPLY), seen).stream(history)
    history.append(Message("assistant", "later"))
    list(stream)
    assert len(seen["body"]["messages"]) == 2


@pytest.mark.parametrize("chunked", [False, True])
def test_default_transport_delivers_each_delta_as_it_arrives(chunked):
    first_delta_seen = threading.Event()
    seen_in_time = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1" if chunked else "HTTP/1.0"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.write(event("one "))
            seen_in_time.append(first_delta_seen.wait(2))  # hold back the rest
            self.write(DONE)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")

        def write(self, line):
            data = f"{line}\n\n".encode()
            if chunked:
                data = f"{len(data):x}\r\n".encode() + data + b"\r\n"
            self.wfile.write(data)
            self.wfile.flush()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        stream = local_llm(f"http://127.0.0.1:{server.server_port}/v1").stream(HELLO)
        assert next(stream) == "one "
        first_delta_seen.set()
        assert list(stream) == []
    finally:
        server.shutdown()
        server.server_close()
    assert seen_in_time == [True]

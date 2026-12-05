import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from voice_agent_lab import TTSError, TTSProvider
from voice_agent_lab.deepgram_tts import DeepgramTTS, DeepgramTTSConfig
from voice_agent_lab.telephony import pcm16_to_bytes

SAMPLES = [0, 1000, -1000, 32767, -32768]
AUDIO = pcm16_to_bytes(SAMPLES)


class FakeResponse:
    def __init__(self, pieces, fail_with=None, length=None):
        self.pieces = list(pieces)
        self.fail_with = fail_with
        self.length = length  # bytes still owed, as http.client reports it
        self.closed = False

    def read1(self, size):
        if self.pieces:
            return self.pieces.pop(0)
        if self.fail_with:
            raise self.fail_with
        return b""

    def close(self):
        self.closed = True


def make(response, seen=None, **settings):
    def send(url, headers, body, timeout_s):
        if seen is not None:
            seen.update(url=url, headers=headers, body=json.loads(body))
        return response

    return DeepgramTTS(DeepgramTTSConfig(**settings), api_key="test-key", send=send)


def flatten(chunks):
    return [sample for chunk in chunks for sample in chunk]


def test_request_shape():
    seen = {}
    list(make(FakeResponse([AUDIO]), seen).synthesize("Hello.", 8_000))
    url = urlsplit(seen["url"])
    assert (url.scheme, url.netloc, url.path) == ("https", "api.deepgram.com", "/v1/speak")
    assert parse_qs(url.query) == {
        "model": ["aura-2-thalia-en"],
        "encoding": ["linear16"],
        "sample_rate": ["8000"],
        "container": ["none"],  # a WAV header would be played as a click
    }
    assert seen["headers"] == {"Authorization": "Token test-key", "Content-Type": "application/json"}
    assert seen["body"] == {"text": "Hello."}


@pytest.mark.parametrize("cut", range(1, len(AUDIO)))
def test_a_sample_split_between_two_reads_is_rejoined(cut):
    response = FakeResponse([AUDIO[:cut], AUDIO[cut:]])
    assert flatten(make(response).synthesize("Hi.", 16_000)) == SAMPLES
    assert response.closed


@pytest.mark.parametrize(
    "response",
    [
        FakeResponse([AUDIO[:3]]),  # ends in the middle of a sample
        FakeResponse([]),  # no audio at all
        FakeResponse([AUDIO], length=100),  # fewer bytes than promised
        FakeResponse([AUDIO], fail_with=ConnectionResetError("reset")),
    ],
)
def test_incomplete_audio_is_an_error(response):
    with pytest.raises(TTSError):
        list(make(response).synthesize("Hi.", 16_000))
    assert response.closed


def test_connection_failure_is_an_error():
    def send(*args):
        raise ConnectionRefusedError("no")

    with pytest.raises(TTSError):
        list(DeepgramTTS(api_key="k", send=send).synthesize("Hi.", 16_000))


def test_closing_early_closes_the_response():
    response = FakeResponse([AUDIO[:4], AUDIO[4:]])
    chunks = make(response).synthesize("Hi.", 16_000)
    next(chunks)
    chunks.close()
    assert response.closed


def test_blank_text_makes_no_request():
    def send(*args):
        raise AssertionError("should not be called")

    assert list(DeepgramTTS(api_key="k", send=send).synthesize("  ", 16_000)) == []


@pytest.mark.parametrize("text, rate", [("a" * 2001, 16_000), ("hi", 44_100)])
def test_requests_the_service_would_refuse_are_rejected_up_front(text, rate):
    with pytest.raises(ValueError):
        make(FakeResponse([AUDIO])).synthesize(text, rate)


def test_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(TTSError):
        DeepgramTTS()
    monkeypatch.setenv("DEEPGRAM_API_KEY", " env-key\n")
    seen = {}

    def send(url, headers, body, timeout_s):
        seen.update(headers)
        return FakeResponse([AUDIO])

    list(DeepgramTTS(send=send).synthesize("Hi.", 16_000))
    assert seen["Authorization"] == "Token env-key"
    assert isinstance(DeepgramTTS(send=send), TTSProvider)


@pytest.mark.parametrize(
    "settings",
    [{"base_url": "http://example.com"}, {"timeout_s": 0}, {"chunk_bytes": 0}],
)
def test_unsafe_or_meaningless_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        DeepgramTTSConfig(**settings)


@contextmanager
def server(handle):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            handle(self)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_port}"
        yield DeepgramTTS(DeepgramTTSConfig(base_url=base, timeout_s=5), api_key="k")
    finally:
        httpd.shutdown()
        httpd.server_close()


def reply(handler, status, body, length=None, headers=()):
    handler.send_response(status)
    handler.send_header("Content-Length", str(len(body) if length is None else length))
    for name, value in headers:
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


def test_audio_is_delivered_while_the_server_is_still_sending():
    first_received = threading.Event()
    waited = []

    def handle(handler):
        reply(handler, 200, AUDIO[:4], length=len(AUDIO))
        waited.append(first_received.wait(5))
        handler.wfile.write(AUDIO[4:])

    with server(handle) as tts:
        chunks = tts.synthesize("Hi.", 16_000)
        got = next(chunks)
        first_received.set()
        got += flatten(chunks)
    assert got == SAMPLES
    assert waited == [True]


def test_a_dropped_connection_is_not_mistaken_for_the_end_of_the_audio():
    with server(lambda h: reply(h, 200, AUDIO[:4], length=len(AUDIO))) as tts:
        with pytest.raises(TTSError):
            list(tts.synthesize("Hi.", 16_000))


def test_http_error_status_is_reported():
    with server(lambda h: reply(h, 401, b"bad key")) as tts:
        with pytest.raises(TTSError, match="401"):
            list(tts.synthesize("Hi.", 16_000))


def test_redirects_are_refused():
    headers = [("Location", "http://127.0.0.1:1/elsewhere")]
    with server(lambda h: reply(h, 302, b"", headers=headers)) as tts:
        with pytest.raises(TTSError, match="302"):
            list(tts.synthesize("Hi.", 16_000))


def test_a_dropped_chunked_reply_is_an_error():
    def handle(handler):
        handler.protocol_version = "HTTP/1.1"
        handler.send_response(200)
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(b"4\r\n" + AUDIO[:4] + b"\r\n")  # no closing chunk
        handler.close_connection = True

    with server(handle) as tts:
        with pytest.raises(TTSError):
            list(tts.synthesize("Hi.", 16_000))

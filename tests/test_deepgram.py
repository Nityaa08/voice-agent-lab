import json
import sys
import types
from urllib.parse import parse_qs, urlsplit

import pytest

from voice_agent_lab import STTError, STTProvider, Transcript
from voice_agent_lab.deepgram import DeepgramConfig, DeepgramSTT, parse_message


def results(text, is_final=False, speech_final=False, from_finalize=False, confidence=0.9):
    return json.dumps(
        {
            "type": "Results",
            "is_final": is_final,
            "speech_final": speech_final,
            "from_finalize": from_finalize,
            "channel": {"alternatives": [{"transcript": text, "confidence": confidence}]},
        }
    )


class FakeSocket:
    """Messages in ``incoming`` are ready now; ``replies`` arrive after a control message."""

    def __init__(self, replies=None):
        self.incoming = []
        self.replies = replies or {}
        self.sent = []
        self.closed = False
        self.dropped = False
        self.timeouts = []

    def send(self, data):
        if self.dropped:
            raise ConnectionError("gone")
        self.sent.append(data)
        if isinstance(data, str):
            self.incoming.extend(self.replies.get(json.loads(data)["type"], []))

    def recv(self, timeout):
        self.timeouts.append(timeout)
        if self.incoming:
            return self.incoming.pop(0)
        if self.dropped:
            raise EOFError
        raise TimeoutError

    def close(self):
        self.closed = True


def open_stream(socket, config=None, rate=16_000, seen=None):
    def connect(url, headers):
        if seen is not None:
            seen.update(url=url, headers=headers)
        return socket

    return DeepgramSTT("test-key", config=config, connect=connect).open_stream(rate)


def test_url_and_authorization_header():
    seen = {}
    open_stream(FakeSocket(), DeepgramConfig(endpointing_ms=250), rate=8_000, seen=seen)
    url = urlsplit(seen["url"])
    assert f"{url.scheme}://{url.netloc}{url.path}" == "wss://api.deepgram.com/v1/listen"
    query = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert query == {
        "model": "nova-3",
        "language": "en",
        "encoding": "linear16",
        "sample_rate": "8000",
        "channels": "1",
        "interim_results": "true",
        "punctuate": "true",
        "endpointing": "250",
    }
    assert seen["headers"] == {"Authorization": "Token test-key"}


def test_key_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "from-env")
    seen = {}

    def connect(url, headers):
        seen.update(headers)
        return FakeSocket()

    DeepgramSTT(connect=connect).open_stream(16_000)
    assert seen == {"Authorization": "Token from-env"}


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(STTError, match="DEEPGRAM_API_KEY"):
        DeepgramSTT()


def test_satisfies_the_provider_interface():
    assert isinstance(DeepgramSTT("k"), STTProvider)


def test_parse_results_message():
    assert parse_message(results("hi", is_final=True, speech_final=True, confidence=0.5)) == (
        Transcript("hi", is_final=True, speech_final=True, confidence=0.5)
    )


@pytest.mark.parametrize("kind", ["Metadata", "SpeechStarted", "UtteranceEnd"])
def test_other_messages_carry_no_transcript(kind):
    assert parse_message(json.dumps({"type": kind})) is None


def test_error_message_raises():
    with pytest.raises(STTError, match="bad setting"):
        parse_message(json.dumps({"type": "Error", "description": "bad setting"}))


@pytest.mark.parametrize("raw", ["not json", "[]", json.dumps({"type": "Results"})])
def test_malformed_message_raises(raw):
    with pytest.raises(STTError):
        parse_message(raw)


def test_audio_is_sent_as_little_endian_pcm_and_ready_results_returned():
    socket = FakeSocket()
    stream = open_stream(socket)
    socket.incoming = [results("check"), results("check my")]
    got = stream.send_audio([1, -2])
    assert socket.sent == [b"\x01\x00\xfe\xff"]
    assert [t.text for t in got] == ["check", "check my"]
    assert set(socket.timeouts) == {0}  # never blocks while the caller is talking


def test_empty_audio_is_not_sent():
    socket = FakeSocket()
    assert open_stream(socket).send_audio([]) == []
    assert socket.sent == []


def test_finalize_waits_for_the_flushed_result():
    flushed = results("my order", is_final=True, from_finalize=True)
    socket = FakeSocket({"Finalize": [results("check", is_final=True), flushed, results("later")]})
    got = open_stream(socket).finalize()
    assert socket.sent == [json.dumps({"type": "Finalize"})]
    assert [t.text for t in got] == ["check", "my order"]


def test_finalize_gives_up_when_no_flush_marker_arrives():
    socket = FakeSocket({"Finalize": [results("check", is_final=True)]})
    stream = open_stream(socket)
    assert [t.text for t in stream.finalize()] == ["check"]
    assert all(0 <= t <= 1.0 for t in socket.timeouts)


def test_keep_alive_is_a_text_message():
    socket = FakeSocket()
    open_stream(socket).keep_alive()
    assert socket.sent == [json.dumps({"type": "KeepAlive"})]


def test_close_collects_remaining_results_until_metadata():
    socket = FakeSocket(
        {"CloseStream": [results("bye", is_final=True), json.dumps({"type": "Metadata"})]}
    )
    stream = open_stream(socket)
    assert [t.text for t in stream.close()] == ["bye"]
    assert socket.closed
    assert stream.close() == []
    with pytest.raises(STTError):
        stream.send_audio([0])


def test_close_tolerates_a_dropped_connection():
    socket = FakeSocket()
    stream = open_stream(socket)
    socket.dropped = True
    assert stream.close() == []
    assert socket.closed


def test_dropped_connection_while_streaming_raises():
    socket = FakeSocket()
    stream = open_stream(socket)
    socket.dropped = True
    with pytest.raises(STTError):
        stream.send_audio([0])


def test_connect_failure_is_an_stt_error():
    def connect(url, headers):
        raise OSError("no route")

    with pytest.raises(STTError, match="no route"):
        DeepgramSTT("k", connect=connect).open_stream(16_000)


@pytest.fixture
def stub_websockets(monkeypatch):
    """Stand-in for the optional ``websockets`` package."""

    class ConnectionClosed(Exception):
        pass

    class Socket:
        closed_by_server = False

        def send(self, data):
            if self.closed_by_server:
                raise ConnectionClosed

        def recv(self, timeout=None):
            if self.closed_by_server:
                raise ConnectionClosed
            raise TimeoutError

        def close(self):
            pass

    socket, calls = Socket(), []

    def connect(url, additional_headers):
        calls.append(additional_headers)
        return socket

    modules = {
        "websockets": types.ModuleType("websockets"),
        "websockets.exceptions": types.ModuleType("websockets.exceptions"),
        "websockets.sync": types.ModuleType("websockets.sync"),
        "websockets.sync.client": types.ModuleType("websockets.sync.client"),
    }
    modules["websockets.exceptions"].ConnectionClosed = ConnectionClosed
    modules["websockets.sync.client"].connect = connect
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return socket, calls


def test_default_connector_uses_websockets(stub_websockets):
    socket, calls = stub_websockets
    stream = DeepgramSTT("k").open_stream(16_000)
    assert calls == [{"Authorization": "Token k"}]
    assert stream.send_audio([0]) == []
    socket.closed_by_server = True
    with pytest.raises(STTError):
        stream.send_audio([0])
    assert stream.close() == []


def test_default_connector_explains_a_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "websockets.sync.client", None)
    with pytest.raises(STTError, match="pip install"):
        DeepgramSTT("k").open_stream(16_000)


def test_a_connection_lost_while_finalizing_is_an_error():
    class DropsOnFinalize(FakeSocket):
        def send(self, data):
            super().send(data)
            if isinstance(data, str):
                self.dropped = True

    stream = open_stream(DropsOnFinalize())
    with pytest.raises(STTError, match="closed the connection"):
        stream.finalize()

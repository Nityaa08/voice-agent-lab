"""Deepgram live speech-to-text behind the :mod:`voice_agent_lab.stt` interface.

The API key is read from the ``DEEPGRAM_API_KEY`` environment variable. The
default connection needs the optional ``websockets`` package
(``pip install "voice-agent-lab[deepgram]"``); any object with the same
``send`` / ``recv`` / ``close`` methods can be passed as ``connect`` instead.

Status: tested against a fake connection that follows Deepgram's documented
messages. It has not yet been run against the live service.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence
from urllib.parse import urlencode

from .stt import STTError, Transcript
from .telephony import pcm16_to_bytes

LISTEN_URL = "wss://api.deepgram.com/v1/listen"


class Connection(Protocol):
    def send(self, data: bytes | str) -> None:
        """Send audio (bytes) or a control message (str); ``ConnectionError`` if closed."""

    def recv(self, timeout: float) -> str:
        """Next message. ``TimeoutError`` if none in time, ``EOFError`` if closed."""

    def close(self) -> None: ...


Connect = Callable[[str, dict[str, str]], Connection]


@dataclass(frozen=True)
class DeepgramConfig:
    model: str = "nova-3"
    language: str = "en"
    endpointing_ms: int = 300  # silence before Deepgram marks speech_final
    finalize_timeout_s: float = 1.0
    close_timeout_s: float = 5.0

    def url(self, sample_rate: int) -> str:
        query = {
            "model": self.model,
            "language": self.language,
            "encoding": "linear16",
            "sample_rate": sample_rate,
            "channels": 1,
            "interim_results": "true",
            "punctuate": "true",
            "endpointing": self.endpointing_ms,
        }
        return f"{LISTEN_URL}?{urlencode(query)}"


def parse_message(raw: str) -> Transcript | None:
    """Turn one server message into a transcript, or ``None`` if it carries none."""
    try:
        message = json.loads(raw)
        kind = message.get("type")
        if kind == "Error":
            detail = message.get("description") or message.get("message")
            raise STTError(f"Deepgram error: {detail}")
        if kind != "Results":
            return None
        best = message["channel"]["alternatives"][0]
        return Transcript(
            best["transcript"],
            is_final=bool(message.get("is_final")),
            speech_final=bool(message.get("speech_final")),
            confidence=best.get("confidence"),
        )
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise STTError(f"unreadable message from Deepgram: {raw[:200]!r}") from error


def _websockets_connect(url: str, headers: dict[str, str]) -> Connection:
    try:
        from websockets.exceptions import ConnectionClosed
        from websockets.sync.client import connect
    except ImportError as error:
        raise STTError('install the extra first: pip install "voice-agent-lab[deepgram]"') from error

    socket = connect(url, additional_headers=headers)

    class Adapter:
        def send(self, data: bytes | str) -> None:
            try:
                socket.send(data)
            except ConnectionClosed as error:
                raise ConnectionError("connection closed") from error

        def recv(self, timeout: float) -> str:
            try:
                return socket.recv(timeout=timeout)
            except ConnectionClosed as error:
                raise EOFError("connection closed") from error

        def close(self) -> None:
            socket.close()

    return Adapter()


class DeepgramSTT:
    def __init__(
        self,
        api_key: str | None = None,
        config: DeepgramConfig | None = None,
        connect: Connect = _websockets_connect,
    ) -> None:
        self._api_key = api_key or os.environ.get("DEEPGRAM_API_KEY")
        if not self._api_key:
            raise STTError("no API key: set the DEEPGRAM_API_KEY environment variable")
        self.config = config or DeepgramConfig()
        self._connect = connect

    def open_stream(self, sample_rate: int) -> "DeepgramStream":
        headers = {"Authorization": f"Token {self._api_key}"}
        try:
            connection = self._connect(self.config.url(sample_rate), headers)
        except STTError:
            raise
        except Exception as error:  # transport libraries raise their own types
            raise STTError(f"could not connect to Deepgram: {error}") from error
        return DeepgramStream(connection, self.config)


class DeepgramStream:
    def __init__(self, connection: Connection, config: DeepgramConfig) -> None:
        self._connection = connection
        self._config = config
        self._closed = False

    def send_audio(self, samples: Sequence[int]) -> list[Transcript]:
        """Send audio and collect whatever has already arrived, without waiting."""
        self._require_open()
        if len(samples):
            self._send(pcm16_to_bytes(samples))
        results: list[Transcript] = []
        while True:
            try:
                raw = self._connection.recv(timeout=0)
            except TimeoutError:
                return results
            except EOFError as error:
                raise STTError("Deepgram closed the connection") from error
            transcript = parse_message(raw)
            if transcript:
                results.append(transcript)

    def finalize(self) -> list[Transcript]:
        """Ask for buffered words now and wait for them.

        Deepgram marks the answer ``from_finalize`` but does not guarantee to
        send it, so the wait is capped at ``finalize_timeout_s``. A connection
        lost while waiting raises ``STTError``.
        """
        self._require_open()
        self._send_control("Finalize")
        return self._read_until(
            lambda message: message.get("from_finalize") is True,
            self._config.finalize_timeout_s,
            lost_is_error=True,
        )

    def keep_alive(self) -> None:
        """Deepgram drops a stream that gets nothing for about 10 s; call this every 3-5 s
        whenever no audio is being sent."""
        self._require_open()
        self._send_control("KeepAlive")

    def close(self) -> list[Transcript]:
        if self._closed:
            return []
        self._closed = True
        try:
            self._send_control("CloseStream")
            return self._read_until(
                lambda message: message.get("type") == "Metadata",
                self._config.close_timeout_s,
            )
        except STTError:
            return []  # already disconnected: nothing left to collect
        finally:
            self._connection.close()

    def _require_open(self) -> None:
        if self._closed:
            raise STTError("stream is closed")

    def _send(self, data: bytes | str) -> None:
        try:
            self._connection.send(data)
        except OSError as error:
            raise STTError("Deepgram closed the connection") from error

    def _send_control(self, kind: str) -> None:
        self._send(json.dumps({"type": kind}))

    def _read_until(
        self, done: Callable[[dict], bool], timeout_s: float, lost_is_error: bool = False
    ) -> list[Transcript]:
        deadline = time.monotonic() + timeout_s
        results: list[Transcript] = []
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                raw = self._connection.recv(timeout=remaining)
            except TimeoutError:
                break
            except EOFError as error:
                if lost_is_error:
                    raise STTError("Deepgram closed the connection") from error
                break
            transcript = parse_message(raw)
            if transcript:
                results.append(transcript)
            if done(json.loads(raw)):
                break
        return results

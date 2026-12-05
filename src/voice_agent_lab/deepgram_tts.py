"""Deepgram text-to-speech behind the :mod:`voice_agent_lab.tts` interface.

One HTTP request per sentence; the audio is read as it arrives. Only the
standard library is used. The key is read from the ``DEEPGRAM_API_KEY``
environment variable.

Known limit: a dropped connection is detected from the announced length or the
chunked framing. A reply with neither, ended only by closing the connection,
cannot be told apart from a complete one.

Status: tested against a fake transport and a local HTTP server that follow
Deepgram's documented request and response. It has not yet been run against the
live service.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from http.client import HTTPException
from typing import Callable, Iterator, Protocol
from urllib.parse import urlencode

from ._http import StatusError, post, require_secure
from .telephony import bytes_to_pcm16
from .tts import TTSError

MAX_CHARS = 2000  # the service refuses longer text
SAMPLE_RATES = (8000, 16000, 24000, 32000, 48000)


class Response(Protocol):
    length: int | None  # bytes still expected, if the server said how many

    def read1(self, size: int) -> bytes:
        """Whatever has arrived, up to ``size`` bytes; ``b""`` at the end."""

    def close(self) -> None: ...


# url, headers, body, timeout in seconds
Send = Callable[[str, "dict[str, str]", bytes, float], Response]


@dataclass(frozen=True)
class DeepgramTTSConfig:
    model: str = "aura-2-thalia-en"
    base_url: str = "https://api.deepgram.com"  # or a regional endpoint
    timeout_s: float = 10.0  # longest wait for the connection or the next data
    chunk_bytes: int = 3200  # most to take per read: 100 ms at 16 kHz

    def __post_init__(self) -> None:
        require_secure(self.base_url)
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")

    def url(self, sample_rate: int) -> str:
        query = {
            "model": self.model,
            "encoding": "linear16",
            "sample_rate": sample_rate,
            "container": "none",  # raw samples, no WAV header to be played as a click
        }
        return f"{self.base_url.rstrip('/')}/v1/speak?{urlencode(query)}"


class DeepgramTTS:
    def __init__(
        self,
        config: DeepgramTTSConfig | None = None,
        api_key: str | None = None,
        send: Send = post,
    ) -> None:
        key = (api_key or os.environ.get("DEEPGRAM_API_KEY") or "").strip()
        if not key:
            raise TTSError("no API key: set the DEEPGRAM_API_KEY environment variable")
        if not key.isprintable():
            raise TTSError("the API key contains control characters")
        self.config = config or DeepgramTTSConfig()
        self._api_key = key
        self._send = send

    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        """Yield PCM chunks. The request is made when iteration starts."""
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {SAMPLE_RATES}")
        text = text.strip()
        if len(text) > MAX_CHARS:
            raise ValueError(f"text is longer than {MAX_CHARS} characters")
        if not text:
            return iter(())
        return self._read(self.config.url(sample_rate), json.dumps({"text": text}).encode())

    def _read(self, url: str, body: bytes) -> Iterator[list[int]]:
        headers = {"Authorization": f"Token {self._api_key}", "Content-Type": "application/json"}
        try:
            response = self._send(url, headers, body, self.config.timeout_s)
        except StatusError as error:
            raise TTSError(f"Deepgram refused the request: {error}") from error
        except (OSError, HTTPException) as error:
            raise TTSError(f"could not reach Deepgram: {error}") from error
        try:
            yield from _samples(response, self.config.chunk_bytes)
        except (OSError, HTTPException) as error:
            raise TTSError(f"the audio stream failed: {error}") from error
        finally:
            response.close()


def _samples(response: Response, chunk_bytes: int) -> Iterator[list[int]]:
    """Turn the byte stream into samples; a read may end halfway through one."""
    leftover = b""
    received = False
    while data := response.read1(chunk_bytes):
        data = leftover + data
        usable = len(data) - len(data) % 2
        leftover = data[usable:]
        if usable:
            received = True
            yield bytes_to_pcm16(data[:usable])
    # http.client returns b"" for a dropped connection too, so check the count
    if response.length:
        raise TTSError(f"the audio ended early, {response.length} bytes missing")
    if leftover:
        raise TTSError("the audio ended in the middle of a sample")
    if not received:
        raise TTSError("Deepgram returned no audio")

"""Check a running server from outside, after starting or deploying it.

::

    python -m voice_agent_lab.smoke wss://voice.example.com/ --expect-revision 1a2b3c

The token is read from ``VOICE_AUTH_TOKEN``. It checks ``/healthz``, that the
right build is answering, and that a call with the token is accepted and ends
cleanly. With the fake providers it also checks that agent audio comes back.
Against live providers use ``--no-audio``: the test sound is a tone, which a
real speech-to-text will not transcribe.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import ssl
import sys
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit

from .telephony import pcm16_to_bytes
from .wsio import WebSocketClient, WebSocketError, connect

_FRAME_MS = 20


class SmokeError(Exception):
    """The server did not behave as a working one does."""


@dataclass(frozen=True)
class SmokeReport:
    revision: str
    audio_bytes: int


def _health(url: str, timeout_s: float, context: ssl.SSLContext | None) -> dict:
    parts = urlsplit(url)
    scheme = "https" if parts.scheme == "wss" else "http"
    handlers: list = [urllib.request.HTTPSHandler(context=context)]
    if parts.hostname in ("127.0.0.1", "localhost", "::1"):
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    with opener.open(f"{scheme}://{parts.netloc}/healthz", timeout=timeout_s) as response:
        return json.loads(response.read())


async def check(
    url: str,
    token: str,
    *,
    speak: bool = True,
    expect_revision: str | None = None,
    timeout_s: float = 15.0,
    context: ssl.SSLContext | None = None,
) -> SmokeReport:
    """Return what was seen, or raise :class:`SmokeError`."""
    try:
        health = await asyncio.to_thread(_health, url, timeout_s, context)
        revision = str(health["revision"])
        if expect_revision is not None and revision != expect_revision:
            raise SmokeError(f"wrong revision: expected {expect_revision}, running {revision}")
        audio = await asyncio.wait_for(_call(url, token, speak, context), timeout_s)
    except WebSocketError as error:
        raise SmokeError(f"call failed: {error}") from error
    except asyncio.TimeoutError:
        raise SmokeError(f"no complete answer within {timeout_s:g} s") from None
    except (OSError, ValueError, KeyError) as error:
        raise SmokeError(f"health check failed: {error}") from error
    return SmokeReport(revision, audio)


async def _call(url: str, token: str, speak: bool, context: ssl.SSLContext | None) -> int:
    client = await connect(url, headers={"Authorization": f"Bearer {token}"}, ssl=context)
    try:
        ready = await _next(client)
        if not isinstance(ready, dict) or ready.get("type") != "ready":
            raise SmokeError("the server did not say it was ready")
        audio = 0
        if speak:
            frame_samples = ready["input_sample_rate"] * _FRAME_MS // 1000
            # one second of sound, then enough silence to end the utterance
            for level in [10_000] * 50 + [0] * 50:
                await client.send_bytes(pcm16_to_bytes([level] * frame_samples))
            while True:
                message = await _next(client)
                if isinstance(message, bytes):
                    audio += len(message)
                elif message.get("type") == "mark":
                    await client.send_text(json.dumps(message))  # "played"
                elif message.get("type") == "event":
                    if message["kind"] == "response_failed":
                        raise SmokeError("the reply failed")
                    if message["kind"] == "response_finished":
                        break
            if not audio:
                raise SmokeError("no agent audio came back")
        await client.send_text(json.dumps({"type": "stop"}))
        while await client.recv() is not None:
            pass
        if client.close_code != 1000:
            raise SmokeError(f"the call closed with code {client.close_code}")
        return audio
    finally:
        await client.close()


async def _next(client: WebSocketClient) -> bytes | dict:
    message = await client.recv()
    if message is None:
        raise SmokeError(f"the server closed the call with code {client.close_code}")
    return message if isinstance(message, bytes) else json.loads(message)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a running voice server.")
    parser.add_argument("url", help="ws://host:port/ or wss://host/")
    parser.add_argument("--no-audio", action="store_true", help="open and end a call without speaking")
    parser.add_argument("--expect-revision", help="fail unless this build is answering")
    args = parser.parse_args(argv)
    token = os.environ.get("VOICE_AUTH_TOKEN", "").strip()
    if not token:
        print("set VOICE_AUTH_TOKEN", file=sys.stderr)
        return 2
    try:
        report = asyncio.run(
            check(args.url, token, speak=not args.no_audio, expect_revision=args.expect_revision)
        )
    except SmokeError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"OK: revision {report.revision}, {report.audio_bytes} bytes of agent audio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

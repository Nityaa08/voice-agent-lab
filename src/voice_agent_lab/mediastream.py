"""Serve a phone call over a Twilio-style media stream.

Twilio opens a WebSocket to us and speaks JSON: caller audio arrives as base64
8 kHz mu-law inside ``media`` events, and agent audio goes back the same way.
:func:`create_stream_app` translates that into the PCM protocol of
:func:`voice_agent_lab.server.create_app` and runs the call through it, so the
pipeline, playback marks and interruption handling are shared with every other
client.

========================  =====================================================
Twilio -> us              What we do
========================  =====================================================
``connected``             ignored
``start``                 check the stream token, then start the call
``media`` (inbound)       mu-law -> 16 kHz PCM -> pipeline
``mark``                  playback reached that mark -> acknowledge it
``stop``                  the caller hung up -> end the call at once
``dtmf``                  ignored
========================  =====================================================

Us -> Twilio: ``media`` (agent audio), ``mark`` after each chunk, ``clear`` when
the caller interrupts.

Nothing reaches the pipeline before ``start`` has been checked, so a stream
that cannot show a valid, unexpired token (see :mod:`voice_agent_lab.webhook`)
never costs a provider call. Close codes follow :mod:`voice_agent_lab.server`.

Known limits: Twilio sends the token as a ``<Parameter>`` in ``start``; whether
the WebSocket handshake itself also carries a signature was not confirmed, so
it is not relied on. Mid-call DTMF digits are ignored. Resampling restarts at
each mark, which can add a barely audible seam (a few samples) there.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import time
from concurrent.futures import Executor
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from .latency import LatencyTracer
from .server import (
    EXTERNAL_ID,
    NORMAL,
    POLICY_VIOLATION,
    SERVER_ERROR,
    TOO_BIG,
    Receive,
    Scope,
    Send,
    ServerConfig,
    create_app,
)
from .simulate import Agent
from .telephony import (
    StreamingResampler,
    bytes_to_pcm16,
    mulaw_decode,
    mulaw_encode,
    pcm16_to_bytes,
)
from .webhook import check_stream_token

if TYPE_CHECKING:
    from .calllog import LogWriter

logger = logging.getLogger(__name__)

PHONE_RATE = 8_000
_MAX_TWILIO_MESSAGE_BYTES = 65_536
_START_TIMEOUT_S = 10.0


def create_stream_app(
    agent_factory: Callable[[], Agent],
    *,
    token_secret: str,
    config: ServerConfig | None = None,
    tracer: LatencyTracer | None = None,
    clock: Callable[[], float] = time.time,
    log: LogWriter | None = None,
    executor: Executor | None = None,
) -> Callable[[Scope, Receive, Send], Awaitable[None]]:
    """Build the WebSocket app for Twilio media streams."""
    if not token_secret:
        raise ValueError("token_secret must not be empty")
    config = config or ServerConfig()
    # the stream token is checked here, so the inner app needs no check of its own
    inner = create_app(
        agent_factory,
        authorize=lambda scope: True,
        config=config,
        tracer=tracer,
        log=log,
        executor=executor,
    )

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "websocket":
            return
        await receive()  # websocket.connect
        await send({"type": "websocket.accept"})
        bridge = _Bridge(config, token_secret, clock, receive, send, inner)
        try:
            code = await bridge.run()
        except Exception:
            logger.exception("media stream failed")
            code = SERVER_ERROR
        if code is not None:
            try:
                await send({"type": "websocket.close", "code": code})
            except Exception as error:
                logger.info("could not close: %s", error)

    return app


class _Bridge:
    def __init__(self, config, token_secret, clock, receive, send, inner) -> None:
        self._config = config
        self._secret = token_secret
        self._clock = clock
        self._receive = receive
        self._send = send
        self._inner = inner
        self._stream_sid = ""
        self._call_sid = ""
        self._inbox: asyncio.Queue = asyncio.Queue()  # what the inner app receives
        self._inbox.put_nowait({"type": "websocket.connect"})
        self._up = StreamingResampler(PHONE_RATE, config.pipeline.vad.sample_rate)
        self._down: StreamingResampler | None = None  # known once the inner app says ready

    async def run(self) -> int | None:
        code = await self._wait_for_start()
        if code is not None:
            return code
        call = asyncio.create_task(
            self._inner(
                {"type": "websocket", "path": "/", "headers": [], EXTERNAL_ID: self._call_sid},
                self._inbox.get,
                self._from_inner,
            )
        )
        reader = asyncio.create_task(self._read())
        try:
            await asyncio.wait([call, reader], return_when=asyncio.FIRST_COMPLETED)
            if reader.done() and not call.done():
                code = reader.result()
                self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})
                await asyncio.wait([call], timeout=self._config.ack_timeout_s)
                return code
            if call.done() and not call.cancelled() and call.exception():
                logger.error("call failed", exc_info=call.exception())
                return SERVER_ERROR
            return self._close_code
        finally:
            for task in (call, reader):
                task.cancel()
            await asyncio.wait([call, reader])

    # -- Twilio -> inner app ------------------------------------------------

    async def _next(self, timeout: float) -> dict | int | None:
        """The next Twilio event, a close code to return, or ``None`` if the peer left."""
        receiving = asyncio.ensure_future(self._receive())
        try:
            done, _ = await asyncio.wait([receiving], timeout=timeout)
        finally:
            receiving.cancel()
        if not done:
            return POLICY_VIOLATION
        message = receiving.result()
        if message["type"] == "websocket.disconnect":
            return None
        text = message.get("text")
        if text is None or len(text.encode()) > _MAX_TWILIO_MESSAGE_BYTES:
            return TOO_BIG if text is not None else POLICY_VIOLATION
        try:
            event = json.loads(text)
        except (ValueError, RecursionError):
            return POLICY_VIOLATION
        return event if isinstance(event, dict) else POLICY_VIOLATION

    async def _wait_for_start(self) -> int | None:
        """Read until ``start``; ``None`` means the token was good."""
        deadline = asyncio.get_running_loop().time() + _START_TIMEOUT_S
        while True:
            left = deadline - asyncio.get_running_loop().time()
            event = await self._next(max(left, 0.001))
            if not isinstance(event, dict):
                return NORMAL if event is None else event
            if event.get("event") == "connected":
                continue
            start = event.get("start")
            if event.get("event") != "start" or not isinstance(start, dict):
                return POLICY_VIOLATION
            params = start.get("customParameters")
            token = params.get("token") if isinstance(params, dict) else None
            call_sid, stream_sid = start.get("callSid"), start.get("streamSid")
            if not all(isinstance(x, str) and x for x in (token, call_sid, stream_sid)):
                return POLICY_VIOLATION
            if not check_stream_token(self._secret, call_sid, token, now=self._clock()):
                logger.warning("media stream refused: bad or expired token")
                return POLICY_VIOLATION
            self._stream_sid = stream_sid
            self._call_sid = call_sid
            return None

    async def _read(self) -> int | None:
        while True:
            event = await self._next(self._config.idle_timeout_s)
            if not isinstance(event, dict):
                return NORMAL if event is None else event
            kind = event.get("event")
            if kind == "media":
                media = event.get("media")
                if isinstance(media, dict) and media.get("track", "inbound") == "inbound":
                    if not self._caller_audio(media.get("payload")):
                        return POLICY_VIOLATION
            elif kind == "mark":
                name = (event.get("mark") or {}).get("name") if isinstance(event.get("mark"), dict) else None
                if isinstance(name, str) and name.isdigit():
                    self._to_inner({"type": "mark", "id": int(name)})
            elif kind == "stop":
                return NORMAL

    def _caller_audio(self, payload: Any) -> bool:
        try:
            raw = base64.b64decode(payload, validate=True) if isinstance(payload, str) else None
        except (binascii.Error, ValueError):
            raw = None
        if raw is None:
            return False
        pcm = self._up.push(mulaw_decode(raw))
        if pcm:
            self._inbox.put_nowait({"type": "websocket.receive", "bytes": pcm16_to_bytes(pcm)})
        return True

    def _to_inner(self, body: dict) -> None:
        self._inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(body)})

    # -- inner app -> Twilio ------------------------------------------------

    async def _from_inner(self, message: dict) -> None:
        kind = message["type"]
        if kind == "websocket.send" and message.get("bytes") is not None:
            await self._media(message["bytes"])
        elif kind == "websocket.send":
            body = json.loads(message["text"])
            if body["type"] == "ready":
                self._down = StreamingResampler(body["output_sample_rate"], PHONE_RATE)
            elif body["type"] == "mark":
                await self._flush_audio()  # the mark must come after all its audio
                await self._twilio({"event": "mark", "mark": {"name": str(body["id"])}})
            elif body["type"] == "clear":
                self._down = StreamingResampler(self._down.src_rate, PHONE_RATE)
                await self._twilio({"event": "clear"})
        elif kind == "websocket.close":
            self._close_code = message.get("code", NORMAL)

    async def _media(self, audio: bytes) -> None:
        assert self._down is not None, "audio before ready"
        phone = self._down.push(bytes_to_pcm16(audio))
        await self._send_mulaw(phone)

    async def _flush_audio(self) -> None:
        if self._down is not None:
            await self._send_mulaw(self._down.flush())

    async def _send_mulaw(self, samples: list[int]) -> None:
        if samples:
            payload = base64.b64encode(mulaw_encode(samples)).decode()
            await self._twilio({"event": "media", "media": {"payload": payload}})

    async def _twilio(self, body: dict) -> None:
        body["streamSid"] = self._stream_sid
        await self._send({"type": "websocket.send", "text": json.dumps(body)})

    _close_code: int = NORMAL

"""Serve calls over a WebSocket, as an ASGI application.

:func:`create_app` returns a plain ASGI app, so it needs no web framework here:
an ASGI server such as uvicorn can run it, and FastAPI or Starlette can mount
it. Each connection is one call with its own
:class:`~voice_agent_lab.pipeline.VoicePipeline`.

Protocol. Audio travels in binary messages as 16-bit little-endian mono PCM,
in packets of any size. Control travels in text messages as JSON.

========  ====================================================  ==================
From      Message                                               Meaning
========  ====================================================  ==================
server    ``{"type": "ready", "encoding": "pcm_s16le",          sent first
          "input_sample_rate": ..., "output_sample_rate": ...}``
client    binary                                                caller audio
server    binary                                                agent audio
server    ``{"type": "mark", "id": n}``                         follows each chunk
client    ``{"type": "mark", "id": n}``                         playback reached it
server    ``{"type": "clear"}``                                 drop unplayed audio
server    ``{"type": "event", "kind": ..., "turn_id": n}``      pipeline progress
client    ``{"type": "stop"}``                                  no more audio
========  ====================================================  ==================

After ``stop`` the reply in progress is finished and the server closes. A
disconnect hangs up at once. Close codes: 1000 normal, 1008 refused, malformed
or idle, 1009 message too large, 1011 the server failed.

Give ``create_app`` a :class:`~voice_agent_lab.calllog.LogWriter` to record each
call. A call ends as ``completed``, ``disconnected``, ``protocol_error`` (also a
silent client), ``setup_failed``, ``error`` or ``server_stopped``. Refused
connections are not recorded.

Pass ``executor`` to :func:`create_app` to size the thread pool that the calls'
blocking speech-to-text work shares; the default one is small. The caller of
``create_app`` owns it and shuts it down.

Known limits:

* No cap on the length of a call. To cap concurrent calls, wrap the app in
  :class:`~voice_agent_lab.lifecycle.CallGate`.
* :func:`require_token` reads an ``Authorization`` header, which the browser
  WebSocket API cannot set. A browser client needs its own ``authorize``.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable

from .latency import LatencyTracer
from .pipeline import FinishedTurn, PipelineConfig, PipelineEvent, VoicePipeline
from .playback import AcknowledgedOutput, Outgoing, PlaybackError
from .simulate import Agent
from .telephony import FrameChunker, bytes_to_pcm16

if TYPE_CHECKING:
    from .calllog import LogWriter

logger = logging.getLogger(__name__)

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict]]
Send = Callable[[dict], Awaitable[None]]

NORMAL, POLICY_VIOLATION, TOO_BIG, SERVER_ERROR = 1000, 1008, 1009, 1011
EXTERNAL_ID = "voice_agent_lab.external_id"  # scope key: the provider's id for the call


@dataclass(frozen=True)
class ServerConfig:
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    lead_ms: int = 200  # agent audio allowed to wait at the client
    ack_timeout_s: float = 5.0
    max_message_bytes: int = 65_536
    queue_ms: int = 10_000  # caller audio held while the pipeline is busy
    idle_timeout_s: float = 30.0  # longest wait for any message from the client

    def __post_init__(self) -> None:
        if self.lead_ms < 0:
            raise ValueError("lead_ms must not be negative")
        if self.queue_ms < self.pipeline.vad.frame_ms:
            raise ValueError("queue_ms must hold at least one frame")
        if min(self.ack_timeout_s, self.max_message_bytes, self.idle_timeout_s) <= 0:
            raise ValueError("timeouts and max_message_bytes must be positive")


def require_token(token: str) -> Callable[[Scope], bool]:
    """Allow connections that send ``Authorization: Bearer <token>``."""
    if not token:
        raise ValueError("token must not be empty")
    expected = f"Bearer {token}".encode()

    def authorize(scope: Scope) -> bool:
        given = dict(scope.get("headers", ())).get(b"authorization", b"")
        return hmac.compare_digest(given, expected)  # takes the same time either way

    return authorize


def create_app(
    agent_factory: Callable[[], Agent],
    *,
    authorize: Callable[[Scope], bool],
    config: ServerConfig | None = None,
    tracer: LatencyTracer | None = None,
    log: LogWriter | None = None,
    executor: Executor | None = None,
) -> Callable[[Scope, Receive, Send], Awaitable[None]]:
    """Build the app. ``agent_factory`` supplies fresh providers for each call.

    ``authorize`` is required, so that an open server is a deliberate choice:
    every call spends money at the providers.
    """
    config = config or ServerConfig()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await receive()  # websocket.connect
            if not authorize(scope):
                await send({"type": "websocket.close", "code": POLICY_VIOLATION})
                return
            await send({"type": "websocket.accept"})
            recorder = log.call(scope.get(EXTERNAL_ID)) if log else None
            call = _Call(config, receive, send, executor)
            try:
                await call.serve(agent_factory, tracer, recorder.on_turn if recorder else None)
            finally:  # after the pipeline has stopped, so the last turn is in
                if recorder:
                    recorder.close(call.end_reason)
        elif scope["type"] == "lifespan":
            while (await receive())["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
        elif scope["type"] == "http":
            headers = [(b"upgrade", b"websocket"), (b"content-length", b"0")]
            await send({"type": "http.response.start", "status": 426, "headers": headers})
            await send({"type": "http.response.body", "body": b""})

    return app


class _Call:
    """One accepted connection.

    Three tasks run side by side. The reader takes messages off the socket, so
    that marks are seen while the pipeline is busy. The pipeline works through
    the queued audio. The writer is the only one that sends, which keeps audio,
    marks and control messages in order.
    """

    def __init__(
        self,
        config: ServerConfig,
        receive: Receive,
        send: Send,
        executor: Executor | None = None,
    ) -> None:
        self._executor = executor
        self._config = config
        self._receive = receive
        self._send = send
        vad = config.pipeline.vad
        self._frames: asyncio.Queue = asyncio.Queue(config.queue_ms // vad.frame_ms)
        self._chunker = FrameChunker(vad.samples_per_frame * 2)  # two bytes a sample
        self._outgoing: asyncio.Queue = asyncio.Queue()
        self._output = AcknowledgedOutput(
            self._outgoing.put_nowait,
            config.pipeline.output_sample_rate,
            config.lead_ms,
            config.ack_timeout_s,
        )
        self._stopped = False  # the client has said there is no more audio
        self._dropped = 0
        self.end_reason = "server_stopped"  # unless the call gets to say otherwise

    async def serve(
        self,
        agent_factory: Callable[[], Agent],
        tracer: LatencyTracer | None,
        on_turn: Callable[[FinishedTurn], None] | None = None,
    ) -> None:
        pipeline_config = self._config.pipeline
        writer = asyncio.create_task(self._write())
        tasks = [writer]
        try:
            self._outgoing.put_nowait(
                {
                    "type": "ready",
                    "encoding": "pcm_s16le",
                    "input_sample_rate": pipeline_config.vad.sample_rate,
                    "output_sample_rate": pipeline_config.output_sample_rate,
                }
            )
            try:
                agent = agent_factory()
                pipeline = VoicePipeline(
                    agent.stt,
                    agent.llm,
                    agent.tts,
                    self._output,
                    pipeline_config,
                    on_event=self._report,
                    tracer=tracer,
                    on_turn=on_turn,
                    executor=self._executor,
                )
            except Exception:
                logger.exception("could not set up the call")
                self.end_reason = "setup_failed"
                await self._close(SERVER_ERROR, writer)
                return
            reader = asyncio.create_task(self._read())
            call = asyncio.create_task(pipeline.run(self._caller_audio()))
            tasks += [reader, call]
            await asyncio.wait([reader, call], return_when=asyncio.FIRST_COMPLETED)
            if call.done():
                code = SERVER_ERROR if call.exception() else NORMAL
                self.end_reason = "error" if call.exception() else "completed"
            else:  # the client left or broke the protocol
                code = reader.result()
                self.end_reason = "disconnected" if code is None else "protocol_error"
                call.cancel()
                await asyncio.wait([call])
            if not call.cancelled() and (error := call.exception()):
                # playback failing because the client left is not a fault
                if not (code is None and isinstance(error, PlaybackError)):
                    logger.error("call failed", exc_info=error)
                    self.end_reason = "error"
            if code is not None:
                await self._close(code, writer)
        finally:  # also reached when the server cancels us
            for task in tasks:
                task.cancel()
            await asyncio.wait(tasks)
            if self._dropped:
                logger.warning("dropped %d frames of caller audio", self._dropped)

    async def _read(self) -> int | None:
        """Handle messages until the call has to end.

        Returns the close code to send, or ``None`` if the client has gone.
        """
        while True:
            # not wait_for: before Python 3.12 it can swallow a cancellation
            receiving = asyncio.ensure_future(self._receive())
            try:
                done, _ = await asyncio.wait(
                    [receiving], timeout=self._config.idle_timeout_s
                )
            finally:
                receiving.cancel()  # does nothing once a message has arrived
            if not done:
                return POLICY_VIOLATION
            message = receiving.result()
            if message["type"] == "websocket.disconnect":
                self._output.fail("client disconnected")
                return None
            data, text = message.get("bytes"), message.get("text")
            size = len(data) if data is not None else len((text or "").encode())
            if size > self._config.max_message_bytes:
                return TOO_BIG
            if data is not None:
                if not self._stopped:
                    for frame in self._chunker.push(data):
                        self._queue_frame(bytes_to_pcm16(frame))
            elif not self._control(text or ""):
                return POLICY_VIOLATION

    def _control(self, text: str) -> bool:
        """Act on a control message; ``False`` if it is not one we know."""
        try:
            body = json.loads(text)
        except (ValueError, RecursionError):
            return False
        if not isinstance(body, dict):
            return False
        if body.get("type") == "mark" and type(body.get("id")) is int:
            self._output.acknowledge(body["id"])
        elif body.get("type") == "stop":
            if not self._stopped:
                self._stopped = True
                self._queue_frame(None)
        else:
            return False
        return True

    def _queue_frame(self, frame: list[int] | None) -> None:
        # never wait here: that would also stop marks being read
        if self._frames.full():
            self._frames.get_nowait()  # on a live call the oldest audio matters least
            self._dropped += 1
        self._frames.put_nowait(frame)

    async def _caller_audio(self) -> AsyncIterator[list[int]]:
        while (frame := await self._frames.get()) is not None:
            yield frame

    def _report(self, event: PipelineEvent) -> None:
        # the detail is left out: it holds transcripts and internal error text
        self._outgoing.put_nowait(
            {"type": "event", "kind": event.kind, "turn_id": event.turn_id}
        )

    async def _write(self) -> None:
        try:
            while (item := await self._outgoing.get()) is not None:
                await self._send(_websocket_message(item))
        except Exception as error:  # the client has gone
            logger.info("could not send: %s", error)
            self._output.fail("could not send to the client")

    async def _close(self, code: int, writer: asyncio.Task) -> None:
        self._outgoing.put_nowait(None)
        await asyncio.wait([writer], timeout=self._config.ack_timeout_s)
        if not writer.done():
            return  # the client is not reading; the server will drop the connection
        try:
            await self._send({"type": "websocket.close", "code": code})
        except Exception as error:
            logger.info("could not close: %s", error)


def _websocket_message(item: Outgoing) -> dict:
    if isinstance(item, bytes):
        return {"type": "websocket.send", "bytes": item}
    return {"type": "websocket.send", "text": json.dumps(item)}

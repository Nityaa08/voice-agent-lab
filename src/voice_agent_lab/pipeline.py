"""One phone call, end to end: caller audio in, spoken replies out.

:class:`VoicePipeline` runs two things at once on the event loop:

* the **listening loop** reads caller frames and feeds speech-to-text, the VAD
  and the turn manager;
* a **reply task**, one per turn, plays synthesised audio. The model and the
  synthesiser run in a worker thread and fill a bounded queue
  (:class:`~voice_agent_lab.bridge.ThreadedStream`), so they stay only
  ``queue_chunks`` ahead of what has been played.

When the caller interrupts, the reply task is cancelled, audio not yet heard is
dropped, and the conversation history keeps only the sentences that were played
in full.

Every turn is timed from the moment the caller stops to the first audio of the
reply; see :mod:`voice_agent_lab.latency`.

``on_turn`` is told once how each turn ended, with what was said and how long it
took. A turn still open when the call ends is reported as ``abandoned``.

Speech-to-text calls block, so they run on a thread pool: ``executor``, or the
event loop's default. That default is small (the CPU count plus 4, at most 32)
and shared by every call, which then queue for it under load. Give a server its
own pool, sized from a load test; see :mod:`voice_agent_lab.loadtest`.

Known limits:

* A sentence cut off part way is left out of the history, although the caller
  heard some of it.
* The model or synthesiser thread cannot be interrupted while it is blocked in
  a read; it stops when that read returns.
* Caller audio is not processed while speech-to-text is finalising an
  utterance. It waits in the source and is handled afterwards.
* A failed reply is reported through ``on_event`` and nothing is said to the
  caller.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import (
    AsyncIterable,
    Callable,
    Iterable,
    Iterator,
    Literal,
    Protocol,
    Sequence,
    TypeVar,
)

from .bridge import ThreadedStream
from .chunker import speakable_chunks
from .latency import LatencyTracer, TurnTrace
from .llm import LLMError, LLMProvider, Message
from .stt import STTProvider, STTStream, Transcript, UtteranceBuffer
from .tts import SpeechChunk, TTSError, TTSProvider, speak
from .turn import TurnAction, TurnConfig, TurnManager, TurnState
from .adaptive_vad import make_vad
from .vad import VADConfig

logger = logging.getLogger(__name__)

T = TypeVar("T")


class AudioOutput(Protocol):
    """Where the agent's audio goes, for example a phone connection."""

    async def play(self, samples: Sequence[int]) -> None:
        """Take one chunk, returning when ready for the next.

        An output may return while a little audio is still waiting to be played.
        """

    async def drain(self) -> None:
        """Return once the caller has heard everything given to :meth:`play`."""

    def clear(self) -> None:
        """Drop any audio that has not been heard yet."""


class FakeOutput:
    """Records what would have been played.

    With ``speed=0`` (the default) playback is instant. ``speed=1`` takes as
    long as the audio would, which makes interruptions behave as on a call.
    """

    def __init__(self, sample_rate: int = 16_000, speed: float = 0.0) -> None:
        if sample_rate <= 0 or speed < 0:
            raise ValueError("sample_rate must be positive and speed not negative")
        self.sample_rate = sample_rate
        self.speed = speed
        self.played: list[Sequence[int]] = []
        self.cleared = 0

    async def play(self, samples: Sequence[int]) -> None:
        await asyncio.sleep(len(samples) / self.sample_rate * self.speed)
        self.played.append(samples)

    async def drain(self) -> None:
        """Nothing to wait for: :meth:`play` returns after the audio."""

    def clear(self) -> None:
        self.cleared += 1


@dataclass(frozen=True)
class PipelineConfig:
    system_prompt: str | None = None
    output_sample_rate: int = 16_000
    queue_chunks: int = 20  # synthesised chunks allowed to wait for playback
    # a VADConfig gives the fixed-threshold detector, an AdaptiveVADConfig the adaptive one
    vad: VADConfig = field(default_factory=VADConfig)
    turn: TurnConfig = field(default_factory=TurnConfig)

    def __post_init__(self) -> None:
        if self.output_sample_rate <= 0:
            raise ValueError("output_sample_rate must be positive")
        if self.queue_chunks <= 0:
            raise ValueError("queue_chunks must be positive")


@dataclass(frozen=True)
class PipelineEvent:
    kind: Literal[
        "response_started",  # the caller's turn ended and the model was asked
        "speaking",  # first audio of the reply
        "response_finished",
        "cancelled",  # the caller carried on before any audio
        "interrupted",  # the caller cut in during playback
        "response_failed",
        "no_words",  # speech detected but nothing transcribed
    ]
    turn_id: int
    detail: str = ""  # response_started: the words; response_failed: the error


@dataclass(frozen=True)
class FinishedTurn:
    """One turn, after nothing more can happen to it.

    ``agent_text`` holds only the sentences the caller heard in full. After a
    cancelled turn the next one repeats ``user_text``, because the caller was
    still going.
    """

    turn_id: int
    outcome: str  # a PipelineEvent kind that ends a turn, or "abandoned"
    user_text: str
    agent_text: str
    stages_ms: dict[str, float]
    total_ms: float | None  # None if no audio was played


# events after which nothing more happens to a turn
_OUTCOMES = {"response_finished", "cancelled", "interrupted", "response_failed", "no_words"}


class VoicePipeline:
    """Create one per call and run it once.

    ``screen`` sees the caller's words before the model does. If it returns
    text, that text is spoken instead of a model reply (for example a
    compliance answer); ``None`` lets the model answer as usual.

    ``history`` holds the conversation as the caller experienced it, without
    the system prompt. ``latency`` holds the timings of each turn; pass one
    ``tracer`` to several pipelines to report on all their calls together.
    """

    def __init__(
        self,
        stt: STTProvider,
        llm: LLMProvider,
        tts: TTSProvider,
        output: AudioOutput,
        config: PipelineConfig | None = None,
        on_event: Callable[[PipelineEvent], None] | None = None,
        tracer: LatencyTracer | None = None,
        on_turn: Callable[[FinishedTurn], None] | None = None,
        executor: Executor | None = None,
        screen: Callable[[str], str | None] | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.history: list[Message] = []
        self.latency = tracer or LatencyTracer()
        self._trace: TurnTrace | None = None
        self._on_turn = on_turn
        self._executor = executor
        self._screen = screen
        self._turn_text = ""
        self._turn_heard: list[str] = []
        self._turn_reported = True  # there is no turn yet
        self._heard_at: tuple[float, float, float] | None = None
        self._stt = stt
        self._llm = llm
        self._tts = tts
        self._output = output
        self._on_event = on_event
        self._vad = make_vad(self.config.vad)
        self._turns = TurnManager(self.config.turn)
        self._words = UtteranceBuffer()
        self._reply: asyncio.Task[None] | None = None
        self._stt_call: asyncio.Future | None = None
        self._used = False

    @property
    def state(self) -> TurnState:
        return self._turns.state

    async def run(self, frames: AsyncIterable[Sequence[int]]) -> None:
        """Handle a call. ``frames`` are VAD frames of 16-bit PCM caller audio.

        Frames are expected at the pace of a live call: replies make progress
        while the next frame is awaited. When ``frames`` ends, the reply in
        progress is allowed to finish. To hang up, cancel the task running this
        method.
        """
        if self._used:
            raise RuntimeError("a VoicePipeline serves one call; create a new one")
        self._used = True
        stream = await self._blocking(self._stt.open_stream, self.config.vad.sample_rate)
        try:
            async for frame in frames:
                self._check_reply()
                await self._hear(stream, frame)
            if self._reply:
                await self._reply
        finally:
            try:
                if self._reply and not self._reply.done():
                    self._output.clear()  # hung up: nothing more should be heard
                await self._stop_reply()
            finally:
                self._report_turn("abandoned")  # does nothing if the turn ended
                if self._stt_call:  # do not close while another thread uses the stream
                    await asyncio.wait([self._stt_call])
                await self._blocking(stream.close)

    async def _hear(self, stream: STTStream, frame: Sequence[int]) -> None:
        self._add_words(stream.send_audio(frame))
        event = self._vad.process(frame)
        if event and event.kind == "speech_end":
            endpointed = self.latency.clock()
            self._add_words(await self._finalize(stream))
            stopped = endpointed - event.delay_ms / 1000
            self._heard_at = (stopped, endpointed, self.latency.clock())
        for action in self._turns.on_frame(event, self._vad.speech_ms):
            await self._apply(action)

    async def _finalize(self, stream: STTStream) -> list[Transcript]:
        self._stt_call = self._blocking(stream.finalize)
        # shielded: hanging up cannot stop the thread, so run() waits for it instead
        return await asyncio.shield(self._stt_call)

    def _blocking(self, call: Callable[..., T], *args: object) -> asyncio.Future:
        """Run a blocking speech-to-text call off the event loop."""
        context = contextvars.copy_context()  # as asyncio.to_thread does
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._executor, context.run, call, *args)

    def _add_words(self, transcripts: list[Transcript]) -> None:
        for transcript in transcripts:
            self._words.add(transcript)

    async def _apply(self, action: TurnAction) -> None:
        if action.kind == "discard_speech":
            self._words.clear()
        elif action.kind == "start_response":
            await self._start_reply(action.turn_id)
        elif action.kind == "cancel_response":
            await self._stop_reply()
            self._emit("cancelled", action.turn_id)
        else:  # stop_playback
            await self._stop_reply()
            self._output.clear()
            self._emit("interrupted", action.turn_id)

    async def _start_reply(self, turn_id: int) -> None:
        await self._stop_reply()  # the previous one has finished; collect it
        trace = self._trace = self.latency.start_turn(turn_id)
        for name, at in zip(("speech_stopped", "endpointed", "transcribed"), self._heard_at):
            trace.mark(name, at)
        text = self._turn_text = self._words.text
        self._turn_heard = []
        self._turn_reported = False
        if not text:
            self._release(turn_id)
            self._emit("no_words", turn_id)
            return
        self._emit("response_started", turn_id, text)
        fixed = self._screen(text) if self._screen else None
        self._reply = asyncio.create_task(self._respond(turn_id, text, trace, fixed))

    async def _respond(
        self, turn_id: int, text: str, trace: TurnTrace, fixed: str | None = None
    ) -> None:
        system = self.config.system_prompt
        messages = [Message("system", system)] if system else []
        messages += [*self.history, Message("user", text)]
        audio = ThreadedStream(self._synthesise(messages, trace, fixed), self.config.queue_chunks)
        heard = self._turn_heard
        speaking = False
        try:
            async for chunk in audio:
                if chunk.end:
                    await self._output.drain()
                    heard.append(chunk.text)  # all its audio has been heard
                    continue
                if not speaking:
                    if not self._turns.agent_started_speaking(turn_id):
                        return
                    speaking = True
                    self._words.clear()  # these words are now being answered
                    self.history.append(Message("user", text))
                    trace.mark("playing")  # before the listener, which may be slow
                    self._emit("speaking", turn_id)
                await self._output.play(chunk.samples)
        except (LLMError, TTSError) as error:
            self._emit("response_failed", turn_id, str(error))
        else:
            self._emit("response_finished", turn_id)
        finally:
            audio.close()
            if speaking and heard:
                self.history.append(Message("assistant", " ".join(heard)))
        self._release(turn_id)

    def _synthesise(
        self, messages: list[Message], trace: TurnTrace, fixed: str | None = None
    ) -> Iterator[SpeechChunk]:
        """The blocking half of a reply; it runs in the worker thread."""
        source = iter([fixed]) if fixed else self._llm.stream(messages)
        deltas = _marking(source, trace, "first_token")
        sentences = _marking(speakable_chunks(deltas), trace, "first_sentence")
        audio = speak(sentences, self._tts, self.config.output_sample_rate, mark_ends=True)
        yield from _marking(audio, trace, "first_audio", lambda chunk: bool(chunk.samples))

    def _release(self, turn_id: int) -> None:
        """Hand the floor back to the caller, whether or not anything was said."""
        self._turns.agent_started_speaking(turn_id)
        self._turns.agent_finished_speaking(turn_id)

    def _check_reply(self) -> None:
        if self._reply and self._reply.done():
            reply, self._reply = self._reply, None
            reply.result()  # raise anything unexpected

    async def _stop_reply(self) -> None:
        reply, self._reply = self._reply, None
        if not reply:
            return
        reply.cancel()  # does nothing if it has already finished
        await asyncio.wait([reply])
        if not reply.cancelled() and (error := reply.exception()):
            raise error

    def _emit(self, kind: str, turn_id: int, detail: str = "") -> None:
        if kind in _OUTCOMES and self._trace and self._trace.turn_id == turn_id:
            self._trace.finish(kind)
            self._report_turn(kind)
        if self._on_event:
            self._on_event(PipelineEvent(kind, turn_id, detail))

    def _report_turn(self, outcome: str) -> None:
        if self._turn_reported:
            return
        self._turn_reported = True
        if not self._on_turn:
            return
        trace = self._trace
        turn = FinishedTurn(
            trace.turn_id,
            outcome,
            self._turn_text,
            " ".join(self._turn_heard),
            trace.stages_ms(),
            trace.total_ms,
        )
        try:
            self._on_turn(turn)
        except Exception as error:  # record keeping must not cost the call
            # the type only: an error message can quote what the caller said
            logger.error("on_turn failed: %s", type(error).__name__)


def _marking(
    source: Iterable[T],
    trace: TurnTrace,
    name: str,
    counts: Callable[[T], bool] = bool,
) -> Iterator[T]:
    """Pass ``source`` through, marking the first item that carries something.

    Closing this closes ``source``, so interruption still reaches the model.
    """
    try:
        for item in source:
            if counts(item):
                trace.mark(name)
            yield item
    finally:
        close = getattr(source, "close", None)
        if close:
            close()

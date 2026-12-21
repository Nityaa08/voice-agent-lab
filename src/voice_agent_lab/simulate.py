"""A scripted caller that holds a call with the real pipeline.

A :class:`Scenario` is the caller's side of one conversation. The simulated
caller turns each line into audio, streams it into a
:class:`~voice_agent_lab.pipeline.VoicePipeline` frame by frame and reacts to
what the agent does: it waits for a reply to finish, or cuts in while it plays.
The VAD, turn manager, chunker, normaliser and pipeline are the real ones; only
the providers are whatever :class:`Agent` is given.

By default the caller's "voice" is :class:`~voice_agent_lab.tts.FakeTTS`, a
tone as long as the text, which suits a scripted speech-to-text. To measure a
real one, pass a synthesiser that produces actual speech as ``voice``.

``speed`` runs a call faster than real time: frames and playback are shortened
by the same factor. Latency figures only mean something at ``speed=1``.

Known limits:

* The caller starts a line only after the previous reply has started, so a
  caller who pauses mid-sentence and carries on is not simulated.
* Background noise is white and steady (``Scenario.noise_db``). There is no
  echo, packet loss, phone-line coding or non-steady noise such as a passing
  car or other voices.
* Faster than real time, interruption timing depends on how promptly the event
  loop wakes. Keep replies that are to be interrupted comfortably long.
"""

from __future__ import annotations

import asyncio
import math
import random
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Iterator

from .latency import LatencyTracer
from .llm import LLMProvider
from .pipeline import FakeOutput, PipelineConfig, PipelineEvent, VoicePipeline
from .stt import STTProvider
from .tts import FakeTTS, TTSProvider
from .wer import normalize_words

# how a caller's line can end: a pipeline outcome, or no reaction at all
OUTCOMES = (
    "response_finished",
    "interrupted",
    "cancelled",
    "response_failed",
    "no_words",
    "ignored",
)


@dataclass(frozen=True)
class CallerTurn:
    """One line from the caller, and what should come of it."""

    says: str
    # None: wait for the previous reply to finish. A number: start that long
    # after the previous reply begins to play.
    barge_in_after_ms: int | None = None
    gain_db: float = 0.0  # negative for a quiet caller
    outcome: str = "response_finished"  # expected; one of OUTCOMES
    expect: tuple[str, ...] = ()  # phrases the caller must hear in the reply
    forbid: tuple[str, ...] = ()  # phrases the caller must not hear

    def __post_init__(self) -> None:
        if not normalize_words(self.says):
            raise ValueError("says must contain at least one word")
        if self.barge_in_after_ms is not None and self.barge_in_after_ms < 0:
            raise ValueError("barge_in_after_ms must not be negative")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome: {self.outcome!r}")
        for phrases in (self.expect, self.forbid):
            # ("shipped") is a string, not a tuple, and would be checked letter by letter
            if isinstance(phrases, str) or not all(normalize_words(p) for p in phrases):
                raise ValueError("expect and forbid must be sequences of phrases")


@dataclass(frozen=True)
class Scenario:
    """The caller's side of a call.

    ``noise_db`` adds steady white noise with that RMS level (dBFS) to every
    frame the caller sends, speech and pauses alike. ``lead_in_ms`` is noise
    (or silence) before the first line, which an adaptive detector needs to
    measure the background. ``noise_seed`` makes the noise repeatable.
    """

    name: str
    turns: tuple[CallerTurn, ...]
    noise_db: float | None = None
    lead_in_ms: int = 0
    noise_seed: int = 0

    def __post_init__(self) -> None:
        if not self.name or not self.turns:
            raise ValueError("a scenario needs a name and at least one turn")
        if self.noise_db is not None and self.noise_db >= 0:
            raise ValueError("noise_db must be below 0 dBFS")
        if self.lead_in_ms < 0:
            raise ValueError("lead_in_ms must not be negative")
        if self.turns[0].barge_in_after_ms is not None:
            raise ValueError("the first turn has no reply to interrupt")


@dataclass(frozen=True)
class Agent:
    """The providers under test. Use fresh ones for every call."""

    stt: STTProvider
    llm: LLMProvider
    tts: TTSProvider


@dataclass(frozen=True)
class TurnRecord:
    outcome: str  # one of OUTCOMES, or "unfinished" if the call broke off
    agent_heard: str  # the transcript the agent answered
    caller_heard: str  # the reply sentences that played in full


@dataclass(frozen=True)
class CallRecord:
    turns: list[TurnRecord]  # one per caller turn that was started
    error: str | None = None


async def simulate_call(
    scenario: Scenario,
    agent: Agent,
    config: PipelineConfig | None = None,
    *,
    voice: TTSProvider | None = None,
    speed: float = 1.0,
    timeout_s: float = 120.0,
    tracer: LatencyTracer | None = None,
    executor: Executor | None = None,
    on_frame: Callable[[list[int]], None] | None = None,
    on_event: Callable[[PipelineEvent], None] | None = None,
) -> CallRecord:
    """Run ``scenario`` against ``agent`` and record what happened.

    A provider crash or a hang is returned in ``CallRecord.error`` rather than
    raised, so that one bad call does not stop a run of many.

    ``on_frame`` is called with every frame the caller sends and ``on_event``
    with every pipeline event, in order, from the event loop's thread. They
    let a caller draw the call (a waveform, a timeline); they must not block.
    """
    if speed <= 0 or timeout_s <= 0:
        raise ValueError("speed and timeout_s must be positive")
    config = config or PipelineConfig()
    caller = _Caller(scenario, config, voice or FakeTTS(), speed, on_frame, on_event)
    pipeline = VoicePipeline(
        agent.stt,
        agent.llm,
        agent.tts,
        FakeOutput(config.output_sample_rate, speed=1 / speed),
        config,
        on_event=caller.on_event,
        tracer=tracer,
        executor=executor,
    )
    # not wait_for: a provider's own TimeoutError must not look like ours
    run = asyncio.ensure_future(pipeline.run(caller.frames()))
    error = None
    try:
        done, _ = await asyncio.wait([run], timeout=timeout_s)
    finally:
        if not run.done():  # too slow, or this coroutine was cancelled
            run.cancel()
            await asyncio.wait([run])
    if not done:
        error = f"timed out after {timeout_s} s"
    elif failure := run.exception():
        error = f"{type(failure).__name__}: {failure}"
    return CallRecord(caller.records(pipeline), error)


class _Response:
    """One reply the pipeline attempted."""

    def __init__(self, turn_id: int, caller_turn: int, heard: str) -> None:
        self.turn_id = turn_id
        self.caller_turn = caller_turn
        self.heard = heard
        self.spoke = False
        self.outcome: str | None = None


class _Caller:
    def __init__(
        self,
        scenario: Scenario,
        config: PipelineConfig,
        voice: TTSProvider,
        speed: float,
        on_frame: Callable[[list[int]], None] | None = None,
        on_event: Callable[[PipelineEvent], None] | None = None,
    ) -> None:
        self._on_frame = on_frame
        self._on_event = on_event
        self._turns = scenario.turns
        self._lead_in_ms = scenario.lead_in_ms
        self._noise = random.Random(scenario.noise_seed)
        # uniform noise in +-a has RMS a / sqrt(3)
        self._noise_peak = (
            None
            if scenario.noise_db is None
            else 32768 * 10 ** (scenario.noise_db / 20) * math.sqrt(3)
        )
        self._vad = config.vad
        self._voice = voice
        self._interval = config.vad.frame_ms / 1000 / speed
        self._current = -1  # index of the caller turn in progress
        self._responses: dict[int, _Response] = {}

    def on_event(self, event: PipelineEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)
        response = self._responses.get(event.turn_id)
        if response is None:  # response_started, or no_words with nothing before it
            heard = event.detail if event.kind == "response_started" else ""
            response = _Response(event.turn_id, self._current, heard)
            self._responses[event.turn_id] = response
        if event.kind == "speaking":
            response.spoke = True
        elif event.kind != "response_started":
            response.outcome = event.kind

    async def frames(self) -> AsyncIterator[list[int]]:
        # silence long enough for the VAD to decide that a line has ended
        tail = self._frames_in(self._vad.min_silence_ms) + 2
        for _ in range(self._frames_in(self._lead_in_ms)):
            yield await self._pace(self._quiet())
        for index, turn in enumerate(self._turns):
            self._current = index
            for frame in self._speech(turn):
                yield await self._pace(self._with_noise(frame))
            for _ in range(tail):
                yield await self._pace(self._quiet())
            following = self._turns[index + 1 : index + 2]
            delay = following[0].barge_in_after_ms if following else None
            if delay is None:
                while self._busy():
                    yield await self._pace(self._quiet())
                continue
            while self._busy() and not self._speaking(index):
                yield await self._pace(self._quiet())
            for _ in range(self._frames_in(delay)):
                yield await self._pace(self._quiet())

    def _quiet(self) -> list[int]:
        """A frame with nobody speaking: silence, or the background noise."""
        return self._with_noise([0] * self._vad.samples_per_frame)

    def _with_noise(self, frame: list[int]) -> list[int]:
        peak = self._noise_peak
        if peak is None:
            return frame
        uniform = self._noise.uniform
        return [max(-32768, min(32767, round(s + uniform(-peak, peak)))) for s in frame]

    def _speech(self, turn: CallerTurn) -> Iterator[list[int]]:
        size = self._vad.samples_per_frame
        scale = 10 ** (turn.gain_db / 20)
        samples: list[int] = []
        for chunk in self._voice.synthesize(turn.says, self._vad.sample_rate):
            samples += [max(-32768, min(32767, round(s * scale))) for s in chunk]
        samples += [0] * (-len(samples) % size)  # pad the last frame
        for start in range(0, len(samples), size):
            yield samples[start : start + size]

    def _frames_in(self, ms: int) -> int:
        return -(-ms // self._vad.frame_ms)

    async def _pace(self, frame: list[int]) -> list[int]:
        await asyncio.sleep(self._interval)
        if self._on_frame is not None:
            self._on_frame(frame)
        return frame

    def _busy(self) -> bool:
        return any(r.outcome is None for r in self._responses.values())

    def _speaking(self, caller_turn: int) -> bool:
        return any(
            r.spoke and r.caller_turn == caller_turn for r in self._responses.values()
        )

    def records(self, pipeline: VoicePipeline) -> list[TurnRecord]:
        # history holds a user message for every reply that played, in order,
        # followed by an assistant message if a whole sentence got through
        said: dict[int, str] = {}
        history = iter(pipeline.history)
        message = next(history, None)
        for response in self._responses.values():
            if not response.spoke or message is None:
                continue
            message = next(history, None)  # past the user message
            if message and message.role == "assistant":
                said[response.turn_id] = message.content
                message = next(history, None)

        records = []
        for index in range(self._current + 1):
            mine = [r for r in self._responses.values() if r.caller_turn == index]
            records.append(
                TurnRecord(
                    outcome=(mine[-1].outcome or "unfinished") if mine else "ignored",
                    agent_heard=" ".join(r.heard for r in mine if r.heard),
                    caller_heard=" ".join(said[r.turn_id] for r in mine if r.turn_id in said),
                )
            )
        return records

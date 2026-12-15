"""Hold many simulated calls at once and find what gives way first.

:func:`run_load` runs ``calls`` copies of a
:class:`~voice_agent_lab.simulate.Scenario` against the real pipeline on one
event loop, at real speed, and reports:

* **Reply delay.** The per-stage p50 and p95 from
  :mod:`voice_agent_lab.latency`, over all turns of all calls.
* **Event loop lag.** How late a 10 ms sleep wakes up. A rise means the loop
  itself is too busy, so audio is being read late. The reply delay then
  *under*-states what a caller waits, so read the two together.
* **Failed calls,** graded as in :mod:`voice_agent_lab.evals`.
* CPU time and the most threads seen.

:func:`sweep` raises the number of calls until a :class:`LoadLimits` is crossed.

Real providers spend their time waiting on the network. :func:`delayed_agent`
imitates that with blocking sleeps, which hold a thread as a blocking client
does. Run it from the command line::

    python -m voice_agent_lab.loadtest --calls 1 10 50 100 --workers 6

Known limits:

* Calls go straight into the pipeline: no sockets, WebSocket framing or phone
  audio conversion, so this is an upper bound on what a server would hold.
* The simulated callers share the process and the event loop with the agent,
  so their own cost is included.
* The delays are fixed. Real services slow down and rate-limit under load.
* A p95 over a few dozen turns is a rough figure.
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

from .evals import grade
from .latency import LatencyTracer, StageStats, percentile
from .llm import FakeLLM, LLMProvider, Message
from .pipeline import PipelineConfig
from .simulate import Agent, CallerTurn, Scenario, simulate_call
from .stt import FakeSTT, STTProvider, STTStream, Transcript
from .tts import FakeTTS, TTSProvider

_PROBE_S = 0.01


@dataclass(frozen=True)
class ProviderDelays:
    """How long each imitated service keeps a thread waiting."""

    stt_ms: int = 150  # to finalize an utterance
    llm_ms: int = 300  # to the first piece of the reply
    tts_ms: int = 150  # to the first audio of each sentence

    def __post_init__(self) -> None:
        if min(self.stt_ms, self.llm_ms, self.tts_ms) < 0:
            raise ValueError("delays must not be negative")


def delayed_agent(agent: Agent, delays: ProviderDelays) -> Agent:
    """The same providers, each made as slow as ``delays`` says."""
    return Agent(
        _DelayedSTT(agent.stt, delays.stt_ms / 1000),
        _DelayedLLM(agent.llm, delays.llm_ms / 1000),
        _DelayedTTS(agent.tts, delays.tts_ms / 1000),
    )


class _DelayedSTT:
    def __init__(self, inner: STTProvider, delay_s: float) -> None:
        self._inner = inner
        self._delay_s = delay_s

    def open_stream(self, sample_rate: int) -> STTStream:
        return _DelayedStream(self._inner.open_stream(sample_rate), self._delay_s)


class _DelayedStream:
    def __init__(self, inner: STTStream, delay_s: float) -> None:
        self._inner = inner
        self._delay_s = delay_s

    def send_audio(self, samples: Sequence[int]) -> list[Transcript]:
        return self._inner.send_audio(samples)

    def finalize(self) -> list[Transcript]:
        time.sleep(self._delay_s)
        return self._inner.finalize()

    def close(self) -> list[Transcript]:
        return self._inner.close()


class _DelayedLLM:
    def __init__(self, inner: LLMProvider, delay_s: float) -> None:
        self._inner = inner
        self._delay_s = delay_s

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        time.sleep(self._delay_s)  # in the reply's thread: see pipeline
        yield from self._inner.stream(messages)


class _DelayedTTS:
    def __init__(self, inner: TTSProvider, delay_s: float) -> None:
        self._inner = inner
        self._delay_s = delay_s

    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        time.sleep(self._delay_s)
        yield from self._inner.synthesize(text, sample_rate)


class RememberingTTS:
    """Synthesise each text once and replay it.

    Making audio in Python costs CPU that a remote synthesiser would not, and
    would distort a load test.
    """

    def __init__(self, inner: TTSProvider) -> None:
        self._inner = inner
        self._audio: dict[tuple[str, int], list[list[int]]] = {}

    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        key = (text, sample_rate)
        if key not in self._audio:
            self._audio[key] = list(self._inner.synthesize(text, sample_rate))
        return iter(self._audio[key])


@dataclass(frozen=True)
class LoadLimits:
    """Where a load level stops being acceptable."""

    max_p95_total_ms: float = 1200.0  # caller stops to agent audio
    max_p95_loop_lag_ms: float = 50.0

    def __post_init__(self) -> None:
        if min(self.max_p95_total_ms, self.max_p95_loop_lag_ms) <= 0:
            raise ValueError("limits must be positive")


@dataclass(frozen=True)
class LoadResult:
    calls: int
    failures: tuple[str, ...]  # one line for each call that failed
    stages: dict[str, StageStats]  # as from LatencyTracer.summary()
    loop_lag: StageStats  # milliseconds
    wall_s: float
    cpu_s: float
    peak_threads: int

    def breaches(self, limits: LoadLimits) -> list[str]:
        """What is wrong at this level; empty if nothing is."""
        found = []
        if self.failures:
            found.append(f"{len(self.failures)} of {self.calls} calls failed")
        total = self.stages.get("total")
        if total is None:
            if not self.failures:
                found.append("no turn was answered")
        elif total.p95 > limits.max_p95_total_ms:
            found.append(
                f"reply delay p95 {total.p95:.0f} ms is over {limits.max_p95_total_ms:.0f} ms"
            )
        if self.loop_lag.p95 > limits.max_p95_loop_lag_ms:
            found.append(
                f"event loop lag p95 {self.loop_lag.p95:.0f} ms"
                f" is over {limits.max_p95_loop_lag_ms:.0f} ms"
            )
        return found


async def run_load(
    scenario: Scenario,
    make_agent: Callable[[], Agent],
    calls: int,
    *,
    ramp_s: float = 1.0,
    config: PipelineConfig | None = None,
    voice: TTSProvider | None = None,
    executor: Executor | None = None,
    timeout_s: float = 120.0,
) -> LoadResult:
    """Hold ``calls`` calls at once, their starts spread over ``ramp_s`` seconds.

    ``make_agent`` supplies fresh providers for each call. ``executor`` runs the
    blocking speech-to-text work of every call; see
    :class:`~voice_agent_lab.pipeline.VoicePipeline`. It is not shut down here.
    """
    if calls < 1:
        raise ValueError("calls must be at least 1")
    if ramp_s < 0:
        raise ValueError("ramp_s must not be negative")
    voice = voice or RememberingTTS(FakeTTS())
    tracer = LatencyTracer()

    async def one(index: int) -> str | None:
        await asyncio.sleep(ramp_s * index / calls)
        record = await simulate_call(
            scenario,
            make_agent(),
            config,
            voice=voice,
            timeout_s=timeout_s,
            tracer=tracer,
            executor=executor,
        )
        failures = grade(scenario, record).failures
        return f"call {index + 1}: {failures[0]}" if failures else None

    lags: list[float] = []
    peak = [threading.active_count()]
    probe = asyncio.create_task(_probe(lags, peak))
    started, cpu_started = time.perf_counter(), time.process_time()
    tasks = [asyncio.create_task(one(index)) for index in range(calls)]
    try:
        outcomes = await asyncio.gather(*tasks)
    finally:
        for task in (*tasks, probe):
            task.cancel()
        await asyncio.wait([*tasks, probe])
    lags = lags or [0.0]
    return LoadResult(
        calls=calls,
        failures=tuple(failure for failure in outcomes if failure),
        stages=tracer.summary(),
        loop_lag=StageStats(len(lags), percentile(lags, 50), percentile(lags, 95), max(lags)),
        wall_s=time.perf_counter() - started,
        cpu_s=time.process_time() - cpu_started,
        peak_threads=peak[0],
    )


async def _probe(lags: list[float], peak: list[int]) -> None:
    loop = asyncio.get_running_loop()
    while True:
        before = loop.time()
        await asyncio.sleep(_PROBE_S)
        lags.append(max(0.0, (loop.time() - before - _PROBE_S) * 1000))
        peak[0] = max(peak[0], threading.active_count())


async def sweep(
    scenario: Scenario,
    make_agent: Callable[[], Agent],
    levels: Sequence[int],
    limits: LoadLimits,
    **options,
) -> list[LoadResult]:
    """:func:`run_load` at each level in turn, stopping after the first that breaks."""
    if not levels or any(a >= b for a, b in zip(levels, levels[1:])):
        raise ValueError("levels must be a rising list of call counts")
    results = []
    for calls in levels:
        results.append(await run_load(scenario, make_agent, calls, **options))
        if results[-1].breaches(limits):
            break
    return results


def format_results(results: Sequence[LoadResult]) -> str:
    """One row per load level. Times are milliseconds."""
    header = ("calls", "failed", "stt_p95", "total_p50", "total_p95", "lag_p95", "cpu", "threads")
    rows = [header]
    for r in results:
        stt, total = r.stages.get("stt"), r.stages.get("total")
        rows.append(
            (
                str(r.calls),
                str(len(r.failures)),
                f"{stt.p95:.0f}" if stt else "-",
                f"{total.p50:.0f}" if total else "-",
                f"{total.p95:.0f}" if total else "-",
                f"{r.loop_lag.p95:.0f}",
                f"{r.cpu_s / r.wall_s:.0%}",  # of one core
                str(r.peak_threads),
            )
        )
    return "\n".join("".join(f"{cell:>11}" for cell in row) for row in rows)


_SCENARIO = Scenario(
    "order-status",
    (
        CallerTurn("where is my order", expect=("ships today",)),
        CallerTurn("thank you very much", expect=("welcome",)),
    ),
)


def _fake_agent() -> Agent:
    return Agent(
        FakeSTT([turn.says for turn in _SCENARIO.turns]),
        FakeLLM(["It ships today.", "You are welcome."]),
        RememberingTTS(FakeTTS()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load test the pipeline with simulated calls.")
    parser.add_argument("--calls", type=int, nargs="+", default=[1, 10, 50, 100])
    parser.add_argument(
        "--workers",
        type=int,
        help="threads for blocking speech-to-text work (default: asyncio's own pool)",
    )
    parser.add_argument("--stt-ms", type=int, default=ProviderDelays.stt_ms)
    parser.add_argument("--llm-ms", type=int, default=ProviderDelays.llm_ms)
    parser.add_argument("--tts-ms", type=int, default=ProviderDelays.tts_ms)
    parser.add_argument("--ramp-s", type=float, default=1.0)
    parser.add_argument("--max-p95-ms", type=float, default=LoadLimits.max_p95_total_ms)
    args = parser.parse_args(argv)
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be at least 1")

    delays = ProviderDelays(args.stt_ms, args.llm_ms, args.tts_ms)
    limits = LoadLimits(max_p95_total_ms=args.max_p95_ms)
    shared_tts = _fake_agent().tts  # one memory of the audio for every call

    def make_agent() -> Agent:
        agent = _fake_agent()
        return delayed_agent(Agent(agent.stt, agent.llm, shared_tts), delays)

    pool = ThreadPoolExecutor(args.workers) if args.workers else nullcontext()
    with pool as executor:
        results = asyncio.run(
            sweep(
                _SCENARIO,
                make_agent,
                args.calls,
                limits,
                ramp_s=args.ramp_s,
                executor=executor,
            )
        )
    print(format_results(results))
    breaches = results[-1].breaches(limits)
    if breaches:
        print(f"broke at {results[-1].calls} calls: " + "; ".join(breaches))
        return 1
    print(f"within limits up to {results[-1].calls} calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Where the time goes between the caller stopping and the agent starting.

Each turn gets a :class:`TurnTrace`: a timestamp for every point the audio or
text passes through. A stage is the gap between two neighbouring marks, so the
stages of a turn add up to its total:

====================  =====================================================
stage                 from -> to
====================  =====================================================
``endpoint``          caller stops -> VAD decides they have finished
``stt``               -> the final transcript is back
``llm_first_token``   -> the model's first piece of text
``llm_first_sentence``  -> the first sentence is complete
``tts_first_audio``   -> the first synthesised audio
``playout``           -> that audio is handed to the output
====================  =====================================================

:class:`LatencyTracer` collects traces, from one call or many, and reports the
50th and 95th percentile of each stage. Percentiles do not add up: the p95 of
the total is not the sum of the stage p95s.

Known limits:

* The last mark is the moment audio is handed to the output. Network and phone
  delays after that, and before the caller's audio arrives, are not measured.
* ``speech_stopped`` is worked back from the VAD's delay in audio time, which
  assumes frames arrive and are processed as fast as they are spoken. If they
  queue up, the wait is under-reported.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable

MARKS = (
    "speech_stopped",
    "endpointed",
    "transcribed",
    "first_token",
    "first_sentence",
    "first_audio",
    "playing",
)
STAGES = (
    "endpoint",
    "stt",
    "llm_first_token",
    "llm_first_sentence",
    "tts_first_audio",
    "playout",
)


def percentile(values: Iterable[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value that ``q`` % do not exceed.

    The result is always one of the measured values. With fewer than 20 values
    the 95th percentile is simply the largest.
    """
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no values")
    if not 0 < q <= 100:
        raise ValueError("q must be above 0 and at most 100")
    rank = math.ceil(q * len(ordered) / 100)  # multiply first: avoids 7.000000000000001
    return ordered[rank - 1]


class TurnTrace:
    """Timestamps for one turn. Times are seconds from ``clock``.

    Marks may be made from different threads, as long as each name is made by
    only one of them.
    """

    def __init__(self, turn_id: int, clock: Callable[[], float]) -> None:
        self.turn_id = turn_id
        self.marks: dict[str, float] = {}
        self.outcome: str | None = None
        self._clock = clock

    def mark(self, name: str, at: float | None = None) -> None:
        """Record that ``name`` happened, now or at ``at``. Only the first counts."""
        if name not in MARKS:
            raise ValueError(f"unknown mark: {name!r}")
        self.marks.setdefault(name, self._clock() if at is None else at)

    def finish(self, outcome: str) -> None:
        """Record how the turn ended. Only the first counts."""
        if self.outcome is None:
            self.outcome = outcome

    def stages_ms(self) -> dict[str, float]:
        """Duration of each stage that has both of its marks."""
        return {
            stage: (self.marks[end] - self.marks[start]) * 1000
            for stage, start, end in zip(STAGES, MARKS, MARKS[1:])
            if start in self.marks and end in self.marks
        }

    @property
    def total_ms(self) -> float | None:
        """Caller stops to agent audio, or ``None`` if nothing was played."""
        if "speech_stopped" not in self.marks or "playing" not in self.marks:
            return None
        return (self.marks["playing"] - self.marks["speech_stopped"]) * 1000


@dataclass(frozen=True)
class StageStats:
    count: int
    p50: float
    p95: float
    max: float


class LatencyTracer:
    """Collects the traces of many turns. ``turns`` grows until you drop it."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.turns: list[TurnTrace] = []

    def start_turn(self, turn_id: int) -> TurnTrace:
        trace = TurnTrace(turn_id, self.clock)
        self.turns.append(trace)
        return trace

    def summary(self) -> dict[str, StageStats]:
        """Statistics per stage and for ``total``, over turns that played audio.

        Turns that never played are left out so that every row describes the
        same turns; count them with :meth:`outcomes`.
        """
        answered = [turn for turn in self.turns if turn.total_ms is not None]
        columns: dict[str, list[float]] = {name: [] for name in (*STAGES, "total")}
        for turn in answered:
            for stage, ms in turn.stages_ms().items():
                columns[stage].append(ms)
            columns["total"].append(turn.total_ms)
        return {
            name: StageStats(len(ms), percentile(ms, 50), percentile(ms, 95), max(ms))
            for name, ms in columns.items()
            if ms
        }

    def outcomes(self) -> dict[str, int]:
        """How many turns ended each way, heard or not."""
        return dict(Counter(turn.outcome or "unfinished" for turn in self.turns))

    def report(self) -> str:
        """The summary as a plain text table."""
        lines = [f"{'stage':<20}{'turns':>7}{'p50_ms':>9}{'p95_ms':>9}{'max_ms':>9}"]
        for name, s in self.summary().items():
            lines.append(f"{name:<20}{s.count:>7}{s.p50:>9.0f}{s.p95:>9.0f}{s.max:>9.0f}")
        ended = ", ".join(f"{name} {count}" for name, count in sorted(self.outcomes().items()))
        lines.append(f"turns: {len(self.turns)}" + (f" ({ended})" if ended else ""))
        return "\n".join(lines)

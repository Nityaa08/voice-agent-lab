"""Score scripted calls and compare one run with another.

Two things are measured for each :class:`~voice_agent_lab.simulate.Scenario`:

* **Task completion.** A scenario passes only if every turn ends the way it
  should and the caller hears what was required and nothing forbidden.
* **Word error rate** between what the caller said and what the agent
  transcribed. It is reported separately: a call can succeed despite a
  misheard word, or fail with a perfect transcript.

Save :meth:`EvalReport.to_dict` as a baseline and pass it to
:func:`find_regressions` after a change.

Known limits:

* Phrase checks match words, not meaning: "has not shipped" contains "shipped".
* Only sentences that played in full are checked, so a forbidden phrase in a
  sentence the caller cut off goes unnoticed.
* Turns that never ran because a call broke off are left out of word error
  rate. They show up as failures, so read the two figures together.
* One run per scenario. A real model varies between runs and needs several.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .latency import LatencyTracer
from .pipeline import PipelineConfig
from .simulate import Agent, CallRecord, Scenario, simulate_call
from .tts import TTSProvider
from .wer import WERResult, normalize_words, word_error_rate


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    failures: tuple[str, ...]
    wer: WERResult

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class EvalReport:
    results: tuple[ScenarioResult, ...]
    latency: str | None = None  # the tracer's table; only from real-speed runs

    @property
    def completed(self) -> int:
        return sum(result.passed for result in self.results)

    @property
    def completion_rate(self) -> float:
        return self.completed / len(self.results)

    @property
    def wer(self) -> WERResult:
        """All scenarios pooled: total errors over total reference words."""
        parts = [result.wer for result in self.results]
        return WERResult(
            sum(p.substitutions for p in parts),
            sum(p.deletions for p in parts),
            sum(p.insertions for p in parts),
            sum(p.reference_words for p in parts),
        )

    def table(self) -> str:
        width = max(len("scenario"), *(len(r.name) for r in self.results)) + 2
        lines = [f"{'scenario':<{width}}{'result':<8}{'wer':>7}"]
        for r in self.results:
            rate = _percent(r.wer.errors, r.wer.reference_words)
            lines.append(f"{r.name:<{width}}{'pass' if r.passed else 'FAIL':<8}{rate:>7}")
        wer = self.wer
        lines.append(
            f"task completion: {self.completed}/{len(self.results)}"
            f" ({self.completion_rate:.0%})"
        )
        lines.append(
            f"word error rate: {_percent(wer.errors, wer.reference_words)}"
            f" ({wer.errors} errors in {wer.reference_words} words)"
        )
        lines += [f"{r.name}: {failure}" for r in self.results for failure in r.failures]
        if self.latency:
            lines += ["", self.latency]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """What a later run is compared with. Latency is not kept: it varies."""
        return {
            "scenarios": {
                r.name: {
                    "passed": r.passed,
                    "errors": r.wer.errors,
                    "reference_words": r.wer.reference_words,
                }
                for r in self.results
            }
        }


def grade(scenario: Scenario, record: CallRecord) -> ScenarioResult:
    """Check one recorded call against its script."""
    failures = [record.error] if record.error else []
    substitutions = deletions = insertions = words = 0
    for number, turn in enumerate(scenario.turns, start=1):
        if number > len(record.turns):
            failures.append(f"turn {number}: not run")
            continue
        got = record.turns[number - 1]
        if got.outcome != turn.outcome:
            failures.append(f"turn {number}: expected {turn.outcome}, got {got.outcome}")
        heard = normalize_words(got.caller_heard)
        failures += [
            f"turn {number}: caller did not hear {phrase!r}"
            for phrase in turn.expect
            if not _contains(heard, phrase)
        ]
        failures += [
            f"turn {number}: caller heard {phrase!r}"
            for phrase in turn.forbid
            if _contains(heard, phrase)
        ]
        if turn.outcome != "ignored":  # its words are meant to be dropped
            wer = word_error_rate(turn.says, got.agent_heard)
            substitutions += wer.substitutions
            deletions += wer.deletions
            insertions += wer.insertions
            words += wer.reference_words
    result = WERResult(substitutions, deletions, insertions, words)
    return ScenarioResult(scenario.name, tuple(failures), result)


async def run_eval(
    scenarios: Sequence[Scenario],
    make_agent: Callable[[Scenario], Agent],
    config: PipelineConfig | None = None,
    *,
    voice: TTSProvider | None = None,
    speed: float = 1.0,
    timeout_s: float = 120.0,
) -> EvalReport:
    """Run the scenarios one after another, each against a fresh agent."""
    names = [scenario.name for scenario in scenarios]
    if not names or len(set(names)) != len(names):
        raise ValueError("need at least one scenario, with unique names")
    tracer = LatencyTracer()
    results = []
    for scenario in scenarios:
        record = await simulate_call(
            scenario,
            make_agent(scenario),
            config,
            voice=voice,
            speed=speed,
            timeout_s=timeout_s,
            tracer=tracer,
        )
        results.append(grade(scenario, record))
    return EvalReport(tuple(results), tracer.report() if speed == 1 else None)


def find_regressions(baseline: dict, current: dict, wer_tolerance: float = 0.0) -> list[str]:
    """What got worse between two :meth:`EvalReport.to_dict` results.

    ``wer_tolerance`` is the rise in a scenario's word error rate that is
    allowed, as a fraction: 0.02 is two percentage points.
    """
    found = []
    for name, before in baseline["scenarios"].items():
        after = current["scenarios"].get(name)
        if after is None:
            found.append(f"{name}: missing from this run")
            continue
        if before["passed"] and not after["passed"]:
            found.append(f"{name}: passed before, fails now")
        if before["reference_words"] and after["reference_words"]:
            old = before["errors"] / before["reference_words"]
            new = after["errors"] / after["reference_words"]
            if new - old > wer_tolerance + 1e-9:
                found.append(f"{name}: word error rate {old:.1%} -> {new:.1%}")
    return found


def _contains(words: list[str], phrase: str) -> bool:
    """Whether the words of ``phrase`` appear in ``words``, next to each other."""
    wanted = normalize_words(phrase)
    return any(words[i : i + len(wanted)] == wanted for i in range(len(words)))


def _percent(errors: int, words: int) -> str:
    return f"{errors / words:.1%}" if words else "-"

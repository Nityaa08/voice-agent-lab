import asyncio
import json

import pytest

from voice_agent_lab import FakeLLM, FakeSTT, FakeTTS
from voice_agent_lab.evals import find_regressions, grade, run_eval
from voice_agent_lab.simulate import Agent, CallerTurn, CallRecord, Scenario, TurnRecord

ORDER = Scenario(
    "order status",
    (CallerTurn("where is my order", expect=("shipped",), forbid=("refund",)),),
)


def record(outcome="response_finished", agent_heard="where is my order", caller_heard="It shipped."):
    return CallRecord([TurnRecord(outcome, agent_heard, caller_heard)])


def test_a_call_that_meets_every_expectation_passes():
    result = grade(ORDER, record())

    assert result.passed
    assert result.failures == ()
    assert result.wer.rate == 0.0


def test_a_missing_phrase_and_a_forbidden_one_are_both_reported():
    result = grade(ORDER, record(caller_heard="Your refund is on its way."))

    assert result.failures == (
        "turn 1: caller did not hear 'shipped'",
        "turn 1: caller heard 'refund'",
    )


def test_phrases_match_whole_words_ignoring_case_and_punctuation():
    scenario = Scenario("s", (CallerTurn("hi", expect=("On Monday",), forbid=("ship",)),))
    result = grade(scenario, record(agent_heard="hi", caller_heard="Shipped; on Monday!"))

    assert result.passed


def test_an_unexpected_outcome_fails_the_scenario():
    result = grade(ORDER, record(outcome="response_failed", caller_heard=""))

    assert result.failures[0] == "turn 1: expected response_finished, got response_failed"


def test_transcription_errors_are_counted_without_failing_the_task():
    result = grade(ORDER, record(agent_heard="where is my ordeal"))

    assert result.passed
    assert (result.wer.errors, result.wer.reference_words) == (1, 4)


def test_nothing_transcribed_counts_every_word_as_deleted():
    result = grade(ORDER, record(outcome="no_words", agent_heard="", caller_heard=""))

    assert (result.wer.deletions, result.wer.reference_words) == (4, 4)


def test_sounds_meant_to_be_ignored_are_left_out_of_word_error_rate():
    scenario = Scenario("s", (CallerTurn("hi"), CallerTurn("mm-hm", outcome="ignored")))
    calls = CallRecord(
        [TurnRecord("response_finished", "hi", "Hello."), TurnRecord("ignored", "", "")]
    )
    result = grade(scenario, calls)

    assert result.passed
    assert result.wer.reference_words == 1


def test_a_crashed_call_fails_and_lists_turns_that_never_ran():
    result = grade(ORDER, CallRecord([], error="STTError: cannot connect"))

    assert result.failures == ("STTError: cannot connect", "turn 1: not run")
    assert result.wer.reference_words == 0


def run(scenarios, make_agent, **options):
    return asyncio.run(run_eval(scenarios, make_agent, speed=20.0, **options))


def scripted(scenario):
    heard = {"order status": "where is my ordeal", "cancel": "cancel it"}[scenario.name]
    reply = {"order status": "It shipped.", "cancel": "I cannot do that."}[scenario.name]
    return Agent(FakeSTT([heard]), FakeLLM([reply]), FakeTTS(ms_per_char=10))


CANCEL = Scenario("cancel", (CallerTurn("cancel it", expect=("cancelled",)),))


def test_a_run_reports_task_completion_and_pooled_word_error_rate():
    report = run([ORDER, CANCEL], scripted)

    assert [result.passed for result in report.results] == [True, False]
    assert (report.completed, report.completion_rate) == (1, 0.5)
    assert (report.wer.errors, report.wer.reference_words) == (1, 6)  # 1 of 4 + 0 of 2
    table = report.table()
    assert "task completion: 1/2 (50%)" in table
    assert "word error rate: 16.7% (1 errors in 6 words)" in table
    assert "cancel: turn 1: caller did not hear 'cancelled'" in table


def test_latency_is_reported_only_at_real_call_speed():
    assert run([ORDER], scripted).latency is None

    report = asyncio.run(run_eval([ORDER], scripted))
    assert "tts_first_audio" in report.latency
    assert "tts_first_audio" in report.table()


def test_scenario_names_must_be_unique_and_present():
    with pytest.raises(ValueError):
        run([ORDER, ORDER], scripted)
    with pytest.raises(ValueError):
        run([], scripted)


def test_a_saved_report_is_plain_json():
    saved = json.loads(json.dumps(run([ORDER], scripted).to_dict()))

    assert saved == {
        "scenarios": {"order status": {"passed": True, "errors": 1, "reference_words": 4}}
    }


def saved(**scenarios):
    return {
        "scenarios": {
            name: {"passed": passed, "errors": errors, "reference_words": 10}
            for name, (passed, errors) in scenarios.items()
        }
    }


def test_no_change_and_improvements_are_not_regressions():
    baseline = saved(a=(True, 2), b=(False, 5))

    assert find_regressions(baseline, baseline) == []
    assert find_regressions(baseline, saved(a=(True, 0), b=(True, 1), c=(False, 9))) == []


def test_new_failures_worse_transcripts_and_dropped_scenarios_are_regressions():
    baseline = saved(a=(True, 0), b=(True, 1), c=(True, 0))
    current = saved(a=(False, 0), b=(True, 3))

    assert find_regressions(baseline, current) == [
        "a: passed before, fails now",
        "b: word error rate 10.0% -> 30.0%",
        "c: missing from this run",
    ]


def test_a_small_rise_in_word_error_rate_can_be_tolerated():
    assert find_regressions(saved(a=(True, 1)), saved(a=(True, 2)), wer_tolerance=0.1) == []

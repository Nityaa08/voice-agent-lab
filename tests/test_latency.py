import pytest

from voice_agent_lab.latency import STAGES, LatencyTracer, TurnTrace, percentile


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize(
    "q, expected", [(50, 30), (95, 50), (100, 50), (20, 10), (21, 20), (1, 10)]
)
def test_percentile_is_the_nearest_rank(q, expected):
    assert percentile([50, 10, 40, 20, 30], q) == expected


def test_percentile_rank_is_not_pushed_up_by_float_rounding():
    # 7 / 100 * 100 is 7.000000000000001, which would round up to the 8th value
    assert percentile(range(1, 101), 7) == 7


@pytest.mark.parametrize("values, q", [([], 50), ([1], 0), ([1], 101)])
def test_percentile_rejects_nothing_to_measure_and_impossible_ranks(values, q):
    with pytest.raises(ValueError):
        percentile(values, q)


def full_trace(tracer, turn_id, steps_ms):
    """A trace whose six stages last ``steps_ms``."""
    clock = tracer.clock
    trace = tracer.start_turn(turn_id)
    trace.mark("speech_stopped")
    for name, ms in zip(
        ["endpointed", "transcribed", "first_token", "first_sentence", "first_audio", "playing"],
        steps_ms,
    ):
        clock.now += ms / 1000
        trace.mark(name)
    return trace


def test_stages_are_the_gaps_between_marks_and_add_up_to_the_total():
    trace = full_trace(LatencyTracer(Clock()), 1, [300, 50, 400, 100, 200, 5])
    stages = trace.stages_ms()
    assert list(stages) == list(STAGES)
    assert list(stages.values()) == pytest.approx([300, 50, 400, 100, 200, 5])
    assert trace.total_ms == pytest.approx(1055)


def test_only_the_first_time_a_mark_is_made_counts():
    clock = Clock()
    trace = LatencyTracer(clock).start_turn(1)
    trace.mark("first_token")
    first = trace.marks["first_token"]
    clock.now += 1
    trace.mark("first_token")
    assert trace.marks["first_token"] == first


def test_a_mark_can_be_given_a_time_worked_out_by_the_caller():
    trace = LatencyTracer(Clock()).start_turn(1)
    trace.mark("speech_stopped", at=99.7)
    trace.mark("endpointed")
    assert trace.stages_ms() == {"endpoint": pytest.approx(300)}


def test_an_unknown_mark_is_an_error():
    with pytest.raises(ValueError):
        TurnTrace(1, Clock()).mark("first_tokn")


def test_a_turn_that_never_played_has_no_total():
    trace = LatencyTracer(Clock()).start_turn(1)
    trace.mark("speech_stopped")
    trace.mark("endpointed")
    assert trace.total_ms is None
    assert list(trace.stages_ms()) == ["endpoint"]


def test_summary_covers_only_turns_that_reached_playback():
    tracer = LatencyTracer(Clock())
    for turn_id, first_token in enumerate([100, 200, 900], start=1):
        full_trace(tracer, turn_id, [300, 0, first_token, 0, 0, 0])
    silent = tracer.start_turn(4)  # failed before any audio
    silent.mark("speech_stopped")
    tracer.clock.now += 30
    silent.mark("endpointed")

    summary = tracer.summary()
    assert list(summary) == [*STAGES, "total"]
    assert summary["endpoint"].count == 3
    assert summary["llm_first_token"].p50 == pytest.approx(200)
    assert summary["llm_first_token"].p95 == pytest.approx(900)
    assert summary["total"].p50 == pytest.approx(500)
    assert summary["total"].max == pytest.approx(1200)


def test_summary_is_empty_before_anything_has_played():
    tracer = LatencyTracer(Clock())
    tracer.start_turn(1)
    assert tracer.summary() == {}


def test_outcomes_count_every_turn_including_those_never_heard():
    tracer = LatencyTracer(Clock())
    tracer.start_turn(1).finish("response_finished")
    tracer.start_turn(2).finish("response_failed")
    tracer.start_turn(3)
    assert tracer.outcomes() == {"response_finished": 1, "response_failed": 1, "unfinished": 1}


def test_the_first_outcome_is_kept():
    trace = LatencyTracer(Clock()).start_turn(1)
    trace.finish("interrupted")
    trace.finish("response_finished")
    assert trace.outcome == "interrupted"


def test_report_lists_each_stage_and_what_happened_to_the_turns():
    tracer = LatencyTracer(Clock())
    full_trace(tracer, 1, [300, 50, 400, 100, 200, 5]).finish("response_finished")
    tracer.start_turn(2).finish("no_words")
    lines = tracer.report().splitlines()
    assert lines[0].split() == ["stage", "turns", "p50_ms", "p95_ms", "max_ms"]
    assert lines[1].split() == ["endpoint", "1", "300", "300", "300"]
    assert lines[7].split() == ["total", "1", "1055", "1055", "1055"]
    assert lines[8] == "turns: 2 (no_words 1, response_finished 1)"


def test_report_with_no_turns():
    assert LatencyTracer(Clock()).report().splitlines()[-1] == "turns: 0"

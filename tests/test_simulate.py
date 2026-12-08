import asyncio

import pytest

from voice_agent_lab import FakeLLM, FakeSTT, FakeTTS, LatencyTracer, LLMError, STTError
from voice_agent_lab.simulate import Agent, CallerTurn, Scenario, simulate_call

# 20 times faster than a real call; replies below are long enough that the
# interruption tests do not depend on exact timing
FAST = 20.0
LONG_REPLY = "Let me read the whole policy to you now, " * 4 + "and that is the end."


def agent(heard, replies, reply_ms_per_char=10):
    return Agent(FakeSTT(heard), FakeLLM(replies), FakeTTS(ms_per_char=reply_ms_per_char))


def call(scenario, under_test, **options):
    options.setdefault("speed", FAST)
    return asyncio.run(simulate_call(scenario, under_test, **options))


def test_each_caller_turn_records_what_both_sides_heard():
    scenario = Scenario(
        "two turns", (CallerTurn("where is my order"), CallerTurn("thank you"))
    )
    record = call(scenario, agent(["where is my ordeal", "thank you"], ["It shipped.", "Bye."]))

    assert record.error is None
    assert [turn.outcome for turn in record.turns] == ["response_finished"] * 2
    assert [turn.agent_heard for turn in record.turns] == ["where is my ordeal", "thank you"]
    assert [turn.caller_heard for turn in record.turns] == ["It shipped.", "Bye."]


def test_a_caller_who_cuts_in_interrupts_the_reply():
    scenario = Scenario(
        "barge in",
        (
            CallerTurn("read me the policy"),
            CallerTurn("stop I only need the price", barge_in_after_ms=200),
        ),
    )
    record = call(
        scenario,
        agent(
            ["read me the policy", "stop I only need the price"],
            ["Sure. " + LONG_REPLY, "It is ten dollars."],
            reply_ms_per_char=60,
        ),
    )

    first, second = record.turns
    assert first.outcome == "interrupted"
    assert first.caller_heard == "Sure."  # only the sentence that played in full
    assert second.outcome == "response_finished"
    assert second.caller_heard == "It is ten dollars."


def test_a_short_sound_over_the_agent_is_ignored():
    scenario = Scenario(
        "backchannel",
        (CallerTurn("read me the policy"), CallerTurn("mm-hm", barge_in_after_ms=200)),
    )
    record = call(
        scenario,
        agent(["read me the policy", "mm-hm"], [LONG_REPLY], reply_ms_per_char=60),
    )

    assert [turn.outcome for turn in record.turns] == ["response_finished", "ignored"]
    assert record.turns[0].caller_heard == LONG_REPLY
    assert record.turns[1].agent_heard == ""


def test_a_caller_too_quiet_for_the_detector_gets_no_reply():
    scenario = Scenario("quiet", (CallerTurn("where is my order", gain_db=-30),))
    record = call(scenario, agent(["where is my order"], ["It shipped."]))

    assert record.error is None
    assert record.turns[0].outcome == "ignored"


def test_a_failed_reply_is_recorded_and_the_call_carries_on():
    class FailsOnce(FakeLLM):
        def stream(self, messages):
            if not self.requests:
                self.requests.append(list(messages))
                raise LLMError("model is down")
            return super().stream(messages)

    scenario = Scenario("failure", (CallerTurn("hello"), CallerTurn("are you there")))
    under_test = Agent(
        FakeSTT(["hello", "are you there"]), FailsOnce(["Yes."]), FakeTTS(ms_per_char=10)
    )
    record = call(scenario, under_test)

    assert [turn.outcome for turn in record.turns] == ["response_failed", "response_finished"]


def test_a_crash_is_reported_instead_of_raised():
    class BrokenSTT:
        def open_stream(self, sample_rate):
            raise STTError("cannot connect")

    scenario = Scenario("crash", (CallerTurn("hello"),))
    record = call(scenario, Agent(BrokenSTT(), FakeLLM([]), FakeTTS()))

    assert record.error == "STTError: cannot connect"
    assert record.turns == []


def test_a_call_that_hangs_times_out():
    scenario = Scenario("slow", (CallerTurn("read me the policy"),))
    record = call(
        scenario,
        agent(["read me the policy"], [LONG_REPLY], reply_ms_per_char=1000),
        timeout_s=0.5,
    )

    assert record.error == "timed out after 0.5 s"
    assert record.turns[0].outcome == "unfinished"


def test_latency_is_collected_by_a_tracer_passed_in():
    tracer = LatencyTracer()
    scenario = Scenario("timed", (CallerTurn("hello"),))
    call(scenario, agent(["hello"], ["Hi."]), tracer=tracer)

    assert tracer.outcomes() == {"response_finished": 1}


@pytest.mark.parametrize(
    "build",
    [
        lambda: Scenario("empty", ()),
        lambda: Scenario("", (CallerTurn("hi"),)),
        lambda: Scenario("early", (CallerTurn("hi", barge_in_after_ms=0),)),
        lambda: CallerTurn("..."),
        lambda: CallerTurn("hi", barge_in_after_ms=-1),
        lambda: CallerTurn("hi", outcome="finished"),
        lambda: CallerTurn("hi", expect="a bare string"),
    ],
)
def test_impossible_scripts_are_rejected(build):
    with pytest.raises(ValueError):
        build()


def test_speed_must_be_positive():
    scenario = Scenario("hi", (CallerTurn("hi"),))
    with pytest.raises(ValueError):
        call(scenario, agent(["hi"], ["Hi."]), speed=0)


def test_a_providers_own_timeout_is_not_reported_as_the_call_timing_out():
    class UnreachableSTT:
        def open_stream(self, sample_rate):
            raise TimeoutError("connect")

    scenario = Scenario("unreachable", (CallerTurn("hello"),))
    record = call(scenario, Agent(UnreachableSTT(), FakeLLM([]), FakeTTS()))

    assert record.error == "TimeoutError: connect"

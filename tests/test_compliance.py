import asyncio
from datetime import datetime, timezone

import pytest

from test_pipeline import Caller, run, until
from voice_agent_lab import ComplianceGate, CompliancePolicy, ConsentGatedSink, FakeLLM, FakeSTT, FakeTTS
from voice_agent_lab.compliance import (
    asks_if_ai,
    classify_consent,
    is_opt_out,
    objects_to_recording,
)
from voice_agent_lab.pipeline import FakeOutput, VoicePipeline


@pytest.mark.parametrize(
    "text, expected",
    [
        ("yes", "yes"),
        ("Yeah, sure.", "yes"),
        ("that's fine, go ahead", "yes"),
        ("no problem", "yes"),
        ("I don't mind", "yes"),
        ("no", "no"),
        ("No, I don't agree.", "no"),
        ("I'd rather not", "no"),
        ("sure, but don't record it", "no"),
        ("why do you need to?", "unclear"),
        ("okay, why?", "unclear"),
        ("where is my order", "unclear"),
        ("", "unclear"),
    ],
)
def test_consent_answers(text, expected):
    assert classify_consent(text) == expected


def test_opt_out_phrases():
    assert is_opt_out("Please stop calling me.")
    assert is_opt_out("take me off your list")
    assert is_opt_out("Don't call this number again")
    assert not is_opt_out("please call me back tomorrow")
    assert not is_opt_out("I called yesterday")


def test_ai_questions():
    assert asks_if_ai("Wait, are you a robot?")
    assert asks_if_ai("Am I talking to a real person")
    assert not asks_if_ai("where is my order")


def test_recording_objections():
    assert objects_to_recording("please stop recording")
    assert objects_to_recording("I don't want to be recorded")
    assert not objects_to_recording("I don't mind the recording")
    assert not objects_to_recording("where is my order")


def clock():
    ticks = iter(range(1, 100))
    return lambda: datetime(2026, 1, 1, 0, 0, next(ticks), tzinfo=timezone.utc)


def test_defaults_disclose_ai_and_record_nothing():
    gate = ComplianceGate(CompliancePolicy(agent_name="Asha", business_name="Acme"))
    (line,) = gate.opening_lines()
    assert line == "Hello, this is Asha, an automated AI assistant for Acme."
    assert not gate.may_record
    assert gate.hear("where is my order").say == ""


def test_opening_can_only_be_given_once():
    gate = ComplianceGate()
    gate.opening_lines()
    with pytest.raises(RuntimeError):
        gate.opening_lines()


def test_hearing_before_the_opening_is_a_mistake():
    with pytest.raises(RuntimeError):
        ComplianceGate().hear("hello")


def test_notice_mode_records_until_the_caller_objects():
    gate = ComplianceGate(CompliancePolicy(recording="notice"))
    lines = gate.opening_lines()
    assert "may be recorded" in lines[1]
    assert gate.may_record
    assert gate.hear("what are your hours").say == ""
    reply = gate.hear("please stop recording")
    assert "stopped recording" in reply.say and not reply.hang_up
    assert not gate.may_record


def test_explicit_mode_records_nothing_until_yes():
    gate = ComplianceGate(CompliancePolicy(recording="explicit"))
    assert gate.opening_lines()[-1].startswith("Is it all right")
    assert not gate.may_record
    assert gate.hear("yes please").say.startswith("Thank you")
    assert gate.may_record


def test_explicit_mode_no_means_no_recording_and_the_call_goes_on():
    gate = ComplianceGate(CompliancePolicy(recording="explicit"))
    gate.opening_lines()
    reply = gate.hear("no thanks")
    assert "will not record" in reply.say and not reply.hang_up
    assert not gate.may_record and not gate.ended


def test_unclear_answers_are_asked_again_then_count_as_no():
    gate = ComplianceGate(CompliancePolicy(recording="explicit", max_consent_attempts=2))
    gate.opening_lines()
    assert "did not catch" in gate.hear("um where is my order").say
    assert "will not record" in gate.hear("hmm what").say
    assert not gate.may_record
    assert [e.kind for e in gate.events][-2:] == ["consent_unclear_treated_as_no", "consent_refused"]


def test_the_call_can_end_when_recording_is_refused():
    gate = ComplianceGate(CompliancePolicy(recording="explicit", end_call_if_recording_refused=True))
    gate.opening_lines()
    reply = gate.hear("no")
    assert reply.hang_up and gate.ended
    assert gate.hear("hello").hang_up


def test_an_ai_question_is_always_answered_honestly_even_if_disclosure_is_off():
    gate = ComplianceGate(CompliancePolicy(disclose_ai=False, business_name="Acme"))
    assert gate.opening_lines() == []
    assert "automated AI assistant for Acme" in gate.hear("are you a human?").say


def test_opting_out_ends_the_call_stops_recording_and_is_flagged():
    gate = ComplianceGate(CompliancePolicy(recording="notice"))
    gate.opening_lines()
    reply = gate.hear("stop calling me")
    assert reply.hang_up and gate.opted_out and gate.ended and not gate.may_record


def test_opt_out_beats_an_open_consent_question():
    gate = ComplianceGate(CompliancePolicy(recording="explicit"))
    gate.opening_lines()
    assert gate.hear("remove my number").hang_up
    assert gate.opted_out


def test_audit_trail_keeps_decisions_and_times_but_not_words():
    gate = ComplianceGate(CompliancePolicy(recording="explicit"), now=clock())
    gate.opening_lines()
    gate.hear("my card is 4111 1111 1111 1111, yes")
    kinds = [e.kind for e in gate.events]
    assert kinds == ["consent_asked", "ai_disclosed", "consent_given"]
    assert all(isinstance(e.at, datetime) for e in gate.events)
    assert "4111" not in repr(gate.events)


class Sink:
    def __init__(self):
        self.turns = []

    def on_turn(self, turn):
        self.turns.append(turn)


def test_sink_drops_turns_unless_recording_is_allowed():
    gate = ComplianceGate(CompliancePolicy(recording="explicit"))
    sink = Sink()
    gated = ConsentGatedSink(gate, sink)
    gate.opening_lines()
    gated.on_turn("before consent")
    gate.hear("yes")
    gated.on_turn("after consent")
    gate.hear("stop recording")
    gated.on_turn("after withdrawal")
    assert sink.turns == ["after consent"]
    assert gated.dropped == 2


def test_policy_is_validated():
    with pytest.raises(ValueError):
        CompliancePolicy(recording="always")
    with pytest.raises(ValueError):
        CompliancePolicy(max_consent_attempts=0)


def events_of(events, kind):
    return [event for event in events if event.kind == kind]


def test_pipeline_speaks_the_gates_answer_and_skips_the_model():
    async def scenario():
        gate = ComplianceGate(CompliancePolicy(business_name="Acme"))
        gate.opening_lines()
        llm = FakeLLM(["The model should not be asked."])
        output, events = FakeOutput(), []
        pipeline = VoicePipeline(
            FakeSTT(["are you a robot", "where is it"]),
            llm,
            FakeTTS(ms_per_char=1),
            output,
            screen=lambda text: gate.hear(text).say or None,
            on_event=events.append,
        )
        caller = Caller()
        task = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: len(events_of(events, "response_finished")) == 1)
        await caller.say()
        await until(lambda: len(events_of(events, "response_finished")) == 2)
        caller.hang_up()
        await task
        return pipeline.history

    history = run(scenario())
    assert history[0].content == "are you a robot"
    assert "automated AI assistant for Acme" in history[1].content
    assert history[2].content == "where is it"
    assert history[3].content == "The model should not be asked."

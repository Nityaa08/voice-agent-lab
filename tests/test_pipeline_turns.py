"""``on_turn``: one record per turn, however the turn ends."""

import asyncio

from test_pipeline import Caller, StepOutput, run, until

from voice_agent_lab import FakeLLM, FakeSTT, FakeTTS, LLMError
from voice_agent_lab.pipeline import FakeOutput, VoicePipeline


def build(llm, utterances, output, on_turn):
    return VoicePipeline(FakeSTT(utterances), llm, FakeTTS(ms_per_char=10), output, on_turn=on_turn)


async def call(pipeline, script):
    caller = Caller()
    task = asyncio.create_task(pipeline.run(caller.frames()))
    await script(caller)
    caller.hang_up()
    await task


def test_a_finished_turn_is_reported_once_with_text_and_timings():
    async def scenario():
        turns = []
        pipeline = build(FakeLLM(["It shipped. It arrives Friday."]), ["where is it"], FakeOutput(), turns.append)
        await call(pipeline, lambda caller: caller.say())
        return turns

    (turn,) = run(scenario())
    assert turn.turn_id == 1
    assert turn.outcome == "response_finished"
    assert turn.user_text == "where is it"
    assert turn.agent_text == "It shipped. It arrives Friday."
    assert turn.total_ms is not None
    assert "endpoint" in turn.stages_ms


def test_an_interrupted_turn_reports_only_the_sentences_heard_in_full():
    async def scenario():
        turns, output = [], StepOutput()
        pipeline = build(FakeLLM(["One. Two.", "Sure."]), ["hello", "stop"], output, turns.append)

        async def script(caller):
            await caller.say()
            await until(lambda: output.started)
            output.allow(1)  # the whole first sentence
            await until(lambda: len(output.started) == 2)
            await caller.speak(600)  # cuts in during the second
            output.allow(100)
            await caller.pause()

        await call(pipeline, script)
        return turns

    first, second = run(scenario())
    assert (first.outcome, first.agent_text) == ("interrupted", "One.")
    assert (second.turn_id, second.outcome) == (2, "response_finished")


def test_a_turn_with_no_words_is_still_reported():
    async def scenario():
        turns = []
        pipeline = build(FakeLLM([]), [], FakeOutput(), turns.append)
        await call(pipeline, lambda caller: caller.say())
        return turns

    (turn,) = run(scenario())
    assert (turn.outcome, turn.user_text, turn.agent_text, turn.total_ms) == ("no_words", "", "", None)


def test_a_failed_reply_is_reported():
    class DeadLLM:
        def stream(self, messages):
            raise LLMError("down")

    async def scenario():
        turns = []
        pipeline = build(DeadLLM(), ["hi"], FakeOutput(), turns.append)
        await call(pipeline, lambda caller: caller.say())
        return turns

    (turn,) = run(scenario())
    assert (turn.outcome, turn.user_text, turn.agent_text) == ("response_failed", "hi", "")


def test_hanging_up_during_a_reply_reports_the_turn_as_abandoned():
    async def scenario():
        turns, output = [], StepOutput()
        pipeline = build(FakeLLM(["One. Two."]), ["hello"], output, turns.append)
        caller = Caller()
        task = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        task.cancel()
        await asyncio.wait([task])
        return turns

    (turn,) = run(scenario())
    assert (turn.outcome, turn.user_text, turn.agent_text) == ("abandoned", "hello", "")


def test_a_broken_turn_listener_does_not_end_the_call(caplog):
    async def scenario():
        def broken(turn):
            raise RuntimeError("caller said 4111 1111 1111 1111")

        output = FakeOutput()
        pipeline = build(FakeLLM(["Hello."]), ["hi"], output, broken)
        await call(pipeline, lambda caller: caller.say())
        return output

    assert run(scenario()).played
    assert "RuntimeError" in caplog.text
    assert "4111" not in caplog.text  # error text can carry what the caller said


def test_a_turn_is_reported_even_if_hanging_up_raises():
    class DroppedOutput(StepOutput):
        async def play(self, samples):
            self.started.append(samples)
            raise ConnectionError("gone")

    async def scenario():
        turns, output = [], DroppedOutput()
        pipeline = build(FakeLLM(["Hello."]), ["hi"], output, turns.append)
        caller = Caller()
        task = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        task.cancel()
        await asyncio.wait([task])
        return turns

    assert [t.outcome for t in run(scenario())] == ["abandoned"]

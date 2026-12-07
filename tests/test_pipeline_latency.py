"""The pipeline's timing marks, using providers that move a hand-set clock."""

import asyncio

import pytest

from voice_agent_lab import (
    FakeLLM,
    FakeOutput,
    FakeSTT,
    FakeTTS,
    LLMError,
    PipelineConfig,
    VADConfig,
    VoicePipeline,
)
from voice_agent_lab.latency import LatencyTracer

SPEECH = [10_000] * 320  # 20 ms at 16 kHz
SILENCE = [0] * 320


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class TimedSTT(FakeSTT):
    """``finalize`` takes 50 ms on the hand-set clock."""

    def __init__(self, clock, utterances):
        super().__init__(utterances)
        self.clock = clock

    def open_stream(self, sample_rate):
        stream = super().open_stream(sample_rate)
        finalize = stream.finalize

        def slow_finalize():
            result = finalize()
            if result:
                self.clock.now += 0.05
            return result

        stream.finalize = slow_finalize
        return stream


class TimedLLM:
    """First delta after 400 ms; the next, which ends sentence one, 100 ms later."""

    def __init__(self, clock):
        self.clock = clock

    def stream(self, messages):
        self.clock.now += 0.4
        yield "Hello."
        self.clock.now += 0.1
        yield " Bye."


class TimedTTS(FakeTTS):
    """The first request takes 200 ms to produce audio."""

    def __init__(self, clock):
        super().__init__(ms_per_char=10)
        self.clock = clock

    def synthesize(self, text, sample_rate):
        if not self.requests:
            self.clock.now += 0.2
        return super().synthesize(text, sample_rate)


async def frames():
    """One caller turn: 600 ms of sound, then 400 ms of silence."""
    for frame in [SPEECH] * 30 + [SILENCE] * 20:
        yield frame


def call(pipeline, audio):
    asyncio.run(asyncio.wait_for(pipeline.run(audio), 5))


def test_each_stage_of_a_turn_is_timed():
    clock = Clock()
    tracer = LatencyTracer(clock)
    pipeline = VoicePipeline(
        TimedSTT(clock, ["hi"]), TimedLLM(clock), TimedTTS(clock), FakeOutput(), tracer=tracer
    )
    call(pipeline, frames())

    [trace] = tracer.turns
    assert trace.turn_id == 1
    assert trace.outcome == "response_finished"
    assert trace.stages_ms() == pytest.approx(
        {
            "endpoint": 300,  # the VAD's silence window
            "stt": 50,
            "llm_first_token": 400,
            "llm_first_sentence": 100,
            "tts_first_audio": 200,
            "playout": 0,
        }
    )
    assert trace.total_ms == pytest.approx(1050)
    assert pipeline.latency is tracer


def test_the_endpoint_stage_follows_the_vad_setting():
    pipeline = VoicePipeline(
        FakeSTT(["hi"]),
        FakeLLM(["Hello."]),
        FakeTTS(ms_per_char=10),
        FakeOutput(),
        PipelineConfig(vad=VADConfig(min_silence_ms=200)),
    )
    call(pipeline, frames())

    [trace] = pipeline.latency.turns
    assert trace.stages_ms()["endpoint"] == pytest.approx(200)


def test_a_failed_reply_is_counted_but_not_timed_as_an_answer():
    class DeadLLM:
        def stream(self, messages):
            raise LLMError("down")

    pipeline = VoicePipeline(FakeSTT(["hi"]), DeadLLM(), FakeTTS(), FakeOutput())
    call(pipeline, frames())

    assert pipeline.latency.outcomes() == {"response_failed": 1}
    assert pipeline.latency.summary() == {}


def test_a_turn_with_no_words_is_counted():
    pipeline = VoicePipeline(FakeSTT([]), FakeLLM([]), FakeTTS(), FakeOutput())
    call(pipeline, frames())

    assert pipeline.latency.outcomes() == {"no_words": 1}


def test_one_tracer_can_collect_several_calls():
    tracer = LatencyTracer()
    for _ in range(2):
        pipeline = VoicePipeline(
            FakeSTT(["hi"]), FakeLLM(["Hello."]), FakeTTS(ms_per_char=10), FakeOutput(),
            tracer=tracer,
        )
        call(pipeline, frames())

    assert [trace.turn_id for trace in tracer.turns] == [1, 1]
    assert tracer.summary()["total"].count == 2


def test_time_spent_in_the_event_listener_is_not_counted_as_playout():
    clock = Clock()

    def slow_listener(event):
        clock.now += 1

    pipeline = VoicePipeline(
        FakeSTT(["hi"]), FakeLLM(["Hello."]), FakeTTS(ms_per_char=10), FakeOutput(),
        on_event=slow_listener, tracer=LatencyTracer(clock),
    )
    call(pipeline, frames())

    assert pipeline.latency.turns[0].stages_ms()["playout"] < 500

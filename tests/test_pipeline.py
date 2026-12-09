import asyncio
import threading
import time

import pytest

from voice_agent_lab import FakeLLM, FakeSTT, FakeTTS, LLMError, Message, Transcript
from voice_agent_lab.pipeline import FakeOutput, PipelineConfig, VoicePipeline
from voice_agent_lab.turn import TurnState

SPEECH = [10_000] * 320  # 20 ms at 16 kHz, well above the VAD threshold
SILENCE = [0] * 320


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


async def until(condition):
    while not condition():
        await asyncio.sleep(0.001)


class Caller:
    """Audio fed to the pipeline on demand."""

    def __init__(self):
        self._queue = asyncio.Queue()

    async def frames(self):
        while (frame := await self._queue.get()) is not None:
            yield frame
            self._queue.task_done()

    async def _send(self, frame, count):
        for _ in range(count):
            self._queue.put_nowait(frame)
        await self._queue.join()  # return once the pipeline has dealt with them

    async def speak(self, ms):
        await self._send(SPEECH, ms // 20)

    async def pause(self, ms=400):
        await self._send(SILENCE, ms // 20)

    async def say(self, ms=600):
        await self.speak(ms)
        await self.pause()

    def hang_up(self):
        self._queue.put_nowait(None)


class StepOutput:
    """Playback that advances only when the test allows it."""

    def __init__(self):
        self.started = []  # chunks handed over
        self.played = []  # chunks that finished playing
        self.cleared = 0
        self._permits = asyncio.Semaphore(0)

    async def play(self, samples):
        self.started.append(samples)
        await self._permits.acquire()
        self.played.append(samples)

    async def drain(self):
        pass  # each chunk is heard by the time play() returns

    def clear(self):
        self.cleared += 1

    def allow(self, chunks):
        for _ in range(chunks):
            self._permits.release()


def build(replies, utterances, output, **config):
    llm = FakeLLM(replies)
    events = []
    pipeline = VoicePipeline(
        FakeSTT(utterances),
        llm,
        FakeTTS(ms_per_char=10),  # "Hello there." is 120 ms: two chunks
        output,
        PipelineConfig(**config),
        on_event=events.append,
    )
    return pipeline, llm, events


def kinds(events):
    return [(event.kind, event.turn_id) for event in events]


def test_a_turn_goes_from_caller_audio_to_played_reply_and_history():
    async def main():
        output = FakeOutput()
        pipeline, llm, events = build(
            ["It shipped today. Expect it Monday."],
            ["where is my order"],
            output,
            system_prompt="Be brief.",
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        caller.hang_up()
        await call  # the reply in progress is finished when the audio ends
        return pipeline, llm, events, output

    pipeline, llm, events, output = run(main())
    assert llm.requests == [[Message("system", "Be brief."), Message("user", "where is my order")]]
    assert pipeline.history == [
        Message("user", "where is my order"),
        Message("assistant", "It shipped today. Expect it Monday."),
    ]
    # FakeTTS: 10 ms per character at 16 kHz, for 17 and 17 characters
    assert sum(len(chunk) for chunk in output.played) == 2 * 17 * 160
    assert kinds(events) == [("response_started", 1), ("speaking", 1), ("response_finished", 1)]
    assert pipeline.state is TurnState.LISTENING


def test_the_next_turn_sends_the_conversation_so_far():
    async def main():
        pipeline, llm, events = build(["Hello.", "Bye."], ["hi", "goodbye"], FakeOutput())
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: ("response_finished", 1) in kinds(events))
        await caller.say()
        caller.hang_up()
        await call
        return llm

    llm = run(main())
    assert llm.requests[1] == [
        Message("user", "hi"),
        Message("assistant", "Hello."),
        Message("user", "goodbye"),
    ]


def test_barge_in_stops_playback_and_history_keeps_only_sentences_heard_in_full():
    async def main():
        output = StepOutput()
        pipeline, llm, events = build(
            ["Hello there. Your order shipped. It arrives Monday."], ["order", "stop that"], output
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        output.allow(3)  # both chunks of sentence one, one of sentence two
        await until(lambda: len(output.started) == 4)
        await caller.speak(500)
        after = (output.cleared, pipeline.state, len(output.played))
        output.allow(10)  # nothing may still be waiting to play
        await asyncio.sleep(0.05)
        final_count = len(output.played)
        history = list(pipeline.history)
        call.cancel()
        return after, final_count, history, events

    after, final_count, history, events = run(main())
    assert after == (1, TurnState.LISTENING, 3)
    assert final_count == 3
    assert history == [Message("user", "order"), Message("assistant", "Hello there.")]
    assert ("interrupted", 1) in kinds(events)
    assert ("response_finished", 1) not in kinds(events)


def test_interrupted_reply_closes_the_model_stream():
    closed = threading.Event()

    class EndlessLLM:
        def stream(self, messages):
            try:
                while True:
                    yield "More words. "
            finally:
                closed.set()

    async def main():
        output = StepOutput()
        pipeline = VoicePipeline(
            FakeSTT(["talk"]), EndlessLLM(), FakeTTS(ms_per_char=10), output
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        await caller.speak(500)
        assert await asyncio.to_thread(closed.wait, 2)
        call.cancel()

    run(main())


def test_synthesis_runs_only_a_few_chunks_ahead_of_playback():
    class CountingTTS:
        produced = 0

        def synthesize(self, text, sample_rate):
            for _ in range(100):
                CountingTTS.produced += 1
                yield [0] * 160

    async def main():
        output = StepOutput()
        pipeline = VoicePipeline(
            FakeSTT(["hi"]), FakeLLM(["Hello."]), CountingTTS(), output,
            PipelineConfig(queue_chunks=5),
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        await asyncio.sleep(0.1)
        produced = CountingTTS.produced
        call.cancel()
        return produced

    assert run(main()) == 6  # one being played, five waiting


def test_a_short_sound_while_speaking_is_ignored_and_its_words_dropped():
    async def main():
        output = StepOutput()
        pipeline, llm, events = build(
            ["Hello there.", "Sure."], ["first question", "mm hm", "second question"], output
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        await caller.say(ms=200)
        cleared = output.cleared
        output.allow(20)
        await until(lambda: ("response_finished", 1) in kinds(events))
        await caller.say()
        caller.hang_up()
        await call
        return cleared, llm

    cleared, llm = run(main())
    assert cleared == 0
    assert llm.requests[1][-1] == Message("user", "second question")


def test_caller_resuming_before_any_audio_cancels_and_asks_once_with_all_the_words():
    release = threading.Event()

    class SlowFirstLLM(FakeLLM):
        def stream(self, messages):
            first = not self.requests
            deltas = super().stream(messages)
            return self._wait(deltas) if first else deltas

        def _wait(self, deltas):
            release.wait(5)
            yield from deltas

    async def main():
        output = FakeOutput()
        events = []
        llm = SlowFirstLLM(["Too early.", "Got it."])
        pipeline = VoicePipeline(
            FakeSTT(["my number is", "four two"]), llm, FakeTTS(ms_per_char=10), output,
            on_event=events.append,
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: llm.requests)
        await caller.say()
        release.set()
        caller.hang_up()
        await call
        return llm, events, pipeline

    llm, events, pipeline = run(main())
    assert llm.requests[1] == [Message("user", "my number is four two")]
    assert pipeline.history == [
        Message("user", "my number is four two"),
        Message("assistant", "Got it."),
    ]
    assert ("cancelled", 1) in kinds(events)
    assert ("speaking", 1) not in kinds(events)
    assert [turn.outcome for turn in pipeline.latency.turns] == ["cancelled", "response_finished"]


def test_no_model_request_when_nothing_was_transcribed():
    async def main():
        pipeline, llm, events = build(["Unused."], [], FakeOutput())
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        state = pipeline.state
        caller.hang_up()
        await call
        return state, llm, events

    state, llm, events = run(main())
    assert state is TurnState.LISTENING
    assert llm.requests == []
    assert kinds(events) == [("no_words", 1)]


def test_a_failed_reply_is_reported_and_the_call_carries_on():
    async def main():
        class FailOnce(FakeLLM):
            def stream(self, messages):
                if not self.requests:
                    self.requests.append(list(messages))
                    raise LLMError("server down")
                return super().stream(messages)

        events = []
        llm = FailOnce(["Back again."])
        pipeline = VoicePipeline(
            FakeSTT(["hello", "still there"]), llm, FakeTTS(ms_per_char=10), FakeOutput(),
            on_event=events.append,
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: any(e.kind == "response_failed" for e in events))
        await caller.say()
        caller.hang_up()
        await call
        return llm, events

    llm, events = run(main())
    assert [e.detail for e in events if e.kind == "response_failed"] == ["server down"]
    # nothing was heard, so the first words are still waiting to be answered
    assert llm.requests[1] == [Message("user", "hello still there")]


def test_an_unexpected_error_in_a_reply_ends_the_call_loudly():
    class BrokenTTS:
        def synthesize(self, text, sample_rate):
            raise KeyError("bug")

    async def main():
        pipeline = VoicePipeline(FakeSTT(["hi"]), FakeLLM(["Hello."]), BrokenTTS(), FakeOutput())
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        caller.hang_up()
        await call

    with pytest.raises(KeyError):
        run(main())


class SlowSTT:
    """Records whether the stream was closed while ``finalize`` was still running."""

    def __init__(self):
        self.log = []

    def open_stream(self, sample_rate):
        return self

    def send_audio(self, samples):
        return []

    def finalize(self):
        self.log.append("finalize starts")
        time.sleep(0.15)
        self.log.append("finalize ends")
        return []

    def close(self):
        self.log.append("close")
        return []


def test_finalize_does_not_block_the_event_loop_and_hang_up_waits_for_it_before_closing():
    async def main():
        stt = SlowSTT()
        pipeline = VoicePipeline(stt, FakeLLM([]), FakeTTS(), FakeOutput())
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        speaking = asyncio.create_task(caller.say())
        await until(lambda: stt.log)
        during = list(stt.log)  # the loop is free while finalize is still running
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        speaking.cancel()
        return during, stt.log

    during, log = run(main())
    assert during == ["finalize starts"]
    assert log == ["finalize starts", "finalize ends", "close"]


def test_a_pipeline_serves_one_call():
    async def no_audio():
        return
        yield

    async def main():
        pipeline = VoicePipeline(FakeSTT([]), FakeLLM([]), FakeTTS(), FakeOutput())
        await pipeline.run(no_audio())
        await pipeline.run(no_audio())

    with pytest.raises(RuntimeError):
        run(main())


def test_fake_output_can_take_as_long_as_real_audio():
    async def main():
        output = FakeOutput(sample_rate=16_000, speed=1.0)
        start = time.perf_counter()
        await output.play([0] * 1600)  # 100 ms
        return time.perf_counter() - start

    assert run(main()) >= 0.09


@pytest.mark.parametrize("options", [{"queue_chunks": 0}, {"output_sample_rate": 0}])
def test_settings_must_be_positive(options):
    with pytest.raises(ValueError):
        PipelineConfig(**options)


def test_the_stt_stream_is_closed_even_when_a_reply_crashes():
    closed = []

    class ClosingSTT(SlowSTT):
        def send_audio(self, samples):
            return [Transcript("hi", is_final=False)]

        def finalize(self):
            return []

        def close(self):
            closed.append(True)
            return []

    class BrokenTTS:
        def synthesize(self, text, sample_rate):
            raise KeyError("bug")

    async def main():
        pipeline = VoicePipeline(ClosingSTT(), FakeLLM(["Hello."]), BrokenTTS(), FakeOutput())
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        caller.hang_up()
        await call

    with pytest.raises(KeyError):
        run(main())
    assert closed == [True]


def test_hanging_up_during_a_reply_drops_the_audio_not_yet_heard():
    async def main():
        output = StepOutput()
        pipeline, llm, events = build(["Hello there."], ["hi"], output)
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return output.cleared

    assert run(main()) == 1


def test_a_reply_that_fails_part_way_keeps_the_sentences_already_heard():
    class DiesAfterOneSentence:
        def stream(self, messages):
            yield "All good. "
            yield "And"
            raise LLMError("dropped")

    async def main():
        events = []
        pipeline = VoicePipeline(
            FakeSTT(["status"]), DiesAfterOneSentence(), FakeTTS(ms_per_char=10), FakeOutput(),
            on_event=events.append,
        )
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        caller.hang_up()
        await call
        return pipeline, events

    pipeline, events = run(main())
    assert pipeline.history == [Message("user", "status"), Message("assistant", "All good.")]
    assert events[-1].kind == "response_failed"


def test_an_interrupted_turn_keeps_its_outcome_and_its_timing():
    async def main():
        output = StepOutput()
        pipeline, llm, events = build(["Hello there."], ["hi", "stop"], output)
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.started)
        await caller.speak(500)
        outcome = pipeline.latency.turns[0].outcome
        total = pipeline.latency.turns[0].total_ms
        call.cancel()
        return outcome, total

    outcome, total = run(main())
    assert outcome == "interrupted"
    assert total is not None  # audio did start, so the wait for it still counts


def test_response_started_carries_the_words_being_answered():
    async def main():
        pipeline, llm, events = build(["Hello."], ["hi there"], FakeOutput())
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        caller.hang_up()
        await call
        return events

    events = run(main())
    assert [e.detail for e in events if e.kind == "response_started"] == ["hi there"]


class DrainOutput(StepOutput):
    """Playback where handing audio over and it being heard are separate."""

    def __init__(self):
        super().__init__()
        self.draining = 0
        self._heard = asyncio.Event()

    async def play(self, samples):
        self.played.append(samples)  # accepted at once, as into a buffer

    async def drain(self):
        self.draining += 1
        await self._heard.wait()

    def hear_it(self):
        self._heard.set()


def test_a_sentence_still_in_the_buffer_is_not_recorded_as_heard():
    async def main():
        output = DrainOutput()
        pipeline, _, events = build(["Hello there."], ["hi", "stop that"], output)
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.draining)
        before = (pipeline.state, list(pipeline.history), kinds(events))
        await caller.speak(500)  # cuts in while the audio is still playing
        history = list(pipeline.history)
        call.cancel()
        return before, history, output.cleared, kinds(events)

    (state, early, early_kinds), history, cleared, seen = run(main())
    assert state == TurnState.SPEAKING
    assert early == [Message("user", "hi")]
    assert ("response_finished", 1) not in early_kinds
    assert history == [Message("user", "hi")]
    assert cleared == 1
    assert ("interrupted", 1) in seen


def test_the_reply_finishes_once_the_audio_has_been_heard():
    async def main():
        output = DrainOutput()
        pipeline, _, events = build(["Hello there."], ["hi"], output)
        caller = Caller()
        call = asyncio.create_task(pipeline.run(caller.frames()))
        await caller.say()
        await until(lambda: output.draining)
        output.hear_it()
        caller.hang_up()
        await call
        return pipeline.history, kinds(events)

    history, seen = run(main())
    assert history == [Message("user", "hi"), Message("assistant", "Hello there.")]
    assert ("response_finished", 1) in seen

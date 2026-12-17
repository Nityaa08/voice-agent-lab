import asyncio
import logging

import pytest

from voice_agent_lab import (
    FakeLLM,
    FakeOutput,
    FakeSTT,
    FakeTTS,
    STTError,
    Transcript,
    TTSError,
    UtteranceBuffer,
    VoicePipeline,
)
from voice_agent_lab.breaker import CircuitBreaker
from voice_agent_lab.fallback import Backend, FallbackSTT, FallbackTTS

RATE = 16_000
FRAME = [1000] * 320  # 20 ms


class ScriptedTTS:
    """Yields ``good`` chunks, then raises ``error`` if there is one."""

    def __init__(self, good=2, error=None):
        self.good, self.error = good, error
        self.calls = 0
        self.closed = 0

    def synthesize(self, text, sample_rate):
        self.calls += 1
        return self._run()

    def _run(self):
        try:
            for _ in range(self.good):
                yield [1, 2]
            if self.error:
                raise self.error
        finally:
            self.closed += 1


def broken():
    return ScriptedTTS(good=0, error=TTSError("down"))


def one_strike():
    return CircuitBreaker(failure_threshold=1)


def test_tts_uses_the_first_provider_while_it_works():
    first, second = ScriptedTTS(), ScriptedTTS()
    tts = FallbackTTS([Backend("a", first), Backend("b", second)])
    assert list(tts.synthesize("hi", RATE)) == [[1, 2], [1, 2]]
    assert (first.calls, second.calls) == (1, 0)


def test_tts_moves_on_when_a_provider_fails_before_any_audio():
    second = ScriptedTTS(good=1)
    tts = FallbackTTS([Backend("a", broken()), Backend("b", second)])
    assert list(tts.synthesize("hi", RATE)) == [[1, 2]]


def test_tts_does_not_switch_once_audio_has_started():
    first = ScriptedTTS(good=1, error=TTSError("cut off"))
    second = ScriptedTTS()
    backend = Backend("a", first, one_strike())
    audio = FallbackTTS([backend, Backend("b", second)]).synthesize("hi", RATE)
    assert next(audio) == [1, 2]
    with pytest.raises(TTSError, match="cut off"):
        next(audio)
    assert second.calls == 0
    assert backend.breaker.state == "open"


def test_tts_stops_asking_a_provider_whose_circuit_is_open():
    first = broken()
    tts = FallbackTTS([Backend("a", first, one_strike()), Backend("b", ScriptedTTS())])
    for _ in range(3):
        list(tts.synthesize("hi", RATE))
    assert first.calls == 1


def test_tts_says_why_when_nothing_is_left():
    tts = FallbackTTS([Backend("a", broken(), one_strike()), Backend("b", broken())])
    with pytest.raises(TTSError, match="a: down; b: down"):
        list(tts.synthesize("hi", RATE))
    with pytest.raises(TTSError, match="a: circuit open; b: down"):
        list(tts.synthesize("hi", RATE))


def test_tts_interruption_closes_the_provider_and_counts_as_working():
    first = ScriptedTTS(good=5)
    breaker = CircuitBreaker(failure_threshold=2)
    breaker.acquire().failure()
    audio = FallbackTTS([Backend("a", first, breaker)]).synthesize("hi", RATE)
    next(audio)
    audio.close()
    assert first.closed == 1
    breaker.acquire().failure()
    assert breaker.state == "closed"  # the earlier failure was cleared


def test_tts_a_caller_mistake_is_not_blamed_on_the_provider():
    class Picky:
        def synthesize(self, text, sample_rate):
            raise ValueError("unsupported rate")

    backend = Backend("a", Picky(), one_strike())
    second = ScriptedTTS()
    with pytest.raises(ValueError):
        list(FallbackTTS([backend, Backend("b", second)]).synthesize("hi", RATE))
    assert backend.breaker.state == "closed"
    assert second.calls == 0


def test_needs_at_least_one_backend():
    with pytest.raises(ValueError):
        FallbackTTS([])
    with pytest.raises(ValueError):
        FallbackSTT([])


def test_failures_are_logged_without_the_provider_message(caplog):
    first = ScriptedTTS(good=0, error=TTSError("secret detail"))
    with caplog.at_level(logging.WARNING):
        list(FallbackTTS([Backend("a", first), Backend("b", ScriptedTTS())]).synthesize("x", RATE))
    assert "a failed" in caplog.text
    assert "secret detail" not in caplog.text


class CountingSTT:
    """Hears one word per frame: ``w1 w2 ...``. Can be told to fail."""

    def __init__(self, fail_on=None, at_frame=1, final_every=0):
        self.fail_on = fail_on  # "open", "send" or "finalize"
        self.at_frame = at_frame
        self.final_every = final_every
        self.streams = []

    def open_stream(self, sample_rate):
        if self.fail_on == "open":
            raise STTError("cannot connect")
        self.streams.append(CountingStream(self))
        return self.streams[-1]


class CountingStream:
    def __init__(self, provider):
        self.provider = provider
        self.frames = 0
        self.pending = []
        self.closed = False

    def send_audio(self, samples):
        self.frames += 1
        p = self.provider
        if p.fail_on == "send" and self.frames >= p.at_frame:
            raise STTError("dropped")
        self.pending.append(f"w{samples[0]}")
        if p.final_every and len(self.pending) == p.final_every:
            text, self.pending = " ".join(self.pending), []
            return [Transcript(text, is_final=True)]
        return []

    def finalize(self):
        if self.provider.fail_on == "finalize":
            raise STTError("dropped")
        text, self.pending = " ".join(self.pending), []
        return [Transcript(text, is_final=True)] if text else []

    def close(self):
        self.closed = True
        return []


def hear(stream, words, numbers):
    for n in numbers:
        for result in stream.send_audio([n] * 320):
            words.add(result)


def finish(stream, words):
    for result in stream.finalize():
        words.add(result)


@pytest.mark.parametrize("fail_on, at_frame", [("send", 1), ("send", 3), ("finalize", 1)])
def test_stt_backup_hears_the_whole_utterance(fail_on, at_frame):
    first, second = CountingSTT(fail_on, at_frame), CountingSTT()
    stream = FallbackSTT([Backend("a", first), Backend("b", second)]).open_stream(RATE)
    words = UtteranceBuffer()
    hear(stream, words, range(1, 6))
    finish(stream, words)
    assert words.text == "w1 w2 w3 w4 w5"
    stream.close()
    assert first.streams[0].closed and second.streams[0].closed


def test_stt_words_already_final_are_not_repeated():
    first, second = CountingSTT("send", at_frame=4, final_every=2), CountingSTT()
    stream = FallbackSTT([Backend("a", first), Backend("b", second)]).open_stream(RATE)
    words = UtteranceBuffer()
    hear(stream, words, range(1, 6))
    assert words.text == "w1 w2"
    finish(stream, words)
    assert words.text == "w1 w2 w3 w4 w5"


def test_stt_only_the_current_utterance_is_replayed():
    first, second = CountingSTT(), CountingSTT()
    stream = FallbackSTT([Backend("a", first), Backend("b", second)]).open_stream(RATE)
    words = UtteranceBuffer()
    hear(stream, words, [1, 2])
    finish(stream, words)
    first.fail_on = "finalize"
    hear(stream, words, [3, 4])
    finish(stream, words)
    assert words.text == "w1 w2 w3 w4"


def test_stt_a_very_long_utterance_keeps_earlier_finals():
    first, second = CountingSTT("finalize", final_every=4), CountingSTT()
    stt = FallbackSTT([Backend("a", first), Backend("b", second)], max_replay_s=0.1, result_lag_s=0)  # 5 frames
    stream, words = stt.open_stream(RATE), UtteranceBuffer()
    hear(stream, words, range(1, 8))
    finish(stream, words)
    assert words.text == "w1 w2 w3 w4 w5 w6 w7"


def test_stt_never_connects_from_send_audio():
    first, second = CountingSTT("send"), CountingSTT()
    stream = FallbackSTT([Backend("a", first), Backend("b", second)]).open_stream(RATE)
    hear(stream, UtteranceBuffer(), range(1, 6))
    assert second.streams == []  # send_audio runs on the event loop: no blocking there
    assert not first.streams[0].closed


def test_stt_skips_a_provider_that_will_not_connect():
    second = CountingSTT()
    stt = FallbackSTT([Backend("a", CountingSTT("open"), one_strike()), Backend("b", second)])
    stt.open_stream(RATE)
    assert len(second.streams) == 1
    assert stt.backends[0].breaker.state == "open"


def test_stt_raises_when_nothing_is_left():
    with pytest.raises(STTError, match="a: cannot connect; b: cannot connect"):
        FallbackSTT(
            [Backend("a", CountingSTT("open")), Backend("b", CountingSTT("open"))]
        ).open_stream(RATE)
    stream = FallbackSTT([Backend("a", CountingSTT("finalize"))]).open_stream(RATE)
    stream.send_audio(FRAME)
    with pytest.raises(STTError, match="a: dropped"):
        stream.finalize()


def test_stt_words_close_the_circuit_and_an_unused_trial_is_returned():
    now = [0.0]
    breaker = CircuitBreaker(1, 30, lambda: now[0])
    breaker.acquire().failure()
    now[0] = 30
    stt = FallbackSTT([Backend("a", CountingSTT(), breaker)])
    stt.open_stream(RATE).close()  # trial ended before anything was heard
    stream = stt.open_stream(RATE)
    stream.send_audio(FRAME)
    assert breaker.state == "half_open"  # connecting alone proves nothing
    stream.finalize()
    assert breaker.state == "closed"


def test_stt_a_closed_stream_refuses_audio():
    stream = FallbackSTT([Backend("a", CountingSTT())]).open_stream(RATE)
    assert stream.close() == []
    assert stream.close() == []
    with pytest.raises(STTError):
        stream.send_audio(FRAME)


def test_a_call_survives_both_primaries_failing():
    stt = FallbackSTT(
        [Backend("a", CountingSTT("send", at_frame=5)), Backend("b", FakeSTT(["where is it"]))]
    )
    tts = FallbackTTS([Backend("a", broken()), Backend("b", FakeTTS())])
    events = []

    async def caller():
        for frame in [[10_000] * 320] * 30 + [[0] * 320] * 30:
            yield frame
            await asyncio.sleep(0.001)

    async def main():
        pipeline = VoicePipeline(
            stt, FakeLLM(["It shipped."]), tts, FakeOutput(), on_event=events.append
        )
        await pipeline.run(caller())
        return pipeline.history

    history = asyncio.run(main())
    assert [m.content for m in history] == ["where is it", "It shipped."]
    assert events[-1].kind == "response_finished"


class SlowSTT(CountingSTT):
    """Answers ``finalize`` too late: the result turns up with the next frame."""

    def __init__(self, late=0, **kwargs):
        super().__init__(**kwargs)
        self.late = late  # how many finalize calls miss their deadline

    def open_stream(self, sample_rate):
        provider = self

        class Stream(CountingStream):
            held = None

            def send_audio(self, samples):
                results = super().send_audio(samples)
                if self.held:
                    results, self.held = [self.held, *results], None
                return results

            def finalize(self):
                results = super().finalize()
                if provider.late and results:
                    provider.late -= 1
                    self.held = results[0]
                    return []
                return results

        self.streams.append(Stream(self))
        return self.streams[-1]


def test_stt_a_silent_backup_does_not_erase_words_already_final():
    first = CountingSTT("finalize", final_every=2)
    stt = FallbackSTT([Backend("a", first), Backend("b", SlowSTT(late=1))])
    stream, words = stt.open_stream(RATE), UtteranceBuffer()
    hear(stream, words, [1, 2])
    finish(stream, words)
    assert words.text == "w1 w2"


def test_stt_a_late_result_keeps_its_audio():
    first = SlowSTT(late=1)
    stream = FallbackSTT([Backend("a", first), Backend("b", CountingSTT())]).open_stream(RATE)
    words = UtteranceBuffer()
    hear(stream, words, [1, 2])
    finish(stream, words)  # nothing in time
    hear(stream, words, [3])  # the late words arrive here
    assert words.text == "w1 w2"
    first.fail_on = "finalize"
    finish(stream, words)
    assert words.text == "w1 w2 w3"


def test_stt_audio_sent_while_a_result_was_on_its_way_is_replayed():
    first, second = CountingSTT("finalize", final_every=4), CountingSTT()
    stt = FallbackSTT(
        [Backend("a", first), Backend("b", second)], max_replay_s=0.1, result_lag_s=0.02
    )
    stream, words = stt.open_stream(RATE), UtteranceBuffer()
    hear(stream, words, range(1, 7))
    finish(stream, words)
    # one frame may or may not be covered by the final: repeated rather than lost
    assert words.text == "w1 w2 w3 w4 w4 w5 w6"


def test_stt_a_provider_skipped_while_open_can_still_be_used_later():
    now = [0.0]
    breaker = CircuitBreaker(1, 30, lambda: now[0])
    breaker.acquire().failure()
    first, second = CountingSTT(), CountingSTT()
    stt = FallbackSTT([Backend("a", first, breaker), Backend("b", second)])
    stream = stt.open_stream(RATE)
    assert first.streams == []
    now[0] = 600
    second.fail_on = "finalize"
    stream.send_audio(FRAME)
    assert stream.finalize()[-1].text == "w1000"
    assert len(first.streams) == 1


@pytest.mark.parametrize("max_replay_s, result_lag_s", [(0, 0), (1, 1), (30, -1)])
def test_stt_rejects_settings_that_make_no_sense(max_replay_s, result_lag_s):
    with pytest.raises(ValueError):
        FallbackSTT([Backend("a", CountingSTT())], max_replay_s, result_lag_s)

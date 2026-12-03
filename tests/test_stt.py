import pytest

from voice_agent_lab import (
    FakeSTT,
    STTError,
    STTProvider,
    Transcript,
    TurnManager,
    UtteranceBuffer,
    VADEvent,
)

RATE = 16_000


def audio(ms: int) -> list[int]:
    return [0] * (RATE * ms // 1000)


def test_buffer_replaces_partials_and_keeps_finals():
    buf = UtteranceBuffer()
    buf.add(Transcript("my numb", is_final=False))
    buf.add(Transcript("my number is", is_final=False))
    assert buf.text == "my number is"
    assert buf.final_text == ""
    buf.add(Transcript("My number is", is_final=True))
    buf.add(Transcript("four eight", is_final=False))
    assert buf.final_text == "My number is"
    assert buf.text == "My number is four eight"


def test_empty_final_discards_the_pending_partial():
    buf = UtteranceBuffer()
    buf.add(Transcript("uh", is_final=False))
    buf.add(Transcript("", is_final=True))
    assert buf.text == ""


def test_clear_empties_the_buffer():
    buf = UtteranceBuffer()
    buf.add(Transcript("hello", is_final=True))
    buf.add(Transcript("there", is_final=False))
    buf.clear()
    assert buf.text == ""


def test_fake_reveals_one_more_word_as_audio_arrives():
    stream = FakeSTT(["check my order"], ms_per_word=200).open_stream(RATE)
    assert stream.send_audio(audio(100)) == []
    assert stream.send_audio(audio(100)) == [Transcript("check", is_final=False)]
    assert stream.send_audio(audio(200)) == [Transcript("check my", is_final=False)]


def test_fake_finalize_returns_the_whole_utterance_and_moves_on():
    stream = FakeSTT(["check my order", "thank you"]).open_stream(RATE)
    stream.send_audio(audio(200))
    assert stream.finalize() == [Transcript("check my order", is_final=True)]
    assert stream.send_audio(audio(200)) == [Transcript("thank", is_final=False)]
    assert stream.close() == [Transcript("thank you", is_final=True)]


def test_fake_has_nothing_to_say_without_audio_or_script():
    stream = FakeSTT(["hello"]).open_stream(RATE)
    assert stream.finalize() == []
    stream.send_audio(audio(200))
    stream.finalize()
    assert stream.send_audio(audio(1000)) == []
    assert stream.close() == []


def test_closed_stream_rejects_audio():
    stream = FakeSTT(["hello"]).open_stream(RATE)
    stream.close()
    assert stream.close() == []
    with pytest.raises(STTError):
        stream.send_audio(audio(20))


def test_fake_satisfies_the_provider_interface():
    assert isinstance(FakeSTT([]), STTProvider)


def test_words_survive_a_cancelled_response():
    """A caller who pauses mid-sentence gets one answer to the whole sentence."""
    stream = FakeSTT(["my number is", "48213"]).open_stream(RATE)
    turns, buf = TurnManager(), UtteranceBuffer()
    start, end = VADEvent("speech_start", 0, 100), VADEvent("speech_end", 600, 900)

    def hear(ms):
        for t in stream.send_audio(audio(ms)):
            buf.add(t)

    def stop_talking():
        for t in stream.finalize():
            buf.add(t)
        return turns.on_frame(end, 0)

    turns.on_frame(start, 100)
    hear(600)
    stop_talking()
    assert turns.on_frame(start, 100)[0].kind == "cancel_response"
    hear(500)
    stop_talking()
    assert buf.text == "my number is 48213"
    assert turns.agent_started_speaking(turns.turn_id)
    buf.clear()  # only once the reply is really playing
    assert buf.text == ""


def test_a_backchannel_does_not_prefix_the_next_utterance():
    stream = FakeSTT(["mm-hm", "cancel it"]).open_stream(RATE)
    turns, buf = TurnManager(), UtteranceBuffer()
    turns.on_frame(VADEvent("speech_end", 500, 800), 0)
    assert turns.agent_started_speaking(1)

    def utterance(ms):
        for t in stream.send_audio(audio(ms)):
            buf.add(t)
        for t in stream.finalize():
            buf.add(t)
        for action in turns.on_frame(VADEvent("speech_end", ms, ms + 300), 0):
            if action.kind == "discard_speech":
                buf.clear()

    utterance(300)
    assert turns.agent_finished_speaking(1)
    utterance(400)
    assert buf.text == "cancel it"

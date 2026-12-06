import pytest

from voice_agent_lab import FakeTTS, TTSError, TTSProvider, speak


def test_fake_streams_audio_in_fixed_chunks_sized_by_the_text():
    tts = FakeTTS(ms_per_char=50, chunk_ms=100)
    chunks = list(tts.synthesize("Hello", 16_000))  # 5 characters = 250 ms
    assert [len(c) for c in chunks] == [1600, 1600, 800]
    assert all(-32768 <= s <= 32767 for c in chunks for s in c)
    assert any(s for s in chunks[0])  # audible, not digital silence
    assert tts.requests == ["Hello"]
    assert isinstance(tts, TTSProvider)


def test_fake_says_nothing_for_blank_text():
    assert list(FakeTTS().synthesize("  ", 8_000)) == []


@pytest.mark.parametrize("options", [{"ms_per_char": 0}, {"chunk_ms": 0}])
def test_fake_settings_must_be_positive(options):
    with pytest.raises(ValueError):
        FakeTTS(**options)


def test_fake_rejects_a_bad_sample_rate():
    with pytest.raises(ValueError):
        FakeTTS().synthesize("hi", 0)


def test_speak_normalises_what_is_synthesised_and_keeps_the_original_text():
    tts = FakeTTS()
    pieces = list(speak(["It is $5.", "Bye."], tts, 8_000))
    assert tts.requests == ["It is five dollars.", "Bye."]
    assert [p.index for p in pieces] == sorted(p.index for p in pieces)
    assert {(p.index, p.text) for p in pieces} == {(0, "It is $5."), (1, "Bye.")}
    assert all(p.samples for p in pieces)


def test_speak_can_skip_normalisation():
    tts = FakeTTS()
    list(speak(["$5"], tts, 8_000, normalize=None))
    assert tts.requests == ["$5"]


def test_speak_gives_audio_before_the_next_sentence_is_requested():
    pulled = []

    def sentences():
        for sentence in ["One.", "Two."]:
            pulled.append(sentence)
            yield sentence

    audio = speak(sentences(), FakeTTS(), 8_000)
    assert next(audio).text == "One."
    assert pulled == ["One."]


class TrackingTTS:
    def __init__(self):
        self.closed = []

    def synthesize(self, text, sample_rate):
        try:
            yield [1, 2]
            yield [3, 4]
        finally:
            self.closed.append(text)


def test_closing_speak_stops_synthesis_and_the_sentence_source():
    closed = []

    def sentences():
        try:
            yield "One."
            yield "Two."
        finally:
            closed.append("source")

    source, tts = sentences(), TrackingTTS()  # kept referenced: only close() ends them
    audio = speak(source, tts, 8_000)
    next(audio)
    audio.close()
    assert tts.closed == ["One."]
    assert closed == ["source"]


def test_a_synthesis_failure_reaches_the_caller_and_closes_the_source():
    closed = []

    def sentences():
        try:
            yield "One."
        finally:
            closed.append(True)

    class Broken:
        def synthesize(self, text, sample_rate):
            raise TTSError("down")

    source = sentences()
    with pytest.raises(TTSError):
        list(speak(source, Broken(), 8_000))
    assert closed == [True]


def test_speak_can_mark_where_each_sentence_ends_before_asking_for_the_next():
    pulled = []

    def sentences():
        for sentence in ["One.", "Two."]:
            pulled.append(sentence)
            yield sentence

    audio = speak(sentences(), FakeTTS(), 8_000, mark_ends=True)
    seen = []
    for piece in audio:
        seen.append((piece.index, piece.end, bool(piece.samples)))
        if piece.end and piece.index == 0:
            assert pulled == ["One."]  # known to be over without waiting for the model

    ends = [entry for entry in seen if entry[1]]
    assert ends == [(0, True, False), (1, True, False)]
    assert seen[-1] == (1, True, False)

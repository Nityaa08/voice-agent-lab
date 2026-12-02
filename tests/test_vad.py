import math
import wave
from array import array

import pytest

from voice_agent_lab.vad import (
    StreamingVAD,
    VADConfig,
    detect_segments,
    main,
    read_wav,
    rms_dbfs,
)

RATE = 16_000


def tone(ms: int, amplitude: int = 8000, freq: float = 440.0) -> list[int]:
    n = RATE * ms // 1000
    return [int(amplitude * math.sin(2 * math.pi * freq * i / RATE)) for i in range(n)]


def silence(ms: int) -> list[int]:
    return [0] * (RATE * ms // 1000)


def frames(samples: list[int], size: int = 320):
    for offset in range(0, len(samples) - size + 1, size):
        yield samples[offset : offset + size]


def test_rms_of_silence_hits_the_floor():
    assert rms_dbfs(silence(20)) == -120.0
    assert rms_dbfs([]) == -120.0


def test_rms_of_full_scale_sine_is_about_minus_three_db():
    assert rms_dbfs(tone(100, amplitude=32767)) == pytest.approx(-3.0, abs=0.1)


def test_silence_only_yields_no_segments():
    assert detect_segments(silence(2000)) == []


def test_single_utterance_has_exact_boundaries():
    audio = silence(500) + tone(1000) + silence(800)
    assert detect_segments(audio) == [(500, 1500)]


def test_short_blip_is_ignored():
    audio = silence(500) + tone(60) + silence(800)
    assert detect_segments(audio) == []


def test_short_pause_does_not_split_speech():
    audio = silence(200) + tone(500) + silence(200) + tone(500) + silence(800)
    assert detect_segments(audio) == [(200, 1400)]


def test_long_pause_splits_speech_into_two_segments():
    audio = silence(200) + tone(500) + silence(500) + tone(500) + silence(800)
    assert detect_segments(audio) == [(200, 700), (1200, 1700)]


def test_speech_end_is_reported_after_the_endpointing_delay():
    cfg = VADConfig(min_silence_ms=300)
    vad = StreamingVAD(cfg)
    events = [e for f in frames(tone(500) + silence(1000)) if (e := vad.process(f))]
    assert [e.kind for e in events] == ["speech_start", "speech_end"]
    assert events[1].time_ms == 500
    assert events[1].delay_ms == cfg.min_silence_ms


def test_flush_closes_speech_that_is_still_open():
    vad = StreamingVAD()
    for f in frames(silence(200) + tone(400)):
        vad.process(f)
    assert vad.speaking
    event = vad.flush()
    assert event is not None and event.kind == "speech_end"
    assert event.time_ms == 600
    assert vad.flush() is None


def test_quiet_audio_below_threshold_is_not_speech():
    audio = silence(200) + tone(1000, amplitude=100) + silence(200)  # about -53 dBFS
    assert detect_segments(audio) == []
    assert detect_segments(audio, VADConfig(threshold_db=-60.0)) == [(200, 1200)]


def test_wrong_frame_size_is_rejected():
    with pytest.raises(ValueError):
        StreamingVAD().process([0] * 100)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"frame_ms": 0},
        {"sample_rate": 8001, "frame_ms": 20},
        {"min_speech_ms": 10},
        {"threshold_db": 3.0},
    ],
)
def test_bad_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        VADConfig(**kwargs)


def write_wav(path, samples: list[int], rate: int = RATE) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(array("h", samples).tobytes())


def test_wav_round_trip_and_cli(tmp_path, capsys):
    path = tmp_path / "call.wav"
    write_wav(path, silence(300) + tone(700) + silence(600))
    samples, rate = read_wav(str(path))
    assert rate == RATE and len(samples) == RATE * 1600 // 1000
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "0.30s ->     1.00s" in out
    assert "1 segment(s)" in out


def test_stereo_wav_is_rejected(tmp_path):
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(b"\x00\x00" * 200)
    with pytest.raises(ValueError):
        read_wav(str(path))


def test_speech_ms_grows_while_voiced_and_ignores_trailing_silence():
    vad = StreamingVAD()
    seen = []
    for f in frames(tone(300) + silence(400)):
        vad.process(f)
        seen.append(vad.speech_ms)
    assert seen[3] == 0  # 80 ms of tone: not yet confirmed as speech
    assert seen[4] == 100  # confirmed, and measured from the real onset
    assert seen[14] == 300
    assert seen[20] == 300  # unconfirmed silence does not count as speech
    assert seen[-1] == 0  # speech_end has fired


def test_speech_ms_is_zero_after_flush():
    vad = StreamingVAD()
    for f in frames(tone(200)):
        vad.process(f)
    vad.flush()
    assert vad.speech_ms == 0

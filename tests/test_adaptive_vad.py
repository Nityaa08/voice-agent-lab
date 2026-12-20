import math
import random

import pytest

from voice_agent_lab import AdaptiveVAD, AdaptiveVADConfig, StreamingVAD, VADConfig, rms_dbfs

RATE = 16_000
SIZE = 320


def tone(ms: int, amplitude: int = 8000) -> list[int]:
    return [int(amplitude * math.sin(2 * math.pi * 440 * i / RATE)) for i in range(RATE * ms // 1000)]


def noise(ms: int, amplitude: int, seed: int = 1) -> list[int]:
    rng = random.Random(seed)
    return [int(rng.uniform(-amplitude, amplitude)) for _ in range(RATE * ms // 1000)]


def mix(a: list[int], b: list[int]) -> list[int]:
    return [x + y for x, y in zip(a, b)]


def run(vad: StreamingVAD, audio: list[int], flush: bool = True):
    events = []
    for offset in range(0, len(audio) - SIZE + 1, SIZE):
        event = vad.process(audio[offset : offset + SIZE])
        if event:
            events.append(event)
    tail = vad.flush() if flush else None
    if tail:
        events.append(tail)
    return events


def noisy_call() -> list[int]:
    # 0.5 s of street noise, 1 s of speech over the noise, 1 s of noise.
    return noise(500, 1000, 1) + mix(tone(1000), noise(1000, 1000, 2)) + noise(1000, 1000, 3)


def test_noise_level_used_in_the_tests_is_above_the_fixed_threshold():
    assert rms_dbfs(noise(1000, 1000)) == pytest.approx(-35.1, abs=0.1)


def test_fixed_threshold_never_ends_speech_in_steady_noise():
    events = run(StreamingVAD(VADConfig(threshold_db=-40.0)), noisy_call())
    assert [(e.kind, e.time_ms) for e in events] == [("speech_start", 0), ("speech_end", 2500)]


def test_adaptive_threshold_finds_the_real_utterance_in_noise():
    events = run(AdaptiveVAD(), noisy_call())
    assert [(e.kind, e.time_ms) for e in events] == [("speech_start", 500), ("speech_end", 1500)]


def test_endpointing_delay_is_unchanged():
    cfg = AdaptiveVADConfig(min_silence_ms=300, min_speech_ms=100)
    start, end = run(AdaptiveVAD(cfg), noisy_call())
    assert start.delay_ms == 100
    assert end.delay_ms == 300


def test_floor_and_threshold_follow_the_noise():
    vad = AdaptiveVAD()
    run(vad, noise(1000, 1000))
    assert vad.calibrated
    assert vad.noise_floor_db == pytest.approx(-35.3, abs=0.5)
    assert vad.threshold_db == pytest.approx(vad.noise_floor_db + 12.0)


def test_quiet_room_threshold_is_clamped_to_the_minimum():
    vad = AdaptiveVAD()
    run(vad, [0] * (RATE * 1))
    assert vad.threshold_db == -60.0


def test_speech_in_a_quiet_room_still_detected():
    audio = [0] * (RATE // 2) + tone(600) + [0] * RATE
    events = run(AdaptiveVAD(), audio)
    assert [(e.kind, e.time_ms) for e in events] == [("speech_start", 500), ("speech_end", 1100)]


def test_floor_is_frozen_while_speech_is_open():
    vad = AdaptiveVAD()
    run(vad, noise(500, 1000))
    before = vad.noise_floor_db
    run(vad, tone(2000), flush=False)
    assert vad.speaking
    assert vad.noise_floor_db == before


def test_floor_drops_quickly_and_rises_slowly():
    cfg = AdaptiveVADConfig()
    vad = AdaptiveVAD(cfg)
    run(vad, noise(500, 1000))
    loud = vad.noise_floor_db
    run(vad, [0] * (RATE // 5))  # 10 quiet frames
    assert vad.noise_floor_db < loud - 20
    vad2 = AdaptiveVAD(cfg)
    run(vad2, noise(500, 1000))
    base = vad2.noise_floor_db
    run(vad2, noise(200, 1500, 4))  # 10 frames a little louder, below the threshold
    assert base < vad2.noise_floor_db < base + 1.5


def test_calibration_window_never_reports_speech():
    vad = AdaptiveVAD(AdaptiveVADConfig(calibration_ms=300))
    assert run(vad, tone(300)) == []
    assert vad.noise_floor_db == pytest.approx(rms_dbfs(tone(300)), abs=0.5)


def test_wrong_frame_size_is_rejected():
    with pytest.raises(ValueError):
        AdaptiveVAD().process([0] * 100)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"margin_db": 0.0},
        {"calibration_ms": 10},
        {"min_threshold_db": -10.0, "max_threshold_db": -20.0},
        {"fall_rate": 0.0},
        {"rise_rate": 1.5},
    ],
)
def test_bad_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        AdaptiveVADConfig(**kwargs)


def test_known_limit_a_large_noise_step_is_taken_for_speech():
    # Noise jumps from about -35 dBFS to about -17 dBFS, 18 dB up and above the 12 dB margin.
    # The floor is frozen while speech is open, so it is not re-learned until the noise stops.
    audio = noise(500, 1000) + noise(3000, 8000, 5)
    vad = AdaptiveVAD()
    events = run(vad, audio, flush=False)
    assert [(e.kind, e.time_ms) for e in events] == [("speech_start", 500)]
    assert vad.speaking


def test_speech_in_the_calibration_window_is_reported_late():
    events = run(AdaptiveVAD(AdaptiveVADConfig(calibration_ms=300)), tone(1000) + [0] * RATE)
    assert [(e.kind, e.time_ms) for e in events] == [("speech_start", 300), ("speech_end", 1000)]

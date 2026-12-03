import math

import pytest

from voice_agent_lab.telephony import (
    FrameChunker,
    StreamingResampler,
    bytes_to_pcm16,
    mulaw_decode,
    mulaw_decode_sample,
    mulaw_encode,
    mulaw_encode_sample,
    pcm16_to_bytes,
    pcm16k_to_phone,
    phone_to_pcm16k,
    resample,
)
from voice_agent_lab.vad import rms_dbfs


def tone(ms: int, rate: int, freq: float, amplitude: int = 8000) -> list[int]:
    n = rate * ms // 1000
    return [int(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)]


def rms(samples: list[int]) -> float:
    return math.sqrt(sum(s * s for s in samples) / len(samples))


# --- mu-law -----------------------------------------------------------------


@pytest.mark.parametrize(
    "sample, byte",
    [(0, 0xFF), (-1, 0x7F), (32767, 0x80), (-32768, 0x00), (1000, 0xCE)],
)
def test_encoder_matches_g711_reference_values(sample, byte):
    assert mulaw_encode_sample(sample) == byte


def test_decode_inverts_encode_within_quantisation_step():
    for sample in range(-32768, 32768, 7):
        decoded = mulaw_decode_sample(mulaw_encode_sample(sample))
        magnitude = min(abs(sample), 32635)
        # step size grows with loudness: at most 1/16 of the segment's span, roughly 3% of value
        assert abs(decoded - math.copysign(magnitude, sample)) <= max(8, magnitude * 0.04)


def test_every_byte_decodes_and_reencodes_to_itself_except_negative_zero():
    for byte in range(256):
        again = mulaw_encode_sample(mulaw_decode_sample(byte))
        assert again == byte or (byte == 0x7F and again == 0xFF)


def test_mulaw_output_is_one_byte_per_sample():
    assert len(mulaw_encode([0] * 160)) == 160
    assert len(mulaw_decode(bytes(160))) == 160


def test_mulaw_keeps_signal_to_noise_ratio_usable_on_speech_level_tone():
    original = tone(100, 8000, 440)
    decoded = mulaw_decode(mulaw_encode(original))
    noise = [a - b for a, b in zip(original, decoded)]
    snr_db = rms_dbfs(original) - rms_dbfs(noise)
    assert snr_db > 30


def test_quiet_signal_keeps_more_relative_precision_than_linear_8_bit_would():
    # companding: a quiet sample of 100 is stored with error under 5, not under 128
    assert abs(mulaw_decode_sample(mulaw_encode_sample(100)) - 100) < 5


# --- PCM bytes --------------------------------------------------------------


def test_pcm16_bytes_round_trip_and_are_little_endian():
    samples = [0, 1, -1, 32767, -32768, 258]
    data = pcm16_to_bytes(samples)
    assert data[:4] == b"\x00\x00\x01\x00"
    assert data[-2:] == b"\x02\x01"
    assert bytes_to_pcm16(data) == samples


def test_odd_byte_count_is_rejected():
    with pytest.raises(ValueError):
        bytes_to_pcm16(b"\x00\x01\x02")


# --- resampling -------------------------------------------------------------


def test_resample_changes_length_by_the_rate_ratio():
    assert len(resample([0] * 16000, 16000, 8000)) == 8000
    assert len(resample([0] * 8000, 8000, 16000)) == 16000


def test_resample_same_rate_is_identity_copy():
    samples = [1, 2, 3]
    out = resample(samples, 8000, 8000)
    assert out == samples and out is not samples


def test_resample_empty_and_bad_rates():
    assert resample([], 16000, 8000) == []
    with pytest.raises(ValueError):
        resample([1], 0, 8000)


def test_downsampling_preserves_an_in_band_tone():
    out = resample(tone(200, 16000, 440), 16000, 8000)
    middle = out[len(out) // 4 : -len(out) // 4]  # skip filter edge effects
    assert rms(middle) == pytest.approx(8000 / math.sqrt(2), rel=0.03)


def test_downsampling_removes_a_tone_above_the_new_nyquist_instead_of_aliasing_it():
    # 6 kHz cannot exist at 8 kHz sampling (limit is 4 kHz). Without a filter it
    # would fold down to 2 kHz at nearly full volume; with the filter it is gone.
    out = resample(tone(200, 16000, 6000), 16000, 8000)
    middle = out[len(out) // 4 : -len(out) // 4]
    assert rms(middle) < 0.02 * (8000 / math.sqrt(2))


def test_upsampling_a_tone_keeps_its_level():
    out = resample(tone(200, 8000, 440), 8000, 16000)
    assert rms(out) == pytest.approx(8000 / math.sqrt(2), rel=0.03)


def test_resample_output_is_clamped_to_16_bit():
    out = resample([32767, -32768] * 200, 8000, 16000)
    assert all(-32768 <= s <= 32767 for s in out)


# --- chunker ----------------------------------------------------------------


def test_chunker_emits_complete_frames_and_keeps_the_remainder():
    chunker = FrameChunker(4)
    assert chunker.push(b"ab") == []
    assert chunker.push(b"cdef") == [b"abcd"]
    assert chunker.pending_bytes == 2
    assert chunker.push(b"ghijkl") == [b"efgh", b"ijkl"]
    assert chunker.pending_bytes == 0


def test_chunker_flush_pads_the_last_partial_frame():
    chunker = FrameChunker(4)
    chunker.push(b"ab")
    assert chunker.flush() == b"ab\x00\x00"
    assert chunker.flush() is None


def test_chunker_validates_arguments():
    with pytest.raises(ValueError):
        FrameChunker(0)
    chunker = FrameChunker(4)
    chunker.push(b"a")
    with pytest.raises(ValueError):
        chunker.flush(pad=b"ab")


def test_chunker_preserves_every_byte_in_order_across_odd_packet_sizes():
    data = bytes(range(256)) * 3
    chunker = FrameChunker(320)
    out = b""
    for i in range(0, len(data), 37):
        out += b"".join(chunker.push(data[i : i + 37]))
    out += chunker.flush(pad=b"\x00") or b""
    assert out[: len(data)] == data


# --- end to end -------------------------------------------------------------


def test_phone_round_trip_keeps_the_voice_band_and_the_duration():
    original = tone(300, 16000, 440)
    wire = pcm16k_to_phone(original)
    assert len(wire) == 2400  # 300 ms at 8000 one-byte samples per second
    back = phone_to_pcm16k(wire)
    assert len(back) == len(original)
    assert rms(back[800:-800]) == pytest.approx(rms(original[800:-800]), rel=0.05)


def test_phone_stream_feeds_the_vad_in_20ms_frames():
    from voice_agent_lab import StreamingVAD

    audio = [0] * 3200 + tone(400, 16000, 440) + [0] * 6400  # 200 ms, 400 ms, 400 ms at 16 kHz
    wire = pcm16k_to_phone(audio)
    chunker = FrameChunker(160)  # 20 ms of 8 kHz mu-law
    vad = StreamingVAD()
    events = []
    for i in range(0, len(wire), 53):  # packets of arbitrary size
        for frame in chunker.push(wire[i : i + 53]):
            event = vad.process(phone_to_pcm16k(frame))
            if event:
                events.append(event)
    assert [e.kind for e in events] == ["speech_start", "speech_end"]
    assert events[0].time_ms == pytest.approx(200, abs=40)
    assert events[1].time_ms == pytest.approx(600, abs=40)


def sine(freq, rate, ms=200, amplitude=8000):
    return [round(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(rate * ms // 1000)]


@pytest.mark.parametrize("src, dst", [(16_000, 8_000), (8_000, 16_000), (44_100, 16_000), (8_000, 8_000)])
@pytest.mark.parametrize("chunk", [1, 7, 160, 1000])
def test_streaming_resampler_matches_resampling_the_whole_signal(src, dst, chunk):
    samples = sine(440, src, ms=60)
    resampler = StreamingResampler(src, dst)
    out = []
    for offset in range(0, len(samples), chunk):
        out += resampler.push(samples[offset : offset + chunk])
    out += resampler.flush()
    assert out == resample(samples, src, dst)


@pytest.mark.parametrize("src, dst, held", [(16_000, 8_000, 16), (8_000, 16_000, 2)])
def test_streaming_resampler_holds_back_only_what_it_needs(src, dst, held):
    frame = src // 50
    assert len(StreamingResampler(src, dst).push([0] * frame)) == dst // 50 - held


def test_streaming_resampler_keeps_bounded_history():
    resampler = StreamingResampler(16_000, 8_000)
    for _ in range(100):
        resampler.push([0] * 320)
    assert resampler.buffered_samples < 100


def test_streaming_resampler_starts_over_after_flush():
    resampler = StreamingResampler(8_000, 16_000)
    samples = sine(440, 8_000, ms=20)
    first = resampler.push(samples) + resampler.flush()
    assert resampler.push(samples) + resampler.flush() == first
    assert resampler.flush() == []


def test_streaming_resampler_rejects_bad_rates():
    with pytest.raises(ValueError):
        StreamingResampler(0, 8_000)

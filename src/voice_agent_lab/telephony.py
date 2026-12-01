"""Telephony audio: G.711 mu-law companding, sample-rate conversion and frame chunking.

Phone networks carry 8 kHz audio with one byte per sample, compressed with
G.711 mu-law (North America, Japan) or A-law (Europe). Speech models usually
want 16 kHz, 16-bit PCM. This module converts between the two worlds using
only the standard library:

* :func:`mulaw_encode` / :func:`mulaw_decode` - 16-bit PCM <-> 8-bit mu-law.
* :func:`resample` - rate conversion with a low-pass filter when downsampling.
* :class:`FrameChunker` - turns arbitrarily sized network packets into the
  fixed-size frames the VAD expects.
"""

from __future__ import annotations

import math
import sys
from array import array
from typing import Iterable, Sequence

MULAW_BIAS = 0x84  # 132, added before the logarithmic step
MULAW_CLIP = 32635  # largest magnitude that survives the bias without overflow


def mulaw_encode_sample(sample: int) -> int:
    """Compress one 16-bit PCM sample to one mu-law byte (G.711)."""
    sign = 0x80 if sample < 0 else 0
    magnitude = min(abs(sample), MULAW_CLIP) + MULAW_BIAS
    exponent = magnitude.bit_length() - 8  # segment 0..7
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return ~(sign | (exponent << 4) | mantissa) & 0xFF


def mulaw_decode_sample(byte: int) -> int:
    """Expand one mu-law byte to a 16-bit PCM sample (G.711)."""
    byte = ~byte & 0xFF
    exponent = (byte >> 4) & 0x07
    mantissa = byte & 0x0F
    magnitude = (((mantissa << 3) + MULAW_BIAS) << exponent) - MULAW_BIAS
    return -magnitude if byte & 0x80 else magnitude


def mulaw_encode(samples: Sequence[int]) -> bytes:
    return bytes(mulaw_encode_sample(s) for s in samples)


def mulaw_decode(data: bytes) -> list[int]:
    return [mulaw_decode_sample(b) for b in data]


def pcm16_to_bytes(samples: Sequence[int]) -> bytes:
    """Pack samples as little-endian signed 16-bit PCM."""
    pcm = array("h", samples)
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm.tobytes()


def bytes_to_pcm16(data: bytes) -> list[int]:
    """Unpack little-endian signed 16-bit PCM."""
    if len(data) % 2:
        raise ValueError("16-bit PCM needs an even number of bytes")
    pcm = array("h")
    pcm.frombytes(data)
    if sys.byteorder == "big":
        pcm.byteswap()
    return list(pcm)


def _lowpass_taps(cutoff: float, num_taps: int) -> list[float]:
    """Windowed-sinc low-pass FIR. ``cutoff`` is a fraction of the sample rate (< 0.5)."""
    mid = (num_taps - 1) / 2
    taps = []
    for n in range(num_taps):
        x = n - mid
        sinc = 2 * cutoff if x == 0 else math.sin(2 * math.pi * cutoff * x) / (math.pi * x)
        window = 0.54 - 0.46 * math.cos(2 * math.pi * n / (num_taps - 1))  # Hamming
        taps.append(sinc * window)
    total = sum(taps)
    return [t / total for t in taps]


def _fir_filter(samples: Sequence[int], taps: Sequence[float]) -> list[float]:
    """Zero-phase FIR filtering: output is aligned with the input, edges padded with zeros."""
    half = len(taps) // 2
    n = len(samples)
    out = []
    for i in range(n):
        acc = 0.0
        for k, tap in enumerate(taps):
            j = i + k - half
            if 0 <= j < n:
                acc += tap * samples[j]
        out.append(acc)
    return out


def resample(samples: Sequence[int], src_rate: int, dst_rate: int) -> list[int]:
    """Convert ``samples`` from ``src_rate`` to ``dst_rate`` (Hz).

    Downsampling first removes everything above the new Nyquist frequency
    (half of ``dst_rate``); without that, high frequencies would fold back into
    the audible band as aliasing. Output points are then read off by linear
    interpolation. Upsampling needs no filter, it only interpolates.
    """
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("sample rates must be positive")
    if not samples:
        return []
    if src_rate == dst_rate:
        return list(samples)

    source: Sequence[float] = samples
    if dst_rate < src_rate:
        # cutoff at 90% of the new Nyquist leaves a little room for filter roll-off
        taps = _lowpass_taps(cutoff=0.45 * dst_rate / src_rate, num_taps=63)
        source = _fir_filter(samples, taps)

    out_len = len(samples) * dst_rate // src_rate
    step = src_rate / dst_rate
    out: list[int] = []
    last = len(source) - 1
    for i in range(out_len):
        pos = i * step
        lo = min(int(pos), last)
        hi = min(lo + 1, last)
        value = source[lo] + (source[hi] - source[lo]) * (pos - lo)
        out.append(max(-32768, min(32767, round(value))))
    return out


class FrameChunker:
    """Re-slice a byte stream into fixed-size frames.

    Network packets arrive in sizes that have nothing to do with the 20 ms
    frames downstream stages want. ``push`` accepts any amount of data and
    returns every complete frame; the remainder waits for the next push.
    """

    def __init__(self, frame_bytes: int) -> None:
        if frame_bytes <= 0:
            raise ValueError("frame_bytes must be positive")
        self.frame_bytes = frame_bytes
        self._buffer = bytearray()

    @property
    def pending_bytes(self) -> int:
        return len(self._buffer)

    def push(self, data: bytes) -> list[bytes]:
        self._buffer.extend(data)
        frames = []
        while len(self._buffer) >= self.frame_bytes:
            frames.append(bytes(self._buffer[: self.frame_bytes]))
            del self._buffer[: self.frame_bytes]
        return frames

    def flush(self, pad: bytes = b"\x00") -> bytes | None:
        """Return the leftover partial frame padded to full size, or ``None`` if empty."""
        if not self._buffer:
            return None
        if len(pad) != 1:
            raise ValueError("pad must be a single byte")
        frame = bytes(self._buffer) + pad * (self.frame_bytes - len(self._buffer))
        self._buffer.clear()
        return frame


def phone_to_pcm16k(mulaw_bytes: bytes) -> list[int]:
    """8 kHz mu-law from the phone network -> 16 kHz 16-bit PCM for speech models."""
    return resample(mulaw_decode(mulaw_bytes), 8_000, 16_000)


def pcm16k_to_phone(samples: Iterable[int]) -> bytes:
    """16 kHz 16-bit PCM from TTS -> 8 kHz mu-law for the phone network."""
    return mulaw_encode(resample(list(samples), 16_000, 8_000))

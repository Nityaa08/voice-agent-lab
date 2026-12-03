"""Telephony audio: G.711 mu-law companding, sample-rate conversion and frame chunking.

Phone networks carry 8 kHz audio with one byte per sample, compressed with
G.711 mu-law (North America, Japan) or A-law (Europe). Speech models usually
want 16 kHz, 16-bit PCM. This module converts between the two worlds using
only the standard library:

* :func:`mulaw_encode` / :func:`mulaw_decode` - 16-bit PCM <-> 8-bit mu-law.
* :func:`resample` / :class:`StreamingResampler` - rate conversion with a
  low-pass filter when downsampling, for whole clips or live audio.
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


class StreamingResampler:
    """Resample audio that arrives in pieces.

    Resampling each network frame on its own distorts every frame boundary,
    because the filter and the interpolation need neighbouring samples that
    are in the next frame. This class keeps those samples, so the joined output
    of :meth:`push` and :meth:`flush` equals :func:`resample` on the whole
    signal. The price is that a few samples wait for the next push: 2 ms going
    from 16 kHz to 8 kHz, 0.125 ms going from 8 kHz to 16 kHz.

    Use one instance per direction of a call.
    """

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        # cutoff at 90% of the new Nyquist leaves a little room for filter roll-off
        self._taps = (
            _lowpass_taps(cutoff=0.45 * dst_rate / src_rate, num_taps=63)
            if dst_rate < src_rate
            else []
        )
        self._reset()

    def _reset(self) -> None:
        self._history: list[int] = []
        self._dropped = 0  # input samples no longer held
        self._produced = 0  # output samples returned so far

    @property
    def buffered_samples(self) -> int:
        return len(self._history)

    def push(self, samples: Sequence[int]) -> list[int]:
        """Add input and return every output sample that can now be computed."""
        if self.src_rate == self.dst_rate:
            return list(samples)
        self._history.extend(samples)
        return self._emit(final=False)

    def flush(self) -> list[int]:
        """Return the samples still waiting at end of stream and start over."""
        out = self._emit(final=True) if self._history else []
        self._reset()
        return out

    def _filtered(self, index: int) -> float:
        """Input sample ``index`` after the low-pass filter (zeros beyond the edges)."""
        local = index - self._dropped
        if not self._taps:
            return self._history[local]
        first = local - len(self._taps) // 2
        acc = 0.0
        for k, tap in enumerate(self._taps):
            if 0 <= first + k < len(self._history):
                acc += tap * self._history[first + k]
        return acc

    def _emit(self, final: bool) -> list[int]:
        received = self._dropped + len(self._history)
        half = len(self._taps) // 2
        total = received * self.dst_rate // self.src_rate
        step = self.src_rate / self.dst_rate
        out: list[int] = []
        while self._produced < total:
            pos = self._produced * step
            lo = min(int(pos), received - 1)
            hi = min(lo + 1, received - 1)
            if not final and (int(pos) + 1 + half >= received):
                break  # needs input that has not arrived yet
            low = self._filtered(lo)
            value = low + (self._filtered(hi) - low) * (pos - lo)
            out.append(max(-32768, min(32767, round(value))))
            self._produced += 1
        unused = int(self._produced * step) - half - self._dropped
        if unused > 0:
            del self._history[:unused]
            self._dropped += unused
        return out


def resample(samples: Sequence[int], src_rate: int, dst_rate: int) -> list[int]:
    """Convert a complete signal from ``src_rate`` to ``dst_rate`` (Hz).

    Downsampling first removes everything above the new Nyquist frequency
    (half of ``dst_rate``); without that, high frequencies would fold back into
    the audible band as aliasing. Output points are then read off by linear
    interpolation. Upsampling needs no filter, it only interpolates.

    For audio that arrives in pieces use :class:`StreamingResampler`.
    """
    resampler = StreamingResampler(src_rate, dst_rate)
    return resampler.push(samples) + resampler.flush()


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
    """8 kHz mu-law -> 16 kHz PCM, for a complete clip (see :class:`StreamingResampler`)."""
    return resample(mulaw_decode(mulaw_bytes), 8_000, 16_000)


def pcm16k_to_phone(samples: Iterable[int]) -> bytes:
    """16 kHz PCM -> 8 kHz mu-law, for a complete clip (see :class:`StreamingResampler`)."""
    return mulaw_encode(resample(list(samples), 16_000, 8_000))

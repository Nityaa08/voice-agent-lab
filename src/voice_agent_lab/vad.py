"""Energy-based voice activity detection (VAD) with endpointing.

The detector consumes fixed-size frames of 16-bit PCM audio and emits
``speech_start`` / ``speech_end`` events. It is a streaming state machine:
it never needs the whole recording, so the same code works on a WAV file
and on live audio arriving from a call.

Two debounce rules keep it from flickering on every loud click or short pause:

* ``min_speech_ms``  - speech must stay above the threshold this long before
  a ``speech_start`` is emitted (ignores clicks and key taps).
* ``min_silence_ms`` - audio must stay below the threshold this long before a
  ``speech_end`` is emitted (ignores the pauses between words).

``min_silence_ms`` is the endpointing delay: the agent cannot know the caller
finished until that much silence has passed. Lower values feel snappier but
cut people off mid-thought; higher values feel laggy.
"""

from __future__ import annotations

import argparse
import math
import sys
import wave
from array import array
from dataclasses import dataclass
from typing import Literal, Sequence

FULL_SCALE = 32768.0
SILENCE_FLOOR_DB = -120.0


@dataclass(frozen=True)
class VADConfig:
    sample_rate: int = 16_000
    frame_ms: int = 20
    threshold_db: float = -40.0
    min_speech_ms: int = 100
    min_silence_ms: int = 300

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.frame_ms <= 0 or (self.sample_rate * self.frame_ms) % 1000 != 0:
            raise ValueError("frame_ms must give a whole number of samples per frame")
        if self.min_speech_ms < self.frame_ms or self.min_silence_ms < self.frame_ms:
            raise ValueError("min_speech_ms and min_silence_ms must be at least one frame")
        if self.threshold_db >= 0:
            raise ValueError("threshold_db must be below 0 dBFS")

    @property
    def samples_per_frame(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    @property
    def min_speech_frames(self) -> int:
        return math.ceil(self.min_speech_ms / self.frame_ms)

    @property
    def min_silence_frames(self) -> int:
        return math.ceil(self.min_silence_ms / self.frame_ms)


@dataclass(frozen=True)
class VADEvent:
    kind: Literal["speech_start", "speech_end"]
    time_ms: int  # where the boundary sits in the audio
    detected_at_ms: int  # how much audio had been consumed when we knew

    @property
    def delay_ms(self) -> int:
        """How late the event is relative to the boundary it reports."""
        return self.detected_at_ms - self.time_ms


def rms_dbfs(samples: Sequence[int]) -> float:
    """Root-mean-square level in dB relative to full scale (0 dBFS = clipping)."""
    if not samples:
        return SILENCE_FLOOR_DB
    mean_square = sum(s * s for s in samples) / len(samples)
    if mean_square == 0:
        return SILENCE_FLOOR_DB
    return max(SILENCE_FLOOR_DB, 10.0 * math.log10(mean_square / (FULL_SCALE**2)))


class StreamingVAD:
    """Feed frames one at a time with :meth:`process`; call :meth:`flush` at end of stream."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self.config = config or VADConfig()
        self._frame_index = 0
        self._speaking = False
        self._voiced_run = 0
        self._silent_run = 0
        self._start_frame = 0

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def speech_ms(self) -> int:
        """Length of the open speech segment, up to the last voiced frame.

        Silence that has not yet ended the segment is excluded, so the value
        does not keep growing during the endpointing wait. Zero when no speech
        is open.
        """
        if not self._speaking:
            return 0
        frames = self._frame_index - self._silent_run - self._start_frame
        return frames * self.config.frame_ms

    def _is_voiced(self, level_db: float) -> bool:
        """Decide whether one frame's level counts as speech. Subclasses may override."""
        return level_db > self.config.threshold_db

    def process(self, frame: Sequence[int]) -> VADEvent | None:
        cfg = self.config
        if len(frame) != cfg.samples_per_frame:
            raise ValueError(f"expected {cfg.samples_per_frame} samples, got {len(frame)}")

        index = self._frame_index
        self._frame_index += 1
        voiced = self._is_voiced(rms_dbfs(frame))
        detected_at = (index + 1) * cfg.frame_ms

        if not self._speaking:
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= cfg.min_speech_frames:
                self._speaking = True
                self._silent_run = 0
                self._start_frame = index - self._voiced_run + 1
                return VADEvent("speech_start", self._start_frame * cfg.frame_ms, detected_at)
            return None

        if voiced:
            self._silent_run = 0
            return None
        self._silent_run += 1
        if self._silent_run >= cfg.min_silence_frames:
            self._speaking = False
            self._voiced_run = 0
            end_frame = index - self._silent_run + 1
            self._silent_run = 0
            return VADEvent("speech_end", end_frame * cfg.frame_ms, detected_at)
        return None

    def flush(self) -> VADEvent | None:
        """Close any speech still open when the stream ends."""
        if not self._speaking:
            return None
        cfg = self.config
        self._speaking = False
        end_frame = self._frame_index - self._silent_run
        self._silent_run = 0
        self._voiced_run = 0
        return VADEvent("speech_end", end_frame * cfg.frame_ms, self._frame_index * cfg.frame_ms)


def detect_segments(
    samples: Sequence[int], config: VADConfig | None = None
) -> list[tuple[int, int]]:
    """Return ``(start_ms, end_ms)`` for each speech segment in a mono recording."""
    vad = StreamingVAD(config)
    size = vad.config.samples_per_frame
    segments: list[tuple[int, int]] = []
    start: int | None = None

    def handle(event: VADEvent | None) -> None:
        nonlocal start
        if event is None:
            return
        if event.kind == "speech_start":
            start = event.time_ms
        elif start is not None:
            segments.append((start, event.time_ms))
            start = None

    for offset in range(0, len(samples) - size + 1, size):
        handle(vad.process(samples[offset : offset + size]))
    handle(vad.flush())
    return segments


def read_wav(path: str) -> tuple[list[int], int]:
    """Read a mono 16-bit PCM WAV file. Returns ``(samples, sample_rate)``."""
    with wave.open(path, "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("expected mono 16-bit PCM audio")
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    pcm = array("h")
    pcm.frombytes(raw)
    if sys.byteorder == "big":
        pcm.byteswap()
    return list(pcm), rate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print speech segments found in a WAV file.")
    parser.add_argument("wav", help="mono 16-bit PCM WAV file")
    parser.add_argument("--threshold-db", type=float, default=VADConfig.threshold_db)
    parser.add_argument("--min-speech-ms", type=int, default=VADConfig.min_speech_ms)
    parser.add_argument("--min-silence-ms", type=int, default=VADConfig.min_silence_ms)
    args = parser.parse_args(argv)

    samples, rate = read_wav(args.wav)
    config = VADConfig(
        sample_rate=rate,
        threshold_db=args.threshold_db,
        min_speech_ms=args.min_speech_ms,
        min_silence_ms=args.min_silence_ms,
    )
    segments = detect_segments(samples, config)
    for start, end in segments:
        print(f"{start / 1000:8.2f}s -> {end / 1000:8.2f}s  ({end - start} ms)")
    print(f"{len(segments)} segment(s) in {len(samples) / rate:.2f}s of audio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Voice activity detection with a threshold that follows the background noise.

:class:`~voice_agent_lab.vad.StreamingVAD` compares every frame with one fixed
level. That works in a quiet room, but a call from a street or a car sits above
the fixed level all the time, so the detector never sees the end of an
utterance. :class:`AdaptiveVAD` keeps the same events and the same
``process`` / ``flush`` / ``speech_ms`` interface and replaces the fixed level
with ``noise floor + margin_db``:

* The noise floor is measured over the first ``calibration_ms`` of the stream
  (assumed to be background only) and then followed: it drops quickly when
  things get quieter and rises slowly when they get louder.
* The floor is only updated on frames that are not speech, and is frozen while
  a speech segment is open, so a long utterance cannot drag it upwards.
* The threshold is clamped between ``min_threshold_db`` and ``max_threshold_db``.

Known limit: a steady noise that jumps by more than ``margin_db`` in one step
(an air conditioner switching on) looks like speech and is not re-learned
until a quiet frame is seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .vad import SILENCE_FLOOR_DB, StreamingVAD, VADConfig, rms_dbfs


@dataclass(frozen=True)
class AdaptiveVADConfig(VADConfig):
    margin_db: float = 12.0
    calibration_ms: int = 300
    min_threshold_db: float = -60.0
    max_threshold_db: float = -20.0
    fall_rate: float = 0.2  # share of the gap closed per quiet frame when noise gets quieter
    rise_rate: float = 0.02  # share of the gap closed per frame when noise gets louder

    def __post_init__(self) -> None:
        VADConfig.__post_init__(self)
        if self.margin_db <= 0:
            raise ValueError("margin_db must be positive")
        if self.calibration_ms < self.frame_ms:
            raise ValueError("calibration_ms must be at least one frame")
        if not self.min_threshold_db < self.max_threshold_db < 0:
            raise ValueError("need min_threshold_db < max_threshold_db < 0")
        if not (0 < self.fall_rate <= 1 and 0 < self.rise_rate <= 1):
            raise ValueError("fall_rate and rise_rate must be in (0, 1]")

    @property
    def calibration_frames(self) -> int:
        return -(-self.calibration_ms // self.frame_ms)


class AdaptiveVAD(StreamingVAD):
    """A :class:`StreamingVAD` whose threshold is the tracked noise floor plus a margin."""

    config: AdaptiveVADConfig

    def __init__(self, config: AdaptiveVADConfig | None = None) -> None:
        super().__init__(config or AdaptiveVADConfig())
        self._calibration_levels: list[float] = []
        self._floor_db = SILENCE_FLOOR_DB

    @property
    def noise_floor_db(self) -> float:
        return self._floor_db

    @property
    def calibrated(self) -> bool:
        return len(self._calibration_levels) >= self.config.calibration_frames

    @property
    def threshold_db(self) -> float:
        cfg = self.config
        return min(cfg.max_threshold_db, max(cfg.min_threshold_db, self._floor_db + cfg.margin_db))

    def _is_voiced(self, level_db: float) -> bool:
        cfg = self.config
        if not self.calibrated:
            self._calibration_levels.append(level_db)
            self._floor_db = sum(self._calibration_levels) / len(self._calibration_levels)
            return False
        voiced = level_db > self.threshold_db
        if not voiced and not self.speaking:
            rate = cfg.fall_rate if level_db < self._floor_db else cfg.rise_rate
            self._floor_db += rate * (level_db - self._floor_db)
        return voiced


def make_vad(config: VADConfig) -> StreamingVAD:
    """The detector a configuration describes: adaptive for an :class:`AdaptiveVADConfig`."""
    if isinstance(config, AdaptiveVADConfig):
        return AdaptiveVAD(config)
    return StreamingVAD(config)

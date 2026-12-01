"""Building blocks for a real-time voice agent."""

from .telephony import (
    FrameChunker,
    mulaw_decode,
    mulaw_encode,
    pcm16k_to_phone,
    phone_to_pcm16k,
    resample,
)
from .vad import StreamingVAD, VADConfig, VADEvent, detect_segments, rms_dbfs

__all__ = [
    "FrameChunker",
    "StreamingVAD",
    "VADConfig",
    "VADEvent",
    "detect_segments",
    "mulaw_decode",
    "mulaw_encode",
    "pcm16k_to_phone",
    "phone_to_pcm16k",
    "resample",
    "rms_dbfs",
]

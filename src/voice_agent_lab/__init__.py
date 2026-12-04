"""Building blocks for a real-time voice agent."""

from .chunker import SentenceChunker, speakable_chunks
from .llm import FakeLLM, LLMError, LLMProvider, Message
from .stt import FakeSTT, STTError, STTProvider, STTStream, Transcript, UtteranceBuffer
from .telephony import (
    FrameChunker,
    StreamingResampler,
    mulaw_decode,
    mulaw_encode,
    pcm16k_to_phone,
    phone_to_pcm16k,
    resample,
)
from .turn import TurnAction, TurnConfig, TurnManager, TurnState
from .vad import StreamingVAD, VADConfig, VADEvent, detect_segments, rms_dbfs
from .wer import WERResult, corpus_wer, normalize_words, word_error_rate

__all__ = [
    "FakeLLM",
    "FakeSTT",
    "FrameChunker",
    "LLMError",
    "LLMProvider",
    "Message",
    "SentenceChunker",
    "STTError",
    "STTProvider",
    "STTStream",
    "StreamingResampler",
    "StreamingVAD",
    "TurnAction",
    "TurnConfig",
    "TurnManager",
    "Transcript",
    "TurnState",
    "UtteranceBuffer",
    "VADConfig",
    "VADEvent",
    "WERResult",
    "corpus_wer",
    "detect_segments",
    "mulaw_decode",
    "mulaw_encode",
    "normalize_words",
    "pcm16k_to_phone",
    "phone_to_pcm16k",
    "resample",
    "rms_dbfs",
    "speakable_chunks",
    "word_error_rate",
]

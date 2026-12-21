"""Building blocks for a real-time voice agent."""

from .breaker import CircuitBreaker, Permit
from .bridge import ThreadedStream
from .cost import (
    CostBreakdown,
    MeteredLLM,
    MeteredSTT,
    MeteredToolLLM,
    MeteredTTS,
    Rates,
    UsageMeter,
    estimate_tokens,
)
from .compliance import ComplianceGate, CompliancePolicy, ConsentGatedSink, Reply
from .chunker import SentenceChunker, speakable_chunks
from .evals import EvalReport, ScenarioResult, find_regressions, grade, run_eval
from .fallback import Backend, FallbackSTT, FallbackTTS
from .latency import LatencyTracer, StageStats, TurnTrace, percentile
from .mediastream import create_stream_app
from .llm import FakeLLM, LLMError, LLMProvider, Message, ToolCall
from .normalize import NormalizerConfig, normalize_for_speech
from .pipeline import (
    AudioOutput,
    FakeOutput,
    FinishedTurn,
    PipelineConfig,
    PipelineEvent,
    VoicePipeline,
)
from .playback import AcknowledgedOutput, PlaybackError
from .server import ServerConfig, create_app, require_token
from .simulate import Agent, CallerTurn, CallRecord, Scenario, TurnRecord, simulate_call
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
from .tools import (
    FakeToolLLM,
    ToolLLMProvider,
    ToolRegistry,
    ToolResult,
    ToolRun,
    ToolSpec,
    ToolUsingLLM,
    check_arguments,
)
from .tts import FakeTTS, SpeechChunk, TTSError, TTSProvider, speak
from .turn import TurnAction, TurnConfig, TurnManager, TurnState
from .adaptive_vad import AdaptiveVAD, AdaptiveVADConfig, make_vad
from .vad import StreamingVAD, VADConfig, VADEvent, detect_segments, rms_dbfs
from .webhook import create_webhook_app, twilio_signature, verify_signature
from .wer import WERResult, corpus_wer, normalize_words, word_error_rate

__all__ = [
    "CostBreakdown",
    "MeteredLLM",
    "MeteredSTT",
    "MeteredToolLLM",
    "MeteredTTS",
    "Rates",
    "UsageMeter",
    "estimate_tokens",
    "ComplianceGate",
    "CompliancePolicy",
    "ConsentGatedSink",
    "Reply",
    "AcknowledgedOutput",
    "Agent",
    "Backend",
    "CircuitBreaker",
    "FallbackSTT",
    "FallbackTTS",
    "Permit",
    "PlaybackError",
    "ServerConfig",
    "create_app",
    "create_stream_app",
    "create_webhook_app",
    "twilio_signature",
    "verify_signature",
    "require_token",
    "CallerTurn",
    "CallRecord",
    "EvalReport",
    "Scenario",
    "ScenarioResult",
    "TurnRecord",
    "find_regressions",
    "grade",
    "run_eval",
    "simulate_call",
    "AudioOutput",
    "FakeOutput",
    "FinishedTurn",
    "FakeLLM",
    "FakeSTT",
    "FakeToolLLM",
    "FakeTTS",
    "FrameChunker",
    "LatencyTracer",
    "LLMError",
    "LLMProvider",
    "Message",
    "NormalizerConfig",
    "PipelineConfig",
    "PipelineEvent",
    "SentenceChunker",
    "SpeechChunk",
    "StageStats",
    "STTError",
    "STTProvider",
    "STTStream",
    "StreamingResampler",
    "AdaptiveVAD",
    "AdaptiveVADConfig",
    "StreamingVAD",
    "ThreadedStream",
    "TTSError",
    "ToolCall",
    "ToolLLMProvider",
    "ToolRegistry",
    "ToolResult",
    "ToolRun",
    "ToolSpec",
    "ToolUsingLLM",
    "TTSProvider",
    "TurnAction",
    "TurnConfig",
    "TurnManager",
    "Transcript",
    "TurnState",
    "TurnTrace",
    "UtteranceBuffer",
    "VADConfig",
    "VADEvent",
    "VoicePipeline",
    "WERResult",
    "check_arguments",
    "corpus_wer",
    "detect_segments",
    "make_vad",
    "mulaw_decode",
    "mulaw_encode",
    "normalize_for_speech",
    "normalize_words",
    "pcm16k_to_phone",
    "percentile",
    "phone_to_pcm16k",
    "resample",
    "rms_dbfs",
    "speak",
    "speakable_chunks",
    "word_error_rate",
]

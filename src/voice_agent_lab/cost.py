"""What a call costs, and what a minute of it costs.

Each paid stage is billed in a different unit:

====================  ======================================================
stage                 unit
====================  ======================================================
speech-to-text        seconds of caller audio sent
language model        tokens in (the whole history, every turn) and tokens out
text-to-speech        characters of text sent for synthesis
telephony             seconds the call lasts
====================  ======================================================

A :class:`UsageMeter` counts those units. :class:`MeteredSTT`,
:class:`MeteredLLM`, :class:`MeteredToolLLM` and :class:`MeteredTTS` wrap any
provider and feed the meter, so the pipeline needs no change. :meth:`UsageMeter.cost`
turns the counts into money using :class:`Rates`.

There are no built-in prices. Prices differ by vendor and plan and change, so
every rate is passed in by the caller.

Known limits:

* Tokens are estimated from text length (:func:`estimate_tokens`) unless the
  caller records the counts a vendor reports with :meth:`UsageMeter.add_llm_usage`.
  The estimate ignores the few tokens of formatting each message adds, and it is
  tuned for English: other scripts need more tokens per character.
* Text-to-speech is counted when a sentence is requested. A sentence cut off by
  an interruption is still counted, because a vendor bills the request.
* Reply tokens are counted as they are streamed. If the pipeline abandons the
  reply, the tokens the model went on to write after that are not counted.
* The length of the call defaults to the caller audio sent. That equals the call
  time only while the audio stream runs for the whole call, and not if silence
  is withheld. Record the real length with :meth:`UsageMeter.add_call_seconds`.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence, Union

from .llm import LLMProvider, Message, ToolCall
from .stt import STTProvider, STTStream, Transcript
from .tools import ToolLLMProvider, ToolSpec
from .tts import TTSProvider


def estimate_tokens(text: str) -> int:
    """About one token per four characters of English, rounded up.

    A rule of thumb, not a tokenizer: use the counts a vendor reports when they
    are available.
    """
    return math.ceil(len(text) / 4)


@dataclass(frozen=True)
class Rates:
    """Prices in any one currency. Every field must be given: there are no defaults."""

    stt_per_minute: float
    llm_input_per_million_tokens: float
    llm_output_per_million_tokens: float
    tts_per_million_characters: float
    telephony_per_minute: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            _non_negative(value, name)


@dataclass(frozen=True)
class CostBreakdown:
    """The cost of the usage counted so far, by stage."""

    stt: float
    llm_input: float
    llm_output: float
    tts: float
    telephony: float
    seconds: float  # the length the per-minute figures are divided by

    @property
    def llm(self) -> float:
        return self.llm_input + self.llm_output

    @property
    def total(self) -> float:
        return self.stt + self.llm + self.tts + self.telephony

    @property
    def per_minute(self) -> float | None:
        """Total cost for one minute of call, or ``None`` if no time has been counted."""
        return self.total * 60 / self.seconds if self.seconds > 0 else None

    def table(self, currency: str = "") -> str:
        """The breakdown as a plain text table, with each stage's share of the total."""
        rows = [
            ("stt", self.stt),
            ("llm_input", self.llm_input),
            ("llm_output", self.llm_output),
            ("tts", self.tts),
            ("telephony", self.telephony),
        ]
        lines = [f"{'stage':<12}{'cost':>12}{'share':>8}"]
        for name, value in rows:
            share = f"{value / self.total:.0%}" if self.total else "-"
            lines.append(f"{name:<12}{value:>12.4f}{share:>8}")
        lines.append(f"{'total':<12}{self.total:>12.4f}")
        per_minute = "-" if self.per_minute is None else f"{self.per_minute:.4f}"
        unit = f" {currency}" if currency else ""
        lines.append(f"over {self.seconds:.1f} s of call: {per_minute}{unit} per minute")
        return "\n".join(lines)


class UsageMeter:
    """Counts billable units. Safe to share between the threads of one call or of many."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stt_seconds = 0.0
        self._call_seconds = 0.0
        self._llm_input = 0
        self._llm_output = 0
        self._tts_characters = 0

    def add_stt_seconds(self, seconds: float) -> None:
        self._add("_stt_seconds", _non_negative(seconds, "seconds"))

    def add_call_seconds(self, seconds: float) -> None:
        """Record the real length of a call, for telephony and for the per-minute figure."""
        self._add("_call_seconds", _non_negative(seconds, "seconds"))

    def add_llm_usage(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self._add("_llm_input", _non_negative(input_tokens, "input_tokens"))
        self._add("_llm_output", _non_negative(output_tokens, "output_tokens"))

    def add_tts_characters(self, characters: int) -> None:
        self._add("_tts_characters", _non_negative(characters, "characters"))

    @property
    def stt_seconds(self) -> float:
        return self._read("_stt_seconds")

    @property
    def llm_input_tokens(self) -> int:
        return self._read("_llm_input")

    @property
    def llm_output_tokens(self) -> int:
        return self._read("_llm_output")

    @property
    def tts_characters(self) -> int:
        return self._read("_tts_characters")

    @property
    def call_seconds(self) -> float:
        """The recorded length of the call, or the caller audio sent if none was recorded."""
        with self._lock:
            return self._call_seconds or self._stt_seconds

    def cost(self, rates: Rates) -> CostBreakdown:
        with self._lock:
            stt, tokens_in, tokens_out = self._stt_seconds, self._llm_input, self._llm_output
            characters = self._tts_characters
            seconds = self._call_seconds or self._stt_seconds
        return CostBreakdown(
            stt=stt / 60 * rates.stt_per_minute,
            llm_input=tokens_in / 1e6 * rates.llm_input_per_million_tokens,
            llm_output=tokens_out / 1e6 * rates.llm_output_per_million_tokens,
            tts=characters / 1e6 * rates.tts_per_million_characters,
            telephony=seconds / 60 * rates.telephony_per_minute,
            seconds=seconds,
        )

    def _add(self, field: str, amount: float) -> None:
        with self._lock:
            setattr(self, field, getattr(self, field) + amount)

    def _read(self, field: str) -> Any:
        with self._lock:
            return getattr(self, field)


def _non_negative(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite number that is not negative")
    return value


class MeteredSTT:
    """A speech-to-text provider that counts the audio sent to it."""

    def __init__(self, inner: STTProvider, meter: UsageMeter) -> None:
        self._inner, self._meter = inner, meter

    def open_stream(self, sample_rate: int) -> STTStream:
        return _MeteredSTTStream(self._inner.open_stream(sample_rate), self._meter, sample_rate)


class _MeteredSTTStream:
    def __init__(self, inner: STTStream, meter: UsageMeter, sample_rate: int) -> None:
        self._inner, self._meter, self._rate = inner, meter, sample_rate

    def send_audio(self, samples: Sequence[int]) -> list[Transcript]:
        result = self._inner.send_audio(samples)  # not counted if the vendor refused it
        self._meter.add_stt_seconds(len(samples) / self._rate)
        return result

    def finalize(self) -> list[Transcript]:
        return self._inner.finalize()

    def close(self) -> list[Transcript]:
        return self._inner.close()


def _message_tokens(messages: Sequence[Message], count: Callable[[str], int]) -> int:
    total = 0
    for message in messages:
        total += count(message.content)
        for call in message.tool_calls:
            total += count(call.name) + count(_arguments_text(call))
    return total


def _arguments_text(call: ToolCall) -> str:
    return call.unparsed_arguments or json.dumps(call.arguments, separators=(",", ":"))


def _tools_tokens(tools: Sequence[ToolSpec], count: Callable[[str], int]) -> int:
    return sum(
        count(spec.name) + count(spec.description) + count(json.dumps(spec.parameters))
        for spec in tools
    )


class MeteredLLM:
    """A chat model that counts the history sent to it and the reply streamed back.

    The whole history is counted on every request, because that is what the model
    reads and what the vendor bills each turn.
    """

    def __init__(
        self,
        inner: LLMProvider,
        meter: UsageMeter,
        count_tokens: Callable[[str], int] = estimate_tokens,
    ) -> None:
        self._inner, self._meter, self._count = inner, meter, count_tokens

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        self._meter.add_llm_usage(input_tokens=_message_tokens(messages, self._count))
        deltas = self._inner.stream(messages)
        return _counted(deltas, lambda text: self._meter.add_llm_usage(0, self._count(text)))


class MeteredToolLLM:
    """:class:`MeteredLLM` for a model that can call tools.

    The tool definitions are sent with every request, so they are counted every time.
    """

    def __init__(
        self,
        inner: ToolLLMProvider,
        meter: UsageMeter,
        count_tokens: Callable[[str], int] = estimate_tokens,
    ) -> None:
        self._inner, self._meter, self._count = inner, meter, count_tokens

    def stream_events(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> Iterator[Union[str, ToolCall]]:
        sent = _message_tokens(messages, self._count) + _tools_tokens(tools, self._count)
        self._meter.add_llm_usage(input_tokens=sent)
        events = self._inner.stream_events(messages, tools)

        def count_event(event: Union[str, ToolCall]) -> None:
            text = event if isinstance(event, str) else event.name + _arguments_text(event)
            self._meter.add_llm_usage(0, self._count(text))

        return _counted(events, count_event)


def _counted(source: Iterator[Any], count: Callable[[Any], None]) -> Iterator[Any]:
    try:
        for item in source:
            count(item)
            yield item
    finally:
        close = getattr(source, "close", None)
        if close:
            close()


class MeteredTTS:
    """A synthesiser that counts the characters it is asked to speak."""

    def __init__(self, inner: TTSProvider, meter: UsageMeter) -> None:
        self._inner, self._meter = inner, meter

    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        audio = self._inner.synthesize(text, sample_rate)
        self._meter.add_tts_characters(len(text))
        return audio

"""Provider-independent streaming speech-to-text.

A provider opens one stream per call. Audio is pushed in as it arrives and
:class:`Transcript` results come back as they become ready:

* A **partial** result (``is_final=False``) is the current guess for the words
  still being heard. The next result replaces it.
* A **final** result (``is_final=True``) will not change. One utterance may
  arrive as several finals.

:class:`UtteranceBuffer` combines the two into the text so far. When the VAD
reports the end of speech, call :meth:`STTStream.finalize` to flush the last
words. Clear the buffer only once the reply is actually playing: if the caller
carries on and the pending response is cancelled, their earlier words are still
there to be joined with the new ones.

:class:`FakeSTT` returns scripted text without listening to the audio, so the
rest of a pipeline can be tested offline and deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable


class STTError(Exception):
    """The speech-to-text stream could not be opened or can no longer be used."""


@dataclass(frozen=True)
class Transcript:
    text: str
    is_final: bool
    speech_final: bool = False  # the provider's own end-of-utterance signal
    confidence: float | None = None
    retract: int = 0  # earlier final results this one withdraws, after a failover


class STTStream(Protocol):
    def send_audio(self, samples: Sequence[int]) -> list[Transcript]:
        """Push 16-bit mono PCM and return any results already available."""

    def finalize(self) -> list[Transcript]:
        """Flush what the provider is still holding, at the end of an utterance."""

    def close(self) -> list[Transcript]:
        """Flush and end the stream. Calling it again returns ``[]``."""


@runtime_checkable
class STTProvider(Protocol):
    def open_stream(self, sample_rate: int) -> STTStream: ...


class UtteranceBuffer:
    """The caller's words so far: every final result plus the latest partial."""

    def __init__(self) -> None:
        self._finals: list[str] = []
        self._partial = ""

    def add(self, transcript: Transcript) -> None:
        if transcript.retract:
            del self._finals[-transcript.retract :]
        if not transcript.is_final:
            self._partial = transcript.text
            return
        self._partial = ""  # a final supersedes the guess, even when it is empty
        if transcript.text:
            self._finals.append(transcript.text)

    @property
    def final_text(self) -> str:
        return " ".join(self._finals)

    @property
    def text(self) -> str:
        return " ".join(part for part in (self.final_text, self._partial) if part)

    def clear(self) -> None:
        self._finals.clear()
        self._partial = ""


class FakeSTT:
    """Scripted provider: each stream speaks ``utterances`` in order.

    One more word of the current utterance appears as a partial for every
    ``ms_per_word`` of audio; ``finalize`` returns the whole utterance.
    """

    def __init__(self, utterances: Sequence[str], ms_per_word: int = 200) -> None:
        if ms_per_word <= 0:
            raise ValueError("ms_per_word must be positive")
        self.utterances = list(utterances)
        self.ms_per_word = ms_per_word

    def open_stream(self, sample_rate: int) -> STTStream:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        return _FakeStream(self.utterances, sample_rate * self.ms_per_word // 1000)


class _FakeStream:
    def __init__(self, utterances: list[str], samples_per_word: int) -> None:
        self._remaining = list(utterances)
        self._samples_per_word = samples_per_word
        self._heard = 0  # samples received for the current utterance
        self._words_shown = 0
        self._closed = False

    def send_audio(self, samples: Sequence[int]) -> list[Transcript]:
        if self._closed:
            raise STTError("stream is closed")
        if not self._remaining:
            return []
        self._heard += len(samples)
        words = self._remaining[0].split()
        count = min(self._heard // self._samples_per_word, len(words))
        if count <= self._words_shown:
            return []
        self._words_shown = count
        return [Transcript(" ".join(words[:count]), is_final=False)]

    def finalize(self) -> list[Transcript]:
        if self._closed or not self._heard:
            return []
        self._heard = 0
        self._words_shown = 0
        return [Transcript(self._remaining.pop(0), is_final=True)]

    def close(self) -> list[Transcript]:
        last = self.finalize()
        self._closed = True
        return last

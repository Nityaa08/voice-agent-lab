"""Provider-independent streaming text-to-speech.

A provider takes one piece of text, normally a sentence, and returns an iterator
of 16-bit mono PCM chunks, so playback can start before the whole sentence has
been synthesised. Closing the iterator abandons the audio, which is what a
pipeline does when the caller interrupts.

:func:`speak` joins this to the sentence chunker: sentences in, audio out, with
each piece of audio labelled with the sentence it belongs to.

:class:`FakeTTS` returns a tone whose length follows the length of the text, so
a pipeline can be tested offline and deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Protocol, runtime_checkable

from .normalize import normalize_for_speech


class TTSError(Exception):
    """Speech could not be synthesised, or the audio is incomplete."""


@runtime_checkable
class TTSProvider(Protocol):
    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        """Yield the speech as PCM chunks; ``TTSError`` if it cannot be completed."""


@dataclass(frozen=True)
class SpeechChunk:
    index: int  # which sentence of the reply, from 0
    text: str  # that sentence as written, before normalisation
    samples: list[int]
    end: bool = False  # marks the end of a sentence's audio and carries none


def speak(
    sentences: Iterable[str],
    tts: TTSProvider,
    sample_rate: int,
    normalize: Callable[[str], str] | None = normalize_for_speech,
    mark_ends: bool = False,
) -> Iterator[SpeechChunk]:
    """Synthesise sentences one after another, yielding audio as it arrives.

    The next sentence is not requested until this one's audio has been taken.
    Closing this iterator stops the synthesis in progress and closes
    ``sentences``, which in turn stops the model that is writing them.

    With ``mark_ends`` each sentence's audio is followed by an empty chunk with
    ``end`` set, so a player can tell that a sentence was played in full.
    """
    try:
        for index, sentence in enumerate(sentences):
            spoken = normalize(sentence) if normalize else sentence
            audio = tts.synthesize(spoken, sample_rate)
            try:
                for samples in audio:
                    yield SpeechChunk(index, sentence, samples)
            finally:
                _close(audio)
            if mark_ends:
                yield SpeechChunk(index, sentence, [], end=True)
    finally:
        _close(sentences)


def _close(source: object) -> None:
    close = getattr(source, "close", None)
    if close:
        close()


class FakeTTS:
    """A 400 Hz square wave lasting ``ms_per_char`` for every character of text.

    ``requests`` records the text of every call.
    """

    def __init__(self, ms_per_char: int = 60, chunk_ms: int = 100) -> None:
        if ms_per_char <= 0 or chunk_ms <= 0:
            raise ValueError("ms_per_char and chunk_ms must be positive")
        self.ms_per_char = ms_per_char
        self.chunk_ms = chunk_ms
        self.requests: list[str] = []

    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        self.requests.append(text)
        total = sample_rate * self.ms_per_char * len(text.strip()) // 1000
        return self._chunks(total, sample_rate)

    def _chunks(self, total: int, sample_rate: int) -> Iterator[list[int]]:
        size = max(1, sample_rate * self.chunk_ms // 1000)
        half_period = max(1, sample_rate // 800)
        for start in range(0, total, size):
            end = min(start + size, total)
            yield [3000 if i // half_period % 2 == 0 else -3000 for i in range(start, end)]

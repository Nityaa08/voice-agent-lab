"""Keep a call going when a speech service fails.

:class:`FallbackTTS` and :class:`FallbackSTT` take providers in order of
preference and are providers themselves, so the pipeline needs no changes. Each
:class:`Backend` carries a :class:`~voice_agent_lab.breaker.CircuitBreaker`, so
a service that keeps failing is skipped without being tried.

Create one wrapper per process and use it for every call, or share the
:class:`Backend` objects, so that what one call learns helps the next.

Text-to-speech can change provider only before a sentence's first audio; after
that the caller has heard part of it, and the failure is raised.

Speech-to-text keeps the audio of the current utterance. When a stream fails,
the next provider is connected inside :meth:`STTStream.finalize`, which a
pipeline runs off the event loop, and is given that audio again.
``send_audio`` never connects.

Known limits:

* Only reported errors count. A service that stays connected and returns
  nothing is not detected, and a slow one costs its full timeout before it
  fails.
* After a speech-to-text failure there are no partial transcripts until the end
  of the utterance, and that utterance waits for the connection and the replay.
* A replacement that returns fewer words than were already final does not
  replace them, so the end of that utterance is lost.
* When the audio buffer overflows after a final result, the last
  ``result_lag_s`` of audio before that result is replayed as well, so a word
  can appear twice.
* Words still pending when the call ends are not recovered: ``close`` does not
  connect to another provider.
* The replay is sent as fast as the connection takes it. A service may limit
  how fast audio can arrive (Deepgram documents 1.25 times real time), and the
  replay is not paced.
* A speech-to-text stream stays on the provider it moved to until the call ends.
* The model is not covered.
"""

from __future__ import annotations

import logging
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Generic, Iterator, Sequence, TypeVar

from .breaker import CircuitBreaker, Permit
from .stt import STTError, STTProvider, STTStream, Transcript
from .tts import TTSError, TTSProvider

logger = logging.getLogger(__name__)

P = TypeVar("P")


@dataclass(frozen=True)
class Backend(Generic[P]):
    name: str
    provider: P
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)


def _checked(backends: Sequence[Backend[P]]) -> tuple[Backend[P], ...]:
    if not backends:
        raise ValueError("at least one backend is needed")
    return tuple(backends)


def _log_failure(backend: Backend, error: Exception) -> None:
    # the type only: a provider's message can quote what was said
    logger.warning("%s failed: %s", backend.name, type(error).__name__)


class FallbackTTS:
    def __init__(self, backends: Sequence[Backend[TTSProvider]]) -> None:
        self.backends = _checked(backends)

    def synthesize(self, text: str, sample_rate: int) -> Iterator[list[int]]:
        problems: list[str] = []
        for backend in self.backends:
            permit = backend.breaker.acquire()
            if permit is None:
                problems.append(f"{backend.name}: circuit open")
                continue
            started = False
            try:
                audio = backend.provider.synthesize(text, sample_rate)
                try:
                    for samples in audio:
                        started = True
                        yield samples
                finally:
                    close = getattr(audio, "close", None)
                    if close:
                        close()
            except TTSError as error:
                permit.failure()
                _log_failure(backend, error)
                if started:
                    raise
                problems.append(f"{backend.name}: {error}")
            except GeneratorExit:  # interrupted while playing: the service was working
                permit.success()
                raise
            else:
                permit.success()
                return
            finally:
                permit.release()
        raise TTSError("no speech provider could be used: " + "; ".join(problems))


class FallbackSTT:
    def __init__(
        self,
        backends: Sequence[Backend[STTProvider]],
        max_replay_s: float = 30.0,
        result_lag_s: float = 1.0,
    ) -> None:
        if not 0 <= result_lag_s < max_replay_s:
            raise ValueError("result_lag_s must be at least 0 and less than max_replay_s")
        self.backends = _checked(backends)
        self.max_replay_s = max_replay_s
        self.result_lag_s = result_lag_s  # how far a result trails the audio sent

    def open_stream(self, sample_rate: int) -> STTStream:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        stream = _FallbackStream(
            self.backends,
            sample_rate,
            int(sample_rate * self.max_replay_s),
            int(sample_rate * self.result_lag_s),
        )
        stream.connect()
        return stream


class _FallbackStream:
    def __init__(
        self,
        backends: tuple[Backend[STTProvider], ...],
        sample_rate: int,
        max_samples: int,
        lag_samples: int,
    ) -> None:
        self._waiting = list(backends)  # not yet tried on this call
        self._lag_samples = lag_samples
        self._sample_rate = sample_rate
        self._max_samples = max_samples
        self._problems: list[str] = []
        self._stream: STTStream | None = None
        self._backend: Backend[STTProvider]
        self._permit: Permit
        self._failed: list[STTStream] = []  # closed at the end, off the event loop
        self._closed = False
        # audio of the current utterance, and how many final results it has produced
        self._audio: deque[list[int]] = deque()
        self._buffered = 0
        self._finals = 0
        self._final_words = 0
        self._after_final = 0  # buffered samples the last final may not cover

    def connect(self) -> STTStream:
        """Open a stream with the next provider that allows it."""
        skipped: list[str] = []  # may be allowed the next time
        for backend in list(self._waiting):
            permit = backend.breaker.acquire()
            if permit is None:
                skipped.append(f"{backend.name}: circuit open")
                continue
            self._waiting.remove(backend)
            try:
                stream = backend.provider.open_stream(self._sample_rate)
            except STTError as error:
                permit.failure()
                _log_failure(backend, error)
                self._problems.append(f"{backend.name}: {error}")
                continue
            except BaseException:
                permit.release()
                raise
            self._stream, self._backend, self._permit = stream, backend, permit
            return stream
        problems = "; ".join(self._problems + skipped)
        raise STTError(f"no transcription provider could be used: {problems}")

    def send_audio(self, samples: Sequence[int]) -> list[Transcript]:
        self._require_open()
        self._remember(list(samples))
        if not self._stream:
            return []  # finalize() will connect and replay
        try:
            results = self._stream.send_audio(samples)
        except STTError as error:
            self._give_up(error)
            return []
        finals = _final_texts(results)
        if finals:
            self._finals += len(finals)
            self._final_words += sum(len(text.split()) for text in finals)
            self._after_final = min(self._buffered, self._lag_samples)
            self._worked()
        return results

    def finalize(self) -> list[Transcript]:
        self._require_open()
        replayed = False
        while True:
            results: list[Transcript] = []
            stream = self._stream
            try:
                if not stream:
                    stream = self.connect()
                    replayed = True
                    for frame in self._audio:
                        results += stream.send_audio(frame)
                results += stream.finalize()
                break
            except STTError as error:
                if not self._stream:
                    raise  # nothing left to connect to
                self._give_up(error)
        if any(result.text for result in results):
            self._worked()
        finals = _final_texts(results)
        if replayed:  # the new results cover what the old provider had finalised
            if sum(len(text.split()) for text in finals) < self._final_words:
                return [Transcript("", is_final=True)]  # they do not: keep those words
            results.insert(0, Transcript("", is_final=True, retract=self._finals))
        if finals:  # with none, the answer may still be coming: keep the audio
            self._audio.clear()
            self._buffered = self._finals = self._final_words = self._after_final = 0
        return results

    def close(self) -> list[Transcript]:
        if self._closed:
            return []
        self._closed = True
        results: list[Transcript] = []
        if self._stream:
            try:
                results = self._stream.close()
            except STTError as error:
                self._permit.failure()
                _log_failure(self._backend, error)
            self._permit.release()
        for stream in self._failed:
            with suppress(Exception):  # it is already broken
                stream.close()
        return results

    def _require_open(self) -> None:
        if self._closed:
            raise STTError("stream is closed")

    def _remember(self, frame: list[int]) -> None:
        self._audio.append(frame)
        self._buffered += len(frame)
        self._after_final += len(frame)
        if self._buffered <= self._max_samples:
            return
        if self._finals:  # keep those words as they are and replay only what follows
            while self._buffered > self._after_final:
                self._buffered -= len(self._audio.popleft())
            self._finals = self._final_words = 0
        while self._buffered > self._max_samples:
            self._buffered -= len(self._audio.popleft())
        self._after_final = min(self._after_final, self._buffered)

    def _worked(self) -> None:
        self._permit.success()
        self._permit = self._backend.breaker.permit()

    def _give_up(self, error: STTError) -> None:
        self._permit.failure()
        _log_failure(self._backend, error)
        self._problems.append(f"{self._backend.name}: {error}")
        self._failed.append(self._stream)
        self._stream = None


def _final_texts(results: list[Transcript]) -> list[str]:
    return [result.text for result in results if result.is_final and result.text]

"""Turn-taking: who has the floor, and what to do when the caller cuts in.

:class:`TurnManager` is a three-state machine driven by VAD output and by two
notifications from whatever produces the agent's reply:

* ``LISTENING`` - waiting for the caller to finish a turn.
* ``THINKING``  - a response was requested, nothing has been played yet.
* ``SPEAKING``  - the agent's audio is playing.

It performs no I/O. Each call returns the actions the surrounding pipeline
should carry out, which keeps every rule testable without audio devices,
network calls or timers.

Every response carries a ``turn_id``. Work for a response can still be running
after the caller has moved on, so notifications for any id other than the
current one are rejected and that audio must be discarded.

Interruption rules:

* Caller speaks while ``THINKING``: nothing has been heard yet, so the response
  is cancelled at once. The caller was probably not finished, so the pipeline
  should keep that turn's audio and treat the new speech as its continuation.
* Caller speaks while ``SPEAKING``: playback stops only once the speech reaches
  ``barge_in_ms``. Shorter sounds ("mm-hm", a cough) are ignored, and when one
  ends ``discard_speech`` tells the pipeline to drop any words transcribed from
  it, so they do not prefix the caller's next turn.

Known limits:

* The rule looks only at how long the sound lasts, not what was said, so a
  quick "stop" is ignored like any other short sound.
* The length runs from the first voiced frame to the latest one, so two short
  sounds closer together than the VAD's ``min_silence_ms`` count as one.
* A short sound still open when the agent finishes is treated as a turn, even
  if the audio has already gone quiet and the VAD has not confirmed it yet.
* With a speakerphone the agent's own voice can come back through the caller's
  microphone and look like an interruption. Echo cancellation has to happen
  before the VAD.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from .vad import VADEvent


class TurnState(Enum):
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"


@dataclass(frozen=True)
class TurnConfig:
    barge_in_ms: int = 500  # caller speech needed to interrupt the agent

    def __post_init__(self) -> None:
        if self.barge_in_ms <= 0:
            raise ValueError("barge_in_ms must be positive")


@dataclass(frozen=True)
class TurnAction:
    kind: Literal["start_response", "cancel_response", "stop_playback", "discard_speech"]
    turn_id: int


class TurnManager:
    """Call :meth:`on_frame` after every VAD frame::

        event = vad.process(frame)
        for action in turns.on_frame(event, vad.speech_ms):
            ...
    """

    def __init__(self, config: TurnConfig | None = None) -> None:
        self.config = config or TurnConfig()
        self._state = TurnState.LISTENING
        self._turn_id = 0

    @property
    def state(self) -> TurnState:
        return self._state

    @property
    def turn_id(self) -> int:
        """Id of the most recently requested response (0 before the first)."""
        return self._turn_id

    def on_frame(self, event: VADEvent | None, speech_ms: int) -> list[TurnAction]:
        """Apply one frame of VAD output and return the actions it triggers."""
        kind = event.kind if event else None

        if self._state is TurnState.SPEAKING:
            if kind == "speech_end":  # a short sound is over: keep talking
                return [TurnAction("discard_speech", self._turn_id)]
            if speech_ms < self.config.barge_in_ms:
                return []
            self._state = TurnState.LISTENING
            return [TurnAction("stop_playback", self._turn_id)]

        if self._state is TurnState.THINKING:
            if kind != "speech_start":
                return []
            self._state = TurnState.LISTENING
            return [TurnAction("cancel_response", self._turn_id)]

        if kind != "speech_end":
            return []
        self._turn_id += 1
        self._state = TurnState.THINKING
        return [TurnAction("start_response", self._turn_id)]

    def agent_started_speaking(self, turn_id: int) -> bool:
        """Report that reply audio is ready. ``False`` means discard it, do not play."""
        return self._advance(turn_id, TurnState.THINKING, TurnState.SPEAKING)

    def agent_finished_speaking(self, turn_id: int) -> bool:
        """Report that playback ran to the end. ``False`` means the notice is stale."""
        return self._advance(turn_id, TurnState.SPEAKING, TurnState.LISTENING)

    def _advance(self, turn_id: int, expected: TurnState, target: TurnState) -> bool:
        if turn_id != self._turn_id or self._state is not expected:
            return False
        self._state = target
        return True

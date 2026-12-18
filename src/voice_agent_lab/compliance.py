"""Call compliance: say it is an AI, ask before recording, honour "stop calling".

A phone agent is subject to rules that a text chatbot is not: whether the
caller must be told they are talking to a machine, whether a call may be
recorded and with whose consent, and what happens when someone says "do not
call me again". The rules differ by country, state and kind of call, so this
module does not encode any one law. It provides the mechanism, and the
:class:`CompliancePolicy` says what a deployment has decided to do.

* :class:`ComplianceGate` is a small state machine. It produces the opening
  lines, reads what the caller says before the model sees it, and decides
  whether recording is currently allowed.
* :class:`ConsentGatedSink` forwards finished turns to a recorder only while
  recording is allowed.

The gate never stores what the caller said. Its audit trail holds the kind of
each decision and its time, and nothing else.

Matching is done on plain phrases, so it is a first line of defence, not a
legal guarantee: anything it cannot classify counts as "unclear", and unclear
never counts as consent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Literal

RecordingMode = Literal["off", "notice", "explicit"]
Consent = Literal["yes", "no", "unclear"]
GateState = Literal["start", "asking", "open", "ended"]

_WORDS = re.compile(r"[a-z']+")

# "no problem" and "I don't mind" contain a negative word but agree.
_AGREEING_NEGATIVES = (
    "no problem",
    "not a problem",
    "no worries",
    "no issue",
    "not an issue",
    "dont mind",
    "don't mind",
    "do not mind",
    "no objection",
)
_YES = {
    "yes", "yeah", "yep", "yup", "sure", "okay", "ok", "fine", "alright", "agree",
    "consent", "absolutely", "certainly", "please", "go", "ahead", "correct",
}
_NO = {
    "no", "nope", "nah", "dont", "don't", "not", "never", "decline", "refuse",
    "disagree", "rather", "stop", "cant", "can't", "wont", "won't",
}
_QUESTION_WORDS = {"why", "what", "who", "which", "how", "huh", "pardon", "sorry", "repeat"}

_OPT_OUT = (
    "stop calling",
    "do not call",
    "dont call",
    "don't call",
    "take me off",
    "remove me",
    "remove my number",
    "delete my number",
    "no more calls",
    "never call",
    "unsubscribe",
    "opt out",
)
_RECORDING = ("record", "recording", "recorded")
_STOP_RECORDING = ("stop", "dont", "don't", "do not", "no", "not", "without", "turn off", "off")
_ASKS_IF_AI = (
    "are you a robot",
    "are you a bot",
    "are you an ai",
    "are you ai",
    "are you real",
    "are you human",
    "are you a human",
    "are you a real person",
    "am i talking to a person",
    "am i talking to a human",
    "am i talking to a real person",
    "am i speaking to a person",
    "am i speaking to a human",
    "is this a robot",
    "is this a bot",
    "is this a recording",
    "is this automated",
    "is this a real person",
    "is this ai",
    "are you automated",
    "are you a machine",
    "are you a computer",
    "are you a real human",
)


def _clean(text: str) -> str:
    return " ".join(_WORDS.findall(text.lower().replace("\u2019", "'")))


def _has_phrase(clean: str, phrase: str) -> bool:
    return f" {phrase} " in f" {clean} "


def classify_consent(text: str) -> Consent:
    """Read a caller's answer to "may I record this call?".

    Any refusal wins over agreement ("sure, but don't record it" is a no), and
    a question or an unrelated sentence is "unclear".
    """
    clean = _clean(text)
    for phrase in _AGREEING_NEGATIVES:
        clean = clean.replace(_clean(phrase), " yes ")
    words = set(clean.split())
    if words & _NO:
        return "no"
    if words & _YES:
        return "yes" if not words & _QUESTION_WORDS else "unclear"
    return "unclear"


def is_opt_out(text: str) -> bool:
    """True if the caller asks not to be called again."""
    clean = _clean(text)
    return any(_has_phrase(clean, _clean(phrase)) for phrase in _OPT_OUT)


def asks_if_ai(text: str) -> bool:
    """True if the caller asks whether they are talking to a machine."""
    clean = _clean(text)
    return any(_has_phrase(clean, _clean(phrase)) for phrase in _ASKS_IF_AI)


def objects_to_recording(text: str) -> bool:
    """True if the caller says to stop or not to record."""
    clean = _clean(text)
    for phrase in _AGREEING_NEGATIVES:
        clean = clean.replace(_clean(phrase), " ")
    words = clean.split()
    if not any(word.startswith("record") for word in words):
        return False
    return any(_has_phrase(clean, marker) for marker in _STOP_RECORDING)


@dataclass(frozen=True)
class CompliancePolicy:
    """What this deployment has decided to do. Check the law that applies to you.

    ``recording`` is ``"off"`` (nothing is recorded), ``"notice"`` (the caller
    is told, and may object at any time) or ``"explicit"`` (the caller is
    asked, and nothing is recorded until they say yes).
    """

    agent_name: str = "the assistant"
    business_name: str = "the business"
    disclose_ai: bool = True
    recording: RecordingMode = "off"
    end_call_if_recording_refused: bool = False
    max_consent_attempts: int = 2

    def __post_init__(self) -> None:
        if self.recording not in ("off", "notice", "explicit"):
            raise ValueError("recording must be 'off', 'notice' or 'explicit'")
        if self.max_consent_attempts < 1:
            raise ValueError("max_consent_attempts must be at least 1")


@dataclass(frozen=True)
class GateEvent:
    """One decision. ``kind`` is a short label; no caller words are kept."""

    kind: str
    at: datetime


@dataclass(frozen=True)
class Reply:
    """What to do with the words just heard.

    ``say`` is fixed text to speak instead of asking the model; empty means
    pass the words on. ``hang_up`` means end the call after saying it.
    """

    say: str = ""
    hang_up: bool = False


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ComplianceGate:
    """One per call. Not safe to share between calls or threads."""

    policy: CompliancePolicy = field(default_factory=CompliancePolicy)
    now: Callable[[], datetime] = _utc_now
    state: GateState = "start"
    events: list[GateEvent] = field(default_factory=list)
    opted_out: bool = False
    _recording: bool = False
    _attempts: int = 0

    @property
    def may_record(self) -> bool:
        """True only while recording is permitted. Check before every write."""
        return self._recording and self.state != "ended"

    @property
    def ended(self) -> bool:
        return self.state == "ended"

    def opening_lines(self) -> list[str]:
        """The first things to say, in order. Call once, at the start of the call."""
        if self.state != "start":
            raise RuntimeError("the opening has already been given")
        p = self.policy
        lines = []
        if p.disclose_ai:
            lines.append(f"Hello, this is {p.agent_name}, an automated AI assistant for {p.business_name}.")
        if p.recording == "notice":
            lines.append("This call may be recorded. Say stop recording at any time and I will stop.")
            self._recording = True
            self.state = "open"
            self._log("recording_notice_given")
        elif p.recording == "explicit":
            lines.append("Is it all right if I record this call?")
            self.state = "asking"
            self._log("consent_asked")
        else:
            self.state = "open"
        if p.disclose_ai:
            self._log("ai_disclosed")
        return lines

    def hear(self, text: str) -> Reply:
        """Screen the caller's words before the model sees them."""
        if self.state == "start":
            raise RuntimeError("give the opening lines first")
        if self.state == "ended":
            return Reply(hang_up=True)
        if is_opt_out(text):
            return self._opt_out()
        if asks_if_ai(text):
            self._log("ai_question_answered")
            return Reply(f"Yes, I'm an automated AI assistant for {self.policy.business_name}, not a person.")
        if self.state == "asking":
            return self._consent_answer(text)
        if self._recording and objects_to_recording(text):
            return self._withdraw()
        return Reply()

    def _opt_out(self) -> Reply:
        self.opted_out = True
        self._recording = False
        self.state = "ended"
        self._log("opt_out")
        return Reply(
            "Understood. I will make sure you are not called again. Goodbye.",
            hang_up=True,
        )

    def _consent_answer(self, text: str) -> Reply:
        answer = classify_consent(text)
        if answer == "yes":
            self._recording = True
            self.state = "open"
            self._log("consent_given")
            return Reply("Thank you. How can I help?")
        if answer == "no":
            return self._refused()
        self._attempts += 1
        if self._attempts >= self.policy.max_consent_attempts:
            self._log("consent_unclear_treated_as_no")
            return self._refused()
        self._log("consent_unclear")
        return Reply("Sorry, I did not catch that. Is it all right if I record this call? Yes or no.")

    def _refused(self) -> Reply:
        self._recording = False
        self._log("consent_refused")
        if self.policy.end_call_if_recording_refused:
            self.state = "ended"
            return Reply("Understood. I cannot continue without recording. Goodbye.", hang_up=True)
        self.state = "open"
        return Reply("No problem, I will not record this call. How can I help?")

    def _withdraw(self) -> Reply:
        self._recording = False
        self._log("consent_withdrawn")
        if self.policy.end_call_if_recording_refused:
            self.state = "ended"
            return Reply("Understood. I have stopped recording. I cannot continue without it. Goodbye.", hang_up=True)
        return Reply("Understood. I have stopped recording. How can I help?")

    def _log(self, kind: str) -> None:
        self.events.append(GateEvent(kind, self.now()))


class ConsentGatedSink:
    """Pass finished turns to ``sink.on_turn`` only while the gate allows recording.

    Turns that are dropped are dropped for good, not held back. Wrap a
    :class:`~voice_agent_lab.calllog.CallRecorder` and give the wrapper's
    ``on_turn`` to the pipeline.
    """

    def __init__(self, gate: ComplianceGate, sink: object) -> None:
        self._gate = gate
        self._sink = sink
        self.dropped = 0

    def on_turn(self, turn: object) -> None:
        if self._gate.may_record:
            self._sink.on_turn(turn)  # type: ignore[attr-defined]
        else:
            self.dropped += 1

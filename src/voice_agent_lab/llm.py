"""Provider-independent streaming chat model.

A provider takes the conversation so far and returns an iterator of text
deltas: the reply, a few characters at a time, as the model produces it.
Feed the deltas to :func:`voice_agent_lab.chunker.speakable_chunks` so speech
synthesis can start on the first sentence while the rest is still being written.

Closing the iterator abandons the reply, which is what a pipeline does when the
caller interrupts.

:class:`FakeLLM` returns scripted replies, so a pipeline can be tested offline
and deterministically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Literal, Protocol, Sequence, runtime_checkable


class LLMError(Exception):
    """The model could not be reached, or its reply is incomplete or unreadable."""


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError(f"unknown role: {self.role!r}")


@runtime_checkable
class LLMProvider(Protocol):
    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield the reply as text deltas; ``LLMError`` if it cannot be completed."""


class FakeLLM:
    """Scripted provider: each request gets the next reply, one word at a time.

    ``requests`` records the messages of every call.
    """

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)
        self.requests: list[list[Message]] = []

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        self.requests.append(list(messages))
        if not self._replies:
            raise LLMError("FakeLLM has no replies left")
        pieces = re.findall(r"\s+|\S+\s*", self._replies.pop(0))
        return (piece for piece in pieces)

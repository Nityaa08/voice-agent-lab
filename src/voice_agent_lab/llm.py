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
from typing import Any, Iterator, Literal, Protocol, Sequence, runtime_checkable


class LLMError(Exception):
    """The model could not be reached, or its reply is incomplete or unreadable."""


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to run a tool: ``arguments`` is already parsed JSON.

    Models do not always write valid JSON. When the text could not be read as an
    object, ``arguments`` is empty and ``unparsed_arguments`` holds what was sent.
    """

    id: str
    name: str
    arguments: dict[str, Any]
    unparsed_arguments: str = ""


@dataclass(frozen=True)
class Message:
    """One turn of the conversation.

    An ``assistant`` message may carry the ``tool_calls`` the model made; the
    ``tool`` message that answers each one names it in ``tool_call_id``.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"unknown role: {self.role!r}")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool message needs the tool_call_id it answers")
        if self.role != "tool" and self.tool_call_id:
            raise ValueError("only a tool message has a tool_call_id")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only an assistant message has tool_calls")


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

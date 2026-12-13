"""Streaming replies from any server that speaks the Chat Completions protocol.

OpenAI defines the protocol and many hosted and self-hosted model servers accept
it, so one adapter covers them. Only the standard library is used.

It serves both interfaces: :meth:`ChatCompletionsLLM.stream` for plain replies,
and :meth:`ChatCompletionsLLM.stream_events` for a model that may ask for tools,
which :class:`~voice_agent_lab.tools.ToolUsingLLM` wraps.

A tool call arrives in pieces: the first carries the call's id and name, later
ones add to the argument text, and ``index`` says which call a piece belongs to.
Calls are released only once the server has said the reply is complete, so a
dropped or cut-off stream never runs a tool.

The API key is read from the ``LLM_API_KEY`` environment variable and is sent to
whatever ``base_url`` names, so set the two together. A server on this machine
needs no key.

Status: tested against a fake transport and a local HTTP server that send
messages written from OpenAI's API reference. It has not yet been run against a
real model server.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from http.client import HTTPException
from typing import Any, Callable, Iterator, Protocol, Sequence, Union

from ._http import StatusError, is_local, post, require_secure
from .llm import LLMError, Message, ToolCall
from .tools import ToolSpec


class Response(Protocol):
    def __iter__(self) -> Iterator[bytes]:
        """The response body, line by line."""

    def close(self) -> None: ...


# url, headers, body, timeout in seconds
Send = Callable[[str, "dict[str, str]", bytes, float], Response]


@dataclass(frozen=True)
class ChatCompletionsConfig:
    model: str
    base_url: str = "https://api.openai.com/v1"
    max_tokens: int | None = None  # cap on reply length
    # OpenAI deprecated "max_tokens" for "max_completion_tokens"; some servers
    # only know the old name.
    max_tokens_field: str = "max_completion_tokens"
    timeout_s: float = 10.0  # longest wait for the connection or the next data

    def __post_init__(self) -> None:
        require_secure(self.base_url)
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

    @property
    def is_local(self) -> bool:
        return is_local(self.base_url)

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


def _urllib_send(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> Response:
    try:
        return post(url, headers, body, timeout_s)
    except StatusError as error:
        raise LLMError(f"HTTP {error.code} from the model server: {error.detail}") from error


class ChatCompletionsLLM:
    def __init__(
        self,
        config: ChatCompletionsConfig,
        api_key: str | None = None,
        send: Send = _urllib_send,
    ) -> None:
        key = (api_key or os.environ.get("LLM_API_KEY") or "").strip()
        if not key and not config.is_local:
            raise LLMError("no API key: set the LLM_API_KEY environment variable")
        if not key.isprintable():
            raise LLMError("the API key contains control characters")
        self.config = config
        self._api_key = key
        self._send = send

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield text deltas. The request is made when iteration starts."""
        return _text_only(self.stream_events(messages, ()))

    def stream_events(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> Iterator[Union[str, ToolCall]]:
        """Yield text deltas as they arrive, then any tool calls the model made."""
        payload: dict = {
            "model": self.config.model,
            "stream": True,
            "messages": [_wire_message(m) for m in messages],
        }
        if tools:
            payload["tools"] = [_wire_tool(spec) for spec in tools]
        if self.config.max_tokens is not None:
            payload[self.config.max_tokens_field] = self.config.max_tokens
        return self._read(json.dumps(payload).encode())

    def _read(self, body: bytes) -> Iterator[Union[str, ToolCall]]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = self._send(self.config.url, headers, body, self.config.timeout_s)
        except (OSError, HTTPException) as error:
            raise LLMError(f"could not reach the model server: {error}") from error
        try:
            yield from _events(response)
        except (OSError, HTTPException) as error:
            raise LLMError(f"the reply stream failed: {error}") from error
        finally:
            response.close()


def _text_only(events: Iterator[Union[str, ToolCall]]) -> Iterator[str]:
    try:
        for event in events:
            if isinstance(event, ToolCall):
                raise LLMError("the model asked for a tool but no tools were offered")
            yield event
    finally:
        events.close()  # type: ignore[attr-defined]


def _wire_tool(spec: ToolSpec) -> dict[str, Any]:
    function = {"name": spec.name, "description": spec.description, "parameters": spec.parameters}
    return {"type": "function", "function": function}


def _wire_message(message: Message) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_call_id:
        wire["tool_call_id"] = message.tool_call_id
    if message.tool_calls:
        if not message.content:
            del wire["content"]  # optional when the message carries tool calls
        wire["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.unparsed_arguments or json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    return wire


@dataclass
class _PartialCall:
    id: str = ""
    name: str = ""
    arguments: str = ""

    def finish(self) -> ToolCall:
        if not self.id or not self.name:
            raise LLMError("the model server sent a tool call without an id or a name")
        try:
            arguments = json.loads(self.arguments or "{}", parse_constant=_reject)
        except (ValueError, RecursionError):
            arguments = None
        if not isinstance(arguments, dict):
            return ToolCall(self.id, self.name, {}, unparsed_arguments=self.arguments)
        return ToolCall(self.id, self.name, arguments)


def _reject(constant: str) -> None:
    raise ValueError(f"{constant} is not JSON")


def _add_pieces(calls: dict[int, _PartialCall], pieces: list) -> None:
    """Merge one chunk's ``delta.tool_calls`` into the calls built so far."""
    for piece in pieces:
        index = piece["index"]
        function = piece.get("function") or {}
        added = (piece.get("id"), function.get("name"), function.get("arguments"))
        if not isinstance(index, int) or not all(v is None or isinstance(v, str) for v in added):
            raise TypeError("unexpected type in a tool call")
        call = calls.setdefault(index, _PartialCall())
        call_id, name, arguments = added
        call.id = call_id or call.id
        call.name = name or call.name
        call.arguments += arguments or ""


def _events(lines: Response) -> Iterator[Union[str, ToolCall]]:
    """Read server-sent events until the reply is complete."""
    calls: dict[int, _PartialCall] = {}
    finish: str | None = None
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue  # blank separator, comment or another SSE field
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            if calls and finish is None:
                raise LLMError("the reply stream ended early")
            break
        content, finish_reason = _parse_chunk(data, calls)
        if content:
            yield content
        if finish_reason in ("stop", "tool_calls"):
            finish = finish_reason
        elif finish_reason:
            raise LLMError(f"the reply was cut off: finish_reason={finish_reason}")
    else:
        if finish is None:
            raise LLMError("the reply stream ended early")
    if finish == "tool_calls" and not calls:
        raise LLMError("the model server announced tool calls but sent none")
    finished = [calls[index].finish() for index in sorted(calls)]  # all valid before any is released
    yield from finished


def _parse_chunk(data: str, calls: dict[int, _PartialCall]) -> tuple[str | None, str | None]:
    """Return one chunk's text and finish reason, adding its tool call pieces to ``calls``."""
    try:
        chunk = json.loads(data)
        if error := chunk.get("error"):
            detail = error.get("message") if isinstance(error, dict) else error
            raise LLMError(f"the model server reported an error: {detail}")
        choices = chunk.get("choices")
        if not choices:
            return None, None  # for example a token-usage summary
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise TypeError("content is not text")
        _add_pieces(calls, delta.get("tool_calls") or [])
        return content, choices[0].get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as error:
        raise LLMError(f"unreadable chunk from the model server: {data[:200]!r}") from error

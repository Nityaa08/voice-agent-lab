"""Streaming replies from any server that speaks the Chat Completions protocol.

OpenAI defines the protocol and many hosted and self-hosted model servers accept
it, so one adapter covers them. Only the standard library is used.

The API key is read from the ``LLM_API_KEY`` environment variable and is sent to
whatever ``base_url`` names, so set the two together. A server on this machine
needs no key.

Status: tested against a fake transport and a local HTTP server that send the
documented messages. It has not yet been run against a real model server.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from http.client import HTTPException
from typing import Callable, Iterator, Protocol, Sequence
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .llm import LLMError, Message

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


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
        parts = urlsplit(self.base_url)
        if parts.scheme != "https" and not (parts.scheme == "http" and self.is_local):
            raise ValueError("base_url must use https (http is allowed only for localhost)")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

    @property
    def is_local(self) -> bool:
        return urlsplit(self.base_url).hostname in _LOCAL_HOSTS

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


class _NoRedirect(HTTPRedirectHandler):
    """A redirect would carry the key to another address, so treat it as an error."""

    def redirect_request(self, *args, **kwargs):
        return None


def _urllib_send(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> Response:
    handlers: list = [_NoRedirect()]
    if urlsplit(url).hostname in _LOCAL_HOSTS:
        handlers.append(ProxyHandler({}))  # never route local traffic through a proxy
    request = Request(url, data=body, headers=headers, method="POST")
    try:
        return build_opener(*handlers).open(request, timeout=timeout_s)
    except HTTPError as error:
        with error:
            detail = error.read(500).decode("utf-8", "replace")
        raise LLMError(f"HTTP {error.code} from the model server: {detail}") from error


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
        payload: dict = {
            "model": self.config.model,
            "stream": True,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if self.config.max_tokens is not None:
            payload[self.config.max_tokens_field] = self.config.max_tokens
        return self._read(json.dumps(payload).encode())

    def _read(self, body: bytes) -> Iterator[str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            response = self._send(self.config.url, headers, body, self.config.timeout_s)
        except (OSError, HTTPException) as error:
            raise LLMError(f"could not reach the model server: {error}") from error
        try:
            yield from _deltas(response)
        except (OSError, HTTPException) as error:
            raise LLMError(f"the reply stream failed: {error}") from error
        finally:
            response.close()


def _deltas(lines: Response) -> Iterator[str]:
    """Read server-sent events until the reply is complete."""
    finished = False
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue  # blank separator, comment or another SSE field
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        content, finish_reason = _parse_chunk(data)
        if content:
            yield content
        if finish_reason == "stop":
            finished = True
        elif finish_reason:
            raise LLMError(f"the reply was cut off: finish_reason={finish_reason}")
    if not finished:
        raise LLMError("the reply stream ended early")


def _parse_chunk(data: str) -> tuple[str | None, str | None]:
    """Return one chunk's text and finish reason."""
    try:
        chunk = json.loads(data)
        if error := chunk.get("error"):
            detail = error.get("message") if isinstance(error, dict) else error
            raise LLMError(f"the model server reported an error: {detail}")
        choices = chunk.get("choices")
        if not choices:
            return None, None  # for example a token-usage summary
        content = (choices[0].get("delta") or {}).get("content")
        if content is not None and not isinstance(content, str):
            raise TypeError("content is not text")
        return content, choices[0].get("finish_reason")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise LLMError(f"unreadable chunk from the model server: {data[:200]!r}") from error

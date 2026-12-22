"""Optional live model reply for the web service. Off unless fully configured.

The public demo uses fake providers only. This module adds one extra endpoint,
``POST /api/live-chat``, that sends a short text to a real chat model and returns
the reply. It exists only when *every* one of these environment variables is set
and valid; otherwise :func:`LiveConfig.from_env` returns ``None`` and the route
is not registered at all (the request gets a plain 404):

``LIVE_MODE=1``           explicit opt-in
``LIVE_ACCESS_TOKEN``     at least 32 characters; every request must send it as
                          ``Authorization: Bearer <token>``
``LLM_API_KEY``           the model provider's key (read by the adapter)
``LLM_MODEL``             the model name
``LLM_BASE_URL``          optional; defaults to the OpenAI endpoint
``LIVE_MAX_REQUESTS_PER_DAY``  hard cap per process and UTC day (default 50)

Per request: the text is capped at :data:`MAX_TEXT_CHARS`, the reply at
``max_tokens`` tokens and :data:`MAX_REPLY_CHARS` characters, and the call at a
short timeout. The key and the token are never logged, echoed or returned.

Status: tested with a fake model transport only. No call to a real provider has
been made.
"""

from __future__ import annotations

import datetime
import hmac
import json
import threading
from dataclasses import dataclass
from typing import Callable, Mapping

from .chat_completions import ChatCompletionsConfig, ChatCompletionsLLM, Send
from .llm import LLMError, Message

MIN_TOKEN_CHARS = 32
MAX_TEXT_CHARS = 280
MAX_REPLY_CHARS = 600
MAX_TOKENS = 120
TIMEOUT_S = 8.0
DEFAULT_DAILY_CAP = 50
MAX_DAILY_CAP = 1000
SYSTEM_PROMPT = (
    "You are a phone assistant in a demo. Answer in one or two short spoken sentences."
)


class LiveError(Exception):
    """A live request failed; ``status`` and ``message`` go back to the client."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class LiveConfig:
    token: str
    model: str
    base_url: str
    daily_cap: int

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "LiveConfig | None":
        """The configuration, or ``None`` (live mode off) if anything is missing or invalid."""
        if environ.get("LIVE_MODE", "") != "1":
            return None
        token = environ.get("LIVE_ACCESS_TOKEN", "")
        if len(token) < MIN_TOKEN_CHARS or not token.isascii() or not token.isprintable():
            return None
        if not environ.get("LLM_API_KEY", "").strip():
            return None
        model = environ.get("LLM_MODEL", "").strip()
        if not model:
            return None
        try:
            cap = int(environ.get("LIVE_MAX_REQUESTS_PER_DAY", str(DEFAULT_DAILY_CAP)))
        except ValueError:
            return None
        if not 1 <= cap <= MAX_DAILY_CAP:
            return None
        base_url = environ.get("LLM_BASE_URL", "").strip() or "https://api.openai.com/v1"
        try:
            ChatCompletionsConfig(model=model, base_url=base_url)  # rejects insecure URLs
        except ValueError:
            return None
        return cls(token=token, model=model, base_url=base_url, daily_cap=cap)

    def __repr__(self) -> str:  # never show the token
        return f"LiveConfig(model={self.model!r}, daily_cap={self.daily_cap})"


class LiveChat:
    def __init__(
        self,
        config: LiveConfig,
        environ: Mapping[str, str],
        send: Send | None = None,
        today: Callable[[], datetime.date] = lambda: datetime.datetime.now(
            datetime.timezone.utc
        ).date(),
    ) -> None:
        self._config = config
        self._today = today
        self._lock = threading.Lock()
        self._day = today()
        self._used = 0
        llm_config = ChatCompletionsConfig(
            model=config.model,
            base_url=config.base_url,
            max_tokens=MAX_TOKENS,
            timeout_s=TIMEOUT_S,
        )
        kwargs = {"send": send} if send is not None else {}
        self._llm = ChatCompletionsLLM(
            llm_config, api_key=environ.get("LLM_API_KEY", ""), **kwargs
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "LiveChat | None":
        config = LiveConfig.from_env(environ)
        if config is None:
            return None
        try:
            return cls(config, environ)
        except (LLMError, ValueError):
            return None

    def authorized(self, header: str) -> bool:
        scheme, _, supplied = header.partition(" ")
        if scheme != "Bearer":
            return False
        return hmac.compare_digest(supplied.encode("utf-8"), self._config.token.encode("utf-8"))

    @staticmethod
    def parse(raw: bytes) -> str:
        try:
            body = json.loads(raw.decode("utf-8"), parse_constant=_reject)
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise LiveError(400, "body must be a JSON object") from None
        if not isinstance(body, dict) or set(body) != {"text"}:
            raise LiveError(400, 'body must be {"text": "..."}')
        text = body["text"]
        if not isinstance(text, str) or not text.strip():
            raise LiveError(400, "text must be a non-empty string")
        if len(text) > MAX_TEXT_CHARS:
            raise LiveError(400, f"text is limited to {MAX_TEXT_CHARS} characters")
        if any(ord(c) < 32 and c not in "\n\t" for c in text):
            raise LiveError(400, "text contains control characters")
        return text.strip()

    def reply(self, text: str) -> dict:
        """Reserve one of today's requests, ask the model, return a capped reply."""
        with self._lock:
            today = self._today()
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self._config.daily_cap:
                raise LiveError(429, "daily limit reached")
            self._used += 1  # counted before the call, so failures cost budget too
            remaining = self._config.daily_cap - self._used
        messages = [Message("system", SYSTEM_PROMPT), Message("user", text)]
        try:
            reply = "".join(self._llm.stream(messages))
        except LLMError:
            raise LiveError(502, "the model is unavailable") from None
        return {"reply": reply.strip()[:MAX_REPLY_CHARS], "remaining_today": remaining}


def _reject(name: str) -> None:
    raise ValueError(name)

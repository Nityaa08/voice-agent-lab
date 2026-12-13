"""Let the model call functions during a call, without leaving the caller in silence.

A tool is an ordinary Python function with a name, a description and a JSON
schema for its arguments. When the model asks for one, :class:`ToolRegistry`
checks the arguments, runs the function in a worker thread and enforces a time
limit. A failure, a timeout or a bad argument never raises into the call: it
comes back as a short result that the model can read and talk about.

:class:`ToolUsingLLM` wraps a tool-capable model so that it still looks like an
:class:`~voice_agent_lab.llm.LLMProvider`: a stream of text deltas. The pipeline
needs no changes. Between the model's request and the tool's answer there is
nothing to say, so if the tool is still running after ``filler_after_s`` seconds
the wrapper yields a filler phrase ("One moment.") that is spoken meanwhile.

Known limits:

* A tool that times out is not stopped, because a thread cannot be killed. It
  may still finish later and change something. Tools with side effects should be
  safe to repeat, or check for a repeat themselves.
* The same applies when the caller interrupts the reply.
* Filler is skipped when the model has already spoken in that round, so a model
  that says "Let me check." is not followed by a second "One moment."
* Argument checking covers only ``type``, ``enum``, ``required`` and unknown
  names, not the whole of JSON Schema.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Protocol, Sequence, Union, runtime_checkable

from .llm import LLMError, Message, ToolCall

# The names the Chat Completions protocol accepts for a function.
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


@dataclass(frozen=True)
class ToolSpec:
    """What the model is told about a tool."""

    name: str
    description: str
    parameters: dict[str, Any]  # {"type": "object", "properties": {...}, "required": [...]}
    timeout_s: float = 5.0
    filler: str = "One moment."

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise ValueError("a tool name is 1 to 64 ASCII letters, digits, underscores or hyphens")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.parameters.get("type") != "object":
            raise ValueError("parameters must describe an object")


@dataclass(frozen=True)
class ToolResult:
    """The outcome of one call. ``content`` is what the model reads."""

    call_id: str
    name: str
    ok: bool
    content: str
    error: str = ""  # for logs: "timeout", "failed", "unknown_tool" or "bad_arguments"
    duration_s: float = 0.0


@runtime_checkable
class ToolLLMProvider(Protocol):
    """A model that may answer with text or ask for tools, in any order."""

    def stream_events(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> Iterator[Union[str, ToolCall]]:
        """Yield text deltas and tool calls; ``LLMError`` if the reply cannot be completed."""


def check_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> str | None:
    """Return what is wrong with ``arguments``, or ``None`` if they fit the schema."""
    properties: dict[str, Any] = spec.parameters.get("properties", {})
    for name in spec.parameters.get("required", []):
        if name not in arguments:
            return f"missing argument {name!r}"
    for name, value in arguments.items():
        if name not in properties:
            return f"unknown argument {name!r}"
        wanted = properties[name].get("type")
        allowed = _TYPES.get(wanted, ()) if wanted else ()
        if allowed and (not isinstance(value, allowed) or (wanted != "boolean" and isinstance(value, bool))):
            return f"argument {name!r} must be {wanted}"
        options = properties[name].get("enum")
        if options is not None and value not in options:
            return f"argument {name!r} must be one of {options}"
    return None


class ToolRun:
    """A call in progress. Created by :meth:`ToolRegistry.start`."""

    def __init__(self, call: ToolCall, spec: ToolSpec | None, func: Callable[..., Any] | None,
                 max_chars: int, clock: Callable[[], float]) -> None:
        self.call, self.spec = call, spec
        self._max_chars, self._clock = max_chars, clock
        self._started = clock()
        self._done = threading.Event()
        self._outcome: ToolResult | None = None
        if spec is None or func is None:
            self._finish(False, "that tool does not exist", "unknown_tool")
        elif call.unparsed_arguments:
            self._finish(False, "the arguments were not a JSON object", "bad_arguments")
        elif (problem := check_arguments(spec, call.arguments)) is not None:
            self._finish(False, problem, "bad_arguments")
        else:
            threading.Thread(target=self._work, args=(func,), daemon=True).start()

    @property
    def filler(self) -> str:
        return self.spec.filler if self.spec else ""

    def wait(self, seconds: float) -> bool:
        """Wait up to ``seconds`` for the call to finish; True if it has."""
        return self._done.wait(max(seconds, 0))

    def result(self) -> ToolResult:
        """Block until the call finishes or its time limit passes."""
        if self.spec is not None and not self._done.is_set():
            left = self.spec.timeout_s - (self._clock() - self._started)
            if not self._done.wait(max(left, 0)):
                self._finish(False, "the tool did not answer in time", "timeout")
        assert self._outcome is not None
        return self._outcome

    def _work(self, func: Callable[..., Any]) -> None:
        try:
            value = func(**self.call.arguments)
            text = value if isinstance(value, str) else json.dumps(value, default=str)
        except Exception:  # the details stay out of the model's reach and the caller's ears
            self._finish(False, "the tool failed", "failed")
        else:
            self._finish(True, text[: self._max_chars])

    def _finish(self, ok: bool, content: str, error: str = "") -> None:
        if self._outcome is None:  # the first outcome wins: a late result after a timeout is dropped
            self._outcome = ToolResult(
                self.call.id, self.call.name, ok, content, error, self._clock() - self._started
            )
            self._done.set()


class ToolRegistry:
    """The tools a call may use."""

    def __init__(self, max_result_chars: int = 2_000, clock: Callable[[], float] = time.monotonic) -> None:
        if max_result_chars <= 0:
            raise ValueError("max_result_chars must be positive")
        self._tools: dict[str, tuple[ToolSpec, Callable[..., Any]]] = {}
        self._max_chars, self._clock = max_result_chars, clock

    @property
    def specs(self) -> list[ToolSpec]:
        return [spec for spec, _ in self._tools.values()]

    def register(self, spec: ToolSpec, func: Callable[..., Any]) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._tools[spec.name] = (spec, func)

    def start(self, call: ToolCall) -> ToolRun:
        spec, func = self._tools.get(call.name, (None, None))
        return ToolRun(call, spec, func, self._max_chars, self._clock)

    def run(self, call: ToolCall) -> ToolResult:
        return self.start(call).result()


class ToolUsingLLM:
    """An :class:`~voice_agent_lab.llm.LLMProvider` that runs tools for the model.

    Each round streams the model's text. If the model asked for tools they are
    started together, their results are added to the conversation and the model
    is asked again, up to ``max_rounds`` times. Only text reaches the caller.
    """

    def __init__(
        self,
        model: ToolLLMProvider,
        registry: ToolRegistry,
        filler_after_s: float = 0.7,
        max_rounds: int = 3,
    ) -> None:
        if filler_after_s < 0 or max_rounds <= 0:
            raise ValueError("filler_after_s must not be negative and max_rounds must be positive")
        self._model, self._registry = model, registry
        self.filler_after_s, self.max_rounds = filler_after_s, max_rounds
        self.results: list[ToolResult] = []  # every call made, for logs and tests

    def stream(self, messages: Sequence[Message]) -> Iterator[str]:
        conversation = list(messages)
        for round_number in range(self.max_rounds + 1):
            text: list[str] = []
            calls: list[ToolCall] = []
            events = self._model.stream_events(conversation, self._registry.specs)
            try:
                for event in events:
                    if isinstance(event, str):
                        text.append(event)
                        yield event
                    else:
                        calls.append(event)
            finally:
                getattr(events, "close", lambda: None)()
            if not calls:
                return
            if round_number == self.max_rounds:
                raise LLMError("the model kept asking for tools")
            runs = [self._registry.start(call) for call in calls]
            said = "".join(text)
            if said.strip():
                if not said[-1].isspace():
                    yield "\n"  # ends the phrase, so it is spoken now and not after the tools
            else:
                filler = self._filler_if_slow(runs)
                if filler:
                    yield filler
            results = [run.result() for run in runs]
            self.results.extend(results)
            conversation.append(Message("assistant", said, tool_calls=tuple(calls)))
            conversation += [Message("tool", r.content, tool_call_id=r.call_id) for r in results]

    def _filler_if_slow(self, runs: list[ToolRun]) -> str:
        """Wait a little; if any call is still running, return its filler phrase."""
        deadline = time.monotonic() + self.filler_after_s
        for run in runs:
            if not run.wait(deadline - time.monotonic()):
                return (run.filler + " ") if run.filler else ""
        return ""


class FakeToolLLM:
    """Scripted tool-capable model: each request gets the next round of events.

    A round is a list of text pieces and :class:`ToolCall` objects. ``requests``
    records the messages of every call, so a test can check what the model was
    shown, including the tool results.
    """

    def __init__(self, rounds: Sequence[Sequence[Union[str, ToolCall]]]) -> None:
        self._rounds = [list(r) for r in rounds]
        self.requests: list[list[Message]] = []

    def stream_events(
        self, messages: Sequence[Message], tools: Sequence[ToolSpec]
    ) -> Iterator[Union[str, ToolCall]]:
        self.requests.append(list(messages))
        if not self._rounds:
            raise LLMError("FakeToolLLM has no rounds left")
        return iter(self._rounds.pop(0))

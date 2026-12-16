"""Run the voice server as a process, configured from the environment.

::

    python -m voice_agent_lab.service              # serve until SIGTERM
    python -m voice_agent_lab.service healthcheck  # exit 0 if a local server answers

=====================  ========  =============================================
Variable               Default   Meaning
=====================  ========  =============================================
VOICE_AUTH_TOKEN       required  callers send ``Authorization: Bearer <token>``;
                                 at least 16 characters
VOICE_PROVIDERS        live      ``live`` uses Deepgram and a Chat Completions
                                 server; ``fake`` needs no keys
DEEPGRAM_API_KEY       --        live only
LLM_MODEL              --        live only
LLM_API_KEY            --        live only; not needed for a local server
LLM_BASE_URL           OpenAI    live only; HTTPS unless on this machine
VOICE_HOST             127.0.0.1  address to listen on (the image sets 0.0.0.0)
PORT                   8080      port to listen on
VOICE_MAX_CALLS        20        calls beyond this are refused
VOICE_DRAIN_TIMEOUT_S  25        how long shutdown waits for calls to finish
VOICE_REVISION         unknown   reported by ``/healthz``
=====================  ========  =============================================

It serves over :mod:`voice_agent_lab.wsio`, so the image needs no server
package. Put it behind a proxy that ends TLS. Calls are not recorded.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import math
import os
import signal
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Mapping

from . import wsio
from .chat_completions import ChatCompletionsConfig, ChatCompletionsLLM
from .deepgram import DeepgramSTT
from .deepgram_tts import DeepgramTTS
from .lifecycle import CallGate
from .llm import FakeLLM
from .server import ServerConfig, create_app, require_token
from .simulate import Agent
from .stt import FakeSTT
from .tts import FakeTTS

logger = logging.getLogger(__name__)

MIN_TOKEN_LENGTH = 16
_FAKE_TURNS = 100  # exchanges a fake call can hold before its script runs out


class SettingsError(ValueError):
    """A variable is missing or unusable. The message never holds its value."""


@dataclass(frozen=True)
class Settings:
    auth_token: str = field(repr=False)
    providers: str = "live"
    host: str = "127.0.0.1"
    port: int = 8080
    max_calls: int = 20
    drain_timeout_s: float = 25.0
    revision: str = "unknown"
    deepgram_api_key: str = field(default="", repr=False)
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = ""
    llm_base_url: str = ChatCompletionsConfig.base_url

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        def get(name: str, default: str = "") -> str:
            return env.get(name, "").strip() or default

        def number(name: str, default: float, kind: type, low: float, high: float):
            try:
                value = kind(get(name, str(default)))
            except ValueError:
                value = None
            if value is None or not low <= value <= high:  # NaN fails this too
                raise SettingsError(f"{name} must be a number from {low} to {high}")
            return value

        token = get("VOICE_AUTH_TOKEN")
        if len(token) < MIN_TOKEN_LENGTH:
            raise SettingsError(f"VOICE_AUTH_TOKEN must be set, {MIN_TOKEN_LENGTH} characters or more")
        providers = get("VOICE_PROVIDERS", "live")
        if providers not in ("live", "fake"):
            raise SettingsError("VOICE_PROVIDERS must be 'live' or 'fake'")
        settings = cls(
            auth_token=token,
            providers=providers,
            host=get("VOICE_HOST", cls.host),
            port=number("PORT", cls.port, int, 0, 65_535),
            max_calls=number("VOICE_MAX_CALLS", cls.max_calls, int, 1, 10_000),
            drain_timeout_s=number("VOICE_DRAIN_TIMEOUT_S", cls.drain_timeout_s, float, 0, math.inf),
            revision=get("VOICE_REVISION", cls.revision),
            deepgram_api_key=get("DEEPGRAM_API_KEY"),
            llm_api_key=get("LLM_API_KEY"),
            llm_model=get("LLM_MODEL"),
            llm_base_url=get("LLM_BASE_URL", cls.llm_base_url),
        )
        if providers == "live":
            settings._check_live()
        return settings

    def _check_live(self) -> None:
        for name, value in (("DEEPGRAM_API_KEY", self.deepgram_api_key), ("LLM_MODEL", self.llm_model)):
            if not value:
                raise SettingsError(f"{name} must be set for live providers")
        try:
            config = ChatCompletionsConfig(model=self.llm_model, base_url=self.llm_base_url)
        except ValueError:
            raise SettingsError("LLM_BASE_URL must use HTTPS, or be on this machine") from None
        if not self.llm_api_key and not config.is_local:
            raise SettingsError("LLM_API_KEY must be set unless LLM_BASE_URL is on this machine")


def _installed(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def build_agent_factory(
    settings: Settings, installed: Callable[[str], bool] = _installed
) -> Callable[[], Agent]:
    """Fresh providers for each call. Problems surface here, not on the first call."""
    if settings.providers == "fake":
        return lambda: Agent(
            FakeSTT(["where is my order"] * _FAKE_TURNS),
            FakeLLM(["It ships today."] * _FAKE_TURNS),
            FakeTTS(),
        )
    if not installed("websockets"):
        raise SettingsError("live speech-to-text needs the 'deepgram' extra installed")
    config = ChatCompletionsConfig(model=settings.llm_model, base_url=settings.llm_base_url)

    def live() -> Agent:
        return Agent(
            DeepgramSTT(api_key=settings.deepgram_api_key),
            ChatCompletionsLLM(config, api_key=settings.llm_api_key),
            DeepgramTTS(api_key=settings.deepgram_api_key),
        )

    live()  # a key the providers reject should stop the deploy
    return live


async def run_service(
    settings: Settings,
    stop: asyncio.Event,
    on_listening: Callable[[int], None] | None = None,
) -> int:
    """Serve until ``stop`` is set, then drain. Returns the number of calls cut."""
    agent_factory = build_agent_factory(settings)
    # one thread per call for blocking speech-to-text; the default pool is small
    executor = ThreadPoolExecutor(settings.max_calls, thread_name_prefix="stt")
    try:
        app = create_app(
            agent_factory,
            authorize=require_token(settings.auth_token),
            config=ServerConfig(),
            executor=executor,
        )
        gate = CallGate(app, max_calls=settings.max_calls, revision=settings.revision)
        server = await wsio.serve(gate, settings.host, settings.port, plain_http=True)
        try:
            port = server.sockets[0].getsockname()[1]
            logger.info("listening on %s:%d with %s providers", settings.host, port, settings.providers)
            if on_listening:
                on_listening(port)
            await stop.wait()
            logger.info("stopping: %d calls in progress", gate.active_calls)
            # keep listening meanwhile, so that probes get an answer
            cut = await gate.drain(settings.drain_timeout_s)
            logger.info("stopped: %d calls cut off", cut)
            return cut
        finally:
            server.close()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def healthcheck(port: int, timeout_s: float = 2.0) -> None:
    """Raise unless a server on this machine answers ``/healthz`` with 200."""
    # no proxy: the server is on this machine
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=timeout_s):
        pass


async def _serve_until_signalled(settings: Settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for number in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(number, stop.set)
        except NotImplementedError:  # Windows: Ctrl+C stops without draining
            pass
    await run_service(settings, stop)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["healthcheck"]:
        try:
            healthcheck(int(os.environ.get("PORT") or Settings.port))
        except (OSError, ValueError) as error:
            print(f"unhealthy: {error}", file=sys.stderr)
            return 1
        return 0
    if argv:
        print("usage: python -m voice_agent_lab.service [healthcheck]", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(_serve_until_signalled(Settings.from_env(os.environ)))
    except SettingsError as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

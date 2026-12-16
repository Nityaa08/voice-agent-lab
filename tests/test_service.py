"""The deployable server: settings from the environment, startup and shutdown."""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import pytest

from voice_agent_lab import smoke
from voice_agent_lab.service import (
    Settings,
    SettingsError,
    build_agent_factory,
    healthcheck,
    run_service,
)
from voice_agent_lab.wsio import WebSocketError, connect

TOKEN = "a-test-token-of-enough-length"
FAKE = {"VOICE_AUTH_TOKEN": TOKEN, "VOICE_PROVIDERS": "fake", "PORT": "0", "VOICE_HOST": "127.0.0.1"}
LIVE = {"VOICE_AUTH_TOKEN": TOKEN, "DEEPGRAM_API_KEY": "dg-key", "LLM_API_KEY": "llm-key", "LLM_MODEL": "some-model"}


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 20))


def test_defaults_suit_a_container_and_real_providers():
    settings = Settings.from_env(LIVE)
    assert (settings.providers, settings.host, settings.port) == ("live", "127.0.0.1", 8080)
    assert (settings.max_calls, settings.drain_timeout_s, settings.revision) == (20, 25.0, "unknown")


def test_printing_the_settings_shows_no_secret():
    shown = repr(Settings.from_env(LIVE))
    assert TOKEN not in shown and "dg-key" not in shown and "llm-key" not in shown


@pytest.mark.parametrize(
    "change, named",
    [
        ({"VOICE_AUTH_TOKEN": ""}, "VOICE_AUTH_TOKEN"),
        ({"VOICE_AUTH_TOKEN": "short"}, "VOICE_AUTH_TOKEN"),
        ({"PORT": "eighty"}, "PORT"),
        ({"PORT": "70000"}, "PORT"),
        ({"VOICE_MAX_CALLS": "0"}, "VOICE_MAX_CALLS"),
        ({"VOICE_DRAIN_TIMEOUT_S": "-1"}, "VOICE_DRAIN_TIMEOUT_S"),
        ({"VOICE_DRAIN_TIMEOUT_S": "nan"}, "VOICE_DRAIN_TIMEOUT_S"),
        ({"VOICE_PROVIDERS": "demo"}, "VOICE_PROVIDERS"),
        ({"DEEPGRAM_API_KEY": " "}, "DEEPGRAM_API_KEY"),
        ({"LLM_MODEL": ""}, "LLM_MODEL"),
        ({"LLM_API_KEY": ""}, "LLM_API_KEY"),
        ({"LLM_BASE_URL": "http://example.com/v1"}, "LLM_BASE_URL"),
    ],
)
def test_a_bad_setting_is_named_and_its_value_is_not_shown(change, named):
    with pytest.raises(SettingsError, match=named) as error:
        Settings.from_env({**LIVE, **change})
    assert "short" not in str(error.value) or named != "VOICE_AUTH_TOKEN"


def test_a_local_model_server_needs_no_key():
    settings = Settings.from_env({**LIVE, "LLM_API_KEY": "", "LLM_BASE_URL": "http://localhost:11434/v1"})
    assert settings.llm_base_url == "http://localhost:11434/v1"


def test_live_providers_are_built_from_the_settings_not_the_process_environment(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    agent = build_agent_factory(Settings.from_env(LIVE), installed=lambda name: True)()
    assert agent.llm.config.model == "some-model"


def test_live_providers_without_the_websocket_package_fail_at_startup():
    with pytest.raises(SettingsError, match="deepgram"):
        build_agent_factory(Settings.from_env(LIVE), installed=lambda name: False)


async def started(env):
    stop, listening = asyncio.Event(), asyncio.get_running_loop().create_future()
    service = asyncio.create_task(run_service(Settings.from_env(env), stop, listening.set_result))
    await asyncio.wait([listening, service], return_when=asyncio.FIRST_COMPLETED)
    if service.done():
        service.result()
    return service, stop, listening.result()


def test_a_running_service_passes_the_smoke_test():
    async def go():
        service, stop, port = await started({**FAKE, "VOICE_REVISION": "abc123"})
        report = await smoke.check(f"ws://127.0.0.1:{port}/", TOKEN, expect_revision="abc123")
        await asyncio.to_thread(healthcheck, port)
        stop.set()
        return report, await service

    report, cut = run(go())
    assert report.revision == "abc123" and report.audio_bytes > 0
    assert cut == 0


def test_the_smoke_test_can_skip_the_call_so_that_it_costs_nothing():
    async def go():
        service, stop, port = await started(FAKE)
        report = await smoke.check(f"ws://127.0.0.1:{port}/", TOKEN, speak=False)
        stop.set()
        await service
        return report

    assert run(go()).audio_bytes == 0


@pytest.mark.parametrize(
    "token, revision, message",
    [("x" * 20, None, "refused"), (TOKEN, "new-build", "revision")],
)
def test_the_smoke_test_fails_on_a_wrong_token_or_an_old_revision(token, revision, message):
    async def go():
        service, stop, port = await started(FAKE)
        try:
            with pytest.raises(smoke.SmokeError, match=message):
                await smoke.check(f"ws://127.0.0.1:{port}/", token, expect_revision=revision)
        finally:
            stop.set()
            await service

    run(go())


def test_stopping_lets_no_new_call_in_and_cuts_the_one_that_overstays():
    async def go():
        service, stop, port = await started({**FAKE, "VOICE_DRAIN_TIMEOUT_S": "0.3"})
        url, headers = f"ws://127.0.0.1:{port}/", {"Authorization": f"Bearer {TOKEN}"}
        call = await connect(url, headers=headers)
        assert json.loads(await call.recv())["type"] == "ready"
        stop.set()
        await asyncio.sleep(0.05)
        with pytest.raises(WebSocketError, match="403"):
            await connect(url, headers=headers)
        while await call.recv() is not None:
            pass
        await call.close()
        return await service, call.close_code, port

    cut, code, port = run(go())
    assert (cut, code) == (1, 1012)
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1).close()


def test_healthcheck_fails_when_nothing_is_listening():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(urllib.error.URLError):
        healthcheck(port)


def test_the_process_exits_cleanly_on_sigterm():
    if sys.platform == "win32":
        pytest.skip("SIGTERM is delivered differently on Windows")
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, **FAKE, "PYTHONPATH": source}
    process = subprocess.Popen(
        [sys.executable, "-m", "voice_agent_lab.service"],
        env=env, stderr=subprocess.PIPE, text=True,
    )
    try:
        line = process.stderr.readline()  # "listening on ..." comes first
        assert "listening" in line, line
        process.send_signal(signal.SIGTERM)
        _, rest = process.communicate(timeout=15)
    finally:
        process.kill()
    assert process.returncode == 0, rest
    assert TOKEN not in line + rest


def test_the_process_refuses_to_start_without_a_token():
    source = str(Path(__file__).resolve().parents[1] / "src")
    env = {"PYTHONPATH": source, "PATH": os.environ.get("PATH", "")}
    done = subprocess.run(
        [sys.executable, "-m", "voice_agent_lab.service"],
        env=env, capture_output=True, text=True, timeout=15,
    )
    assert done.returncode == 2 and "VOICE_AUTH_TOKEN" in done.stderr

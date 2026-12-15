import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from voice_agent_lab import (
    Agent,
    CallerTurn,
    FakeLLM,
    FakeSTT,
    FakeTTS,
    Scenario,
    StageStats,
    simulate_call,
)
from voice_agent_lab.loadtest import (
    LoadLimits,
    LoadResult,
    ProviderDelays,
    RememberingTTS,
    delayed_agent,
    format_results,
    main,
    run_load,
    sweep,
)

SCENARIO = Scenario("status", (CallerTurn("where is my order", expect=("ships today",)),))
NO_DELAYS = ProviderDelays(stt_ms=0, llm_ms=0, tts_ms=0)


def fake_agent() -> Agent:
    return Agent(FakeSTT(["where is my order"]), FakeLLM(["It ships today."]), FakeTTS(ms_per_char=10))


def slow_stt_agent() -> Agent:
    return delayed_agent(fake_agent(), ProviderDelays(stt_ms=80, llm_ms=0, tts_ms=0))


def short_voice():
    return RememberingTTS(FakeTTS(ms_per_char=20))  # a quicker caller


def load(*args, **kwargs):
    return asyncio.run(run_load(*args, voice=short_voice(), **kwargs))


class ThreadRecordingSTT:
    def __init__(self):
        self.threads = []

    def open_stream(self, sample_rate):
        inner = FakeSTT(["where is my order"]).open_stream(sample_rate)
        threads = self.threads

        class Stream:
            send_audio = inner.send_audio

            def finalize(self):
                threads.append(threading.current_thread().name)
                return inner.finalize()

            def close(self):
                threads.append(threading.current_thread().name)
                return inner.close()

        threads.append(threading.current_thread().name)
        return Stream()


def test_blocking_speech_to_text_work_runs_on_the_given_executor():
    stt = ThreadRecordingSTT()
    agent = Agent(stt, FakeLLM(["It ships today."]), FakeTTS(ms_per_char=10))
    with ThreadPoolExecutor(2, thread_name_prefix="speech") as executor:
        record = asyncio.run(simulate_call(SCENARIO, agent, speed=4, executor=executor))
    assert record.error is None
    assert len(stt.threads) == 3  # open, finalize, close
    assert all(name.startswith("speech") for name in stt.threads)


def test_every_call_is_run_and_timed():
    result = load(SCENARIO, fake_agent, 5, ramp_s=0.1)
    assert result.calls == 5
    assert result.failures == ()
    assert result.stages["total"].count == 5
    assert result.loop_lag.count > 0
    assert result.wall_s > 0 and result.cpu_s > 0
    assert result.peak_threads >= 1


def test_a_failed_call_is_counted_and_explained():
    def broken() -> Agent:
        return Agent(FakeSTT(["where is my order"]), FakeLLM([]), FakeTTS())

    result = load(SCENARIO, broken, 2, ramp_s=0)
    assert len(result.failures) == 2
    assert "response_failed" in result.failures[0]


def test_calls_queue_for_speech_to_text_when_the_executor_is_too_small():
    def stt_p95(workers):
        with ThreadPoolExecutor(workers) as executor:
            result = load(SCENARIO, slow_stt_agent, 8, ramp_s=0, executor=executor)
        assert result.failures == ()
        return result.stages["stt"].p95

    # eight finalizes of 80 ms: one after another, or all at once
    assert stt_p95(1) > 400
    assert stt_p95(8) < 250


def test_delayed_providers_take_at_least_the_given_time():
    agent = delayed_agent(fake_agent(), ProviderDelays(stt_ms=60, llm_ms=70, tts_ms=80))
    result = load(SCENARIO, lambda: agent, 1)
    assert result.stages["stt"].p50 >= 60
    assert result.stages["llm_first_token"].p50 >= 70
    assert result.stages["tts_first_audio"].p50 >= 80


def test_remembering_tts_synthesises_each_text_once():
    inner = FakeTTS()
    tts = RememberingTTS(inner)
    first = list(tts.synthesize("hello", 8000))
    assert list(tts.synthesize("hello", 8000)) == first
    assert inner.requests == ["hello"]
    list(tts.synthesize("hello", 16000))
    assert inner.requests == ["hello", "hello"]


@pytest.mark.parametrize("kwargs", [{"calls": 0}, {"calls": 1, "ramp_s": -1}])
def test_bad_load_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        load(SCENARIO, fake_agent, **kwargs)


def test_negative_delays_and_limits_are_refused():
    with pytest.raises(ValueError):
        ProviderDelays(stt_ms=-1)
    with pytest.raises(ValueError):
        LoadLimits(max_p95_total_ms=0)


def make_result(total_p95=900.0, lag_p95=2.0, failures=(), calls=10):
    stats = StageStats(calls, total_p95, total_p95, total_p95)
    lag = StageStats(100, lag_p95, lag_p95, lag_p95)
    return LoadResult(calls, failures, {"total": stats, "stt": stats}, lag, 5.0, 0.5, 20)


def test_a_result_within_the_limits_has_no_breaches():
    assert make_result().breaches(LoadLimits()) == []


@pytest.mark.parametrize(
    "result, words",
    [
        (make_result(total_p95=2000), "reply delay"),
        (make_result(lag_p95=80), "event loop"),
        (make_result(failures=("call 1: boom",)), "1 of 10 calls failed"),
        (LoadResult(1, (), {}, StageStats(1, 0, 0, 0), 1.0, 0.1, 2), "no turn"),
    ],
)
def test_each_limit_that_is_crossed_is_named(result, words):
    (breach,) = result.breaches(LoadLimits())
    assert words in breach


def test_the_table_has_a_row_per_level():
    table = format_results([make_result(calls=1), make_result(calls=10, total_p95=2000)])
    lines = table.splitlines()
    assert lines[0].split()[:2] == ["calls", "failed"]
    assert lines[1].split()[0] == "1"
    assert lines[2].split()[0] == "10"


def test_a_sweep_stops_at_the_first_level_that_breaks():
    with ThreadPoolExecutor(1) as executor:
        results = asyncio.run(
            sweep(
                SCENARIO,
                slow_stt_agent,
                [1, 8, 16],
                LoadLimits(max_p95_total_ms=600),
                ramp_s=0,
                executor=executor,
                voice=short_voice(),
            )
        )
    assert [r.calls for r in results] == [1, 8]


@pytest.mark.parametrize("levels", [[], [5, 5], [10, 1]])
def test_sweep_levels_must_rise(levels):
    with pytest.raises(ValueError):
        asyncio.run(sweep(SCENARIO, fake_agent, levels, LoadLimits()))


def test_command_line_reports_success(capsys):
    args = ["--calls", "2", "--stt-ms", "0", "--llm-ms", "0", "--tts-ms", "0", "--ramp-s", "0"]
    assert main(args) == 0
    assert "within limits" in capsys.readouterr().out


def test_command_line_reports_a_breach(capsys):
    args = ["--calls", "8", "--workers", "1", "--stt-ms", "200", "--llm-ms", "0",
            "--tts-ms", "0", "--ramp-s", "0", "--max-p95-ms", "700"]
    assert main(args) == 1
    assert "reply delay" in capsys.readouterr().out

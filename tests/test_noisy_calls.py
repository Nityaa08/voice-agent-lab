import asyncio

import pytest

from voice_agent_lab import (
    AdaptiveVAD,
    AdaptiveVADConfig,
    FakeLLM,
    FakeSTT,
    FakeTTS,
    PipelineConfig,
    StreamingVAD,
    VADConfig,
    make_vad,
    rms_dbfs,
    run_eval,
)
from voice_agent_lab.pipeline import VoicePipeline
from voice_agent_lab.simulate import Agent, CallerTurn, Scenario, _Caller

FAST = 20.0


def scenario(noise_db, lead_in_ms=400, **options):
    return Scenario(
        "order status",
        (
            CallerTurn("where is my order", expect=("shipped",)),
            CallerTurn("thank you", expect=("bye",)),
        ),
        noise_db=noise_db,
        lead_in_ms=lead_in_ms,
        **options,
    )


def make_agent(_scenario):
    return Agent(
        FakeSTT(["where is my order", "thank you"]),
        FakeLLM(["It shipped.", "Bye."]),
        FakeTTS(ms_per_char=10),
    )


def evaluate(noise_db, vad, **options):
    report = asyncio.run(
        run_eval([scenario(noise_db, **options)], make_agent, PipelineConfig(vad=vad), speed=FAST)
    )
    return report.results[0]


def test_make_vad_picks_the_detector_the_config_describes():
    assert type(make_vad(VADConfig())) is StreamingVAD
    assert type(make_vad(AdaptiveVADConfig())) is AdaptiveVAD


def test_the_pipeline_uses_the_detector_its_config_describes():
    def build(vad):
        return VoicePipeline(
            FakeSTT([]), FakeLLM([]), FakeTTS(), _NoOutput(), PipelineConfig(vad=vad)
        )

    assert isinstance(build(AdaptiveVADConfig())._vad, AdaptiveVAD)
    assert not isinstance(build(VADConfig())._vad, AdaptiveVAD)


class _NoOutput:
    sample_rate = 16_000

    async def play(self, chunk):  # pragma: no cover - never reached
        pass

    async def drain(self):  # pragma: no cover
        pass

    def clear(self):  # pragma: no cover
        pass


def test_a_quiet_line_works_with_either_detector():
    assert evaluate(None, VADConfig()).passed
    assert evaluate(None, AdaptiveVADConfig()).passed
    assert evaluate(-50.0, VADConfig()).passed


def test_on_a_noisy_line_the_fixed_detector_never_hears_the_caller_finish():
    result = evaluate(-35.0, VADConfig())
    assert not result.passed
    assert "turn 1: expected response_finished, got ignored" in result.failures


def test_on_a_noisy_line_the_adaptive_detector_completes_the_call():
    result = evaluate(-35.0, AdaptiveVADConfig())
    assert result.passed, result.failures
    assert result.wer.errors == 0


def test_the_result_does_not_depend_on_the_noise_seed():
    for seed in (1, 2, 3):
        assert evaluate(-35.0, AdaptiveVADConfig(), noise_seed=seed).passed


def test_without_a_lead_in_the_first_line_is_lost_to_calibration():
    result = evaluate(-35.0, AdaptiveVADConfig(), lead_in_ms=0)
    assert "turn 1: expected response_finished, got ignored" in result.failures


def test_speech_barely_above_the_noise_is_missed_with_the_default_margin():
    # the fake voice is at about -21 dBFS; noise at -30 leaves it 9 dB clear,
    # less than the 12 dB margin, and a smaller margin recovers it
    assert not evaluate(-30.0, AdaptiveVADConfig()).passed
    assert evaluate(-30.0, AdaptiveVADConfig(margin_db=6.0)).passed


def frames_of(noise_db, count=200, seed=0):
    config = PipelineConfig()
    caller = _Caller(
        Scenario("n", (CallerTurn("hi"),), noise_db=noise_db, lead_in_ms=count * 20, noise_seed=seed),
        config,
        FakeTTS(),
        1e6,
    )

    async def take():
        out = []
        async for frame in caller.frames():
            out.append(frame)
            if len(out) == count:
                break
        return out

    return asyncio.run(take())


def test_noise_has_the_requested_level_and_is_repeatable():
    first = frames_of(-35.0)
    flat = [s for frame in first for s in frame]
    assert rms_dbfs(flat) == pytest.approx(-35.0, abs=0.3)
    assert frames_of(-35.0) == first
    assert frames_of(-35.0, seed=1) != first


def test_without_noise_the_pauses_are_digital_silence():
    assert all(not any(frame) for frame in frames_of(None, count=20))


@pytest.mark.parametrize("bad", [0.0, 3.0])
def test_noise_must_be_below_full_scale(bad):
    with pytest.raises(ValueError):
        Scenario("n", (CallerTurn("hi"),), noise_db=bad)


def test_the_lead_in_cannot_be_negative():
    with pytest.raises(ValueError):
        Scenario("n", (CallerTurn("hi"),), lead_in_ms=-1)

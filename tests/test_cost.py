import asyncio
import threading

import pytest

from voice_agent_lab import (
    FakeLLM,
    FakeOutput,
    FakeSTT,
    FakeToolLLM,
    FakeTTS,
    LLMError,
    Message,
    PipelineConfig,
    ToolCall,
    ToolSpec,
    VoicePipeline,
)
from voice_agent_lab.cost import (
    MeteredLLM,
    MeteredSTT,
    MeteredToolLLM,
    MeteredTTS,
    Rates,
    UsageMeter,
    estimate_tokens,
)

RATES = Rates(
    stt_per_minute=0.01,
    llm_input_per_million_tokens=1.0,
    llm_output_per_million_tokens=4.0,
    tts_per_million_characters=20.0,
    telephony_per_minute=0.02,
)


@pytest.mark.parametrize("text, tokens", [("", 0), ("a", 1), ("abcd", 1), ("abcde", 2)])
def test_tokens_are_estimated_at_four_characters_each_rounded_up(text, tokens):
    assert estimate_tokens(text) == tokens


@pytest.mark.parametrize("bad", [-0.01, -1, True, "1", float("nan"), float("inf")])
def test_rates_must_be_non_negative_numbers(bad):
    with pytest.raises(ValueError):
        Rates(bad, 1, 1, 1, 1)


def test_rates_have_no_defaults():
    with pytest.raises(TypeError):
        Rates()  # type: ignore[call-arg]


def test_cost_converts_each_unit_to_money():
    meter = UsageMeter()
    meter.add_stt_seconds(90)  # 1.5 minutes
    meter.add_llm_usage(input_tokens=2_000_000, output_tokens=500_000)
    meter.add_tts_characters(250_000)
    cost = meter.cost(RATES)
    assert cost.stt == pytest.approx(0.015)
    assert cost.llm_input == pytest.approx(2.0)
    assert cost.llm_output == pytest.approx(2.0)
    assert cost.llm == pytest.approx(4.0)
    assert cost.tts == pytest.approx(5.0)
    assert cost.telephony == pytest.approx(0.03)  # call length defaults to the audio sent
    assert cost.total == pytest.approx(9.045)
    assert cost.seconds == 90
    assert cost.per_minute == pytest.approx(9.045 / 1.5)


def test_a_recorded_call_length_replaces_the_audio_length():
    meter = UsageMeter()
    meter.add_stt_seconds(30)
    meter.add_call_seconds(120)
    cost = meter.cost(RATES)
    assert meter.call_seconds == 120
    assert cost.telephony == pytest.approx(0.04)
    assert cost.stt == pytest.approx(0.005)  # speech-to-text is still billed on audio sent
    assert cost.per_minute == pytest.approx(cost.total / 2)


def test_no_time_means_no_per_minute_figure():
    cost = UsageMeter().cost(RATES)
    assert cost.total == 0
    assert cost.per_minute is None
    assert "-" in cost.table().splitlines()[-1]


@pytest.mark.parametrize(
    "method, args",
    [
        ("add_stt_seconds", (-1,)),
        ("add_call_seconds", (-1,)),
        ("add_llm_usage", (-1, 0)),
        ("add_llm_usage", (0, -1)),
        ("add_tts_characters", (-1,)),
        ("add_tts_characters", (True,)),
        ("add_stt_seconds", (float("nan"),)),
        ("add_call_seconds", (float("inf"),)),
    ],
)
def test_usage_must_be_finite_and_not_negative(method, args):
    with pytest.raises(ValueError):
        getattr(UsageMeter(), method)(*args)


def test_the_table_shows_each_stage_its_share_and_the_per_minute_cost():
    meter = UsageMeter()
    meter.add_stt_seconds(60)
    lines = meter.cost(RATES).table("USD").splitlines()
    assert lines[0].split() == ["stage", "cost", "share"]
    stt = next(line for line in lines if line.startswith("stt"))
    assert stt.split() == ["stt", "0.0100", "33%"]
    assert lines[-1] == "over 60.0 s of call: 0.0300 USD per minute"


def test_the_meter_does_not_lose_counts_between_threads():
    meter = UsageMeter()

    def work():
        for _ in range(2_000):
            meter.add_tts_characters(1)
            meter.add_llm_usage(1, 2)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert meter.tts_characters == 16_000
    assert (meter.llm_input_tokens, meter.llm_output_tokens) == (16_000, 32_000)


def test_metered_stt_counts_the_audio_sent_and_passes_transcripts_through():
    meter = UsageMeter()
    stream = MeteredSTT(FakeSTT(["hello there"], ms_per_word=20), meter).open_stream(16_000)
    results = stream.send_audio([100] * 640)  # 40 ms: both words
    assert meter.stt_seconds == pytest.approx(0.04)
    assert results[-1].text == "hello there"
    assert [t.text for t in stream.finalize()] == ["hello there"]
    stream.close()
    assert meter.stt_seconds == pytest.approx(0.04)  # finalising sends no audio


def test_metered_stt_does_not_count_audio_the_provider_refused():
    meter = UsageMeter()
    stream = MeteredSTT(FakeSTT(["x"]), meter).open_stream(16_000)
    stream.close()
    with pytest.raises(Exception):
        stream.send_audio([0] * 320)
    assert meter.stt_seconds == 0


def test_metered_llm_counts_the_whole_history_each_request():
    meter = UsageMeter()
    llm = FakeLLM(["Hi there.", "Fine."])
    metered = MeteredLLM(llm, meter, count_tokens=len)  # one token per character
    first = [Message("system", "abcd"), Message("user", "hello")]
    assert "".join(metered.stream(first)) == "Hi there."
    assert (meter.llm_input_tokens, meter.llm_output_tokens) == (9, 9)
    second = [*first, Message("assistant", "Hi there."), Message("user", "ok")]
    assert "".join(metered.stream(second)) == "Fine."
    assert meter.llm_input_tokens == 9 + (4 + 5 + 9 + 2)  # the first turn is sent again
    assert meter.llm_output_tokens == 9 + 5


def test_metered_llm_counts_only_the_reply_that_was_read_and_closes_the_source():
    meter = UsageMeter()
    closed = []

    class Source:
        def stream(self, messages):
            try:
                yield "one "
                yield "two "
                yield "three"
            finally:
                closed.append(True)

    stream = MeteredLLM(Source(), meter, count_tokens=len).stream([Message("user", "q")])
    assert next(stream) == "one "
    stream.close()
    assert closed == [True]
    assert meter.llm_output_tokens == 4


def test_metered_llm_propagates_provider_errors():
    meter = UsageMeter()
    with pytest.raises(LLMError):
        list(MeteredLLM(FakeLLM([]), meter).stream([Message("user", "hi")]))
    assert meter.llm_input_tokens == 1  # the request was sent


def test_metered_tool_llm_counts_tool_definitions_and_calls():
    meter = UsageMeter()
    spec = ToolSpec("lookup", "Find an order.", {"type": "object", "properties": {}})
    call = ToolCall("c1", "lookup", {"id": 7})
    model = FakeToolLLM([["Checking. ", call]])
    metered = MeteredToolLLM(model, meter, count_tokens=len)
    history = [Message("user", "where?")]
    events = list(metered.stream_events(history, [spec]))
    assert events == ["Checking. ", call]
    definition = len("lookup") + len("Find an order.") + len('{"type": "object", "properties": {}}')
    assert meter.llm_input_tokens == len("where?") + definition
    assert meter.llm_output_tokens == len("Checking. ") + len("lookup") + len('{"id":7}')


def test_metered_tool_llm_counts_unparsed_arguments_as_sent():
    meter = UsageMeter()
    broken = ToolCall("c1", "t", {}, unparsed_arguments="{oops")
    metered = MeteredToolLLM(FakeToolLLM([[broken]]), meter, count_tokens=len)
    list(metered.stream_events([Message("user", "")], []))
    assert meter.llm_output_tokens == len("t") + len("{oops")


def test_history_tool_calls_are_counted_when_they_are_sent_back():
    meter = UsageMeter()
    call = ToolCall("c1", "lookup", {"id": 7})
    history = [
        Message("user", "where?"),
        Message("assistant", "", tool_calls=(call,)),
        Message("tool", "shipped", tool_call_id="c1"),
    ]
    list(MeteredToolLLM(FakeToolLLM([["ok"]]), meter, count_tokens=len).stream_events(history, []))
    assert meter.llm_input_tokens == len("where?") + len("lookup") + len('{"id":7}') + len("shipped")


def test_metered_tts_counts_characters_and_passes_audio_through():
    meter = UsageMeter()
    tts = MeteredTTS(FakeTTS(), meter)
    audio = list(tts.synthesize("Hello.", 8_000))
    assert audio and meter.tts_characters == 6


def test_an_interrupted_sentence_is_still_counted():
    meter = UsageMeter()
    audio = MeteredTTS(FakeTTS(), meter).synthesize("A long sentence.", 8_000)
    next(audio)
    audio.close()
    assert meter.tts_characters == 16


SPEECH = [10_000] * 320  # 20 ms at 16 kHz
SILENCE = [0] * 320


async def frames(count_speech, count_silence):
    for frame in [SPEECH] * count_speech + [SILENCE] * count_silence:
        await asyncio.sleep(0)
        yield frame


def test_a_pipeline_call_is_metered_end_to_end():
    meter = UsageMeter()
    pipeline = VoicePipeline(
        MeteredSTT(FakeSTT(["where is my order"]), meter),
        MeteredLLM(FakeLLM(["It shipped today. Expect it Monday."]), meter),
        MeteredTTS(FakeTTS(), meter),
        FakeOutput(),
        PipelineConfig(system_prompt="Answer briefly."),
    )
    asyncio.run(pipeline.run(frames(30, 30)))
    assert meter.stt_seconds == pytest.approx(60 * 0.02)  # every frame is sent
    reply = "It shipped today. Expect it Monday."
    assert meter.llm_output_tokens == estimate_tokens_of_deltas(reply)
    assert meter.llm_input_tokens == estimate_tokens("Answer briefly.") + estimate_tokens(
        "where is my order"
    )
    assert meter.tts_characters == len("It shipped today.") + len("Expect it Monday.")
    cost = meter.cost(RATES)
    assert cost.per_minute is not None and cost.per_minute > 0.03  # at least speech + phone


def estimate_tokens_of_deltas(reply):
    """The reply arrives word by word and each piece is rounded up on its own."""
    import re

    return sum(estimate_tokens(piece) for piece in re.findall(r"\s+|\S+\s*", reply))

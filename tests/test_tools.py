import asyncio
import threading
import time

import pytest

from voice_agent_lab import (
    FakeSTT, FakeTTS, FakeToolLLM, LLMError, Message, ToolCall, ToolRegistry, ToolSpec,
    ToolUsingLLM, check_arguments,
)
from voice_agent_lab.chunker import speakable_chunks
from voice_agent_lab.pipeline import FakeOutput, PipelineConfig, VoicePipeline

ORDER = ToolSpec(
    "order_status",
    "Look up an order.",
    {
        "type": "object",
        "properties": {"order_id": {"type": "string"}, "detail": {"type": "string", "enum": ["short", "full"]}},
        "required": ["order_id"],
    },
    timeout_s=2.0,
)


def call(name="order_status", id="c1", **arguments):
    return ToolCall(id, name, arguments)


def registry(func=lambda order_id, detail="short": f"{order_id} shipped", spec=ORDER):
    reg = ToolRegistry()
    reg.register(spec, func)
    return reg


# --- argument checking -------------------------------------------------------


@pytest.mark.parametrize(
    "arguments, problem",
    [
        ({"order_id": "A1"}, None),
        ({"order_id": "A1", "detail": "full"}, None),
        ({}, "missing argument 'order_id'"),
        ({"order_id": 5}, "argument 'order_id' must be string"),
        ({"order_id": "A1", "colour": "red"}, "unknown argument 'colour'"),
        ({"order_id": "A1", "detail": "tiny"}, "argument 'detail' must be one of ['short', 'full']"),
    ],
)
def test_check_arguments(arguments, problem):
    assert check_arguments(ORDER, arguments) == problem


def test_a_boolean_is_not_an_integer():
    spec = ToolSpec("t", "", {"type": "object", "properties": {"n": {"type": "integer"}, "f": {"type": "boolean"}}})
    assert check_arguments(spec, {"n": 3, "f": True}) is None
    assert check_arguments(spec, {"n": True}) == "argument 'n' must be integer"
    assert check_arguments(spec, {"f": 1}) == "argument 'f' must be boolean"


def test_a_spec_is_validated():
    with pytest.raises(ValueError):
        ToolSpec("bad name", "", {"type": "object"})
    with pytest.raises(ValueError):
        ToolSpec("t", "", {"type": "object"}, timeout_s=0)
    with pytest.raises(ValueError):
        ToolSpec("t", "", {"type": "array"})


# --- running tools -------------------------------------------------------------


def test_a_tool_result_is_returned_as_text():
    result = registry().run(call(order_id="A1"))
    assert (result.ok, result.content, result.error) == (True, "A1 shipped", "")
    assert registry(lambda order_id: {"id": order_id, "eta": 3}).run(call(order_id="A1")).content == (
        '{"id": "A1", "eta": 3}'
    )


def test_an_unknown_tool_and_bad_arguments_never_run_the_function():
    ran = []
    reg = registry(lambda **kw: ran.append(kw))
    unknown = reg.run(call(name="refund", order_id="A1"))
    bad = reg.run(call())
    assert (unknown.ok, unknown.error) == (False, "unknown_tool")
    assert (bad.ok, bad.error, bad.content) == (False, "bad_arguments", "missing argument 'order_id'")
    assert ran == []


def test_a_failing_tool_hides_its_details_from_the_model():
    def broken(order_id):
        raise RuntimeError("password=hunter2 in db row 7")

    result = registry(broken).run(call(order_id="A1"))
    assert (result.ok, result.error, result.content) == (False, "failed", "the tool failed")


def test_a_slow_tool_times_out_and_its_late_answer_is_dropped():
    release = threading.Event()
    finished = threading.Event()

    def slow(order_id):
        release.wait(5)
        finished.set()
        return "late"

    spec = ToolSpec("order_status", "", ORDER.parameters, timeout_s=0.05)
    run = registry(slow, spec).start(call(order_id="A1"))
    result = run.result()
    assert (result.ok, result.error) == (False, "timeout")
    release.set()
    assert finished.wait(2)
    assert run.result() is result  # the late answer changed nothing


def test_results_are_cut_to_the_size_limit():
    reg = ToolRegistry(max_result_chars=10)
    reg.register(ORDER, lambda order_id: "x" * 50)
    assert reg.run(call(order_id="A1")).content == "x" * 10


def test_a_name_can_be_registered_once():
    reg = registry()
    with pytest.raises(ValueError):
        reg.register(ORDER, lambda order_id: "")


# --- the wrapped model ---------------------------------------------------------


def test_the_model_sees_the_tool_result_and_only_text_reaches_the_caller():
    model = FakeToolLLM([[call(order_id="A1")], ["Your order ", "has shipped."]])
    llm = ToolUsingLLM(model, registry(), filler_after_s=5)
    text = "".join(llm.stream([Message("user", "where is A1")]))
    assert text == "Your order has shipped."
    second = model.requests[1]
    assert second[-2] == Message("assistant", "", tool_calls=(call(order_id="A1"),))
    assert second[-1] == Message("tool", "A1 shipped", tool_call_id="c1")
    assert [r.ok for r in llm.results] == [True]


def test_a_slow_tool_gets_a_filler_before_its_answer_arrives():
    release = threading.Event()
    reg = registry(lambda order_id: release.wait(5) and "A1 shipped")
    llm = ToolUsingLLM(FakeToolLLM([[call(order_id="A1")], ["It shipped."]]), reg, filler_after_s=0.02)
    stream = llm.stream([Message("user", "where is A1")])
    assert next(stream) == "One moment. "  # spoken while the tool is still running
    assert not release.is_set() and llm.results == []
    release.set()
    assert "".join(stream) == "It shipped."


def test_a_fast_tool_gets_no_filler():
    llm = ToolUsingLLM(FakeToolLLM([[call(order_id="A1")], ["Done."]]), registry(), filler_after_s=5)
    assert list(llm.stream([Message("user", "x")])) == ["Done."]


def test_no_filler_when_the_model_already_spoke():
    release = threading.Event()
    reg = registry(lambda order_id: release.wait(0.1) or "ok")
    model = FakeToolLLM([["Let me check. ", call(order_id="A1")], ["It shipped."]])
    llm = ToolUsingLLM(model, reg, filler_after_s=0.02)
    assert list(llm.stream([Message("user", "x")])) == ["Let me check. ", "It shipped."]


def test_words_said_before_a_tool_are_released_while_it_runs():
    release = threading.Event()
    reg = registry(lambda order_id: release.wait(2) or "ok")
    model = FakeToolLLM([["Let me check.", call(order_id="A1")], ["It shipped."]])
    sentences = speakable_chunks(ToolUsingLLM(model, reg, filler_after_s=0.01).stream([Message("user", "x")]))
    started = time.monotonic()
    assert next(sentences) == "Let me check."
    assert time.monotonic() - started < 1  # not held back until the tool returns
    release.set()
    assert list(sentences) == ["It shipped."]
    assert model.requests[1][-2].content == "Let me check."  # the model's own words, unchanged


def test_unreadable_arguments_are_reported_to_the_model_and_nothing_runs():
    ran = []
    broken = ToolCall("c1", "order_status", {}, unparsed_arguments='{"order_id": ')
    result = registry(lambda **kwargs: ran.append(kwargs)).run(broken)
    assert (result.ok, result.error) == (False, "bad_arguments")
    assert result.content == "the arguments were not a JSON object"
    assert ran == []


@pytest.mark.parametrize("name", ["café", "a" * 65, "look.up"])
def test_a_tool_name_must_be_one_the_protocol_accepts(name):
    with pytest.raises(ValueError):
        ToolSpec(name, "", {"type": "object"})


@pytest.mark.parametrize("name", ["order_status", "order-status", "a" * 64])
def test_tool_names_the_protocol_accepts(name):
    assert ToolSpec(name, "", {"type": "object"}).name == name


def test_the_filler_is_the_tools_own_phrase_and_a_blank_one_is_silent():
    release = threading.Event()
    for filler, expected in (("Checking now.", "Checking now. "), ("", None)):
        release.clear()
        spec = ToolSpec("order_status", "", ORDER.parameters, filler=filler)
        reg = registry(lambda order_id: release.wait(0.1) or "ok", spec)
        llm = ToolUsingLLM(FakeToolLLM([[call(order_id="A1")], ["Done."]]), reg, filler_after_s=0.02)
        pieces = list(llm.stream([Message("user", "x")]))
        assert pieces == ([expected, "Done."] if expected else ["Done."])


def test_a_timeout_is_given_to_the_model_to_explain():
    release = threading.Event()
    spec = ToolSpec("order_status", "", ORDER.parameters, timeout_s=0.05)
    model = FakeToolLLM([[call(order_id="A1")], ["Sorry, I could not look that up."]])
    llm = ToolUsingLLM(model, registry(lambda order_id: release.wait(5), spec), filler_after_s=0.01)
    pieces = list(llm.stream([Message("user", "x")]))
    release.set()
    assert pieces == ["One moment. ", "Sorry, I could not look that up."]
    assert model.requests[1][-1] == Message("tool", "the tool did not answer in time", tool_call_id="c1")


def test_several_calls_in_one_round_run_together():
    started = threading.Barrier(2, timeout=2)

    def meet(order_id):
        started.wait()  # both must be running at once for this to return
        return order_id

    model = FakeToolLLM([[call(id="a", order_id="A1"), call(id="b", order_id="B2")], ["Both found."]])
    llm = ToolUsingLLM(model, registry(meet), filler_after_s=5)
    assert "".join(llm.stream([Message("user", "x")])) == "Both found."
    assert [m.tool_call_id for m in model.requests[1] if m.role == "tool"] == ["a", "b"]


def test_a_model_that_never_stops_asking_is_cut_off():
    model = FakeToolLLM([[call(order_id="A1")]] * 5)
    llm = ToolUsingLLM(model, registry(), filler_after_s=5, max_rounds=2)
    with pytest.raises(LLMError):
        list(llm.stream([Message("user", "x")]))
    assert len(model.requests) == 3  # the first ask plus two rounds with results


def test_closing_the_stream_closes_the_model_stream():
    closed = []

    class Model:
        def stream_events(self, messages, tools):
            try:
                yield "Hello. "
                yield "More."
            finally:
                closed.append(True)

    stream = ToolUsingLLM(Model(), registry()).stream([Message("user", "x")])
    next(stream)
    stream.close()
    assert closed == [True]


def test_messages_check_their_tool_fields():
    with pytest.raises(ValueError):
        Message("tool", "x")
    with pytest.raises(ValueError):
        Message("user", "x", tool_call_id="c1")
    with pytest.raises(ValueError):
        Message("user", "x", tool_calls=(call(order_id="A1"),))


# --- through the whole pipeline ---------------------------------------------------

SPEECH, SILENCE = [10_000] * 320, [0] * 320


def test_the_caller_hears_the_filler_before_the_tool_finishes():
    tool_done = []
    first_audio = []

    def slow_lookup(order_id):
        time.sleep(0.4)
        tool_done.append(time.monotonic())
        return "shipped today"

    class StampedOutput(FakeOutput):
        async def play(self, samples):
            if not first_audio:
                first_audio.append(time.monotonic())
            await super().play(samples)

    llm = ToolUsingLLM(
        FakeToolLLM([[ToolCall("c1", "order_status", {"order_id": "A1"})], ["It shipped today."]]),
        registry(slow_lookup),
        filler_after_s=0.05,
    )
    pipeline = VoicePipeline(
        FakeSTT(["where is A1"]), llm, FakeTTS(ms_per_char=1), StampedOutput(), PipelineConfig()
    )

    async def frames():
        for frame in [SPEECH] * 30 + [SILENCE] * 20:
            await asyncio.sleep(0.001)
            yield frame

    asyncio.run(asyncio.wait_for(pipeline.run(frames()), 10))
    assert first_audio and tool_done and first_audio[0] < tool_done[0] - 0.1
    assert [m.content for m in pipeline.history] == ["where is A1", "One moment. It shipped today."]

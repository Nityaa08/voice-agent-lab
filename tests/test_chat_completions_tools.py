import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voice_agent_lab import LLMError, Message, ToolCall, ToolLLMProvider, ToolRegistry, ToolSpec, ToolUsingLLM
from voice_agent_lab.chat_completions import ChatCompletionsConfig, ChatCompletionsLLM

PARAMETERS = {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}
ORDER = ToolSpec("order_status", "Look up an order.", PARAMETERS)
ASK = [Message("user", "where is A1?")]
DONE = "data: [DONE]"


def chunk(delta=None, finish=None):
    return f"data: {json.dumps({'choices': [{'delta': delta or {}, 'finish_reason': finish}]})}"


def piece(index, arguments=None, id=None, name=None):
    """One entry of delta.tool_calls, shaped like the server's."""
    function = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    entry = {"index": index, "function": function}
    if id is not None:
        entry.update(id=id, type="function")
    return chunk({"tool_calls": [entry]})


ONE_CALL = [
    piece(0, "", id="call_1", name="order_status"),
    piece(0, '{"order'),
    piece(0, '_id": "A1"}'),
    chunk(finish="tool_calls"),
    DONE,
]


class FakeResponse:
    def __init__(self, lines):
        self.lines = [f"{line}\n".encode() for line in lines]
        self.closed = False

    def __iter__(self):
        yield from self.lines

    def close(self):
        self.closed = True


def make(*replies):
    """An adapter whose n-th request gets the n-th reply; returns it with the request bodies."""
    bodies, queue = [], [FakeResponse(lines) for lines in replies]

    def send(url, headers, body, timeout_s):
        bodies.append(json.loads(body))
        return queue.pop(0)

    return ChatCompletionsLLM(ChatCompletionsConfig(model="m"), api_key="k", send=send), bodies


def events(lines, tools=(ORDER,)):
    llm, _ = make(lines)
    return list(llm.stream_events(ASK, list(tools)))


def test_the_adapter_is_a_tool_model():
    assert isinstance(make()[0], ToolLLMProvider)


def test_tools_are_described_in_the_request():
    llm, bodies = make([chunk({"content": "Hi"}, "stop"), DONE])
    list(llm.stream_events(ASK, [ORDER]))
    assert bodies[0]["tools"] == [
        {"type": "function", "function": {"name": "order_status", "description": "Look up an order.", "parameters": PARAMETERS}}
    ]


def test_no_tools_field_when_there_are_none():
    llm, bodies = make([chunk({"content": "Hi"}, "stop"), DONE])
    assert list(llm.stream(ASK)) == ["Hi"]
    assert "tools" not in bodies[0]


def test_arguments_arriving_in_pieces_are_joined():
    assert events(ONE_CALL) == [ToolCall("call_1", "order_status", {"order_id": "A1"})]


def test_two_calls_with_interleaved_pieces():
    lines = [
        piece(0, "", id="a", name="order_status"),
        piece(1, "", id="b", name="order_status"),
        piece(1, '{"order_id": "B2"}'),
        piece(0, '{"order_id": "A1"}'),
        chunk(finish="tool_calls"),
        DONE,
    ]
    assert [(c.id, c.arguments["order_id"]) for c in events(lines)] == [("a", "A1"), ("b", "B2")]


def test_text_is_yielded_as_it_arrives_and_calls_after_it():
    lines = [chunk({"content": "Let me check."}), *ONE_CALL]
    llm, _ = make(lines)
    stream = llm.stream_events(ASK, [ORDER])
    assert next(stream) == "Let me check."
    assert [type(e) for e in stream] == [ToolCall]


def test_a_stop_finish_with_a_complete_call_is_accepted():
    lines = [*ONE_CALL[:-2], chunk(finish="stop"), DONE]
    assert len(events(lines)) == 1


@pytest.mark.parametrize("raw", ["", "{}"])
def test_no_arguments_means_an_empty_object(raw):
    lines = [piece(0, raw, id="a", name="order_status"), chunk(finish="tool_calls")]
    assert events(lines) == [ToolCall("a", "order_status", {})]


@pytest.mark.parametrize(
    "raw",
    ['{"order_id": ', "[1]", '"A1"', '{"n": NaN}', "[" * 100_000],
    ids=["cut-off", "list", "string", "nan", "too-deep"],
)
def test_arguments_that_are_not_a_json_object_are_kept_as_text(raw):
    lines = [piece(0, raw, id="a", name="order_status"), chunk(finish="tool_calls")]
    assert events(lines) == [ToolCall("a", "order_status", {}, unparsed_arguments=raw)]


@pytest.mark.parametrize(
    "tail, message",
    [
        ([], "ended early"),
        ([DONE], "ended early"),
        ([chunk(finish="length"), DONE], "length"),
        ([chunk(finish="content_filter"), DONE], "content_filter"),
    ],
)
def test_no_call_is_released_from_an_unfinished_reply(tail, message):
    llm, _ = make([*ONE_CALL[:-2], *tail])
    seen = []
    with pytest.raises(LLMError, match=message):
        for event in llm.stream_events(ASK, [ORDER]):
            seen.append(event)
    assert seen == []


@pytest.mark.parametrize(
    "lines",
    [
        [piece(0, "{}", name="order_status"), chunk(finish="tool_calls")],  # no id
        [piece(0, "{}", id="a"), chunk(finish="tool_calls")],  # no name
        [chunk({"tool_calls": [{"function": {}}]})],  # no index
        [chunk({"tool_calls": [{"index": "0"}]})],
        [chunk({"tool_calls": [{"index": 0, "function": {"arguments": 5}}]})],
        [chunk({"tool_calls": 7})],
        [chunk(finish="tool_calls")],  # says tools, sends none
    ],
)
def test_broken_tool_calls_raise(lines):
    with pytest.raises(LLMError):
        events(lines)


def test_a_call_nobody_offered_tools_for_is_an_error():
    llm, _ = make(ONE_CALL)
    with pytest.raises(LLMError, match="no tools were offered"):
        list(llm.stream(ASK))


def test_history_with_tool_calls_is_sent_in_the_protocols_shape():
    llm, bodies = make([chunk({"content": "Shipped."}, "stop")])
    history = [
        *ASK,
        Message("assistant", "", tool_calls=(ToolCall("a", "order_status", {"order_id": "A1"}),)),
        Message("tool", "shipped", tool_call_id="a"),
        Message("assistant", "One sec.", tool_calls=(ToolCall("b", "order_status", {}, unparsed_arguments="{oops"),)),
        Message("tool", "bad", tool_call_id="b"),
    ]
    list(llm.stream(history))
    function = {"name": "order_status", "arguments": '{"order_id": "A1"}'}
    assert bodies[0]["messages"][1:] == [
        {"role": "assistant", "tool_calls": [{"id": "a", "type": "function", "function": function}]},
        {"role": "tool", "content": "shipped", "tool_call_id": "a"},
        {
            "role": "assistant",
            "content": "One sec.",
            "tool_calls": [{"id": "b", "type": "function", "function": {"name": "order_status", "arguments": "{oops"}}],
        },
        {"role": "tool", "content": "bad", "tool_call_id": "b"},
    ]


@contextmanager
def scripted_server(*replies):
    """A real HTTP server on this machine that answers each request with the next reply."""
    bodies, queue = [], list(replies)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write("".join(f"{line}\n\n" for line in queue.pop(0)).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", bodies
    finally:
        server.shutdown()
        server.server_close()


def test_a_whole_tool_round_over_http():
    registry = ToolRegistry()
    registry.register(ORDER, lambda order_id: f"{order_id} shipped today")
    with scripted_server(ONE_CALL, [chunk({"content": "It shipped today."}, "stop"), DONE]) as (url, bodies):
        model = ChatCompletionsLLM(ChatCompletionsConfig(model="m", base_url=url, timeout_s=5))
        reply = "".join(ToolUsingLLM(model, registry).stream(ASK))
    assert reply == "It shipped today."
    assert bodies[1]["messages"][-1] == {"role": "tool", "content": "A1 shipped today", "tool_call_id": "call_1"}
    assert bodies[1]["tools"] == bodies[0]["tools"]

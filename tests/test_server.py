"""The ASGI app, driven by an in-memory client in place of a server and a socket."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from voice_agent_lab import Agent, FakeLLM, FakeSTT, FakeTTS, LatencyTracer
from voice_agent_lab.server import ServerConfig, create_app, require_token
from voice_agent_lab.telephony import pcm16_to_bytes

SPEECH = pcm16_to_bytes([10_000] * 320)  # 20 ms at 16 kHz
SILENCE = pcm16_to_bytes([0] * 320)
SCOPE = {"type": "websocket", "path": "/", "headers": []}


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


async def until(condition):
    while not condition():
        await asyncio.sleep(0.001)


def agent(replies=("It shipped today.",), utterances=("where is my order",), stt=None):
    return Agent(
        stt or FakeSTT(list(utterances)), FakeLLM(list(replies)), FakeTTS(ms_per_char=10)
    )


def anyone(scope):
    return True


class Client:
    def __init__(self, app, scope=SCOPE, acknowledge=True):
        self.sent = []  # everything the app sent, in order
        self._acknowledge = acknowledge
        self._inbox = asyncio.Queue()
        self._inbox.put_nowait({"type": "websocket.connect"})
        self.task = asyncio.create_task(app(scope, self._inbox.get, self._send))

    async def _send(self, message):
        self.sent.append(message)
        if self._acknowledge and message.get("text"):
            body = json.loads(message["text"])
            if body["type"] == "mark":
                self.control(body)

    def audio(self, data):
        self._inbox.put_nowait({"type": "websocket.receive", "bytes": data})

    def text(self, text):
        self._inbox.put_nowait({"type": "websocket.receive", "text": text})

    def control(self, body):
        self.text(json.dumps(body))

    def say(self):
        for frame in [SPEECH] * 30 + [SILENCE] * 20:
            self.audio(frame)

    def idle(self):
        """Whether the app has read everything sent to it."""
        return self._inbox.empty()

    def hang_up(self):
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})

    @property
    def messages(self):
        return [json.loads(m["text"]) for m in self.sent if m.get("text")]

    @property
    def events(self):
        return [m["kind"] for m in self.messages if m["type"] == "event"]

    @property
    def heard(self):
        return b"".join(m.get("bytes") or b"" for m in self.sent)

    @property
    def close_code(self):
        codes = [m["code"] for m in self.sent if m["type"] == "websocket.close"]
        return codes[0] if codes else None


def test_a_call_returns_speech_and_closes_normally_after_stop():
    async def main():
        client = Client(create_app(agent, authorize=anyone))
        client.say()
        client.control({"type": "stop"})
        await client.task
        return client

    client = run(main())
    assert client.sent[0] == {"type": "websocket.accept"}
    assert client.messages[0] == {
        "type": "ready",
        "encoding": "pcm_s16le",
        "input_sample_rate": 16_000,
        "output_sample_rate": 16_000,
    }
    assert client.events == ["response_started", "speaking", "response_finished"]
    assert len(client.heard) == len("It shipped today.") * 160 * 2  # 10 ms a character
    assert client.sent[-1] == {"type": "websocket.close", "code": 1000}


def test_events_do_not_carry_transcripts_or_error_text():
    async def main():
        client = Client(create_app(agent, authorize=anyone))
        client.say()
        client.control({"type": "stop"})
        await client.task
        return [m for m in client.messages if m["type"] == "event"]

    assert all(set(event) == {"type", "kind", "turn_id"} for event in run(main()))


def test_audio_may_arrive_in_packets_of_any_size():
    async def main():
        client = Client(create_app(agent, authorize=anyone))
        stream = SPEECH * 30 + SILENCE * 20
        for start in range(0, len(stream), 333):  # splits samples across packets
            client.audio(stream[start : start + 333])
        client.control({"type": "stop"})
        await client.task
        return client.events

    assert run(main()) == ["response_started", "speaking", "response_finished"]


def test_speaking_over_the_reply_clears_the_client_buffer():
    async def main():
        app = create_app(
            lambda: agent(("A long answer about your order.",), ("order", "stop that")),
            authorize=anyone,
        )
        client = Client(app, acknowledge=False)  # the audio never finishes playing
        client.say()
        await until(lambda: client.heard)
        client.say()
        await until(lambda: "interrupted" in client.events)
        await until(lambda: {"type": "clear"} in client.messages)
        client.hang_up()
        await client.task

    run(main())


def test_hanging_up_ends_the_call_and_closes_speech_to_text():
    closed = threading.Event()

    class TrackedSTT(FakeSTT):
        def open_stream(self, sample_rate):
            stream = super().open_stream(sample_rate)
            close = stream.close
            stream.close = lambda: (closed.set(), close())[1]
            return stream

    async def main():
        app = create_app(lambda: agent(stt=TrackedSTT(["hi"])), authorize=anyone)
        client = Client(app, acknowledge=False)
        client.say()
        await until(lambda: client.heard)
        client.hang_up()
        await client.task
        return client.close_code

    assert run(main()) is None  # the client closed; there is nobody to tell
    assert closed.is_set()


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[1]",
        '{"type": "dance"}',
        '{"type": "mark"}',
        '{"type": "mark", "id": true}',
        "[" * 5_000,  # nested too deeply to parse
    ],
)
def test_a_malformed_message_ends_the_call(text):
    async def main():
        client = Client(create_app(agent, authorize=anyone))
        client.text(text)
        await client.task
        return client.close_code

    assert run(main()) == 1008


def test_an_oversized_message_ends_the_call():
    async def main():
        app = create_app(agent, authorize=anyone, config=ServerConfig(max_message_bytes=1_000))
        client = Client(app)
        client.audio(bytes(1_001))
        await client.task
        return client.close_code

    assert run(main()) == 1009


def test_a_silent_connection_is_closed():
    async def main():
        app = create_app(agent, authorize=anyone, config=ServerConfig(idle_timeout_s=0.02))
        client = Client(app)
        await client.task
        return client.close_code

    assert run(main()) == 1008


def test_a_client_that_never_acknowledges_ends_the_call():
    async def main():
        app = create_app(
            agent, authorize=anyone, config=ServerConfig(lead_ms=0, ack_timeout_s=0.02)
        )
        client = Client(app, acknowledge=False)
        client.say()
        while not client.task.done():
            client.audio(SILENCE)  # the line is still open
            await asyncio.sleep(0.02)
        return client.close_code

    assert run(main()) == 1011


def test_the_oldest_audio_is_dropped_when_the_agent_falls_behind():
    release = threading.Event()
    received = []

    class SlowToOpen:
        def open_stream(self, sample_rate):
            release.wait(2)
            stream = FakeSTT([]).open_stream(sample_rate)
            stream.send_audio = lambda samples: received.append(samples[0]) or []
            return stream

    async def main():
        app = create_app(
            lambda: agent(stt=SlowToOpen()), authorize=anyone, config=ServerConfig(queue_ms=100)
        )
        client = Client(app)
        for number in range(20):
            client.audio(pcm16_to_bytes([number] * 320))
        client.control({"type": "stop"})
        await until(client.idle)  # everything read while speech-to-text is still opening
        release.set()
        await client.task

    run(main())
    # five 20 ms places; "stop" takes one of them
    assert received == [16, 17, 18, 19]


def test_a_refused_caller_gets_no_agent():
    made = []

    async def main():
        app = create_app(lambda: made.append(1), authorize=lambda scope: False)
        client = Client(app)
        await client.task
        return client.sent

    assert run(main()) == [{"type": "websocket.close", "code": 1008}]
    assert made == []


@pytest.mark.parametrize(
    "headers, allowed",
    [
        ([(b"authorization", b"Bearer s3cret")], True),
        ([(b"authorization", b"Bearer wrong")], False),
        ([(b"authorization", b"s3cret")], False),
        ([(b"authorization", b"Bearer \xff")], False),
        ([], False),
    ],
)
def test_require_token_checks_the_bearer_header(headers, allowed):
    assert require_token("s3cret")({"headers": headers}) is allowed


def test_require_token_refuses_an_empty_token():
    with pytest.raises(ValueError):
        require_token("")


def test_a_failure_building_the_agent_is_reported_without_details():
    def broken():
        raise RuntimeError("key=do-not-leak")

    async def main():
        client = Client(create_app(broken, authorize=anyone))
        await client.task
        return client.sent

    sent = run(main())
    assert sent[-1] == {"type": "websocket.close", "code": 1011}
    assert "do-not-leak" not in str(sent)


def test_a_provider_that_cannot_start_closes_with_an_error():
    class DeadSTT:
        def open_stream(self, sample_rate):
            raise ConnectionError("no route")

    async def main():
        client = Client(create_app(lambda: agent(stt=DeadSTT()), authorize=anyone))
        await client.task
        return client.close_code

    assert run(main()) == 1011


def test_one_tracer_collects_timings_across_calls():
    tracer = LatencyTracer()

    async def main():
        app = create_app(agent, authorize=anyone, tracer=tracer)
        for _ in range(2):
            client = Client(app)
            client.say()
            client.control({"type": "stop"})
            await client.task

    run(main())
    assert "response_finished 2" in tracer.report()


def test_startup_and_shutdown_are_answered():
    async def main():
        inbox = asyncio.Queue()
        sent = []

        async def send(message):
            sent.append(message["type"])

        for kind in ("lifespan.startup", "lifespan.shutdown"):
            inbox.put_nowait({"type": kind})
        await create_app(agent, authorize=anyone)({"type": "lifespan"}, inbox.get, send)
        return sent

    assert run(main()) == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


def test_plain_http_requests_are_told_to_upgrade():
    async def main():
        sent = []

        async def send(message):
            sent.append(message)

        await create_app(agent, authorize=anyone)({"type": "http"}, None, send)
        return sent[0]["status"]

    assert run(main()) == 426


@pytest.mark.parametrize(
    "options",
    [{"max_message_bytes": 0}, {"queue_ms": 0}, {"idle_timeout_s": 0},
     {"lead_ms": -1}, {"ack_timeout_s": 0}],
)
def test_invalid_server_settings_are_rejected(options):
    with pytest.raises(ValueError):
        ServerConfig(**options)


class NamesFinalizeThread(FakeSTT):
    def __init__(self):
        super().__init__(["where is my order"])
        self.threads = []

    def open_stream(self, sample_rate):
        stream = super().open_stream(sample_rate)
        finalize = stream.finalize

        def named():
            self.threads.append(threading.current_thread().name)
            return finalize()

        stream.finalize = named
        return stream


def test_the_app_runs_speech_to_text_on_the_given_executor():
    stt = NamesFinalizeThread()

    async def main(executor):
        app = create_app(lambda: agent(stt=stt), authorize=anyone, executor=executor)
        client = Client(app)
        client.say()
        client.control({"type": "stop"})
        await client.task

    with ThreadPoolExecutor(1, thread_name_prefix="speech") as executor:
        run(main(executor))
    assert stt.threads and all(name.startswith("speech") for name in stt.threads)

"""The Twilio media-stream bridge, driven by an in-memory client."""

import asyncio
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from voice_agent_lab import Agent, FakeLLM, FakeSTT, FakeTTS
from voice_agent_lab.mediastream import create_stream_app
from voice_agent_lab.telephony import mulaw_decode, mulaw_encode
from voice_agent_lab.webhook import make_stream_token

NOW = 5000.0
SCOPE = {"type": "websocket", "path": "/stream", "headers": []}
SPEECH = base64.b64encode(mulaw_encode([10_000] * 160)).decode()  # 20 ms at 8 kHz
SILENCE = base64.b64encode(mulaw_encode([0] * 160)).decode()


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


def make_agent():
    return Agent(FakeSTT(["where is my order"]), FakeLLM(["It shipped today."]), FakeTTS(ms_per_char=10))


def start_event(call_sid="CA1", token=None, **extra):
    token = make_stream_token("secret", call_sid, now=NOW) if token is None else token
    start = {"callSid": call_sid, "streamSid": "MZ1", "customParameters": {"token": token}, **extra}
    return {"event": "start", "start": start, "streamSid": "MZ1"}


class Phone:
    """A stand-in for Twilio: sends events, answers marks like Twilio does."""

    def __init__(self, factory=make_agent, acknowledge=True, **options):
        app = create_stream_app(factory, token_secret="secret", clock=lambda: NOW, **options)
        self.sent = []
        self._acknowledge = acknowledge
        self._inbox = asyncio.Queue()
        self._inbox.put_nowait({"type": "websocket.connect"})
        self.task = asyncio.create_task(app(SCOPE, self._inbox.get, self._send))

    async def _send(self, message):
        self.sent.append(message)
        body = json.loads(message["text"]) if message.get("text") else {}
        if self._acknowledge and body.get("event") == "mark":
            self.event({"event": "mark", "streamSid": "MZ1", "mark": body["mark"]})

    def event(self, body):
        self._inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(body)})

    def media(self, payload, track="inbound"):
        self.event({"event": "media", "streamSid": "MZ1", "media": {"track": track, "payload": payload}})

    def begin(self, **options):
        self.event({"event": "connected", "protocol": "Call", "version": "1.0.0"})
        self.event(start_event(**options))

    def say(self):
        for payload in [SPEECH] * 30 + [SILENCE] * 20:
            self.media(payload)

    @property
    def twilio_events(self):
        return [json.loads(m["text"]) for m in self.sent if m.get("text")]

    @property
    def codes(self):
        return [m["code"] for m in self.sent if m["type"] == "websocket.close"]


def test_a_call_is_answered_with_marked_mulaw_audio():
    # stop means hang-up, so wait for the reply to finish before sending it
    async def to_the_end():
        phone = Phone()
        phone.begin()
        phone.say()
        await asyncio.sleep(0.5)
        phone.event({"event": "stop", "streamSid": "MZ1"})
        await phone.task
        return phone

    phone = run(to_the_end())
    events = phone.twilio_events
    kinds = [e["event"] for e in events]
    assert "media" in kinds and "mark" in kinds
    assert all(e["streamSid"] == "MZ1" for e in events)
    audio = b"".join(base64.b64decode(e["media"]["payload"]) for e in events if e["event"] == "media")
    # 17 characters at 10 ms each, 8 samples a millisecond, one mu-law byte a sample
    assert abs(len(audio) - len("It shipped today.") * 80) <= 4
    assert max(abs(s) for s in mulaw_decode(audio)) > 1000  # it is sound, not silence
    marks = [e["mark"]["name"] for e in events if e["event"] == "mark"]
    assert marks and marks == [str(i) for i in range(1, len(marks) + 1)]
    assert phone.codes == [1000]


def test_media_is_sent_before_the_mark_that_follows_it():
    async def main():
        phone = Phone()
        phone.begin()
        phone.say()
        await asyncio.sleep(0.5)
        phone.event({"event": "stop"})
        await phone.task
        return [e["event"] for e in phone.twilio_events]

    kinds = run(main())
    assert kinds[0] == "media" and kinds[kinds.index("mark") - 1] == "media"


@pytest.mark.parametrize(
    "token",
    ["", "garbage", make_stream_token("secret", "CA1", now=NOW - 120), make_stream_token("secret", "CA2", now=NOW)],
)
def test_a_bad_token_never_starts_a_call(token):
    built = []

    def factory():
        built.append(1)
        return make_agent()

    async def main():
        phone = Phone(factory)
        phone.begin(token=token)
        await phone.task
        return phone

    phone = run(main())
    assert phone.codes == [1008] and not built and not phone.twilio_events


def test_start_without_a_token_is_refused():
    async def main():
        phone = Phone()
        event = start_event()
        del event["start"]["customParameters"]
        phone.event(event)
        await phone.task
        return phone.codes

    assert run(main()) == [1008]


@pytest.mark.parametrize(
    "event",
    [{"event": "media", "media": {"payload": SPEECH}}, {"event": "bogus"}, {"hello": 1}],
)
def test_media_before_start_is_refused(event):
    async def main():
        phone = Phone()
        phone.event(event)
        await phone.task
        return phone.codes

    assert run(main()) == [1008]


@pytest.mark.parametrize("payload", ["not base64!!", 12, None])
def test_bad_audio_ends_the_call(payload):
    async def main():
        phone = Phone()
        phone.begin()
        phone.media(payload)
        await phone.task
        return phone.codes

    assert run(main()) == [1008]


def test_non_json_ends_the_call():
    async def main():
        phone = Phone()
        phone._inbox.put_nowait({"type": "websocket.receive", "text": "{nope"})
        await phone.task
        return phone.codes

    assert run(main()) == [1008]


def test_outbound_track_audio_is_ignored():
    async def main():
        phone = Phone()
        phone.begin()
        for payload in [SPEECH] * 30 + [SILENCE] * 20:
            phone.media(payload, track="outbound")
        await asyncio.sleep(0.2)
        phone.event({"event": "stop"})
        await phone.task
        return phone.twilio_events

    assert run(main()) == []


def test_hanging_up_mid_reply_stops_cleanly():
    async def main():
        phone = Phone(acknowledge=False)
        phone.begin()
        phone.say()
        await asyncio.sleep(0.1)
        phone._inbox.put_nowait({"type": "websocket.disconnect", "code": 1006})
        await phone.task
        return phone

    run(main())  # finishing without a hang or an exception is the assertion


def test_interrupting_the_agent_sends_clear():
    def factory():
        return Agent(
            FakeSTT(["order", "stop that"]),
            FakeLLM(["A long answer about your order."]),
            FakeTTS(ms_per_char=10),
        )

    async def main():
        phone = Phone(factory, acknowledge=False)
        phone.begin()
        phone.say()
        while not any(e["event"] == "media" for e in phone.twilio_events):
            await asyncio.sleep(0.001)
        for payload in [SPEECH] * 30 + [SILENCE] * 20:
            phone.media(payload)
        await asyncio.sleep(0.3)
        phone.event({"event": "stop"})
        await phone.task
        return [e["event"] for e in phone.twilio_events]

    assert "clear" in run(main())


def test_a_non_websocket_scope_is_ignored():
    app = create_stream_app(make_agent, token_secret="secret")
    run(app({"type": "http"}, None, None))


def test_an_empty_secret_is_rejected():
    with pytest.raises(ValueError):
        create_stream_app(make_agent, token_secret="")


def test_the_stream_app_passes_the_executor_to_the_call():
    threads = []

    def factory():
        inner = FakeSTT(["where is my order"])

        class STT:
            def open_stream(self, sample_rate):
                threads.append(threading.current_thread().name)
                return inner.open_stream(sample_rate)

        return Agent(STT(), FakeLLM(["It shipped today."]), FakeTTS(ms_per_char=10))

    async def main(executor):
        phone = Phone(factory, executor=executor)
        phone.begin()
        while not threads:
            await asyncio.sleep(0.001)
        phone.event({"event": "stop", "streamSid": "MZ1"})
        await phone.task

    with ThreadPoolExecutor(1, thread_name_prefix="speech") as executor:
        run(main(executor))
    assert threads[0].startswith("speech")

"""Health checks, the cap on calls, and draining before shutdown."""

import asyncio
import json

import pytest

from voice_agent_lab.lifecycle import CallGate


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 10))


class Connection:
    """Drives one ASGI WebSocket connection by hand."""

    def __init__(self, app):
        self.sent = []
        self.inbox = asyncio.Queue()
        self.inbox.put_nowait({"type": "websocket.connect"})
        self.task = asyncio.create_task(app({"type": "websocket"}, self.inbox.get, self._send))

    async def _send(self, message):
        self.sent.append(message)

    def hang_up(self):
        self.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})


async def until_hangup(scope, receive, send):
    """Accepts, then stays on the line until the client leaves."""
    await receive()
    await send({"type": "websocket.accept"})
    while (await receive())["type"] != "websocket.disconnect":
        pass


async def settle():
    for _ in range(10):
        await asyncio.sleep(0)


async def get(app, path):
    sent = []

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        sent.append(message)

    await app({"type": "http", "method": "GET", "path": path}, receive, send)
    body = sent[1]["body"]
    return sent[0]["status"], json.loads(body) if body else None


def test_health_reports_the_revision_that_is_running():
    async def go():
        return await get(CallGate(until_hangup, revision="abc123"), "/healthz")

    assert run(go()) == (200, {"status": "ok", "revision": "abc123"})


def test_other_http_paths_go_to_the_wrapped_app():
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 426, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def go():
        return await get(CallGate(inner), "/elsewhere")

    assert run(go()) == (426, None)


def test_a_call_over_the_cap_is_refused_and_a_hangup_frees_the_place():
    async def go():
        gate = CallGate(until_hangup, max_calls=1)
        first = Connection(gate)
        await settle()
        ready_when_full = (await get(gate, "/readyz"))[0]
        second = Connection(gate)
        await second.task
        first.hang_up()
        await first.task
        third = Connection(gate)
        await settle()
        third_answer = third.sent[0]["type"]
        third.hang_up()
        await third.task
        return ready_when_full, second.sent, third_answer, gate.active_calls

    ready, second, third, active = run(go())
    assert ready == 503
    assert second == [{"type": "websocket.close", "code": 1013}]
    assert third == "websocket.accept"
    assert active == 0


def test_draining_fails_readiness_refuses_new_calls_and_waits_for_current_ones():
    async def go():
        gate = CallGate(until_hangup)
        call = Connection(gate)
        await settle()
        draining = asyncio.create_task(gate.drain(timeout_s=5))
        await settle()
        probes = (await get(gate, "/readyz"))[0], (await get(gate, "/healthz"))[0]
        late = Connection(gate)
        await late.task
        finished_early = draining.done()
        call.hang_up()
        cut = await draining
        return probes, late.sent, finished_early, cut, call.sent

    probes, late, finished_early, cut, call = run(go())
    assert probes == (503, 200)  # alive, but send no new traffic
    assert late == [{"type": "websocket.close", "code": 1013}]
    assert not finished_early
    assert cut == 0
    assert [message["type"] for message in call] == ["websocket.accept"]


def test_calls_still_running_at_the_deadline_are_cut_and_told_to_come_back():
    cleaned_up = []

    async def inner(scope, receive, send):
        try:
            await until_hangup(scope, receive, send)
        finally:
            cleaned_up.append(True)

    async def go():
        gate = CallGate(inner)
        call = Connection(gate)
        await settle()
        cut = await gate.drain(timeout_s=0.01)
        await call.task
        return cut, call.sent, gate.active_calls

    cut, sent, active = run(go())
    assert cut == 1
    assert sent[-1] == {"type": "websocket.close", "code": 1012}
    assert cleaned_up == [True]
    assert active == 0


def test_cancelling_the_connection_cancels_the_call_inside_it():
    async def go():
        gate = CallGate(until_hangup)
        call = Connection(gate)
        await settle()
        call.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call.task
        return gate.active_calls

    assert run(go()) == 0


def test_a_failure_inside_the_call_is_not_swallowed():
    async def broken(scope, receive, send):
        raise RuntimeError("boom")

    async def go():
        gate = CallGate(broken)
        with pytest.raises(RuntimeError, match="boom"):
            await Connection(gate).task
        return gate.active_calls

    assert run(go()) == 0


def test_a_cap_below_one_is_rejected():
    with pytest.raises(ValueError):
        CallGate(until_hangup, max_calls=0)

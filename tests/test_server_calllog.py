"""Calls served over the WebSocket apps end up in the call log."""

import asyncio

import pytest
from test_mediastream import Phone
from test_server import Client, agent, anyone, run, until

from voice_agent_lab.calllog import CallLog, LogWriter
from voice_agent_lab.server import create_app


@pytest.fixture
def log():
    store = CallLog.sqlite(":memory:")
    store.migrate()
    return store


def only_call(log, writer):
    assert writer.close()
    (summary,) = log.recent_calls()
    return log.get_call(summary.call_id)


def test_a_completed_call_is_logged_with_its_turn(log):
    writer = LogWriter(log)

    async def scenario():
        client = Client(create_app(agent, authorize=anyone, log=writer))
        client.say()
        client.control({"type": "stop"})
        await client.task

    run(scenario())
    call = only_call(log, writer)

    assert (call.end_reason, call.external_id) == ("completed", None)
    assert call.ended_at >= call.started_at
    (turn,) = call.turns
    assert (turn.outcome, turn.user_text, turn.agent_text) == (
        "response_finished", "where is my order", "It shipped today.",
    )


def test_a_dropped_connection_logs_the_unfinished_turn(log, caplog):
    writer = LogWriter(log)

    async def scenario():
        client = Client(create_app(agent, authorize=anyone, log=writer), acknowledge=False)
        client.say()
        await until(lambda: client.heard)
        client.hang_up()
        await client.task

    run(scenario())
    call = only_call(log, writer)

    assert call.end_reason == "disconnected"
    assert [t.outcome for t in call.turns] == ["abandoned"]
    assert "call failed" not in caplog.text  # a hang-up is not a fault


@pytest.mark.parametrize("break_call, reason", [("text", "protocol_error"), ("factory", "setup_failed")])
def test_how_a_call_ended_is_recorded(log, break_call, reason):
    writer = LogWriter(log)

    def factory():
        if break_call == "factory":
            raise RuntimeError("no key")
        return agent()

    async def scenario():
        client = Client(create_app(factory, authorize=anyone, log=writer))
        if break_call == "text":
            client.text("not json")
        await client.task

    run(scenario())

    assert only_call(log, writer).end_reason == reason


def test_a_refused_caller_is_not_logged(log):
    writer = LogWriter(log)

    async def scenario():
        client = Client(create_app(agent, authorize=lambda scope: False, log=writer))
        await client.task

    run(scenario())
    assert writer.close()

    assert log.recent_calls() == []


def test_a_phone_call_is_logged_under_the_provider_call_id(log):
    writer = LogWriter(log)

    async def scenario():
        phone = Phone(log=writer)
        phone.begin(call_sid="CA42")
        phone.say()
        await asyncio.sleep(0.5)
        phone.event({"event": "stop"})
        await phone.task

    run(scenario())
    call = only_call(log, writer)

    assert call.external_id == "CA42"
    assert call.turns[0].user_text == "where is my order"

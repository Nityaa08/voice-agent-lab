import math

import pytest

from voice_agent_lab import (
    StreamingVAD,
    TurnAction,
    TurnConfig,
    TurnManager,
    TurnState,
    VADEvent,
)

START = VADEvent("speech_start", 0, 100)
END = VADEvent("speech_end", 500, 800)


def thinking() -> TurnManager:
    turns = TurnManager(TurnConfig(barge_in_ms=500))
    turns.on_frame(START, speech_ms=100)
    turns.on_frame(END, speech_ms=0)
    return turns


def speaking() -> TurnManager:
    turns = thinking()
    assert turns.agent_started_speaking(1)
    return turns


def test_starts_out_listening_with_no_turn():
    turns = TurnManager()
    assert turns.state is TurnState.LISTENING
    assert turns.turn_id == 0
    assert turns.on_frame(None, speech_ms=0) == []


def test_end_of_caller_speech_requests_a_response():
    turns = TurnManager()
    assert turns.on_frame(START, speech_ms=100) == []
    assert turns.on_frame(END, speech_ms=0) == [TurnAction("start_response", 1)]
    assert turns.state is TurnState.THINKING


def test_agent_speaks_then_goes_back_to_listening():
    turns = speaking()
    assert turns.state is TurnState.SPEAKING
    assert turns.agent_finished_speaking(1)
    assert turns.state is TurnState.LISTENING


def test_caller_resuming_while_thinking_cancels_the_response():
    turns = thinking()
    assert turns.on_frame(START, speech_ms=100) == [TurnAction("cancel_response", 1)]
    assert turns.state is TurnState.LISTENING
    assert turns.on_frame(END, speech_ms=0) == [TurnAction("start_response", 2)]


def test_reply_for_a_cancelled_turn_is_rejected():
    turns = thinking()
    turns.on_frame(START, speech_ms=100)
    assert not turns.agent_started_speaking(1)  # arrives while listening
    turns.on_frame(END, speech_ms=0)
    assert not turns.agent_started_speaking(1)  # arrives during the next turn
    assert turns.state is TurnState.THINKING
    assert turns.agent_started_speaking(2)


def test_short_speech_over_the_agent_is_ignored():
    turns = speaking()
    actions = turns.on_frame(START, speech_ms=100)
    actions += turns.on_frame(None, speech_ms=480)
    assert actions == []
    assert turns.on_frame(END, speech_ms=0) == [TurnAction("discard_speech", 1)]
    assert turns.state is TurnState.SPEAKING


def test_sustained_speech_over_the_agent_stops_playback_once():
    turns = speaking()
    turns.on_frame(START, speech_ms=100)
    assert turns.on_frame(None, speech_ms=500) == [TurnAction("stop_playback", 1)]
    assert turns.state is TurnState.LISTENING
    assert turns.on_frame(None, speech_ms=520) == []
    assert turns.on_frame(END, speech_ms=0) == [TurnAction("start_response", 2)]


def test_finish_notice_after_a_barge_in_is_rejected():
    turns = speaking()
    turns.on_frame(None, speech_ms=500)
    assert not turns.agent_finished_speaking(1)
    assert turns.state is TurnState.LISTENING


def test_caller_still_talking_when_the_agent_finishes_gets_a_response():
    turns = speaking()
    turns.on_frame(START, speech_ms=100)
    turns.agent_finished_speaking(1)
    assert turns.on_frame(END, speech_ms=0) == [TurnAction("start_response", 2)]


def test_start_and_finish_are_rejected_in_the_wrong_state():
    turns = TurnManager()
    assert not turns.agent_started_speaking(0)
    assert not turns.agent_finished_speaking(0)
    turns = thinking()
    assert not turns.agent_finished_speaking(1)
    assert turns.state is TurnState.THINKING


@pytest.mark.parametrize("barge_in_ms", [0, -1])
def test_bad_barge_in_setting_is_rejected(barge_in_ms):
    with pytest.raises(ValueError):
        TurnConfig(barge_in_ms=barge_in_ms)


def tone(ms: int) -> list[int]:
    return [int(8000 * math.sin(2 * math.pi * 440 * i / 16_000)) for i in range(16 * ms)]


def run_over_agent_speech(audio: list[int], barge_in_ms: int = 500):
    """Feed audio through a real VAD while the agent is speaking."""
    vad, turns = StreamingVAD(), TurnManager(TurnConfig(barge_in_ms=barge_in_ms))
    turns.on_frame(START, speech_ms=100)
    turns.on_frame(END, speech_ms=0)
    turns.agent_started_speaking(1)
    log = []
    for offset in range(0, len(audio) - 319, 320):
        event = vad.process(audio[offset : offset + 320])
        for action in turns.on_frame(event, vad.speech_ms):
            log.append(((offset // 320 + 1) * 20, action.kind))
    return log, turns


def test_backchannel_audio_does_not_interrupt_despite_the_endpointing_wait():
    # 300 ms of sound: the VAD only confirms it ended at 600 ms, past barge_in_ms.
    log, turns = run_over_agent_speech(tone(300) + [0] * 16 * 700)
    assert log == [(600, "discard_speech")]
    assert turns.state is TurnState.SPEAKING


def test_interrupting_audio_stops_playback_after_barge_in_ms():
    log, turns = run_over_agent_speech(tone(1000) + [0] * 16 * 700)
    assert log == [(500, "stop_playback"), (1300, "start_response")]
    assert turns.state is TurnState.THINKING


def test_a_short_sound_during_playback_is_discarded_when_it_ends():
    turns = speaking()
    assert turns.on_frame(START, speech_ms=100) == []
    assert turns.on_frame(END, speech_ms=0) == [TurnAction("discard_speech", 1)]
    assert turns.state is TurnState.SPEAKING

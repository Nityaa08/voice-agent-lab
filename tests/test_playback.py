import asyncio

import pytest

from voice_agent_lab.playback import AcknowledgedOutput, PlaybackError


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


def make(**options):
    sent = []
    options.setdefault("sample_rate", 16_000)
    return AcknowledgedOutput(sent.append, **options), sent


CHUNK = [1] * 1_600  # 100 ms at 16 kHz


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def test_a_chunk_is_sent_as_pcm_followed_by_a_mark():
    async def main():
        output, sent = make(lead_ms=100)
        await output.play([1, -2])
        return sent

    assert run(main()) == [b"\x01\x00\xfe\xff", {"type": "mark", "id": 1}]


def test_play_returns_once_unheard_audio_is_within_the_lead():
    async def main():
        output, _ = make(lead_ms=200)
        await output.play(CHUNK)
        await output.play(CHUNK)  # 200 ms unheard: still within the lead
        third = asyncio.create_task(output.play(CHUNK))
        await settle()
        waiting = not third.done()
        output.acknowledge(1)
        await third
        return waiting

    assert run(main()) is True


def test_drain_waits_until_the_client_has_played_everything():
    async def main():
        output, _ = make(lead_ms=1_000)
        await output.play(CHUNK)
        await output.play(CHUNK)
        drain = asyncio.create_task(output.drain())
        output.acknowledge(1)
        await settle()
        after_one = drain.done()
        output.acknowledge(2)
        await drain
        return after_one

    assert run(main()) is False


def test_acknowledging_a_later_mark_covers_the_earlier_ones():
    async def main():
        output, _ = make(lead_ms=1_000)
        await output.play(CHUNK)
        await output.play(CHUNK)
        output.acknowledge(2)
        await output.drain()
        return output.unheard_ms

    assert run(main()) == 0


def test_unknown_marks_are_ignored():
    async def main():
        output, _ = make(lead_ms=1_000)
        await output.play(CHUNK)
        output.acknowledge(99)  # never sent
        return output.unheard_ms

    assert run(main()) == 100


def test_clear_tells_the_client_and_forgets_unheard_audio():
    async def main():
        output, sent = make(lead_ms=1_000)
        await output.play(CHUNK)
        output.clear()
        await output.drain()  # returns at once
        output.acknowledge(1)  # a late reply for audio that was dropped
        await output.play(CHUNK)
        return output.unheard_ms, sent[-3:]

    unheard, last = run(main())
    assert unheard == 100
    assert last[0] == {"type": "clear"}
    assert last[2] == {"type": "mark", "id": 2}


def test_a_client_that_stops_acknowledging_is_an_error():
    async def main():
        output, _ = make(lead_ms=0, ack_timeout_s=0.02)
        await output.play([0] * 160)

    with pytest.raises(PlaybackError):
        run(main())


def test_the_time_limit_allows_for_the_length_of_the_audio():
    async def main():
        output, _ = make(lead_ms=0, ack_timeout_s=0.05)
        play = asyncio.create_task(output.play(CHUNK))
        await asyncio.sleep(0.1)  # past the margin, within audio length plus margin
        output.acknowledge(1)
        await play

    run(main())


def test_failing_the_output_releases_a_waiting_player():
    async def main():
        output, _ = make(lead_ms=0)
        play = asyncio.create_task(output.play(CHUNK))
        await settle()
        output.fail("connection lost")
        await play

    with pytest.raises(PlaybackError, match="connection lost"):
        run(main())


@pytest.mark.parametrize(
    "options", [{"sample_rate": 0}, {"lead_ms": -1}, {"ack_timeout_s": 0}]
)
def test_invalid_settings_are_rejected(options):
    with pytest.raises(ValueError):
        make(**options)


@pytest.mark.parametrize("ticks", [0, 1, 2])
def test_a_cancellation_arriving_with_an_acknowledgement_is_not_lost(ticks):
    # asyncio.wait_for before Python 3.12 can swallow this; an interrupted reply
    # would then carry on playing
    async def main():
        output, _ = make(lead_ms=0)
        play = asyncio.create_task(output.play(CHUNK))
        await settle()
        output.acknowledge(1)
        for _ in range(ticks):  # land the cancel at each step of the wake-up
            await asyncio.sleep(0)
        accepted = play.cancel()  # False if play() had already returned
        await asyncio.wait([play])
        return accepted, play.cancelled()

    accepted, cancelled = run(main())
    assert cancelled is accepted

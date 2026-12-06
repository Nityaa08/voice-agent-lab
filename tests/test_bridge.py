import asyncio
import threading

import pytest

from voice_agent_lab.bridge import ThreadedStream


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 5))


class Source:
    """An iterator that records what was pulled from it and whether it was closed."""

    def __init__(self, count):
        self.count = count
        self.pulled = 0
        self.closed = threading.Event()
        self.thread = None

    def items(self):
        try:
            for number in range(self.count):
                self.thread = threading.current_thread()
                self.pulled += 1
                yield number
        finally:
            self.closed.set()


def test_items_arrive_in_order_from_another_thread():
    source = Source(5)

    async def main():
        return [item async for item in ThreadedStream(source.items(), max_buffered=2)]

    assert run(main()) == [0, 1, 2, 3, 4]
    assert source.thread is not threading.main_thread()
    assert source.closed.wait(1)


def test_a_slow_consumer_holds_the_source_back():
    source = Source(100)

    async def main():
        stream = ThreadedStream(source.items(), max_buffered=3)
        await asyncio.sleep(0.1)
        before = source.pulled
        await stream.__anext__()
        await asyncio.sleep(0.1)
        after = source.pulled
        stream.close()
        return before, after

    assert run(main()) == (3, 4)


def test_close_stops_and_closes_a_source_that_is_waiting_for_room():
    source = Source(100)

    async def main():
        stream = ThreadedStream(source.items(), max_buffered=1)
        await stream.__anext__()
        stream.close()
        stream.close()  # twice is harmless
        assert await asyncio.to_thread(source.closed.wait, 1)
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

    run(main())
    assert source.pulled <= 2


def test_close_does_not_wait_for_a_blocked_source_but_discards_its_late_item():
    release, closed = threading.Event(), threading.Event()
    pulled = []

    def blocked():
        try:
            release.wait(5)
            pulled.append("late")
            yield "late"
            pulled.append("more")
            yield "more"
        finally:
            closed.set()

    async def main():
        stream = ThreadedStream(blocked(), max_buffered=2)
        await asyncio.sleep(0.05)
        stream.close()  # returns while the source is still blocked
        assert not closed.is_set()
        release.set()
        assert await asyncio.to_thread(closed.wait, 1)
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()

    run(main())
    assert pulled == ["late"]


def test_an_error_in_the_source_is_raised_after_the_items_before_it():
    def failing():
        yield 1
        raise KeyError("boom")

    async def main():
        stream = ThreadedStream(failing(), max_buffered=4)
        first = await stream.__anext__()
        with pytest.raises(KeyError):
            await stream.__anext__()
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()
        return first

    assert run(main()) == 1


def test_the_buffer_must_hold_at_least_one_item():
    async def main():
        ThreadedStream(iter([]), max_buffered=0)

    with pytest.raises(ValueError):
        run(main())


def test_close_wakes_a_reader_that_is_waiting():
    release = threading.Event()

    def blocked():
        release.wait(5)
        yield 1

    async def main():
        stream = ThreadedStream(blocked(), max_buffered=1)
        reader = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0.05)
        stream.close()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(reader, 1)
        release.set()

    run(main())

"""Run a blocking iterator in its own thread and read it from asyncio.

The model and speech interfaces are ordinary iterators that block while they
wait for the network. :class:`ThreadedStream` keeps that waiting off the event
loop and adds the two things a pipeline needs:

* **Backpressure.** At most ``max_buffered`` items are produced ahead of the
  reader; the source is not asked for more until one has been taken.
* **Cancellation.** :meth:`ThreadedStream.close` returns at once. The source is
  closed by its own thread, because a Python generator cannot be closed while
  another thread is running it.

Known limit: a source blocked in a read is not interrupted. Its thread notices
the close when the read returns, so cost stops then (bounded by the adapter's
timeout), though nothing more reaches the reader.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Generic, Iterator, TypeVar

T = TypeVar("T")


class ThreadedStream(Generic[T]):
    """An async iterator over ``source``. Create it inside a running event loop.

    One task reads it. Call :meth:`close` from the event loop when done,
    including after an early exit.
    """

    def __init__(self, source: Iterator[T], max_buffered: int) -> None:
        if max_buffered <= 0:
            raise ValueError("max_buffered must be positive")
        self._source = source
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue = asyncio.Queue()  # bounded by the slots below
        self._slots = threading.Semaphore(max_buffered)
        self._closed = threading.Event()
        self._ended = False
        # daemon: a source stuck in a read must not stop the process from exiting
        threading.Thread(target=self._produce, daemon=True).start()

    def __aiter__(self) -> "ThreadedStream[T]":
        return self

    async def __anext__(self) -> T:
        if self._ended or self._closed.is_set():
            raise StopAsyncIteration
        kind, value = await self._queue.get()
        if self._closed.is_set():  # closed while this reader was waiting
            raise StopAsyncIteration
        if kind == "item":
            self._slots.release()
            return value
        self._ended = True
        if kind == "error":
            raise value
        raise StopAsyncIteration

    def close(self) -> None:
        if not self._closed.is_set():
            self._closed.set()
            self._slots.release()  # wake a producer that is waiting for room
            self._queue.put_nowait(("end", None))  # and a reader waiting for an item

    def _produce(self) -> None:
        try:
            while True:
                self._slots.acquire()
                if self._closed.is_set():
                    break
                try:
                    item = next(self._source)
                except StopIteration:
                    self._deliver("end", None)
                    break
                if self._closed.is_set():
                    break
                self._deliver("item", item)
        except BaseException as error:  # re-raised on the reading side
            self._deliver("error", error)
        finally:
            close = getattr(self._source, "close", None)
            if close:
                close()

    def _deliver(self, kind: str, value: object) -> None:
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, (kind, value))
        except RuntimeError:  # the event loop has shut down
            self._closed.set()

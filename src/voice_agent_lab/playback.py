"""Playback on the far side of a connection, confirmed by the client.

Sending audio is not the same as the caller hearing it: the client buffers it
and plays it in real time. :class:`AcknowledgedOutput` follows each chunk with a
numbered mark, which the client sends back once playback reaches it. That gives
the pipeline three things:

* :meth:`~AcknowledgedOutput.play` stays at most ``lead_ms`` ahead of what has
  been heard. The lead is audio in hand at the client, so that a late packet
  does not leave a gap.
* :meth:`~AcknowledgedOutput.drain` returns once everything has been heard.
* :meth:`~AcknowledgedOutput.clear` tells the client to drop what it holds.

``send`` is called with ``bytes`` (16-bit little-endian PCM) or a ``dict``
(a control message). It must not block and must keep the order of calls.

Known limit: the marks are only as honest as the client. One that echoes them on
arrival rather than after playback defeats the pacing.
"""

from __future__ import annotations

import asyncio
from typing import Callable, Sequence, Union

from .telephony import pcm16_to_bytes

Outgoing = Union[bytes, dict]


class PlaybackError(Exception):
    """The client can no longer be relied on to play audio."""


class AcknowledgedOutput:
    """An :class:`~voice_agent_lab.pipeline.AudioOutput` for a remote player.

    Use it from one event loop. ``ack_timeout_s`` is how long past the length of
    the unheard audio to wait for a mark before giving up.
    """

    def __init__(
        self,
        send: Callable[[Outgoing], None],
        sample_rate: int,
        lead_ms: int = 200,
        ack_timeout_s: float = 5.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if lead_ms < 0:
            raise ValueError("lead_ms must not be negative")
        if ack_timeout_s <= 0:
            raise ValueError("ack_timeout_s must be positive")
        self.sample_rate = sample_rate
        self._send = send
        self._lead = sample_rate * lead_ms // 1000  # in samples
        self._ack_timeout_s = ack_timeout_s
        self._last_id = 0
        self._pending: dict[int, int] = {}  # mark id -> samples, oldest first
        self._progress = asyncio.Event()
        self._failure: str | None = None

    @property
    def unheard_ms(self) -> int:
        """Audio sent and not yet confirmed as played."""
        return sum(self._pending.values()) * 1000 // self.sample_rate

    async def play(self, samples: Sequence[int]) -> None:
        """Send one chunk and return once no more than the lead is unheard."""
        self._check()
        self._last_id += 1
        self._pending[self._last_id] = len(samples)
        self._send(pcm16_to_bytes(samples))
        self._send({"type": "mark", "id": self._last_id})
        await self._wait_until(self._lead)

    async def drain(self) -> None:
        await self._wait_until(0)

    def clear(self) -> None:
        self._pending.clear()
        self._send({"type": "clear"})
        self._progress.set()

    def acknowledge(self, mark_id: int) -> None:
        """The client has played everything up to this mark."""
        if mark_id not in self._pending:
            return  # repeated, cleared or never sent
        for pending_id in [i for i in self._pending if i <= mark_id]:
            del self._pending[pending_id]
        self._progress.set()

    def fail(self, reason: str) -> None:
        """Release anyone waiting: the connection is no longer usable."""
        self._failure = reason
        self._progress.set()

    def _check(self) -> None:
        if self._failure:
            raise PlaybackError(self._failure)

    async def _wait_until(self, limit: int) -> None:
        while True:
            self._check()
            unheard = sum(self._pending.values())
            if unheard <= limit:
                return
            self._progress.clear()
            timeout = unheard / self.sample_rate + self._ack_timeout_s
            # not wait_for: before Python 3.12 it can swallow a cancellation
            waiter = asyncio.ensure_future(self._progress.wait())
            try:
                done, _ = await asyncio.wait([waiter], timeout=timeout)
            finally:
                waiter.cancel()
            if not done:
                raise PlaybackError("client stopped acknowledging audio")

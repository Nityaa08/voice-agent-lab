"""What a server needs to be deployed: health checks, a cap on calls, draining.

:class:`CallGate` wraps the app from :func:`~voice_agent_lab.server.create_app`.

* ``GET /healthz`` answers 200 while the process can answer at all. A platform
  restarts a container that fails it.
* ``GET /readyz`` answers 503 while no new call would be taken (full, or
  draining). A load balancer stops sending traffic to a server that fails it.
* A call over ``max_calls`` is refused before it is accepted.
* :meth:`CallGate.drain` refuses new calls, lets current ones finish, and cuts
  those still running at the deadline with close code 1012 (service restart).

Refusals happen before the WebSocket is accepted, so the client sees an HTTP
403 at the handshake and not the close code.
"""

from __future__ import annotations

import asyncio
import json
import logging

from .server import Receive, Scope, Send

logger = logging.getLogger(__name__)

SERVICE_RESTART, TRY_AGAIN_LATER = 1012, 1013
_CLOSE_TIMEOUT_S = 2.0  # for a client that has stopped reading


class CallGate:
    def __init__(self, app, *, max_calls: int = 20, revision: str = "unknown") -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1")
        self._app = app
        self._max_calls = max_calls
        self._revision = revision
        # each running call, and a future that resolves once it is fully over
        self._calls: dict[asyncio.Task, asyncio.Future] = {}
        self.draining = False

    @property
    def active_calls(self) -> int:
        return len(self._calls)

    @property
    def ready(self) -> bool:
        return not self.draining and self.active_calls < self._max_calls

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await self._call(scope, receive, send)
        elif scope["type"] == "http" and scope.get("path") in ("/healthz", "/readyz"):
            await self._probe(scope["path"], send)
        else:
            await self._app(scope, receive, send)

    async def _probe(self, path: str, send: Send) -> None:
        ok = path == "/healthz" or self.ready
        body = {"status": "ok" if ok else "unavailable", "revision": self._revision}
        data = json.dumps(body).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(data)).encode()),
        ]
        await send({"type": "http.response.start", "status": 200 if ok else 503, "headers": headers})
        await send({"type": "http.response.body", "body": data})

    async def _call(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.ready:
            await receive()  # websocket.connect
            await send({"type": "websocket.close", "code": TRY_AGAIN_LATER})
            return
        # no await between the check above and taking the place below
        call = asyncio.create_task(self._app(scope, receive, send))
        over = self._calls[call] = asyncio.get_running_loop().create_future()
        try:
            try:
                await asyncio.wait([call])
            except asyncio.CancelledError:
                call.cancel()
                await asyncio.wait([call])
                raise
            if not call.cancelled():
                call.result()  # raise what the call raised
                return
            try:  # cut by drain(): say why
                closing = send({"type": "websocket.close", "code": SERVICE_RESTART})
                await asyncio.wait_for(closing, _CLOSE_TIMEOUT_S)
            except Exception as error:
                logger.info("could not close: %s", error)
        finally:
            del self._calls[call]
            over.set_result(None)

    async def drain(self, timeout_s: float) -> int:
        """Stop taking calls and wait for the current ones.

        Returns how many had to be cut off.
        """
        self.draining = True
        calls = dict(self._calls)
        if not calls:
            return 0
        _, running = await asyncio.wait(calls.values(), timeout=timeout_s)
        cut = [call for call, over in calls.items() if over in running]
        for call in cut:
            call.cancel()
        if cut:
            await asyncio.wait(running, timeout=2 * _CLOSE_TIMEOUT_S)
        return len(cut)

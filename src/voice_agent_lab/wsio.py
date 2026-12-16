"""A small WebSocket (RFC 6455) server and client over asyncio, standard library only.

It exists so that the ASGI app in :mod:`voice_agent_lab.server` can be run and
tested over a real TCP socket without a third-party WebSocket package.
:func:`serve` runs any ASGI app's WebSocket scope; :func:`connect` is a client
for tests and scripts. For production traffic use an established server such as
uvicorn with ``websockets`` installed.

Supported: the opening handshake, text and binary messages, fragmentation,
ping/pong and close. Not supported: extensions (compression), subprotocol
negotiation, and request bodies. ``serve(..., plain_http=True)`` also passes
GET and HEAD requests to the app, which is enough for health checks. TLS is
available through ``ssl``, though a deployment usually ends it at a proxy.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import ssl as ssl_module
import struct
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Awaitable, Callable
from urllib.parse import urlsplit

_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # fixed by RFC 6455 section 1.3
_CONTINUATION, _TEXT, _BINARY, _CLOSE, _PING, _PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
NORMAL, PROTOCOL_ERROR, TOO_BIG = 1000, 1002, 1009
_MAX_HEADER_BYTES = 16_384

ASGIApp = Callable[[dict, Callable[[], Awaitable[dict]], Callable[[dict], Awaitable[None]]], Awaitable[None]]


class WebSocketError(Exception):
    """The peer broke the protocol, or the connection ended."""

    def __init__(self, message: str, code: int = PROTOCOL_ERROR) -> None:
        super().__init__(message)
        self.code = code


def accept_key(key: str) -> str:
    """The ``Sec-WebSocket-Accept`` value that answers a client's key."""
    return base64.b64encode(hashlib.sha1(key.encode() + _GUID).digest()).decode()


def encode_frame(opcode: int, payload: bytes, *, mask: bool, fin: bool = True) -> bytes:
    """Build one frame. Clients must mask; servers must not."""
    head = bytes([(0x80 if fin else 0) | opcode])
    size = len(payload)
    flag = 0x80 if mask else 0
    if size < 126:
        head += bytes([flag | size])
    elif size < 65_536:
        head += bytes([flag | 126]) + struct.pack(">H", size)
    else:
        head += bytes([flag | 127]) + struct.pack(">Q", size)
    if not mask:
        return head + payload
    key = os.urandom(4)
    # XOR the whole payload at once: much faster than a Python loop per byte
    keyed = (key * (size // 4 + 1))[:size]
    masked = (int.from_bytes(payload, "big") ^ int.from_bytes(keyed, "big")).to_bytes(size, "big")
    return head + key + masked


@dataclass(frozen=True)
class Frame:
    fin: bool
    opcode: int
    payload: bytes
    masked: bool


async def read_frame(reader: asyncio.StreamReader, max_bytes: int) -> Frame:
    """Read one frame, refusing a payload longer than ``max_bytes``."""
    try:
        first, second = await reader.readexactly(2)
        if first & 0x70:
            raise WebSocketError("reserved bits set (no extensions were negotiated)")
        opcode, masked, size = first & 0x0F, bool(second & 0x80), second & 0x7F
        if size == 126:
            (size,) = struct.unpack(">H", await reader.readexactly(2))
        elif size == 127:
            (size,) = struct.unpack(">Q", await reader.readexactly(8))
        if size > max_bytes:
            raise WebSocketError("message too large", TOO_BIG)
        if opcode >= 0x8 and (size > 125 or not first & 0x80):
            raise WebSocketError("control frames must be short and unfragmented")
        key = await reader.readexactly(4) if masked else b""
        payload = await reader.readexactly(size)
    except asyncio.IncompleteReadError:
        raise WebSocketError("connection closed", 1006) from None
    if masked and size:
        keyed = (key * (size // 4 + 1))[:size]
        payload = (int.from_bytes(payload, "big") ^ int.from_bytes(keyed, "big")).to_bytes(size, "big")
    return Frame(bool(first & 0x80), opcode, payload, masked)


async def _read_message(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    max_bytes: int,
    *,
    expect_masked: bool,
    mask_replies: bool,
) -> tuple[int, bytes]:
    """Return ``(opcode, data)`` of the next whole message; a close is ``(_CLOSE, payload)``.

    Answers pings itself. Joins fragments, counting their total against ``max_bytes``.
    """
    opcode, parts, total = None, [], 0
    while True:
        frame = await read_frame(reader, max_bytes)
        if frame.masked != expect_masked:
            raise WebSocketError("wrong masking")
        if frame.opcode == _PING:
            writer.write(encode_frame(_PONG, frame.payload, mask=mask_replies))
            continue
        if frame.opcode == _PONG:
            continue
        if frame.opcode == _CLOSE:
            return _CLOSE, frame.payload
        if frame.opcode == _CONTINUATION:
            if opcode is None:
                raise WebSocketError("continuation without a start")
        elif frame.opcode in (_TEXT, _BINARY):
            if opcode is not None:
                raise WebSocketError("new message inside a fragmented one")
            opcode = frame.opcode
        else:
            raise WebSocketError("unknown opcode")
        total += len(frame.payload)
        if total > max_bytes:
            raise WebSocketError("message too large", TOO_BIG)
        parts.append(frame.payload)
        if frame.fin:
            return opcode, b"".join(parts)


def _close_payload(code: int, reason: str = "") -> bytes:
    return struct.pack(">H", code) + reason.encode()[:100]


async def _read_headers(reader: asyncio.StreamReader) -> tuple[str, list[tuple[str, str]]]:
    raw = await reader.readuntil(b"\r\n\r\n")
    if len(raw) > _MAX_HEADER_BYTES:
        raise ValueError("request headers too large")
    lines = raw.decode("latin-1").split("\r\n")
    headers = []
    for line in lines[1:]:
        if line:
            name, _, value = line.partition(":")
            headers.append((name.strip().lower(), value.strip()))
    return lines[0], headers


async def _refuse(writer: asyncio.StreamWriter, status: str) -> None:
    writer.write(f"HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode())
    await writer.drain()


async def _handle(
    app: ASGIApp,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    max_bytes: int,
    handshake_timeout_s: float,
    plain_http: bool,
) -> None:
    try:
        try:
            request, headers = await asyncio.wait_for(_read_headers(reader), handshake_timeout_s)
            method, target, _ = request.split(" ")
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ValueError):
            await _refuse(writer, "400 Bad Request")
            return
        fields = dict(headers)
        key = fields.get("sec-websocket-key", "")
        upgrading = (
            method == "GET"
            and fields.get("upgrade", "").lower() == "websocket"
            and "upgrade" in fields.get("connection", "").lower()
        )
        path, _, query = target.partition("?")
        if plain_http and method in ("GET", "HEAD") and "upgrade" not in fields:
            await _answer_http(app, method, path, query, headers, writer)
            return
        if not upgrading or not key:
            await _refuse(writer, "426 Upgrade Required")
            return
        if fields.get("sec-websocket-version") != "13":
            await _refuse(writer, "400 Bad Request")
            return
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "path": path,
            "query_string": query.encode(),
            "headers": [(n.encode("latin-1"), v.encode("latin-1")) for n, v in headers],
            "subprotocols": [],
        }
        await _Connection(app, scope, key, reader, writer, max_bytes).run()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


async def _answer_http(
    app: ASGIApp,
    method: str,
    path: str,
    query: str,
    headers: list[tuple[str, str]],
    writer: asyncio.StreamWriter,
) -> None:
    """One bodiless request, one response, then the connection closes."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "query_string": query.encode(),
        "headers": [(n.encode("latin-1"), v.encode("latin-1")) for n, v in headers],
    }
    status, sent_headers, body = 500, [], []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        nonlocal status, sent_headers
        if message["type"] == "http.response.start":
            status, sent_headers = message["status"], list(message.get("headers", ()))
        else:
            body.append(message.get("body", b""))

    await app(scope, receive, send)
    data = b"".join(body)
    lines = [f"HTTP/1.1 {status} {HTTPStatus(status).phrase}".encode()]
    lines += [n + b": " + v for n, v in sent_headers if n.lower() not in (b"content-length", b"connection")]
    lines += [f"content-length: {len(data)}".encode(), b"connection: close"]
    writer.write(b"\r\n".join(lines) + b"\r\n\r\n" + (b"" if method == "HEAD" else data))
    await writer.drain()


class _Connection:
    """Joins one socket to one ASGI app: the app's ``send`` writes frames,
    and a reader task turns incoming frames into ``receive`` messages."""

    def __init__(self, app, scope, key, reader, writer, max_bytes) -> None:
        self._app, self._scope, self._key = app, scope, key
        self._reader, self._writer, self._max = reader, writer, max_bytes
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._inbox.put_nowait({"type": "websocket.connect"})
        self._state = "connecting"  # then "open", then "closed"

    async def run(self) -> None:
        pump = asyncio.create_task(self._pump())
        try:
            await self._app(self._scope, self._inbox.get, self._send)
        except Exception:
            if self._state == "open":
                await self._close(1011)
            raise
        finally:
            pump.cancel()
            await asyncio.wait([pump])
        if self._state == "open":
            await self._close(NORMAL)  # the app returned without closing
        elif self._state == "connecting":
            await _refuse(self._writer, "500 Internal Server Error")

    async def _send(self, message: dict) -> None:
        kind = message["type"]
        if kind == "websocket.accept":
            self._writer.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                    f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accept_key(self._key)}\r\n\r\n"
                ).encode()
            )
            self._state = "open"
        elif kind == "websocket.close":
            if self._state == "connecting":
                self._state = "closed"
                await _refuse(self._writer, "403 Forbidden")
            elif self._state == "open":
                await self._close(message.get("code", NORMAL))
        elif kind == "websocket.send":
            if self._state != "open":
                raise ConnectionError("the connection is not open")
            if message.get("bytes") is not None:
                frame = encode_frame(_BINARY, message["bytes"], mask=False)
            else:
                frame = encode_frame(_TEXT, message["text"].encode(), mask=False)
            self._writer.write(frame)
        await self._writer.drain()

    async def _close(self, code: int) -> None:
        self._state = "closed"
        try:
            self._writer.write(encode_frame(_CLOSE, _close_payload(code), mask=False))
            await self._writer.drain()
        except ConnectionError:
            pass

    async def _pump(self) -> None:
        """Feed incoming messages to the app until the socket ends."""
        code = 1006
        try:
            while True:
                opcode, data = await _read_message(
                    self._reader, self._writer, self._max, expect_masked=True, mask_replies=False
                )
                if opcode == _CLOSE:
                    code = struct.unpack(">H", data[:2])[0] if len(data) >= 2 else NORMAL
                    break
                if opcode == _TEXT:
                    try:
                        self._inbox.put_nowait({"type": "websocket.receive", "text": data.decode()})
                    except UnicodeDecodeError:
                        raise WebSocketError("text message is not UTF-8", 1007) from None
                else:
                    self._inbox.put_nowait({"type": "websocket.receive", "bytes": data})
        except WebSocketError as error:
            code = error.code
            if self._state == "open" and code != 1006:
                await self._close(code)
        except ConnectionError:
            pass
        self._inbox.put_nowait({"type": "websocket.disconnect", "code": code})


async def serve(
    app: ASGIApp,
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    max_message_bytes: int = 1_048_576,
    handshake_timeout_s: float = 10.0,
    plain_http: bool = False,
    ssl: ssl_module.SSLContext | None = None,
) -> asyncio.Server:
    """Start listening. ``port=0`` picks a free port: read it from ``server.sockets``."""

    def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> Awaitable[None]:
        return _handle(app, reader, writer, max_message_bytes, handshake_timeout_s, plain_http)

    return await asyncio.start_server(handle, host, port, ssl=ssl)


class WebSocketClient:
    """A client connection. Create one with :func:`connect`."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, max_bytes: int) -> None:
        self._reader, self._writer, self._max = reader, writer, max_bytes
        self.close_code: int | None = None  # set once the server has closed

    async def send_bytes(self, data: bytes) -> None:
        self._writer.write(encode_frame(_BINARY, data, mask=True))
        await self._writer.drain()

    async def send_text(self, text: str) -> None:
        self._writer.write(encode_frame(_TEXT, text.encode(), mask=True))
        await self._writer.drain()

    async def recv(self) -> bytes | str | None:
        """The next message (``bytes`` or ``str``), or ``None`` after the server closes."""
        if self.close_code is not None:
            return None
        try:
            opcode, data = await _read_message(
                self._reader, self._writer, self._max, expect_masked=False, mask_replies=True
            )
        except WebSocketError as error:
            self.close_code = error.code
            return None
        if opcode == _CLOSE:
            self.close_code = struct.unpack(">H", data[:2])[0] if len(data) >= 2 else NORMAL
            return None
        return data.decode() if opcode == _TEXT else data

    async def close(self, code: int = NORMAL) -> None:
        try:
            if self.close_code is None:
                self._writer.write(encode_frame(_CLOSE, _close_payload(code), mask=True))
                await self._writer.drain()
        except ConnectionError:
            pass
        self._writer.close()
        try:
            await self._writer.wait_closed()
        except Exception:
            pass


async def connect(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    max_message_bytes: int = 1_048_576,
    ssl: ssl_module.SSLContext | None = None,
) -> WebSocketClient:
    """Open a ``ws://`` or ``wss://`` URL. Raises :class:`WebSocketError` if refused.

    ``wss`` checks the server's certificate; pass ``ssl`` to trust a private one.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("ws", "wss") or not parts.hostname:
        raise ValueError("only ws:// and wss:// URLs are supported")
    secure = parts.scheme == "wss"
    port = parts.port or (443 if secure else 80)
    target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
    context = (ssl or ssl_module.create_default_context()) if secure else None
    reader, writer = await asyncio.open_connection(parts.hostname, port, ssl=context)
    key = base64.b64encode(os.urandom(16)).decode()
    lines = [
        f"GET {target} HTTP/1.1",
        f"Host: {parts.netloc.rpartition('@')[2]}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
        *(f"{name}: {value}" for name, value in (headers or {}).items()),
    ]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
    await writer.drain()
    try:
        status, fields = await _read_headers(reader)
        if status.split(" ")[1:2] != ["101"]:
            raise WebSocketError(f"server refused: {status}", 1002)
        if dict(fields).get("sec-websocket-accept") != accept_key(key):
            raise WebSocketError("bad Sec-WebSocket-Accept")
    except (asyncio.IncompleteReadError, ValueError):
        writer.close()
        raise WebSocketError("no valid handshake answer") from None
    except WebSocketError:
        writer.close()
        raise
    return WebSocketClient(reader, writer, max_message_bytes)

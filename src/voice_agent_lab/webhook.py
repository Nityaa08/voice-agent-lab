"""The HTTP side of a phone call: verify Twilio's webhook and answer with TwiML.

When a call arrives, the carrier makes an HTTP POST to a URL we own and asks
what to do. Anyone on the internet can send that POST, so the first job is to
prove it came from Twilio. Twilio signs each request (header
``X-Twilio-Signature``): the signature is the base64 of an HMAC-SHA1, keyed
with the account auth token, over the full public URL followed by every form
field as ``name`` + ``value``, sorted by name. :func:`verify_signature` repeats
that computation and compares in constant time.

If the request is genuine we answer with TwiML (an XML document) that tells
Twilio to open a media stream to our WebSocket (see
:mod:`voice_agent_lab.mediastream`). The stream URL cannot carry a secret, so
the TwiML includes a short-lived token bound to the call, which the stream
must present in its first message.

Known limits:

* The URL that is signed is the one configured as ``public_url``, never the
  ``Host`` header: behind a proxy or tunnel the two differ and a mismatch makes
  every real request fail.
* Only form-encoded webhooks are handled (what Twilio sends for voice).
* The signature scheme, the TwiML ``<Parameter>`` element and the stream
  messages follow Twilio's documentation but have not been run against Twilio.
* Replay of a captured request is not detected; the stream token expires after
  ``token_ttl_s`` and is tied to one call id, which limits what a replay gains.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import time
from typing import Any, Awaitable, Callable, Mapping, Sequence
from urllib.parse import parse_qsl, urlsplit
from xml.sax.saxutils import quoteattr

logger = logging.getLogger(__name__)

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict]]
Send = Callable[[dict], Awaitable[None]]

MAX_BODY_BYTES = 16_384


def twilio_signature(
    auth_token: str, url: str, params: Mapping[str, Sequence[str]] | Mapping[str, str]
) -> str:
    """The signature Twilio would send for this URL and form."""
    parts = [url]
    for name in sorted(params):
        values = params[name]
        for value in sorted([values] if isinstance(values, str) else values):
            parts.append(name + value)
    digest = hmac.new(auth_token.encode(), "".join(parts).encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def verify_signature(
    auth_token: str,
    url: str,
    params: Mapping[str, Sequence[str]] | Mapping[str, str],
    signature: str,
) -> bool:
    expected = twilio_signature(auth_token, url, params)
    return hmac.compare_digest(expected.encode(), signature.encode())


def make_stream_token(secret: str, call_sid: str, *, now: float, ttl_s: float = 60.0) -> str:
    """A token that proves a stream belongs to this call: ``<expiry>.<mac>``."""
    expiry = int(now + ttl_s)
    return f"{expiry}.{_token_mac(secret, call_sid, expiry)}"


def check_stream_token(secret: str, call_sid: str, token: str, *, now: float) -> bool:
    expiry_text, _, mac = token.partition(".")
    if not expiry_text.isdigit() or len(expiry_text) > 12:
        return False
    expiry = int(expiry_text)
    good = hmac.compare_digest(_token_mac(secret, call_sid, expiry).encode(), mac.encode())
    return good and now <= expiry


def _token_mac(secret: str, call_sid: str, expiry: int) -> str:
    message = f"{call_sid}|{expiry}".encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def stream_twiml(stream_url: str, parameters: Mapping[str, str]) -> str:
    """TwiML that connects the call to a two-way media stream."""
    if not stream_url.startswith("wss://"):
        raise ValueError("stream_url must start with wss://")
    inner = "".join(
        f"<Parameter name={quoteattr(name)} value={quoteattr(value)}/>"
        for name, value in parameters.items()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f"<Response><Connect><Stream url={quoteattr(stream_url)}>{inner}</Stream></Connect></Response>"
    )


def create_webhook_app(
    *,
    auth_token: str,
    public_url: str,
    stream_url: str,
    token_secret: str,
    stream_app: Callable[[Scope, Receive, Send], Awaitable[None]] | None = None,
    clock: Callable[[], float] = time.time,
    token_ttl_s: float = 60.0,
) -> Callable[[Scope, Receive, Send], Awaitable[None]]:
    """Build an ASGI app that answers Twilio's voice webhook at ``public_url``.

    WebSocket connections are passed to ``stream_app`` if one is given, so one
    app can serve both the webhook and the media stream.
    """
    if not auth_token or not token_secret:
        raise ValueError("auth_token and token_secret must not be empty")
    path = _path_of(public_url)
    stream_twiml(stream_url, {})  # fail at start-up on a bad stream_url

    async def respond(send: Send, status: int, body: bytes = b"", kind: bytes = b"text/plain") -> None:
        headers = [(b"content-type", kind), (b"content-length", str(len(body)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def read_body(receive: Receive) -> bytes | None:
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return None  # the client went away
            body.extend(message.get("body", b""))
            if len(body) > MAX_BODY_BYTES:
                return None
            if not message.get("more_body"):
                return bytes(body)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            while (await receive())["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
        elif scope["type"] == "websocket":
            if stream_app is None:
                await receive()
                await send({"type": "websocket.close", "code": 1008})
            else:
                await stream_app(scope, receive, send)
        elif scope["type"] == "http":
            if scope.get("path") != path:
                await respond(send, 404)
            elif scope.get("method") != "POST":
                await respond(send, 405)
            else:
                await handle(scope, receive, send)

    async def handle(scope: Scope, receive: Receive, send: Send) -> None:
        raw = await read_body(receive)
        if raw is None:
            await respond(send, 413)
            return
        try:
            fields = parse_qsl(raw.decode(), keep_blank_values=True, strict_parsing=bool(raw))
        except (UnicodeDecodeError, ValueError):
            await respond(send, 400)
            return
        params: dict[str, list[str]] = {}
        for name, value in fields:
            params.setdefault(name, []).append(value)
        given = dict(scope.get("headers", ())).get(b"x-twilio-signature", b"").decode("latin-1")
        if not verify_signature(auth_token, public_url, params, given):
            logger.warning("webhook refused: bad signature")
            await respond(send, 403)
            return
        call_sid = (params.get("CallSid") or [""])[0]
        if not call_sid:
            await respond(send, 400)
            return
        token = make_stream_token(token_secret, call_sid, now=clock(), ttl_s=token_ttl_s)
        twiml = stream_twiml(stream_url, {"token": token})
        await respond(send, 200, twiml.encode(), b"text/xml")

    return app


def _path_of(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.netloc:
        raise ValueError("public_url must be an https:// URL")
    return parts.path or "/"

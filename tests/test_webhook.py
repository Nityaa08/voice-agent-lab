"""The Twilio-style webhook: signatures, TwiML and stream tokens."""

import asyncio
import re
from urllib.parse import urlencode

import pytest

from voice_agent_lab.webhook import (
    check_stream_token,
    create_webhook_app,
    make_stream_token,
    stream_twiml,
    twilio_signature,
    verify_signature,
)

URL = "https://agent.example.com/voice"
TOKEN = "auth-token"
FORM = {"CallSid": "CA123", "From": "+15550001111", "To": "+15552223333"}


def test_signature_matches_a_hand_computed_value():
    # URL + "CallSid"+"CA123" + "From"+... in name order, HMAC-SHA1, base64
    import base64
    import hashlib
    import hmac

    text = URL + "CallSidCA123" + "From+15550001111" + "To+15552223333"
    expected = base64.b64encode(hmac.new(TOKEN.encode(), text.encode(), hashlib.sha1).digest()).decode()
    assert twilio_signature(TOKEN, URL, FORM) == expected
    assert len(expected) == 28  # 20 bytes of SHA-1, base64 encoded


def test_field_order_does_not_change_the_signature_but_values_do():
    shuffled = dict(reversed(list(FORM.items())))
    assert twilio_signature(TOKEN, URL, shuffled) == twilio_signature(TOKEN, URL, FORM)
    assert twilio_signature(TOKEN, URL, {**FORM, "To": "+1"}) != twilio_signature(TOKEN, URL, FORM)
    assert twilio_signature("other", URL, FORM) != twilio_signature(TOKEN, URL, FORM)
    assert twilio_signature(TOKEN, URL + "x", FORM) != twilio_signature(TOKEN, URL, FORM)


def test_verify_signature():
    good = twilio_signature(TOKEN, URL, FORM)
    assert verify_signature(TOKEN, URL, FORM, good)
    assert not verify_signature(TOKEN, URL, FORM, good[:-1] + "A")
    assert not verify_signature(TOKEN, URL, FORM, "")


def test_repeated_fields_are_all_signed():
    one = twilio_signature(TOKEN, URL, {"a": ["1", "2"]})
    assert one == twilio_signature(TOKEN, URL, {"a": ["2", "1"]})
    assert one != twilio_signature(TOKEN, URL, {"a": ["1"]})


def test_stream_token_binds_call_and_expires():
    token = make_stream_token("s", "CA1", now=1000, ttl_s=60)
    assert check_stream_token("s", "CA1", token, now=1060)
    assert not check_stream_token("s", "CA1", token, now=1061)
    assert not check_stream_token("s", "CA2", token, now=1000)
    assert not check_stream_token("other", "CA1", token, now=1000)


@pytest.mark.parametrize("token", ["", ".", "abc.def", "9" * 30 + ".x", "1000", "-5.aa"])
def test_malformed_stream_tokens_are_refused(token):
    assert not check_stream_token("s", "CA1", token, now=0)


def test_twiml_escapes_values():
    xml = stream_twiml("wss://a.example.com/s", {"token": 'a"<&>'})
    assert 'url="wss://a.example.com/s"' in xml
    assert "&lt;" in xml and "&amp;" in xml and '"<' not in xml.split("value=")[1][:3]
    with pytest.raises(ValueError):
        stream_twiml("ws://insecure.example.com", {})


# -- the HTTP app -----------------------------------------------------------


def make_app(**options):
    options.setdefault("clock", lambda: 5000.0)
    return create_webhook_app(
        auth_token=TOKEN,
        public_url=URL,
        stream_url="wss://agent.example.com/stream",
        token_secret="secret",
        **options,
    )


def call(app, *, method="POST", path="/voice", body=None, signature=None, chunks=None):
    raw = (urlencode(FORM) if body is None else body).encode()
    if signature is None:
        signature = twilio_signature(TOKEN, URL, FORM)
    headers = [(b"x-twilio-signature", signature.encode())]
    sent = []

    async def main():
        parts = chunks or [raw]
        inbox = [
            {"type": "http.request", "body": part, "more_body": i < len(parts) - 1}
            for i, part in enumerate(parts)
        ]

        async def receive():
            return inbox.pop(0)

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": method, "path": path, "headers": headers}
        await asyncio.wait_for(app(scope, receive, send), 5)

    asyncio.run(main())
    return sent[0]["status"], sent[1]["body"], dict(sent[0]["headers"])


def test_a_signed_request_gets_twiml_with_a_stream_token():
    status, body, headers = call(make_app())
    assert status == 200 and headers[b"content-type"] == b"text/xml"
    text = body.decode()
    token = re.search(r'name="token" value="([^"]+)"', text).group(1)
    assert token == make_stream_token("secret", "CA123", now=5000.0)
    assert '<Stream url="wss://agent.example.com/stream">' in text


def test_the_body_may_arrive_in_pieces():
    raw = urlencode(FORM).encode()
    status, _, _ = call(make_app(), chunks=[raw[:7], raw[7:20], raw[20:]])
    assert status == 200


@pytest.mark.parametrize(
    "options, status",
    [
        ({"signature": "AAAA"}, 403),
        ({"signature": ""}, 403),
        ({"method": "GET"}, 405),
        ({"path": "/other"}, 404),
        ({"body": "a=" + "x" * 20_000}, 413),
        ({"body": "no-equals-sign", "signature": "x"}, 400),
    ],
)
def test_bad_requests_are_refused(options, status):
    assert call(make_app(), **options)[0] == status


def test_a_valid_signature_without_a_call_id_is_a_bad_request():
    form = {"From": "+1"}
    signature = twilio_signature(TOKEN, URL, form)
    assert call(make_app(), body=urlencode(form), signature=signature)[0] == 400


def test_a_form_signed_for_other_content_is_refused():
    signature = twilio_signature(TOKEN, URL, {**FORM, "To": "+9"})
    assert call(make_app(), signature=signature)[0] == 403


def test_websocket_without_a_stream_app_is_refused():
    sent = []

    async def main():
        async def receive():
            return {"type": "websocket.connect"}

        async def send(message):
            sent.append(message)

        await make_app()({"type": "websocket", "headers": []}, receive, send)

    asyncio.run(main())
    assert sent == [{"type": "websocket.close", "code": 1008}]


@pytest.mark.parametrize(
    "options",
    [
        {"auth_token": ""},
        {"token_secret": ""},
        {"public_url": "http://agent.example.com/voice"},
        {"stream_url": "ws://agent.example.com/stream"},
    ],
)
def test_invalid_settings_are_rejected(options):
    settings = dict(
        auth_token=TOKEN,
        public_url=URL,
        stream_url="wss://agent.example.com/stream",
        token_secret="secret",
    )
    with pytest.raises(ValueError):
        create_webhook_app(**{**settings, **options})

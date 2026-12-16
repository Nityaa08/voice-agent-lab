"""The WebSocket layer, over real TCP sockets on localhost."""

import asyncio
import json
import shutil
import ssl
import struct
import subprocess

import pytest

from voice_agent_lab import Agent, FakeLLM, FakeSTT, FakeTTS
from voice_agent_lab.server import ServerConfig, create_app, require_token
from voice_agent_lab.telephony import pcm16_to_bytes
from voice_agent_lab.wsio import (
    WebSocketError,
    accept_key,
    connect,
    encode_frame,
    read_frame,
    serve,
)

SPEECH = pcm16_to_bytes([10_000] * 320)  # 20 ms at 16 kHz
SILENCE = pcm16_to_bytes([0] * 320)


def run(coroutine):
    return asyncio.run(asyncio.wait_for(coroutine, 10))


def test_accept_key_matches_the_example_in_rfc_6455():
    assert accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


@pytest.mark.parametrize("size", [0, 5, 125, 126, 70_000])
def test_frames_round_trip_at_each_length_encoding(size):
    async def go():
        payload = bytes(i % 251 for i in range(size))
        reader = asyncio.StreamReader()
        reader.feed_data(encode_frame(2, payload, mask=True))
        frame = await read_frame(reader, 100_000)
        return frame, payload

    frame, payload = run(go())
    assert (frame.fin, frame.opcode, frame.masked) == (True, 2, True)
    assert frame.payload == payload


def test_a_payload_over_the_limit_is_refused_before_it_is_read():
    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(encode_frame(2, b"x" * 100, mask=True)[:10])  # header only
        await read_frame(reader, 50)

    with pytest.raises(WebSocketError) as error:
        run(go())
    assert error.value.code == 1009


async def echo_app(scope, receive, send):
    await receive()
    await send({"type": "websocket.accept"})
    while (message := await receive())["type"] == "websocket.receive":
        await send({"type": "websocket.send", **{k: v for k, v in message.items() if k in ("bytes", "text")}})


def test_echo_of_text_and_binary_over_a_real_socket():
    async def go():
        server = await serve(echo_app)
        port = server.sockets[0].getsockname()[1]
        client = await connect(f"ws://127.0.0.1:{port}/echo")
        await client.send_text("hello")
        await client.send_bytes(b"\x00\x01\x02" * 30_000)
        got = [await client.recv(), await client.recv()]
        await client.close()
        server.close()
        await server.wait_closed()
        return got

    text, data = run(go())
    assert text == "hello"
    assert data == b"\x00\x01\x02" * 30_000


def test_a_plain_http_request_gets_426():
    async def go():
        server = await serve(echo_app)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        answer = await reader.read()
        writer.close()
        server.close()
        return answer

    assert run(go()).startswith(b"HTTP/1.1 426")


def test_garbage_instead_of_a_request_gets_400():
    async def go():
        server = await serve(echo_app)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"\x00\x01nonsense\r\n\r\n")
        answer = await reader.read()
        writer.close()
        server.close()
        return answer

    assert run(go()).startswith(b"HTTP/1.1 400")


def test_an_app_that_closes_before_accepting_gives_403():
    async def refuse(scope, receive, send):
        await receive()
        await send({"type": "websocket.close", "code": 1008})

    async def go():
        server = await serve(refuse)
        port = server.sockets[0].getsockname()[1]
        try:
            await connect(f"ws://127.0.0.1:{port}/")
        finally:
            server.close()

    with pytest.raises(WebSocketError, match="403"):
        run(go())


def test_an_oversize_message_closes_with_1009():
    async def go():
        server = await serve(echo_app, max_message_bytes=1000)
        port = server.sockets[0].getsockname()[1]
        client = await connect(f"ws://127.0.0.1:{port}/")
        await client.send_bytes(b"x" * 5000)
        assert await client.recv() is None
        code = client.close_code
        await client.close()
        server.close()
        return code

    assert run(go()) == 1009


def test_an_unmasked_client_frame_closes_with_1002():
    async def go():
        server = await serve(echo_app)
        port = server.sockets[0].getsockname()[1]
        client = await connect(f"ws://127.0.0.1:{port}/")
        client._writer.write(encode_frame(1, b"hi", mask=False))  # a protocol violation
        assert await client.recv() is None
        code = client.close_code
        await client.close()
        server.close()
        return code

    assert run(go()) == 1002


def test_ping_is_answered_and_headers_reach_the_app():
    seen = {}

    async def app(scope, receive, send):
        seen["headers"] = dict(scope["headers"])
        seen["path"] = scope["path"]
        await echo_app(scope, receive, send)

    async def go():
        server = await serve(app)
        port = server.sockets[0].getsockname()[1]
        client = await connect(f"ws://127.0.0.1:{port}/call?x=1", headers={"Authorization": "Bearer t"})
        client._writer.write(encode_frame(0x9, b"hey", mask=True))
        await client._writer.drain()
        await client.send_text("after")
        # the pong is consumed inside recv(); the echo is what we see
        got = await client.recv()
        await client.close()
        server.close()
        return got

    assert run(go()) == "after"
    assert seen["headers"][b"authorization"] == b"Bearer t"
    assert seen["path"] == "/call"


def test_a_fragmented_message_is_joined():
    async def go():
        server = await serve(echo_app)
        port = server.sockets[0].getsockname()[1]
        client = await connect(f"ws://127.0.0.1:{port}/")
        client._writer.write(encode_frame(1, b"he", mask=True, fin=False))
        client._writer.write(encode_frame(0, b"llo", mask=True, fin=True))
        got = await client.recv()
        await client.close()
        server.close()
        return got

    assert run(go()) == "hello"


async def call_over_socket(token_header, stt_utterances=("where is my order",)):
    agent = Agent(FakeSTT(list(stt_utterances)), FakeLLM(["It shipped today."]), FakeTTS(ms_per_char=10))
    app = create_app(lambda: agent, authorize=require_token("secret"), config=ServerConfig(lead_ms=200))
    server = await serve(app)
    port = server.sockets[0].getsockname()[1]
    try:
        client = await connect(f"ws://127.0.0.1:{port}/", headers=token_header)
    except WebSocketError as error:
        server.close()
        return error, None
    messages, audio = [], b""

    async def listen():
        nonlocal audio
        while (message := await client.recv()) is not None:
            if isinstance(message, bytes):
                audio += message
                continue
            body = json.loads(message)
            messages.append(body)
            if body["type"] == "mark":  # a pretend phone: it has played up to here
                await client.send_text(json.dumps({"type": "mark", "id": body["id"]}))

    listener = asyncio.create_task(listen())
    for frame in [SPEECH] * 30 + [SILENCE] * 20:
        await client.send_bytes(frame)
    while not any(m.get("kind") == "response_finished" for m in messages if m["type"] == "event"):
        await asyncio.sleep(0.01)
    await client.send_text(json.dumps({"type": "stop"}))
    await listener
    code = client.close_code
    await client.close()
    server.close()
    return messages, (audio, code)


def test_a_whole_call_over_a_real_socket():
    messages, (audio, code) = run(call_over_socket({"Authorization": "Bearer secret"}))
    assert messages[0]["type"] == "ready"
    assert len(audio) > 0 and len(audio) % 2 == 0  # 16-bit samples came back
    assert any(m["type"] == "mark" for m in messages)
    assert code == 1000


def test_a_wrong_token_is_refused_at_the_handshake():
    error, _ = run(call_over_socket({"Authorization": "Bearer wrong"}))
    assert isinstance(error, WebSocketError) and "403" in str(error)


async def status_app(scope, receive, send):
    assert scope["type"] == "http"
    body = scope["path"].encode()
    await send({"type": "http.response.start", "status": 503, "headers": [(b"x-probe", b"yes")]})
    await send({"type": "http.response.body", "body": body})


@pytest.mark.parametrize("method, body", [(b"GET", b"/readyz"), (b"HEAD", b"")])
def test_plain_http_can_be_passed_to_the_app(method, body):
    async def go():
        server = await serve(status_app, plain_http=True)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(method + b" /readyz?x=1 HTTP/1.1\r\nHost: x\r\n\r\n")
        answer = await reader.read()
        writer.close()
        server.close()
        return answer

    head, _, got = run(go()).partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 503 Service Unavailable\r\n")
    assert b"x-probe: yes" in head and b"content-length: 7" in head
    assert got == body


def test_wss_connects_over_tls(tmp_path):
    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("openssl is needed to make a test certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )
    server_tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server_tls.load_cert_chain(cert, key)

    async def go():
        server = await serve(echo_app, ssl=server_tls)
        port = server.sockets[0].getsockname()[1]
        client = await connect(
            f"wss://localhost:{port}/", ssl=ssl.create_default_context(cafile=str(cert))
        )
        await client.send_text("secure")
        got = await client.recv()
        await client.close()
        server.close()
        return got

    assert run(go()) == "secure"

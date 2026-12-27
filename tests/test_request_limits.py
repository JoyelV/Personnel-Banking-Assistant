"""What a client may send, and that oversized bodies are never read in full."""

import json
import socket
import threading
import time

import anyio
import pytest
import uvicorn
from fastapi.testclient import TestClient

from app import main
from app.limits import MAX_BODY_BYTES, MAX_MESSAGE_CHARS
from tests.fakes import SESSION_ID, auth_headers
from tests.fakes import own_conversations as store

TOO_LARGE = {
    "error": {
        "code": "REQUEST_TOO_LARGE",
        "message": "The request body must be at most 65536 bytes.",
    }
}
CHUNK = b"x" * 16_384
JSON = {"Content-Type": "application/json"}


@pytest.fixture
def anonymous():
    return TestClient(main.app, raise_server_exceptions=False)


def call_app(headers, chunks, path="/chat"):
    """Call the ASGI app directly and count how many body chunks it takes."""
    taken = 0
    sent = []

    async def receive():
        nonlocal taken
        chunk = chunks[taken]
        taken += 1
        return {
            "type": "http.request", "body": chunk, "more_body": taken < len(chunks),
        }

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 2),
        "headers": [(b"content-type", b"application/json"), *headers],
    }
    anyio.run(main.app, scope, receive, send)

    body = b"".join(m.get("body", b"") for m in sent[1:])
    return sent[0]["status"], json.loads(body), taken


# --- Body size, enforced before authentication ---


@pytest.mark.parametrize("path", ["/chat", "/", "/unknown"])
def test_declared_oversize_is_refused_without_reading_anything(path, all_logs):
    status, body, chunks_taken = call_app(
        [(b"content-length", b"1000000000")], [CHUNK] * 1000, path
    )

    assert (status, body, chunks_taken) == (413, TOO_LARGE, 0)
    # Authentication never ran either.
    assert "Authentication failed" not in all_logs.text


def test_undeclared_oversize_stops_at_the_limit():
    status, body, chunks_taken = call_app(
        [(b"transfer-encoding", b"chunked")], [CHUNK] * 1000
    )

    # Four chunks are exactly the limit; the fifth crosses it. 995 are unread.
    assert (status, body, chunks_taken) == (413, TOO_LARGE, 5)


def test_understated_content_length_does_not_bypass_the_limit():
    status, _, chunks_taken = call_app([(b"content-length", b"10")], [CHUNK] * 1000)

    assert (status, chunks_taken) == (413, 5)


@pytest.mark.parametrize("declared", [b"9" * 5000, str(MAX_BODY_BYTES + 1).encode()])
def test_extreme_and_just_over_content_lengths_are_refused(declared):
    status, body, chunks_taken = call_app([(b"content-length", declared)], [CHUNK])

    assert (status, body, chunks_taken) == (413, TOO_LARGE, 0)


def test_body_of_exactly_the_limit_reaches_authentication(anonymous):
    body = json.dumps({"session_id": SESSION_ID, "message": "hi"}).encode()
    padded = body.ljust(MAX_BODY_BYTES)

    assert anonymous.post("/chat", content=padded).status_code == 401
    assert anonymous.post("/chat", content=padded + b" ").status_code == 413


def test_oversize_with_a_valid_token_is_also_refused(client, fake_gemini):
    response = client.post("/chat", json={"session_id": "s", "message": "x" * 100_000})

    assert response.status_code == 413
    assert response.json() == TOO_LARGE
    assert response.headers["connection"] == "close"
    main.ErrorResponse.model_validate(response.json())
    assert fake_gemini.calls == []


def test_client_that_disconnects_mid_body_gets_no_response():
    sent = []

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/chat", "headers": []}
    anyio.run(main.app, scope, receive, send)

    assert sent == []


# --- The same over real sockets and a real server ---


@pytest.fixture(scope="module")
def live_port():
    server = uvicorn.Server(uvicorn.Config(main.app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server did not start"
        time.sleep(0.02)
    yield server.servers[0].sockets[0].getsockname()[1]
    server.should_exit = True
    thread.join(10)


def open_request(port, *headers):
    connection = socket.create_connection(("127.0.0.1", port), timeout=5)
    lines = ["POST /chat HTTP/1.1", "Host: test", "Content-Type: application/json", *headers]
    connection.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
    return connection


def test_live_server_refuses_before_any_body_is_sent(live_port):
    # The client waits for permission to send 1 GB. It gets a refusal instead
    # of "100 Continue", so the body is never transmitted at all.
    with open_request(
        live_port, "Content-Length: 1000000000", "Expect: 100-continue"
    ) as connection:
        reply = b""
        while data := connection.recv(4096):  # Ends when the server hangs up.
            reply += data

    assert reply.startswith(b"HTTP/1.1 413")
    assert b"100 Continue" not in reply
    assert b'"REQUEST_TOO_LARGE"' in reply


def test_live_server_hangs_up_on_an_endless_chunked_body(live_port):
    chunk = b"4000\r\n" + b"x" * 0x4000 + b"\r\n"
    limit = 200 * 1024 * 1024
    sent = 0

    with open_request(live_port, "Transfer-Encoding: chunked") as connection:
        try:
            while sent < limit:
                connection.sendall(chunk)
                sent += len(chunk)
        except OSError:
            pass  # The server closed the connection, as it should.

    # Operating system buffers absorb some data; the server does not.
    assert sent < 20 * 1024 * 1024


# --- Fields ---


def assert_invalid(response, fake_gemini, field, message=None):
    assert response.status_code == 422
    body = response.json()
    main.ErrorResponse.model_validate(body)
    assert body["error"]["code"] == "INVALID_REQUEST"
    [detail] = body["error"]["details"]
    assert detail["field"] == field
    if message is not None:
        assert detail["message"] == message
    # Nothing was sent to the model or saved.
    assert fake_gemini.calls == []
    assert store.session_ids() == set()


@pytest.mark.parametrize(
    "message",
    ["", " ", "\n\t \r\n", "\u00a0\u3000", "\u200b\u200d\ufeff"],
    ids=["empty", "space", "line-breaks", "unicode-spaces", "zero-width"],
)
def test_blank_message_is_refused(client, fake_gemini, message):
    response = client.post("/chat", json={"session_id": "s", "message": message})

    assert_invalid(response, fake_gemini, "message", "Message must not be empty")


@pytest.mark.parametrize("raw", [r"a\u0000b", r"a\u001bb", r"a\ud800b"])
def test_unusable_characters_are_refused(client, fake_gemini, raw):
    body = '{"session_id": "s", "message": "%s"}' % raw
    response = client.post("/chat", content=body, headers=JSON)

    assert_invalid(response, fake_gemini, "message")


def test_too_long_message_is_refused_and_not_repeated(client, fake_gemini):
    message = "SENTINEL" + "x" * MAX_MESSAGE_CHARS
    response = client.post("/chat", json={"session_id": "s", "message": message})

    assert_invalid(response, fake_gemini, "message")
    assert "SENTINEL" not in response.text


@pytest.mark.parametrize(
    "session_id",
    ["", " ", "x" * 65, "x" * 60_000, "a b", "a/b", "../a", "a:b", "s\n", "é", "a\u0000"],
    ids=["empty", "space", "65-chars", "60000-chars", "inner-space", "slash",
         "path", "colon", "newline", "non-ascii", "nul"],
)
def test_invalid_session_id_is_refused(client, fake_gemini, session_id):
    response = client.post("/chat", json={"session_id": session_id, "message": "hi"})

    assert_invalid(response, fake_gemini, "session_id")


@pytest.mark.parametrize(
    "session_id",
    ["s", "x" * 64, "0b6c1f0e-7f55-4c1e-9f0a-2f1f6a5c9d3e", "user_1-chat_2"],
)
def test_ordinary_session_ids_are_accepted(client, fake_gemini, session_id):
    fake_gemini.returns("ok")

    response = client.post("/chat", json={"session_id": session_id, "message": "hi"})

    assert response.status_code == 200


@pytest.mark.parametrize(
    "message",
    [
        pytest.param("x" * MAX_MESSAGE_CHARS, id="longest"),
        # json.dumps escapes each emoji to 12 bytes: the largest valid body.
        pytest.param("\U0001f600" * MAX_MESSAGE_CHARS, id="longest-emoji"),
        pytest.param("  line one\r\n\tline two  ", id="whitespace-kept"),
        pytest.param("मेरा बैलेंस क्या है?", id="hindi"),
        pytest.param("👨‍👩‍👧", id="joined-emoji"),
    ],
)
def test_valid_messages_are_accepted_unchanged(client, fake_gemini, message):
    fake_gemini.returns("ok")

    response = client.post(
        "/chat",
        content=json.dumps({"session_id": SESSION_ID, "message": message}),
        headers=JSON,
    )

    assert response.status_code == 200
    assert store.messages(SESSION_ID)[0].content == message


# --- Every 4xx uses the API's error format ---


@pytest.mark.parametrize(
    "content, status",
    [
        pytest.param(b"not json", 422, id="not-json"),
        pytest.param(b"", 422, id="no-body"),
        pytest.param(b"[]", 422, id="not-an-object"),
        pytest.param(b"\xff\xfe\xfa", 400, id="not-text"),
        pytest.param(b"[" * 60_000, 400, id="deeply-nested"),
        pytest.param(b'{"message": ' + b"9" * 6000 + b"}", 400, id="huge-number"),
    ],
)
def test_unreadable_body_is_a_controlled_error(client, fake_gemini, content, status):
    response = client.post("/chat", content=content, headers=JSON)

    assert response.status_code == status
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    main.ErrorResponse.model_validate(response.json())
    assert fake_gemini.calls == []


def test_every_invalid_field_is_named(client):
    response = client.post("/chat", json={"session_id": 1})

    assert [d["field"] for d in response.json()["error"]["details"]] == [
        "session_id", "message",
    ]


def test_unknown_address_and_method(client):
    missing = client.get("/nothing")
    wrong_method = client.get("/chat")

    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "NOT_FOUND")
    assert wrong_method.status_code == 405
    assert wrong_method.json()["error"]["code"] == "METHOD_NOT_ALLOWED"
    assert wrong_method.headers["allow"] == "POST"


def test_invalid_fields_do_not_reveal_themselves_without_a_token(anonymous):
    response = anonymous.post("/chat", json={"session_id": "a/b", "message": ""})

    assert response.status_code == 401


def test_openapi_documents_the_new_errors(client):
    spec = client.get("/openapi.json").json()
    responses = spec["paths"]["/chat"]["post"]["responses"]

    for status, code in (("413", "REQUEST_TOO_LARGE"), ("422", "INVALID_REQUEST"),
                         ("502", "AI_RESPONSE_INCOMPLETE"), ("502", "AI_RESPONSE_BLOCKED")):
        assert code in responses[status]["description"]
        assert responses[status]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ErrorResponse"
        }

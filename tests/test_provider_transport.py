"""Provider failures as the REAL google-genai SDK reports them.

Every other test replaces the Gemini client, so it can only raise the
exceptions we expect the SDK to raise. These tests run the real SDK over a real
socket against a local fake server. They fail if an SDK upgrade changes its
HTTP library or its exception types.
"""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from google import genai
from google.genai import types

from app import llm
from app.conversation import Message
from tests.fakes import (
    CUSTOMER_MESSAGE,
    PROVIDER_SECRET,
    SENSITIVE_VALUES,
    SESSION_ID,
    TEST_API_KEY,
)
from tests.fakes import own_conversations as store

# Only the timeout test waits this out. The others need a limit long enough
# never to be reached: Windows takes about 2 s to refuse a connection.
SHORT_TIMEOUT_MS = 300
LONG_TIMEOUT_MS = 15_000


class FakeGeminiServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.respond = None
        self.requests: list[dict] = []
        self.stopping = threading.Event()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    server: FakeGeminiServer

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(json.loads(body))
        self.server.respond(self)


def reply(status, body, content_type="application/json", declared_length=None):
    payload = body if isinstance(body, bytes) else json.dumps(body).encode()

    def respond(handler):
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(declared_length or len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    return respond


def never_reply(handler):
    handler.server.stopping.wait(10)


def drop_connection(handler):
    handler.close_connection = True


def model_reply(*parts, finish_reason="STOP"):
    return {
        "candidates": [
            {"content": {"role": "model", "parts": list(parts)}, "finishReason": finish_reason}
        ]
    }


def provider_failure(status):
    return reply(
        status,
        {"error": {"code": status, "message": PROVIDER_SECRET, "status": "FAILED"}},
    )


@pytest.fixture
def gemini_server():
    server = FakeGeminiServer()
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    yield server
    server.stopping.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def use_real_sdk(monkeypatch, fake_gemini):
    """Point app.llm at a real SDK client. Runs after fake_gemini on purpose."""
    # A developer's proxy settings must not redirect loopback requests.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    def install(url, timeout_ms=LONG_TIMEOUT_MS):
        monkeypatch.setattr(
            llm,
            "client",
            genai.Client(
                api_key=TEST_API_KEY,
                http_options=types.HttpOptions(base_url=url, timeout=timeout_ms),
            ),
        )

    return install


def post_chat(client):
    return client.post(
        "/chat", json={"session_id": SESSION_ID, "message": CUSTOMER_MESSAGE}
    )


def assert_controlled_error(response, all_logs, status, code):
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)

    for value in SENSITIVE_VALUES:
        assert value not in response.text
    # The SDK's own debug logs are outside our control; ours must stay clean.
    app_logs = "\n".join(
        record.getMessage()
        for record in all_logs.records
        if record.name.startswith("app.")
    )
    assert app_logs
    for value in SENSITIVE_VALUES:
        assert value not in app_logs

    # A failed turn leaves no half-finished exchange behind.
    assert store.messages(SESSION_ID) == []


def test_real_sdk_completes_a_tool_call_turn(client, gemini_server, use_real_sdk):
    use_real_sdk(gemini_server.url)
    steps = iter(
        [
            reply(200, model_reply(
                {"functionCall": {"name": "get_my_account_balance", "args": {}}}
            )),
            reply(200, model_reply({"text": "Your balance is 25430.50 INR."})),
        ]
    )
    gemini_server.respond = lambda handler: next(steps)(handler)

    response = post_chat(client)

    assert response.status_code == 200
    assert response.json() == {"reply": "Your balance is 25430.50 INR."}
    assert len(gemini_server.requests) == 2
    tool_result = gemini_server.requests[1]["contents"][-1]["parts"][0]
    assert tool_result["functionResponse"]["response"] == {
        "output": {"balance": "25430.50", "currency": "INR"}
    }
    assert store.messages(SESSION_ID)[-1] == Message(
        "assistant", "Your balance is 25430.50 INR."
    )


def test_read_timeout(client_no_raise, gemini_server, use_real_sdk, all_logs):
    use_real_sdk(gemini_server.url, timeout_ms=SHORT_TIMEOUT_MS)
    gemini_server.respond = never_reply

    response = post_chat(client_no_raise)

    assert_controlled_error(response, all_logs, 503, "AI_SERVICE_TIMEOUT")
    assert response.headers["retry-after"] == "30"


def test_connection_refused(client_no_raise, use_real_sdk, all_logs):
    # Bound but not listening: nothing else can take the port meanwhile.
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        use_real_sdk(f"http://127.0.0.1:{reserved.getsockname()[1]}")

        response = post_chat(client_no_raise)

    assert_controlled_error(response, all_logs, 503, "AI_SERVICE_UNAVAILABLE")
    assert response.headers["retry-after"] == "30"


@pytest.mark.parametrize(
    "respond, status, code",
    [
        pytest.param(
            drop_connection, 503, "AI_SERVICE_UNAVAILABLE", id="connection-dropped"
        ),
        pytest.param(
            reply(200, b'{"candidates": [', declared_length=500),
            503, "AI_SERVICE_UNAVAILABLE",
            id="reply-cut-off",
        ),
        pytest.param(
            reply(200, PROVIDER_SECRET.encode()),
            502, "AI_SERVICE_ERROR",
            id="reply-not-json",
        ),
        pytest.param(
            reply(200, {"candidates": [{"content": PROVIDER_SECRET}]}),
            502, "AI_SERVICE_ERROR",
            id="reply-wrong-shape",
        ),
        pytest.param(reply(200, {}), 502, "AI_SERVICE_ERROR", id="reply-empty"),
        pytest.param(
            reply(200, model_reply({"text": "Your bal"}, finish_reason="MAX_TOKENS")),
            502, "AI_RESPONSE_INCOMPLETE",
            id="reply-truncated",
        ),
        pytest.param(
            reply(200, model_reply({"text": "Your bal"}, finish_reason="SAFETY")),
            502, "AI_RESPONSE_BLOCKED",
            id="reply-blocked",
        ),
        pytest.param(
            reply(200, {"promptFeedback": {"blockReason": "SAFETY"}}),
            502, "AI_RESPONSE_BLOCKED",
            id="prompt-blocked",
        ),
        pytest.param(provider_failure(429), 503, "AI_SERVICE_BUSY", id="http-429"),
        pytest.param(provider_failure(400), 502, "AI_SERVICE_ERROR", id="http-400"),
        pytest.param(provider_failure(503), 503, "AI_SERVICE_UNAVAILABLE", id="http-503"),
        pytest.param(
            reply(502, b"<html>Bad gateway</html>", "text/html"),
            503, "AI_SERVICE_UNAVAILABLE",
            id="http-502-html",
        ),
    ],
)
def test_provider_failure_is_controlled(
    client_no_raise, gemini_server, use_real_sdk, all_logs, respond, status, code
):
    use_real_sdk(gemini_server.url)
    gemini_server.respond = respond

    response = post_chat(client_no_raise)

    assert_controlled_error(response, all_logs, status, code)
    # The SDK must not retry silently: each retry adds latency and cost.
    assert len(gemini_server.requests) == 1


def test_session_is_usable_again_after_a_timeout(
    client_no_raise, gemini_server, use_real_sdk
):
    use_real_sdk(gemini_server.url, timeout_ms=SHORT_TIMEOUT_MS)
    gemini_server.respond = never_reply
    assert post_chat(client_no_raise).status_code == 503

    use_real_sdk(gemini_server.url)
    gemini_server.respond = reply(200, model_reply({"text": "hello"}))
    assert post_chat(client_no_raise).status_code == 200

"""The Idempotency-Key header of /chat. Runs on both stores (TEST_STORE)."""

import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from app import main
from app.idempotency import idempotency_key
from tests.fakes import (
    CUSTOMER_MESSAGE,
    SENSITIVE_VALUES,
    SESSION_ID,
    auth_headers,
    function_call_response,
    own_conversations,
    provider_error,
    text_response,
)

KEY = "key-SENTINEL-55e1"
REPLAYED = "idempotency-replayed"


def ask(client, key=KEY, message=CUSTOMER_MESSAGE, session_id=SESSION_ID, **options):
    headers = {} if key is None else {"Idempotency-Key": key}
    body = {"session_id": session_id, "message": message}
    return client.post("/chat", headers=headers, json=body, **options)


def test_retry_gets_the_first_reply_without_calling_the_model(client, fake_gemini):
    fake_gemini.script(
        function_call_response(("get_my_account_balance", {})), text_response("first")
    )

    first, retry = ask(client), ask(client)

    assert first.status_code == retry.status_code == 200
    assert first.content == retry.content
    assert REPLAYED not in first.headers
    assert retry.headers[REPLAYED] == "true"
    assert len(fake_gemini.calls) == 2
    assert len(own_conversations.messages(SESSION_ID)) == 2
    assert len(own_conversations.tool_calls(SESSION_ID)) == 1


def test_formatting_of_the_json_does_not_matter(client, fake_gemini):
    fake_gemini.returns("first")
    ask(client, message="caf\u00e9")

    retry = client.post(
        "/chat",
        headers={"Idempotency-Key": KEY, "Content-Type": "application/json"},
        content='{ "message": "caf\\u00e9",  "session_id": "%s" }' % SESSION_ID,
    )

    assert retry.headers[REPLAYED] == "true"


@pytest.mark.parametrize(
    "change", [{"message": CUSTOMER_MESSAGE + " "}, {"session_id": "another"}]
)
def test_key_with_a_different_request_is_a_409(client, fake_gemini, change):
    fake_gemini.returns("first")
    ask(client)

    response = ask(client, **change)

    assert response.status_code == 409
    main.ErrorResponse.model_validate(response.json())
    assert response.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"
    assert "first" not in response.text
    assert len(fake_gemini.calls) == 1


def test_without_a_key_every_request_is_answered(client, fake_gemini):
    fake_gemini.script(text_response("first"), text_response("second"))

    replies = [ask(client, key=None) for _ in range(2)]

    assert [reply.json() for reply in replies] == [{"reply": "first"}, {"reply": "second"}]
    assert all(REPLAYED not in reply.headers for reply in replies)


def test_new_key_is_a_new_request(client, fake_gemini):
    fake_gemini.script(text_response("first"), text_response("second"))

    assert ask(client, "a").json() == {"reply": "first"}
    assert ask(client, "b").json() == {"reply": "second"}


def test_error_is_not_saved_so_the_retry_runs(client, fake_gemini):
    fake_gemini.script(provider_error(errors.ServerError, 503), text_response("ok"))

    assert ask(client).status_code == 503
    retry = ask(client)

    assert retry.json() == {"reply": "ok"}
    assert REPLAYED not in retry.headers
    assert ask(client).headers[REPLAYED] == "true"


def test_retry_while_the_first_is_running_is_busy(client, fake_gemini):
    during = []

    def model(**_):
        during.append(ask(client))
        return text_response("first")

    fake_gemini.runs(model)

    assert ask(client).json() == {"reply": "first"}
    assert during[0].status_code == 409
    assert during[0].json()["error"]["code"] == "CONVERSATION_BUSY"


def test_another_customer_never_gets_the_saved_reply(client, fake_gemini):
    fake_gemini.script(text_response("for the first"), text_response("for the second"))
    other = TestClient(main.app, headers=auth_headers("CUST002"))
    ask(client)

    response = ask(other)

    assert response.json() == {"reply": "for the second"}
    assert REPLAYED not in response.headers
    assert ask(client).json() == {"reply": "for the first"}


@pytest.mark.parametrize("key", ["", "k" * 65, "two words", "a,b", "semi;colon"])
def test_invalid_key_is_refused_and_not_repeated(client, fake_gemini, key):
    response = ask(client, key)

    assert response.status_code == 422
    [detail] = response.json()["error"]["details"]
    assert detail["field"] == "Idempotency-Key"
    assert len(key) < 5 or key not in response.text
    assert fake_gemini.calls == []


@pytest.mark.parametrize(
    "keys",
    [("key-A", "key-B"), ("key-A", "key-A"), ("key-A", "not valid"), ("not valid", "key-A")],
)
def test_repeated_header_is_refused(client, fake_gemini, keys):
    headers = [("Idempotency-Key", keys[0]), ("idempotency-key", keys[1])]
    body = {"session_id": SESSION_ID, "message": CUSTOMER_MESSAGE}

    response = client.post("/chat", headers=headers, json=body)

    assert response.status_code == 422
    main.ErrorResponse.model_validate(response.json())
    [detail] = response.json()["error"]["details"]
    assert detail["field"] == "Idempotency-Key"
    assert "key-A" not in response.text and "key-B" not in response.text
    assert fake_gemini.calls == []
    assert own_conversations.messages(SESSION_ID) == []

    # Neither key was used up.
    fake_gemini.returns("ok")
    assert REPLAYED not in ask(client, "key-A").headers


def test_repeated_header_without_a_token_is_a_401(fake_gemini):
    response = TestClient(main.app).post(
        "/chat",
        headers=[("Idempotency-Key", "a"), ("Idempotency-Key", "b")],
        json={"session_id": SESSION_ID, "message": CUSTOMER_MESSAGE},
    )

    assert response.status_code == 401


@pytest.mark.parametrize("key", ["k", "k" * 64, "4f9c2d7e-0b1a-4c3d-9e8f-001122334455"])
def test_valid_keys(client, fake_gemini, key):
    fake_gemini.returns("ok")
    assert ask(client, key).status_code == 200


def test_saved_reply_still_needs_a_valid_token(client, fake_gemini):
    fake_gemini.returns("first")
    ask(client)

    assert ask(TestClient(main.app)).status_code == 401


def test_keys_and_messages_are_not_logged(client, fake_gemini, all_logs):
    fake_gemini.returns("reply SENTINEL")
    for change in ({}, {}, {"message": "another"}):
        ask(client, **change)

    assert "Saved reply returned" in all_logs.text
    assert "Idempotency key reused" in all_logs.text
    for value in (*SENSITIVE_VALUES, KEY, "SENTINEL"):
        assert value not in all_logs.text


def test_hash_depends_on_everything_that_identifies_a_request():
    request = ("POST /chat", "alice", "k", {"session_id": "s", "message": "m"})
    changes = [
        ("POST /other", *request[1:]),
        ("POST /chat", "bob", *request[2:]),
        ("POST /chat", "alice", "k2", request[3]),
        (*request[:3], {"session_id": "s2", "message": "m"}),
        (*request[:3], {"session_id": "s", "message": "m2"}),
    ]

    hashes = {idempotency_key(*r).request_hash for r in (request, *changes)}

    assert len(hashes) == 6
    assert idempotency_key(*request) == idempotency_key(*request)
    reordered = {"message": "m", "session_id": "s"}
    assert idempotency_key(*request[:3], reordered) == idempotency_key(*request)


def test_header_is_documented_as_optional():
    operation = main.app.openapi()["paths"]["/chat"]["post"]
    [header] = [p for p in operation["parameters"] if p["in"] == "header"]

    assert header["name"] == "Idempotency-Key"
    assert header["required"] is False
    assert REPLAYED in {name.lower() for name in operation["responses"]["200"]["headers"]}

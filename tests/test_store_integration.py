"""/chat uses only the store interface, and any store can be plugged in."""

import uuid
from contextlib import contextmanager

import pytest

from app import main
from app.conversation import store as default_store
from app.conversation_store import ConversationBusyError, Message
from tests.fakes import (
    CUSTOMER_ID,
    SESSION_ID,
    function_call_response,
    text_response,
)


class RecordingStore:
    """Has only what /chat may use: for_customer(), turn() and the turn itself."""

    def __init__(self, history=(), busy=False):
        self.history = list(history)
        self._busy = busy
        self.events = []

    def for_customer(self, customer_id):
        self.events.append(("customer", customer_id))
        return _RecordingConversations(self)


class _RecordingConversations:
    def __init__(self, store):
        self._store = store

    @contextmanager
    def turn(self, session_id, turn_id, idempotency=None):
        if self._store._busy:
            raise ConversationBusyError
        self._store.events.append(("begin", session_id, turn_id, idempotency))
        try:
            yield _RecordingTurn(self._store)
        finally:
            self._store.events.append(("end",))


class _RecordingTurn:
    def __init__(self, store):
        self._events = store.events
        self.history = store.history

    def record_tool_calls(self, records):
        self._events.append(
            ("tools", [(record.tool, record.request_id) for record in records])
        )

    def complete(self, user_text, assistant_text):
        self._events.append(("complete", user_text, assistant_text))


@pytest.fixture
def plug_in(monkeypatch):
    def replace(store):
        monkeypatch.setitem(
            main.app.dependency_overrides, main.get_conversation_store, lambda: store
        )
        return store

    return replace


def ask(client):
    return client.post("/chat", json={"session_id": SESSION_ID, "message": "balance?"})


def test_chat_works_with_a_store_that_has_only_the_interface(
    client, fake_gemini, plug_in
):
    store = plug_in(RecordingStore([Message("user", "q"), Message("assistant", "a")]))
    fake_gemini.script(
        function_call_response(("get_my_account_balance", {})), text_response("25")
    )

    assert ask(client).json() == {"reply": "25"}

    turn_id = store.events[1][2]
    assert uuid.UUID(turn_id)
    assert store.events == [
        ("customer", CUSTOMER_ID),
        ("begin", SESSION_ID, turn_id, None),  # No key was sent.
        ("tools", [("get_my_account_balance", turn_id)]),
        ("complete", "balance?", "25"),
        ("end",),
    ]
    # The model got this store's history, and the default store was not touched.
    sent = [content.parts[0].text for content in fake_gemini.calls[0]["contents"]]
    assert sent == ["q", "a", "balance?"]
    assert default_store.for_customer(CUSTOMER_ID).session_ids() == set()


def test_failed_turn_is_audited_but_not_completed(client, fake_gemini, plug_in):
    store = plug_in(RecordingStore())
    fake_gemini.script(
        function_call_response(("get_my_account_balance", {})), text_response("")
    )

    assert ask(client).status_code == 502
    assert [event[0] for event in store.events] == ["customer", "begin", "tools", "end"]


def test_busy_store_is_a_409_without_calling_the_model(client, fake_gemini, plug_in):
    plug_in(RecordingStore(busy=True))

    response = ask(client)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "CONVERSATION_BUSY"
    assert fake_gemini.calls == []


def test_store_is_not_part_of_the_public_api():
    [body] = main.app.openapi()["paths"]["/chat"]["post"]["requestBody"][
        "content"
    ].values()

    assert body["schema"] == {"$ref": "#/components/schemas/ChatRequest"}
    parameters = main.app.openapi()["paths"]["/chat"]["post"]["parameters"]
    assert [(p["in"], p["name"]) for p in parameters] == [("header", "Idempotency-Key")]

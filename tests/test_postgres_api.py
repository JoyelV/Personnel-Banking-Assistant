"""The API with its real store: startup, failures, and two servers at once."""

import os
import subprocess
import sys
import threading
import time
import uuid

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app import main
from app.database import DatabaseConfigurationError
from app.postgres_store import (
    DatabaseNotReadyError,
    PostgresConversationStore,
    check_database,
    create_store_engine,
)
from tests.fakes import (
    AUDIENCE,
    CUSTOMER_ID,
    CUSTOMER_MESSAGE,
    ISSUER,
    ISSUER_PUBLIC_PEM,
    SENSITIVE_VALUES,
    SESSION_ID,
    TEST_API_KEY,
    auth_headers,
    function_call_response,
    text_response,
)
from tests.migrations import ROOT
from tests.postgres import ADMIN, APP, HOST, OWNER

REAL_OPEN = main.open_conversation_store
BALANCE = ("get_my_account_balance", {})


def ask(client, message=CUSTOMER_MESSAGE):
    return client.post("/chat", json={"session_id": SESSION_ID, "message": message})


@pytest.fixture
def real_startup(monkeypatch):
    monkeypatch.setattr(main, "open_conversation_store", REAL_OPEN)


@pytest.fixture
def configured(postgres, store_database, empty_store_database, real_startup, monkeypatch):
    """DATABASE_URL points to an empty, migrated test database."""

    def configure(role=APP, database=store_database):
        url = postgres.url(database, role).render_as_string(hide_password=False)
        monkeypatch.setenv("DATABASE_URL", url)

    configure()
    yield configure
    empty_store_database()


# --- Startup ---


def test_started_app_keeps_conversations_in_the_database(
    configured, postgres, store_database, fake_gemini
):
    for reply in ("first", "second"):  # The app is restarted in between.
        fake_gemini.returns(reply)
        with TestClient(main.app, headers=auth_headers()) as client:
            assert ask(client).json() == {"reply": reply}

    assert len(fake_gemini.calls[1]["contents"]) == 3
    with postgres.connect(store_database, OWNER) as owner:
        assert owner.execute(
            "SELECT customer_id, status, assistant_text FROM turns ORDER BY seq"
        ).fetchall() == [
            (CUSTOMER_ID, "completed", "first"), (CUSTOMER_ID, "completed", "second"),
        ]


def start():
    with TestClient(main.app):
        pytest.fail("The app started")


@pytest.mark.parametrize("url", [None, "postgresql://banking_app@127.0.0.1/banking"])
def test_app_does_not_start_without_a_complete_address(real_startup, monkeypatch, url):
    if url:
        monkeypatch.setenv("DATABASE_URL", url)

    with pytest.raises(DatabaseConfigurationError, match="DATABASE_URL"):
        start()


@pytest.mark.parametrize("role", [OWNER, ADMIN])
def test_app_does_not_start_with_a_role_that_skips_row_level_security(configured, role):
    configured(role)

    with pytest.raises(DatabaseNotReadyError, match="Row-level security"):
        start()


def test_app_does_not_start_without_the_tables(configured, empty_database):
    configured(database=empty_database)

    with pytest.raises(DatabaseNotReadyError, match="UndefinedTable"):
        start()


@pytest.mark.parametrize(
    "damage, problem",
    [
        ("ALTER TABLE tool_calls DISABLE ROW LEVEL SECURITY", "Row-level security"),
        ("DROP INDEX turns_one_running", "turns_one_running"),
        ("DROP INDEX turns_idempotency", "turns_idempotency"),
        ("ALTER TABLE turns DROP COLUMN error_code", "UndefinedColumn"),
        ("REVOKE SELECT ON turns FROM banking_app", "InsufficientPrivilege"),
    ],
)
def test_app_does_not_start_with_a_damaged_schema(
    configured, postgres, database, damage, problem
):
    with postgres.connect(database, OWNER) as owner:
        owner.execute(damage)
    configured(database=database)

    with pytest.raises(DatabaseNotReadyError, match=problem):
        start()


def test_failed_check_does_not_reveal_the_password(postgres, empty_database):
    url = postgres.url(empty_database, APP).set(password="WRONG-SENTINEL")
    engine = create_store_engine(url)

    with pytest.raises(DatabaseNotReadyError) as caught:
        check_database(engine)

    assert "SENTINEL" not in str(caught.value)
    engine.dispose()


def test_request_fails_if_the_store_was_never_opened(client_no_raise, fake_gemini):
    del main.app.state.conversation_store

    assert ask(client_no_raise).status_code == 500
    assert fake_gemini.calls == []


# --- Failures during a request ---


STORAGE_UNAVAILABLE = {
    "error": {
        "code": "STORAGE_UNAVAILABLE",
        "message": "The assistant is temporarily unavailable. Please try again shortly.",
    }
}


@pytest.fixture
def api(new_postgres_store):
    main.app.state.conversation_store = new_postgres_store()
    return TestClient(main.app, headers=auth_headers())


def test_unreachable_database_is_a_503_without_calling_the_model(
    api, fake_gemini, monkeypatch, all_logs
):
    def refuse(*_, **__):
        raise OperationalError("SELECT 1", {}, Exception("password SENTINEL"))

    monkeypatch.setattr(main.app.state.conversation_store._engine, "begin", refuse)

    response = ask(api)

    assert response.status_code == 503
    assert response.json() == STORAGE_UNAVAILABLE
    assert response.headers["retry-after"] == "30"
    main.ErrorResponse.model_validate(response.json())
    assert fake_gemini.calls == []
    assert "Conversation store failed" in all_logs.text
    for value in (*SENSITIVE_VALUES, "SENTINEL"):
        assert value not in all_logs.text


@pytest.mark.parametrize("fails_at", ["tools", "complete"])
def test_reply_is_not_returned_if_it_could_not_be_saved(
    api, postgres, fake_gemini, fails_at
):
    """The database stops while the model is working."""

    def model(contents, **_):
        if len(contents) == 1 and fails_at == "tools":
            postgres.stop()
            return function_call_response(BALANCE)
        if len(contents) == 1:
            return function_call_response(BALANCE)
        postgres.stop()
        return text_response("UNSAVED")

    fake_gemini.runs(model)
    try:
        response = ask(api)
    finally:
        postgres.restart()

    assert response.status_code == 503
    assert response.json() == STORAGE_UNAVAILABLE
    # A round that could not be audited is not followed by another request.
    assert len(fake_gemini.calls) == (1 if fails_at == "tools" else 2)
    store = main.app.state.conversation_store.for_customer(CUSTOMER_ID)
    assert store.messages(SESSION_ID) == []


def test_turn_that_was_taken_over_is_a_timeout(api, postgres, store_database, fake_gemini):
    def model(contents, **_):
        if contents[-1].parts[0].text != CUSTOMER_MESSAGE:
            return text_response("from the second request")
        with postgres.connect(store_database, OWNER) as owner:
            owner.execute("UPDATE turns SET lease_expires_at = '-infinity'")
        assert ask(TestClient(main.app, headers=auth_headers()), "again").status_code == 200
        return text_response("TOO LATE")

    fake_gemini.runs(model)
    response = ask(api)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "AI_SERVICE_TIMEOUT"
    store = main.app.state.conversation_store.for_customer(CUSTOMER_ID)
    assert [m.content for m in store.messages(SESSION_ID)] == [
        "again", "from the second request",
    ]


@pytest.mark.parametrize("reply", ["a\0b", "half a pair \ud83d"])
def test_reply_that_cannot_be_stored_is_a_provider_error(api, fake_gemini, reply):
    fake_gemini.returns(reply)

    response = ask(api)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "AI_SERVICE_ERROR"


def test_tool_calls_are_saved_before_the_next_model_request(
    api, postgres, store_database, fake_gemini
):
    saved = []

    def model(contents, **_):
        with postgres.connect(store_database, OWNER) as owner:
            saved.append(owner.execute("SELECT count(*) FROM tool_calls").fetchone()[0])
        return function_call_response(BALANCE) if len(saved) < 3 else text_response("ok")

    fake_gemini.runs(model)

    assert ask(api).status_code == 200
    assert saved == [0, 1, 2]


# --- Two real servers ---


@pytest.fixture
def servers(postgres, store_database, empty_store_database, tmp_folder):
    empty_store_database()
    key = tmp_folder / "public.pem"
    key.write_bytes(ISSUER_PUBLIC_PEM)
    environment = {
        **os.environ,
        "GEMINI_API_KEY": TEST_API_KEY,
        "JWT_ISSUER": ISSUER,
        "JWT_AUDIENCE": AUDIENCE,
        "JWT_PUBLIC_KEY_PATH": str(key),
        "DATABASE_URL": postgres.url(store_database, APP).render_as_string(
            hide_password=False
        ),
        "TEST_SERVER_PORT": str(postgres.port),
        "TEST_RELEASE_FILE": str(tmp_folder / "release"),
    }
    processes = [
        subprocess.Popen(
            [sys.executable, "-m", "tests.worker", "api"],
            cwd=ROOT, env=environment, text=True, stdout=subprocess.PIPE,
        )
        for _ in range(2)
    ]
    clients = []
    try:
        for process in processes:
            url = f"http://{HOST}:{int(process.stdout.readline())}"
            clients.append(
                httpx2.Client(
                    base_url=url, headers=auth_headers(), timeout=30, trust_env=False
                )
            )
        for client in clients:
            wait_until(lambda: is_up(client))
        yield clients, processes, tmp_folder / "release"
    finally:
        for client in clients:
            client.close()
        for process in processes:
            process.kill()
            process.communicate()
        empty_store_database()


def is_up(client):
    try:
        return client.get("/").status_code == 200
    except httpx2.TransportError:
        return False


def wait_until(condition):
    deadline = time.monotonic() + 40
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def saved_tool_calls(postgres, database):
    with postgres.connect(database, OWNER) as owner:
        return owner.execute("SELECT count(*) FROM tool_calls").fetchone()[0]


def test_two_servers_share_one_conversation(servers, postgres, store_database):
    (first, second), processes, release = servers
    results = []
    slow = threading.Thread(target=lambda: results.append(ask(first, "slow")))
    slow.start()
    # Its tool call is saved, so the first server is inside the turn.
    wait_until(lambda: saved_tool_calls(postgres, store_database) == 1)

    assert ask(second, "hello").status_code == 409

    release.touch()
    slow.join(30)
    assert results[0].json() == {"reply": "slow answer"}
    # The second server sees what the first one saved.
    assert ask(second, "hello").json() == {"reply": "answer after 2 messages"}
    assert ask(first, "hello").json() == {"reply": "answer after 4 messages"}


def test_conversation_of_a_killed_server_continues_on_the_other(
    servers, postgres, store_database
):
    (first, second), (first_process, _), _ = servers
    assert ask(first, "hello").status_code == 200

    def ask_and_fail():
        with pytest.raises(httpx2.TransportError):
            ask(first, "slow")

    slow = threading.Thread(target=ask_and_fail)
    slow.start()
    wait_until(lambda: saved_tool_calls(postgres, store_database) == 1)
    first_process.kill()
    slow.join(30)

    assert ask(second, "hello").status_code == 409
    with postgres.connect(store_database, OWNER) as owner:
        owner.execute(
            "UPDATE turns SET lease_expires_at = '-infinity' WHERE status = 'running'"
        )
    # The unanswered question is not part of the conversation.
    assert ask(second, "hello").json() == {"reply": "answer after 2 messages"}
    assert saved_tool_calls(postgres, store_database) == 1

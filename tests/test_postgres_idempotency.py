"""Idempotency keys when connections, processes and servers fail.

tests/test_store_contract.py and tests/test_idempotency.py have the normal cases.
The workers and API servers here are separate processes.
"""

import re
import threading
import time
import uuid

import httpx2
import psycopg
import pytest
from fastapi.testclient import TestClient

from app import main
from app.conversation_store import (
    AlreadyAnsweredError,
    ConversationBusyError,
    TurnLostError,
)
from app.idempotency import IdempotencyKey
from tests.fakes import CUSTOMER_ID, SESSION_ID, auth_headers, text_response
from tests.migrations import ROOT
from tests.postgres import OWNER
from tests.test_postgres_api import (  # noqa: F401 (fixtures)
    api,
    configured,
    real_startup,
    servers,
)
from tests.test_postgres_store import (  # noqa: F401 (fixtures)
    RECORD,
    alice,
    expire_leases,
    lose_connection,
    owner,
    pair,
    store,
    turns,
    worker_processes,
    workers,
)

KEY = IdempotencyKey("key-1", "1" * 64)


def begin(customer, key=KEY, session_id="s"):
    return customer.turn(session_id, uuid.uuid4().hex, key)


def answer(customer, question="q", reply="a", key=KEY):
    with begin(customer, key) as turn:
        turn.complete(question, reply)


def saved_reply(customer, key=KEY):
    with pytest.raises(AlreadyAnsweredError) as caught:
        with begin(customer, key):
            pytest.fail("The turn started")
    return caught.value.reply


def ask(client, message="hello", key="key-1"):
    return client.post(
        "/chat",
        json={"session_id": SESSION_ID, "message": message},
        headers={"Idempotency-Key": key},
    )


def statuses(owner):
    return [row[0] for row in turns(owner)]


def assert_replayed(response, reply):
    assert response.json() == {"reply": reply}
    assert response.headers["idempotency-replayed"] == "true"


# --- The connection is lost and nobody knows whether the commit happened ---


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("at_commit", [1, 2, 3], ids=["begin", "tools", "complete"])
def test_connection_lost_once_during_a_commit(
    alice, store, owner, monkeypatch, at_commit, saved
):
    lose_connection(store, monkeypatch, at_commit=at_commit, saved=saved)

    with begin(alice) as turn:
        turn.record_tool_calls([RECORD])
        turn.complete("q", "a")

    assert saved_reply(alice) == "a"
    assert turns(owner) == [("completed", "q", "a", None)]


def test_connection_ended_by_the_server_before_a_commit(
    postgres, alice, store, owner, monkeypatch
):
    """The error comes from PostgreSQL itself: its process for us is gone."""
    dialect, killed = store._engine.dialect, []
    commit = dialect.do_commit

    def do_commit(connection):
        if not killed:
            killed.append(connection.driver_connection.info.backend_pid)
            with postgres.admin() as admin:
                admin.execute("SELECT pg_terminate_backend(%s, 5000)", killed)
        commit(connection)

    with begin(alice) as turn:
        monkeypatch.setattr(dialect, "do_commit", do_commit)
        turn.complete("q", "a")

    assert killed
    assert saved_reply(alice) == "a"
    assert statuses(owner) == ["completed"]


@pytest.mark.parametrize("saved", [True, False])
def test_database_stops_around_the_commit_of_a_reply(
    api, postgres, store_database, fake_gemini, monkeypatch, saved
):
    """The server's own retry fails too, so the client gets a 503 and must ask again."""
    dialect = main.app.state.conversation_store._engine.dialect
    commit = dialect.do_commit

    def stop_at_commit(connection):
        if saved:
            commit(connection)
        postgres.stop()
        if saved:
            raise psycopg.OperationalError("connection lost")
        commit(connection)  # Fails by itself.

    def model(**_):
        if len(fake_gemini.calls) == 1:
            monkeypatch.setattr(dialect, "do_commit", stop_at_commit)
        return text_response(f"reply {len(fake_gemini.calls)}")

    fake_gemini.runs(model)
    try:
        first = ask(api)
    finally:
        postgres.restart()
        monkeypatch.setattr(dialect, "do_commit", commit)

    # The same answer in both cases: the API cannot know either.
    assert first.status_code == 503
    assert first.json()["error"]["code"] == "STORAGE_UNAVAILABLE"

    with postgres.connect(store_database, OWNER) as owner:
        if saved:
            assert_replayed(ask(api), "reply 1")
            assert statuses(owner) == ["completed"]
        else:
            # It looks like a turn that is still running, until its lease ends.
            assert ask(api).json()["error"]["code"] == "CONVERSATION_BUSY"
            expire_leases(owner)
            assert ask(api).json() == {"reply": "reply 2"}
            assert_replayed(ask(api), "reply 2")
            assert statuses(owner) == ["abandoned", "completed"]


@pytest.mark.parametrize("saved", [True, False])
def test_retry_waits_for_a_commit_that_is_still_under_way(alice, store, owner, saved):
    """The client is gone and the lease is over, but PostgreSQL is not finished."""
    block = begin(alice)
    block.__enter__()
    expire_leases(owner)
    outcome = []

    def retry():
        try:
            answer(alice, reply="second")
            outcome.append("second")
        except AlreadyAnsweredError as answered:
            outcome.append(answered.reply)

    with psycopg.connect(owner.info.dsn, password=owner.info.password) as unfinished:
        unfinished.execute(
            "UPDATE turns SET status = 'completed', user_text = 'q', "
            "assistant_text = 'first', finished_at = now()"
        )
        thread = threading.Thread(target=retry)
        thread.start()
        deadline = time.monotonic() + 1.5
        waiting = "SELECT count(*) FROM pg_locks WHERE NOT granted"
        while owner.execute(waiting).fetchone() == (0,):
            assert time.monotonic() < deadline, "the retry did not wait"
        assert outcome == []
        unfinished.commit() if saved else unfinished.rollback()
    thread.join(10)
    block.__exit__(None, None, None)

    assert outcome == ["first" if saved else "second"]
    assert statuses(owner).count("completed") == 1


# --- Leases ---


def test_late_worker_cannot_replace_the_retrys_result(alice, owner):
    with pytest.raises(TurnLostError):
        with begin(alice) as late:
            expire_leases(owner)
            answer(alice, reply="from the retry")
            late.complete("q", "late")

    assert saved_reply(alice) == "from the retry"
    assert statuses(owner) == ["abandoned", "completed"]


def test_late_worker_cannot_save_while_the_retry_is_running(alice, owner):
    with begin(alice) as late:
        expire_leases(owner)
        with begin(alice) as retry:
            with pytest.raises(TurnLostError):
                late.complete("q", "late")
            retry.complete("q", "from the retry")

    assert saved_reply(alice) == "from the retry"


def test_key_is_usable_again_when_the_lease_of_a_dead_process_ends(new_postgres_store):
    """In real time, with a short lease."""
    alice = new_postgres_store(lease_seconds=1).for_customer("alice")
    never_left = begin(alice)
    never_left.__enter__()
    busy = 0

    while busy < 200:
        try:
            answer(alice)
            break
        except ConversationBusyError:
            busy += 1
            time.sleep(0.05)

    assert busy > 0
    assert saved_reply(alice) == "a"


# --- Expiry ---


def expire_keys(owner):
    owner.execute(
        "UPDATE turns SET key_expires_at = clock_timestamp() - interval '1 second'"
    )


def test_key_is_kept_for_24_hours(alice, owner):
    answer(alice)

    assert owner.execute(
        "SELECT key_expires_at - started_at BETWEEN interval '23:59:59' "
        "AND interval '24:00:01', idempotency_key, request_hash FROM turns"
    ).fetchall() == [(True, KEY.key, KEY.request_hash)]


def test_expired_key_is_cleared_and_can_be_used_again(alice, owner):
    answer(alice, reply="old")
    expire_keys(owner)

    answer(alice, reply="new")

    assert saved_reply(alice) == "new"
    assert alice.messages("s") == pair("q", "old") + pair("q", "new")
    assert owner.execute(
        "SELECT idempotency_key, request_hash, key_expires_at IS NULL "
        "FROM turns ORDER BY seq"
    ).fetchall() == [(None, None, True), (KEY.key, KEY.request_hash, False)]


def test_documented_cleanup_removes_only_expired_keys(alice, owner):
    [statement] = re.findall(
        r"```sql\n(UPDATE turns.*?;)\n```",
        (ROOT / "docs" / "idempotency.md").read_text(encoding="utf-8"),
        re.DOTALL,
    )
    answer(alice, reply="old")
    expire_keys(owner)
    current = IdempotencyKey("key-2", "2" * 64)
    answer(alice, reply="current", key=current)

    owner.execute(statement)

    assert owner.execute(
        "SELECT idempotency_key FROM turns ORDER BY seq"
    ).fetchall() == [(None,), ("key-2",)]
    assert len(alice.messages("s")) == 4


# --- Restart ---


def test_saved_reply_survives_a_restart_of_the_app(configured, fake_gemini):
    fake_gemini.returns("before the restart")
    with TestClient(main.app, headers=auth_headers()) as client:
        ask(client)

    with TestClient(main.app, headers=auth_headers()) as client:
        assert_replayed(ask(client), "before the restart")
    assert len(fake_gemini.calls) == 1


# --- Several processes ---


def test_one_process_answers_and_the_others_return_its_reply(workers, alice, owner):
    winners = set()

    for n in range(40):
        command = f"begin s{n % 4} key-{n} question"
        for worker in workers:
            worker.send(command)
        replies = [worker.reply() for worker in workers]
        assert sorted(reply[0] for reply in replies) == ["busy"] * 3 + ["won"]

        [winner] = [i for i, reply in enumerate(replies) if reply[0] == "won"]
        assert workers[winner].ask("complete") == ["ok"]
        assert workers[winner].ask("leave") == ["ok"]
        for worker in workers:
            assert worker.ask(command) == ["answered", f"a-{replies[winner][1]}"]
        winners.add(winner)

    assert len(winners) > 1, "the processes never really competed"
    assert statuses(owner) == ["completed"] * 40


def test_one_key_for_different_conversations_at_the_same_moment(workers, owner):
    """Their conversations have different locks: only the key can stop them."""
    for n in range(40):
        for i, worker in enumerate(workers):
            worker.send(f"begin s{n}-{i} key-{n} question")
        replies = [worker.reply()[0] for worker in workers]
        assert sorted(replies) == ["reused"] * 3 + ["won"]
        assert workers[replies.index("won")].ask("leave") == ["ok"]

    # The refused ones left no trace, not even an empty conversation.
    assert owner.execute("SELECT count(*) FROM conversations").fetchone() == (40,)


def send_at_once(requests):
    start = threading.Barrier(len(requests), timeout=20)
    responses = [None] * len(requests)

    def send(index, request):
        start.wait()
        responses[index] = request()

    threads = [
        threading.Thread(target=send, args=item) for item in enumerate(requests)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    return responses


def test_identical_requests_to_two_servers_are_answered_once(
    servers, postgres, store_database
):
    clients, *_ = servers

    for n in range(10):
        key = f"key-{n}"
        responses = send_at_once([lambda c=c: ask(c, "unique", key) for c in clients * 4])

        # Every reply is different, so a second answer would be noticed.
        replies = {r.json()["reply"] for r in responses if r.status_code == 200}
        assert len(replies) == 1
        refused = [r.json()["error"]["code"] for r in responses if r.status_code != 200]
        assert set(refused) <= {"CONVERSATION_BUSY"}
        for client in clients:
            assert_replayed(ask(client, "unique", key), *replies)

    with postgres.connect(store_database, OWNER) as owner:
        assert statuses(owner) == ["completed"] * 10


def test_customers_with_the_same_key_at_once_get_their_own_replies(
    servers, postgres, store_database
):
    (first, second), *_ = servers
    second.headers.update(auth_headers("CUST002"))

    for n in range(10):
        responses = send_at_once(
            [lambda c=c: ask(c, "unique", f"key-{n}") for c in (first, second)]
        )
        assert [r.status_code for r in responses] == [200, 200]
        replies = [r.json()["reply"] for r in responses]
        assert replies[0] != replies[1]
        assert [ask(c, "unique", f"key-{n}").json()["reply"] for c in (first, second)] == replies

    with postgres.connect(store_database, OWNER) as owner:
        assert owner.execute(
            "SELECT customer_id, count(*) FROM turns GROUP BY 1 ORDER BY 1"
        ).fetchall() == [(CUSTOMER_ID, 10), ("CUST002", 10)]


@pytest.mark.parametrize("saved", [True, False])
def test_server_dies_at_the_commit_of_a_reply(servers, postgres, store_database, saved):
    """The process ends just after, or just before, the reply is committed."""
    (first, second), (process, _), _ = servers
    message = f"die {'after' if saved else 'before'} saving"

    with pytest.raises(httpx2.TransportError):
        ask(first, message)
    assert process.wait(10) == 1

    with postgres.connect(store_database, OWNER) as owner:
        if saved:
            [(_, _, reply, _)] = turns(owner)
            assert_replayed(ask(second, message), reply)
            assert statuses(owner) == ["completed"]
        else:
            assert ask(second, message).json()["error"]["code"] == "CONVERSATION_BUSY"
            expire_leases(owner)
            reply = ask(second, message).json()["reply"]
            assert_replayed(ask(second, message), reply)
            assert statuses(owner) == ["abandoned", "completed"]

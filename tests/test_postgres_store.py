"""What only a real database can show: tests/test_store_contract.py has the rest."""

import datetime
import os
import subprocess
import sys
import threading
import time
import uuid

import psycopg
import pytest
from sqlalchemy import event, text

from app.conversation_store import (
    ConversationBusyError,
    Message,
    StoreUnavailableError,
    TurnLostError,
)
from app.tools import ToolAuditRecord
from tests.postgres import APP, OWNER
from tests.migrations import ROOT

RECORD = ToolAuditRecord("0" * 32, "get_my_account_balance", {}, "ok")


@pytest.fixture
def store(new_postgres_store):
    return new_postgres_store()


@pytest.fixture
def alice(store):
    return store.for_customer("alice")


@pytest.fixture
def owner(postgres, store_database, store):
    """Sees every row, and can change what the API's role cannot."""
    with postgres.connect(store_database, OWNER) as connection:
        yield connection


def begin(customer, session_id="s", turn_id=None):
    return customer.turn(session_id, turn_id or uuid.uuid4().hex)


def exchange(customer, question="q", answer="a", session_id="s"):
    with begin(customer, session_id) as turn:
        turn.complete(question, answer)


def pair(question="q", answer="a"):
    return [Message("user", question), Message("assistant", answer)]


def turns(owner):
    return owner.execute(
        "SELECT status, user_text, assistant_text, error_code FROM turns ORDER BY seq"
    ).fetchall()


def expire_leases(owner):
    """As if 90 seconds had passed without a sign of life."""
    owner.execute(
        "UPDATE turns SET lease_expires_at = clock_timestamp() - interval '1 second' "
        "WHERE status = 'running'"
    )


# --- Persistence ---


def test_conversations_survive_a_restart_of_the_api(new_postgres_store):
    turn_id = uuid.uuid4().hex
    record = ToolAuditRecord(turn_id, "tool", {"transaction_id": "TXN1"}, "not_found")
    before = new_postgres_store()
    with begin(before.for_customer("alice"), turn_id=turn_id) as turn:
        turn.record_tool_calls([record])
        turn.complete("q", "a")
    before._engine.dispose()

    alice = new_postgres_store().for_customer("alice")

    assert alice.messages("s") == pair()
    assert alice.tool_calls("s") == [record]
    with begin(alice) as turn:
        assert turn.history == pair()


def test_turn_is_stored_under_the_request_id(alice, owner):
    turn_id = uuid.uuid4().hex
    with begin(alice, turn_id=turn_id) as turn:
        turn.complete("q", "a")

    assert owner.execute("SELECT id, customer_id FROM turns").fetchall() == [
        (uuid.UUID(turn_id), "alice")
    ]


def test_failed_turn_keeps_the_reason_but_no_text(alice, owner):
    with pytest.raises(LookupError):
        with begin(alice):
            raise LookupError("customer text SENTINEL")

    assert turns(owner) == [("failed", None, None, "LookupError")]


def test_invented_tool_name_with_unstorable_characters_is_audited(alice):
    with begin(alice) as turn:
        turn.record_tool_calls([ToolAuditRecord("0" * 32, "a\0b\ud800", None, "x")])

    assert [record.tool for record in alice.tool_calls("s")] == ["a\ufffdb?"]


# --- Rollback ---


def test_audit_batch_is_saved_whole_or_not_at_all(alice, owner):
    invalid = ToolAuditRecord("0" * 32, "x" * 65, {}, "ok")

    with pytest.raises(StoreUnavailableError):
        with begin(alice) as turn:
            turn.record_tool_calls([RECORD, invalid])

    assert alice.tool_calls("s") == []
    assert turns(owner) == [("failed", None, None, "StoreUnavailableError")]


def fail_when(owner, table, condition):
    """The database itself refuses, after earlier statements succeeded."""
    owner.execute("""
        CREATE FUNCTION pg_temp_fail() RETURNS trigger LANGUAGE plpgsql AS
        $$ BEGIN RAISE EXCEPTION 'injected SENTINEL'; END $$
    """)
    owner.execute(
        f"CREATE TRIGGER injected AFTER INSERT OR UPDATE ON {table} FOR EACH ROW "
        f"WHEN ({condition}) EXECUTE FUNCTION pg_temp_fail()"
    )


@pytest.fixture
def remove_injected_failure(owner):
    yield
    owner.execute("DROP FUNCTION IF EXISTS pg_temp_fail CASCADE")


def test_failure_while_beginning_leaves_nothing_behind(
    alice, owner, remove_injected_failure
):
    fail_when(owner, "turns", "NEW.status = 'running'")

    with pytest.raises(StoreUnavailableError):
        with begin(alice):
            pytest.fail("The turn started")

    # The conversation was created first in the same transaction.
    assert owner.execute("SELECT count(*) FROM conversations").fetchone() == (0,)


def test_failure_while_completing_saves_neither_message(
    alice, owner, remove_injected_failure
):
    fail_when(owner, "turns", "NEW.status = 'completed'")

    with pytest.raises(StoreUnavailableError) as caught:
        with begin(alice) as turn:
            turn.complete("customer SENTINEL", "reply SENTINEL")

    assert turns(owner) == [("failed", None, None, "StoreUnavailableError")]
    # The error carries neither the database's message nor the customer's.
    assert "SENTINEL" not in repr(caught.value)
    assert caught.value.__suppress_context__


# --- Losing the connection ---


def lose_connection(store, monkeypatch, *, at_commit, saved):
    """Break the connection at the nth commit, before or after it is saved."""
    dialect = store._engine.dialect
    commit = dialect.do_commit
    commits = []

    def do_commit(connection):
        commits.append(connection)
        if len(commits) != at_commit:
            return commit(connection)
        if saved:
            commit(connection)
        connection.driver_connection.close()
        raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(dialect, "do_commit", do_commit)
    return commits


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("at_commit", [1, 2, 3], ids=["begin", "tools", "complete"])
def test_connection_lost_during_a_commit_is_recovered(
    alice, store, owner, monkeypatch, at_commit, saved
):
    # Nobody can tell which case it is, so the retry must be right in both.
    commits = lose_connection(store, monkeypatch, at_commit=at_commit, saved=saved)

    with begin(alice) as turn:
        turn.record_tool_calls([RECORD])
        turn.complete("q", "a")

    assert len(commits) == 4  # Three transactions, one of them twice.
    assert turns(owner) == [("completed", "q", "a", None)]
    assert len(alice.tool_calls("s")) == 1


def test_deadlock_is_retried_once(alice, store):
    attempts = []

    def work(connection):
        attempts.append(1)
        if len(attempts) == 1:
            connection.execute(text("DO $$ BEGIN RAISE SQLSTATE '40P01'; END $$"))
        return "done"

    assert alice._run(work) == "done"
    assert len(attempts) == 2


def test_stopped_database_never_returns_an_unsaved_reply(postgres, alice, store):
    exchange(alice, "q1", "a1")

    with pytest.raises(StoreUnavailableError):
        with begin(alice) as turn:
            postgres.stop()
            try:
                with pytest.raises(StoreUnavailableError):
                    turn.record_tool_calls([RECORD])
                turn.complete("q2", "a2")
            finally:
                # Leaving the block cannot reach the database either.
                turn._leave("Stopped")
                with pytest.raises(StoreUnavailableError):
                    alice.messages("s")
                postgres.restart()

    # Saved conversations are intact. The turn holds its lock until the lease ends.
    assert alice.messages("s") == pair("q1", "a1")
    with pytest.raises(ConversationBusyError):
        with begin(alice):
            pass
    with postgres.connect(store._engine.url.database, OWNER) as owner:
        expire_leases(owner)
    exchange(alice, "q3", "a3")
    assert alice.messages("s") == pair("q1", "a1") + pair("q3", "a3")


# --- The lease ---


def test_expired_turn_is_taken_over_and_its_audit_kept(alice, owner):
    with pytest.raises(TurnLostError):
        with begin(alice) as late:
            late.record_tool_calls([RECORD])
            expire_leases(owner)

            with begin(alice) as current:
                # The late one's tool did run, so it is still audited.
                with pytest.raises(TurnLostError):
                    late.record_tool_calls([RECORD])
                with pytest.raises(TurnLostError):
                    late.complete("late", "late")
                late._leave("late")  # Must not free the other's turn.
                with pytest.raises(ConversationBusyError):
                    with begin(alice):
                        pass
                current.complete("q", "a")
            late._ended = False
            late.complete("later", "later")

    assert alice.messages("s") == pair()
    assert len(alice.tool_calls("s")) == 2
    assert [row[0] for row in turns(owner)] == ["abandoned", "completed"]


def test_expired_turn_that_nobody_took_over_is_still_valid(alice, owner):
    with begin(alice) as turn:
        expire_leases(owner)
        turn.complete("q", "a")

    assert alice.messages("s") == pair()


@pytest.mark.parametrize("records", [[RECORD], []])
def test_each_round_of_tool_calls_renews_the_lease(alice, owner, records):
    remaining = "SELECT lease_expires_at - clock_timestamp() FROM turns"

    with begin(alice) as turn:
        expire_leases(owner)
        turn.record_tool_calls(records)
        [left] = owner.execute(remaining).fetchone()

    assert datetime.timedelta(seconds=80) < left <= datetime.timedelta(seconds=90)


def test_late_answer_races_a_takeover(alice, owner):
    """Either the late answer is saved or the turn is taken over, never both."""
    outcomes = []
    delay = 0.0

    for n in range(60):
        session = f"race-{n}"
        start = threading.Barrier(2, timeout=10)
        block = begin(alice, session)
        late = block.__enter__()
        expire_leases(owner)

        def take_over():
            start.wait()
            exchange(alice, "new", "new", session)

        thread = threading.Thread(target=take_over)
        thread.start()
        start.wait()
        time.sleep(delay)
        try:
            late.complete("late", "late")
            saved = True
        except TurnLostError:
            saved = False
        thread.join(10)
        block.__exit__(None, None, None)

        expected = pair("late", "late") * saved + pair("new", "new")
        assert alice.messages(session) == expected
        outcomes.append(saved)
        # Move towards the moment where either could win.
        delay = max(0.0, delay + (0.001 if saved else -0.001))

    assert set(outcomes) == {True, False}, "the two never really raced"


# --- Several processes ---


class Worker:
    def __init__(self, server, database):
        url = server.url(database, APP).render_as_string(hide_password=False)
        self.process = subprocess.Popen(
            [sys.executable, "-m", "tests.worker", "store"],
            cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env={**os.environ, "DATABASE_URL": url, "TEST_SERVER_PORT": str(server.port)},
        )

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def reply(self):
        return self.process.stdout.readline().split()

    def ask(self, command):
        self.send(command)
        return self.reply()

    def kill(self):
        self.process.kill()
        self.process.communicate()


@pytest.fixture(scope="module")
def worker_processes(postgres, store_database):
    """Shared, because starting them is slow. The fifth is there to be killed."""
    started = [Worker(postgres, store_database) for _ in range(5)]
    assert [worker.reply() for worker in started] == [["ready"]] * 5
    yield started
    for worker in started:
        worker.kill()


@pytest.fixture
def workers(worker_processes, store):
    return worker_processes[:4]


def compete(workers, session):
    for worker in workers:
        worker.send(f"begin {session}")
    replies = [worker.reply() for worker in workers]
    return [w for w, reply in zip(workers, replies) if reply[0] == "won"], replies


def test_exactly_one_process_wins_each_conversation(workers, alice):
    winners = set()

    for n in range(50):
        # New conversations, then ones that already exist.
        session = f"s{n % 25}"
        won, replies = compete(workers, session)
        assert sorted(reply[0] for reply in replies) == ["busy"] * 3 + ["won"]
        assert won[0].ask("complete") == ["ok"]
        assert won[0].ask("leave") == ["ok"]
        winners.add(workers.index(won[0]))

    assert len(winners) > 1, "the processes never really competed"
    assert all(len(alice.messages(f"s{n}")) == 4 for n in range(25))


def test_without_the_index_several_processes_win(workers, owner):
    """The test above can fail: this index is what protects a conversation."""
    [definition] = owner.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'turns_one_running'"
    ).fetchone()
    owner.execute("DROP INDEX turns_one_running")
    try:
        won, _ = compete(workers, "s")
        assert len(won) == 4
    finally:
        owner.execute("TRUNCATE conversations, turns, tool_calls")
        owner.execute(definition)


def test_conversation_of_a_killed_process_is_recovered(
    worker_processes, alice, owner
):
    survivor, *_, crashed = worker_processes
    assert crashed.ask("begin s")[0] == "won"
    assert crashed.ask("tool before_the_crash") == ["ok"]
    crashed.kill()

    assert survivor.ask("begin s") == ["busy"]
    expire_leases(owner)
    assert survivor.ask("begin s")[0] == "won"
    assert survivor.ask("complete") == ["ok"]

    assert [row[0] for row in turns(owner)] == ["abandoned", "completed"]
    assert [record.tool for record in alice.tool_calls("s")] == ["before_the_crash"]
    assert len(alice.messages("s")) == 2


def test_lease_ends_by_itself(new_postgres_store):
    """The same with real time instead of a changed row."""
    alice = new_postgres_store(lease_seconds=1).for_customer("alice")
    never_left = begin(alice)  # Like a process that died.
    never_left.__enter__()
    waited = threading.Event()

    for attempt in range(100):
        try:
            exchange(alice)
            break
        except ConversationBusyError:
            waited.wait(0.05)

    assert attempt > 0
    assert alice.messages("s") == pair()


# --- Connections and customers ---


def test_no_connection_is_held_while_the_model_runs(new_postgres_store):
    store = new_postgres_store(pool_size=1)
    alice, bob = store.for_customer("alice"), store.for_customer("bob")

    with begin(alice) as turn:
        assert store._engine.pool.checkedout() == 0
        exchange(bob)  # Would wait for ever if Alice's turn kept it.
        turn.complete("q", "a")


def test_reused_connection_does_not_remember_the_customer(new_postgres_store):
    store = new_postgres_store(pool_size=1)
    exchange(store.for_customer("alice"))

    with store._engine.connect() as connection:
        query = "SELECT count(*), current_setting('app.customer_id', true) FROM turns"
        # A query without a customer, on the connection Alice just used.
        assert connection.execute(text(query + " GROUP BY 2")).all() == []
        assert not connection.scalar(text("SELECT current_setting('app.customer_id')"))


def test_query_that_forgets_the_filter_sees_only_own_rows(store, alice):
    exchange(alice)
    exchange(store.for_customer("bob"), "bob's", "bob's")

    count = text("SELECT count(*) FROM turns")
    assert alice._run(lambda connection: connection.scalar(count)) == 1


def test_customers_text_is_data_not_sql(store, alice):
    hostile = "'); DROP TABLE turns; -- %(id)s :id"
    exchange(alice, hostile, hostile)

    assert alice.messages("s") == pair(hostile, hostile)
    assert store.for_customer("x' OR '1'='1").messages("s") == []


def test_queries_are_never_logged_with_their_values(store, alice, all_logs):
    seen = []
    event.listen(store._engine, "handle_error", lambda c: seen.append(c.sqlalchemy_exception))

    with pytest.raises(StoreUnavailableError):
        with begin(alice) as turn:
            turn.complete("question SENTINEL", None)  # Breaks a CHECK constraint.

    assert seen and "SENTINEL" not in str(seen[0].statement) + all_logs.text

"""What the schema itself guarantees, checked on real PostgreSQL.

Rows are written with plain SQL: the store that will use these tables does not
exist yet."""

import json
import uuid

import psycopg
import pytest
from psycopg import errors
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app.models import Conversation, ToolCall, Turn
from tests.postgres import APP, OWNER

ALICE = "CUST001"
BOB = "CUST002"


def as_customer(connection, customer):
    # True: the setting ends with the transaction.
    connection.execute("SELECT set_config('app.customer_id', %s, true)", (customer,))


def add_conversation(connection, customer=ALICE, session="session-1"):
    return connection.execute(
        "INSERT INTO conversations (customer_id, session_id) VALUES (%s, %s) RETURNING id",
        (customer, session),
    ).fetchone()[0]


def add_turn(connection, conversation, customer=ALICE, **values):
    values = {
        "id": uuid.uuid4(),
        "conversation_id": conversation,
        "customer_id": customer,
        "status": "running",
        "lease_expires_at": "infinity",
        **values,
    }
    if values.get("idempotency_key") is not None:
        values = {"request_hash": "0" * 64, "key_expires_at": "infinity", **values}
    if values["status"] != "running":
        values.setdefault("finished_at", "now")
    if values["status"] == "completed":
        values.setdefault("user_text", "question")
        values.setdefault("assistant_text", "answer")

    connection.execute(
        f"INSERT INTO turns ({', '.join(values)}) "
        f"VALUES ({', '.join(['%s'] * len(values))})",
        list(values.values()),
    )
    return values["id"]


def add_tool_call(connection, turn, customer=ALICE, position=1, **values):
    values = {"tool": "get_my_account_balance", "status": "ok", **values}
    connection.execute(
        "INSERT INTO tool_calls (turn_id, customer_id, position, tool, status) "
        "VALUES (%s, %s, %s, %s, %s)",
        (turn, customer, position, values["tool"], values["status"]),
    )


@pytest.fixture(scope="module")
def shared_database(postgres, migrated_template):
    with postgres.database(template=migrated_template) as name:
        yield name


@pytest.fixture
def database(postgres, shared_database):
    """One database for this file, emptied after each test: much faster."""
    yield shared_database
    with postgres.connect(shared_database, OWNER) as connection:
        connection.execute("TRUNCATE conversations, turns, tool_calls")


@pytest.fixture
def owner(postgres, database):
    """Sees every row: constraints are tested without row-level security."""
    with postgres.connect(database, OWNER) as connection:
        yield connection


@pytest.fixture
def app(postgres, database):
    """Connected the way the API will be."""
    with postgres.connect(database, APP) as connection:
        yield connection


# --- Uniqueness ---


def test_session_is_unique_per_customer(owner):
    add_conversation(owner, ALICE, "same")
    add_conversation(owner, BOB, "same")  # Clients choose the ID: no conflict.

    with pytest.raises(errors.UniqueViolation, match="conversations_session_key"):
        add_conversation(owner, ALICE, "same")


def test_one_running_turn_per_conversation(owner):
    first, second = add_conversation(owner), add_conversation(owner, session="s2")
    add_turn(owner, first, status="completed")
    add_turn(owner, first)
    add_turn(owner, second)

    with pytest.raises(errors.UniqueViolation, match="turns_one_running"):
        add_turn(owner, first)


@pytest.mark.parametrize("status, reusable", [
    ("running", False), ("completed", False), ("failed", True), ("abandoned", True),
])
def test_key_is_unique_unless_the_turn_did_not_finish(owner, status, reusable):
    conversation = add_conversation(owner)
    add_turn(owner, conversation, status=status, idempotency_key="k")
    # Another customer's key is unrelated, even if it is the same.
    add_turn(owner, add_conversation(owner, BOB), BOB, idempotency_key="k")

    # The customer's other conversations share the key.
    for target in (add_conversation(owner, session="s2"), conversation):
        if reusable:
            add_turn(owner, target, status="completed", idempotency_key="k")
            reusable = False
        else:
            with pytest.raises(errors.UniqueViolation, match="turns_idempotency"):
                add_turn(owner, target, status="completed", idempotency_key="k")


def test_tool_call_position_is_unique_in_its_turn(owner):
    turn = add_turn(owner, add_conversation(owner))
    add_tool_call(owner, turn, position=1)
    add_tool_call(owner, turn, position=2)

    with pytest.raises(errors.UniqueViolation, match="tool_calls_position_key"):
        add_tool_call(owner, turn, position=2)


# --- Relationships ---


def test_turn_needs_a_conversation(owner):
    with pytest.raises(errors.ForeignKeyViolation, match="turns_conversation_fkey"):
        add_turn(owner, 12345)


def test_turn_cannot_join_another_customers_conversation(owner):
    conversation = add_conversation(owner, ALICE)

    with pytest.raises(errors.ForeignKeyViolation, match="turns_conversation_fkey"):
        add_turn(owner, conversation, BOB)


def test_tool_call_cannot_join_another_customers_turn(owner):
    turn = add_turn(owner, add_conversation(owner, ALICE), ALICE)

    with pytest.raises(errors.ForeignKeyViolation, match="tool_calls_turn_fkey"):
        add_tool_call(owner, turn, BOB)


def test_audited_turns_cannot_be_deleted(owner):
    conversation = add_conversation(owner)
    turn = add_turn(owner, conversation)
    add_tool_call(owner, turn)

    with pytest.raises(errors.ForeignKeyViolation, match="tool_calls_turn_fkey"):
        owner.execute("DELETE FROM turns")
    with pytest.raises(errors.ForeignKeyViolation, match="turns_conversation_fkey"):
        owner.execute("DELETE FROM conversations")


# --- Values ---


@pytest.mark.parametrize("values, constraint", [
    ({"status": "unknown"}, "turns_status_check"),
    ({"status": "completed", "user_text": None}, "turns_user_text_check"),
    ({"status": "completed", "assistant_text": None}, "turns_assistant_text_check"),
    # A failed turn never keeps the customer's message.
    ({"status": "failed", "user_text": "q"}, "turns_user_text_check"),
    ({"status": "running", "assistant_text": "a"}, "turns_assistant_text_check"),
    ({"status": "running", "finished_at": "now"}, "turns_finished_at_check"),
    ({"status": "failed", "finished_at": None}, "turns_finished_at_check"),
    ({"idempotency_key": "no spaces"}, "turns_idempotency_key_check"),
    ({"idempotency_key": ""}, "turns_idempotency_key_check"),
    # A key without its request or expiry could not be answered correctly.
    ({"idempotency_key": "k", "request_hash": None}, "turns_idempotency_complete_check"),
    ({"idempotency_key": "k", "key_expires_at": None}, "turns_idempotency_complete_check"),
    ({"request_hash": "0" * 64}, "turns_idempotency_complete_check"),
    ({"idempotency_key": "k", "request_hash": "question"}, "turns_request_hash_check"),
])
def test_invalid_turn_is_refused(owner, values, constraint):
    conversation = add_conversation(owner)

    with pytest.raises(errors.CheckViolation, match=constraint):
        add_turn(owner, conversation, **values)


@pytest.mark.parametrize("customer, session, constraint", [
    ("", "s", "conversations_customer_id_check"),
    ("c" * 256, "s", "conversations_customer_id_check"),
    ("c", "", "conversations_session_id_check"),
    ("c", "s" * 65, "conversations_session_id_check"),
    ("c", "a b", "conversations_session_id_check"),
    ("c", "line\n", "conversations_session_id_check"),
])
def test_invalid_conversation_is_refused(owner, customer, session, constraint):
    with pytest.raises(errors.CheckViolation, match=constraint):
        add_conversation(owner, customer, session)


@pytest.mark.parametrize("values, constraint", [
    ({"position": 0}, "tool_calls_position_check"),
    ({"tool": "t" * 65}, "tool_calls_tool_check"),
])
def test_invalid_tool_call_is_refused(owner, values, constraint):
    turn = add_turn(owner, add_conversation(owner))

    with pytest.raises(errors.CheckViolation, match=constraint):
        add_tool_call(owner, turn, **values)


def test_longest_accepted_values_fit(owner):
    turn = add_turn(
        owner, add_conversation(owner, "c" * 255, "s" * 64), "c" * 255,
        status="completed", idempotency_key="k" * 64,
        user_text="\U0001f600" * 4000, assistant_text="a" * 100_000,
    )
    add_tool_call(owner, turn, "c" * 255, tool="t" * 64)


# --- Conversations as they work today ---


def test_models_read_back_the_last_ten_exchanges_in_order(postgres, database):
    engine = create_engine(postgres.url(database, OWNER), poolclass=NullPool)

    with Session(engine) as session:
        conversation = Conversation(customer_id=ALICE, session_id="s")
        session.add(conversation)
        session.flush()
        for number in range(12):
            session.add(Turn(
                id=uuid.uuid4(), conversation_id=conversation.id, customer_id=ALICE,
                status="completed", lease_expires_at=conversation.created_at,
                finished_at=conversation.created_at,
                user_text=f"q{number}", assistant_text=f"a{number}",
            ))
            session.flush()
        failed = Turn(
            id=uuid.uuid4(), conversation_id=conversation.id, customer_id=ALICE,
            status="failed", lease_expires_at=conversation.created_at,
            finished_at=conversation.created_at, error_code="AI_SERVICE_TIMEOUT",
        )
        session.add(failed)
        session.flush()
        session.add_all([
            ToolCall(turn_id=failed.id, customer_id=ALICE, position=1, status="ok",
                     tool="get_my_transaction_details",
                     arguments={"transaction_id": "TXN1001"}),
            ToolCall(turn_id=failed.id, customer_id=ALICE, position=2,
                     status="invalid_arguments", tool="get_my_transaction_details",
                     arguments=None),
        ])
        session.commit()

    with Session(engine) as session:
        recent = session.scalars(
            select(Turn).where(Turn.status == "completed")
            .order_by(Turn.seq.desc()).limit(10)
        ).all()
        assert [(t.user_text, t.assistant_text) for t in reversed(recent)] == [
            (f"q{n}", f"a{n}") for n in range(2, 12)
        ]
        calls = session.scalars(select(ToolCall).order_by(ToolCall.position)).all()
        assert [c.arguments for c in calls] == [{"transaction_id": "TXN1001"}, None]
        assert session.scalar(
            select(ToolCall.position).where(ToolCall.arguments.is_(None))
        ) == 2  # SQL NULL, not a JSON null.
        assert all(c.created_at.tzinfo for c in calls)


def test_history_query_uses_its_index(owner):
    conversation = add_conversation(owner)
    owner.execute("SET enable_seqscan = off")
    plan = owner.execute(
        "EXPLAIN (FORMAT JSON) SELECT user_text FROM turns "
        "WHERE conversation_id = %s AND status = 'completed' "
        "ORDER BY seq DESC LIMIT 10",
        (conversation,),
    ).fetchone()[0]

    assert "turns_history" in json.dumps(plan)
    assert "Sort" not in json.dumps(plan)


def test_looking_up_a_key_uses_its_index(owner):
    owner.execute("SET enable_seqscan = off")
    plan = owner.execute(
        "EXPLAIN (FORMAT JSON) SELECT status FROM turns "
        "WHERE customer_id = 'c' AND idempotency_key = 'k' ORDER BY seq DESC LIMIT 1"
    ).fetchone()[0]

    assert "turns_idempotency_attempts" in json.dumps(plan)
    assert "Sort" not in json.dumps(plan)


# --- Customers are kept apart, even by a query that forgets to filter ---


@pytest.fixture
def two_customers(app):
    """The same session ID, one completed turn and one tool call each."""
    ids = {}
    for customer in (ALICE, BOB):
        with app.transaction():
            as_customer(app, customer)
            conversation = add_conversation(app, customer, "same")
            turn = add_turn(app, conversation, customer, status="completed",
                            user_text=f"secret of {customer}")
            add_tool_call(app, turn, customer)
            ids[customer] = (conversation, turn)
    return ids


TABLES = ["conversations", "turns", "tool_calls"]


@pytest.mark.parametrize("table", TABLES)
def test_unfiltered_query_returns_only_own_rows(app, two_customers, table):
    for customer in (ALICE, BOB):
        with app.transaction():
            as_customer(app, customer)
            rows = app.execute(f"SELECT customer_id FROM {table}").fetchall()
        assert rows == [(customer,)]


@pytest.mark.parametrize("table", TABLES)
def test_without_a_customer_nothing_is_visible(app, two_customers, table):
    # Never set on this connection, then left over from an earlier request.
    for _ in range(2):
        assert app.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        with app.transaction():
            as_customer(app, ALICE)
            assert app.execute(f"SELECT count(*) FROM {table}").fetchone() == (1,)


def test_another_customers_row_cannot_be_found_by_its_id(app, two_customers):
    _, turn = two_customers[ALICE]

    with app.transaction():
        as_customer(app, BOB)
        assert app.execute("SELECT * FROM turns WHERE id = %s", (turn,)).fetchall() == []
        assert app.execute(
            "UPDATE turns SET assistant_text = 'changed' WHERE id = %s", (turn,)
        ).rowcount == 0


@pytest.mark.parametrize("write", [
    lambda app, conversation, turn: add_conversation(app, ALICE, "new"),
    lambda app, conversation, turn: add_turn(app, conversation, ALICE),
    lambda app, conversation, turn: add_tool_call(app, turn, ALICE, position=2),
], ids=TABLES)
def test_rows_cannot_be_written_as_another_customer(app, two_customers, write):
    with pytest.raises(errors.InsufficientPrivilege, match="row-level security"):
        with app.transaction():
            as_customer(app, BOB)
            write(app, *two_customers[ALICE])


@pytest.mark.parametrize("statement", [
    "DELETE FROM conversations",
    "DELETE FROM turns",
    "DELETE FROM tool_calls",
    "UPDATE tool_calls SET status = 'ok'",
    "UPDATE turns SET customer_id = 'CUST002'",
    "UPDATE conversations SET customer_id = 'CUST002'",
    "UPDATE turns SET started_at = now()",
])
def test_api_role_cannot_delete_or_rewrite_records(app, two_customers, statement):
    with pytest.raises(errors.InsufficientPrivilege, match="permission denied"):
        with app.transaction():
            as_customer(app, ALICE)
            app.execute(statement)


def test_api_role_cannot_bypass_row_level_security(app):
    assert app.execute(
        "SELECT rolsuper, rolbypassrls, rolcreaterole, rolcreatedb "
        "FROM pg_roles WHERE rolname = current_user"
    ).fetchone() == (False, False, False, False)

    with pytest.raises(psycopg.Error):
        app.execute("SET row_security = off")
        app.execute("SELECT * FROM turns")

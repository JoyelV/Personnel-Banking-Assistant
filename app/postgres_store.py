"""Conversations in PostgreSQL. Implements app/conversation_store.py.

Several API processes can share one database: the lock on a conversation is a
row (a turn with status 'running'), and a unique index allows only one. The
lock has a lease, so a process that dies cannot hold it for ever.

The lease only decides how long others wait. What keeps the data right is that
every write to a turn requires it to be still 'running': a process whose turn
was taken over changes nothing. See docs/design/postgresql.md.

Transactions are short, and none is open while the model or a tool runs.
"""

import datetime
import logging
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from sqlalchemy import (
    URL,
    Connection,
    Engine,
    create_engine,
    exists,
    func,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from app.conversation_store import (
    HISTORY_WINDOW_MESSAGES,
    AlreadyAnsweredError,
    ConversationBusyError,
    IdempotencyKeyReusedError,
    Message,
    StoreUnavailableError,
    TurnEndedError,
    TurnLostError,
)
from app.idempotency import KEY_LIFETIME_SECONDS, IdempotencyKey
from app.models import Base, Conversation, ToolCall, Turn
from app.tools import ToolAuditRecord

logger = logging.getLogger(__name__)

# Renewed after every round of tool calls. One model request may take 30 s
# (app/llm.py), so a healthy turn never comes close.
LEASE_SECONDS = 90

# Deadlock and serialization failure: the transaction did nothing.
RETRY_SQLSTATES = {"40P01", "40001"}

CONNECT_ARGS = {
    "connect_timeout": 5,
    "application_name": "banking-assistant",
    # Give up on a server that has silently disappeared.
    "keepalives_idle": 10,
    "keepalives_interval": 5,
    "keepalives_count": 3,
    "tcp_user_timeout": 15_000,
    "options": (
        "-c statement_timeout=5000 -c lock_timeout=2000 "
        "-c idle_in_transaction_session_timeout=10000"
    ),
}


# Without exactly these, two processes could answer the same message. A name
# proves little: the first migration had another index called turns_idempotency.
# As PostgreSQL writes them; a difference stops the API from starting.
REQUIRED_INDEXES = {
    "turns_one_running": (
        "CREATE UNIQUE INDEX turns_one_running ON public.turns USING btree "
        "(conversation_id) WHERE (status = 'running'::text)"
    ),
    "turns_idempotency": (
        "CREATE UNIQUE INDEX turns_idempotency ON public.turns USING btree "
        "(customer_id, idempotency_key) WHERE ((idempotency_key IS NOT NULL) AND "
        "(status = ANY (ARRAY['running'::text, 'completed'::text])))"
    ),
}


class DatabaseNotReadyError(RuntimeError):
    """The API must not start with this database."""


def create_store_engine(url: URL, pool_size: int = 10) -> Engine:
    return create_engine(
        url,
        pool_size=pool_size,
        max_overflow=0,
        pool_timeout=5,
        # Error messages would otherwise contain customers' messages.
        hide_parameters=True,
        connect_args=CONNECT_ARGS,
    )


def check_database(engine: Engine) -> None:
    """Refuse a database where the lock or customer isolation would not work."""
    try:
        with engine.connect() as connection:
            for table in Base.metadata.sorted_tables:
                # Fails unless every column this version uses exists.
                connection.execute(select(table).limit(0))

                # False for a superuser, for the owner, and if it is turned off.
                if not connection.scalar(select(func.row_security_active(table.name))):
                    raise DatabaseNotReadyError(
                        f"Row-level security does not apply to {table.name}. "
                        "Connect as banking_app, not as the owner or a superuser."
                    )

            for index, definition in REQUIRED_INDEXES.items():
                found = connection.scalar(
                    text(
                        "SELECT pg_get_indexdef(indexrelid) FROM pg_index "
                        "WHERE indexrelid = to_regclass(:index) AND indisvalid"
                    ),
                    {"index": index},
                )
                if found != definition:
                    raise DatabaseNotReadyError(
                        f"The index {index} is missing, invalid or not the one "
                        "the migrations create."
                    )
    except SQLAlchemyError as exc:
        raise DatabaseNotReadyError(
            f"The database is unreachable or not migrated: {_name(exc)}. "
            "See docs/database.md."
        ) from None


class PostgresConversationStore:
    def __init__(
        self,
        engine: Engine,
        history_window: int = HISTORY_WINDOW_MESSAGES,
        lease_seconds: float = LEASE_SECONDS,
        key_lifetime_seconds: float = KEY_LIFETIME_SECONDS,
    ):
        if history_window <= 0:
            raise ValueError("history_window must be positive")

        self._engine = engine
        self._history_window = history_window
        self._lease = datetime.timedelta(seconds=lease_seconds)
        self._key_lifetime = datetime.timedelta(seconds=key_lifetime_seconds)

    def for_customer(self, customer_id: str) -> "PostgresCustomerConversations":
        if not customer_id:
            raise ValueError("customer_id is required")

        return PostgresCustomerConversations(self, customer_id)


class PostgresCustomerConversations:
    """The conversations of ONE customer.

    Every query filters by customer, and row-level security repeats it.
    """

    def __init__(self, store: PostgresConversationStore, customer_id: str):
        self._store = store
        self._customer_id = customer_id

    # --- Transactions ---

    def _run[Result](self, work: Callable[[Connection], Result]) -> Result:
        """Run work in one transaction, and once more if it may not have happened.

        If the connection is lost during the commit, nobody knows whether it
        was saved. So every work function must be safe to run twice.
        """
        try:
            try:
                return self._transaction(work)
            except DBAPIError as exc:
                if not (
                    exc.connection_invalidated
                    or getattr(exc.orig, "sqlstate", None) in RETRY_SQLSTATES
                ):
                    raise
                return self._transaction(work)
        except SQLAlchemyError as exc:
            # The name only: PostgreSQL's messages can quote stored text.
            raise StoreUnavailableError(_name(exc)) from None

    def _transaction[Result](self, work: Callable[[Connection], Result]) -> Result:
        with self._store._engine.begin() as connection:
            # For row-level security. True: it ends with the transaction, so a
            # pooled connection never carries it into the next request.
            connection.execute(
                select(func.set_config("app.customer_id", self._customer_id, True))
            )
            return work(connection)

    # --- Turns ---

    @contextmanager
    def turn(
        self,
        session_id: str,
        turn_id: str,
        idempotency: IdempotencyKey | None = None,
    ) -> Iterator["PostgresTurn"]:
        turn_uuid = uuid.UUID(turn_id)
        history = self._run(
            lambda c: self._begin(c, session_id, turn_uuid, idempotency)
        )
        turn = PostgresTurn(self, turn_uuid, history)

        try:
            yield turn
        except BaseException as exc:
            turn._leave(type(exc).__name__)
            raise
        else:
            turn._leave("NotCompleted")

    def _begin(
        self,
        connection: Connection,
        session_id: str,
        turn_id: uuid.UUID,
        idempotency: IdempotencyKey | None,
    ) -> list[Message]:
        if idempotency:
            # Until the commit. Requests with one key but different sessions
            # do not meet at the conversation's lock below.
            name = f"{self._customer_id} {idempotency.key}"
            connection.execute(
                select(func.pg_advisory_xact_lock(func.hashtextextended(name, 0)))
            )

        # Creates or locks the conversation. Every turn locks it first, so two
        # requests cannot get in each other's way below.
        conversation_id = connection.scalar(
            insert(Conversation)
            .values(customer_id=self._customer_id, session_id=session_id)
            .on_conflict_do_update(
                constraint="conversations_session_key",
                set_={"updated_at": func.clock_timestamp()},
            )
            .returning(Conversation.id)
        )
        running = (Turn.conversation_id == conversation_id, Turn.status == "running")

        connection.execute(
            update(Turn)
            .where(*running, Turn.lease_expires_at < func.clock_timestamp())
            .values(status="abandoned", finished_at=func.clock_timestamp())
        )

        # After the update above: it waits for a commit that is still under
        # way, even one whose client is gone, so its result is seen here.
        key_columns = self._claim_key(connection, idempotency) if idempotency else {}

        started = connection.scalar(
            insert(Turn)
            .values(
                id=turn_id,
                conversation_id=conversation_id,
                customer_id=self._customer_id,
                status="running",
                lease_expires_at=func.clock_timestamp() + self._store._lease,
                **key_columns,
            )
            .on_conflict_do_nothing()
            .returning(Turn.id)
        )

        # Already running with our own id: this is the second try, and the
        # first one was saved after all.
        if started is None and turn_id != connection.scalar(
            select(Turn.id).where(*running)
        ):
            raise ConversationBusyError

        return self._history(connection, conversation_id)

    def _claim_key(self, connection: Connection, idempotency: IdempotencyKey) -> dict:
        """Answer from an earlier turn, or return the new turn's key columns."""
        same_key = (
            Turn.customer_id == self._customer_id,
            Turn.idempotency_key == idempotency.key,
        )

        connection.execute(
            update(Turn)
            .where(*same_key, Turn.key_expires_at <= func.clock_timestamp())
            .values(idempotency_key=None, request_hash=None, key_expires_at=None)
        )

        earlier = connection.execute(
            select(Turn.request_hash, Turn.status, Turn.assistant_text)
            .where(*same_key)
            .order_by(Turn.seq.desc())
            .limit(1)
        ).one_or_none()

        if earlier and earlier.request_hash != idempotency.request_hash:
            raise IdempotencyKeyReusedError
        if earlier and earlier.status == "completed":
            raise AlreadyAnsweredError(earlier.assistant_text)

        # A running one makes the insert fail: turns_idempotency allows only one.
        return {
            "idempotency_key": idempotency.key,
            "request_hash": idempotency.request_hash,
            "key_expires_at": func.clock_timestamp() + self._store._key_lifetime,
        }

    def _history(self, connection: Connection, conversation_id: int) -> list[Message]:
        # Whole exchanges, so it always starts with a customer message.
        latest = connection.execute(
            select(Turn.user_text, Turn.assistant_text)
            .where(
                Turn.conversation_id == conversation_id,
                Turn.customer_id == self._customer_id,
                Turn.status == "completed",
            )
            .order_by(Turn.seq.desc())
            .limit(self._store._history_window // 2)
        ).all()

        return _messages(reversed(latest))

    # --- Reading ---

    def messages(self, session_id: str) -> list[Message]:
        query = (
            select(Turn.user_text, Turn.assistant_text)
            .join(Conversation, Conversation.id == Turn.conversation_id)
            .where(
                Conversation.customer_id == self._customer_id,
                Conversation.session_id == session_id,
                Turn.status == "completed",
            )
            .order_by(Turn.seq)
        )
        return _messages(self._run(lambda c: c.execute(query).all()))

    def tool_calls(self, session_id: str) -> list[ToolAuditRecord]:
        query = (
            select(ToolCall.turn_id, ToolCall.tool, ToolCall.arguments, ToolCall.status)
            .join(Turn, Turn.id == ToolCall.turn_id)
            .join(Conversation, Conversation.id == Turn.conversation_id)
            .where(
                Conversation.customer_id == self._customer_id,
                Conversation.session_id == session_id,
            )
            .order_by(Turn.seq, ToolCall.position)
        )
        return [
            ToolAuditRecord(row.turn_id.hex, row.tool, row.arguments, row.status)
            for row in self._run(lambda c: c.execute(query).all())
        ]

    def session_ids(self) -> set[str]:
        query = select(Conversation.session_id).where(
            Conversation.customer_id == self._customer_id,
            exists().where(
                Turn.conversation_id == Conversation.id, Turn.status == "completed"
            ),
        )
        return set(self._run(lambda c: c.scalars(query).all()))


class PostgresTurn:
    """One request's exclusive use of a conversation. Created by turn() only."""

    def __init__(
        self,
        conversations: PostgresCustomerConversations,
        turn_id: uuid.UUID,
        history: list[Message],
    ):
        self.history = history
        self._conversations = conversations
        self._id = turn_id
        self._recorded = 0
        self._ended = False

    def _ensure_running(self) -> None:
        if self._ended:
            raise TurnEndedError

    def _change(self, connection: Connection, **values) -> bool:
        """Change this turn. False if it is no longer running."""
        result = connection.execute(
            update(Turn)
            .where(
                Turn.id == self._id,
                Turn.customer_id == self._conversations._customer_id,
                Turn.status == "running",
            )
            .values(**values)
        )
        return result.rowcount == 1

    def record_tool_calls(self, records: list[ToolAuditRecord]) -> None:
        """Save the audit records and renew the lease."""
        self._ensure_running()
        rows = [
            {
                "turn_id": self._id,
                "customer_id": self._conversations._customer_id,
                "position": position,
                "tool": _storable(record.tool),
                "arguments": record.arguments,
                "status": record.status,
            }
            for position, record in enumerate(records, self._recorded + 1)
        ]

        def save(connection: Connection) -> bool:
            if rows:
                connection.execute(
                    insert(ToolCall)
                    .values(rows)
                    # Only the second try of the same records can conflict.
                    .on_conflict_do_nothing(constraint="tool_calls_position_key")
                )
            return self._change(
                connection,
                lease_expires_at=func.clock_timestamp()
                + self._conversations._store._lease,
            )

        still_ours = self._conversations._run(save)
        self._recorded += len(rows)

        # After the commit: the tools did run, so the audit is kept either way.
        if not still_ours:
            raise TurnLostError

    def complete(self, user_text: str, assistant_text: str) -> None:
        self._ensure_running()

        def save(connection: Connection) -> bool:
            return self._change(
                connection,
                status="completed",
                user_text=user_text,
                assistant_text=assistant_text,
                finished_at=func.clock_timestamp(),
            ) or (
                # Only this object completes this turn: it was the first try.
                connection.scalar(
                    select(Turn.status).where(
                        Turn.id == self._id,
                        Turn.customer_id == self._conversations._customer_id,
                    )
                )
                == "completed"
            )

        if not self._conversations._run(save):
            raise TurnLostError

        self._ended = True

    def _leave(self, reason: str) -> None:
        """Free the conversation, unless the turn was completed."""
        if self._ended:
            return

        self._ended = True

        try:
            self._conversations._run(
                lambda connection: self._change(
                    connection,
                    status="failed",
                    error_code=reason,
                    finished_at=func.clock_timestamp(),
                )
            )
        except StoreUnavailableError as exc:
            # Do not hide the original error. The lease frees the conversation.
            logger.warning(
                "Turn not released: error=%s request_id=%s", exc, self._id.hex
            )


def _messages(exchanges) -> list[Message]:
    return [
        message
        for question, answer in exchanges
        for message in (Message("user", question), Message("assistant", answer))
    ]


def _storable(name: str) -> str:
    """The model can invent a tool name with characters PostgreSQL refuses."""
    return name.encode("utf-8", "replace").decode("utf-8").replace("\0", "\ufffd")


def _name(exc: SQLAlchemyError) -> str:
    original = exc.orig if isinstance(exc, DBAPIError) else None
    return type(original or exc).__name__

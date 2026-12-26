"""Database tables for conversations, turns and the tool-call audit.

Used by app/postgres_store.py. The reasons are in docs/design/postgresql.md.

customer_id is repeated in every table on purpose. The two-column foreign keys
make it impossible to attach a row to another customer's conversation.
Privileges and row-level security are in the migration, not here.
"""

import datetime
import uuid

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKeyConstraint,
    Identity,
    Index,
    PrimaryKeyConstraint,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    type_annotation_map = {
        str: Text,
        int: BigInteger,
        datetime.datetime: DateTime(timezone=True),
    }


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        PrimaryKeyConstraint("id", name="conversations_pkey"),
        UniqueConstraint("customer_id", "session_id", name="conversations_session_key"),
        # Target of the two-column foreign key in turns.
        UniqueConstraint("id", "customer_id", name="conversations_owner_key"),
        CheckConstraint(
            "customer_id <> '' AND char_length(customer_id) <= 255",
            name="conversations_customer_id_check",
        ),
        CheckConstraint(
            "session_id ~ '^[A-Za-z0-9_-]{1,64}$'",
            name="conversations_session_id_check",
        ),
    )

    id: Mapped[int] = mapped_column(Identity(always=True))
    customer_id: Mapped[str]
    session_id: Mapped[str]
    created_at: Mapped[datetime.datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime.datetime] = mapped_column(server_default=func.now())


class Turn(Base):
    """One /chat request. Its id is the request_id that appears in the logs."""

    __tablename__ = "turns"
    __table_args__ = (
        PrimaryKeyConstraint("id", name="turns_pkey"),
        # Target of the two-column foreign key in tool_calls.
        UniqueConstraint("id", "customer_id", name="turns_owner_key"),
        ForeignKeyConstraint(
            ["conversation_id", "customer_id"],
            ["conversations.id", "conversations.customer_id"],
            name="turns_conversation_fkey",
        ),
        CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'abandoned')",
            name="turns_status_check",
        ),
        CheckConstraint(
            "idempotency_key ~ '^[A-Za-z0-9_-]{1,64}$'",
            name="turns_idempotency_key_check",
        ),
        CheckConstraint(
            "request_hash ~ '^[0-9a-f]{64}$'",
            name="turns_request_hash_check",
        ),
        CheckConstraint(
            "num_nulls(idempotency_key, request_hash, key_expires_at) IN (0, 3)",
            name="turns_idempotency_complete_check",
        ),
        # Both messages when completed, neither otherwise.
        CheckConstraint(
            "(status = 'completed') = (user_text IS NOT NULL)",
            name="turns_user_text_check",
        ),
        CheckConstraint(
            "(status = 'completed') = (assistant_text IS NOT NULL)",
            name="turns_assistant_text_check",
        ),
        CheckConstraint(
            "(status = 'running') = (finished_at IS NULL)",
            name="turns_finished_at_check",
        ),
        # At most one running turn per conversation.
        Index(
            "turns_one_running",
            "conversation_id",
            unique=True,
            postgresql_where=text("status = 'running'"),
        ),
        # One attempt at a time, and none after one succeeded.
        Index(
            "turns_idempotency",
            "customer_id",
            "idempotency_key",
            unique=True,
            postgresql_where=text(
                "idempotency_key IS NOT NULL AND status IN ('running', 'completed')"
            ),
        ),
        Index(
            "turns_idempotency_attempts",
            "customer_id",
            "idempotency_key",
            text("seq DESC"),
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
        Index(
            "turns_history",
            "conversation_id",
            text("seq DESC"),
            postgresql_where=text("status = 'completed'"),
        ),
    )

    id: Mapped[uuid.UUID]
    seq: Mapped[int] = mapped_column(Identity(always=True))
    conversation_id: Mapped[int]
    customer_id: Mapped[str]
    status: Mapped[str]
    lease_expires_at: Mapped[datetime.datetime]
    idempotency_key: Mapped[str | None]
    user_text: Mapped[str | None]
    assistant_text: Mapped[str | None]
    error_code: Mapped[str | None]
    started_at: Mapped[datetime.datetime] = mapped_column(
        server_default=func.clock_timestamp()
    )
    finished_at: Mapped[datetime.datetime | None]
    request_hash: Mapped[str | None]
    key_expires_at: Mapped[datetime.datetime | None]


class ToolCall(Base):
    """Audit record of one tool call. Results are never stored."""

    __tablename__ = "tool_calls"
    __table_args__ = (
        PrimaryKeyConstraint("id", name="tool_calls_pkey"),
        UniqueConstraint("turn_id", "position", name="tool_calls_position_key"),
        ForeignKeyConstraint(
            ["turn_id", "customer_id"],
            ["turns.id", "turns.customer_id"],
            name="tool_calls_turn_fkey",
        ),
        CheckConstraint("position >= 1", name="tool_calls_position_check"),
        CheckConstraint("char_length(tool) <= 64", name="tool_calls_tool_check"),
        Index("tool_calls_by_customer", "customer_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Identity(always=True))
    turn_id: Mapped[uuid.UUID]
    customer_id: Mapped[str]
    position: Mapped[int] = mapped_column(SmallInteger)
    tool: Mapped[str]
    # Validated arguments; SQL NULL when the call never passed validation.
    arguments: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    status: Mapped[str]
    created_at: Mapped[datetime.datetime] = mapped_column(
        server_default=func.clock_timestamp()
    )

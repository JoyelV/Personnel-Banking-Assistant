"""Conversations, turns and the tool-call audit.

Written as SQL so that what runs can be read directly. A test checks that the
result matches app/models.py exactly.

Needs the role banking_app, which the API will use. It is created with the
database, not here, because its password must not be in Git.
"""

from alembic import op
from sqlalchemy import text

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES = ("conversations", "turns", "tool_calls")


def upgrade() -> None:
    op.execute("""
        CREATE TABLE conversations (
          id          bigint GENERATED ALWAYS AS IDENTITY,
          customer_id text NOT NULL,
          session_id  text NOT NULL,
          created_at  timestamptz NOT NULL DEFAULT now(),
          updated_at  timestamptz NOT NULL DEFAULT now(),
          CONSTRAINT conversations_pkey PRIMARY KEY (id),
          CONSTRAINT conversations_session_key UNIQUE (customer_id, session_id),
          CONSTRAINT conversations_owner_key UNIQUE (id, customer_id),
          CONSTRAINT conversations_customer_id_check
            CHECK (customer_id <> '' AND char_length(customer_id) <= 255),
          CONSTRAINT conversations_session_id_check
            CHECK (session_id ~ '^[A-Za-z0-9_-]{1,64}$')
        )
    """)

    op.execute("""
        CREATE TABLE turns (
          id               uuid NOT NULL,
          seq              bigint GENERATED ALWAYS AS IDENTITY,
          conversation_id  bigint NOT NULL,
          customer_id      text NOT NULL,
          status           text NOT NULL,
          lease_expires_at timestamptz NOT NULL,
          idempotency_key  text,
          user_text        text,
          assistant_text   text,
          error_code       text,
          started_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
          finished_at      timestamptz,
          CONSTRAINT turns_pkey PRIMARY KEY (id),
          CONSTRAINT turns_owner_key UNIQUE (id, customer_id),
          CONSTRAINT turns_conversation_fkey
            FOREIGN KEY (conversation_id, customer_id)
            REFERENCES conversations (id, customer_id),
          CONSTRAINT turns_status_check
            CHECK (status IN ('running', 'completed', 'failed', 'abandoned')),
          CONSTRAINT turns_idempotency_key_check
            CHECK (idempotency_key ~ '^[A-Za-z0-9_-]{1,64}$'),
          CONSTRAINT turns_user_text_check
            CHECK ((status = 'completed') = (user_text IS NOT NULL)),
          CONSTRAINT turns_assistant_text_check
            CHECK ((status = 'completed') = (assistant_text IS NOT NULL)),
          CONSTRAINT turns_finished_at_check
            CHECK ((status = 'running') = (finished_at IS NULL))
        )
    """)
    op.execute("""
        CREATE UNIQUE INDEX turns_one_running
          ON turns (conversation_id) WHERE status = 'running'
    """)
    op.execute("""
        CREATE UNIQUE INDEX turns_idempotency
          ON turns (conversation_id, idempotency_key)
          WHERE idempotency_key IS NOT NULL AND status IN ('running', 'completed')
    """)
    op.execute("""
        CREATE INDEX turns_history
          ON turns (conversation_id, seq DESC) WHERE status = 'completed'
    """)

    op.execute("""
        CREATE TABLE tool_calls (
          id          bigint GENERATED ALWAYS AS IDENTITY,
          turn_id     uuid NOT NULL,
          customer_id text NOT NULL,
          position    smallint NOT NULL,
          tool        text NOT NULL,
          arguments   jsonb,
          status      text NOT NULL,
          created_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
          CONSTRAINT tool_calls_pkey PRIMARY KEY (id),
          CONSTRAINT tool_calls_position_key UNIQUE (turn_id, position),
          CONSTRAINT tool_calls_turn_fkey
            FOREIGN KEY (turn_id, customer_id) REFERENCES turns (id, customer_id),
          CONSTRAINT tool_calls_position_check CHECK (position >= 1),
          CONSTRAINT tool_calls_tool_check CHECK (char_length(tool) <= 64)
        )
    """)
    op.execute("""
        CREATE INDEX tool_calls_by_customer ON tool_calls (customer_id, created_at)
    """)

    # A query that forgets to filter by customer returns nothing, not everything.
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"""
            CREATE POLICY own_rows ON {table} TO banking_app
              USING (customer_id = current_setting('app.customer_id', true))
        """)

    # No DELETE, and an audit row can never be changed.
    op.execute("GRANT SELECT, INSERT ON conversations, turns, tool_calls TO banking_app")
    op.execute("GRANT UPDATE (updated_at) ON conversations TO banking_app")
    op.execute("""
        GRANT UPDATE (status, lease_expires_at, user_text, assistant_text,
                      error_code, finished_at)
          ON turns TO banking_app
    """)


def downgrade() -> None:
    """Remove the tables, but only while they are empty."""
    # Locked first, so no row can arrive between the check and the drop.
    op.execute("LOCK TABLE conversations, turns, tool_calls IN ACCESS EXCLUSIVE MODE")

    # Every turn and tool call belongs to a conversation.
    if op.get_bind().scalar(text("SELECT EXISTS (SELECT 1 FROM conversations)")):
        raise RuntimeError(
            "Refusing to downgrade: conversations are stored. "
            "Correct the schema with a new migration instead."
        )

    op.execute("DROP TABLE tool_calls, turns, conversations")

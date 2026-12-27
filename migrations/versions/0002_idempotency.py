"""Idempotency keys belong to a customer, remember their request, and expire.

The first migration prepared a key for each conversation, which no code used. A
key is now unique for each customer. It stays on the turn, in the same row as
the result: neither can be saved without the other.
"""

from alembic import op
from sqlalchemy import text

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE turns
          ADD COLUMN request_hash text,
          ADD COLUMN key_expires_at timestamptz,
          ADD CONSTRAINT turns_request_hash_check
            CHECK (request_hash ~ '^[0-9a-f]{64}$'),
          ADD CONSTRAINT turns_idempotency_complete_check
            CHECK (num_nulls(idempotency_key, request_hash, key_expires_at) IN (0, 3))
    """)

    op.execute("DROP INDEX turns_idempotency")
    op.execute("""
        CREATE UNIQUE INDEX turns_idempotency
          ON turns (customer_id, idempotency_key)
          WHERE idempotency_key IS NOT NULL AND status IN ('running', 'completed')
    """)
    # Failed attempts too: their key may not be used for something else.
    op.execute("""
        CREATE INDEX turns_idempotency_attempts
          ON turns (customer_id, idempotency_key, seq DESC)
          WHERE idempotency_key IS NOT NULL
    """)

    # To forget an expired key. The API still cannot change anything else.
    op.execute("""
        GRANT UPDATE (idempotency_key, request_hash, key_expires_at)
          ON turns TO banking_app
    """)


def downgrade() -> None:
    """Forget all keys, but only once no client can still rely on one."""
    # Locked first, so no key can arrive between the check and the change.
    op.execute("LOCK TABLE turns IN ACCESS EXCLUSIVE MODE")

    if op.get_bind().scalar(
        text("SELECT EXISTS (SELECT 1 FROM turns WHERE key_expires_at > now())")
    ):
        raise RuntimeError(
            "Refusing to downgrade: idempotency keys are still valid. "
            "Without them a retry would be answered twice."
        )

    op.execute("""
        REVOKE UPDATE (idempotency_key, request_hash, key_expires_at)
          ON turns FROM banking_app
    """)
    op.execute("DROP INDEX turns_idempotency_attempts, turns_idempotency")
    op.execute("UPDATE turns SET idempotency_key = NULL, request_hash = NULL, "
               "key_expires_at = NULL WHERE idempotency_key IS NOT NULL")
    # Also removes the two constraints that use them.
    op.execute("ALTER TABLE turns DROP COLUMN request_hash, DROP COLUMN key_expires_at")
    op.execute("""
        CREATE UNIQUE INDEX turns_idempotency
          ON turns (conversation_id, idempotency_key)
          WHERE idempotency_key IS NOT NULL AND status IN ('running', 'completed')
    """)

"""Runs the migrations. See docs/database.md."""

import os

from alembic import context
from sqlalchemy import NullPool, create_engine, text

from app.database import database_url
from app.models import Base


class UnsafeMigrationTarget(RuntimeError):
    """This does not look like our database, so nothing was changed."""


OTHER_TABLES = text("""
    SELECT n.nspname || '.' || c.relname
    FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f')
      AND n.nspname <> 'information_schema' AND n.nspname NOT LIKE 'pg\\_%'
""")


def check_target(connection) -> None:
    # A superuser would own the tables, and it can open every other database.
    if connection.scalar(
        text("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")
    ):
        raise UnsafeMigrationTarget("Migrations must not run as a superuser.")

    ours = {f"public.{name}" for name in [*Base.metadata.tables, "alembic_version"]}
    unknown = set(connection.scalars(OTHER_TABLES)) - ours

    if unknown:
        raise UnsafeMigrationTarget(
            f"The database has {len(unknown)} table(s) or view(s) that are not ours."
        )


if context.is_offline_mode():
    # The checks above need a connection.
    raise RuntimeError("Generating SQL with --sql is not supported.")

engine = create_engine(
    database_url("MIGRATION_DATABASE_URL", os.environ),
    poolclass=NullPool,
    connect_args={"connect_timeout": 5},
)

# One transaction for the checks and every migration: all of it, or nothing.
with engine.begin() as connection:
    check_target(connection)
    # Fail instead of queueing behind, and so blocking, a busy application.
    connection.execute(text("SET LOCAL lock_timeout = '5s'"))
    context.configure(connection=connection, target_metadata=Base.metadata)

    with context.begin_transaction():
        context.run_migrations()

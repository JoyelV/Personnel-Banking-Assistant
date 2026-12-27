"""Alembic against a real, empty PostgreSQL database."""

import textwrap
import uuid

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app.database import DatabaseConfigurationError
from app.models import Base
from tests.migrations import ROOT, alembic_config, migrate, use_database
from tests.postgres import ADMIN, OWNER

LATEST = ScriptDirectory.from_config(alembic_config()).get_current_head()
OUR_TABLES = {"conversations", "turns", "tool_calls"}


def tables(server, database):
    with server.connect(database, OWNER) as connection:
        return {
            name
            for (name,) in connection.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            )
        }


def revision(server, database):
    with server.connect(database, OWNER) as connection:
        return connection.execute("SELECT version_num FROM alembic_version").fetchall()


def add_conversation(server, database):
    with server.connect(database, OWNER) as connection:
        connection.execute(
            "INSERT INTO conversations (customer_id, session_id) VALUES ('CUST001', 's')"
        )


def test_new_database_starts_empty(postgres, empty_database):
    assert tables(postgres, empty_database) == set()


def test_upgrade_from_empty(postgres, empty_database, monkeypatch):
    migrate(postgres, empty_database, monkeypatch)

    assert tables(postgres, empty_database) == OUR_TABLES | {"alembic_version"}
    assert revision(postgres, empty_database) == [
        (ScriptDirectory.from_config(alembic_config()).get_current_head(),)
    ]


def test_upgrading_again_changes_nothing(postgres, database, monkeypatch):
    add_conversation(postgres, database)

    migrate(postgres, database, monkeypatch)

    with postgres.connect(database, OWNER) as connection:
        assert connection.execute("SELECT count(*) FROM conversations").fetchone() == (1,)


def test_there_is_one_line_of_migrations():
    assert len(ScriptDirectory.from_config(alembic_config()).get_heads()) == 1


# --- Models and migration agree ---


def test_alembic_finds_no_difference_from_the_models(postgres, database, monkeypatch):
    use_database(postgres, database, monkeypatch)

    command.check(alembic_config())


SCHEMA = {
    "columns": """
        SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod),
               a.attnotnull, a.attidentity, pg_get_expr(d.adbin, d.adrelid)
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE c.relkind = 'r' AND c.relnamespace = 'public'::regnamespace
          AND a.attnum > 0 AND NOT a.attisdropped AND c.relname <> 'alembic_version'
        ORDER BY 1, a.attnum""",
    "constraints": """
        SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid)
        FROM pg_constraint
        WHERE connamespace = 'public'::regnamespace
          AND conrelid::regclass::text <> 'alembic_version'
        ORDER BY 1, 2""",
    "indexes": """
        SELECT tablename, indexname, indexdef FROM pg_indexes
        WHERE schemaname = 'public' AND tablename <> 'alembic_version'
        ORDER BY 1, 2""",
}


@pytest.mark.parametrize("part", SCHEMA)
def test_migration_and_models_build_the_same_schema(
    postgres, database, empty_database, part
):
    # "alembic check" does not compare CHECK constraints or index conditions.
    engine = create_engine(postgres.url(empty_database, OWNER), poolclass=NullPool)
    Base.metadata.create_all(engine)

    found = []
    for name in (database, empty_database):
        with postgres.connect(name, OWNER) as connection:
            found.append(connection.execute(SCHEMA[part]).fetchall())

    assert found[0], "nothing was compared"
    assert found[0] == found[1]


# --- Downgrade ---


def test_downgrade_of_an_empty_database_and_back(postgres, database, monkeypatch):
    use_database(postgres, database, monkeypatch)

    command.downgrade(alembic_config(), "base")
    assert tables(postgres, database) == {"alembic_version"}
    assert revision(postgres, database) == []

    command.upgrade(alembic_config(), "head")
    assert OUR_TABLES <= tables(postgres, database)


def test_downgrade_refuses_to_destroy_conversations(postgres, database, monkeypatch):
    add_conversation(postgres, database)
    use_database(postgres, database, monkeypatch)

    with pytest.raises(RuntimeError, match="conversations are stored"):
        command.downgrade(alembic_config(), "base")

    assert revision(postgres, database) == [(LATEST,)]
    with postgres.connect(database, OWNER) as connection:
        assert connection.execute("SELECT count(*) FROM conversations").fetchone() == (1,)


# --- 0002: idempotency keys ---


def add_turn(connection, **values):
    values = {
        "id": uuid.uuid4(), "customer_id": "CUST001", "status": "completed",
        "lease_expires_at": "now", "finished_at": "now",
        "user_text": "q", "assistant_text": "a", **values,
    }
    connection.execute(
        f"INSERT INTO turns (conversation_id, {', '.join(values)}) "
        f"SELECT id, {', '.join(['%s'] * len(values))} FROM conversations",
        list(values.values()),
    )


def saved_turns(server, database):
    with server.connect(database, OWNER) as connection:
        return connection.execute(
            "SELECT user_text, assistant_text, idempotency_key FROM turns ORDER BY seq"
        ).fetchall()


def test_keys_are_added_to_a_database_in_use(postgres, empty_database, monkeypatch):
    migrate(postgres, empty_database, monkeypatch, "0001")
    add_conversation(postgres, empty_database)
    with postgres.connect(empty_database, OWNER) as connection:
        add_turn(connection)

    migrate(postgres, empty_database, monkeypatch, "0002")

    assert saved_turns(postgres, empty_database) == [("q", "a", None)]


def test_keys_can_be_removed_once_expired_without_losing_turns(
    postgres, database, monkeypatch
):
    add_conversation(postgres, database)
    key = {"idempotency_key": "k", "request_hash": "0" * 64}
    with postgres.connect(database, OWNER) as connection:
        add_turn(connection, **key, key_expires_at="tomorrow")
    use_database(postgres, database, monkeypatch)

    with pytest.raises(RuntimeError, match="keys are still valid"):
        command.downgrade(alembic_config(), "0001")
    assert saved_turns(postgres, database) == [("q", "a", "k")]

    with postgres.connect(database, OWNER) as connection:
        connection.execute("UPDATE turns SET key_expires_at = 'yesterday'")
    command.downgrade(alembic_config(), "0001")
    assert revision(postgres, database) == [("0001",)]
    command.upgrade(alembic_config(), "0002")

    assert saved_turns(postgres, database) == [("q", "a", None)]


@pytest.mark.parametrize("part", ["columns", "constraints", "indexes", "privileges"])
def test_downgrade_restores_the_first_schema_exactly(
    postgres, database, empty_database, monkeypatch, part
):
    migrate(postgres, empty_database, monkeypatch, "0001")
    use_database(postgres, database, monkeypatch)
    command.downgrade(alembic_config(), "0001")

    query = {**SCHEMA, "privileges": """
        SELECT table_name, column_name, privilege_type
        FROM information_schema.column_privileges
        WHERE grantee = 'banking_app' ORDER BY 1, 2, 3"""}[part]
    found = []
    for name in (database, empty_database):
        with postgres.connect(name, OWNER) as connection:
            found.append(connection.execute(query).fetchall())

    assert found[0], "nothing was compared"
    assert found[0] == found[1]


# --- Failures ---


@pytest.fixture
def broken_migration(tmp_folder):
    """The real migrations, followed by one that fails halfway."""
    (tmp_folder / "9999_broken.py").write_text(
        textwrap.dedent(f"""
            from alembic import op

            revision = "9999"
            down_revision = "{LATEST}"

            def upgrade():
                op.execute("CREATE TABLE half_done (id int)")
                op.execute("ALTER TABLE conversations ADD COLUMN half_done int")
                op.execute("SELECT 1 / 0")
        """),
        encoding="utf-8",
    )
    config = alembic_config()
    config.set_main_option("path_separator", "newline")
    config.set_main_option(
        "version_locations", f"{ROOT / 'migrations' / 'versions'}\n{tmp_folder}"
    )
    return config


def test_failed_migration_leaves_the_previous_version(
    postgres, database, broken_migration, monkeypatch
):
    add_conversation(postgres, database)
    use_database(postgres, database, monkeypatch)

    with pytest.raises(Exception, match="division by zero"):
        command.upgrade(broken_migration, "head")

    assert tables(postgres, database) == OUR_TABLES | {"alembic_version"}
    assert revision(postgres, database) == [(LATEST,)]
    with postgres.connect(database, OWNER) as connection:
        assert len(connection.execute("SELECT * FROM conversations").fetchone()) == 5


def test_failure_from_empty_leaves_an_empty_database(
    postgres, empty_database, broken_migration, monkeypatch
):
    use_database(postgres, empty_database, monkeypatch)

    with pytest.raises(Exception, match="division by zero"):
        command.upgrade(broken_migration, "head")

    assert tables(postgres, empty_database) == set()


def test_migration_gives_up_instead_of_waiting_behind_a_lock(
    postgres, database, monkeypatch
):
    use_database(postgres, database, monkeypatch)

    with postgres.connect(database, OWNER) as busy, busy.transaction():
        busy.execute("SELECT * FROM conversations")
        with pytest.raises(Exception, match="lock timeout"):
            command.downgrade(alembic_config(), "base")

    assert OUR_TABLES <= tables(postgres, database)


# --- Refusing the wrong target ---


def test_database_with_other_tables_is_refused(postgres, empty_database, monkeypatch):
    with postgres.connect(empty_database, OWNER) as connection:
        connection.execute("CREATE SCHEMA other")
        connection.execute("CREATE TABLE other.invoices (id int)")

    with pytest.raises(RuntimeError, match="1 table.* not ours") as caught:
        migrate(postgres, empty_database, monkeypatch)

    assert "invoices" not in str(caught.value)
    assert tables(postgres, empty_database) == set()


def test_superuser_is_refused(postgres, empty_database, monkeypatch):
    use_database(postgres, empty_database, monkeypatch, role=ADMIN)

    with pytest.raises(RuntimeError, match="superuser"):
        command.upgrade(alembic_config(), "head")

    assert tables(postgres, empty_database) == set()


@pytest.mark.parametrize(
    "url", [None, "postgresql://banking_owner@127.0.0.1/banking"]
)
def test_missing_or_incomplete_address_is_refused(monkeypatch, url):
    if url is None:
        monkeypatch.delenv("MIGRATION_DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("MIGRATION_DATABASE_URL", url)

    with pytest.raises(DatabaseConfigurationError, match="MIGRATION_DATABASE_URL"):
        command.upgrade(alembic_config(), "head")


def test_generating_sql_without_the_checks_is_refused():
    with pytest.raises(RuntimeError, match="--sql"):
        command.upgrade(alembic_config(), "head", sql=True)


def test_api_role_cannot_change_the_schema(postgres, database):
    with postgres.connect(database, "banking_app") as app:
        for statement in (
            "CREATE TABLE extra (id int)",
            "ALTER TABLE turns DISABLE ROW LEVEL SECURITY",
            "DROP TABLE tool_calls",
            "TRUNCATE turns",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                app.execute(statement)

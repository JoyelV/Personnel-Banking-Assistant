"""The tests must be unable to reach a PostgreSQL server they did not create.

No test here uses a real server's address in a connection attempt: if the
protection were broken, the test itself would do the damage. A listener that
counts connections stands in for the other server.
"""

import asyncio
import os
import socket
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import psycopg
import pytest
from alembic import command
from sqlalchemy import create_engine

from tests import postgres as disposable
from tests.migrations import ROOT, alembic_config
from tests.postgres import (
    ADMIN,
    OWNER,
    ConnectionRefusedByTests,
    WrongServerError,
    check_destination,
)

OURS = "host=127.0.0.1 port=55001 dbname=x user=y"


class Listener:
    def __init__(self):
        self.connections = 0
        self._socket = socket.create_server(("127.0.0.1", 0))
        self.port = self._socket.getsockname()[1]
        self._thread = threading.Thread(target=self._accept, daemon=True)
        self._thread.start()

    def _accept(self):
        while True:
            try:
                connection, _ = self._socket.accept()
            except OSError:
                return
            self.connections += 1
            connection.close()

    def close(self):
        # Our own connection arrives last, so all earlier ones were counted.
        with socket.create_connection(("127.0.0.1", self.port)) as last:
            last.recv(1)
        self._socket.close()
        self._thread.join(timeout=5)
        self.connections -= 1


@pytest.fixture
def other_server():
    """Stands in for a PostgreSQL server that is not ours."""
    listener = Listener()
    yield listener
    listener.close()
    assert listener.connections == 0, "a test reached another server"


# --- The decision itself (no connection is attempted) ---


def test_only_our_server_is_allowed():
    check_destination(OURS, 55001)


@pytest.mark.parametrize(
    "address, our_port",
    [
        (OURS, None),  # No server was created.
        (OURS, 55002),
        ("host=127.0.0.1 port=5432 dbname=x", 55001),
        ("host=127.0.0.1 port=5432 dbname=x", 5432),  # Never, even if "ours".
        ("host=127.0.0.1 dbname=x", 55001),
        ("port=55001 dbname=x", 55001),
        ("dbname=x", 55001),
        ("", 55001),
        ("host=localhost port=55001", 55001),
        ("host=db.example.test port=55001", 55001),
        ("host=192.0.2.1 port=55001", 55001),
        ("host=127.0.0.1,192.0.2.1 port=55001", 55001),
        ("host=127.0.0.1 hostaddr=192.0.2.1 port=55001", 55001),
        ("host=127.0.0.1 port=55001 service=other", 55001),
        ("postgresql://y@192.0.2.1:55001/x", 55001),
    ],
)
def test_every_other_destination_is_refused(address, our_port):
    with pytest.raises(ConnectionRefusedByTests):
        check_destination(address, our_port)


@pytest.mark.parametrize("name", ["PGHOSTADDR", "PGSERVICE"])
def test_redirecting_variable_is_refused(monkeypatch, name):
    monkeypatch.setenv(name, "192.0.2.1")

    with pytest.raises(ConnectionRefusedByTests):
        check_destination(OURS, 55001)


# --- Every way to connect goes through that decision ---


def with_psycopg(port):
    psycopg.connect(f"host=127.0.0.1 port={port} dbname=x user=y")


def with_connection_class(port):
    psycopg.Connection.connect(host="127.0.0.1", port=port, dbname="x", user="y")


def with_async_psycopg(port):
    async def connect():
        await psycopg.AsyncConnection.connect(f"host=127.0.0.1 port={port} dbname=x")

    # psycopg's async connections do not support Windows' default event loop.
    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(connect())


def with_sqlalchemy(port):
    create_engine(f"postgresql+psycopg://y@127.0.0.1:{port}/x").connect()


@pytest.mark.parametrize(
    "connect",
    [with_psycopg, with_connection_class, with_async_psycopg, with_sqlalchemy],
)
def test_no_driver_entry_point_reaches_another_server(postgres, other_server, connect):
    with pytest.raises(ConnectionRefusedByTests):
        connect(other_server.port)


def test_migrations_cannot_reach_another_server(postgres, other_server, monkeypatch):
    monkeypatch.setenv(
        "MIGRATION_DATABASE_URL",
        f"postgresql://banking_owner@127.0.0.1:{other_server.port}/banking",
    )

    with pytest.raises(ConnectionRefusedByTests):
        command.upgrade(alembic_config(), "head")


def test_environment_does_not_choose_the_server(postgres):
    source = Path(disposable.__file__).read_text(encoding="utf-8")

    assert os.environ["PGPORT"] == "1"  # Leads nowhere.
    assert "DATABASE_URL" not in source
    assert postgres.port != 5432


# --- The server itself ---


def test_server_listens_on_loopback_only(postgres):
    with postgres.admin() as admin:
        settings = dict(
            admin.execute(
                "SELECT name, setting FROM pg_settings WHERE name IN "
                "('listen_addresses', 'unix_socket_directories', 'port')"
            ).fetchall()
        )

    assert settings == {
        "listen_addresses": "127.0.0.1",
        "unix_socket_directories": "",
        "port": str(postgres.port),
    }


def test_password_is_required(postgres, empty_database):
    assert len(set(postgres.passwords.values())) == 3

    with pytest.raises(psycopg.OperationalError, match="password"):
        psycopg.connect(
            host="127.0.0.1", port=postgres.port, dbname=empty_database,
            user=ADMIN, password="wrong",
        )


@pytest.mark.parametrize("wrong", ["name", "data"])
def test_nothing_destructive_runs_without_the_identity_check(
    postgres, monkeypatch, wrong
):
    with postgres.admin() as admin:
        before = admin.execute("SELECT datname FROM pg_database").fetchall()

    with monkeypatch.context() as patch:
        # The server that answers now differs from the one we expect.
        patch.setattr(
            postgres, wrong,
            "pba_test_other" if wrong == "name" else postgres.folder,
        )
        with pytest.raises(WrongServerError):
            with postgres.database():
                pytest.fail("A database was created on an unverified server")

    with postgres.admin() as admin:
        assert admin.execute("SELECT datname FROM pg_database").fetchall() == before


# --- Cleanup ---


def database_exists(server, name):
    with server.admin() as admin:
        return admin.execute(
            "SELECT count(*) FROM pg_database WHERE datname = %s", (name,)
        ).fetchone()[0] == 1


def test_database_is_dropped_after_a_failed_test(postgres):
    with pytest.raises(ZeroDivisionError):
        with postgres.database() as name:
            # Left open on purpose: it must not block the drop.
            connection = postgres.connect(name, OWNER)
            assert database_exists(postgres, name)
            1 / 0

    assert not database_exists(postgres, name)
    connection.close()


CHILD = """
    import os
    import pytest
    from tests import postgres as disposable

    disposable.guard_connections(pytest.MonkeyPatch())
    with disposable.disposable_server(disposable.find_binaries()) as server:
        with server.database():
            print(server.folder, server.port, flush=True)
            {ending}
"""


def run_child(ending):
    """Another test run with its own server, which ends as told."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(CHILD).format(ending=ending)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert result.stdout, result.stderr
    folder, port = result.stdout.rsplit(maxsplit=1)
    return Path(folder), int(port), result


def is_listening(port):
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def test_server_is_removed_after_a_failure(postgres):
    folder, port, result = run_child("raise RuntimeError('test failed')")

    assert "test failed" in result.stderr
    assert not folder.exists()
    assert not is_listening(port)


def test_server_of_a_killed_run_is_removed_by_the_next(postgres):
    folder, port, _ = run_child("os._exit(1)")
    assert folder.exists() and is_listening(port)

    removed = disposable.remove_abandoned(postgres.binaries)

    assert folder in removed
    assert not folder.exists()
    assert not is_listening(port)
    # The running server was left alone.
    assert postgres.folder not in removed
    with postgres.admin():
        pass


def test_server_does_not_start_when_the_disk_is_nearly_full(postgres, monkeypatch):
    monkeypatch.setattr(disposable, "MINIMUM_FREE_BYTES", 2**62)

    with pytest.raises(RuntimeError, match="disk space"):
        with disposable.disposable_server(postgres.binaries):
            pytest.fail("The server started")

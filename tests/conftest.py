import ipaddress
import logging
import os
import socket
import tempfile
from contextlib import nullcontext
from pathlib import Path

import psycopg
import pytest

import app.conversation
from tests import postgres as disposable
from tests.suite_store import SuiteStore

# Before tests.fakes, which keeps a reference to the store.
if (TEST_STORE := os.environ.get("TEST_STORE", "memory")) == "postgres":
    app.conversation.store = SuiteStore()
elif TEST_STORE != "memory":
    raise RuntimeError("TEST_STORE must be 'memory' or 'postgres'")

from tests.fakes import (
    AUDIENCE,
    ISSUER,
    ISSUER_PUBLIC_PEM,
    TEST_API_KEY,
    FakeClient,
    auth_headers,
)

# This must run before app.main is imported. app.main refuses to start
# without a key, and load_dotenv() never overrides a variable that is
# already set, so the real key in .env is never loaded into the tests.
os.environ["GEMINI_API_KEY"] = TEST_API_KEY

# Same for the token settings: the app reads the public key once, at import.
os.environ["JWT_ISSUER"] = ISSUER
os.environ["JWT_AUDIENCE"] = AUDIENCE
with tempfile.TemporaryDirectory() as _key_dir:
    _public_key = Path(_key_dir) / "public.pem"
    _public_key.write_bytes(ISSUER_PUBLIC_PEM)
    os.environ["JWT_PUBLIC_KEY_PATH"] = str(_public_key)
    import app.auth  # noqa: E402, F401

from fastapi.testclient import TestClient  # noqa: E402

from app import conversation, llm, main  # noqa: E402
from app.postgres_store import (  # noqa: E402
    PostgresConversationStore,
    create_store_engine,
)
from tests.migrations import migrate  # noqa: E402


class NetworkBlockedError(RuntimeError):
    pass


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _ensure_loopback(address):
    # Non-tuple addresses are local (AF_UNIX) sockets.
    if not isinstance(address, tuple):
        return

    host = address[0]

    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass

    raise NetworkBlockedError(f"Test attempted a network connection to {host!r}")


def _guarded_connect(self, address):
    _ensure_loopback(address)
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    _ensure_loopback(address)
    return _real_connect_ex(self, address)


@pytest.fixture(autouse=True, scope="session")
def block_network():
    """Fail any test that opens a non-loopback connection.

    Loopback stays allowed because asyncio on Windows uses a local
    socketpair internally.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", _guarded_connect)
        mp.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
        disposable.guard_connections(mp)
        # Possibly loaded from .env. Tests never use a configured database.
        mp.delenv("DATABASE_URL", raising=False)
        mp.delenv("MIGRATION_DATABASE_URL", raising=False)
        yield


@pytest.fixture(autouse=True, scope="session")
def suite_store(block_network, request):
    """The store /chat uses in every test that does not choose another."""
    if TEST_STORE == "postgres":
        server = request.getfixturevalue("postgres")
        name = request.getfixturevalue("store_database")
        engine = create_store_engine(server.url(name, disposable.APP))
        conversation.store.store = PostgresConversationStore(engine)
        conversation.store.empty = request.getfixturevalue("empty_store_database")

    with pytest.MonkeyPatch.context() as mp:
        # Otherwise a started app would ask for DATABASE_URL.
        # tests/test_postgres_api.py tests the real function.
        mp.setattr(
            main, "open_conversation_store", lambda: nullcontext(conversation.store)
        )
        yield

    if TEST_STORE == "postgres":
        engine.dispose()


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    """Replace the real Gemini client for every test."""
    fake_client = FakeClient()
    monkeypatch.setattr(llm, "client", fake_client)
    return fake_client.models


@pytest.fixture(autouse=True)
def clean_sessions(suite_store):
    conversation.store.clear()
    main.app.state.conversation_store = conversation.store
    yield
    conversation.store.clear()


@pytest.fixture
def client():
    """Signed in as CUSTOMER_ID with a real token."""
    return TestClient(main.app, headers=auth_headers())


@pytest.fixture
def client_no_raise():
    """A client that returns 500 responses instead of re-raising app bugs."""
    return TestClient(
        main.app, headers=auth_headers(), raise_server_exceptions=False
    )


@pytest.fixture
def all_logs(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


# --- PostgreSQL ---


@pytest.fixture(scope="session")
def postgres(block_network):
    """The disposable server, shared by the whole run."""
    binaries = disposable.find_binaries()

    if binaries is None:
        message = "PostgreSQL 18 is not installed (see docs/testing.md)"
        # A skip in CI would look like success.
        pytest.fail(message) if os.environ.get("CI") else pytest.skip(message)

    with disposable.disposable_server(binaries) as server:
        yield server


@pytest.fixture
def empty_database(postgres):
    """The name of a new database without tables."""
    with postgres.database() as name:
        yield name


@pytest.fixture(scope="session")
def migrated_template(postgres):
    with postgres.database() as name, pytest.MonkeyPatch.context() as mp:
        migrate(postgres, name, mp)
        yield name


@pytest.fixture
def database(postgres, migrated_template):
    """The name of a new database with the latest schema and no rows."""
    with postgres.database(template=migrated_template) as name:
        yield name


@pytest.fixture(scope="session")
def store_database(postgres, migrated_template):
    """Shared by all store tests and emptied between them: much faster."""
    with postgres.database(template=migrated_template) as name:
        yield name


@pytest.fixture(scope="session")
def empty_store_database(postgres, store_database):
    """A function that deletes every conversation. The API's role cannot."""
    connection = None

    def empty():
        nonlocal connection
        for table in ("tool_calls", "turns", "conversations"):
            # Kept open, because this runs around every test. Some tests stop
            # the server, which closes it.
            if connection is None:
                connection = postgres.connect(store_database, disposable.OWNER)
            try:
                connection.execute(f"DELETE FROM {table}")
            except psycopg.OperationalError:
                connection = postgres.connect(store_database, disposable.OWNER)
                connection.execute(f"DELETE FROM {table}")

    yield empty

    if connection is not None:
        connection.close()


@pytest.fixture
def new_postgres_store(postgres, store_database, empty_store_database):
    """Creates stores on one empty database, each with its own connections."""
    empty_store_database()
    engines = []

    def create(pool_size=10, **options):
        url = postgres.url(store_database, disposable.APP)
        engines.append(create_store_engine(url, pool_size))
        return PostgresConversationStore(engines[-1], **options)

    yield create

    for engine in engines:
        engine.dispose()
    empty_store_database()


@pytest.fixture
def tmp_folder():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)

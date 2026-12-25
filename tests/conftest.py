import ipaddress
import logging
import os
import socket
import tempfile
from pathlib import Path

import pytest

from tests import postgres as disposable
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
        yield


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    """Replace the real Gemini client for every test."""
    fake_client = FakeClient()
    monkeypatch.setattr(llm, "client", fake_client)
    return fake_client.models


@pytest.fixture(autouse=True)
def clean_sessions():
    conversation.store.clear()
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


@pytest.fixture
def tmp_folder():
    with tempfile.TemporaryDirectory() as folder:
        yield Path(folder)

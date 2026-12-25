"""A disposable PostgreSQL server for tests.

The tests never choose a server; they create one. There is no setting for a host
or a port, and guard_connections() refuses every address except that server's.
"""

import contextlib
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psycopg
from psycopg import conninfo, generators, sql
from sqlalchemy import URL

from app.database import DRIVER

HOST = "127.0.0.1"
DEFAULT_PORT = 5432  # Where a real server would be: never used.
ADMIN = "pba_test_admin"
OWNER = "banking_owner"
APP = "banking_app"
MINIMUM_FREE_BYTES = int(2.3 * 1024**3)  # Leaves over 2 GB while running.

FOLDER_PREFIX = "pba-test-postgres-"
LOCK_NAME = "pba-test-postgres.lock"
WINDOWS = os.name == "nt"


class ConnectionRefusedByTests(RuntimeError):
    """A test tried to reach a server that this test run did not create."""


class WrongServerError(RuntimeError):
    """The server that answered is not the one this test run created."""


# --- Guard ---

_our_port: int | None = None


def check_destination(address: str, our_port: int | None) -> None:
    parameters = conninfo.conninfo_to_dict(address)

    if (
        our_port is None
        or our_port == DEFAULT_PORT
        or parameters.get("host") != HOST
        or parameters.get("hostaddr", HOST) != HOST
        or str(parameters.get("port")) != str(our_port)
        or "service" in parameters
        # Would silently add a different address to a complete one.
        or any(name in os.environ for name in ("PGHOSTADDR", "PGSERVICE"))
    ):
        raise ConnectionRefusedByTests(
            "Tests may only connect to the server they created"
        )


def guard_connections(monkeypatch) -> None:
    """Check every psycopg connection, sync or async, before it is attempted.

    psycopg connects through a C library, so blocking Python's sockets does not
    stop it. All its connections start in this one function.
    """
    for name in [name for name in os.environ if name.startswith("PG")]:
        monkeypatch.delenv(name)

    # If anything did bypass the guard, a missing port would lead nowhere.
    monkeypatch.setenv("PGHOST", HOST)
    monkeypatch.setenv("PGPORT", "1")

    connect_start = generators.connect_start

    def guarded(address: str):
        check_destination(address, _our_port)
        return connect_start(address)

    monkeypatch.setattr(generators, "connect_start", guarded)


# --- Finding PostgreSQL ---


def find_binaries() -> Path | None:
    """The folder with initdb and pg_ctl from PostgreSQL 18."""
    candidates = [
        Path(r"C:\Program Files\PostgreSQL\18\bin"),
        Path("/usr/lib/postgresql/18/bin"),
        Path("/opt/homebrew/opt/postgresql@18/bin"),
    ]
    on_path = shutil.which("initdb")
    if on_path:
        candidates.insert(0, Path(on_path).parent)

    for folder in candidates:
        if shutil.which("initdb", path=folder) and shutil.which("pg_ctl", path=folder):
            version = _run([folder / "initdb", "--version"]).stdout
            if re.search(r"\b18[.\s]", version):
                return folder

    return None


def _run(command: list, timeout: int = 90) -> subprocess.CompletedProcess:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    return subprocess.run(
        [str(part) for part in command],
        env=environment, stdin=subprocess.DEVNULL, capture_output=True,
        text=True, errors="replace", timeout=timeout,
    )


def _pg_ctl(binaries: Path, data: Path, *arguments: str) -> int:
    # No pipes: the server would inherit them, and reading would never end.
    environment = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    return subprocess.run(
        [str(binaries / "pg_ctl"), "-D", str(data), "-w", "-t", "60", *arguments],
        env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=90,
    ).returncode


# --- Folders ---


def _lock(file) -> bool:
    """Take a lock that the system releases if this process dies."""
    file.seek(0)
    try:
        if WINDOWS:
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _remove(binaries: Path, folder: Path) -> None:
    data = folder / "data"

    if (data / "postmaster.pid").exists():
        _pg_ctl(binaries, data, "-m", "immediate", "stop")

    # Windows can hold files for a moment after the server has stopped.
    for _ in range(50):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            return
        time.sleep(0.1)

    raise RuntimeError(f"Could not delete the test server's folder: {folder}")


def remove_abandoned(binaries: Path) -> list[Path]:
    """Remove servers left by test runs that were killed."""
    removed = []

    for folder in Path(tempfile.gettempdir()).glob(f"{FOLDER_PREFIX}*"):
        # Only folders with our marker, and only if no live run holds it.
        try:
            with open(folder / LOCK_NAME, "r+b") as marker:
                abandoned = _lock(marker)
        except OSError:
            continue

        if abandoned:
            _remove(binaries, folder)
            removed.append(folder)

    return removed


# --- The server ---


class DisposableServer:
    def __init__(self, binaries: Path, folder: Path):
        self.binaries = binaries
        self.folder = folder
        self.data = folder / "data"
        # Set in its configuration, and asked for again before every change.
        self.name = f"pba_test_{secrets.token_hex(8)}"
        self.passwords = {role: secrets.token_urlsafe(24) for role in (ADMIN, OWNER, APP)}
        self.port = 0

    def start(self) -> None:
        password_file = self.folder / "password"
        password_file.write_text(self.passwords[ADMIN], encoding="ascii")
        try:
            result = _run([
                self.binaries / "initdb", "-D", self.data, "-U", ADMIN,
                "--auth=scram-sha-256", f"--pwfile={password_file}",
                "--encoding=UTF8", "--locale=C", "--no-sync",
            ])
        finally:
            password_file.unlink()

        if result.returncode != 0:
            raise RuntimeError(f"initdb failed: {result.stderr}")

        with open(self.data / "postgresql.conf", "a", encoding="utf-8") as config:
            config.write(
                f"\nlisten_addresses = '{HOST}'\n"
                "unix_socket_directories = ''\n"
                f"cluster_name = '{self.name}'\n"
                "max_connections = 30\n"
                "shared_buffers = 16MB\n"
                "min_wal_size = 32MB\n"
                "max_wal_size = 128MB\n"
                "fsync = off\n"  # The data is thrown away.
            )

        # Another program can take a free port before the server does.
        for _ in range(5):
            self.port = _free_port()
            if _pg_ctl(self.binaries, self.data, "-o", f"-p {self.port}",
                       "-l", str(self.folder / "server.log"), "start") == 0:
                break
        else:
            log = (self.folder / "server.log").read_text(errors="replace")
            raise RuntimeError(f"The test server did not start: {log[-2000:]}")

        global _our_port
        _our_port = self.port

        with self.admin() as connection:
            for role in (OWNER, APP):
                connection.execute(
                    sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                        sql.Identifier(role), sql.Literal(self.passwords[role])
                    )
                )

    def stop(self) -> None:
        """For tests of a database that goes away. Follow with restart()."""
        if _pg_ctl(self.binaries, self.data, "-m", "immediate", "stop") != 0:
            raise RuntimeError("The test server did not stop")

    def restart(self) -> None:
        if _pg_ctl(self.binaries, self.data, "-o", f"-p {self.port}",
                   "-l", str(self.folder / "server.log"), "start") != 0:
            raise RuntimeError("The test server did not start again")
        with self.admin():
            pass

    def verify(self, connection: psycopg.Connection) -> None:
        """Make sure this is our server, whatever the address says."""
        data, name = connection.execute(
            "SELECT current_setting('data_directory'), current_setting('cluster_name')"
        ).fetchone()

        if name != self.name or not os.path.samefile(data, self.data):
            raise WrongServerError("This is not the server the tests created")

    @contextlib.contextmanager
    def admin(self):
        """A superuser connection, given out only after the identity check."""
        with psycopg.connect(
            host=HOST, port=self.port, dbname="postgres", user=ADMIN,
            password=self.passwords[ADMIN], connect_timeout=5, autocommit=True,
        ) as connection:
            self.verify(connection)
            yield connection

    def create_database(self, template: str = "template0") -> str:
        name = f"pba_test_{secrets.token_hex(8)}"
        with self.admin() as connection:
            connection.execute(
                sql.SQL("CREATE DATABASE {} OWNER {} TEMPLATE {}").format(
                    sql.Identifier(name), sql.Identifier(OWNER), sql.Identifier(template)
                )
            )
        return name

    @contextlib.contextmanager
    def database(self, template: str = "template0"):
        """A new database, dropped afterwards even if the test failed."""
        name = self.create_database(template)
        try:
            yield name
        finally:
            with self.admin() as connection:
                connection.execute(
                    sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
                )

    def url(self, database: str, role: str) -> URL:
        return URL.create(
            DRIVER, username=role, password=self.passwords[role],
            host=HOST, port=self.port, database=database,
        )

    def connect(self, database: str, role: str) -> psycopg.Connection:
        return psycopg.connect(
            host=HOST, port=self.port, dbname=database, user=role,
            password=self.passwords[role], connect_timeout=5, autocommit=True,
        )


def _free_port() -> int:
    while True:
        with socket.socket() as probe:
            probe.bind((HOST, 0))
            port = probe.getsockname()[1]
        if port != DEFAULT_PORT:
            return port


@contextlib.contextmanager
def disposable_server(binaries: Path):
    """Start a server in a new folder; stop and delete it whatever happens."""
    global _our_port

    for folder in remove_abandoned(binaries):
        print(f"Removed an abandoned test server: {folder}", file=sys.stderr)

    if shutil.disk_usage(tempfile.gettempdir()).free < MINIMUM_FREE_BYTES:
        raise RuntimeError("Not enough free disk space for a test server (2.3 GB)")

    folder = Path(tempfile.mkdtemp(prefix=FOLDER_PREFIX))
    marker = open(folder / LOCK_NAME, "w+b")
    try:
        marker.write(b"\0")
        marker.flush()
        if not _lock(marker):
            raise RuntimeError("Could not lock the test server's folder")
        server = DisposableServer(binaries, folder)
        server.start()
        yield server
    finally:
        _our_port = None
        marker.close()
        _remove(binaries, folder)

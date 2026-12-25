"""A temporary PostgreSQL server for local development. DEVELOPMENT ONLY.

    python scripts/dev_db.py

Creates a new server, applies the migrations, prints its DATABASE_URL and runs
until you press Ctrl+C. Then the server and every conversation are deleted. It
never uses a server that is already on this machine.

Needs PostgreSQL 18 installed (not running) and requirements-dev.txt.
"""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.migrations import migrate  # noqa: E402
from tests.postgres import APP, disposable_server, find_binaries  # noqa: E402


def main() -> None:
    binaries = find_binaries()
    if binaries is None:
        sys.exit("PostgreSQL 18 is not installed")

    with disposable_server(binaries) as server:
        name = server.create_database()

        with pytest.MonkeyPatch.context() as environment:
            migrate(server, name, environment)

        url = server.url(name, APP).set(drivername="postgresql")
        print("Put this line in .env, then start the API in another terminal:\n")
        print(f"DATABASE_URL={url.render_as_string(hide_password=False)}\n")
        print("Press Ctrl+C to stop and delete the server.", flush=True)

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Deleting the server...")


if __name__ == "__main__":
    main()

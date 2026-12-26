# Testing and CI

The tests need no Gemini key and no network. `tests/conftest.py` installs a dummy
key, fails any test that opens a connection outside this machine, and creates a
new JWT key pair for every run.

## Conversation stores

The API keeps conversations in PostgreSQL. Most tests use the in-memory store,
because it is faster and needs no server.

- `tests/test_store_contract.py` holds the rules every store must follow
  (`app/conversation_store.py`) and runs on both.
- `tests/test_postgres_store.py` and `tests/test_postgres_api.py` cover what only a
  real database can show: competing processes, crashes and lost connections.
  `tests/test_postgres_idempotency.py` does the same for retries with a key.
- `TEST_STORE=postgres` runs every other test on PostgreSQL too.

## PostgreSQL

The database tests use a real PostgreSQL 18 server that they create themselves in a
temporary folder and delete afterwards. PostgreSQL 18 must be installed, but does
not need to be running. Without it these tests are skipped, except in CI, where
they fail.

**The tests cannot use an existing server** (`tests/postgres.py`):

- No setting or environment variable chooses a server. `PG*` variables are removed.
- Every connection the driver starts is checked first. Only `127.0.0.1` with the
  port of the server just created is allowed, and never port 5432.
- Before creating or dropping anything, the server must prove its identity: its
  data folder and a random name must be the ones this run created.
- The server listens on `127.0.0.1` only. Passwords and database names are random.

The check covers the test process. It cannot stop code that deliberately calls the
C library directly or starts another program.

If a run is killed, the next one removes its server. The tests need 2.3 GB of free
disk space to start and use about 100 MB.

## Run the CI checks locally

Use Python 3.13 and run from the project root.

Linux or macOS:

```
python3.13 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, on any system, the same commands CI runs:

```
python scripts/check_secrets.py
python -m pip install --only-binary :all: -r requirements-dev.txt
python -m pip check
python -m pytest -ra --tb=short --show-capture=no
```

CI then runs `python -m pytest --ignore-glob='*test_postgres*'` once more with
`TEST_STORE=postgres`.

Leave out `--show-capture=no` to see the logs of a failed test.

`check_secrets.py` checks commits, not uncommitted files, so run it after
committing and before pushing.

## What CI does

`.github/workflows/ci.yml` runs on every pull request, on every push to `main`,
and on demand. It uses Ubuntu 24.04, Python 3.13 and a clean install of the
pinned dependencies, and installs PostgreSQL 18 from the PostgreSQL project.

- **Results:** the run's summary page shows the counts and names each failed
  test. The full JUnit report is attached for 14 days.
- **Secrets:** the workflow uses no repository secrets and has a read-only token.
  `check_secrets.py` fails the run if a key, a token or a private file such as
  `.env` appears anywhere in the history. It prints the location, never the
  value. It knows common formats only, so also turn on GitHub's secret scanning
  and push protection in the repository settings.
- **Hanging tests:** pytest prints every thread's stack after 60 seconds, and
  the job stops after 15 minutes.

CI does not call Gemini, lint, check types or deploy.

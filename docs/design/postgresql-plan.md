# Implementation plan: PostgreSQL persistence

Status: **approved; branches 1 to 4 are implemented.** It carries out
[postgresql.md](postgresql.md) and changes it where the two differ.

## Ground rules

- The project never connects to a PostgreSQL server that is already on the
  machine. Tests and local development use their own disposable server.
- Migrations run only on such a server until a deployment is approved.
- One branch at a time, each reviewed before the next. Nothing is pushed.

## Changes to the design

**1. Reaching the wrong server must be impossible, not just unlikely.** Checks
made for this plan showed two gaps:

| Finding | Consequence |
|---|---|
| The test suite's network block replaces Python's socket functions, but `psycopg` connects through a C library and is not blocked | The block does not protect any database |
| A connection string without a port silently uses 5432, and `PG*` environment variables fill in other missing parts | A small mistake reaches whatever server runs locally |

So the rules become:

| Where | Rule |
|---|---|
| All code | Host, port, database and user must all be given; otherwise it refuses to connect. `PG*` variables that redirect a connection are refused |
| Tests | There is no setting for a server address. They can use only the server they started |
| Tests and local development | Before any change, the server's `data_directory` must be the folder just created. Port 5432 is refused |
| Migrations | Refused if the database holds tables that are not ours |
| Role setup | The scripts create roles only on a disposable server. For a real one it is a documented manual step |

**2. CI uses the same disposable server as local tests**, not a service container.
The failure tests must stop and restart the server, and one method is easier to
trust than two. CI installs PostgreSQL 18 from the PostgreSQL project's Ubuntu
packages.

**3. Four branches instead of three.** Changing the store's interface is separated
from adding PostgreSQL, so each review answers one question.

## Branch 1: `feat/postgres-schema`

*Is the schema right, and can the tests reach only their own server?*

- Add `psycopg` (binary, pool) and `alembic`. They resolve with the current pins
  without changing any existing version; they bring in `sqlalchemy`, `mako`,
  `markupsafe` and, on some systems, `tzdata`.
- `app/database.py`: read and check the connection settings.
- `migrations/`: the first migration, with the SQL from the design.
- `tests/postgres.py`: start, check, stop and delete the disposable server.
- `scripts/dev_db.py`: the same server for local development, in an ignored folder.
- CI: install PostgreSQL 18; fail if these tests would be skipped.

**Done when:** empty to latest works; downgrade is refused when rows exist; every
constraint, grant and row-security rule has a test; every rule in change 1 has a
test that tries to break it. `/chat` does not change.

**What changed while building it:**

- Tables are also described as SQLAlchemy models, and a test compares them with the
  migration. SQLAlchemy brings its own connection pool, so `psycopg`'s is not added.
- `scripts/dev_db.py` moves to branch 3: until then nothing would use it.
- The columns and indexes for the lock and for idempotency exist, as designed, but
  no code uses them.

## Branch 2: `refactor/conversation-turns`

*Does the new store interface keep today's behaviour?*

Still in memory. Beginning a turn returns an object that holds the history and
offers three actions: record a round of tool calls, complete, and fail.

- `app/conversation.py`: the new interface.
- `app/orchestrator.py`: report each round of tool calls when it finishes,
  instead of all of them at the end.
- `app/main.py`: get the store as a dependency instead of importing a global.

**Done when:** all API responses are unchanged. Tests that call the store directly
(mostly `test_conversation.py`) are adapted, and the review lists each one. None is
removed or weakened.

**What changed while building it:**

- The interface is in its own file, `app/conversation_store.py`. The in-memory
  store keeps its names and methods, so no existing test had to change.
- Beginning a turn is a `with` block. Leaving it without `complete()` is the fail
  action, so a turn cannot be left open by mistake.
- The contract tests exist already (`tests/test_store_contract.py`), for the
  in-memory store only.
- The agent loop is unchanged. Reporting each round of tool calls when it finishes
  moves to branch 3, where it protects something: in memory, a crash loses the
  audit either way.

## Branch 3: `feat/postgres-store`

*Is it safe with several workers and after a crash?*

- `app/postgres_store.py`: transactions T1 to T4, the lease and its renewal.
- `app/main.py`: open the pool at startup. Refuse to start without database
  settings, with an old schema, or with a role that bypasses row-level security.
- New error `503 STORAGE_UNAVAILABLE`; refuse model replies and tool names that
  PostgreSQL cannot store.
- `app/orchestrator.py`: report each round of tool calls when it finishes, instead
  of all of them at the end.
- Run the contract tests against both stores. Existing tests keep the
  in-memory store; the API uses only PostgreSQL.

**Done when**, on a real server:

- of several processes competing for a conversation, exactly one wins;
- after a worker is killed, the conversation is usable again when the lease ends;
- a late worker never overwrites a newer turn, and tool audits survive a crash;
- stopping the database before, during and after a turn never returns an unsaved
  reply;
- two real API processes with a fake model hold one conversation correctly;
- removing the lock index, the `status` check or row-level security makes at least
  one test fail.

**What changed while building it:**

- At startup the API checks the schema itself (columns, row-level security, the lock
  index) instead of Alembic's version number, which its role cannot read. This also
  notices a schema that was changed by hand, and needs no new migration.
- A failed turn stores the name of the error's class as its `error_code`.
- A connection lost during any commit, not only the last one, is retried once. Every
  transaction is written so that running it twice is harmless.
- `TEST_STORE=postgres` also runs the existing API tests on PostgreSQL.

## Branch 4: `feat/idempotency-key`

*Can a client retry without asking twice?*

The optional header, the replay of a saved reply, `422 IDEMPOTENCY_KEY_REUSED`, and
the API documentation.

**Done when:** every row of the design's idempotency table has a test, including
simultaneous first requests and a retry after the reply was lost.

**What changed while building it** ([idempotency.md](../idempotency.md) is the result):

- A key belongs to the customer, not to one conversation. Using it in another
  conversation is a reuse, not a new request.
- A reused key is a `409`, not a `422`, and a hash of the whole request is stored. The
  design compared only the message, and only with completed turns.
- Keys expire after 24 hours instead of living as long as the turn.
- This needs a second migration, `0002`.

## For every branch

1. Run the full suite before the first change, and again at the end on Windows and
   Linux from a clean install.
2. Break the new protection on purpose and confirm a test fails.
3. Run `scripts/check_secrets.py`.
4. Confirm no disposable server or folder is left behind.

A branch that fails review is fixed or abandoned without affecting the ones below
it. Until branch 3 is merged, the running application has no database at all.

## Risks

| Risk | Answer |
|---|---|
| Little free disk space | One server at a time, about 40 MB plus at most about 128 MB of WAL. Tests stop early if less than 2 GB is free |
| Slow tests | One server per run (about 7 s to create on Windows) with a clean database per test group |
| A crashed test run leaves a server behind | The next run reports it and removes only folders carrying its own marker file |
| Alembic, Linux and commit failures are untried | Covered by branches 1 and 3 before anything depends on them |

## Not included

Retention and erasure, backups of a real deployment, deployment itself, rate
limiting and monitoring.

# Database

The API keeps conversations, turns and the tool-call audit in PostgreSQL. The reasons
for the design are in [design/postgresql.md](design/postgresql.md).

| File | Contents |
|---|---|
| `app/models.py` | The tables, as SQLAlchemy models |
| `migrations/versions/` | What is actually run, as SQL. A test checks that it matches the models |
| `app/database.py` | Reads and checks a database address |
| `app/postgres_store.py` | Begins, records, completes and fails turns |

## Tables

`conversations` has many `turns` (one per `/chat` request), and a turn has many
`tool_calls` (the audit). Every row carries its `customer_id`:

- Two-column foreign keys refuse a turn or audit row that belongs to a different
  customer than its parent.
- Row-level security shows the API's role only the rows of the customer named in
  `app.customer_id`. If none is set, it sees nothing.

| Role | Used by | May |
|---|---|---|
| `banking_owner` | Migrations | Own and change the tables |
| `banking_app` | The API | Read, insert, and update a few columns; delete nothing |

## Running the API

```
DATABASE_URL=postgresql://banking_app:<password>@<host>:<port>/<database>
```

For local development, `python scripts/dev_db.py` starts a temporary server and
prints this line. For a server on another machine, add `?sslmode=verify-full` and
`&sslrootcert=<file>`: without them the connection may not be encrypted.

The API refuses to start if the address is incomplete, the database is unreachable
or not migrated, row-level security does not apply to its role, or an index that
protects a conversation or an idempotency key is missing or differs from the one the
migrations create. It never falls back to memory.

Several API processes can share one database. Each uses at most 10 connections, and
none while the model is working.

| What happens | Result |
|---|---|
| Two requests for one conversation, on any processes | One runs, the other gets `409 CONVERSATION_BUSY` |
| A process dies during a turn | `409` for at most 90 seconds after its last sign of life; then the next request takes over. Tool calls it had recorded stay in the audit |
| A turn is taken over but its process was only slow | Its answer is discarded: `503 AI_SERVICE_TIMEOUT` |
| The database is unavailable | `503 STORAGE_UNAVAILABLE`. A reply that could not be saved is not returned |

If the connection is lost while a reply is being saved, and the one retry fails too,
the client gets a `503` although the reply may have been saved. Asking again adds a
second turn, unless the client sends an `Idempotency-Key`
([idempotency.md](idempotency.md)).

## Running migrations

```
MIGRATION_DATABASE_URL=postgresql://banking_owner:<password>@<host>:<port>/<database>
python -m alembic upgrade head
```

Migrations are never run by the API. They stop before changing anything if:

- the address lacks its host, port, user or database (a missing port would
  otherwise silently mean 5432), or something could redirect it, such as
  `PGHOSTADDR` or a `?host=` option;
- the user is a superuser;
- the database holds tables that are not ours.

All pending migrations run in one transaction: if one fails, none is applied.

Both roles and the database must exist first. An administrator creates them once
for each server, with passwords that never go into Git:

```sql
CREATE ROLE banking_owner LOGIN PASSWORD '...';
CREATE ROLE banking_app LOGIN PASSWORD '...';
CREATE DATABASE banking OWNER banking_owner;
```

**Before updating the API to a version with a new migration,** run the migration.
The previous version keeps working with the tables of `0002`, so a release can be
rolled back without a downgrade. But that version ignores `Idempotency-Key`: while
both versions run, or after a rollback, a retry can add a second turn. Follow the order
in [idempotency.md](idempotency.md#releases-and-rollbacks).

**Downgrading** `0002` forgets all idempotency keys, so it refuses while any is still
valid. Downgrading `0001` drops the tables, so it refuses while any conversation is
stored. After real use, correct mistakes with a new migration.

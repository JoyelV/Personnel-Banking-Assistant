# Database

The schema and its migrations exist, but **`/chat` does not use them yet**: it still
keeps conversations in memory. The reasons for the design are in
[design/postgresql.md](design/postgresql.md).

| File | Contents |
|---|---|
| `app/models.py` | The tables, as SQLAlchemy models |
| `migrations/versions/` | What is actually run, as SQL. A test checks that it matches the models |
| `app/database.py` | Reads and checks a database address |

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
| `banking_app` | The API, later | Read, insert, and update a few columns; delete nothing |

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

**Downgrading** the first migration drops the tables, so it refuses while any
conversation is stored. After real use, correct mistakes with a new migration.

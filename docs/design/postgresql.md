# Design: PostgreSQL persistence

Status: **proposed, not implemented.** The SQL below was tried on a disposable
PostgreSQL 18 server (see [Evidence](#evidence)). No application code uses it yet.

## 1. Where state lives today, and why change it

There is no database. `app/conversation.py` keeps three things in one process's
memory, each keyed by `(customer_id, session_id)`:

| State | Problem |
|---|---|
| Messages | Lost on every restart, and never trimmed |
| Tool-call audit | Lost on every restart, and lost if the process dies during a turn |
| Busy set | Known to one process only: with two workers, two requests can run in the same conversation at once |

So the service is limited to one worker, and its audit trail does not survive.
Account balances and transactions are not part of this change. They belong to the
bank and stay behind `BankingService`.

**Why PostgreSQL:** one system covers all three problems. Transactions save the
two messages together, a unique index is a lock every worker shares, foreign keys
and row-level security add a second barrier between customers, and the audit
trail is ordinary SQL.

| Alternative | Why not |
|---|---|
| SQLite | One writer at a time, and one machine |
| Redis for the lock, plus a database | A second service, and two systems that can disagree about who holds a conversation |
| Document store | The rules here are uniqueness, ownership and atomic changes, which are relational |

## 2. Tables

```
conversations 1 ── * turns 1 ── * tool_calls
```

A **turn** is one `/chat` request: its lock, its result and its idempotency
record in one row. Its `id` is the existing `request_id`, so a log line leads
directly to its row.

```sql
CREATE TABLE conversations (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  customer_id text NOT NULL CHECK (customer_id <> '' AND char_length(customer_id) <= 255),
  session_id  text NOT NULL CHECK (session_id ~ '^[A-Za-z0-9_-]{1,64}$'),
  created_at  timestamptz NOT NULL DEFAULT now(),
  updated_at  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (customer_id, session_id),
  UNIQUE (id, customer_id)              -- target of the foreign key below
);

CREATE TABLE turns (
  id               uuid PRIMARY KEY,
  seq              bigint GENERATED ALWAYS AS IDENTITY,
  conversation_id  bigint NOT NULL,
  customer_id      text NOT NULL,
  status           text NOT NULL
                   CHECK (status IN ('running', 'completed', 'failed', 'abandoned')),
  lease_expires_at timestamptz NOT NULL,
  idempotency_key  text CHECK (idempotency_key ~ '^[A-Za-z0-9_-]{1,64}$'),
  user_text        text,
  assistant_text   text,
  error_code       text,
  started_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
  finished_at      timestamptz,
  UNIQUE (id, customer_id),
  FOREIGN KEY (conversation_id, customer_id)
    REFERENCES conversations (id, customer_id),
  -- Both messages when completed, neither otherwise.
  CHECK ((status = 'completed') = (user_text IS NOT NULL)),
  CHECK ((status = 'completed') = (assistant_text IS NOT NULL)),
  CHECK ((status = 'running') = (finished_at IS NULL))
);

-- The busy lock: at most one running turn per conversation.
CREATE UNIQUE INDEX turns_one_running
  ON turns (conversation_id) WHERE status = 'running';

-- A failed or abandoned turn frees its key, so the client can retry with it.
CREATE UNIQUE INDEX turns_idempotency
  ON turns (conversation_id, idempotency_key)
  WHERE idempotency_key IS NOT NULL AND status IN ('running', 'completed');

CREATE INDEX turns_history
  ON turns (conversation_id, seq DESC) WHERE status = 'completed';

CREATE TABLE tool_calls (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  turn_id     uuid NOT NULL,
  customer_id text NOT NULL,
  position    smallint NOT NULL CHECK (position >= 1),
  tool        text NOT NULL CHECK (char_length(tool) <= 64),
  arguments   jsonb,                    -- validated arguments only, never results
  status      text NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT clock_timestamp(),
  UNIQUE (turn_id, position),
  FOREIGN KEY (turn_id, customer_id) REFERENCES turns (id, customer_id)
);

CREATE INDEX tool_calls_by_customer ON tool_calls (customer_id, created_at);
```

`customer_id` is repeated in every table on purpose. The two-column foreign keys
make it impossible to attach a turn or an audit row to another customer's data.

### Keeping customers apart

1. The code keeps today's shape: `store.for_customer(customer_id)` is the only
   way in, and every query filters by customer.
2. Row-level security repeats that rule in the database, so a query that forgets
   the filter returns nothing instead of everything.

```sql
ALTER TABLE conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE turns         ENABLE ROW LEVEL SECURITY;
ALTER TABLE tool_calls    ENABLE ROW LEVEL SECURITY;

CREATE POLICY own_rows ON conversations TO banking_app
  USING (customer_id = current_setting('app.customer_id', true));
CREATE POLICY own_rows ON turns TO banking_app
  USING (customer_id = current_setting('app.customer_id', true));
CREATE POLICY own_rows ON tool_calls TO banking_app
  USING (customer_id = current_setting('app.customer_id', true));

GRANT SELECT, INSERT ON conversations, turns, tool_calls TO banking_app;
GRANT UPDATE (updated_at) ON conversations TO banking_app;
GRANT UPDATE (status, lease_expires_at, user_text, assistant_text, error_code,
              finished_at) ON turns TO banking_app;
```

Each transaction starts with `set_config('app.customer_id', <id>, true)`. The
`true` ends the setting with the transaction, so a pooled connection never
carries one customer into the next request.

| Role | Used by | May |
|---|---|---|
| `banking_owner` | Migrations only | Own and change tables |
| `banking_app` | The API | Read and insert; update only the columns above; delete nothing |

The API refuses to start if its role is a superuser, has `BYPASSRLS`, or owns the
tables, because row-level security would then not apply.

**Limit:** this protects against a mistake in a query, not against someone who can
run any SQL as `banking_app`; they could set the customer themselves. Queries
therefore always use parameters.

## 3. Transactions

All of them are short and use `READ COMMITTED`. **No transaction or connection is
held while the model or a tool runs.**

| | Transaction | Contents |
|---|---|---|
| T1 | Begin | Create or lock the conversation; abandon an expired turn; check the idempotency key; insert the running turn; read the history |
| T2 | After each round of tool calls | Insert the audit rows; renew the lease |
| T3 | Complete | Save both messages and mark the turn completed |
| T4 | Fail | Mark the turn failed with an error code; no message text |

T1 in full:

```sql
INSERT INTO conversations (customer_id, session_id) VALUES (:customer, :session)
  ON CONFLICT (customer_id, session_id) DO UPDATE SET updated_at = clock_timestamp()
  RETURNING id;                         -- also locks the row until commit

UPDATE turns SET status = 'abandoned', finished_at = clock_timestamp()
 WHERE conversation_id = :conversation AND status = 'running'
   AND lease_expires_at < clock_timestamp();

SELECT status, user_text, assistant_text FROM turns   -- only if a key was sent
 WHERE conversation_id = :conversation AND idempotency_key = :key
   AND status IN ('running', 'completed');

INSERT INTO turns (id, conversation_id, customer_id, status, lease_expires_at,
                   idempotency_key)
VALUES (:turn, :conversation, :customer, 'running',
        clock_timestamp() + make_interval(secs => :lease), :key)
ON CONFLICT DO NOTHING RETURNING id;    -- no row returned: 409 busy
```

T3 is one statement, and its `WHERE` is what makes the design safe:

```sql
UPDATE turns SET status = 'completed', user_text = :question,
       assistant_text = :answer, finished_at = clock_timestamp()
 WHERE id = :turn AND status = 'running';   -- 0 rows: this worker lost the turn
```

Rules:

- **A reply is returned only after T3 commits.** If saving fails, the client gets
  a 503, never an answer the history does not contain.
- **Tool calls are recorded as they happen**, not at the end as today, so a crash
  no longer loses them. They are recorded even if the lease was lost, because the
  tool did run. A crash between running a tool and T2 can still lose that round.
  That is acceptable only because every tool is read-only: a tool that changes
  data must first write its intention.
- **Lock order is conversation, then turn.** T2, T3 and T4 never touch
  `conversations`. Updating it in T3 looks harmless, but it deadlocks with T1.
- **Text PostgreSQL cannot store** (a NUL character or half a surrogate pair) is
  already refused in customer messages. The same check is needed for the model's
  reply (as an invalid provider response) and for tool names the model invents.

## 4. The busy lock across workers

The lock is the running row itself, protected by `turns_one_running`. A second
request, from any worker, cannot insert its row and gets `409 CONVERSATION_BUSY`
immediately, as today.

**Expiry.** A worker that dies cannot release anything, so each lock has a lease:

- The lease is **90 seconds**, renewed before each further model request (T2).
- One turn may make 4 model requests (3 tool rounds plus the answer) with a
  30-second timeout each. Without renewal, a slow but healthy turn would outlive
  any short lease. The 30 seconds also applies to each network operation rather
  than the whole request, so 90 leaves room.
- Only the database's clock is used, so clock differences between workers do not
  matter.

**Crash recovery.** There is no cleanup job. The next request in that
conversation marks the expired turn `abandoned` and takes over (T1). Until then
the customer gets 409s, for at most 90 seconds after the last renewal. The client
should wait and retry.

**A slow worker that comes back.** The lease decides only how long others wait. It
is never trusted for correctness: a worker whose turn was taken over finds 0 rows
when it renews (T2) or saves (T3). It stops, discards any answer and returns
`503 AI_SERVICE_TIMEOUT`. If the lease ran
out but nobody took over, the answer is still valid and is saved.

| Alternative | Why not |
|---|---|
| Advisory lock or `SELECT ... FOR UPDATE` | Released at once after a crash, which is better, but each active chat would hold a connection for up to two minutes |
| Background thread renewing the lease | More moving parts, and it would keep a stuck turn alive |
| Queueing the second message | Changes the API, and hides a client that sends twice |

## 5. Concurrency, idempotency and retries

*Changed when it was built: see [idempotency.md](../idempotency.md).*

**Problem:** the server saves an answer but the connection drops. The client
cannot tell, and asking again creates a second turn.

**Solution:** an optional `Idempotency-Key` header, 1 to 64 letters, digits, `_`
or `-`, scoped to one conversation. Without it, behaviour is as today.

| Earlier turn with this key | Response |
|---|---|
| None, failed or abandoned | Runs normally |
| Running | `409 CONVERSATION_BUSY` |
| Completed, same message | The saved reply, without calling the model |
| Completed, different message | `422 IDEMPOTENCY_KEY_REUSED` |

A completed key is answered even while another turn is running. Keys last as long
as the turn is stored.

Who retries:

| Failure | Action |
|---|---|
| Deadlock, serialization failure, or a connection lost before commit | Server retries that transaction once |
| Connection lost during T3's commit | Server reads the turn by `id`: completed means it was saved |
| Database unreachable, or no free connection within 5 seconds | `503 STORAGE_UNAVAILABLE` with `Retry-After` |
| Model error | Not retried by the server; the client may retry with the same key |

If the database is down there is no fallback to memory: that would lose the
audit trail and the lock without anyone noticing.

**Connections:** `psycopg` 3 with its pool, using ordinary blocking calls because
`/chat` is already a threaded endpoint. Ten connections per worker are enough,
since none is held during a model call. Timeouts: 5 s per statement, 2 s per
lock, 10 s idle in a transaction.

## 6. Migrations, rollback and existing data

**Existing data:** none to migrate. Today's conversations exist only in memory and
already disappear on every restart, including the one that deploys this change.

**Tool:** Alembic, with migrations written as plain SQL. A home-made runner would
be smaller, but would need its own locking, ordering and tests.

- Migrations run as a separate command with the `banking_owner` role, never when
  the API starts, so several workers cannot race to apply them.
- The API checks the schema version at startup and refuses to run on an older one.
- Creating the two roles and their passwords is a documented setup step. No
  password goes into a migration or into Git.

**Rolling back:**

- **Code:** the first release can return to the previous commit. The tables remain
  unused, and conversations go back to memory.
- **Schema:** the first migration's downgrade drops all three tables, so it
  refuses to run if any of them holds a row. After real use, mistakes are fixed
  with a new migration, not a downgrade.
- **Later changes** follow add, backfill, switch, remove, in separate releases, so
  the previous version of the code still works at every step.
- Before a migration that changes stored data: `pg_dump`, and a restore of that
  dump into an empty database to prove it works.

**Retention** is not solved here. Message text would be kept without limit, and
the API's role cannot delete. A real bank needs a retention period and an erasure
process, run by a separate role.

## 7. Integration tests with real PostgreSQL

Mocks cannot show that a lock or a constraint works, so these tests use a real
server.

- **Local:** the tests create their own temporary server with `initdb`, on a free
  port and in a temporary folder, and delete it afterwards. They never connect to
  a server that is already running. About 40 MB, with WAL capped at 128 MB.
- **CI:** a `postgres:18` service container pinned by digest.
- **Safety:** the tests refuse any server that is not on this machine, and any
  database whose name does not start with `pba_test_`.
- **No silent skipping:** without PostgreSQL the tests are skipped locally, but
  fail in CI.
- The existing tests keep the in-memory store. One set of contract tests runs
  against both stores, so they cannot drift apart. The API itself uses only
  PostgreSQL.

| Area | What must be shown |
|---|---|
| Lock | Separate processes compete for one conversation: exactly one wins |
| Crash | A worker process is killed during a turn: busy until expiry, then usable |
| Late worker | Its answer is not saved after a takeover; racing both never leaves two results |
| Renewal | A turn longer than one lease keeps its lock |
| Idempotency | Every row of the table in section 5, and simultaneous first requests |
| Isolation | Existing isolation tests, plus queries without a filter, writes as another customer, and a reused pooled connection |
| Audit | Rows survive a failed turn and a killed worker; the API role cannot change or delete them |
| Failures | Database stopped before T1, before T3 and during T3's commit |
| Migrations | Empty to latest; downgrade refused when rows exist; the API refuses an old schema |
| Restart | Conversations and the busy state survive an API restart |
| End to end | Two real API processes, one conversation, a fake model |

Each lock and isolation test must also fail when its protection is removed.

## Order of work

Each step is a separate branch, reviewed before the next:

1. Connection settings, roles, the first migration and the test server.
2. The PostgreSQL store behind `for_customer()`, with the lease and the audit.
3. The `Idempotency-Key` header.

## Evidence

The SQL in this document was run on a disposable PostgreSQL 18.4 server on Windows
with `psycopg` 3.3.11, using short leases. The scripts were temporary; the tests in
section 7 will replace them.

| Check | Result |
|---|---|
| 6 processes compete for 200 conversations | Exactly 200 wins |
| Worker process killed, 3 s lease | Busy, then taken over after 3.0 s; its audit row was kept |
| 2.4 s turn on a renewed 1 s lease | Kept its lock throughout |
| Late save races a takeover, 400 times | 207 saved, 193 taken over, none inconsistent |
| 8 simultaneous requests with one key, 40 times | One started, seven busy, every time |
| Another customer reads, updates, or attaches rows | No rows, or refused |
| Busy index removed | Two turns ran at once, so the index is what protects |
| Row-level security removed | An unfiltered query returned another customer's rows |

An earlier draft of the same tables, with one extra column, also showed:

| Check | Result |
|---|---|
| T3 also updates `conversations`, with overlap forced | Deadlock in 12 of 12 tries; 0 of 12 when it does not |
| Server stopped without a clean shutdown | All 100,184 completed turns were still there |
| Reading 10 turns of history among 100,000 | Used `turns_history`, 0.05 ms |
| 100,000 short turns | 70 MB |

Not tried yet: Linux, two real API processes, a connection lost during a commit,
Alembic, and load over a real network.

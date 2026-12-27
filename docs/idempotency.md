# Idempotency keys

When a request to `/chat` fails or its connection is lost, the client cannot know
whether the message was answered. Sending it again could add it twice. With an
`Idempotency-Key` header it can simply send the same request again:

```
POST /chat
Idempotency-Key: 4f9c2d7e-0b1a-4c3d-9e8f-001122334455
```

The key is optional: 1 to 64 letters, digits, `_` and `-`. Use a new random value,
such as a UUID, for each message, and never personal data. Without the header
nothing changes: every request is a new message.

Send the header once. A request that repeats it is refused with `422
INVALID_REQUEST`, even if the values are equal: using one of them would be a guess.

## What the client gets

A key belongs to the signed-in customer and to `/chat`. Two customers can use the
same key without affecting each other.

| Earlier request with this key | Response |
|---|---|
| None, or its key has expired | Answered normally |
| Answered, same request | The saved reply, with the header `Idempotency-Replayed: true`. The model is not called |
| Still running, same request | `409 CONVERSATION_BUSY`. Wait and send it again |
| Failed, same request | Tried again. Errors are not saved |
| Any of these, different request | `409 IDEMPOTENCY_KEY_REUSED`. Use a new key |

"Same request" means the same `message` and `session_id`, exactly. The formatting of
the JSON does not matter. A saved reply is returned even while the conversation is
busy with another message.

**After a 503 or a lost connection, send the request again with the same key.** If
the server crashed, the answer can be `409 CONVERSATION_BUSY` for up to 90 seconds
([database.md](database.md)). Keep the key and try again.

## Expiry and retention

- A key is valid for **24 hours** from the start of the latest attempt. After that
  the same request is a new message.
- Only the key and the hash are forgotten. The turn and its messages stay in the
  conversation.
- An expired key is cleared when the customer uses it again. All others stay in the
  table, without effect, until an administrator runs this as `banking_owner`, for
  example once a day:

```sql
UPDATE turns SET idempotency_key = NULL, request_hash = NULL, key_expires_at = NULL
 WHERE key_expires_at < now();
```

## Releases and rollbacks

**The protection works only while every API server knows the header.** The version
before migration `0002` ignores it without an error. If one server saves a reply, the
client loses it, and the retry reaches a server of the other version, the message is
answered a second time. This happens in both directions, and the client cannot tell.

To release:

1. Run migration `0002`. This version does not start without it, and the previous one
   keeps working with it.
2. Update every server.
3. Only then let clients send keys and retry by themselves.

To roll back to the previous version:

1. First stop clients from retrying by themselves. Until every server is updated
   again, a retry can add a second turn.
2. Keep the tables as they are. No downgrade is needed, and it would forget the keys.
3. Afterwards, saved keys work again until they expire. A message that the previous
   version answered has no key, so a retry of it is answered again.

## How it works

The key is stored in the same row as the turn and its reply (`turns`):

| Column | Contents |
|---|---|
| `idempotency_key` | The key |
| `request_hash` | SHA-256 of the operation, customer, key, `session_id` and `message` |
| `key_expires_at` | 24 hours after the start, by the database's clock |

| Rule | Enforced by |
|---|---|
| A reply is saved together with its key, or neither is | One row, changed by one statement |
| One attempt at a time, and none after a success | Unique index `turns_idempotency` on customer and key, for running and completed turns |
| A key always has its hash and expiry | `turns_idempotency_complete_check` |
| Requests with one key are checked one after the other | A lock on the key until the first transaction ends |
| A late worker cannot replace a newer result | Saving requires the turn to be still `running` |

There is no separate operation column, because `/chat` is the only operation in this
table. The operation is part of the hash, so another one could never return a chat
reply by mistake.

### If the connection is lost during a commit

A connection error does not say whether PostgreSQL committed, so nothing assumes
either.

1. The API runs the transaction once more. It is written to notice that the first
   try was saved after all.
2. If that fails too, the client gets `503 STORAGE_UNAVAILABLE`, whether or not the
   reply was saved.
3. When the client sends the request again, the row decides. `completed`: the saved
   reply is returned. Otherwise it was never saved, and the request runs again once
   the unfinished turn has ended or its lease is over.

A commit that is still under way holds a lock on the row. A retry that would take the
turn over waits for it, and then sees its result.

## Limits

- The model can be called twice for one message: if a process dies before saving, its
  work is lost and repeated. Only one answer is ever saved. This is acceptable because
  every tool only reads. A tool that changes data needs its own key.
- **Before real customer data is stored, the hash must become an HMAC with a secret
  key.** A failed turn keeps no text, but everything else in its hash is in the same
  row. Whoever reads the table or a backup can try likely messages, very quickly,
  until one matches. The hash stays until the key is cleared (see above).
- If a release adds a field to the request, a retry that spans the release gets
  `409 IDEMPOTENCY_KEY_REUSED`, never a wrong reply.

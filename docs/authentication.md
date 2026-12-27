# Authentication

Every `/chat` request needs an access token:

```
Authorization: Bearer <token>
```

The API only verifies tokens. It has no login, issues no tokens and never holds
a private key. It refuses to start if the settings below are missing or wrong.

## Configuration

| Variable | Meaning |
|---|---|
| `JWT_ISSUER` | Exact `iss` value of the trusted issuer |
| `JWT_AUDIENCE` | The `aud` value that identifies this API |
| `JWT_PUBLIC_KEY_PATH` | PEM file with the issuer's RSA **public** key, at least 2048 bits |

To trust a real issuer, export its RS256 signing key as a PEM public key, and
have it put the customer ID in `sub`.

## What is checked

- The RS256 signature. The algorithm is fixed in `app/auth.py`; the token cannot
  choose it, so `alg: none` and HS256 tokens are rejected.
- `iss`, `aud`, `exp` and `sub`, which are all required. `nbf` and `iat` are
  checked when present. Clocks may differ by up to 30 seconds.
- `sub` is 1 to 255 printable ASCII characters without spaces.

Any failure returns `401` with code `UNAUTHENTICATED`. The response does not say
which check failed. The server log names the failed check, never the token or
its claims.

## Customer isolation

`sub` becomes the customer ID, and nothing else in a request can set it. Tools
and conversations are both reached through a view bound to that customer.
Conversations are stored under `(customer_id, session_id)`, so two customers who
send the same `session_id` get two separate conversations.

## Local development

`scripts/dev_token.py` stands in for an issuer. The API never imports it. Copy
`.env.example` to `.env`, then from the project root:

```
python scripts/dev_token.py keygen
uvicorn app.main:app --reload
python scripts/dev_token.py token CUST001
```

Use the printed token in the **Authorize** dialog at `/docs`. The mock data has
`CUST001`, `CUST002` and `CUST003`. The keys are written to `.dev-keys/`, which
Git ignores. Never use them outside local development.

## Known limits

- A stolen token works until it expires, so the issuer should keep lifetimes
  short. There is no revocation list.
- One public key is loaded at startup. Changing it needs a restart; there is no
  JWKS download or key rotation.

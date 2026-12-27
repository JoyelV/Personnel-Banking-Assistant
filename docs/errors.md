# Request limits and errors

## Limits

| Input | Limit |
|---|---|
| Request body | 64 KiB (65,536 bytes), on every address |
| `message` | 1 to 4,000 characters, with some visible text and no control characters other than tabs and line breaks |
| `session_id` | 1 to 64 characters: letters, digits, `_` and `-` |
| `Idempotency-Key` header | Optional, at most once; the same characters as `session_id` |

The body limit is applied first, before the token is checked, and without
reading the rest of the body (`app/limits.py`). It is large enough for any valid
message, even one made only of escaped emoji.

## Error format

```json
{"error": {"code": "INVALID_REQUEST", "message": "The request is not valid.",
           "details": [{"field": "message", "message": "Message must not be empty"}]}}
```

`details` appears only on a `422`. Rejected input is never repeated back.

| Status | Code | Meaning |
|---|---|---|
| 400 | `INVALID_REQUEST` | The body could not be decoded |
| 401 | `UNAUTHENTICATED` | Missing, invalid or expired token |
| 404, 405 | `NOT_FOUND`, `METHOD_NOT_ALLOWED` | Wrong address or method |
| 409 | `CONVERSATION_BUSY` | The previous message is still being processed |
| 409 | `IDEMPOTENCY_KEY_REUSED` | The `Idempotency-Key` was already used for a different request |
| 413 | `REQUEST_TOO_LARGE` | The body is over the limit; the connection is closed |
| 422 | `INVALID_REQUEST` | Not valid JSON, a missing or invalid field, or a repeated `Idempotency-Key` |
| 502 | `AI_SERVICE_ERROR` | The provider refused the request or sent no usable reply |
| 502 | `AI_RESPONSE_INCOMPLETE` | The model stopped before finishing, for example at its token limit |
| 502 | `AI_RESPONSE_BLOCKED` | A content filter stopped the reply; rephrase instead of retrying |
| 503 | `AI_SERVICE_BUSY`, `AI_SERVICE_UNAVAILABLE`, `AI_SERVICE_TIMEOUT` | Try again after `Retry-After` seconds |
| 503 | `STORAGE_UNAVAILABLE` | The conversation could not be read or saved; try again after `Retry-After` seconds |

Only a reply the model finished normally (`STOP`) is returned and saved. After
any error the conversation is unchanged, and tool calls that already ran stay in
the audit trail.

A `503` can also mean that the reply was saved but could not be confirmed. Send an
`Idempotency-Key` to retry safely: see [idempotency.md](idempotency.md).

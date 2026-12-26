"""The optional Idempotency-Key header of /chat. See docs/idempotency.md."""

import hashlib
import json
from dataclasses import dataclass

KEY_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"

# How long a key is remembered, from the start of the request that used it.
KEY_LIFETIME_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class IdempotencyKey:
    key: str
    request_hash: str


def idempotency_key(
    operation: str, customer_id: str, key: str, payload: dict
) -> IdempotencyKey:
    """payload is the validated request, so its JSON formatting does not matter.

    The customer and the key are hashed too: equal messages from two customers
    must not be recognisable as equal in the database.
    """
    content = json.dumps([operation, customer_id, key, payload], sort_keys=True)
    return IdempotencyKey(key, hashlib.sha256(content.encode()).hexdigest())

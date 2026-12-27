"""In-memory conversation state, for tests. The API uses app/postgres_store.py.

Implements the interface in app/conversation_store.py, which is all that /chat
uses. The other methods here are its building blocks.

Conversations belong to a customer. ConversationStore.for_customer() binds a
view to one customer, like BankingService.for_customer(), and only that view
can reach conversations. The client chooses the session_id, so two customers
may use the same one: they get two unrelated conversations.

History holds customer and assistant text only. Tool calls are kept in a
separate audit list, and raw tool results are never stored.
"""

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from app.conversation_store import (
    HISTORY_WINDOW_MESSAGES,
    AlreadyAnsweredError,
    ConversationBusyError,
    IdempotencyKeyReusedError,
    Message,
    TurnEndedError,
)
from app.idempotency import KEY_LIFETIME_SECONDS, IdempotencyKey
from app.tools import ToolAuditRecord

# (customer_id, session_id). Every piece of state uses the full key.
ConversationKey = tuple[str, str]


@dataclass
class _UsedKey:
    request_hash: str
    expires_at: float
    reply: str | None = None


class ConversationStore:
    def __init__(
        self,
        history_window: int = HISTORY_WINDOW_MESSAGES,
        key_lifetime_seconds: float = KEY_LIFETIME_SECONDS,
    ):
        if history_window <= 0:
            raise ValueError("history_window must be positive")

        self._history_window = history_window
        self._key_lifetime = key_lifetime_seconds
        # threading.Lock, not asyncio.Lock: /chat is a sync endpoint that
        # FastAPI runs on threadpool threads. The lock guards the dicts and
        # the busy set, and is never held while the model is called.
        self._lock = threading.Lock()
        self._messages: dict[ConversationKey, list[Message]] = {}
        self._tool_calls: dict[ConversationKey, list[ToolAuditRecord]] = {}
        self._busy: set[ConversationKey] = set()
        # By customer and idempotency key.
        self._used_keys: dict[tuple[str, str], _UsedKey] = {}

    def for_customer(self, customer_id: str) -> "CustomerConversations":
        """Bind to one customer.

        customer_id must come from the verified token, never from the request.
        """
        if not customer_id:
            raise ValueError("customer_id is required")

        return CustomerConversations(self, customer_id)

    def clear(self) -> None:
        with self._lock:
            self._messages.clear()
            self._tool_calls.clear()
            self._busy.clear()
            self._used_keys.clear()


class CustomerConversations:
    """The conversations of ONE customer."""

    def __init__(self, store: ConversationStore, customer_id: str):
        self._store = store
        self._customer_id = customer_id

    def _key(self, session_id: str) -> ConversationKey:
        return (self._customer_id, session_id)

    @contextmanager
    def turn(
        self,
        session_id: str,
        turn_id: str | None = None,
        idempotency: IdempotencyKey | None = None,
    ) -> Iterator["Turn"]:
        """Use a session exclusively for one request, or fail immediately.

        turn_id is not needed in memory: the audit records already carry it.
        """
        key = self._key(session_id)
        used_key = None

        with self._store._lock:
            if idempotency:
                self._check_key(idempotency)
            if key in self._store._busy:
                raise ConversationBusyError
            self._store._busy.add(key)
            if idempotency:
                used_key = _UsedKey(
                    idempotency.request_hash,
                    time.monotonic() + self._store._key_lifetime,
                )
                self._store._used_keys[self._customer_id, idempotency.key] = used_key

        try:
            turn = Turn(self, session_id, used_key)

            try:
                yield turn
            finally:
                # Before the release: a turn kept after the block must not write.
                turn._ended = True
        finally:
            with self._store._lock:
                self._store._busy.discard(key)

    def _check_key(self, idempotency: IdempotencyKey) -> None:
        used = self._store._used_keys.get((self._customer_id, idempotency.key))

        if used is None or used.expires_at <= time.monotonic():
            return
        if used.request_hash != idempotency.request_hash:
            raise IdempotencyKeyReusedError
        if used.reply is not None:
            raise AlreadyAnsweredError(used.reply)

    def recent_messages(self, session_id: str) -> list[Message]:
        with self._store._lock:
            messages = self._store._messages.get(self._key(session_id), [])
            recent = messages[-self._store._history_window:]

        # History sent to the model must start with a customer message.
        while recent and recent[0].role != "user":
            recent = recent[1:]

        return recent

    def commit_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        with self._store._lock:
            self._store._messages.setdefault(self._key(session_id), []).extend(
                [Message("user", user_text), Message("assistant", assistant_text)]
            )

    def record_tool_calls(self, session_id: str, records: list[ToolAuditRecord]) -> None:
        if not records:
            return

        with self._store._lock:
            self._store._tool_calls.setdefault(self._key(session_id), []).extend(records)

    def messages(self, session_id: str) -> list[Message]:
        with self._store._lock:
            return list(self._store._messages.get(self._key(session_id), []))

    def tool_calls(self, session_id: str) -> list[ToolAuditRecord]:
        with self._store._lock:
            return list(self._store._tool_calls.get(self._key(session_id), []))

    def session_ids(self) -> set[str]:
        """This customer's sessions that have conversation history."""
        with self._store._lock:
            return {
                session_id
                for customer_id, session_id in self._store._messages
                if customer_id == self._customer_id
            }


class Turn:
    """One request's exclusive use of a session. Created by turn() only."""

    def __init__(
        self,
        conversations: CustomerConversations,
        session_id: str,
        used_key: _UsedKey | None = None,
    ):
        self._conversations = conversations
        self._used_key = used_key
        self._session_id = session_id
        self._ended = False
        self.history = conversations.recent_messages(session_id)

    def _ensure_running(self) -> None:
        if self._ended:
            raise TurnEndedError

    def record_tool_calls(self, records: list[ToolAuditRecord]) -> None:
        self._ensure_running()
        self._conversations.record_tool_calls(self._session_id, records)

    def complete(self, user_text: str, assistant_text: str) -> None:
        self._ensure_running()
        self._conversations.commit_turn(self._session_id, user_text, assistant_text)
        if self._used_key:
            self._used_key.reply = assistant_text
        self._ended = True


store = ConversationStore()

"""In-memory conversation state for /chat.

Conversations belong to a customer. ConversationStore.for_customer() binds a
view to one customer, like BankingService.for_customer(), and only that view
can reach conversations. The client chooses the session_id, so two customers
may use the same one: they get two unrelated conversations.

History holds customer and assistant text only. Tool calls are kept in a
separate audit list, and raw tool results are never stored.
"""

import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal

from app.tools import ToolAuditRecord

# How many stored MESSAGES (not user/assistant turns) are sent to the model.
HISTORY_WINDOW_MESSAGES = 20


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


class ConversationBusyError(Exception):
    """Another request for the same session is still being processed."""


# (customer_id, session_id). Every piece of state uses the full key.
ConversationKey = tuple[str, str]


class ConversationStore:
    def __init__(self, history_window: int = HISTORY_WINDOW_MESSAGES):
        if history_window <= 0:
            raise ValueError("history_window must be positive")

        self._history_window = history_window
        # threading.Lock, not asyncio.Lock: /chat is a sync endpoint that
        # FastAPI runs on threadpool threads. The lock guards the dicts and
        # the busy set, and is never held while the model is called.
        self._lock = threading.Lock()
        self._messages: dict[ConversationKey, list[Message]] = {}
        self._tool_calls: dict[ConversationKey, list[ToolAuditRecord]] = {}
        self._busy: set[ConversationKey] = set()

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


class CustomerConversations:
    """The conversations of ONE customer."""

    def __init__(self, store: ConversationStore, customer_id: str):
        self._store = store
        self._customer_id = customer_id

    def _key(self, session_id: str) -> ConversationKey:
        return (self._customer_id, session_id)

    @contextmanager
    def turn(self, session_id: str) -> Iterator[None]:
        """Use a session exclusively for one request, or fail immediately."""
        key = self._key(session_id)

        with self._store._lock:
            if key in self._store._busy:
                raise ConversationBusyError
            self._store._busy.add(key)

        try:
            yield
        finally:
            with self._store._lock:
                self._store._busy.discard(key)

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


store = ConversationStore()

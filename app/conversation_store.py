"""What /chat needs from a conversation store, whatever it is built on.

The API uses app/postgres_store.py; app/conversation.py keeps conversations in
memory, for tests. tests/test_store_contract.py holds the rules below as tests
that every implementation must pass.

A store is only reachable through for_customer(), like BankingService. The
client chooses the session_id, so two customers may use the same one: they get
two unrelated conversations.
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal, Protocol

from app.idempotency import IdempotencyKey
from app.tools import ToolAuditRecord

# How many stored MESSAGES (not user/assistant turns) are sent to the model.
HISTORY_WINDOW_MESSAGES = 20


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


class ConversationBusyError(Exception):
    """Another request for the same session is still being processed."""


class IdempotencyKeyReusedError(Exception):
    """The customer already used this key for a different request."""


class AlreadyAnsweredError(Exception):
    """This request was answered before. Nothing was started.

    The reply is not part of the error's text, which could be logged.
    """

    def __init__(self, reply: str):
        super().__init__()
        self.reply = reply


class TurnEndedError(RuntimeError):
    """The turn was already completed, or its with block was left."""


class TurnLostError(Exception):
    """The turn took so long that another request took the conversation over.

    Nothing more is saved, except tool calls that already ran.
    """


class StoreUnavailableError(Exception):
    """The store could not be reached. Carries only an error's name."""


class TurnProtocol(Protocol):
    """One /chat request that has a conversation to itself."""

    @property
    def history(self) -> list[Message]:
        """The latest messages when the turn began, oldest first.

        At most the store's history window, starting with a customer message.
        """
        ...

    def record_tool_calls(self, records: list[ToolAuditRecord]) -> None:
        """Add to the audit. Kept even if the turn fails.

        Call it after every round: it also shows that the turn is still alive.
        Each record's request_id is the turn_id.
        """
        ...

    def complete(self, user_text: str, assistant_text: str) -> None:
        """Save both messages together. This ends the turn.

        Return the reply to the customer only if this did not raise.
        """
        ...


class CustomerConversationsProtocol(Protocol):
    """The conversations of ONE customer."""

    def turn(
        self,
        session_id: str,
        turn_id: str,
        idempotency: IdempotencyKey | None = None,
    ) -> AbstractContextManager[TurnProtocol]:
        """Use a conversation exclusively, or raise ConversationBusyError at once.

        Leaving the block always frees the conversation. Unless complete() was
        called, no message is saved. turn_id is unique, and is the request_id
        that appears in the logs.

        If the customer used this idempotency key before and it has not expired:
        - a different request raises IdempotencyKeyReusedError;
        - an answered one raises AlreadyAnsweredError, even if the conversation
          is busy with another turn;
        - a running one raises ConversationBusyError;
        - one that failed or was abandoned is tried again.
        """
        ...

    def messages(self, session_id: str) -> list[Message]: ...

    def tool_calls(self, session_id: str) -> list[ToolAuditRecord]: ...

    def session_ids(self) -> set[str]:
        """The sessions that have saved messages."""
        ...


class ConversationStoreProtocol(Protocol):
    def for_customer(self, customer_id: str) -> CustomerConversationsProtocol:
        """Bind to one customer, or raise ValueError if customer_id is empty.

        customer_id must come from the verified token, never from the request.
        """
        ...

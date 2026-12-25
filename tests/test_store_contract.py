"""The rules every conversation store must follow (app/conversation_store.py).

Every test runs once for each store. They use only the interface, and only ids that
the database schema also accepts.
"""

import threading
import uuid

import pytest

from app.conversation import ConversationStore
from app.conversation_store import (
    HISTORY_WINDOW_MESSAGES,
    ConversationBusyError,
    Message,
    TurnEndedError,
)
from app.tools import ToolAuditRecord


@pytest.fixture(params=["memory", "postgres"])
def new_store(request):
    """Creates an empty store; accepts history_window."""
    if request.param == "memory":
        return ConversationStore
    return request.getfixturevalue("new_postgres_store")


@pytest.fixture
def store(new_store):
    return new_store()


@pytest.fixture
def customer(store):
    return store.for_customer("alice")


def new_id():
    return uuid.uuid4().hex


def begin(conversations, session_id="s"):
    return conversations.turn(session_id=session_id, turn_id=new_id())


def exchange(conversations, question, answer, session_id="s"):
    with begin(conversations, session_id) as turn:
        turn.complete(user_text=question, assistant_text=answer)


def history(conversations, session_id="s"):
    """What the next request would send to the model."""
    with begin(conversations, session_id) as turn:
        return turn.history


def is_busy(conversations, session_id="s"):
    try:
        with begin(conversations, session_id):
            return False
    except ConversationBusyError:
        return True


def pair(question, answer):
    return [Message("user", question), Message("assistant", answer)]


# --- Completing a turn ---


def test_new_conversation_is_empty(customer):
    assert history(customer) == []
    assert customer.messages("s") == []
    assert customer.tool_calls("s") == []
    assert customer.session_ids() == set()


def test_completed_turn_is_the_history_of_the_next(customer):
    exchange(customer, "q1", "a1")
    exchange(customer, "q2", "a2")

    assert history(customer) == pair("q1", "a1") + pair("q2", "a2")
    assert customer.messages("s") == pair("q1", "a1") + pair("q2", "a2")
    assert customer.session_ids() == {"s"}


def test_text_is_saved_exactly(customer):
    question, answer = "  ₹500? \r\n\t'; -- %s 👩‍👩‍👧 ", '{"a": "\\n"}\n'
    exchange(customer, question, answer)

    assert customer.messages("s") == pair(question, answer)


# --- A turn that does not complete ---


@pytest.mark.parametrize("error", [RuntimeError("x"), KeyboardInterrupt()])
def test_failed_turn_saves_no_message_and_frees_the_conversation(customer, error):
    exchange(customer, "q1", "a1")

    with pytest.raises(type(error)) as caught:
        with begin(customer):
            raise error

    assert caught.value is error  # /chat chooses its response from this error
    assert customer.messages("s") == pair("q1", "a1")
    exchange(customer, "q2", "a2")
    assert customer.messages("s") == pair("q1", "a1") + pair("q2", "a2")


def test_turn_left_without_completing_saves_nothing(customer):
    with begin(customer):
        pass

    assert customer.messages("s") == []
    assert customer.session_ids() == set()
    assert not is_busy(customer)


# --- A turn that is over ---


def test_turn_cannot_be_completed_twice(customer):
    with begin(customer) as turn:
        turn.complete("q", "a")
        with pytest.raises(TurnEndedError):
            turn.complete("q", "again")

    assert customer.messages("s") == pair("q", "a")


@pytest.mark.parametrize("completed", [True, False])
def test_turn_cannot_write_after_its_block(customer, completed):
    with begin(customer) as old:
        if completed:
            old.complete("q", "a")
    before = customer.messages("s")

    # Someone else may be using the conversation by now.
    with begin(customer):
        with pytest.raises(TurnEndedError):
            old.complete("late", "late")
        with pytest.raises(TurnEndedError):
            old.record_tool_calls([ToolAuditRecord(new_id(), "tool", {}, "ok")])

    assert customer.messages("s") == before
    assert customer.tool_calls("s") == []


# --- Tool-call audit ---


@pytest.mark.parametrize("fails", [True, False])
def test_tool_calls_are_kept_in_order_whatever_happens_to_the_turn(customer, fails):
    turn_id = new_id()
    records = [
        ToolAuditRecord(turn_id, "get_my_transaction_details", {"id": "TXN1"}, "ok"),
        ToolAuditRecord(turn_id, "made_up", None, "unknown_tool"),
        ToolAuditRecord(turn_id, "get_my_account_balance", {}, "ok"),
    ]

    try:
        with customer.turn("s", turn_id) as turn:
            turn.record_tool_calls(records[:2])
            turn.record_tool_calls([])
            turn.record_tool_calls(records[2:])
            if fails:
                raise RuntimeError
            turn.complete("q", "a")
    except RuntimeError:
        pass

    assert customer.tool_calls("s") == records
    # The model never sees the audit.
    assert history(customer) == ([] if fails else pair("q", "a"))
    assert customer.session_ids() == (set() if fails else {"s"})


# --- History ---


def test_default_history_is_limited(customer):
    for n in range(HISTORY_WINDOW_MESSAGES):
        exchange(customer, f"q{n}", f"a{n}")

    assert history(customer) == customer.messages("s")[-HISTORY_WINDOW_MESSAGES:]


def test_history_starts_with_the_customer(new_store):
    customer = new_store(history_window=3).for_customer("alice")
    exchange(customer, "q1", "a1")
    exchange(customer, "q2", "a2")

    # The third-last message is an answer, so it is left out.
    assert history(customer) == pair("q2", "a2")
    assert len(customer.messages("s")) == 4


def test_history_window_must_be_positive(new_store):
    with pytest.raises(ValueError):
        new_store(history_window=0)


def test_returned_lists_are_copies(customer):
    turn_id = new_id()
    with customer.turn("s", turn_id) as turn:
        turn.record_tool_calls([ToolAuditRecord(turn_id, "tool", {}, "ok")])
        turn.complete("q", "a")

    history(customer).clear()
    customer.messages("s").clear()
    customer.tool_calls("s").clear()
    customer.session_ids().clear()

    assert history(customer) == customer.messages("s") == pair("q", "a")
    assert len(customer.tool_calls("s")) == 1
    assert customer.session_ids() == {"s"}


def test_history_does_not_change_during_the_turn(customer):
    exchange(customer, "q1", "a1")

    with begin(customer) as turn:
        turn.complete("q2", "a2")
        assert turn.history == pair("q1", "a1")


# --- One request at a time ---


def test_busy_conversation_is_refused_and_stays_busy(customer):
    with begin(customer) as turn:
        # Twice: a refused request must not free the conversation.
        assert is_busy(customer)
        assert is_busy(customer)
        turn.complete("q", "a")

    assert not is_busy(customer)
    assert customer.messages("s") == pair("q", "a")


def test_only_the_same_conversation_is_busy(store, customer):
    with begin(customer):
        assert not is_busy(customer, "other")
        # Another customer may use, and finish with, the same session_id.
        exchange(store.for_customer("bob"), "q", "a")
        assert is_busy(customer)


def test_every_view_of_a_customer_shares_the_conversation(store):
    first, second = store.for_customer("alice"), store.for_customer("alice")

    with begin(first) as turn:
        assert is_busy(second)
        turn.complete("q", "a")

    assert second.messages("s") == pair("q", "a")


def test_simultaneous_requests_have_exactly_one_winner(customer):
    competitors, rounds = 8, 20
    start = threading.Barrier(competitors, timeout=10)
    decided = threading.Barrier(competitors, timeout=10)
    results = []

    def compete(name):
        for n in range(rounds):
            start.wait()
            try:
                with begin(customer) as turn:
                    decided.wait()  # hold it until everyone else was refused
                    turn.complete(f"q-{name}-{n}", f"a-{name}-{n}")
                    results.append("won")
            except ConversationBusyError:
                results.append("busy")
                decided.wait()

    threads = [
        threading.Thread(target=compete, args=(name,), daemon=True)
        for name in range(competitors)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert results.count("won") == rounds
    assert results.count("busy") == rounds * (competitors - 1)
    messages = customer.messages("s")
    assert len(messages) == 2 * rounds
    for question, answer in zip(messages[::2], messages[1::2]):
        assert (question.role, answer.role) == ("user", "assistant")
        assert question.content[1:] == answer.content[1:]


# --- Keeping customers apart ---


def test_customers_with_the_same_session_id_share_nothing(store):
    alice, bob = store.for_customer("alice"), store.for_customer("bob")
    turn_id = new_id()
    with alice.turn("s", turn_id) as turn:
        turn.record_tool_calls([ToolAuditRecord(turn_id, "tool", {}, "ok")])
        turn.complete("alice's question", "alice's answer")

    assert history(bob) == bob.messages("s") == bob.tool_calls("s") == []
    assert bob.session_ids() == set()

    exchange(bob, "bob's question", "bob's answer")
    assert alice.messages("s") == pair("alice's question", "alice's answer")
    assert len(alice.tool_calls("s")) == 1


def test_customer_and_session_ids_are_never_joined(store):
    exchange(store.for_customer("a_b"), "q", "a", session_id="c")

    assert store.for_customer("a").messages("b_c") == []


def test_customer_is_required(store):
    with pytest.raises(ValueError):
        store.for_customer("")

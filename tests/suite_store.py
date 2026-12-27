"""Runs the existing API tests against PostgreSQL: TEST_STORE=postgres.

conftest.py puts this in place of app.conversation.store before any test module
imports it, so no test has to change.
"""

import uuid


class SuiteStore:
    def __init__(self):
        self.store = None  # Set once the disposable server is running.
        self.empty = None

    def for_customer(self, customer_id):
        return _Conversations(self, customer_id)

    def clear(self):
        self.empty()


class _Conversations:
    """Looks the store up on use: tests/fakes.py creates one at import."""

    def __init__(self, suite, customer_id):
        self._suite = suite
        self._customer_id = customer_id

    def __getattr__(self, name):
        return getattr(self._suite.store.for_customer(self._customer_id), name)

    def commit_turn(self, session_id, user_text, assistant_text):
        """Tests use this to prepare an earlier exchange."""
        with self.turn(session_id, uuid.uuid4().hex) as turn:
            turn.complete(user_text, assistant_text)

"""Separate processes for the multi-worker tests.

    python -m tests.worker store    obeys commands on stdin, one reply per line
    python -m tests.worker api      a real API server with a fake model

The parent test passes the address of its own disposable server. The guard that
refuses every other address is installed here too.
"""

import os
import socket
import sys
import time
import uuid
from pathlib import Path

import pytest

from tests import postgres as disposable


def guarded_database():
    disposable.guard_connections(pytest.MonkeyPatch())
    disposable._our_port = int(os.environ["TEST_SERVER_PORT"])


def store_worker():
    from app.conversation_store import (
        AlreadyAnsweredError,
        ConversationBusyError,
        IdempotencyKeyReusedError,
        TurnLostError,
    )
    from app.database import database_url
    from app.idempotency import idempotency_key
    from app.postgres_store import PostgresConversationStore, create_store_engine
    from app.tools import ToolAuditRecord

    engine = create_store_engine(database_url("DATABASE_URL", os.environ), pool_size=1)
    customer = PostgresConversationStore(engine).for_customer("alice")
    block = turn = turn_id = None
    print("ready", flush=True)

    for line in sys.stdin:
        command, *arguments = line.split()
        reply = "ok"
        try:
            if command == "begin":
                session, *key = arguments  # With a key: its value and the question.
                turn_id = uuid.uuid4().hex
                block = customer.turn(
                    session,
                    turn_id,
                    idempotency_key("test", "alice", key[0], {"q": key[1:], "s": session})
                    if key
                    else None,
                )
                turn = block.__enter__()
                reply = f"won {turn_id}"
            elif command == "tool":
                turn.record_tool_calls([ToolAuditRecord(turn_id, arguments[0], {}, "ok")])
            elif command == "complete":
                turn.complete(f"q-{turn_id}", f"a-{turn_id}")
            elif command == "leave":
                block.__exit__(None, None, None)
        except ConversationBusyError:
            reply = "busy"
        except AlreadyAnsweredError as answered:
            reply = f"answered {answered.reply}"
        except IdempotencyKeyReusedError:
            reply = "reused"
        except TurnLostError:
            reply = "lost"
        print(reply, flush=True)


def die_at_next_commit(engine, saved):
    """Like a crash or power cut in the worst possible moment."""
    commit = engine.dialect.do_commit

    def do_commit(connection):
        if saved:
            commit(connection)
        os._exit(1)

    engine.dialect.do_commit = do_commit


def api_worker():
    import uvicorn
    from tests.fakes import FakeClient, function_call_response, text_response

    from app import llm, main

    release = Path(os.environ["TEST_RELEASE_FILE"])

    def model(*, model, contents, config):
        question = contents[-1].parts[0]
        if question.text in ("unique", "die before saving", "die after saving"):
            # Dies only once: the other server answers the retry.
            if question.text != "unique" and not release.exists():
                release.touch()
                store = main.app.state.conversation_store
                die_at_next_commit(store._engine, question.text == "die after saving")
            time.sleep(0.05)
            return text_response(f"answer {uuid.uuid4().hex}")
        if question.text == "slow":
            return function_call_response(("get_my_account_balance", {}))
        if question.function_response:
            while not release.exists():
                time.sleep(0.02)
            return text_response("slow answer")
        return text_response(f"answer after {len(contents) - 1} messages")

    llm.client = FakeClient()
    llm.client.models.runs(model)

    listener = socket.socket()
    listener.bind((disposable.HOST, 0))
    print(listener.getsockname()[1], flush=True)
    uvicorn.Server(uvicorn.Config(main.app, log_level="warning")).run([listener])


if __name__ == "__main__":
    guarded_database()
    {"store": store_worker, "api": api_worker}[sys.argv[1]]()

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
    from app.conversation_store import ConversationBusyError, TurnLostError
    from app.database import database_url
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
                turn_id = uuid.uuid4().hex
                block = customer.turn(arguments[0], turn_id)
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
        except TurnLostError:
            reply = "lost"
        print(reply, flush=True)


def api_worker():
    import uvicorn
    from tests.fakes import FakeClient, function_call_response, text_response

    from app import llm, main

    release = Path(os.environ["TEST_RELEASE_FILE"])

    def model(*, model, contents, config):
        question = contents[-1].parts[0]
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

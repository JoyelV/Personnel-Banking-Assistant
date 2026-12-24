"""A reply the model did not finish is never returned or saved as an answer."""

import pytest
from google.genai import types

from app import main
from app.conversation import Message
from tests.fakes import (
    CUSTOMER_MESSAGE,
    SESSION_ID,
    FakeBankingService,
    _model_response,
    everything_sent,
    function_call_response,
    text_response,
)
from tests.fakes import own_conversations as store

PARTIAL = "Your balance is 254"
BLOCKED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR"}
UNFINISHED = [reason for reason in types.FinishReason if reason.name != "STOP"]


def post_chat(client, message=CUSTOMER_MESSAGE):
    return client.post("/chat", json={"session_id": SESSION_ID, "message": message})


def assert_refused(response, code):
    assert response.status_code == 502
    assert response.json()["error"]["code"] == code
    main.ErrorResponse.model_validate(response.json())
    assert PARTIAL not in response.text
    assert "retry-after" not in response.headers


@pytest.mark.parametrize("reason", UNFINISHED, ids=lambda reason: reason.name)
def test_unfinished_reply_is_refused_and_not_saved(client, fake_gemini, all_logs, reason):
    store.commit_turn(SESSION_ID, "earlier question", "earlier answer")
    before = store.messages(SESSION_ID)
    fake_gemini.script(text_response(PARTIAL, reason))

    response = post_chat(client)

    assert_refused(
        response,
        "AI_RESPONSE_BLOCKED" if reason.name in BLOCKED else "AI_RESPONSE_INCOMPLETE",
    )
    assert store.messages(SESSION_ID) == before
    assert f"reason={reason.name}" in all_logs.text
    assert PARTIAL not in all_logs.text
    assert CUSTOMER_MESSAGE not in all_logs.text


def test_reply_without_a_finish_reason_is_refused(client, fake_gemini):
    fake_gemini.script(text_response(PARTIAL, None))

    assert_refused(post_chat(client), "AI_RESPONSE_INCOMPLETE")
    assert store.messages(SESSION_ID) == []


def test_unknown_future_finish_reason_is_refused(client, fake_gemini, all_logs):
    with pytest.warns(UserWarning):
        reason = types.FinishReason("PROVIDER-SENTINEL")
    fake_gemini.script(text_response(PARTIAL, reason))

    assert_refused(post_chat(client), "AI_RESPONSE_INCOMPLETE")
    assert "reason=UNKNOWN" in all_logs.text
    assert "SENTINEL" not in all_logs.text.replace(CUSTOMER_MESSAGE, "")


def test_blocked_prompt_is_refused(client, fake_gemini):
    fake_gemini.script(
        types.GenerateContentResponse(
            prompt_feedback=types.GenerateContentResponsePromptFeedback(
                block_reason=types.BlockedReason.SAFETY
            )
        )
    )

    assert_refused(post_chat(client), "AI_RESPONSE_BLOCKED")
    assert store.messages(SESSION_ID) == []


def test_tool_call_in_an_unfinished_reply_is_not_run(client, fake_gemini, monkeypatch):
    spy = FakeBankingService()
    monkeypatch.setattr(main, "banking_service", spy)
    call = types.Part(
        function_call=types.FunctionCall(id="1", name="get_my_account_balance", args={})
    )
    fake_gemini.script(_model_response([call], types.FinishReason.MAX_TOKENS))

    assert_refused(post_chat(client), "AI_RESPONSE_INCOMPLETE")
    assert spy.customer_ids == []


def test_final_answer_cut_off_after_a_tool_call(client, fake_gemini):
    fake_gemini.script(
        function_call_response(("get_my_account_balance", {})),
        text_response(PARTIAL, types.FinishReason.MAX_TOKENS),
    )

    assert_refused(post_chat(client), "AI_RESPONSE_INCOMPLETE")
    assert store.messages(SESSION_ID) == []
    # The tool did run, so it stays in the audit trail.
    assert [r.status for r in store.tool_calls(SESSION_ID)] == ["ok"]


def test_conversation_continues_cleanly_after_a_cut_off_reply(client, fake_gemini):
    fake_gemini.script(
        text_response(PARTIAL, types.FinishReason.MAX_TOKENS), text_response("Hello")
    )
    post_chat(client, "FIRST-MESSAGE")

    assert post_chat(client, "second").json() == {"reply": "Hello"}
    assert "FIRST-MESSAGE" not in everything_sent(fake_gemini.calls[1])
    assert store.messages(SESSION_ID) == [
        Message("user", "second"), Message("assistant", "Hello"),
    ]

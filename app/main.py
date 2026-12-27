import logging
import os
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google.genai import errors
from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticCustomError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from app.auth import AuthenticationError, get_current_customer_id
from app.banking import BankingService
from app.context import RequestContext
from app.conversation_store import (
    AlreadyAnsweredError,
    ConversationBusyError,
    ConversationStoreProtocol,
    IdempotencyKeyReusedError,
    StoreUnavailableError,
    TurnLostError,
)
from app.database import database_url
from app.idempotency import KEY_PATTERN, idempotency_key
from app.limits import (
    MAX_BODY_BYTES,
    MAX_MESSAGE_CHARS,
    SESSION_ID_PATTERN,
    BodySizeLimitMiddleware,
)
from app.llm import (
    EmptyModelReply,
    ProviderConnectionError,
    ProviderInvalidResponse,
    ProviderTimeout,
    ReplyBlocked,
    ReplyIncomplete,
)
from app.mock_banking import MockBankingService
from app.orchestrator import run_turn
from app.postgres_store import (
    PostgresConversationStore,
    check_database,
    create_store_engine,
)
from app.tools import ToolExecutor

logger = logging.getLogger(__name__)


@contextmanager
def open_conversation_store() -> Iterator[ConversationStoreProtocol]:
    """The only place that decides where conversations are kept.

    There is no fallback to memory: it would lose the audit trail and the lock
    between processes without anyone noticing.
    """
    engine = create_store_engine(database_url("DATABASE_URL", os.environ))
    try:
        check_database(engine)
        yield PostgresConversationStore(engine)
    finally:
        engine.dispose()


@asynccontextmanager
async def lifespan(app: FastAPI):
    opened = open_conversation_store()
    # In a thread: connecting would block the event loop.
    app.state.conversation_store = await run_in_threadpool(opened.__enter__)
    try:
        yield
    finally:
        del app.state.conversation_store
        await run_in_threadpool(opened.__exit__, None, None, None)


app = FastAPI(lifespan=lifespan)

# The banking backend. A real adapter replaces the mock here; the tools,
# agent loop and Gemini integration do not change.
banking_service: BankingService = MockBankingService()


async def get_conversation_store(request: Request) -> ConversationStoreProtocol:
    # Set at startup. Without it this fails, and so does the request.
    return request.app.state.conversation_store


async def get_idempotency_key(
    request: Request,
    key: Annotated[
        str | None,
        Header(
            alias="Idempotency-Key",
            pattern=KEY_PATTERN,
            description=(
                "Optional: a new random value, such as a UUID, for each message. "
                "Send the same value when retrying after an error or a lost "
                "connection, and the message is answered only once. Remembered "
                "for 24 hours. Send the header only once."
            ),
        ),
    ] = None,
) -> str | None:
    # FastAPI passes on the first of several and ignores the rest. A retry that
    # arrives with them in another order would then be a new message.
    if len(request.headers.getlist("Idempotency-Key")) > 1:
        raise RequestValidationError(
            [
                {
                    "type": "duplicate_header",
                    "loc": ("header", "Idempotency-Key"),
                    "msg": "Header must be sent only once",
                }
            ]
        )

    return key


QUOTA_RETRY_AFTER_SECONDS = 60
UNAVAILABLE_RETRY_AFTER_SECONDS = 30


def error_response(
    status_code: int,
    error_code: str,
    message: str,
    retry_after_seconds: int | None = None,
    details: list[dict[str, str]] | None = None,
) -> JSONResponse:
    headers = {}

    if retry_after_seconds is not None:
        headers["Retry-After"] = str(retry_after_seconds)

    error: dict = {"code": error_code, "message": message}

    if details is not None:
        error["details"] = details

    return JSONResponse(
        status_code=status_code,
        content={"error": error},
        headers=headers,
    )


# Closing the connection stops a client that is still sending the body.
body_too_large = error_response(
    413,
    "REQUEST_TOO_LARGE",
    f"The request body must be at most {MAX_BODY_BYTES} bytes.",
)
body_too_large.headers["Connection"] = "close"

app.add_middleware(
    BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES, rejection=body_too_large
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's default response repeats the rejected input; this one does not.
    return error_response(
        422,
        "INVALID_REQUEST",
        "The request is not valid.",
        details=[
            {
                "field": (
                    "body"
                    if error["type"] == "json_invalid"
                    else ".".join(str(part) for part in error["loc"][1:]) or "body"
                ),
                "message": error["msg"],
            }
            for error in exc.errors()
        ],
    )


HTTP_ERRORS = {
    400: ("INVALID_REQUEST", "The request could not be read."),
    404: ("NOT_FOUND", "There is nothing at this address."),
    405: ("METHOD_NOT_ALLOWED", "This address does not support that method."),
}


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    code, message = HTTP_ERRORS.get(
        exc.status_code, ("HTTP_ERROR", "The request could not be completed.")
    )
    response = error_response(exc.status_code, code, message)
    response.headers.update(exc.headers or {})  # For example Allow on a 405.
    return response


@app.exception_handler(AuthenticationError)
async def authentication_failed(request: Request, exc: AuthenticationError) -> JSONResponse:
    # One answer for every cause: the caller is not told which check failed.
    response = error_response(
        401,
        "UNAUTHENTICATED",
        "A valid access token is required.",
    )
    # RFC 6750: only name an error if a token was actually presented.
    response.headers["WWW-Authenticate"] = (
        'Bearer error="invalid_token"' if exc.token_presented else "Bearer"
    )
    return response


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID_PATTERN)
    message: str = Field(max_length=MAX_MESSAGE_CHARS)

    @field_validator("message")
    @classmethod
    def _has_readable_text(cls, message: str) -> str:
        categories = {unicodedata.category(char) for char in message}

        # Control characters other than line breaks and tabs, and half
        # surrogate pairs, are never typed and break storage and encoding.
        if "Cs" in categories or any(
            unicodedata.category(char) == "Cc" and char not in "\n\r\t"
            for char in message
        ):
            raise PydanticCustomError(
                "invalid_characters", "Message contains invalid characters"
            )

        # Z: spaces. C: invisible characters, such as a zero-width space.
        if all(category[0] in "ZC" for category in categories):
            raise PydanticCustomError("blank", "Message must not be empty")

        return message


# OpenAPI documentation for the errors returned by error_response().
# These models describe the response shape only; they are not used at runtime.
class InvalidField(BaseModel):
    field: str
    message: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: list[InvalidField] | None = Field(
        default=None, description="Only for a 422: what to correct."
    )


class ErrorResponse(BaseModel):
    error: ErrorDetail


RETRY_AFTER_HEADER = {
    "Retry-After": {
        "description": "Seconds to wait before retrying.",
        "schema": {"type": "integer"},
    }
}

CHAT_RESPONSES = {
    200: {
        "headers": {
            "Idempotency-Replayed": {
                "description": (
                    "'true' if this is the saved reply to an earlier request "
                    "with the same Idempotency-Key. Otherwise absent."
                ),
                "schema": {"type": "string"},
            }
        },
    },
    401: {
        "model": ErrorResponse,
        "description": (
            "The access token is missing, invalid or expired. "
            "Code: UNAUTHENTICATED."
        ),
        "headers": {
            "WWW-Authenticate": {
                "description": "Always the Bearer scheme.",
                "schema": {"type": "string"},
            }
        },
    },
    409: {
        "model": ErrorResponse,
        "description": (
            "Another message in this conversation is still being processed. "
            "Code: CONVERSATION_BUSY. Or the Idempotency-Key was already used "
            "for a different request. Code: IDEMPOTENCY_KEY_REUSED."
        ),
    },
    413: {
        "model": ErrorResponse,
        "description": (
            f"The body is larger than {MAX_BODY_BYTES} bytes. "
            "Code: REQUEST_TOO_LARGE."
        ),
    },
    422: {
        "model": ErrorResponse,
        "description": (
            "The body is not valid JSON, or a field or header is missing or invalid. "
            "Code: INVALID_REQUEST."
        ),
    },
    502: {
        "model": ErrorResponse,
        "description": (
            "The AI provider gave no usable reply, and nothing was saved. Codes: "
            "AI_SERVICE_ERROR, AI_RESPONSE_INCOMPLETE (the reply was cut off), "
            "AI_RESPONSE_BLOCKED (a content filter stopped it; rephrase the "
            "message rather than retrying)."
        ),
    },
    503: {
        "model": ErrorResponse,
        "description": (
            "The AI provider is busy, unavailable, or timed out. Codes: "
            "AI_SERVICE_BUSY, AI_SERVICE_UNAVAILABLE, AI_SERVICE_TIMEOUT. "
            "Or the conversation could not be saved: STORAGE_UNAVAILABLE."
        ),
        "headers": RETRY_AFTER_HEADER,
    },
}


@app.get("/")
def home():
    return {
        "message": "Banking AI Assistant is running!"
    }


@app.post("/chat", responses=CHAT_RESPONSES)
def chat(
    request: ChatRequest,
    customer_id: Annotated[str, Depends(get_current_customer_id)],
    conversation_store: Annotated[
        ConversationStoreProtocol, Depends(get_conversation_store)
    ],
    key: Annotated[str | None, Depends(get_idempotency_key)],
):

    # Identity comes from the verified token only. It goes to the tool executor
    # and is never sent to the model.
    ctx = RequestContext(
        customer_id=customer_id,
        session_id=request.session_id,
        request_id=uuid.uuid4().hex,
    )

    conversations = conversation_store.for_customer(ctx.customer_id)
    idempotency = None
    if key is not None:
        idempotency = idempotency_key(
            "POST /chat", ctx.customer_id, key, request.model_dump()
        )

    try:
        with conversations.turn(ctx.session_id, ctx.request_id, idempotency) as turn:
            reply = run_turn(
                turn.history,
                request.message,
                ToolExecutor(ctx, banking_service),
                # Tool calls are audited even if the turn fails later.
                record_round=turn.record_tool_calls,
            )

            # Save the exchange only after success, so a failed request never
            # leaves an unanswered user message in the session.
            turn.complete(request.message, reply)

    except AlreadyAnsweredError as answered:
        logger.info("Saved reply returned: request_id=%s", ctx.request_id)
        return JSONResponse(
            {"reply": answered.reply}, headers={"Idempotency-Replayed": "true"}
        )

    except IdempotencyKeyReusedError:
        logger.warning("Idempotency key reused: request_id=%s", ctx.request_id)
        return error_response(
            409,
            "IDEMPOTENCY_KEY_REUSED",
            "This Idempotency-Key was already used for a different request. "
            "Use a new key for a new message.",
        )

    except ConversationBusyError:
        logger.warning("Conversation busy: request_id=%s", ctx.request_id)
        return error_response(
            409,
            "CONVERSATION_BUSY",
            "Your previous message is still being processed. "
            "Please wait for the reply and try again.",
        )

    except StoreUnavailableError as exc:
        logger.error(
            "Conversation store failed: error=%s request_id=%s", exc, ctx.request_id
        )
        return error_response(
            503,
            "STORAGE_UNAVAILABLE",
            "The assistant is temporarily unavailable. Please try again shortly.",
            UNAVAILABLE_RETRY_AFTER_SECONDS,
        )

    except TurnLostError:
        logger.warning("Turn taken over: request_id=%s", ctx.request_id)
        return error_response(
            503,
            "AI_SERVICE_TIMEOUT",
            "The assistant took too long to respond. Please try again.",
            UNAVAILABLE_RETRY_AFTER_SECONDS,
        )

    # Log only the provider's code/status: never the prompt, the customer's
    # message, the session_id, or the raw provider error text.
    except errors.ClientError as exc:
        if exc.code == 429:
            logger.warning(
                "Gemini quota/rate limit: code=%s status=%s",
                exc.code,
                exc.status,
            )
            return error_response(
                503,
                "AI_SERVICE_BUSY",
                "The assistant is busy right now. Please try again in a minute.",
                QUOTA_RETRY_AFTER_SECONDS,
            )

        # 400/401/403/404 mean our request or configuration is wrong.
        # Retrying will not help, so no Retry-After.
        logger.error(
            "Gemini rejected request: code=%s status=%s",
            exc.code,
            exc.status,
        )
        return error_response(
            502,
            "AI_SERVICE_ERROR",
            "The assistant could not process your request. Please try again later.",
        )

    except errors.ServerError as exc:
        logger.warning(
            "Gemini server error: code=%s status=%s",
            exc.code,
            exc.status,
        )
        return error_response(
            503,
            "AI_SERVICE_UNAVAILABLE",
            "The assistant is temporarily unavailable. Please try again shortly.",
            UNAVAILABLE_RETRY_AFTER_SECONDS,
        )

    except errors.APIError as exc:
        logger.error(
            "Gemini unexpected API error: code=%s status=%s",
            exc.code,
            exc.status,
        )
        return error_response(
            502,
            "AI_SERVICE_ERROR",
            "The assistant could not process your request. Please try again later.",
        )

    # These carry only the name of the original error, so they are safe to log.
    except ProviderTimeout as exc:
        logger.warning("Gemini request timed out: %s", exc)
        return error_response(
            503,
            "AI_SERVICE_TIMEOUT",
            "The assistant took too long to respond. Please try again.",
            UNAVAILABLE_RETRY_AFTER_SECONDS,
        )

    except ProviderConnectionError as exc:
        logger.warning("Gemini network error: %s", exc)
        return error_response(
            503,
            "AI_SERVICE_UNAVAILABLE",
            "The assistant is temporarily unavailable. Please try again shortly.",
            UNAVAILABLE_RETRY_AFTER_SECONDS,
        )

    except ProviderInvalidResponse as exc:
        logger.error("Gemini returned an unreadable response: %s", exc)
        return error_response(
            502,
            "AI_SERVICE_ERROR",
            "The assistant could not process your request. Please try again later.",
        )

    # ReplyBlocked first: it is a kind of ReplyIncomplete.
    except ReplyBlocked as exc:
        logger.warning("Gemini blocked the reply: reason=%s", exc)
        return error_response(
            502,
            "AI_RESPONSE_BLOCKED",
            "The assistant cannot answer this message. Please rephrase it.",
        )

    except ReplyIncomplete as exc:
        logger.warning("Gemini did not finish the reply: reason=%s", exc)
        return error_response(
            502,
            "AI_RESPONSE_INCOMPLETE",
            "The assistant could not finish its answer. "
            "Please try again or ask a simpler question.",
        )

    except EmptyModelReply:
        logger.error("Gemini returned an empty response")
        return error_response(
            502,
            "AI_SERVICE_ERROR",
            "The assistant could not process your request. Please try again later.",
        )

    return {
        "reply": reply
    }

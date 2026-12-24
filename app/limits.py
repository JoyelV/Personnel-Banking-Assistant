"""Limits on what a client may send."""

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_MESSAGE_CHARS = 4_000

# Letters, digits, "_" and "-": enough for a UUID or any common ID format.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"

# Larger than any valid /chat body. JSON can spend 12 bytes on one character
# (an escaped emoji), so the longest message needs 48,000 bytes.
MAX_BODY_BYTES = 64 * 1024


class BodySizeLimitMiddleware:
    """Refuse a request body over the limit without reading the rest of it.

    FastAPI reads the whole body before it runs authentication or validation,
    so this has to happen first, for anonymous requests too. At most the limit
    plus one network chunk is ever held.

    Starlette's own RequestBodyLimitMiddleware is not used because it answers
    a declared oversize in plain text, not in this API's error format.
    """

    def __init__(self, app: ASGIApp, max_bytes: int, rejection: ASGIApp):
        self._app = app
        self._max_bytes = max_bytes
        self._rejection = rejection

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        # A client that declares too much is refused before sending any of it.
        # Length first: int() raises on a number thousands of digits long.
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdecimal() and (
            len(declared) > 18 or int(declared) > self._max_bytes
        ):
            await self._rejection(scope, receive, send)
            return

        # A chunked body declares nothing, so what arrives is counted.
        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] != "http.request":
                return  # The client disconnected; there is nobody to answer.

            body += message.get("body", b"")
            more_body = message.get("more_body", False)

            if len(body) > self._max_bytes:
                await self._rejection(scope, receive, send)
                return

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self._app(scope, replay, send)

"""Bearer-token authentication for the API.

The API only VERIFIES tokens. A trusted issuer signs them with a private key
this application never holds; here there is only the matching public key. So a
compromised API can read tokens but cannot create them.
"""

import logging
import os
import re
from pathlib import Path
from typing import Annotated, Mapping

import jwt
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from dotenv import load_dotenv
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

load_dotenv()

logger = logging.getLogger(__name__)

# Fixed here, never read from the token: letting the token's own "alg" header
# choose is what makes "alg: none" and RS256-to-HS256 forgeries possible.
ALGORITHM = "RS256"
MIN_RSA_KEY_BITS = 2048
REQUIRED_CLAIMS = ["exp", "iss", "aud", "sub"]

# Allowed clock difference between the issuer and this server.
CLOCK_SKEW_SECONDS = 30

# The subject becomes the customer ID: printable ASCII without spaces, up to
# the 255 characters OpenID Connect allows.
_SUBJECT = re.compile(r"[\x21-\x7e]{1,255}")


class AuthenticationError(Exception):
    """The request carries no valid token."""

    def __init__(self, reason: str, *, token_presented: bool):
        # The reason is for logs only and never contains token contents.
        super().__init__(reason)
        self.token_presented = token_presented


class TokenVerifier:
    def __init__(self, public_key: RSAPublicKey, issuer: str, audience: str):
        self._public_key = public_key
        self._issuer = issuer
        self._audience = audience

    def customer_id(self, token: str) -> str:
        """The customer this token was issued to, or AuthenticationError."""
        try:
            claims = jwt.decode(
                token,
                self._public_key,
                algorithms=[ALGORITHM],
                issuer=self._issuer,
                audience=self._audience,
                leeway=CLOCK_SKEW_SECONDS,
                options={"require": REQUIRED_CLAIMS},
            )
        except jwt.PyJWTError as exc:
            # The class name only: PyJWT messages can quote token contents.
            raise AuthenticationError(
                type(exc).__name__, token_presented=True
            ) from None

        subject = claims["sub"]
        if not _SUBJECT.fullmatch(subject):
            raise AuthenticationError("InvalidSubject", token_presented=True)

        return subject


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()

    if not value:
        raise RuntimeError(f"{name} is not configured")

    return value


def load_verifier(env: Mapping[str, str]) -> TokenVerifier:
    """Build the verifier, or refuse to start. Errors never quote the key."""
    issuer = _required(env, "JWT_ISSUER")
    audience = _required(env, "JWT_AUDIENCE")
    key_path = _required(env, "JWT_PUBLIC_KEY_PATH")

    try:
        pem = Path(key_path).read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"JWT_PUBLIC_KEY_PATH cannot be read: {type(exc).__name__}"
        ) from None

    if b"PRIVATE KEY" in pem:
        raise RuntimeError(
            "JWT_PUBLIC_KEY_PATH points to a private key. "
            "This API must only ever hold the public key."
        )

    try:
        public_key = load_pem_public_key(pem)
    except (ValueError, UnsupportedAlgorithm):
        raise RuntimeError("JWT_PUBLIC_KEY_PATH is not a PEM public key") from None

    if not isinstance(public_key, RSAPublicKey) or public_key.key_size < MIN_RSA_KEY_BITS:
        raise RuntimeError(
            f"JWT_PUBLIC_KEY_PATH must be an RSA key of at least {MIN_RSA_KEY_BITS} bits"
        )

    return TokenVerifier(public_key, issuer, audience)


# Loaded at import, so the app cannot start without valid configuration.
verifier = load_verifier(os.environ)

# auto_error=False: this module raises its own error, so every failure uses
# the API's standard error body.
_bearer = HTTPBearer(
    auto_error=False,
    bearerFormat="JWT",
    description="Access token from the configured issuer.",
)


# async on purpose: verification is quick CPU work, and on the event loop it
# does not need one of the worker threads that slow /chat calls can occupy.
async def get_current_customer_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """The authenticated customer. The only source of customer identity."""
    try:
        if credentials is None:
            raise AuthenticationError("NoBearerToken", token_presented=False)

        return verifier.customer_id(credentials.credentials)
    except AuthenticationError as exc:
        logger.warning("Authentication failed: %s", exc)
        raise

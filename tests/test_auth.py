"""Token verification: who gets in, who does not, and what is revealed."""

import base64
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from fastapi.testclient import TestClient

from app import auth, main
from tests.fakes import (
    AUDIENCE,
    CUSTOMER_MESSAGE,
    ISSUER,
    ISSUER_KEY,
    ISSUER_PUBLIC_PEM,
    SESSION_ID,
    FakeBankingService,
    auth_headers,
    function_call_response,
    text_response,
    token_claims,
)
from tests.fakes import own_conversations as store

ROOT = Path(__file__).resolve().parent.parent
ATTACKER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
CHAT_BODY = {"session_id": SESSION_ID, "message": CUSTOMER_MESSAGE}


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def signed(claims=None, *, key=ISSUER_KEY, algorithm="RS256", headers=None) -> str:
    return jwt.encode(claims or token_claims(), key, algorithm=algorithm, headers=headers)


def signed_payload(payload: bytes) -> str:
    """The issuer's real signature over arbitrary bytes PyJWT would not encode."""
    signing_input = f"{b64(b'{"alg":"RS256","typ":"JWT"}')}.{b64(payload)}"
    signature = jwt.get_algorithm_by_name("RS256").sign(signing_input.encode(), ISSUER_KEY)
    return f"{signing_input}.{b64(signature)}"


def unsigned(alg: str) -> str:
    header = json.dumps({"alg": alg, "typ": "JWT"}).encode()
    return f"{b64(header)}.{b64(json.dumps(token_claims()).encode())}."


def hmac_with_public_key() -> str:
    """Algorithm confusion: the public key used as an HMAC secret."""
    signing_input = unsigned("HS256").rstrip(".")
    digest = hmac.new(ISSUER_PUBLIC_PEM, signing_input.encode(), hashlib.sha256)
    return f"{signing_input}.{b64(digest.digest())}"


def with_payload_swapped() -> str:
    """A genuine token whose subject was edited after signing."""
    header, _, signature = signed().split(".")
    payload = b64(json.dumps(token_claims("CUST002")).encode())
    return f"{header}.{payload}.{signature}"


def attacker_key_in_header() -> str:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(ATTACKER_KEY.public_key()))
    return signed(key=ATTACKER_KEY, headers={"jwk": jwk, "kid": "../../attacker"})


def raw_claims(**changes) -> bytes:
    return json.dumps({**token_claims(), **changes}).encode()


INVALID_TOKENS = {
    "garbage": lambda: "garbage",
    "three-empty-parts": lambda: "..",
    "not-base64": lambda: "a.b.c",
    # Signature and algorithm
    "signed-by-another-key": lambda: signed(key=ATTACKER_KEY),
    "attacker-key-in-header": attacker_key_in_header,
    "payload-edited": with_payload_swapped,
    "signature-removed": lambda: signed().rsplit(".", 1)[0] + ".",
    "alg-none": lambda: unsigned("none"),
    "alg-None": lambda: unsigned("None"),
    "alg-hs256-with-public-key": hmac_with_public_key,
    "alg-rs512-right-key": lambda: signed(algorithm="RS512"),
    "alg-ps256-right-key": lambda: signed(algorithm="PS256"),
    "alg-es256": lambda: signed(
        key=ec.generate_private_key(ec.SECP256R1()), algorithm="ES256"
    ),
    # Times
    "expired": lambda: signed(token_claims(exp=int(time.time()) - 60)),
    "not-yet-valid": lambda: signed(token_claims(nbf=int(time.time()) + 300)),
    "issued-in-the-future": lambda: signed(token_claims(iat=int(time.time()) + 300)),
    "exp-not-a-number": lambda: signed_payload(raw_claims(exp="soon")),
    "exp-infinite": lambda: signed_payload(raw_claims(exp=float("inf"))),
    "exp-nan": lambda: signed_payload(raw_claims(exp=float("nan"))),
    # Issuer and audience
    "wrong-issuer": lambda: signed(token_claims(iss="https://evil.test")),
    "issuer-prefix": lambda: signed(token_claims(iss=ISSUER + "/")),
    "wrong-audience": lambda: signed(token_claims(aud="another-api")),
    "audience-list-without-us": lambda: signed(token_claims(aud=["a", "b"])),
    # Missing claims
    **{
        f"missing-{name}": lambda name=name: signed(token_claims(**{name: None}))
        for name in ("exp", "iss", "aud", "sub")
    },
    # Subjects that must never become a customer ID
    "sub-null": lambda: signed_payload(raw_claims(sub=None)),
    "sub-empty": lambda: signed_payload(raw_claims(sub="")),
    "sub-spaces": lambda: signed_payload(raw_claims(sub="   ")),
    "sub-newline": lambda: signed_payload(raw_claims(sub="CUST001\n")),
    "sub-number": lambda: signed_payload(raw_claims(sub=1)),
    "sub-list": lambda: signed_payload(raw_claims(sub=["CUST001"])),
    "sub-too-long": lambda: signed_payload(raw_claims(sub="x" * 256)),
    # Payloads that are not a claims object
    "payload-list": lambda: signed_payload(b"[]"),
    "payload-not-json": lambda: signed_payload(b"not json"),
}


@pytest.fixture
def anonymous():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def banking_spy(monkeypatch):
    spy = FakeBankingService()
    monkeypatch.setattr(main, "banking_service", spy)
    return spy


def assert_refused(response, fake_gemini, banking_spy, challenge):
    assert response.status_code == 401
    assert response.json() == {
        "error": {
            "code": "UNAUTHENTICATED",
            "message": "A valid access token is required.",
        }
    }
    assert response.headers["www-authenticate"] == challenge
    main.ErrorResponse.model_validate(response.json())

    # Refused before anything happened: no model cost, no data, no state.
    assert fake_gemini.calls == []
    assert banking_spy.customer_ids == []
    assert store.session_ids() == set()


@pytest.mark.parametrize("make_token", INVALID_TOKENS.values(), ids=INVALID_TOKENS.keys())
def test_invalid_token_is_refused(
    anonymous, fake_gemini, banking_spy, all_logs, make_token
):
    token = make_token()

    response = anonymous.post(
        "/chat", json=CHAT_BODY, headers={"Authorization": f"Bearer {token}"}
    )

    assert_refused(response, fake_gemini, banking_spy, 'Bearer error="invalid_token"')
    assert "Authentication failed" in all_logs.text
    assert token not in all_logs.text


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-header"),
        pytest.param({"Authorization": ""}, id="empty-header"),
        pytest.param({"Authorization": "Bearer"}, id="no-token"),
        pytest.param({"Authorization": "Basic Q1VTVDAwMTpwYXNz"}, id="basic"),
        pytest.param({"X-Customer-Id": "CUST001"}, id="customer-id-header"),
        pytest.param({"Cookie": "access_token=x; customer_id=CUST001"}, id="cookie"),
    ],
)
def test_request_without_a_bearer_token_is_refused(
    anonymous, fake_gemini, banking_spy, headers
):
    response = anonymous.post("/chat", json=CHAT_BODY, headers=headers)

    assert_refused(response, fake_gemini, banking_spy, "Bearer")


def test_token_outside_the_authorization_header_is_ignored(
    anonymous, fake_gemini, banking_spy
):
    token = signed()

    response = anonymous.post(
        f"/chat?access_token={token}", json={**CHAT_BODY, "access_token": token}
    )

    assert_refused(response, fake_gemini, banking_spy, "Bearer")


def test_authentication_comes_before_body_validation(anonymous, fake_gemini, banking_spy):
    response = anonymous.post("/chat", json={})

    assert_refused(response, fake_gemini, banking_spy, "Bearer")


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(dict, id="plain"),
        pytest.param(lambda: {"aud": ["other-api", AUDIENCE]}, id="audience-list-with-us"),
        pytest.param(lambda: {"iat": None}, id="iat-is-optional"),
        pytest.param(lambda: {"exp": int(time.time()) - 5}, id="expired-within-clock-skew"),
    ],
)
def test_valid_token_is_accepted(changes):
    token = signed(token_claims(**changes()))

    assert auth.verifier.customer_id(token) == "CUST001"


def test_request_cannot_override_the_token_identity(anonymous, fake_gemini, banking_spy):
    fake_gemini.script(
        function_call_response(("get_my_account_balance", {})), text_response("ok")
    )

    response = anonymous.post(
        "/chat?customer_id=CUST001",
        json={**CHAT_BODY, "customer_id": "CUST001", "sub": "CUST001"},
        headers={**auth_headers("CUST002"), "X-Customer-Id": "CUST001"},
    )

    assert response.status_code == 200
    assert banking_spy.customer_ids == ["CUST002"]
    assert store.session_ids() == set()  # store is CUST001's view


def test_successful_request_never_logs_or_sends_the_token(anonymous, fake_gemini, all_logs):
    fake_gemini.returns("ok")
    headers = auth_headers("CUST-SENTINEL-55")

    response = anonymous.post("/chat", json=CHAT_BODY, headers=headers)

    assert response.status_code == 200
    token = headers["Authorization"].removeprefix("Bearer ")
    sent = str(fake_gemini.calls)
    for secret in (token, "CUST-SENTINEL-55"):
        assert secret not in all_logs.text
        assert secret not in sent
        assert secret not in response.text


def test_claims_are_not_logged_when_a_token_is_refused(anonymous, all_logs):
    claims = token_claims("CUST-SENTINEL-55", iss="https://issuer-SENTINEL.test")

    anonymous.post(
        "/chat", json=CHAT_BODY,
        headers={"Authorization": f"Bearer {signed(claims)}"},
    )

    assert "Authentication failed: InvalidIssuerError" in all_logs.text
    assert "SENTINEL" not in all_logs.text


def test_openapi_marks_chat_as_requiring_a_bearer_token(client):
    spec = client.get("/openapi.json").json()

    assert spec["paths"]["/chat"]["post"]["security"] == [{"HTTPBearer": []}]
    assert spec["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"


# --- Configuration: the app must fail closed ---


def public_pem(key) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )


def private_pem(key) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


@pytest.fixture
def key_dir():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.fixture
def settings(key_dir):
    path = key_dir / "public.pem"
    path.write_bytes(ISSUER_PUBLIC_PEM)
    return {
        "JWT_ISSUER": ISSUER,
        "JWT_AUDIENCE": AUDIENCE,
        "JWT_PUBLIC_KEY_PATH": str(path),
    }


def test_complete_configuration_loads(settings):
    assert auth.load_verifier(settings).customer_id(signed()) == "CUST001"


@pytest.mark.parametrize("name", ["JWT_ISSUER", "JWT_AUDIENCE", "JWT_PUBLIC_KEY_PATH"])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_missing_setting_is_refused(settings, name, value):
    del settings[name]
    if value is not None:
        settings[name] = value

    with pytest.raises(RuntimeError, match=f"{name} is not configured"):
        auth.load_verifier(settings)


@pytest.mark.parametrize(
    "content, message",
    [
        pytest.param(lambda: b"", "not a PEM public key", id="empty"),
        pytest.param(lambda: b"SENTINEL", "not a PEM public key", id="garbage"),
        pytest.param(lambda: private_pem(ATTACKER_KEY), "private key", id="private-key"),
        pytest.param(
            lambda: public_pem(ec.generate_private_key(ec.SECP256R1())),
            "RSA key of at least 2048", id="not-rsa",
        ),
        pytest.param(
            lambda: public_pem(rsa.generate_private_key(65537, 1024)),
            "RSA key of at least 2048", id="rsa-too-small",
        ),
    ],
)
def test_unusable_key_is_refused(settings, content, message):
    pem = content()
    Path(settings["JWT_PUBLIC_KEY_PATH"]).write_bytes(pem)

    with pytest.raises(RuntimeError, match=message) as caught:
        auth.load_verifier(settings)

    assert "SENTINEL" not in str(caught.value)
    assert "BEGIN" not in str(caught.value)


def test_missing_key_file_is_refused(settings, key_dir):
    settings["JWT_PUBLIC_KEY_PATH"] = str(key_dir / "nothing.pem")

    with pytest.raises(RuntimeError, match="cannot be read: FileNotFoundError"):
        auth.load_verifier(settings)


def test_app_does_not_start_without_jwt_settings():
    # Blank, not removed: load_dotenv() would fill a removed one from .env.
    env = {**os.environ, "JWT_PUBLIC_KEY_PATH": ""}

    result = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
    )

    assert result.returncode != 0
    assert "JWT_PUBLIC_KEY_PATH is not configured" in result.stderr


# --- Tokens are issued outside the API ---


def test_api_code_cannot_issue_tokens():
    for path in (ROOT / "app").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(
            r"jwt\.encode|load_\w*private_key|generate_private_key|\bscripts\b|dev_token",
            source,
        ), path


def test_development_token_works_with_the_key_it_created(key_dir):
    env = {
        **os.environ,
        "JWT_ISSUER": ISSUER,
        "JWT_AUDIENCE": AUDIENCE,
        "JWT_PUBLIC_KEY_PATH": str(key_dir / ".dev-keys" / "public.pem"),
    }

    def run(*args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "dev_token.py"), *args],
            cwd=key_dir, env=env, capture_output=True, text=True, timeout=60,
        )

    assert run("keygen").returncode == 0
    token = run("token", "CUST002").stdout.strip()

    assert auth.load_verifier(env).customer_id(token) == "CUST002"
    # The app under test trusts another issuer key, so it must refuse it.
    with pytest.raises(auth.AuthenticationError):
        auth.verifier.customer_id(token)
    # An existing key is never silently replaced.
    assert run("keygen").returncode != 0

"""Local stand-in for a token issuer. DEVELOPMENT ONLY.

The API never imports this file and never holds the private key. A real
deployment uses tokens from its own issuer. Run from the project root:

    python scripts/dev_token.py keygen
    python scripts/dev_token.py token CUST001
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from dotenv import load_dotenv

KEY_DIR = Path(".dev-keys")
MAX_MINUTES = 60


def keygen(key_dir: Path) -> None:
    private_path = key_dir / "private.pem"

    if private_path.exists():
        sys.exit(f"{private_path} already exists; delete it first to replace it")

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_dir.mkdir(parents=True, exist_ok=True)
    # Created readable by the owner only (Windows ignores the mode).
    descriptor = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as file:
        file.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    (key_dir / "public.pem").write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    print(f"Created {private_path} and {key_dir / 'public.pem'}")


def token(key_dir: Path, customer_id: str, minutes: int) -> str:
    now = datetime.datetime.now(datetime.timezone.utc)

    return jwt.encode(
        {
            "iss": os.environ["JWT_ISSUER"],
            "aud": os.environ["JWT_AUDIENCE"],
            "sub": customer_id,
            "iat": now,
            "exp": now + datetime.timedelta(minutes=minutes),
        },
        (key_dir / "private.pem").read_bytes(),
        algorithm="RS256",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Development tokens only.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("keygen", help="create a development key pair")
    token_parser = commands.add_parser("token", help="print a token")
    token_parser.add_argument("customer_id")
    token_parser.add_argument(
        "--minutes", type=int, default=15, choices=range(1, MAX_MINUTES + 1),
        metavar=f"1-{MAX_MINUTES}",
    )
    args = parser.parse_args()

    load_dotenv()

    if args.command == "keygen":
        keygen(KEY_DIR)
    else:
        print(token(KEY_DIR, args.customer_id, args.minutes))


if __name__ == "__main__":
    main()

"""Fail if a secret or a private file was ever committed.

Reads every file version reachable from HEAD, because deleting a secret in a
later commit does not remove it from history. Prints where a problem is, never
the value. Uses only the standard library. Run it before pushing:

    python scripts/check_secrets.py
"""

import re
import subprocess
import sys
from pathlib import PurePosixPath

PRIVATE_FILES = re.compile(r"\.env(\..+)?|.+\.(pem|key|p12|pfx)", re.IGNORECASE)
ALLOWED_FILES = {".env.example"}

SECRET_PATTERNS = {
    "private key": rb"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "Google API key": rb"\bAIza[0-9A-Za-z_-]{35}",
    "Google auth key": rb"\bAQ\.[0-9A-Za-z_-]{30,}",
    "JSON Web Token": rb"\beyJ[0-9A-Za-z_-]{10,}\.eyJ[0-9A-Za-z_-]{10,}\.",
    "GitHub token": rb"\bgh[pousr]_[0-9A-Za-z]{36}|\bgithub_pat_[0-9A-Za-z_]{60,}",
    "AWS access key": rb"\bAKIA[0-9A-Z]{16}\b",
}


def git(*args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args], input=stdin, capture_output=True, check=True
    ).stdout


def committed_files() -> list[tuple[str, str]]:
    """(object ID, path) of every object reachable from HEAD."""
    lines = git("rev-list", "--objects", "HEAD").decode("utf-8", "replace")
    return [
        (object_id, path)
        for object_id, _, path in (line.partition(" ") for line in lines.splitlines())
        if path
    ]


def contents(object_ids: list[str]):
    """Yield (object ID, content) for the files; directories are skipped."""
    output = git("cat-file", "--batch", stdin="\n".join(object_ids).encode())
    position = 0

    while position < len(output):
        end = output.index(b"\n", position)
        object_id, kind, size = output[position:end].split()
        start, position = end + 1, end + 1 + int(size) + 1
        if kind == b"blob":
            yield object_id.decode(), output[start : position - 1]


def find_problems() -> list[str]:
    files = committed_files()
    paths = dict(files)
    problems = []

    for object_id, path in files:
        name = PurePosixPath(path).name
        if PRIVATE_FILES.fullmatch(name) and name not in ALLOWED_FILES:
            problems.append(f"{path}: private file (object {object_id[:10]})")

    for object_id, content in contents(list(paths)):
        for label, pattern in SECRET_PATTERNS.items():
            for match in re.finditer(pattern, content):
                line = content.count(b"\n", 0, match.start()) + 1
                problems.append(
                    f"{paths[object_id]}:{line}: {label} (object {object_id[:10]})"
                )

    return sorted(set(problems))


def main() -> None:
    if git("rev-parse", "--is-shallow-repository").strip() == b"true":
        sys.exit("This is a shallow clone, so the history cannot be checked.")

    problems = find_problems()

    if problems:
        print("Secrets or private files are committed (values not shown):")
        print("\n".join(f"  {problem}" for problem in problems))
        print("Revoke each secret first. Then remove it from history, not only from HEAD.")
        sys.exit(1)

    print("No secrets or private files found in the history of HEAD.")


if __name__ == "__main__":
    main()

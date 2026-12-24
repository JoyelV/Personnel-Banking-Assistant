"""The scripts CI relies on: they must fail when they should, and stay quiet
about the values they find."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"

# Built from pieces, so this file does not trip the check it tests.
FAKE_SECRETS = {
    "private key": "-----BEGIN RSA " + "PRIVATE KEY-----",
    "Google API key": "AIza" + "S" * 35,
    "Google auth key": "AQ." + "S" * 40,
    "JSON Web Token": "eyJ" + "S" * 20 + ".eyJ" + "S" * 20 + ".sig",
    "GitHub token": "ghp_" + "S" * 36,
    "AWS access key": "AKIA" + "S" * 16,
}


class Repository:
    def __init__(self, path: Path):
        self.path = path
        self.git("init", "-q")

    def git(self, *args):
        subprocess.run(
            ["git", "-c", "user.name=test", "-c", "user.email=test@example.test",
             "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
            cwd=self.path, check=True, capture_output=True,
        )

    def commit(self, name: str, content: str = "content\n"):
        file = self.path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
        self.git("add", "-f", "--", name)
        self.git("commit", "-q", "-m", "change")

    def check(self):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "check_secrets.py")],
            cwd=self.path, capture_output=True, text=True, timeout=60,
        )


@pytest.fixture
def repository(monkeypatch):
    # Git hooks set these; they would redirect the commands to the real repo.
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    with tempfile.TemporaryDirectory() as directory:
        yield Repository(Path(directory))


def test_clean_repository_passes(repository):
    repository.commit(".env.example", "GEMINI_API_KEY=your_gemini_api_key_here\n")
    repository.commit("docs/a file.md", "Authorization: Bearer <token>\n")

    result = repository.check()

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("label, secret", FAKE_SECRETS.items(), ids=FAKE_SECRETS.keys())
def test_committed_secret_is_located_but_never_printed(repository, label, secret):
    repository.commit("app/settings.py", f"first line\nKEY = '{secret}'\n")

    result = repository.check()

    assert result.returncode == 1
    assert f"app/settings.py:2: {label}" in result.stdout
    assert secret not in result.stdout + result.stderr


@pytest.mark.parametrize("name", [".env", "app/.env.local", "keys/private.pem", "server.KEY"])
def test_committed_private_file_is_refused(repository, name):
    repository.commit(name)

    result = repository.check()

    assert result.returncode == 1
    assert f"{name}: private file" in result.stdout


def test_secret_deleted_in_a_later_commit_is_still_found(repository):
    repository.commit("notes.txt", FAKE_SECRETS["Google API key"])
    repository.commit("notes.txt", "removed\n")

    result = repository.check()

    assert result.returncode == 1
    assert "notes.txt:1: Google API key" in result.stdout


# --- Test summary ---


def summarise(report: str | None) -> str:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "junit.xml"
        if report is not None:
            path.write_text(report, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPTS / "test_summary.py"), str(path)],
            capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_summary_of_a_passing_run():
    text = summarise(
        '<testsuites><testsuite tests="3" failures="0" errors="0" skipped="1" '
        'time="1.25"><testcase classname="tests.a" name="b"/></testsuite></testsuites>'
    )

    assert "Tests passed" in text
    assert "| 2 | 0 | 0 | 1 | 1.2 s |" in text


def test_summary_names_each_failed_test():
    text = summarise(
        '<testsuites><testsuite tests="3" failures="1" errors="1" skipped="0" time="1">'
        '<testcase classname="tests.a" name="one"><failure message="assert 1 == 2&#10;more"/></testcase>'
        '<testcase classname="tests.a" name="two"><error message="```boom"/></testcase>'
        '<testcase classname="tests.a" name="fine"/></testsuite></testsuites>'
    )

    assert "Tests failed" in text
    assert "tests.a::one\n    assert 1 == 2\n" in text
    assert "tests.a::two\n    '''boom\n" in text
    assert "fine" not in text


def test_summary_without_a_report_says_so():
    assert "Tests did not run" in summarise(None)

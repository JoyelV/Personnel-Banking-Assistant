"""app/database.py: an incomplete or redirected address must be refused.

Nothing here opens a connection."""

import pytest

from app.database import DatabaseConfigurationError, database_url

VALID = "postgresql://banking_owner:s3cret@db.example.test:6543/banking"


def read(url, **environment):
    return database_url("SOME_URL", {"SOME_URL": url, **environment})


def test_complete_url_is_accepted():
    url = read(VALID + "?sslmode=verify-full")

    assert (url.host, url.port, url.database, url.username) == (
        "db.example.test", 6543, "banking", "banking_owner",
    )
    assert url.drivername == "postgresql+psycopg"


@pytest.mark.parametrize(
    "url, problem",
    [
        ("", "is not configured"),
        ("   ", "is not configured"),
        ("not a url s3cret", "is not a valid URL"),
        ("postgresql://u:s3cret@h:port/d", "is not a valid URL"),
        ("sqlite:///s3cret.db", "must start with"),
        ("postgresql+asyncpg://u:s3cret@h:1/d", "must start with"),
        # libpq would silently use 5432.
        ("postgresql://u:s3cret@h/d", "must include the port"),
        ("postgresql://u:s3cret@:6543/d", "exactly one host"),
        ("postgresql://u:s3cret@one,two:6543/d", "exactly one host"),
        ("postgresql://:s3cret@h:6543/d", "user name"),
        ("postgresql://u:s3cret@h:6543", "database name"),
        ("postgresql://u:s3cret@h:6543/host=other", "database name"),
        # These options override the address before them.
        ("postgresql://u:s3cret@h:6543/d?host=other", "these options"),
        ("postgresql://u:s3cret@h:6543/d?hostaddr=192.0.2.1", "these options"),
        ("postgresql://u:s3cret@h:6543/d?port=5432", "these options"),
        ("postgresql://u:s3cret@h:6543/d?service=other", "these options"),
    ],
)
def test_unsafe_url_is_refused_without_showing_it(url, problem):
    with pytest.raises(DatabaseConfigurationError, match=problem) as caught:
        read(url)

    assert "SOME_URL" in str(caught.value)
    assert "s3cret" not in str(caught.value)
    assert caught.value.__cause__ is None


def test_missing_variable_is_refused():
    with pytest.raises(DatabaseConfigurationError, match="SOME_URL is not configured"):
        database_url("SOME_URL", {})


@pytest.mark.parametrize("name", ["PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE"])
def test_variable_that_redirects_connections_is_refused(name):
    with pytest.raises(DatabaseConfigurationError, match=name):
        read(VALID, **{name: "192.0.2.1"})

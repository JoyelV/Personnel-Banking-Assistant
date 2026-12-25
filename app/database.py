"""PostgreSQL connection settings.

Every part of the address must be written out. libpq, the driver's C library,
fills in what is missing: no port becomes 5432, and PG* variables supply the
rest. A small mistake would then reach whatever server happens to be there.
"""

import re
from collections.abc import Mapping

from sqlalchemy import URL, make_url
from sqlalchemy.exc import ArgumentError

DRIVER = "postgresql+psycopg"

# These redirect a connection even when the URL is complete.
REDIRECTING_VARIABLES = ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE")

# Everything else is refused: "?host=" and "?port=" override the address.
ALLOWED_OPTIONS = {"sslmode", "sslrootcert"}

_HOST = re.compile(r"[A-Za-z0-9.:-]+")  # One host; libpq accepts a list.
_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")


class DatabaseConfigurationError(RuntimeError):
    """Names the setting and the problem, never the value: it has a password."""


def database_url(variable: str, environment: Mapping[str, str]) -> URL:
    """Read a complete database URL from one environment variable."""

    def refuse(problem: str) -> DatabaseConfigurationError:
        return DatabaseConfigurationError(f"{variable} {problem}")

    for name in REDIRECTING_VARIABLES:
        if name in environment:
            raise DatabaseConfigurationError(
                f"{name} is set. Unset it: it can redirect database connections."
            )

    text = environment.get(variable, "").strip()

    if not text:
        raise refuse("is not configured")

    try:
        url = make_url(text)
    except (ArgumentError, ValueError):
        raise refuse("is not a valid URL") from None  # The cause quotes the URL.

    if url.drivername not in ("postgresql", DRIVER):
        raise refuse("must start with postgresql://")

    if not url.host or not _HOST.fullmatch(url.host):
        raise refuse("must name exactly one host")

    if not url.port:
        raise refuse("must include the port")

    if not url.username or not _NAME.fullmatch(url.username):
        raise refuse("must include a valid user name")

    if not url.database or not _NAME.fullmatch(url.database):
        raise refuse("must include a valid database name")

    if not set(url.query) <= ALLOWED_OPTIONS:
        raise refuse(f"may only have these options: {', '.join(sorted(ALLOWED_OPTIONS))}")

    return url.set(drivername=DRIVER)

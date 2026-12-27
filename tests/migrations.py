"""Runs the real Alembic commands against a disposable database."""

from pathlib import Path

from alembic import command
from alembic.config import Config

from tests.postgres import OWNER

ROOT = Path(__file__).resolve().parent.parent


def alembic_config() -> Config:
    return Config(ROOT / "alembic.ini")


def use_database(server, database: str, monkeypatch, role: str = OWNER) -> None:
    url = server.url(database, role).render_as_string(hide_password=False)
    monkeypatch.setenv("MIGRATION_DATABASE_URL", url)


def migrate(server, database: str, monkeypatch, revision: str = "head") -> None:
    use_database(server, database, monkeypatch)
    command.upgrade(alembic_config(), revision)

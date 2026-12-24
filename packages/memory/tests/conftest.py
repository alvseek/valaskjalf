"""Both engines, built from Munnin's real migration files.

Set MUNNIN_MIGRATIONS to the directory holding ``migrations`` and ``migrations_postgres``.
MEMORY_TEST_POSTGRES_DSN names a disposable database: its schema is dropped before each test,
so any database whose name does not start with ``pagination_qa_`` is refused.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from valaskjalf_memory.entities import Agent
from valaskjalf_memory.sqlite_memory import SqliteMemoryView

ACCOUNTS = ("alvi", "bob")


def _migrations(folder: str) -> list[str]:
    root = os.environ.get("MUNNIN_MIGRATIONS")
    assert root, "set MUNNIN_MIGRATIONS to Munnin's data_entities directory"
    files = sorted((Path(root) / folder).glob("*.sql"))
    assert files, f"no migrations in {root}/{folder}"
    return [path.read_text(encoding="utf-8") for path in files]


class Store:
    """One migrated database with two accounts, each owning the agents meta and other."""

    def __init__(self, engine: str, target) -> None:
        self.engine, self.target = engine, target

    def memory(self, user_id: str = "alvi", **options):
        if self.engine == "sqlite":
            return SqliteMemoryView(self.target, user_id=user_id, **options)
        from valaskjalf_memory.postgres_memory import PostgresMemoryView

        return PostgresMemoryView(self.target, user_id=user_id, **options)

    def project(self, user_id: str = "alvi"):
        from valaskjalf_memory.postgres_project import PostgresProjectView

        return PostgresProjectView(self.target, user_id=user_id)

    def access(self):
        import valaskjalf_workspace_access as access

        kind = {"sqlite": "SqliteWorkspaceAccess", "postgres": "PostgresWorkspaceAccess"}
        return getattr(access, kind[self.engine])(self.target)

    def run(self, sql: str, params=()):
        """Execute one statement written with ``?`` markers and return any rows."""
        if self.engine == "sqlite":
            with closing(sqlite3.connect(self.target)) as conn, conn:
                return conn.execute(sql, params).fetchall()
        import psycopg

        with psycopg.connect(self.target) as conn:
            cur = conn.execute(sql.replace("?", "%s"), params)
            return cur.fetchall() if cur.description else []


def _postgres_dsn() -> str:
    dsn = os.environ.get("MEMORY_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("MEMORY_TEST_POSTGRES_DSN not set")
    return dsn


def _build(engine: str, tmp_path: Path) -> Store:
    if engine == "sqlite":
        store = Store(engine, tmp_path / "memory.db")
        with closing(sqlite3.connect(store.target)) as conn:
            for sql in _migrations("migrations"):
                conn.executescript(f"BEGIN;\n{sql}\nCOMMIT;")
    else:
        import psycopg

        store = Store(engine, _postgres_dsn())
        with psycopg.connect(store.target) as conn:
            name = conn.info.dbname
            assert name.startswith("pagination_qa_"), f"refusing to reset database {name!r}"
            conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
            for sql in _migrations("migrations_postgres"):
                conn.execute(sql)
    for user_id in ACCOUNTS:
        store.run(
            "INSERT INTO account (user_id, created_date) VALUES (?, ?)", (user_id, "2026-01-01")
        )
        for agent_id in ("meta", "other"):
            store.memory(user_id).upsert_agent(
                Agent(user_id=user_id, agent_id=agent_id, name=agent_id.title(), role="r")
            )
    return store


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path) -> Store:
    return _build(request.param, tmp_path)


@pytest.fixture
def pg_store(tmp_path) -> Store:
    return _build("postgres", tmp_path)


@pytest.fixture
def memory_repo(store):
    return store.memory()

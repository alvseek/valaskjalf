"""Operations the importer and exporter use. Both tools work on a SQLite file."""

import sqlite3
from contextlib import closing

import pytest

from valaskjalf_memory.entities import Agent, MemoryRecord, RecordType, SharedRecord
from valaskjalf_memory.sqlite_memory import SqliteMemoryView


@pytest.fixture
def file(tmp_path):
    from conftest import _build

    return _build("sqlite", tmp_path)


def fill(view, prefix):
    for uuid, extra in (("live", {}), ("gone", {"deleted_date": "x"}),
                        ("old", {"archived_date": "x"}), ("note", {"project": "p"})):
        view.insert(MemoryRecord(uuid=f"{prefix}-{uuid}", user_id="", agent_id="meta",
                                 record_type=RecordType.knowledge, full_content="walrus",
                                 tags=["t"], **extra))
    view.insert_shared(SharedRecord(uuid=f"{prefix}-shared", user_id="", full_content="walrus",
                                    record_type=RecordType.reasoning))


def test_purge_clears_one_workspace_and_its_search_index(file):
    alvi, bob = file.memory("alvi"), file.memory("bob")
    fill(alvi, "a")
    fill(bob, "b")
    assert alvi.purge() == 7  # four agent records, one shared record, two agents
    assert alvi.query(include_archived=True) == [] and alvi.list_agents() == []
    assert alvi.search("walrus") == [] and alvi.search_shared("walrus") == []
    assert len(bob.query(include_archived=True)) == 3 and len(bob.list_agents()) == 2
    alvi.upsert_agent(Agent(user_id="", agent_id="meta"))  # the account row is still there
    assert alvi.purge() == 1


def test_export_returns_rows_as_stored(file):
    fill(file.memory("alvi"), "a")
    fill(file.memory("bob"), "b")
    rows = file.memory("alvi").export_rows(("uuid", "tags", "record_type"))
    assert sorted(row["uuid"] for row in rows) == ["a-gone", "a-live", "a-note", "a-old"]
    assert rows[0]["tags"] == '["t"]' and rows[0]["record_type"] == "knowledge"
    with pytest.raises(ValueError, match="unknown columns"):
        file.memory("alvi").export_rows(("uuid; DROP TABLE agent",))


def test_a_view_without_prepare_never_creates_tables(tmp_path):
    path = tmp_path / "empty.db"
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        SqliteMemoryView(path, user_id="alvi").list_agents()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []


def test_reading_a_file_does_not_change_its_journal_mode(file):
    with closing(sqlite3.connect(file.target)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    file.memory("alvi").export_rows(("uuid",))
    with closing(sqlite3.connect(file.target)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    file.memory("alvi", prepare=lambda conn: None).list_agents()
    with closing(sqlite3.connect(file.target)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)

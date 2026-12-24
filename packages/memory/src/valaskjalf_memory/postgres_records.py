"""Record operations on an open PostgreSQL cursor.

Nothing here opens a connection or commits. A view combines these operations in one
transaction, so a failure part-way leaves the store unchanged.
"""

from __future__ import annotations

import json

import psycopg

from valaskjalf_memory.entities import MemoryRecord, SharedRecord
from valaskjalf_memory.errors import MissingAgent, RecordIdUnavailable
from valaskjalf_memory.references import (
    AmbiguousRecordReference,
    RecordCandidate,
    normalize_prefix,
    uuid_candidate,
)
from valaskjalf_memory.rows import COL, SHARED_COL, SHARED_TYPE_LABEL, TABLES, Row, now

AGENT_TABLE = "memory_record"
SHARED_TABLE = "shared_record"

# Written on insert, and left alone when an insert updates an existing row.
_KEPT = ("uuid", "user_id", "created_date")
_INSERT = {AGENT_TABLE: COL[1:], SHARED_TABLE: SHARED_COL[1:]}


#: A condition on the stored row: the deleted copy a moved project note left behind.
DELETED_NOTE = (
    "{table}.deleted_date IS NOT NULL AND {table}.record_type = 'knowledge' "
    "AND {table}.project IS NOT NULL"
)


def _upsert(
    cur: psycopg.Cursor, table: str, user_id: str, record: SharedRecord, replaces: str | None
) -> Row:
    """Insert a record, or update the row that already has its ID.

    Only a row of the same account is ever updated, and only when it also meets ``replaces``.
    Otherwise this raises ``RecordIdUnavailable`` and the caller's transaction is not committed.
    """
    created = record.created_date or now()
    values = {
        "uuid": record.uuid,
        "user_id": user_id,
        "agent_id": getattr(record, "agent_id", None),
        "record_type": record.record_type.value,
        "project": record.project,
        "title": record.title,
        "tags": json.dumps(record.tags or []),
        "created_date": created,
        "modified_date": record.modified_date or created,
        "archived_date": record.archived_date,
        "deleted_date": record.deleted_date,
        "full_content": record.full_content,
        "content_summary": record.content_summary,
    }
    columns = _INSERT[table]
    updates = ", ".join(f"{name}=excluded.{name}" for name in columns if name not in _KEPT)
    condition = f"{table}.user_id = excluded.user_id"
    if replaces is not None:
        condition += f" AND {replaces.format(table=table)}"
    cur.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(['%s'] * len(columns))}) "
        f"ON CONFLICT (uuid) DO UPDATE SET {updates} WHERE {condition}",
        [values[name] for name in columns],
    )
    if cur.rowcount == 0:
        raise RecordIdUnavailable(record.uuid)
    cur.execute(
        f"SELECT {TABLES[table]} FROM {table} WHERE uuid=%s AND user_id=%s",
        (record.uuid, user_id),
    )
    return cur.fetchone()


def upsert(
    cur: psycopg.Cursor, user_id: str, record: MemoryRecord, *, replaces: str | None = None
) -> Row:
    """Add one agent-owned record, or update it when this account already has its ID."""
    try:
        return _upsert(cur, AGENT_TABLE, user_id, record, replaces)
    except psycopg.errors.ForeignKeyViolation as exc:
        raise MissingAgent(record.agent_id) from exc


def upsert_shared(
    cur: psycopg.Cursor, user_id: str, record: SharedRecord, *, replaces: str | None = None
) -> Row:
    """Add one shared record, or update it when this account already has its ID."""
    try:
        return _upsert(cur, SHARED_TABLE, user_id, record, replaces)
    except psycopg.errors.CheckViolation as exc:
        raise ValueError(
            f"fleet-shared memory cannot be {record.record_type.value!r}: "
            f"it may only be {SHARED_TYPE_LABEL}. Memory of any other kind "
            "belongs to an agent — insert it with that agent's id instead."
        ) from exc
    except psycopg.errors.UniqueViolation as exc:
        raise ValueError(
            "this tenant already has a user profile: only one 'user_profile' "
            "record may exist per user, because awaken answers \"has anyone "
            "been asked yet\" with the presence of a row. Edit the existing "
            "record instead of inserting a second one."
        ) from exc


def mark_deleted(cur: psycopg.Cursor, table: str, user_id: str, uuid: str, when: str) -> None:
    """Mark one record deleted, keeping the first deletion date."""
    cur.execute(
        f"UPDATE {table} SET deleted_date = COALESCE(deleted_date, %s) "
        "WHERE uuid = %s AND user_id = %s",
        (when, uuid, user_id),
    )


def locate(
    cur: psycopg.Cursor, user_id: str, uuid: str, *, include_deleted: bool = False
) -> tuple[str, str] | None:
    """Resolve before accessing a body or mutating, scoped to the selected tenant."""
    exact: list[RecordCandidate] = []
    deleted_exact = False
    for table in TABLES:
        cur.execute(
            f"SELECT uuid, title, deleted_date FROM {table} WHERE uuid=%s AND user_id=%s",
            (uuid, user_id),
        )
        row = cur.fetchone()
        if row:
            if include_deleted or row["deleted_date"] is None:
                exact.append(RecordCandidate(table, row["uuid"], row["title"]))
            else:
                deleted_exact = True
    if len(exact) > 1:
        raise AmbiguousRecordReference(uuid, exact)
    if exact:
        return exact[0].table, exact[0].uuid
    if deleted_exact:
        return None
    prefix = normalize_prefix(uuid)
    tail = "" if include_deleted else " AND deleted_date IS NULL"
    candidates: list[RecordCandidate] = []
    for table in TABLES:
        cur.execute(
            f"SELECT uuid, title FROM {table} WHERE user_id=%s "
            f"AND lower(replace(uuid, '-', '')) LIKE %s{tail}",
            (user_id, prefix + "%"),
        )
        candidates.extend(
            candidate for row in cur.fetchall()
            if uuid_candidate(candidate := RecordCandidate(table, row["uuid"], row["title"]))
        )
    if len(candidates) > 1:
        raise AmbiguousRecordReference(uuid, candidates)
    return (candidates[0].table, candidates[0].uuid) if candidates else None

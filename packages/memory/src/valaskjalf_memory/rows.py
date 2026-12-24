"""Columns, row mapping and text edits shared by the PostgreSQL and SQLite code.

No database driver is imported here, so a SQLite-only install never needs psycopg.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from valaskjalf_memory.entities import (
    SHARED_RECORD_TYPES,
    Agent,
    MemoryRecord,
    RecordType,
    SearchHit,
    SharedRecord,
)
from valaskjalf_memory.references import RecordCandidate

#: A ``dict_row`` or a ``sqlite3.Row``: both answer ``row["name"]`` and ``row.keys()``.
Row = Mapping[str, Any]

# One source of truth for column order in both engines.
COL = (
    "id", "uuid", "user_id", "agent_id", "record_type", "project", "title",
    "tags", "created_date", "modified_date", "archived_date", "deleted_date",
    "full_content", "content_summary",
)
COLUMNS = ", ".join(COL)
SHARED_COL = tuple(c for c in COL if c != "agent_id")
SHARED_COLUMNS = ", ".join(SHARED_COL)
TABLES: dict[str, str] = {"memory_record": COLUMNS, "shared_record": SHARED_COLUMNS}
_SHARED_TYPE_NAMES = [f"{t.value!r}" for t in SHARED_RECORD_TYPES]
SHARED_TYPE_LABEL = (
    " or ".join(_SHARED_TYPE_NAMES)
    if len(_SHARED_TYPE_NAMES) < 3
    else f"{', '.join(_SHARED_TYPE_NAMES[:-1])} or {_SHARED_TYPE_NAMES[-1]}"
)
_AGENT_COL = ("user_id", "agent_id", "name", "role", "uuid", "created_date")
AGENT_COLUMNS = ", ".join(_AGENT_COL)
# The columns `set_fields` may write, and the only names its `clearing` accepts. The
# identity (uuid, record_type, agent_id), the lifecycle dates and the body are absent on
# purpose: each is owned by the operation that means it.
_METADATA_COLUMNS = ("title", "tags", "project", "content_summary")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def metadata_assignment(
    *,
    title: str | None,
    tags: Sequence[str] | None,
    project: str | None,
    content_summary: str | None,
    clearing: Sequence[str],
    placeholder: str,
) -> tuple[list[str], list[object]]:
    """The SET clause for one metadata write, and its params, in column order.
    ``placeholder`` is the engine's own parameter marker.

    Only the fields given are written, so ``None`` means "leave the stored value alone";
    ``clearing`` is the only route to NULL, because an empty string is still a value and
    for ``project`` that decides which corpus the row belongs to. Column names come from
    ``_METADATA_COLUMNS`` and never from the caller, which is what keeps the interpolation
    safe — the same discipline ``TABLES`` applies to table names."""
    unknown = [name for name in clearing if name not in _METADATA_COLUMNS]
    if unknown:
        raise ValueError(
            f"cannot clear {unknown}: clearing accepts only {list(_METADATA_COLUMNS)}"
        )
    values: dict[str, object] = {}
    if title is not None:
        values["title"] = title
    if tags is not None:
        values["tags"] = json.dumps(list(tags))
    if project is not None:
        values["project"] = project
    if content_summary is not None:
        values["content_summary"] = content_summary
    both = [name for name in clearing if name in values]
    if both:
        raise ValueError(
            f"{both} given a value and named in clearing: pass one or the other"
        )
    assignments = [f"{name}={placeholder}" for name in _METADATA_COLUMNS if name in values]
    params: list[object] = [values[name] for name in _METADATA_COLUMNS if name in values]
    cleared = set(clearing)
    assignments.extend(
        f"{name}=NULL" for name in _METADATA_COLUMNS if name not in values and name in cleared
    )
    if not assignments:
        raise ValueError("nothing to change: pass a field to set or a name to clear")
    return assignments, params


def apply_edit(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
    uuid: str,
    *,
    index: int | None = None,
) -> str:
    """One Edit-tool-parity string replace. Raises ``ValueError`` when absent/ambiguous."""
    where = f" (edit {index})" if index is not None else ""
    count = content.count(old_string)
    if count == 0:
        raise ValueError(f"old_string not found in record {uuid}{where}")
    if count > 1 and not replace_all:
        raise ValueError(
            f"old_string is ambiguous ({count} occurrences) in {uuid}{where}; "
            "pass replace_all=True to replace every occurrence"
        )
    return (
        content.replace(old_string, new_string)
        if replace_all
        else content.replace(old_string, new_string, 1)
    )


def row_candidate(table: str, row: Row) -> RecordCandidate:
    return RecordCandidate(table, row["uuid"], row["title"], row["deleted_date"] is not None)


def row_from(table: str, row: Row) -> SharedRecord:
    return row_to_record(row) if table == "memory_record" else row_to_shared(row)


def row_to_shared(row: Row) -> SharedRecord:
    return SharedRecord(
        id=row["id"],
        uuid=row["uuid"],
        user_id=row["user_id"],
        record_type=RecordType(row["record_type"]),
        project=row["project"],
        title=row["title"],
        tags=json.loads(row["tags"]) if row["tags"] else [],
        created_date=row["created_date"],
        modified_date=row["modified_date"],
        archived_date=row["archived_date"],
        deleted_date=row["deleted_date"],
        full_content=row["full_content"],
        content_summary=row["content_summary"],
    )


def row_to_hit(row: Row) -> SearchHit:
    """A search row as a hit projection — metadata plus the excerpt, never the body."""
    return SearchHit(
        uuid=row["uuid"],
        agent_id=row["agent_id"] if "agent_id" in row.keys() else None,
        record_type=RecordType(row["record_type"]),
        project=row["project"],
        title=row["title"],
        content_summary=row["content_summary"],
        tags=json.loads(row["tags"]) if row["tags"] else [],
        created_date=row["created_date"],
        modified_date=row["modified_date"],
        archived_date=row["archived_date"],
        snippet=row["snippet"] or "",
    )


def row_to_agent(row: Row) -> Agent:
    return Agent(
        user_id=row["user_id"],
        agent_id=row["agent_id"],
        name=row["name"],
        role=row["role"],
        uuid=row["uuid"],
        created_date=row["created_date"],
    )


def row_to_record(row: Row) -> MemoryRecord:
    return MemoryRecord(
        id=row["id"],
        uuid=row["uuid"],
        user_id=row["user_id"],
        agent_id=row["agent_id"],
        record_type=RecordType(row["record_type"]),
        project=row["project"],
        title=row["title"],
        tags=json.loads(row["tags"]) if row["tags"] else [],
        created_date=row["created_date"],
        modified_date=row["modified_date"],
        archived_date=row["archived_date"],
        deleted_date=row["deleted_date"],
        full_content=row["full_content"],
        content_summary=row["content_summary"],
    )

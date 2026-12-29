"""The project view over PostgreSQL: a project's notes, its map, search over the notes, and the
coding awakening's reads.

A project note is a ``knowledge`` record that carries a ``project``. A shared note is a row in
the shared table and a private one a row in the agent table, so moving a note between layers
means moving it between tables. IDs are matched whole here, never by prefix.

This view never creates or changes a table: the service that owns the migrations does that.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from valaskjalf_memory import postgres_records as records
from valaskjalf_memory import search
from valaskjalf_memory.entities import (
    EpisodeMetadata,
    GrepHit,
    MemoryRecord,
    RecordType,
    SearchHit,
    SharedRecord,
)
from valaskjalf_memory.postgres_records import AGENT_TABLE, SHARED_TABLE
from valaskjalf_memory.rows import TABLES, Row, now, row_from, row_to_record, row_to_shared
from valaskjalf_memory.search import (
    DEFAULT_LIMIT,
    Filters,
    Page,
    Source,
    find_query,
    grep_query,
)

#: The map's reserved title. A map is not a note, so every note read excludes it.
MAP_TITLE = "orientation-map"

_LIVE = "deleted_date IS NULL AND archived_date IS NULL"
_LAYER = {AGENT_TABLE: "agent", SHARED_TABLE: "shared"}


class PostgresProjectView:
    """One workspace's project notes, maps and awakening reads."""

    def __init__(self, dsn: str, *, user_id: str) -> None:
        self._dsn = dsn
        self._user_id = user_id

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection]:
        conn = psycopg.connect(self._dsn, row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- notes ---

    def list_shared_notes(self, *, project: str) -> Sequence[SharedRecord]:
        """The project's live shared notes, in title order."""
        return self._list_notes(SHARED_TABLE, project=project, agent_id=None)

    def list_agent_notes(self, *, project: str, agent_id: str) -> Sequence[SharedRecord]:
        """The project's live notes owned by one agent, in title order."""
        return self._list_notes(AGENT_TABLE, project=project, agent_id=agent_id)

    def _list_notes(
        self, table: str, *, project: str, agent_id: str | None
    ) -> list[SharedRecord]:
        where = ["user_id = %s", "record_type = %s", "project = %s", _LIVE, "title <> %s"]
        params: list[object] = [self._user_id, RecordType.knowledge.value, project, MAP_TITLE]
        if agent_id is not None:
            where.append("agent_id = %s")
            params.append(agent_id)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE {' AND '.join(where)} "
                "ORDER BY title, id",
                params,
            )
            return [row_from(table, row) for row in cur.fetchall()]

    def create_note(
        self,
        *,
        project: str,
        title: str,
        full_content: str,
        agent_id: str | None = None,
        content_summary: str | None = None,
        tags: Sequence[str] = (),
        created_date: str | None = None,
        modified_date: str | None = None,
    ) -> SharedRecord:
        """Add a note under a new ID: private when ``agent_id`` is given, shared otherwise.

        Two notes may carry one title. Raises ``MissingAgent`` for an unknown owner.
        """
        note = _knowledge(
            str(uuid4()),
            agent_id=agent_id,
            project=project,
            title=title,
            full_content=full_content,
            content_summary=content_summary,
            tags=list(tags),
            created_date=created_date,
            modified_date=modified_date,
        )
        with self._conn() as conn, conn.cursor() as cur:
            return self._write(cur, note)

    def promote_note(self, uuid: str) -> SharedRecord:
        """Move a private note to the shared layer, keeping its ID."""
        return self._move(uuid, target=SHARED_TABLE, agent_id=None)

    def demote_note(self, uuid: str, *, agent_id: str) -> SharedRecord:
        """Move a shared note to one agent's layer, keeping its ID."""
        return self._move(uuid, target=AGENT_TABLE, agent_id=agent_id)

    def _write(
        self, cur: psycopg.Cursor, note: SharedRecord, *, replaces: str | None = None
    ) -> SharedRecord:
        if isinstance(note, MemoryRecord):
            return row_to_record(records.upsert(cur, self._user_id, note, replaces=replaces))
        return row_to_shared(records.upsert_shared(cur, self._user_id, note, replaces=replaces))

    def _move(self, uuid: str, *, target: str, agent_id: str | None) -> SharedRecord:
        """Add the note to the target table and mark the original deleted, in one transaction.

        A note that was in the target layer before left a deleted copy there, which still holds
        the ID. That copy is reused. Any other record with the ID is refused.
        """
        with self._conn() as conn, conn.cursor() as cur:
            found = self._live_note(cur, uuid)
            if found is None:
                raise LookupError(f"no live context entry {uuid!r}")
            source, row = found
            if source == target:
                raise ValueError(
                    f"entry {uuid!r} already lives in the {_LAYER[target]} layer, so there is "
                    "nothing to move"
                )
            moved = now()
            note = self._write(
                cur,
                _knowledge(
                    uuid,
                    agent_id=agent_id,
                    project=row["project"],
                    title=row["title"],
                    full_content=row["full_content"],
                    content_summary=row["content_summary"],
                    tags=json.loads(row["tags"]) if row["tags"] else [],
                    created_date=row["created_date"],
                    modified_date=moved,
                ),
                replaces=records.DELETED_NOTE,
            )
            records.mark_deleted(cur, source, self._user_id, uuid, moved)
        return note

    def _live_note(self, cur: psycopg.Cursor, uuid: str) -> tuple[str, Row] | None:
        """The table and row of one live note, locked until the transaction ends.

        IDs are unique within a table and not across the two, so a note live in both is
        reported rather than picked from.
        """
        found: list[tuple[str, Row]] = []
        for table in TABLES:
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE user_id = %s AND uuid = %s "
                f"AND record_type = %s AND {_LIVE} AND title <> %s "
                "FOR UPDATE",
                (self._user_id, uuid, RecordType.knowledge.value, MAP_TITLE),
            )
            row = cur.fetchone()
            if row is not None:
                found.append((table, row))
        if len(found) > 1:
            raise ValueError(
                f"uuid {uuid!r} is held by a live entry in both layers, so the store cannot "
                "tell which one was meant"
            )
        return found[0] if found else None

    # --- search ---

    def find(
        self,
        text: str,
        *,
        filters: Filters | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> Page[SearchHit]:
        """Live notes matching some of the words, best match first, with the memory view's
        ranking. See ``_sources`` for which notes are read."""
        query = find_query(text, filters=filters, limit=limit)
        with self._conn() as conn:
            return search.find(conn, self._corpus(), self._sources(query.filters), query)

    def grep(
        self,
        pattern: str,
        *,
        case_sensitive: bool = False,
        filters: Filters | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> Page[GrepHit]:
        """Live notes matching a regular expression, newest change first, with the matching
        line. See ``search.grep`` for its limits and errors."""
        query = grep_query(pattern, case_sensitive=case_sensitive, filters=filters, limit=limit)
        with self._conn() as conn:
            return search.grep(conn, self._sources(query.filters), query)

    def _sources(self, filters: Filters) -> list[Source]:
        """The notes a search may show: this account's live notes, maps left out, as in the
        listings. Shared notes always; one agent's own notes only when that agent is named,
        so no search reaches another agent's notes. The project is the caller's filter, so
        it may be left out. Archived notes stay out whatever the filter says."""
        where = (
            f"user_id = %s AND record_type = %s AND project IS NOT NULL AND {_LIVE} "
            "AND title <> %s"
        )
        params = (self._user_id, RecordType.knowledge.value, MAP_TITLE)
        tables = [SHARED_TABLE] if filters.agent_id is None else [SHARED_TABLE, AGENT_TABLE]
        return [Source(table, where, params) for table in tables]

    def _corpus(self) -> list[Source]:
        """What word search counts idf over: every project note of this account that is not
        deleted, in both layers. Filters and the agent named do not change it."""
        where = "user_id = %s AND record_type = %s AND project IS NOT NULL AND deleted_date IS NULL"
        params = (self._user_id, RecordType.knowledge.value)
        return [Source(table, where, params) for table in (AGENT_TABLE, SHARED_TABLE)]

    # --- the map ---

    def get_map(self, *, project: str) -> SharedRecord | None:
        """The project's map, or ``None``."""
        with self._conn() as conn, conn.cursor() as cur:
            row = self._map_row(cur, project)
        return row_to_shared(row) if row else None

    def create_map(
        self,
        *,
        project: str,
        full_content: str,
        content_summary: str | None = None,
        created_date: str | None = None,
        modified_date: str | None = None,
    ) -> SharedRecord:
        """Add the project's map. Raises ``ValueError`` when it already has one."""
        with self._conn() as conn, conn.cursor() as cur:
            if self._map_row(cur, project) is not None:
                raise ValueError(
                    f"project {project!r} already has an orientation map; "
                    "write it instead of creating it"
                )
            return self._write(
                cur,
                _knowledge(
                    str(uuid4()),
                    agent_id=None,
                    project=project,
                    title=MAP_TITLE,
                    full_content=full_content,
                    content_summary=content_summary,
                    tags=[],
                    created_date=created_date,
                    modified_date=modified_date,
                ),
            )

    def update_map(
        self, *, project: str, full_content: str, content_summary: str | None = None
    ) -> SharedRecord:
        """Replace the map's text and summary. Raises ``LookupError`` when there is no map."""
        with self._conn() as conn, conn.cursor() as cur:
            found = self._map_row(cur, project)
            if found is None:
                raise LookupError(f"project {project!r} has no orientation map to write")
            cur.execute(
                f"UPDATE {SHARED_TABLE} SET full_content = %s, content_summary = %s, "
                "modified_date = %s WHERE uuid = %s AND user_id = %s",
                (full_content, content_summary, now(), found["uuid"], self._user_id),
            )
            return row_to_shared(self._map_row(cur, project))

    def _map_row(self, cur: psycopg.Cursor, project: str) -> Row | None:
        cur.execute(
            f"SELECT {TABLES[SHARED_TABLE]} FROM {SHARED_TABLE} WHERE user_id = %s "
            f"AND record_type = %s AND project = %s AND title = %s AND {_LIVE} ORDER BY id",
            (self._user_id, RecordType.knowledge.value, project, MAP_TITLE),
        )
        rows = cur.fetchall()
        if len(rows) > 1:
            raise ValueError(
                f"project {project!r} has {len(rows)} live orientation maps; the store cannot "
                "tell which one was meant"
            )
        return rows[0] if rows else None

    # --- the coding awakening's reads ---

    def newest_episode_per_project(
        self, *, agent_id: str, projects: Sequence[str]
    ) -> Sequence[MemoryRecord]:
        """Each project's newest live episode, in the order the projects were given.

        Newest means last modified, then last created. An episode is a rolling record, so the
        one last worked on carries the latest open items. A project without one is absent.
        """
        if not projects:
            return []
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT DISTINCT ON (project) {TABLES[AGENT_TABLE]} FROM {AGENT_TABLE} "
                "WHERE user_id = %s AND agent_id = %s AND record_type = %s "
                f"AND project = ANY(%s) AND {_LIVE} "
                "ORDER BY project, COALESCE(modified_date, created_date) DESC, "
                "created_date DESC, id DESC",
                (self._user_id, agent_id, RecordType.episode.value, list(projects)),
            )
            newest = {row["project"]: row_to_record(row) for row in cur.fetchall()}
        return [newest[project] for project in projects if project in newest]

    def episode_index(
        self, *, agent_id: str, projects: Sequence[str]
    ) -> Sequence[EpisodeMetadata]:
        """Every live episode of the projects, newest created first, without bodies."""
        if not projects:
            return []
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT uuid, agent_id, title, content_summary, project, tags, created_date, "
                f"modified_date FROM {AGENT_TABLE} "
                "WHERE user_id = %s AND agent_id = %s AND record_type = %s "
                f"AND project = ANY(%s) AND {_LIVE} ORDER BY created_date DESC, id DESC",
                (self._user_id, agent_id, RecordType.episode.value, list(projects)),
            )
            return [
                EpisodeMetadata(**{**row, "tags": json.loads(row["tags"]) if row["tags"] else []})
                for row in cur.fetchall()
            ]

    def coding_rules(self) -> Sequence[SharedRecord]:
        """The live coding rules, in title order. They are shared, so no agent is involved."""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {TABLES[SHARED_TABLE]} FROM {SHARED_TABLE} "
                f"WHERE user_id = %s AND record_type = %s AND {_LIVE} ORDER BY title",
                (self._user_id, RecordType.coding_reasoning.value),
            )
            return [row_to_shared(row) for row in cur.fetchall()]


def _knowledge(uuid: str, *, agent_id: str | None, **fields: object) -> SharedRecord:
    # The account is stamped by the write, never taken from the record.
    common = {"uuid": uuid, "user_id": "", "record_type": RecordType.knowledge, **fields}
    if agent_id is None:
        return SharedRecord(**common)
    return MemoryRecord(agent_id=agent_id, **common)

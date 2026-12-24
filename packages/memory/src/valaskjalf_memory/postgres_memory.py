"""The memory view over PostgreSQL: agent memory, shared memory and the agent list.

Knowledge that carries a project belongs to the project view, so lists and search leave it
out. A read by ID still reaches it.

Full text is a generated ``tsvector`` column on the row, so search filters and ranks directly.
Connections are opened per operation.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from valaskjalf_memory import postgres_records as records
from valaskjalf_memory.entities import (
    Agent,
    EpisodeMetadata,
    MemoryRecord,
    RecordType,
    SearchHit,
    SharedRecord,
    validate_domain,
)
from valaskjalf_memory.episode_entry import prepend_entry
from valaskjalf_memory.revisions import check_revision
from valaskjalf_memory.rows import (
    AGENT_COLUMNS,
    TABLES,
    apply_edit,
    metadata_assignment,
    now,
    row_from,
    row_to_agent,
    row_to_hit,
    row_to_record,
    row_to_shared,
)


class PostgresMemoryView:
    """One workspace's memory over PostgreSQL.

    ``prepare`` runs once, on the first connection. The service that owns the schema passes
    its migration runner; every other caller leaves it out.
    """

    def __init__(
        self,
        dsn: str,
        *,
        user_id: str,
        prepare: Callable[[psycopg.Connection], object] | None = None,
    ) -> None:
        self._dsn = dsn
        # Stamped server-side from config/auth — NEVER read from agent input.
        self._user_id = user_id
        self._prepare = prepare

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection]:
        conn = psycopg.connect(self._dsn, row_factory=dict_row)
        try:
            # Read once: requests share this view, and another thread may clear it meanwhile.
            prepare = self._prepare
            if prepare is not None:
                prepare(conn)
                self._prepare = None
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- writes (Edit-tool parity) ---

    def insert(self, record: MemoryRecord) -> MemoryRecord:
        """Append a new agent-owned item. Idempotent UPSERT on ``uuid`` within one account."""
        with self._conn() as conn, conn.cursor() as cur:
            return row_to_record(records.upsert(cur, self._user_id, record))

    def insert_shared(self, record: SharedRecord) -> SharedRecord:
        """Append a new fleet-shared item (reasoning, coding_reasoning, knowledge, ras,
        user_profile)."""
        with self._conn() as conn, conn.cursor() as cur:
            return row_to_shared(records.upsert_shared(cur, self._user_id, record))

    def edit(
        self,
        uuid: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
        *,
        expected_revision: str | None = None,
    ) -> SharedRecord:
        return self._rewrite(
            uuid,
            lambda c: apply_edit(c, old_string, new_string, replace_all, uuid),
            expected_revision=expected_revision,
        )

    def append(self, uuid: str, text: str) -> SharedRecord:
        return self._rewrite(uuid, lambda c: c + text)

    def prepend(self, uuid: str, text: str) -> SharedRecord:
        return self._rewrite(uuid, lambda c: text + c)

    def multi_edit(
        self, uuid: str, edits: Sequence[tuple[str, str, bool]]
    ) -> SharedRecord:
        if not edits:
            raise ValueError("multi_edit requires at least one edit")

        def _transform(content: str) -> str:
            for i, (old_string, new_string, replace_all) in enumerate(edits):
                content = apply_edit(
                    content, old_string, new_string, replace_all, uuid, index=i
                )
            return content

        return self._rewrite(uuid, _transform)

    def _rewrite(
        self,
        uuid: str,
        transform: Callable[[str], str],
        *,
        expected_revision: str | None = None,
    ) -> SharedRecord:
        return self._rewrite_record(
            uuid, lambda r: transform(r.full_content or ""), expected_revision=expected_revision
        )

    def prepend_episode_entry(
        self, uuid: str, entry_title: str, body: str, content_summary: str,
    ) -> SharedRecord:
        return self._rewrite_record(
            uuid, lambda r: prepend_entry(r, entry_title, body), entry_summary=content_summary
        )

    def _rewrite_record(
        self, uuid: str, transform: Callable[[SharedRecord], str], *,
        expected_revision: str | None = None,
        entry_summary: str | None = None,
    ) -> SharedRecord:
        with self._conn() as conn, conn.cursor() as cur:
            target = records.locate(cur, self._user_id, uuid)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=%s AND user_id=%s "
                "AND deleted_date IS NULL FOR UPDATE",
                (uuid, self._user_id),
            )
            row = cur.fetchone()
            if row is None:
                raise LookupError(f"record not found: {uuid}")
            record = row_from(table, row)
            check_revision(record, expected_revision)
            new_content = transform(record)
            columns = ["full_content=%s", "modified_date=%s"]
            params: list[object] = [new_content, now()]
            if entry_summary is not None:
                columns.append("content_summary=%s")
                params.append(entry_summary)
            params.extend([uuid, self._user_id])
            cur.execute(
                f"UPDATE {table} SET {', '.join(columns)} WHERE uuid=%s AND user_id=%s",
                params,
            )
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=%s AND user_id=%s",
                (uuid, self._user_id),
            )
            updated = cur.fetchone()
        return row_from(table, updated)

    def set_fields(
        self,
        uuid: str,
        *,
        title: str | None = None,
        tags: Sequence[str] | None = None,
        project: str | None = None,
        content_summary: str | None = None,
        clearing: Sequence[str] = (),
        expected_revision: str | None = None,
    ) -> SharedRecord:
        """Write metadata columns without reading or rewriting the body: one UPDATE of
        the named columns plus ``modified_date``, on whichever table holds the uuid.

        Raises ``LookupError`` if the record is missing/deleted, ``ValueError`` from
        ``metadata_assignment`` when the request would change nothing or names something
        it may not. The full-text index needs no extra work: ``search_tsv`` is a STORED
        generated column over ``full_content``, ``title`` and ``tags``, so a metadata
        write recomputes it."""
        assignments, params = metadata_assignment(
            title=title,
            tags=tags,
            project=project,
            content_summary=content_summary,
            clearing=clearing,
            placeholder="%s",
        )
        with self._conn() as conn, conn.cursor() as cur:
            target = records.locate(cur, self._user_id, uuid)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=%s AND user_id=%s "
                "AND deleted_date IS NULL FOR UPDATE",
                (uuid, self._user_id),
            )
            row = cur.fetchone()
            if row is None:
                raise LookupError(f"record not found: {uuid}")
            check_revision(row_from(table, row), expected_revision)
            assignments.append("modified_date=%s")
            params.append(now())
            params.extend([uuid, self._user_id])
            cur.execute(
                f"UPDATE {table} SET {', '.join(assignments)} WHERE uuid=%s AND user_id=%s",
                params,
            )
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=%s AND user_id=%s",
                (uuid, self._user_id),
            )
            updated = cur.fetchone()
        return row_from(table, updated)

    def archive(self, uuid: str) -> str:
        return self._set_lifecycle("archived_date", uuid)

    def unarchive(self, uuid: str) -> str:
        """Clear ``archived_date``. ``_locate`` excludes soft-deleted rows, so a
        tombstone is never revived by this."""
        with self._conn() as conn, conn.cursor() as cur:
            target = records.locate(cur, self._user_id, uuid)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            cur.execute(
                f"UPDATE {table} SET archived_date=NULL WHERE uuid=%s AND user_id=%s",
                (uuid, self._user_id),
            )
        return uuid

    def soft_delete(self, uuid: str) -> str:
        return self._set_lifecycle("deleted_date", uuid)

    def _set_lifecycle(self, column: str, uuid: str) -> str:
        # `column` is a literal constant from archive/soft_delete, never caller input;
        # `table` comes from the TABLES whitelist. Neither can be parameterised.
        with self._conn() as conn, conn.cursor() as cur:
            target = records.locate(cur, self._user_id, uuid, include_deleted=True)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            cur.execute(
                f"UPDATE {table} SET {column}=COALESCE({column}, %s) "
                "WHERE uuid=%s AND user_id=%s",
                (now(), uuid, self._user_id),
            )
        return uuid

    # --- reads ---

    def get(self, uuid: str) -> SharedRecord | None:
        with self._conn() as conn, conn.cursor() as cur:
            target = records.locate(cur, self._user_id, uuid)
            if target is None:
                return None
            table, uuid = target
            cur.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=%s AND user_id=%s",
                (uuid, self._user_id),
            )
            row = cur.fetchone()
        return row_from(table, row)

    def _filtered_sql(
        self,
        table: str,
        *,
        agent_id: str | None,
        record_type: RecordType | None,
        project: str | None,
        include_archived: bool,
    ) -> tuple[str, list[object]]:
        # Tenancy + lifecycle invariants injected on every read, plus the corpus boundary:
        # a `knowledge` row carrying a `project` is Hermod's project context rather than
        # Munnin's memory, because that column is reserved for exactly that. One predicate
        # here rather than a choice per caller, so no browse can surface another server's
        # rows as general knowledge. Every other type keeps its project untouched, since an
        # episode's project is how `awaken` selects that project's latest episode.
        where = [
            "user_id = %s",
            "deleted_date IS NULL",
            "(record_type <> %s OR project IS NULL)",
        ]
        params: list[object] = [self._user_id, RecordType.knowledge.value]
        if not include_archived:
            where.append("archived_date IS NULL")
        if agent_id is not None:
            where.append("agent_id = %s")
            params.append(agent_id)
        if record_type is not None:
            where.append("record_type = %s")
            params.append(record_type.value)
        if project is not None:
            where.append("project = %s")
            params.append(project)
        return (
            f"SELECT {TABLES[table]} FROM {table} "
            f"WHERE {' AND '.join(where)} ORDER BY id",
            params,
        )

    def query(
        self,
        *,
        agent_id: str | None = None,
        record_type: RecordType | None = None,
        project: str | None = None,
        include_archived: bool = False,
    ) -> Sequence[SharedRecord]:
        sql, params = self._filtered_sql(
            "memory_record",
            agent_id=agent_id,
            record_type=record_type,
            project=project,
            include_archived=include_archived,
        )
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            records: list[SharedRecord] = [row_to_record(r) for r in cur.fetchall()]
            if agent_id is None:
                shared_sql, shared_params = self._filtered_sql(
                    "shared_record",
                    agent_id=None,
                    record_type=record_type,
                    project=project,
                    include_archived=include_archived,
                )
                cur.execute(shared_sql, shared_params)
                records += [row_to_shared(r) for r in cur.fetchall()]
        return records

    def query_episode_metadata(self, agent_id: str) -> Sequence[EpisodeMetadata]:
        """Live episodes of one agent, metadata only, ordered ``(created_date, id)``.

        Deliberately not built on ``_filtered_sql``: that helper selects every column,
        body included, and this read exists so a scan never transports a body."""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT uuid, agent_id, project, title, content_summary, tags, "
                "created_date, modified_date FROM memory_record "
                "WHERE user_id=%s AND agent_id=%s AND record_type=%s "
                "AND deleted_date IS NULL AND archived_date IS NULL "
                "ORDER BY created_date, id",
                (self._user_id, agent_id, RecordType.episode.value),
            )
            return [
                EpisodeMetadata(
                    uuid=row["uuid"],
                    agent_id=row["agent_id"],
                    project=row["project"],
                    title=row["title"],
                    content_summary=row["content_summary"],
                    tags=json.loads(row["tags"]) if row["tags"] else [],
                    created_date=row["created_date"],
                    modified_date=row["modified_date"],
                )
                for row in cur.fetchall()
            ]

    def query_shared(
        self,
        *,
        record_type: RecordType | None = None,
        project: str | None = None,
        include_archived: bool = False,
    ) -> Sequence[SharedRecord]:
        sql, params = self._filtered_sql(
            "shared_record",
            agent_id=None,
            record_type=record_type,
            project=project,
            include_archived=include_archived,
        )
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [row_to_shared(r) for r in rows]

    def search(self, text: str, *, include_archived: bool = True) -> Sequence[MemoryRecord]:
        rows = self._search_rows("memory_record", text, include_archived=include_archived)
        return [row_to_record(r) for r in rows]

    def search_shared(
        self, text: str, *, include_archived: bool = True
    ) -> Sequence[SharedRecord]:
        rows = self._search_rows("shared_record", text, include_archived=include_archived)
        return [row_to_shared(r) for r in rows]

    def search_with_snippet(
        self, text: str, *, include_archived: bool = True
    ) -> Sequence[SearchHit]:
        """Agent memory's matches as metadata + a ``ts_headline`` excerpt.

        The headline runs over the **original** ``full_content`` rather than the normalized
        ``search_tsv``, so the caller reads real text; matching still uses the indexed,
        punctuation-normalized expression, which is what the engine parity coverage pins."""
        rows = self._search_rows(
            "memory_record", text, include_archived=include_archived, snippet=True
        )
        return [row_to_hit(r) for r in rows]

    def search_shared_with_snippet(
        self, text: str, *, include_archived: bool = True
    ) -> Sequence[SearchHit]:
        rows = self._search_rows(
            "shared_record", text, include_archived=include_archived, snippet=True
        )
        return [row_to_hit(r) for r in rows]

    def _search_rows(
        self, table: str, text: str, *, include_archived: bool, snippet: bool = False
    ) -> list[dict]:
        """One full-text search over a memory table's generated ``tsvector``.

        ``plainto_tsquery`` ANDs the whitespace terms and neutralises operator syntax, the
        closest match to the SQLite ``_to_fts_query`` literal behaviour. ``ts_rank`` ranks;
        there is no ``bm25`` here, so ordering differs by design.

        ``snippet=True`` adds a ``ts_headline`` window with **empty** markers: the excerpt is
        plain text, because a highlight is a rendering decision the server does not get to
        make for a client's prompt. ``MaxFragments=0`` asks for one contiguous window, and a
        title- or tag-only match still returns a useful leading excerpt rather than nothing.
        """
        if not text.strip():
            return []
        where = [
            "search_tsv @@ plainto_tsquery('simple', %s)",
            "user_id = %s",
            "deleted_date IS NULL",
            # The corpus boundary, same predicate as `_filtered_sql`: a project-keyed
            # `knowledge` row is Hermod's, so it must not surface through search either.
            "(record_type <> %s OR project IS NULL)",
        ]
        where_params: list[object] = [text, self._user_id, RecordType.knowledge.value]
        if not include_archived:
            where.append("archived_date IS NULL")
        selected = TABLES[table]
        params: list[object] = []
        if snippet:
            selected += (
                ", ts_headline('simple', coalesce(full_content, ''), "
                "plainto_tsquery('simple', %s), "
                "'StartSel=\"\", StopSel=\"\", MaxWords=40, MinWords=10, MaxFragments=0') "
                "AS snippet"
            )
            # The SELECT list is bound before the WHERE clause, and the rank's query comes
            # after it — one placeholder per position, in the order the server reads them.
            params.append(text)
        params.extend(where_params)
        params.append(text)  # for ts_rank
        query = (
            f"SELECT {selected} FROM {table} "
            f"WHERE {' AND '.join(where)} "
            "ORDER BY ts_rank(search_tsv, plainto_tsquery('simple', %s)) DESC"
        )
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall()

    # --- the agent entity ---

    def upsert_agent(self, agent: Agent) -> Agent:
        created = agent.created_date or now()
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO agent (user_id, agent_id, name, role, uuid, created_date)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (user_id, agent_id) DO UPDATE SET
                    name=excluded.name, role=excluded.role, uuid=excluded.uuid
                """,
                (
                    self._user_id, validate_domain(agent.agent_id), agent.name,
                    agent.role, agent.uuid, created,
                ),
            )
            cur.execute(
                f"SELECT {AGENT_COLUMNS} FROM agent WHERE user_id=%s AND agent_id=%s",
                (self._user_id, agent.agent_id),
            )
            row = cur.fetchone()
        return row_to_agent(row)

    def create_agent(self, agent: Agent) -> Agent:
        created = agent.created_date or now()
        domain = validate_domain(agent.agent_id)
        with self._conn() as conn, conn.cursor() as cur:
            try:
                cur.execute(
                    """
                    INSERT INTO agent (user_id, agent_id, name, role, uuid, created_date)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (self._user_id, domain, agent.name, agent.role, agent.uuid, created),
                )
            except psycopg.errors.UniqueViolation as exc:
                raise ValueError(f"agent already exists: {domain}") from exc
            cur.execute(
                f"SELECT {AGENT_COLUMNS} FROM agent WHERE user_id=%s AND agent_id=%s",
                (self._user_id, domain),
            )
            row = cur.fetchone()
        return row_to_agent(row)

    def list_agents(self) -> Sequence[Agent]:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {AGENT_COLUMNS} FROM agent WHERE user_id=%s ORDER BY agent_id",
                (self._user_id,),
            )
            rows = cur.fetchall()
        return [row_to_agent(r) for r in rows]

"""The memory view over SQLite, with the same behavior as the PostgreSQL one.

One writer per file (WAL), and one connection per operation for thread safety. A ``:memory:``
path therefore does not persist between operations.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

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
from valaskjalf_memory.errors import MissingAgent, RecordIdUnavailable
from valaskjalf_memory.references import (
    AmbiguousRecordReference,
    RecordCandidate,
    normalize_prefix,
    uuid_candidate,
)
from valaskjalf_memory.revisions import check_revision
from valaskjalf_memory.rows import (
    AGENT_COLUMNS,
    COL,
    COLUMNS,
    SHARED_COL,
    SHARED_COLUMNS,
    SHARED_TYPE_LABEL,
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

# Insert set = every column except the autoincrement id.
_INSERT_COLUMNS = ", ".join(COL[1:])
_SHARED_INSERT_COLUMNS = ", ".join(SHARED_COL[1:])
# Alias-prefixed lists for joins (the FTS search joins, on `m` and `s`).
_M_COLUMNS = ", ".join(f"m.{c}" for c in COL)
_S_COLUMNS = ", ".join(f"s.{c}" for c in SHARED_COL)


def _to_fts_query(text: str) -> str:
    """Turn arbitrary text into a safe FTS5 MATCH string: each whitespace term is
    quoted (embedded ``"`` doubled) and joined with a space (implicit AND). This
    neutralises FTS5 operator syntax so any input (``C++``, ``store≠repo``, stray
    quotes) matches literally instead of erroring or injecting operators."""
    return " ".join('"' + term.replace('"', '""') + '"' for term in text.split())


class SqliteMemoryView:
    """One workspace's memory over a SQLite file.

    ``prepare`` runs once, on the first connection. The service that owns the schema passes
    its migration runner; every other caller leaves it out.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        user_id: str,
        prepare: Callable[[sqlite3.Connection], object] | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        # Stamped server-side from config/auth — NEVER read from agent input.
        self._user_id = user_id
        self._prepare = prepare

    # --- connection / schema ---

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        # Per-connection, and SQLite defaults it OFF — without this the memory_record →
        # agent foreign key is declared but never enforced, so every insert succeeds and
        # the constraint fails silently. Connection-per-operation means it must be set here.
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            # Read once: requests share this view, and another thread may clear it meanwhile.
            prepare = self._prepare
            if prepare is not None:
                # Kept in the file, so the schema's owner sets it once and a reader never does.
                conn.execute("PRAGMA journal_mode=WAL")
                prepare(conn)
                self._prepare = None
            yield conn
            conn.commit()
        finally:
            conn.close()

    # --- writes (Edit-tool parity) ---

    def insert(self, record: MemoryRecord) -> MemoryRecord:
        """Append a new item. Idempotent UPSERT on ``uuid`` — a re-import of the
        same content is a no-op (updates the row in place, preserves ``created_date``).
        An ID held by another account is refused with ``RecordIdUnavailable``.

        The composite foreign key means the agent must already exist **for this tenant**.
        Its rejection is translated into ``ValueError``, the same way the shared table's
        CHECK is, so both faces report it as bad input rather than as a broken server.
        Naming an agent that exists for somebody else is the ordinary case here, not an
        exotic one: agent ids are short and shared by convention across the fleet, so two
        tenants both having a ``meta`` is expected and one of them asking for the other's
        must read as "you have no such agent"."""
        created = record.created_date or now()
        modified = record.modified_date or created
        rtype = record.record_type.value
        tags = json.dumps(record.tags or [])
        with self._conn() as conn:
            try:
                written = conn.execute(
                    f"""
                INSERT INTO memory_record
                    ({_INSERT_COLUMNS})
                VALUES (:uuid, :user_id, :agent_id, :record_type, :project, :title,
                        :tags, :created_date, :modified_date, :archived_date,
                        :deleted_date, :full_content, :content_summary)
                ON CONFLICT(uuid) DO UPDATE SET
                    agent_id=excluded.agent_id, record_type=excluded.record_type,
                    project=excluded.project, title=excluded.title, tags=excluded.tags,
                    modified_date=excluded.modified_date, archived_date=excluded.archived_date,
                    deleted_date=excluded.deleted_date, full_content=excluded.full_content,
                    content_summary=excluded.content_summary
                WHERE memory_record.user_id = excluded.user_id
                """,
                    {
                        "uuid": record.uuid,
                        "user_id": self._user_id,
                        "agent_id": record.agent_id,
                        "record_type": rtype,
                        "project": record.project,
                        "title": record.title,
                        "tags": tags,
                        "created_date": created,
                        "modified_date": modified,
                        "archived_date": record.archived_date,
                        "deleted_date": record.deleted_date,
                        "full_content": record.full_content,
                        "content_summary": record.content_summary,
                    },
                )
            except sqlite3.IntegrityError as exc:
                if "FOREIGN KEY constraint failed" in str(exc):
                    raise MissingAgent(record.agent_id) from exc
                raise
            if written.rowcount == 0:
                raise RecordIdUnavailable(record.uuid)
            row = conn.execute(
                f"SELECT {COLUMNS} FROM memory_record WHERE uuid=? AND user_id=?",
                (record.uuid, self._user_id),
            ).fetchone()
        return row_to_record(row)

    def insert_shared(self, record: SharedRecord) -> SharedRecord:
        """Append a new fleet-shared item. Same idempotent UPSERT-on-``uuid`` contract as
        ``insert``, against the table that has no owner column.

        This is the one operation that genuinely needs a shared twin. Every other
        write addresses a record that already exists, so its uuid says which table to
        use; an insert is deciding *where the row goes*, and nothing in the arguments
        can imply that. ``record_type`` is enforced by the table's own CHECK — passing
        an episode is refused rather than silently accepted into a table that is only
        ever reasoning, coding reasoning, knowledge, RAS and the profile.

        The schema stays the single enforcer of that rule — it is not restated here —
        but its rejection is translated into ``ValueError`` so both faces can report it
        the way they report every other bad input. An untranslated ``IntegrityError``
        reaches an agent as an opaque database string and an HTTP caller as a 500."""
        created = record.created_date or now()
        modified = record.modified_date or created
        with self._conn() as conn:
            try:
                written = conn.execute(
                    f"""
                INSERT INTO shared_record
                    ({_SHARED_INSERT_COLUMNS})
                VALUES (:uuid, :user_id, :record_type, :project, :title,
                        :tags, :created_date, :modified_date, :archived_date,
                        :deleted_date, :full_content, :content_summary)
                ON CONFLICT(uuid) DO UPDATE SET
                    record_type=excluded.record_type,
                    project=excluded.project, title=excluded.title, tags=excluded.tags,
                    modified_date=excluded.modified_date, archived_date=excluded.archived_date,
                    deleted_date=excluded.deleted_date, full_content=excluded.full_content,
                    content_summary=excluded.content_summary
                WHERE shared_record.user_id = excluded.user_id
                """,
                    {
                        "uuid": record.uuid,
                        "user_id": self._user_id,
                        "record_type": record.record_type.value,
                        "project": record.project,
                        "title": record.title,
                        "tags": json.dumps(record.tags or []),
                        "created_date": created,
                        "modified_date": modified,
                        "archived_date": record.archived_date,
                        "deleted_date": record.deleted_date,
                        "full_content": record.full_content,
                        "content_summary": record.content_summary,
                    },
                )
            except sqlite3.IntegrityError as exc:
                msg = str(exc)
                if "CHECK constraint failed" in msg:
                    raise ValueError(
                        f"fleet-shared memory cannot be {record.record_type.value!r}: "
                        f"it may only be {SHARED_TYPE_LABEL}. Memory of any other kind "
                        "belongs to an agent — insert it with that agent's id instead."
                    ) from exc
                # The partial unique index on (user_id) WHERE record_type='user_profile'.
                # A uuid collision cannot reach here — ON CONFLICT(uuid) upserts it — so
                # this names the only UNIQUE the table can actually refuse. Left as an
                # IntegrityError it surfaced as an unhandled 500, which reads as a broken
                # server rather than what it is: a caller asking for a second profile.
                if "UNIQUE constraint failed: shared_record.user_id" in msg:
                    raise ValueError(
                        "this tenant already has a user profile: only one 'user_profile' "
                        "record may exist per user, because awaken answers \"has anyone "
                        "been asked yet\" with the presence of a row. Edit the existing "
                        "record instead of inserting a second one."
                    ) from exc
                raise
            if written.rowcount == 0:
                raise RecordIdUnavailable(record.uuid)
            row = conn.execute(
                f"SELECT {SHARED_COLUMNS} FROM shared_record WHERE uuid=? AND user_id=?",
                (record.uuid, self._user_id),
            ).fetchone()
        return row_to_shared(row)

    def edit(
        self,
        uuid: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
        *,
        expected_revision: str | None = None,
    ) -> SharedRecord:
        """Edit-tool-parity content edit. Unique-replace by default (raises if the
        substring is absent or ambiguous); ``replace_all=True`` replaces every
        occurrence. Bumps ``modified_date``; FTS re-syncs via the AFTER UPDATE trigger.

        The body only: metadata, the record's ``content_summary`` included, is
        ``set_fields``' business, so each field has one writer.

        Raises ``LookupError`` if the record is missing/deleted, ``ValueError`` if
        ``old_string`` is not found or (without ``replace_all``) ambiguous."""
        return self._rewrite(
            uuid,
            lambda c: apply_edit(c, old_string, new_string, replace_all, uuid),
            expected_revision=expected_revision,
        )

    def append(self, uuid: str, text: str) -> SharedRecord:
        """Add ``text`` verbatim to the END of the body (caller controls newlines).
        Bumps ``modified_date``; raises ``LookupError`` if missing/deleted."""
        return self._rewrite(uuid, lambda c: c + text)

    def prepend(self, uuid: str, text: str) -> SharedRecord:
        """Add ``text`` verbatim to the START of the body (caller controls newlines).
        Bumps ``modified_date``; raises ``LookupError`` if missing/deleted."""
        return self._rewrite(uuid, lambda c: text + c)

    def multi_edit(
        self, uuid: str, edits: Sequence[tuple[str, str, bool]]
    ) -> SharedRecord:
        """Apply the ``(old_string, new_string, replace_all)`` edits in order,
        atomically. Each edit sees the result of the previous; if any fails the whole
        rewrite aborts before the single UPDATE, so nothing is written.

        Raises ``LookupError`` if missing/deleted, ``ValueError`` if ``edits`` is empty
        or any edit's ``old_string`` is absent/ambiguous (message names the index)."""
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
        """Read-modify-write one record's ``full_content`` under a single connection.
        ``transform`` maps the current body to the new body and may raise ``ValueError``
        to abort with nothing written (the UPDATE runs only after it returns). Bumps
        ``modified_date``; FTS re-syncs via the AFTER UPDATE trigger. Raises
        ``LookupError`` if the record is missing/deleted."""
        with self._conn() as conn:
            # Reserve the write transaction before resolution or any body read.
            # A deferred snapshot cannot be safely upgraded after another writer.
            conn.execute("BEGIN IMMEDIATE")
            target = self._locate(conn, uuid)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            row = conn.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            ).fetchone()
            record = row_from(table, row)
            check_revision(record, expected_revision)
            new_content = transform(record)
            columns = ["full_content=?", "modified_date=?"]
            params: list[object] = [new_content, now()]
            if entry_summary is not None:
                columns.append("content_summary=?")
                params.append(entry_summary)
            params.extend([uuid, self._user_id])
            conn.execute(
                f"UPDATE {table} SET {', '.join(columns)} WHERE uuid=? AND user_id=?",
                params,
            )
            updated = conn.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            ).fetchone()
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
        it may not. The FTS index re-syncs through the existing AFTER UPDATE trigger, which
        covers ``full_content``, ``title`` and ``tags``."""
        assignments, params = metadata_assignment(
            title=title,
            tags=tags,
            project=project,
            content_summary=content_summary,
            clearing=clearing,
            placeholder="?",
        )
        with self._conn() as conn:
            conn.execute("BEGIN IMMEDIATE")
            target = self._locate(conn, uuid)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            row = conn.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            ).fetchone()
            check_revision(row_from(table, row), expected_revision)
            assignments.append("modified_date=?")
            params.append(now())
            params.extend([uuid, self._user_id])
            conn.execute(
                f"UPDATE {table} SET {', '.join(assignments)} WHERE uuid=? AND user_id=?",
                params,
            )
            updated = conn.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            ).fetchone()
        return row_from(table, updated)

    def archive(self, uuid: str) -> str:
        """Set ``archived_date`` (idempotent - first timestamp preserved)."""
        return self._set_lifecycle("archived_date", uuid)

    def unarchive(self, uuid: str) -> str:
        """Clear ``archived_date``. Soft-deleted rows stay out of reach."""
        with self._conn() as conn:
            target = self._locate(conn, uuid)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            conn.execute(
                f"UPDATE {table} SET archived_date=NULL WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            )
        return uuid

    def soft_delete(self, uuid: str) -> str:
        """Set ``deleted_date`` tombstone (idempotent)."""
        return self._set_lifecycle("deleted_date", uuid)

    def _set_lifecycle(self, column: str, uuid: str) -> str:
        # `column` is a literal constant from archive/soft_delete, never caller input;
        # `table` comes from the TABLES whitelist. Neither can be parameterised in SQLite.
        # Already-deleted rows stay addressable so soft_delete keeps its idempotency.
        with self._conn() as conn:
            target = self._locate(conn, uuid, include_deleted=True)
            if target is None:
                raise LookupError(f"record not found: {uuid}")
            table, uuid = target
            conn.execute(
                f"UPDATE {table} SET {column}=COALESCE({column}, ?) "
                "WHERE uuid=? AND user_id=?",
                (now(), uuid, self._user_id),
            )
        return uuid

    # --- reads ---

    def get(self, uuid: str) -> SharedRecord | None:
        """Load one record by uuid from whichever memory table holds it. Returns a
        ``MemoryRecord`` for agent memory and a ``SharedRecord`` for fleet memory — the
        caller can tell them apart by the presence of ``agent_id``, so the result is
        self-labelling and needs no wrapper."""
        with self._conn() as conn:
            target = self._locate(conn, uuid)
            if target is None:
                return None
            table, uuid = target
            row = conn.execute(
                f"SELECT {TABLES[table]} FROM {table} WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            ).fetchone()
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
        """Build the ``(sql, params)`` for a field-filtered read of one memory table.

        Shared by ``query`` and ``query_shared`` so the tenancy and lifecycle invariants
        are written once and cannot drift apart between the two tables. ``table`` comes
        from the ``TABLES`` whitelist; ``agent_id`` is only ever passed for
        ``memory_record``, the only table that has the column."""
        # Tenancy + lifecycle invariants injected on every read, plus the corpus boundary:
        # a `knowledge` row carrying a `project` is Hermod's project context rather than
        # Munnin's memory, because that column is reserved for exactly that. One predicate
        # here rather than a choice per caller, so no browse can surface another server's
        # rows as general knowledge. Every other type keeps its project untouched, since an
        # episode's project is how a caller selects that project's episode from the index.
        where = [
            "user_id = ?",
            "deleted_date IS NULL",
            "(record_type <> ? OR project IS NULL)",
        ]
        params: list[object] = [self._user_id, RecordType.knowledge.value]
        if not include_archived:
            where.append("archived_date IS NULL")
        if agent_id is not None:
            where.append("agent_id = ?")
            params.append(agent_id)
        if record_type is not None:
            where.append("record_type = ?")
            params.append(record_type.value)
        if project is not None:
            where.append("project = ?")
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
        """Filter memory by exact field values, returning whole records including bodies.

        Naming an ``agent_id`` reads that agent's memory alone. Leaving it out means "all
        memory this tenant can see", which now spans two tables, so the fleet-shared rows
        are read too and appended after the agent rows — each mapped by its own table's
        mapper, so the result stays self-labelling (a ``MemoryRecord`` carries
        ``agent_id``; a ``SharedRecord`` has no such attribute). The alternative, a SQL
        ``UNION`` selecting ``NULL AS agent_id``, would hand every shared row a fake owner
        — the exact sentinel shape this model exists to remove.

        Ordering is per table (insertion order within each), not global: the two ``id``
        sequences are independent, so interleaving them would imply a chronology neither
        column carries."""
        sql, params = self._filtered_sql(
            "memory_record",
            agent_id=agent_id,
            record_type=record_type,
            project=project,
            include_archived=include_archived,
        )
        with self._conn() as conn:
            records: list[SharedRecord] = [
                row_to_record(r) for r in conn.execute(sql, params).fetchall()
            ]
            if agent_id is None:
                shared_sql, shared_params = self._filtered_sql(
                    "shared_record",
                    agent_id=None,
                    record_type=record_type,
                    project=project,
                    include_archived=include_archived,
                )
                records += [
                    row_to_shared(r)
                    for r in conn.execute(shared_sql, shared_params).fetchall()
                ]
        return records

    def query_episode_metadata(self, agent_id: str) -> Sequence[EpisodeMetadata]:
        """Live episodes of one agent, metadata only, ordered ``(created_date, id)``.

        Deliberately not built on ``_filtered_sql``: that helper selects every column,
        body included, and this read exists so a scan never transports a body."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT uuid, agent_id, project, title, content_summary, tags, "
                "created_date, modified_date FROM memory_record "
                "WHERE user_id=? AND agent_id=? AND record_type=? "
                "AND deleted_date IS NULL AND archived_date IS NULL "
                "ORDER BY created_date, id",
                (self._user_id, agent_id, RecordType.episode.value),
            ).fetchall()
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
            for row in rows
        ]

    def query_shared(
        self,
        *,
        record_type: RecordType | None = None,
        project: str | None = None,
        include_archived: bool = False,
    ) -> Sequence[SharedRecord]:
        """Fleet-shared memory only, filtered by exact field values, bodies included.
        No ``agent_id`` parameter exists because the table has no such column — this
        memory belongs to the fleet, not to an agent."""
        sql, params = self._filtered_sql(
            "shared_record",
            agent_id=None,
            record_type=record_type,
            project=project,
            include_archived=include_archived,
        )
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [row_to_shared(r) for r in rows]

    def search(self, text: str, *, include_archived: bool = True) -> Sequence[MemoryRecord]:
        """Full-text search (FTS5) over agent memory's content + title + tags. Safe
        plain-text (see ``_to_fts_query``); ``user_id``-stamped; soft-deleted excluded;
        archived included by default (still searchable). Ranked most-relevant-first (bm25).

        Fleet memory is **not** included — it has its own index and its own method.
        FTS5 external-content binds one index to one content table, so the split is the
        schema's, not a choice made here; the caller merges the two groups."""
        rows = self._search_rows(
            "memory_record", "memory_fts", "m", _M_COLUMNS, text,
            include_archived=include_archived,
        )
        return [row_to_record(r) for r in rows]

    def search_shared(
        self, text: str, *, include_archived: bool = True
    ) -> Sequence[SharedRecord]:
        """Full-text search over fleet-shared memory. Same contract as ``search`` against
        the other corpus. Note that bm25 ranks **per corpus**, so a score from here is not
        strictly comparable with one from ``search`` — accepted, because nothing reads the
        scores and the two groups are merged by the caller, not interleaved by rank."""
        rows = self._search_rows(
            "shared_record", "shared_fts", "s", _S_COLUMNS, text,
            include_archived=include_archived,
        )
        return [row_to_shared(r) for r in rows]

    def search_with_snippet(
        self, text: str, *, include_archived: bool = True
    ) -> Sequence[SearchHit]:
        """Agent memory's matches as metadata + an FTS5 ``snippet()`` excerpt.

        ``snippet(..., -1, ...)`` lets the engine choose the best-matching column, which is
        what keeps a title-only or tag-only hit useful: the excerpt comes from the column
        that actually matched instead of from a body that did not."""
        rows = self._search_rows(
            "memory_record", "memory_fts", "m", _M_COLUMNS, text,
            include_archived=include_archived, snippet=True,
        )
        return [row_to_hit(r) for r in rows]

    def search_shared_with_snippet(
        self, text: str, *, include_archived: bool = True
    ) -> Sequence[SearchHit]:
        rows = self._search_rows(
            "shared_record", "shared_fts", "s", _S_COLUMNS, text,
            include_archived=include_archived, snippet=True,
        )
        return [row_to_hit(r) for r in rows]

    def _search_rows(
        self,
        table: str,
        index: str,
        alias: str,
        columns: str,
        text: str,
        *,
        include_archived: bool,
        snippet: bool = False,
    ) -> list[sqlite3.Row]:
        """One FTS5 corpus search, returning raw rows for the caller to map — which is
        what keeps each result the type its own table implies. Table, index and alias are
        literal constants from the two callers above, never caller input, because SQLite
        cannot parameterise them.

        ``snippet=True`` adds the matching excerpt beside the record columns. The ellipsis
        and the empty markers are literals, not caller input, and the excerpt is plain text.
        """
        match = _to_fts_query(text)
        if not match:
            return []
        where = [
            f"{index} MATCH ?",
            f"{alias}.user_id = ?",
            f"{alias}.deleted_date IS NULL",
            # The corpus boundary, same predicate as `_filtered_sql`: a project-keyed
            # `knowledge` row is Hermod's, so it must not surface through search either.
            f"({alias}.record_type <> ? OR {alias}.project IS NULL)",
        ]
        params: list[object] = [match, self._user_id, RecordType.knowledge.value]
        if not include_archived:
            where.append(f"{alias}.archived_date IS NULL")
        selected = columns
        if snippet:
            selected += f", snippet({index}, -1, '', '', '...', 40) AS snippet"
        sql = (
            f"SELECT {selected} FROM {index} "
            f"JOIN {table} {alias} ON {alias}.id = {index}.rowid "
            f"WHERE {' AND '.join(where)} ORDER BY {index}.rank"
        )
        with self._conn() as conn:
            return conn.execute(sql, params).fetchall()

    # --- addressing a record by uuid, across both memory tables ---

    def _locate(
        self, conn: sqlite3.Connection, uuid: str, *, include_deleted: bool = False
    ) -> tuple[str, str] | None:
        """Resolve an exact ID or unique UUID prefix on this operation's connection."""
        # sqlite3's legacy transaction mode does not begin on SELECT. A snapshot must
        # include resolution and the eventual write, not start only at the UPDATE.
        if not conn.in_transaction:
            conn.execute("BEGIN")
        exact: list[RecordCandidate] = []
        deleted_exact = False
        for table in TABLES:
            row = conn.execute(
                f"SELECT uuid, title, deleted_date FROM {table} WHERE uuid=? AND user_id=?",
                (uuid, self._user_id),
            ).fetchone()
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
            rows = conn.execute(
                f"SELECT uuid, title FROM {table} WHERE user_id=? "
                f"AND lower(replace(uuid, '-', '')) LIKE ?{tail}",
                (self._user_id, prefix + "%"),
            ).fetchall()
            candidates.extend(
                candidate for row in rows
                if uuid_candidate(candidate := RecordCandidate(table, row["uuid"], row["title"]))
            )
        if len(candidates) > 1:
            raise AmbiguousRecordReference(uuid, candidates)
        return (candidates[0].table, candidates[0].uuid) if candidates else None

    # --- the agent entity ---

    def upsert_agent(self, agent: Agent) -> Agent:
        """Create or update one agent. Idempotent on ``(user_id, agent_id)`` so a
        re-import refreshes name/role/uuid without disturbing ``created_date``.
        ``user_id`` is stamped server-side and ignored on the passed entity."""
        created = agent.created_date or now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO agent (user_id, agent_id, name, role, uuid, created_date)
                VALUES (:user_id, :agent_id, :name, :role, :uuid, :created_date)
                ON CONFLICT(user_id, agent_id) DO UPDATE SET
                    name=excluded.name, role=excluded.role, uuid=excluded.uuid
                """,
                    {
                    "user_id": self._user_id,
                    "agent_id": validate_domain(agent.agent_id),
                    "name": agent.name,
                    "role": agent.role,
                    "uuid": agent.uuid,
                    "created_date": created,
                },
            )
            row = conn.execute(
                f"SELECT {AGENT_COLUMNS} FROM agent WHERE user_id=? AND agent_id=?",
                (self._user_id, agent.agent_id),
            ).fetchone()
        return row_to_agent(row)

    def create_agent(self, agent: Agent) -> Agent:
        """Create one agent, refusing to touch an existing one.

        The strict twin of ``upsert_agent``, and the only one of the two that belongs on
        a served surface. Upsert refreshes name and role by design — which is right for a
        re-import replaying the markdown source, and wrong for an agent calling a tool,
        because it would let one agent silently rewrite another's identity with no error
        and nothing to audit. Creation should also be honestly non-idempotent: re-running
        it against an existing domain is a mistake worth hearing about, not a no-op to
        absorb. Raises ``ValueError`` if the domain is taken."""
        created = agent.created_date or now()
        domain = validate_domain(agent.agent_id)
        with self._conn() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO agent (user_id, agent_id, name, role, uuid, created_date)
                    VALUES (:user_id, :agent_id, :name, :role, :uuid, :created_date)
                    """,
                    {
                        "user_id": self._user_id,
                        "agent_id": domain,
                        "name": agent.name,
                        "role": agent.role,
                        "uuid": agent.uuid,
                        "created_date": created,
                    },
                )
            except sqlite3.IntegrityError as exc:
                # Narrow deliberately. The primary key is the only constraint that can
                # fire here today, so a blanket catch would be right by luck — and would
                # start reporting some future column's violation as a duplicate.
                if "UNIQUE constraint failed" not in str(exc):
                    raise
                raise ValueError(f"agent already exists: {domain}") from exc
            row = conn.execute(
                f"SELECT {AGENT_COLUMNS} FROM agent WHERE user_id=? AND agent_id=?",
                (self._user_id, domain),
            ).fetchone()
        return row_to_agent(row)

    def list_agents(self) -> Sequence[Agent]:
        """Every agent in this tenant, sorted by domain. Reads the entity table — an
        agent is listed because it has a row, never because memory happens to mention
        it, so a brand-new agent with no memory yet is still a real agent here."""
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT {AGENT_COLUMNS} FROM agent WHERE user_id=? ORDER BY agent_id",
                (self._user_id,),
            ).fetchall()
        return [row_to_agent(r) for r in rows]

    # --- offline tools ---

    def purge(self) -> int:
        """Delete every record and agent of this workspace, and return the row count.

        Records go before the agents that own them. The account row stays.
        """
        with self._conn() as conn:
            return sum(
                conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (self._user_id,)).rowcount
                for table in (*TABLES, "agent")
            )

    def export_rows(self, columns: Sequence[str]) -> list[dict[str, str | None]]:
        """Every agent-owned row as stored, archived and deleted ones included."""
        unknown = [name for name in columns if name not in COL]
        if unknown:
            raise ValueError(f"unknown columns {unknown}")
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(columns)} FROM memory_record WHERE user_id = ?",
                (self._user_id,),
            )
            return [dict(row) for row in rows]

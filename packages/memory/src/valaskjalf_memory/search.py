"""Word search and regex search over PostgreSQL, and the parts they share.

A search reads from **sources**: the tables a view may show, each with the condition its rows
must meet (the account, not deleted, and whatever else the view excludes). The view builds
them, so the boundary is decided by the view and holds whatever filters the caller adds.
The SQL here only narrows inside it.

Every search takes the same ``Filters`` and limit and returns the same ``Page``.

Word search ranks with the formula proven on the live records (see ``_find_sql``). Its idf
is counted over a **corpus** the view also passes: its whole boundary, before any filter.

Regex search matches with PostgreSQL's own regular expressions, newest change first, in a
read-only transaction with a time limit. The pattern is sent as a bound parameter and never
written into an error message.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from valaskjalf_memory.entities import GrepHit, RecordType, SearchHit
from valaskjalf_memory.episode_page import entry_at
from valaskjalf_memory.errors import InvalidPattern, PatternTimeout
from valaskjalf_memory.rows import Row, row_to_hit

if TYPE_CHECKING:
    # The SQLite view imports the shared parts, and a SQLite-only install has no psycopg.
    import psycopg

DEFAULT_LIMIT = 20
MAX_LIMIT = 100
MAX_PATTERN_LENGTH = 500
MAX_TEXT_LENGTH = 1000
#: How long one regex search may run before PostgreSQL stops it.
GREP_TIMEOUT_MS = 3000
#: The longest line a regex hit returns, cut marks included.
MAX_LINE = 300
_CUT = "\u2026"

#: Tables whose rows belong to an agent. The agent filter applies to these only; whether a
#: table without one is read at all when an agent is named is the view's choice.
_AGENT_TABLES = frozenset({"memory_record"})


# --- shared by both searches ---


@dataclass(frozen=True)
class Filters:
    """What a caller may narrow a search by. ``None`` leaves a field unfiltered.

    ``tag`` is one tag, matched exactly. Archived records are included unless
    ``include_archived`` is false.
    """

    agent_id: str | None = None
    record_type: RecordType | None = None
    project: str | None = None
    tag: str | None = None
    include_archived: bool = True


@dataclass(frozen=True)
class Page[T]:
    """One page of hits, and how many records matched in all."""

    total: int
    hits: list[T] = field(default_factory=list)


@dataclass(frozen=True)
class Source:
    """One table a view lets a search read, and the SQL condition its rows must meet.

    ``table`` is a fixed table name, never caller input. ``where`` uses ``%s`` markers, bound
    to ``params`` in order.
    """

    table: str
    where: str
    params: tuple[object, ...] = ()


def check_limit(limit: int) -> int:
    """The limit, or ``ValueError`` when it is not a whole number from 1 to ``MAX_LIMIT``."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be a whole number from 1 to {MAX_LIMIT}, got {limit!r}")
    return limit


def filter_sql(table: str, filters: Filters) -> tuple[list[str], list[object]]:
    """The conditions ``filters`` add on one table, and their parameters in order."""
    where: list[str] = []
    params: list[object] = []
    if not filters.include_archived:
        where.append("archived_date IS NULL")
    if filters.agent_id is not None and table in _AGENT_TABLES:
        where.append("agent_id = %s")
        params.append(filters.agent_id)
    if filters.record_type is not None:
        where.append("record_type = %s")
        params.append(RecordType(filters.record_type).value)
    if filters.project is not None:
        where.append("project = %s")
        params.append(filters.project)
    if filters.tag is not None:
        where.append("coalesce(tags, '[]')::jsonb ? %s")
        params.append(filters.tag)
    return where, params


# --- word search ---


@dataclass(frozen=True)
class FindQuery:
    """A checked word search. Build it with ``find_query``."""

    text: str
    filters: Filters
    limit: int


def find_query(
    text: str, *, filters: Filters | None = None, limit: int = DEFAULT_LIMIT
) -> FindQuery:
    """Check a word search before any connection is opened. Raises ``ValueError`` for a
    text that is not a string or is too long, and for a bad limit."""
    if not isinstance(text, str):
        raise ValueError("the search text must be a string")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(
            f"the search text is {len(text)} characters; at most {MAX_TEXT_LENGTH} are allowed"
        )
    return FindQuery(
        # NUL cannot reach PostgreSQL, and it splits words like any other non-letter.
        text=text.replace("\x00", " "),
        filters=filters if filters is not None else Filters(),
        limit=check_limit(limit),
    )


#: One word's part of a score, from the stored weights: title and tags (A), the summary (B),
#: and the text (D), damped for long records. ts_rank's weights are listed as {D, C, B, A}.
_WORD_PART = (
    "ts_rank('{0,0,0,1}'::float4[], f.search_tsv, i.q)"
    " + 0.3 * ts_rank('{0,0,1,0}'::float4[], f.search_tsv, i.q)"
    " + 1.5 * ts_rank('{1,0,0,0}'::float4[], f.search_tsv, i.q)"
    " / (1 + 2 * ln(1 + length(f.search_tsv) / 200.0))"
)


def _find_sql(
    corpus: Sequence[Source], sources: Sequence[Source], query: FindQuery
) -> tuple[str, list[object]]:
    """The ranking proven on the live records (``search_live_check.py``, ``ranked``).

    Words: the search text split by the stored text's rule, common English words dropped
    unless nothing else is left. idf = ln(1 + N / n), counted over ``corpus``, so filters
    never change it; a word no record of the corpus holds is left out. Score: the sum of
    idf x the word's part, times (matched idf / idf of every word that occurs) ^ 0.5.
    Equal scores: newest change, then uuid. Every match is scored from the stored column;
    text is read and an excerpt built only for the records returned.

    Joining an empty ``tsvector`` in a subquery kept apart by ``OFFSET 0`` unpacks a record's
    stored column once, instead of several times for every word. On 6,600 made-up records
    this took a search for eight very common words from 4.7 s to 0.6 s.
    """
    params: list[object] = [query.text]
    counted = []
    for source in corpus:
        counted.append(f"(SELECT count(*) FROM {source.table} WHERE ({source.where}))")
        params.extend(source.params)
    with_word = []
    for source in corpus:
        with_word.append(
            f"(SELECT count(*) FROM {source.table} WHERE ({source.where}) "
            "AND search_tsv @@ t.q)"
        )
        params.extend(source.params)
    found = []
    for number, source in enumerate(sources):
        where, where_params = filter_sql(source.table, query.filters)
        found.append(
            f"SELECT {number} AS src, id, uuid, modified_date, search_tsv "
            f"FROM {source.table}, any_word a "
            f"WHERE {' AND '.join([f'({source.where})', *where])} AND search_tsv @@ a.q"
        )
        params.extend(source.params)
        params.extend(where_params)
    params.append(query.limit)
    shown = []
    for number, source in enumerate(sources):
        owner = "r.agent_id" if source.table in _AGENT_TABLES else "NULL::text AS agent_id"
        shown.append(
            f"SELECT top.total, top.score, r.uuid, {owner}, r.record_type, r.project, r.title, "
            "r.content_summary, r.tags, r.created_date, r.modified_date, r.archived_date, "
            "ts_headline('simple', coalesce(r.full_content, ''), a.q, "
            "'StartSel=\"\", StopSel=\"\", MaxWords=40, MinWords=10, MaxFragments=0') "
            f"AS snippet FROM top JOIN {source.table} r ON top.src = {number} AND r.id = top.id "
            "CROSS JOIN any_word a"
        )
    sql = f"""
WITH raw_terms AS MATERIALIZED (
  SELECT t.lexeme AS w, ts_lexize('english_stem', t.lexeme) = '{{}}' AS common
  FROM unnest(to_tsvector('simple', regexp_replace(%s, '[^[:alnum:]]+', ' ', 'g'))) t),
terms AS (
  SELECT w, quote_literal(w)::tsquery AS q FROM raw_terms r
  WHERE NOT common OR NOT EXISTS (SELECT 1 FROM raw_terms x WHERE NOT x.common)),
corpus AS (SELECT ({' + '.join(counted)})::float8 AS n),
idf AS MATERIALIZED (
  SELECT t.w, t.q, ln(1 + c.n / df.n) AS idf
  FROM terms t CROSS JOIN corpus c
  CROSS JOIN LATERAL (SELECT ({' + '.join(with_word)})::float8 AS n) df
  WHERE df.n > 0),
any_word AS (SELECT string_agg(quote_literal(w), ' | ')::tsquery AS q FROM idf),
found AS ({' UNION ALL '.join(found)}),
scored AS (
  SELECT f.src, f.id, f.uuid, f.modified_date, s.score
  FROM (SELECT src, id, uuid, modified_date, search_tsv || ''::tsvector AS search_tsv
        FROM found OFFSET 0) f
  CROSS JOIN LATERAL (
    SELECT sum(i.idf * ({_WORD_PART}))
      * power(sum(i.idf) / (SELECT sum(idf) FROM idf), 0.5) AS score
    FROM idf i WHERE f.search_tsv @@ i.q) s),
top AS (
  SELECT src, id, score, count(*) OVER () AS total FROM scored
  ORDER BY score DESC, modified_date DESC, uuid LIMIT %s)
{' UNION ALL '.join(shown)}
ORDER BY score DESC, modified_date DESC, uuid"""
    return sql, params


def find(
    conn: psycopg.Connection,
    corpus: Sequence[Source],
    sources: Sequence[Source],
    query: FindQuery,
) -> Page[SearchHit]:
    """Run a word search over ``sources``, best match first, with idf counted over
    ``corpus``. A view passes its whole boundary as ``corpus`` and its readable part, which
    may be narrower, as ``sources``. A text without words finds nothing."""
    if not sources or not corpus or not query.text.strip():
        return Page(total=0, hits=[])
    sql, params = _find_sql(corpus, sources, query)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return Page(total=rows[0]["total"] if rows else 0, hits=[row_to_hit(row) for row in rows])


# --- regex search ---


@dataclass(frozen=True)
class GrepQuery:
    """A checked regex search. Build it with ``grep_query``."""

    pattern: str
    case_sensitive: bool
    filters: Filters
    limit: int

    @property
    def flags(self) -> str:
        # `n`: `^` and `$` match at line ends and `.` stops at one. `i`: ignore case.
        return "n" if self.case_sensitive else "in"


def grep_query(
    pattern: str,
    *,
    case_sensitive: bool = False,
    filters: Filters | None = None,
    limit: int = DEFAULT_LIMIT,
) -> GrepQuery:
    """Check a regex search before any connection is opened.

    Raises ``InvalidPattern`` for an empty or too long pattern, and ``ValueError`` for a bad
    limit. Whether PostgreSQL can compile the pattern is only known when it runs.
    """
    if not isinstance(pattern, str) or not pattern:
        raise InvalidPattern("the pattern is empty")
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise InvalidPattern(
            f"the pattern is {len(pattern)} characters; at most {MAX_PATTERN_LENGTH} are allowed"
        )
    if "\x00" in pattern:
        raise InvalidPattern("the pattern contains a NUL character")
    return GrepQuery(
        pattern=pattern,
        case_sensitive=bool(case_sensitive),
        filters=filters if filters is not None else Filters(),
        limit=check_limit(limit),
    )


#: The fields a pattern is matched against, in the order a hit reports them. Tags are one
#: per line, so `^` and `$` mean the start and end of a tag.
_TAG_LINES = (
    "array_to_string(ARRAY(SELECT jsonb_array_elements_text(coalesce(tags, '[]')::jsonb)), "
    "chr(10))"
)
_FIELDS = (
    ("text", "coalesce(full_content, '')"),
    ("title", "coalesce(title, '')"),
    ("summary", "coalesce(content_summary, '')"),
    ("tags", _TAG_LINES),
)
_HIT_COLUMNS = (
    "uuid, agent_id, record_type, project, title, content_summary, tags, "
    "created_date, modified_date, archived_date"
)


def _grep_sql(sources: Sequence[Source], query: GrepQuery) -> tuple[str, list[object]]:
    parts: list[str] = []
    params: list[object] = []
    for source in sources:
        owner = "agent_id" if source.table in _AGENT_TABLES else "NULL::text AS agent_id"
        positions = ", ".join(
            f"regexp_instr({expr}, %s, 1, 1, 0, %s) AS {name}_at" for name, expr in _FIELDS
        )
        for _ in _FIELDS:
            params.extend([query.pattern, query.flags])
        where, where_params = filter_sql(source.table, query.filters)
        parts.append(
            f"SELECT uuid, {owner}, record_type, project, title, content_summary, tags, "
            f"created_date, modified_date, archived_date, full_content, {positions} "
            f"FROM {source.table} WHERE {' AND '.join([f'({source.where})', *where])}"
        )
        params.extend(source.params)
        params.extend(where_params)
    matched = " OR ".join(f"{name}_at > 0" for name, _ in _FIELDS)
    # Only the text up to the end of the matching line travels: enough to cut the line and
    # find the dated heading above it, without sending a long episode whole.
    line_end = "strpos(substr(full_content, text_at), chr(10))"
    head = (
        f"CASE WHEN text_at > 0 THEN left(full_content, CASE WHEN {line_end} = 0 "
        f"THEN length(full_content) ELSE text_at - 1 + {line_end} END) END AS text_head"
    )
    sql = (
        f"WITH found AS ({' UNION ALL '.join(parts)}) "
        f"SELECT {_HIT_COLUMNS}, text_at, title_at, summary_at, tags_at, {head}, "
        "count(*) OVER () AS total "
        f"FROM found WHERE {matched} "
        "ORDER BY modified_date DESC, created_date DESC, uuid LIMIT %s"
    )
    params.append(query.limit)
    return sql, params


def grep(conn: psycopg.Connection, sources: Sequence[Source], query: GrepQuery) -> Page[GrepHit]:
    """Run a regex search over ``sources`` on ``conn``, newest change first.

    Anything the connection did before is committed first, so the search runs in a
    transaction of its own that is read-only from its start. Raises ``InvalidPattern`` when
    PostgreSQL rejects the pattern and ``PatternTimeout`` when it runs past
    ``GREP_TIMEOUT_MS``; neither message contains the pattern.
    """
    import psycopg

    if not sources:
        return Page(total=0, hits=[])
    sql, params = _grep_sql(sources, query)
    conn.commit()
    conn.read_only = True
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT set_config('statement_timeout', %s, true)", (str(GREP_TIMEOUT_MS),)
            )
            # Compiles the pattern even when no row would reach it, so a bad one always fails.
            cur.execute("SELECT regexp_like('', %s, %s)", (query.pattern, query.flags))
            cur.execute(sql, params)
            rows = cur.fetchall()
    except psycopg.errors.InvalidRegularExpression as exc:
        reason = exc.diag.message_primary or "invalid regular expression"
        raise InvalidPattern(reason) from None
    except psycopg.errors.QueryCanceled:
        raise PatternTimeout(GREP_TIMEOUT_MS / 1000) from None
    return Page(total=rows[0]["total"] if rows else 0, hits=[_grep_hit(row) for row in rows])


def _line_at(text: str, position: int) -> str:
    """The line of ``text`` holding 1-based character ``position``, cut to ``MAX_LINE``."""
    index = position - 1
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    line = text[start : len(text) if end < 0 else end].rstrip("\r")
    return clip_line(line, index - start)


def clip_line(line: str, index: int) -> str:
    """``line`` when it fits in ``MAX_LINE`` characters; otherwise a window around character
    ``index``, the start of the match, with ``…`` on each side that was cut. The result,
    markers included, is never longer than ``MAX_LINE``."""
    if len(line) <= MAX_LINE:
        return line
    room = MAX_LINE - 2  # a window cut on both sides
    start = index - room // 2
    if start <= 0:
        return line[: MAX_LINE - 1] + _CUT
    if start + room >= len(line):
        return _CUT + line[len(line) - (MAX_LINE - 1) :]
    return _CUT + line[start : start + room] + _CUT


def _grep_hit(row: Row) -> GrepHit:
    tags = json.loads(row["tags"]) if row["tags"] else []
    record_type = RecordType(row["record_type"])
    values = {
        "text": row["text_head"] or "",
        "title": row["title"] or "",
        "summary": row["content_summary"] or "",
        "tags": "\n".join(tags),
    }
    matched_in = next(name for name, _ in _FIELDS if row[f"{name}_at"] > 0)
    position = row[f"{matched_in}_at"]
    entry = cursor = None
    if matched_in == "text" and record_type is RecordType.episode:
        found = entry_at(values["text"], position - 1)
        if found is not None:
            entry, cursor = found
    return GrepHit(
        uuid=row["uuid"],
        agent_id=row["agent_id"],
        record_type=record_type,
        project=row["project"],
        title=row["title"],
        content_summary=row["content_summary"],
        tags=tags,
        created_date=row["created_date"],
        modified_date=row["modified_date"],
        archived_date=row["archived_date"],
        matched_in=matched_in,
        line=_line_at(values[matched_in], position),
        entry=entry,
        cursor=cursor,
    )

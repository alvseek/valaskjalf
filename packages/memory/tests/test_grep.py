"""Regex search on the memory view, against PostgreSQL built from Munnin's migrations.

The records are made up. Each test inserts only what it needs, so a count is exact.
"""

from __future__ import annotations

import threading
import time
import uuid as uuidlib
from typing import Any

import pytest

from valaskjalf_memory import search
from valaskjalf_memory.entities import MemoryRecord, RecordType, SharedRecord
from valaskjalf_memory.episode_page import page_body
from valaskjalf_memory.errors import InvalidPattern, NeedsPostgres, PatternTimeout
from valaskjalf_memory.search import Filters, Source


def _mem(content: str = "", *, agent: str = "meta", **kw: Any) -> MemoryRecord:
    kw.setdefault("record_type", RecordType.knowledge)
    return MemoryRecord(
        uuid=kw.pop("uuid", str(uuidlib.uuid4())), user_id="", agent_id=agent,
        full_content=content, **kw,
    )


def _shared(content: str = "", **kw: Any) -> SharedRecord:
    kw.setdefault("record_type", RecordType.reasoning)
    return SharedRecord(
        uuid=kw.pop("uuid", str(uuidlib.uuid4())), user_id="", full_content=content, **kw
    )


def _uuids(page) -> list[str]:
    return [hit.uuid for hit in page.hits]


@pytest.fixture
def view(pg_store):
    return pg_store.memory()


# --- matching ---


def test_alternation_finds_each_wording(view) -> None:
    view.insert(_mem("keep the laptop keep-awake while working", uuid="a1"))
    view.insert(_mem("the PC went to standby", uuid="a2"))
    view.insert(_mem("nothing about power", uuid="a3"))
    page = view.grep("keep-awake|standby")
    assert sorted(_uuids(page)) == ["a1", "a2"]
    assert page.total == 2


def test_line_start_and_end_are_line_ends_not_text_ends(view) -> None:
    view.insert(_mem("intro\ndeploy the server\nall done", uuid="s1"))
    view.insert(_mem("we deploy later", uuid="s2"))
    assert _uuids(view.grep("^deploy")) == ["s1"]
    assert _uuids(view.grep("server$")) == ["s1"]
    assert view.grep("^deploy").hits[0].line == "deploy the server"


def test_dot_does_not_cross_a_line(view) -> None:
    view.insert(_mem("alpha\nbeta", uuid="d1"))
    assert view.grep("alpha.beta").total == 0
    assert _uuids(view.grep("alpha\\nbeta")) == ["d1"]


def test_case_is_ignored_unless_asked(view) -> None:
    view.insert(_mem("Pystray checkmark", uuid="c1"))
    assert _uuids(view.grep("pystray")) == ["c1"]
    assert view.grep("pystray", case_sensitive=True).total == 0
    assert _uuids(view.grep("Pystray", case_sensitive=True)) == ["c1"]


@pytest.mark.parametrize(
    ("field", "record", "line"),
    [
        ("title", {"title": "pangolin notes"}, "pangolin notes"),
        ("summary", {"content_summary": "about the pangolin"}, "about the pangolin"),
        ("tags", {"tags": ["misc", "pangolin-care"]}, "pangolin-care"),
        ("text", {}, "a pangolin line"),
    ],
)
def test_a_match_in_one_field_only_is_found_and_named(view, field, record, line) -> None:
    content = "first line\na pangolin line\nlast" if field == "text" else "unrelated words"
    defaults = {"title": "plain", "content_summary": "plain", "tags": ["misc"]}
    view.insert(_mem(content, uuid="f1", **{**defaults, **record}))
    page = view.grep("pangolin")
    assert _uuids(page) == ["f1"]
    assert page.hits[0].matched_in == field
    assert page.hits[0].line == line


def test_the_text_is_reported_before_the_title(view) -> None:
    view.insert(_mem("body has rollback here", uuid="t1", title="rollback plan"))
    hit = view.grep("rollback").hits[0]
    assert (hit.matched_in, hit.line) == ("text", "body has rollback here")


LONG = 2000


@pytest.mark.parametrize(
    ("at", "head_cut", "tail_cut"),
    [(0, False, True), (LONG // 2, True, True), (LONG - 6, True, False)],
    ids=["start", "middle", "end"],
)
def test_a_long_line_is_cut_around_the_match(view, at, head_cut, tail_cut) -> None:
    line = ("x" * at + "needle" + "y" * LONG)[:LONG]
    view.insert(_mem(f"before\n{line}\nafter", uuid="long"))
    got = view.grep("needle").hits[0].line
    assert len(got) <= search.MAX_LINE
    assert "needle" in got
    assert got.startswith("\u2026") is head_cut
    assert got.endswith("\u2026") is tail_cut
    assert got.strip("\u2026") in line


def test_a_line_of_exactly_the_limit_is_whole(view) -> None:
    line = "needle" + "z" * (search.MAX_LINE - 6)
    view.insert(_mem(line, uuid="fits"))
    assert view.grep("needle").hits[0].line == line


def test_a_tag_is_one_line(view) -> None:
    view.insert(_mem("x", uuid="g1", tags=["anti-rollback", "menu-caching"]))
    view.insert(_mem("x", uuid="g2", tags=["menu-caching-old"]))
    assert _uuids(view.grep("^menu-caching$")) == ["g1"]


def test_the_hit_carries_metadata_not_the_body(view) -> None:
    view.insert(_mem("long body with a marker", uuid="m1", title="T", project="p", tags=["x"],
                     record_type=RecordType.episode))
    view.insert_shared(_shared("shared marker", uuid="m2"))
    hits = {hit.uuid: hit for hit in view.grep("marker").hits}
    hit = hits["m1"]
    assert (hit.agent_id, hit.record_type, hit.title, hit.project, hit.tags) == (
        "meta", RecordType.episode, "T", "p", ["x"]
    )
    assert hits["m2"].agent_id is None
    assert not hasattr(hit, "full_content")


def test_newest_change_comes_first(view) -> None:
    for uuid, modified in (("n1", "2026-01-02"), ("n2", "2026-03-01"), ("n3", "2026-02-01")):
        view.insert(_mem("same word", uuid=uuid, created_date="2026-01-01",
                         modified_date=modified))
    view.insert_shared(_shared("same word", uuid="n4", created_date="2026-01-01",
                               modified_date="2026-02-15"))
    assert _uuids(view.grep("same")) == ["n2", "n4", "n3", "n1"]


# --- the dated entry in an episode ---

EPISODE = (
    "Preamble line\n"
    "### 2026-12-29 10.05 - Tray icon\n"
    "the stale checkmark again\n"
    "```\n"
    "### 2026-12-28 09.00 - inside a fence\n"
    "fenced checkmark\n"
    "```\n"
    "### 2026-12-27 08.00 - Older work\n"
    "older text\n"
)


def test_an_episode_match_names_its_dated_entry(view) -> None:
    view.insert(_mem(EPISODE, uuid="e1", record_type=RecordType.episode))
    hit = view.grep("stale checkmark").hits[0]
    assert (hit.line, hit.entry, hit.cursor) == (
        "the stale checkmark again", "2026-12-29 10.05 - Tray icon", "2026-12-29 10.05"
    )
    # A heading inside a fence is code, so the fenced line still belongs to the first entry.
    assert view.grep("fenced").hits[0].cursor == "2026-12-29 10.05"
    assert view.grep("older text").hits[0].entry == "2026-12-27 08.00 - Older work"


def test_the_cursor_opens_the_page_that_holds_the_line(view) -> None:
    view.insert(_mem(EPISODE, uuid="e2", record_type=RecordType.episode))
    hit = view.grep("older text").hits[0]
    page = page_body(EPISODE, cursor=hit.cursor, limit=1)
    assert hit.line in page.content


def test_the_preamble_and_other_types_have_no_entry(view) -> None:
    view.insert(_mem(EPISODE, uuid="e3", record_type=RecordType.episode))
    view.insert(_mem(EPISODE.replace("Preamble", "Knowledge"), uuid="e4"))
    assert view.grep("Preamble").hits[0].entry is None
    hit = view.grep("^older text").hits
    assert {h.uuid: h.entry for h in hit}["e4"] is None


def test_an_episode_title_match_has_no_entry(view) -> None:
    view.insert(_mem("no match here", uuid="e5", record_type=RecordType.episode,
                     title="Weekly zebra"))
    hit = view.grep("zebra").hits[0]
    assert (hit.matched_in, hit.entry, hit.cursor) == ("title", None, None)


# --- filters, limit and total ---


@pytest.fixture
def corpus(view):
    view.insert(_mem("token alpha", uuid="r1", record_type=RecordType.episode, project="p1",
                     tags=["deploy"]))
    view.insert(_mem("token beta", uuid="r2", agent="other", record_type=RecordType.reasoning,
                     tags=["deploy-old"]))
    view.insert(_mem("token gamma", uuid="r3", record_type=RecordType.knowledge, tags=["deploy"]))
    view.insert_shared(_shared("token shared", uuid="r4", tags=["deploy"]))
    view.insert(_mem("token archived", uuid="r5", record_type=RecordType.episode, project="p1"))
    view.archive("r5")
    return view


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (Filters(), {"r1", "r2", "r3", "r4", "r5"}),
        (Filters(agent_id="meta"), {"r1", "r3", "r5"}),
        (Filters(agent_id="other"), {"r2"}),
        (Filters(record_type=RecordType.episode), {"r1", "r5"}),
        (Filters(record_type=RecordType.reasoning), {"r2", "r4"}),
        (Filters(project="p1"), {"r1", "r5"}),
        (Filters(tag="deploy"), {"r1", "r3", "r4"}),
        (Filters(include_archived=False), {"r1", "r2", "r3", "r4"}),
        (Filters(agent_id="meta", tag="deploy", include_archived=False), {"r1", "r3"}),
        (Filters(record_type=RecordType.episode, project="p1", include_archived=False), {"r1"}),
        (Filters(tag="nope"), set()),
    ],
)
def test_filters_alone_and_combined(corpus, filters, expected) -> None:
    page = corpus.grep("token", filters=filters)
    assert set(_uuids(page)) == expected
    assert page.total == len(expected)


def test_the_limit_caps_hits_and_the_total_counts_all(view) -> None:
    for i in range(5):
        view.insert(_mem("many", uuid=f"l{i}", modified_date=f"2026-01-0{i + 1}",
                         created_date="2026-01-01"))
    page = view.grep("many", limit=2)
    assert (page.total, _uuids(page)) == (5, ["l4", "l3"])
    assert view.grep("absent").total == 0


def test_the_default_limit_is_twenty(view) -> None:
    for i in range(search.DEFAULT_LIMIT + 1):
        view.insert(_mem("bulk", uuid=f"b{i:02d}"))
    page = view.grep("bulk")
    assert (page.total, len(page.hits)) == (21, 20)
    assert len(view.grep("bulk", limit=100).hits) == 21


@pytest.mark.parametrize("limit", [0, 101, -1, True, 2.0, "5"])
def test_a_limit_outside_one_to_a_hundred_is_refused(view, limit) -> None:
    with pytest.raises(ValueError, match="limit"):
        view.grep("x", limit=limit)


# --- the boundary holds under every filter ---


@pytest.fixture
def outside(pg_store, view):
    """Records no memory search may show, all containing 'secret'."""
    pg_store.memory("bob").insert(_mem("secret of bob", uuid="o1"))
    pg_store.memory("bob").insert_shared(_shared("secret shared by bob", uuid="o2"))
    view.insert(_mem("secret deleted", uuid="o3"))
    view.soft_delete("o3")
    view.insert(_mem("secret project note", uuid="o4", project="p1"))
    view.insert_shared(_shared("secret shared note", uuid="o5", record_type=RecordType.knowledge,
                               project="p1"))
    view.insert(_mem("secret visible", uuid="v1", record_type=RecordType.episode, project="p1"))
    return view


@pytest.mark.parametrize(
    "filters",
    [
        Filters(),
        Filters(agent_id="meta"),
        Filters(project="p1"),
        Filters(record_type=RecordType.knowledge),
        Filters(record_type=RecordType.knowledge, project="p1"),
        Filters(include_archived=False),
    ],
)
def test_other_accounts_deleted_records_and_project_notes_never_appear(outside, filters):
    found = set(_uuids(outside.grep("secret", filters=filters)))
    assert not found & {"o1", "o2", "o3", "o4", "o5"}


def test_the_other_account_sees_only_its_own(pg_store, outside) -> None:
    assert sorted(_uuids(pg_store.memory("bob").grep("secret"))) == ["o1", "o2"]


# --- refusals and safety ---


@pytest.mark.parametrize("pattern", ["(unclosed", "a{2,1}", "[z-a]"])
def test_an_invalid_pattern_is_a_clear_error_even_with_no_records(view, pattern) -> None:
    with pytest.raises(InvalidPattern, match="invalid regular expression") as caught:
        view.grep(pattern)
    assert pattern not in str(caught.value)


def test_an_empty_or_too_long_pattern_is_refused_before_the_query(view) -> None:
    with pytest.raises(InvalidPattern, match="empty"):
        view.grep("")
    with pytest.raises(InvalidPattern, match="at most 500"):
        view.grep("a" * 501)
    assert view.grep("a" * 500).total == 0


def test_the_search_runs_read_only(pg_store, view) -> None:
    """A condition that tries to write is refused by PostgreSQL itself."""
    pg_store.run(
        "CREATE FUNCTION grep_writes() RETURNS boolean LANGUAGE sql AS "
        "$$ INSERT INTO account (user_id, created_date) VALUES ('w', 'w') RETURNING true $$"
    )
    view.insert(_mem("anything", uuid="w1"))
    import psycopg

    query = search.grep_query("anything")
    with psycopg.connect(pg_store.target, row_factory=psycopg.rows.dict_row) as conn:
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            search.grep(conn, [Source("memory_record", "grep_writes()")], query)
    assert pg_store.run("SELECT user_id FROM account WHERE user_id = 'w'") == []


def test_first_connection_work_is_kept_when_grep_comes_first(pg_store) -> None:
    def prepare(conn) -> None:
        conn.execute("INSERT INTO account (user_id, created_date) VALUES ('prep', 'x')")

    view = pg_store.memory(prepare=prepare)
    assert view.grep("nothing").total == 0
    assert pg_store.run("SELECT user_id FROM account WHERE user_id = 'prep'") == [("prep",)]


#: PostgreSQL's regex engine handles most patterns quickly; back-references force it to
#: try every split, which over ~1,000 characters runs far past the 3-second limit.
SLOW_PATTERN = r"(.*)(.*)(.*)\3\2\1$"


def test_a_slow_pattern_is_stopped_while_another_request_answers(view) -> None:
    view.insert(_mem("ab" * 500 + "c", uuid="slow"))
    view.insert(_mem("quick answer", uuid="quick"))
    outcome: dict[str, object] = {}

    def slow() -> None:
        started = time.monotonic()
        try:
            view.grep(SLOW_PATTERN)
        except PatternTimeout as exc:
            outcome["error"] = exc
        outcome["seconds"] = time.monotonic() - started

    worker = threading.Thread(target=slow)
    worker.start()
    time.sleep(0.5)
    started = time.monotonic()
    assert _uuids(view.grep("quick")) == ["quick"]
    assert time.monotonic() - started < 1.5
    assert worker.is_alive(), "the slow pattern should still be running"
    worker.join(timeout=15)
    assert isinstance(outcome.get("error"), PatternTimeout)
    assert SLOW_PATTERN not in str(outcome["error"])
    assert 2.5 < outcome["seconds"] < 6
    # The view answers normally afterwards.
    assert view.grep("quick").total == 1


def test_sqlite_answers_that_regex_needs_postgres(tmp_path) -> None:
    from valaskjalf_memory.sqlite_memory import SqliteMemoryView

    with pytest.raises(NeedsPostgres, match="PostgreSQL"):
        SqliteMemoryView(tmp_path / "x.db", user_id="alvi").grep("anything")

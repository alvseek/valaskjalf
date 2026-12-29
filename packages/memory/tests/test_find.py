"""Word search on the memory view, against PostgreSQL built from Munnin's migrations.

The ranking is the one proven on the live records; these tests use made-up records whose
order follows from that formula. One test recomputes it in Python from PostgreSQL's own
``ts_rank`` values, so the SQL is checked against the formula as written in the plan.
"""

from __future__ import annotations

import math
import uuid as uuidlib
from typing import Any

import pytest

from valaskjalf_memory import search
from valaskjalf_memory.entities import MemoryRecord, RecordType, SharedRecord
from valaskjalf_memory.errors import NeedsPostgres
from valaskjalf_memory.search import Filters


def _mem(content: str = "", *, agent: str = "meta", **kw: Any) -> MemoryRecord:
    kw.setdefault("record_type", RecordType.episode)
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


def _words(count: int) -> str:
    """A text of ``count`` different words: ``length(search_tsv)`` counts distinct words, so
    one word repeated is a short text however often it appears."""
    return " ".join(f"word{i}" for i in range(count))


def _filler(view, count: int, text: str = "unrelated words only") -> None:
    for _ in range(count):
        view.insert(_mem(text))


@pytest.fixture
def view(pg_store):
    return pg_store.memory()


# --- the ranking, recomputed ---


def _reference_order(pg_store, words: list[str]) -> list[str]:
    """The plan's formula in Python, from PostgreSQL's ts_rank of each word alone."""
    corpus = (
        "user_id = 'alvi' AND deleted_date IS NULL "
        "AND (record_type <> 'knowledge' OR project IS NULL)"
    )
    tables = ("memory_record", "shared_record")
    total = sum(pg_store.run(f"SELECT count(*) FROM {t} WHERE {corpus}")[0][0] for t in tables)
    idf = {}
    for w in words:
        df = sum(
            pg_store.run(f"SELECT count(*) FROM {t} WHERE {corpus} AND search_tsv @@ ?::tsquery",
                         (f"'{w}'",))[0][0]
            for t in tables
        )
        if df:
            idf[w] = math.log(1 + total / df)
    scores: dict[str, tuple[float, str]] = {}
    for t in tables:
        for uuid, modified, length in pg_store.run(
            f"SELECT uuid, modified_date, length(search_tsv) FROM {t} WHERE {corpus}"
        ):
            weighted, matched = 0.0, 0.0
            for w, word_idf in idf.items():
                a, b, d, hit = pg_store.run(
                    f"SELECT ts_rank('{{0,0,0,1}}', search_tsv, ?::tsquery), "
                    f"ts_rank('{{0,0,1,0}}', search_tsv, ?::tsquery), "
                    f"ts_rank('{{1,0,0,0}}', search_tsv, ?::tsquery), "
                    f"search_tsv @@ ?::tsquery FROM {t} WHERE uuid = ?",
                    (f"'{w}'",) * 4 + (uuid,),
                )[0]
                if hit:
                    part = a + 0.3 * b + 1.5 * d / (1 + 2 * math.log(1 + length / 200))
                    weighted += word_idf * part
                    matched += word_idf
            if matched:
                scores[uuid] = (weighted * math.sqrt(matched / sum(idf.values())), modified)
    by_newest = sorted(scores, key=lambda u: (scores[u][1], u), reverse=False)
    by_newest = sorted(by_newest, key=lambda u: scores[u][1], reverse=True)
    return sorted(by_newest, key=lambda u: scores[u][0], reverse=True)


def test_the_order_is_the_plans_formula(pg_store, view) -> None:
    long_text = _words(900)
    view.insert(_mem(long_text + " lantern", uuid="long-text", modified_date="2026-01-01",
                     created_date="2026-01-01"))
    view.insert(_mem("kestrel harbor lantern", uuid="short-text"))
    view.insert(_mem("nothing", uuid="in-title", title="kestrel"))
    view.insert(_mem("nothing", uuid="in-summary", content_summary="kestrel harbor"))
    view.insert_shared(_shared("nothing", uuid="in-tags", tags=["harbor"]))
    view.insert(_mem("lantern lantern lantern", uuid="repeated", title="lantern"))
    _filler(view, 6)
    _filler(view, 3, "lantern again")
    expected = _reference_order(pg_store, ["kestrel", "harbor", "lantern"])
    got = _uuids(view.find("kestrel harbor lantern", limit=100))
    assert got == expected
    assert len(got) == 9


# --- the kinds of search the plan lists ---


def test_a_question_finds_the_record_with_some_of_its_words(view) -> None:
    view.insert(_mem("the pystray menu shows a stale checkmark after a click", uuid="q1",
                     title="Tray icon checkmark"))
    view.insert(_mem("does the deploy show anything", uuid="q2"))
    _filler(view, 5)
    page = view.find("why does the tray icon show a stale checkmark")
    assert _uuids(page)[0] == "q1"
    assert set(_uuids(page)) == {"q1", "q2"}


def test_common_words_are_dropped_unless_nothing_else_is_left(view) -> None:
    view.insert(_mem("the the the and of", uuid="c1"))
    view.insert(_mem("one tray", uuid="c2"))
    assert _uuids(view.find("the tray")) == ["c2"]
    assert _uuids(view.find("the")) == ["c1"]
    assert _uuids(view.find("why the")) == ["c1"]


def test_common_words_with_a_filter_find_the_filtered_records(view) -> None:
    view.insert(_mem("what we did and why", uuid="p1-a", project="p1"))
    view.insert(_mem("what we did there", uuid="p2-a", project="p2"))
    view.insert(_mem("nothing in common", uuid="p1-b", project="p1"))
    page = view.find("what did we do", filters=Filters(project="p1"))
    assert (page.total, _uuids(page)) == (1, ["p1-a"])


@pytest.mark.parametrize(
    "field",
    [{"title": "anti-rollback guard"}, {"full_content": "an anti-rollback guard"},
     {"content_summary": "anti-rollback guard"}, {"tags": ["anti-rollback"]}],
    ids=["title", "text", "summary", "tags"],
)
def test_a_hyphenated_word_is_found_with_or_without_its_hyphen(view, field) -> None:
    """Every spelling becomes the same words, so the answer is the same list. (Whether the
    record is first depends on the field: a summary counts 0.3, so a short text holding one
    of the words can outrank it.)"""
    fields = dict(field)
    view.insert(_mem(fields.pop("full_content", "plain"), uuid="h1", **fields))
    view.insert(_mem("rollback alone", uuid="h2"))
    _filler(view, 4)
    pages = [view.find(text) for text in ("anti-rollback", "anti rollback", "Anti-Rollback")]
    assert "h1" in _uuids(pages[0])
    assert _uuids(pages[0]) == _uuids(pages[1]) == _uuids(pages[2])
    assert pages[0].total == 2


def test_a_word_only_in_the_summary_is_found(view) -> None:
    view.insert(_mem("body", uuid="s1", content_summary="mentions the okapi"))
    assert _uuids(view.find("okapi")) == ["s1"]


def test_an_exact_rule_name_puts_the_shared_rule_first(view) -> None:
    view.insert_shared(_shared("answer with the verdict, then the reasons", uuid="rule",
                               title="Verdict First"))
    for i in range(6):
        view.insert(_mem(_words(300) + " the verdict came first today",
                         uuid=f"ep{i}"))
    _filler(view, 4)
    page = view.find("Verdict First")
    assert _uuids(page)[0] == "rule"
    assert page.total == 7


def test_more_of_the_words_ranks_higher(view) -> None:
    view.insert(_mem("kestrel", uuid="one"))
    view.insert(_mem("kestrel harbor", uuid="both"))
    _filler(view, 4)
    assert _uuids(view.find("kestrel harbor")) == ["both", "one"]


def test_a_rarer_word_counts_more(view) -> None:
    view.insert(_mem("common", uuid="has-common", modified_date="2026-02-01",
                     created_date="2026-01-01"))
    view.insert(_mem("rare", uuid="has-rare", modified_date="2026-01-01",
                     created_date="2026-01-01"))
    _filler(view, 5, "common filler")
    assert _uuids(view.find("common rare"))[0] == "has-rare"


def test_title_counts_more_than_summary_and_long_text_is_damped(view) -> None:
    view.insert(_mem("x", uuid="title", title="okapi"))
    view.insert(_mem("x", uuid="summary", content_summary="okapi"))
    view.insert(_mem("okapi " + _words(2000), uuid="long"))
    # The same text match in a short record outweighs the title, as the live tuning found.
    view.insert(_mem("okapi", uuid="short"))
    _filler(view, 4)
    assert _uuids(view.find("okapi")) == ["short", "title", "summary", "long"]


def test_equal_scores_put_the_newest_change_first_then_the_uuid(view) -> None:
    for uuid, modified in (("t-b", "2026-01-01"), ("t-a", "2026-01-01"), ("t-c", "2026-03-01")):
        view.insert(_mem("same words", uuid=uuid, created_date="2026-01-01",
                         modified_date=modified))
    assert _uuids(view.find("same")) == ["t-c", "t-a", "t-b"]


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
    page = corpus.find("token", filters=filters)
    assert set(_uuids(page)) == expected
    assert page.total == len(expected)


def test_filters_do_not_change_idf(view) -> None:
    """``alpha`` is common across the account and ``beta`` rare, so ``beta`` ranks first.
    Counted inside the filter, both would be equally rare and the newer ``alpha`` record
    would win the tie."""
    view.insert(_mem("x", uuid="has-alpha", title="alpha", modified_date="2026-02-01",
                     created_date="2026-01-01"))
    view.insert(_mem("x", uuid="has-beta", title="beta", modified_date="2026-01-01",
                     created_date="2026-01-01"))
    for _ in range(5):
        view.insert(_mem("alpha elsewhere", agent="other"))
    _filler(view, 3)
    assert _uuids(view.find("alpha beta", filters=Filters(agent_id="meta"))) == [
        "has-beta", "has-alpha"
    ]


def test_the_limit_caps_hits_and_the_total_counts_all(view) -> None:
    for i in range(25):
        view.insert(_mem("many", uuid=f"l{i:02d}"))
    page = view.find("many")
    assert (page.total, len(page.hits)) == (25, search.DEFAULT_LIMIT)
    assert (view.find("many", limit=3).total, len(view.find("many", limit=3).hits)) == (25, 3)
    assert len(view.find("many", limit=100).hits) == 25


@pytest.mark.parametrize("limit", [0, 101, True, "5"])
def test_a_limit_outside_one_to_a_hundred_is_refused(view, limit) -> None:
    with pytest.raises(ValueError, match="limit"):
        view.find("x", limit=limit)


@pytest.mark.parametrize("text", ["", "   ", "---", "\x00"])
def test_a_text_without_words_finds_nothing(view, text) -> None:
    view.insert(_mem("words"))
    assert view.find(text).total == 0


def test_hits_carry_an_excerpt_and_metadata_only(view) -> None:
    view.insert(_mem(" ".join(["filler"] * 100) + " the okapi lives here " +
                     " ".join(["tail"] * 100), uuid="x1", title="Notes", tags=["zoo"]))
    hit = view.find("okapi").hits[0]
    assert "okapi" in hit.snippet and len(hit.snippet) < 400
    assert (hit.title, hit.tags, hit.agent_id) == ("Notes", ["zoo"], "meta")
    assert not hasattr(hit, "full_content")


# --- the boundary holds under every filter ---


@pytest.fixture
def outside(pg_store, view):
    """Records no memory search may show, all containing 'secret'."""
    pg_store.memory("bob").insert(_mem("secret of bob", uuid="o1"))
    pg_store.memory("bob").insert_shared(_shared("secret shared by bob", uuid="o2"))
    view.insert(_mem("secret deleted", uuid="o3"))
    view.soft_delete("o3")
    view.insert(_mem("secret project note", uuid="o4", record_type=RecordType.knowledge,
                     project="p1"))
    view.insert_shared(_shared("secret shared note", uuid="o5", record_type=RecordType.knowledge,
                               project="p1"))
    view.insert(_mem("secret visible", uuid="v1", project="p1"))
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
    found = set(_uuids(outside.find("secret", filters=filters)))
    assert not found & {"o1", "o2", "o3", "o4", "o5"}


def test_the_other_account_sees_only_its_own(pg_store, outside) -> None:
    assert sorted(_uuids(pg_store.memory("bob").find("secret"))) == ["o1", "o2"]


# --- SQLite keeps today's matching ---


@pytest.fixture
def sqlite_view(tmp_path):
    from conftest import _build

    return _build("sqlite", tmp_path).memory()


@pytest.mark.parametrize(
    "filters",
    [Filters(agent_id="meta"), Filters(record_type=RecordType.episode), Filters(project="p"),
     Filters(tag="t")],
)
def test_sqlite_answers_that_filters_need_postgres(sqlite_view, filters) -> None:
    with pytest.raises(NeedsPostgres, match="PostgreSQL"):
        sqlite_view.find("x", filters=filters)


def test_sqlite_has_the_limit_the_total_and_shared_after_agent_records(sqlite_view) -> None:
    sqlite_view.insert_shared(_shared("walrus", uuid="sh"))
    for i in range(3):
        sqlite_view.insert(_mem("walrus", uuid=f"ag{i}"))
    page = sqlite_view.find("walrus", limit=3)
    assert page.total == 4 and len(page.hits) == 3
    assert _uuids(sqlite_view.find("walrus"))[-1] == "sh"
    sqlite_view.archive("sh")
    assert sqlite_view.find("walrus", filters=Filters(include_archived=False)).total == 3


def test_a_search_text_longer_than_the_limit_is_refused() -> None:
    assert search.find_query("a" * search.MAX_TEXT_LENGTH).text
    with pytest.raises(ValueError, match="at most 1000"):
        search.find_query("a" * (search.MAX_TEXT_LENGTH + 1))

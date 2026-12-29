"""Both searches over project notes, on the project view (PostgreSQL only, as Hermod runs).

Every record below contains the word ``beacon``, so each test only has to say which of them
a search may show.
"""

from __future__ import annotations

import pytest

from valaskjalf_memory.entities import MemoryRecord, RecordType, SharedRecord
from valaskjalf_memory.search import Filters

WORD = "beacon"


def _uuids(page) -> list[str]:
    return sorted(hit.uuid for hit in page.hits)


def search_with(kind: str):
    """``find`` or ``grep``, called the same way."""
    def run(view, **filters):
        return getattr(view, kind)(WORD, filters=Filters(**filters))
    return run


SEARCHES = [search_with("find"), search_with("grep")]


@pytest.fixture
def notes(pg_store):
    view, memory = pg_store.project(), pg_store.memory()
    ids = {
        "shared-a": view.create_note(project="a", title="Shared A", full_content=f"{WORD} one",
                                     tags=["deploy"]),
        "shared-b": view.create_note(project="b", title="Shared B", full_content=f"{WORD} two"),
        "meta-a": view.create_note(project="a", title="Meta A", full_content=f"{WORD} three",
                                   agent_id="meta", tags=["deploy"]),
        "other-a": view.create_note(project="a", title="Other A", full_content=f"{WORD} four",
                                    agent_id="other"),
        "archived": view.create_note(project="a", title="Old", full_content=f"{WORD} five"),
        "deleted": view.create_note(project="a", title="Gone", full_content=f"{WORD} six"),
    }
    ids = {name: note.uuid for name, note in ids.items()}
    memory.archive(ids["archived"])
    memory.soft_delete(ids["deleted"])
    ids["map"] = view.create_map(project="a", full_content=f"{WORD} map").uuid
    # Memory, not notes: an episode with a project, and knowledge without one.
    memory.insert(MemoryRecord(uuid="episode", user_id="", agent_id="meta", project="a",
                               record_type=RecordType.episode, full_content=f"{WORD} episode"))
    memory.insert_shared(SharedRecord(uuid="knowledge", user_id="", full_content=f"{WORD} k",
                                      record_type=RecordType.knowledge))
    # Another account's notes.
    bob = pg_store.project("bob")
    ids["bob-shared"] = bob.create_note(project="a", title="Bob", full_content=WORD).uuid
    ids["bob-meta"] = bob.create_note(project="a", title="Bob M", full_content=WORD,
                                      agent_id="meta").uuid
    return view, ids


def _named(ids, *names):
    return sorted(ids[name] for name in names)


@pytest.mark.parametrize("run", SEARCHES, ids=["find", "grep"])
def test_shared_notes_by_default_and_never_maps_memory_or_old_notes(notes, run) -> None:
    view, ids = notes
    page = run(view)
    assert _uuids(page) == _named(ids, "shared-a", "shared-b")
    assert page.total == 2


@pytest.mark.parametrize("run", SEARCHES, ids=["find", "grep"])
def test_naming_an_agent_adds_its_own_notes_only(notes, run) -> None:
    view, ids = notes
    assert _uuids(run(view, agent_id="meta")) == _named(ids, "shared-a", "shared-b", "meta-a")
    assert _uuids(run(view, agent_id="other")) == _named(ids, "shared-a", "shared-b", "other-a")
    assert _uuids(run(view, agent_id="nobody")) == _named(ids, "shared-a", "shared-b")


@pytest.mark.parametrize("run", SEARCHES, ids=["find", "grep"])
def test_the_project_is_optional_and_narrows_when_given(notes, run) -> None:
    view, ids = notes
    assert _uuids(run(view, project="a")) == _named(ids, "shared-a")
    assert _uuids(run(view, project="a", agent_id="meta")) == _named(ids, "shared-a", "meta-a")
    assert _uuids(run(view, project="missing")) == []


@pytest.mark.parametrize("run", SEARCHES, ids=["find", "grep"])
def test_the_tag_filter_and_archived_notes(notes, run) -> None:
    view, ids = notes
    assert _uuids(run(view, tag="deploy", agent_id="meta")) == _named(ids, "shared-a", "meta-a")
    # Only live notes, whatever the archived filter says.
    assert ids["archived"] not in _uuids(run(view, include_archived=True))


@pytest.mark.parametrize("run", SEARCHES, ids=["find", "grep"])
def test_another_account_sees_only_its_own_notes(pg_store, notes, run) -> None:
    _, ids = notes
    bob = pg_store.project("bob")
    assert _uuids(run(bob)) == _named(ids, "bob-shared")
    assert _uuids(run(bob, agent_id="meta")) == _named(ids, "bob-shared", "bob-meta")


@pytest.mark.parametrize("run", SEARCHES, ids=["find", "grep"])
def test_the_memory_view_still_never_returns_notes(pg_store, notes, run) -> None:
    _, ids = notes
    found = set(_uuids(run(pg_store.memory())))
    assert found == {"episode", "knowledge"}


def test_a_note_hit_has_the_note_fields(notes) -> None:
    view, ids = notes
    hit = next(h for h in view.find(WORD, filters=Filters(agent_id="meta")).hits
               if h.uuid == ids["meta-a"])
    assert (hit.agent_id, hit.project, hit.title, hit.record_type) == (
        "meta", "a", "Meta A", RecordType.knowledge)
    assert WORD in hit.snippet
    line = next(h for h in view.grep(WORD).hits if h.uuid == ids["shared-a"]).line
    assert line == f"{WORD} one"


def test_naming_an_agent_does_not_change_the_ranking_of_shared_notes(pg_store) -> None:
    """idf is counted over every note of the account, so the shared notes keep their order
    whether or not an agent's notes are added to the answer."""
    view = pg_store.project()
    rare = view.create_note(project="a", title="rare", full_content="kestrel",
                            modified_date="2026-01-01", created_date="2026-01-01")
    common = view.create_note(project="a", title="common", full_content="harbor",
                              modified_date="2026-02-01", created_date="2026-01-01")
    for i in range(4):
        view.create_note(project="a", title=f"m{i}", full_content="harbor too", agent_id="meta")
    shared_only = [h.uuid for h in view.find("kestrel harbor").hits]
    assert shared_only == [rare.uuid, common.uuid]
    named = view.find("kestrel harbor", filters=Filters(agent_id="meta"))
    with_agent = [h.uuid for h in named.hits]
    assert [u for u in with_agent if u in shared_only] == shared_only

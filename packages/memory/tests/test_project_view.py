"""The project view, on PostgreSQL only: that is the only engine Hermod runs on."""

import pytest

from valaskjalf_memory import postgres_records
from valaskjalf_memory.entities import MemoryRecord, RecordType, SharedRecord
from valaskjalf_memory.errors import MissingAgent

PROJECT = "asgard"
LAYERS = [("memory_record", "shared_record"), ("shared_record", "memory_record")]


def note(view, *, private: bool, **fields):
    values = dict(project=PROJECT, title="build", full_content="body", content_summary="s",
                  tags=["a"]) | fields
    return view.create_note(agent_id="meta" if private else None, **values)


def move(view, uuid, *, private: bool, agent_id="meta"):
    """Move the note into the private layer, or into the shared one."""
    return view.demote_note(uuid, agent_id=agent_id) if private else view.promote_note(uuid)


def rows(store, uuid):
    """(table, deleted) for every row holding this ID."""
    return [
        (table, bool(row[0]))
        for table in ("memory_record", "shared_record")
        for row in store.run(f"SELECT deleted_date FROM {table} WHERE uuid=?", (uuid,))
    ]


def test_a_note_belongs_to_its_project_and_layer(pg_store):
    view = pg_store.project()
    shared, private = note(view, private=False), note(view, private=True)
    assert type(shared) is SharedRecord and isinstance(private, MemoryRecord)
    assert [n.uuid for n in view.list_shared_notes(project=PROJECT)] == [shared.uuid]
    assert [n.uuid for n in view.list_agent_notes(project=PROJECT, agent_id="meta")] == [
        private.uuid
    ]
    assert view.list_agent_notes(project=PROJECT, agent_id="other") == []
    assert view.list_shared_notes(project="elsewhere") == []
    bob = pg_store.project("bob")
    assert bob.list_shared_notes(project=PROJECT) == []
    assert bob.list_agent_notes(project=PROJECT, agent_id="meta") == []


def test_munnin_reads_a_project_note_by_id_but_never_lists_or_finds_it(pg_store):
    view, memory = pg_store.project(), pg_store.memory()
    for private in (False, True):
        created = note(view, private=private, full_content="zebra")
        assert memory.get(created.uuid).full_content == "zebra"
    assert memory.query() == [] and memory.query_shared() == []
    assert memory.search("zebra") == [] and memory.search_shared("zebra") == []
    assert memory.search_with_snippet("zebra") == []
    assert memory.search_shared_with_snippet("zebra") == []


def test_an_unknown_owner_is_refused(pg_store):
    view = pg_store.project()
    with pytest.raises(MissingAgent):
        view.create_note(project=PROJECT, title="t", full_content="b", agent_id="nobody")
    created = note(view, private=False)
    with pytest.raises(MissingAgent):
        view.demote_note(created.uuid, agent_id="nobody")
    assert rows(pg_store, created.uuid) == [("shared_record", False)]


@pytest.mark.parametrize("private", [True, False])
def test_a_note_moves_back_and_forth_with_its_id_and_latest_content(pg_store, private):
    view, memory = pg_store.project(), pg_store.memory()
    created = note(view, private=private, created_date="2026-01-01")
    for round_number in range(4):
        text = f"edited {round_number}"
        memory.edit(created.uuid, memory.get(created.uuid).full_content, text)
        memory.set_fields(created.uuid, title=text, tags=[text], content_summary=text)
        to_private = private if round_number % 2 else not private
        moved = move(view, created.uuid, private=to_private)
        assert isinstance(moved, MemoryRecord) is to_private
        assert (moved.uuid, moved.full_content, moved.title, moved.tags, moved.content_summary) == (
            created.uuid, text, text, [text], text)
        assert (moved.created_date, moved.deleted_date, moved.archived_date) == (
            "2026-01-01", None, None)
        assert sorted(deleted for _, deleted in rows(pg_store, created.uuid)) == [False, True]
        listed = [*view.list_shared_notes(project=PROJECT),
                  *view.list_agent_notes(project=PROJECT, agent_id="meta")]
        assert [n.uuid for n in listed] == [created.uuid]


def test_a_note_can_move_back_to_a_different_agent(pg_store):
    view = pg_store.project()
    created = note(view, private=True)
    view.promote_note(created.uuid)
    assert view.demote_note(created.uuid, agent_id="other").agent_id == "other"
    assert view.list_agent_notes(project=PROJECT, agent_id="meta") == []


def test_a_note_archived_before_its_old_copy_was_left_behind_returns_live(pg_store):
    view = pg_store.project()
    created = note(view, private=True)
    view.promote_note(created.uuid)
    pg_store.run("UPDATE memory_record SET archived_date='2026-01-01' WHERE uuid=?",
                 (created.uuid,))
    assert view.demote_note(created.uuid, agent_id="meta").archived_date is None


@pytest.mark.parametrize("source, target", LAYERS)
@pytest.mark.parametrize("held_by", ["another account", "a record that is not a note"])
def test_a_move_never_takes_over_an_unrelated_deleted_record(pg_store, source, target, held_by):
    view = pg_store.project()
    created = note(view, private=source == "memory_record")
    other = held_by == "another account"
    owner = pg_store.memory("bob" if other else "alvi")
    fields = dict(uuid=created.uuid, user_id="", full_content="theirs", deleted_date="2026-01-01",
                  project=PROJECT if other else None, title="theirs",
                  record_type=RecordType.knowledge if other else RecordType.reasoning)
    if target == "memory_record":
        owner.insert(MemoryRecord(agent_id="meta", **fields))
    else:
        owner.insert_shared(SharedRecord(**fields))
    with pytest.raises(ValueError, match="not available"):
        move(view, created.uuid, private=target == "memory_record")
    held = pg_store.run(f"SELECT full_content, deleted_date FROM {target} WHERE uuid=?",
                        (created.uuid,))
    assert held == [("theirs", "2026-01-01")]
    assert dict(rows(pg_store, created.uuid)) == {source: False, target: True}


@pytest.mark.parametrize("private", [True, False])
def test_a_move_that_fails_half_way_leaves_the_note_where_it_was(pg_store, monkeypatch, private):
    view = pg_store.project()
    created = note(view, private=private)

    def fail(*args):
        raise RuntimeError("stopped between the two writes")

    monkeypatch.setattr(postgres_records, "mark_deleted", fail)
    with pytest.raises(RuntimeError):
        move(view, created.uuid, private=not private)
    table = "memory_record" if private else "shared_record"
    assert rows(pg_store, created.uuid) == [(table, False)]


def test_moves_that_make_no_sense_are_refused(pg_store):
    view = pg_store.project()
    shared, private = note(view, private=False), note(view, private=True)
    with pytest.raises(ValueError, match="already lives in the shared layer"):
        view.promote_note(shared.uuid)
    with pytest.raises(ValueError, match="already lives in the agent layer"):
        view.demote_note(private.uuid, agent_id="meta")
    with pytest.raises(LookupError):
        view.promote_note(private.uuid[:8])
    with pytest.raises(LookupError):
        pg_store.project("bob").promote_note(private.uuid)
    pg_store.run("UPDATE memory_record SET uuid=? WHERE uuid=?", (shared.uuid, private.uuid))
    with pytest.raises(ValueError, match="both layers"):
        view.promote_note(shared.uuid)


def test_the_map_is_single_and_is_not_a_note(pg_store):
    view = pg_store.project()
    assert view.get_map(project=PROJECT) is None
    with pytest.raises(LookupError):
        view.update_map(project=PROJECT, full_content="x")
    created = view.create_map(project=PROJECT, full_content="one", content_summary="s")
    with pytest.raises(ValueError, match="already has"):
        view.create_map(project=PROJECT, full_content="two")
    updated = view.update_map(project=PROJECT, full_content="two", content_summary=None)
    assert (updated.uuid, updated.full_content, updated.content_summary) == (
        created.uuid, "two", None)
    assert view.get_map(project=PROJECT) == updated
    assert view.list_shared_notes(project=PROJECT) == []
    with pytest.raises(LookupError):
        view.demote_note(created.uuid, agent_id="meta")
    assert pg_store.project("bob").get_map(project=PROJECT) is None


def test_awakening_reads(pg_store):
    memory, view = pg_store.memory(), pg_store.project()

    def episode(uuid, project, created, modified=None, agent_id="meta", **fields):
        memory.insert(MemoryRecord(
            uuid=uuid, user_id="", agent_id=agent_id, record_type=RecordType.episode,
            project=project, title=uuid, tags=["t"], full_content=f"body {uuid}",
            created_date=created, modified_date=modified or created, **fields))

    episode("early", "one", "2026-01-01", "2026-01-09")
    episode("late", "one", "2026-01-05")
    episode("two", "two", "2026-01-02")
    episode("archived", "two", "2026-02-01", archived_date="2026-02-02")
    episode("deleted", "two", "2026-02-01", deleted_date="2026-02-02")
    episode("theirs", "one", "2026-03-01", agent_id="other")
    newest = view.newest_episode_per_project(agent_id="meta", projects=["two", "none", "one"])
    assert [(e.uuid, e.full_content) for e in newest] == [
        ("two", "body two"), ("early", "body early")]
    index = view.episode_index(agent_id="meta", projects=["one", "two"])
    assert [(e.uuid, e.tags) for e in index] == [("late", ["t"]), ("two", ["t"]), ("early", ["t"])]
    assert view.newest_episode_per_project(agent_id="meta", projects=[]) == []
    assert view.episode_index(agent_id="meta", projects=[]) == []
    assert pg_store.project("bob").episode_index(agent_id="meta", projects=["one"]) == []
    # A project's episodes stay in the memory view as well.
    assert {e.uuid for e in memory.query(agent_id="meta")} == {"early", "late", "two"}

    for uuid, title in (("b", "B"), ("a", "A"), ("c", "C")):
        memory.insert_shared(SharedRecord(uuid=uuid, user_id="", title=title, full_content="r",
                                          record_type=RecordType.coding_reasoning))
    memory.archive("c")
    assert [r.title for r in view.coding_rules()] == ["A", "B"]

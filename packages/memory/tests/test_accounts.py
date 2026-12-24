"""Two accounts in one store: records, lists, search and record IDs stay apart."""

import pytest

from valaskjalf_memory.entities import MemoryRecord, RecordType, SharedRecord

ID = "aaaaaaaa-0000-4000-8000-000000000001"


def record(shared: bool, uuid: str = ID, **fields):
    common = dict(uuid=uuid, user_id="ignored", record_type=RecordType.knowledge) | fields
    return SharedRecord(**common) if shared else MemoryRecord(agent_id="meta", **common)


def insert(view, item):
    return view.insert(item) if isinstance(item, MemoryRecord) else view.insert_shared(item)


@pytest.mark.parametrize("shared", [False, True])
def test_an_account_sees_only_its_own_records(store, shared):
    alvi, bob = store.memory("alvi"), store.memory("bob")
    insert(alvi, record(shared, full_content="zebra"))
    assert bob.get(ID) is None
    assert bob.query() == [] and bob.query_shared() == []
    assert bob.search("zebra") == [] and bob.search_shared("zebra") == []
    with pytest.raises(LookupError):
        bob.append(ID, "x")


@pytest.mark.parametrize("shared", [False, True])
def test_an_id_held_by_another_account_is_refused_and_nothing_is_saved(store, shared):
    alvi, bob = store.memory("alvi"), store.memory("bob")
    before = insert(alvi, record(shared, full_content="original", title="Original"))
    with pytest.raises(ValueError, match=f"{ID}.*not available") as caught:
        insert(bob, record(shared, full_content="replaced", title="Replaced"))
    assert "alvi" not in str(caught.value)
    assert alvi.get(ID) == before
    assert bob.query(include_archived=True) == []


@pytest.mark.parametrize("shared", [False, True])
def test_the_same_account_still_updates_by_id(store, shared):
    view = store.memory("alvi")
    first = insert(view, record(shared, full_content="one", created_date="2026-01-01"))
    second = insert(view, record(shared, full_content="two", created_date="2026-05-05"))
    assert (second.id, second.full_content) == (first.id, "two")
    assert second.created_date == "2026-01-01"

"""Which workspace a view is bound to, and the work done on its first connection."""

import pytest
from valaskjalf_workspace_access import HomeAccountNotFound, WorkspaceAccessDenied

from valaskjalf_memory.entities import RecordType, SharedRecord
from valaskjalf_memory.opening import Storage


def save(view, uuid):
    view.insert_shared(SharedRecord(uuid=uuid, user_id="", record_type=RecordType.reasoning,
                                    full_content=uuid))


def seen(view):
    return [r.uuid for r in view.query_shared()]


def select(store, tenant):
    store.run("UPDATE account SET active_user_id=? WHERE user_id='alvi'", (tenant,))


def test_a_caller_follows_selection_revocation_and_recovery(store):
    storage = Storage(store.memory, store.access())
    save(store.memory("alvi"), "alvi-record")
    save(store.memory("bob"), "bob-record")
    assert seen(storage.for_caller("alvi")) == ["alvi-record"]

    store.run("INSERT INTO tenant_access (tenant_user_id, member_user_id, granted_date) "
              "VALUES ('bob', 'alvi', '2026-01-01')")
    select(store, "bob")
    assert seen(storage.for_caller("alvi")) == ["bob-record"]
    assert seen(storage.for_caller("bob")) == ["bob-record"]

    store.run("UPDATE tenant_access SET revoked_date='2026-01-02'")
    with pytest.raises(WorkspaceAccessDenied):
        storage.for_caller("alvi")
    assert seen(storage.for_workspace("alvi")) == ["alvi-record"]

    select(store, None)
    assert seen(storage.for_caller("alvi")) == ["alvi-record"]


def test_an_unknown_account_is_refused(store):
    with pytest.raises(HomeAccountNotFound):
        Storage(store.memory, store.access()).for_caller("nobody")


def test_the_project_view_opens_the_same_way(pg_store):
    storage = Storage(pg_store.project, pg_store.access())
    created = storage.for_caller("alvi").create_note(project="p", title="t", full_content="b")
    assert [n.uuid for n in storage.for_caller("alvi").list_shared_notes(project="p")] == [
        created.uuid]
    assert storage.for_caller("bob").list_shared_notes(project="p") == []


def test_prepare_runs_once_per_workspace_and_again_after_a_failure(store):
    calls = []

    def prepare(conn):
        calls.append(conn)
        if len(calls) == 1:
            raise RuntimeError("the first attempt failed")

    storage = Storage(lambda user: store.memory(user, prepare=prepare), store.access())
    with pytest.raises(RuntimeError):
        storage.for_caller("alvi").list_agents()
    for _ in range(3):
        assert len(storage.for_caller("alvi").list_agents()) == 2
    assert len(calls) == 2


def test_a_second_thread_finishing_first_does_not_break_the_first_connection(store):
    """Requests share a view, so another thread may clear ``prepare`` at any moment."""
    ran = []
    view = store.memory()
    answers = iter([ran.append, None])

    class Raced(type(view)):
        _prepare = property(lambda self: next(answers), lambda self, value: None)

    view.__class__ = Raced
    assert len(view.list_agents()) == 2
    assert len(ran) == 1

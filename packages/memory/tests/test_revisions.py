"""The Helheim editor sends a revision back, so its value must survive any refactoring.

Both hashes were computed by Munnin's own code before the records moved here.
"""

from valaskjalf_memory.entities import MemoryRecord, RecordType, SharedRecord
from valaskjalf_memory.revisions import record_revision

FIELDS = dict(
    uuid="11111111-2222-4333-8444-555555555555", user_id="alice", id=7,
    full_content="Body \u2014 with \U0001f4c5\n", project="asgard", title="Title",
    content_summary="Summary", tags=["a", "b"], created_date="2026-01-01",
    modified_date="2026-01-02T03:04:05+00:00",
)


def test_an_agent_record_keeps_its_revision():
    record = MemoryRecord(agent_id="meta", record_type=RecordType.episode, **FIELDS)
    assert record_revision(record) == (
        "v1:f7bc8ba77e3d89a13ee98c571b7bf7127afe54fa5002b0090536556b837e995e"
    )


def test_a_shared_record_keeps_its_revision():
    record = SharedRecord(
        record_type=RecordType.knowledge, archived_date="2026-02-01", **FIELDS
    )
    assert record_revision(record) == (
        "v1:f54ea75b9b57a0958a4723fa124376b8de3e395a59dd7274e600a804efa789e9"
    )

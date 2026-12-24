"""Both memory views offer the same operations, so neither engine can fall behind."""

import inspect

from valaskjalf_memory.postgres_memory import PostgresMemoryView
from valaskjalf_memory.sqlite_memory import SqliteMemoryView

SQLITE_ONLY = {"purge", "export_rows"}


def operations(view):
    return {name: str(inspect.signature(member)) for name, member in vars(view).items()
            if inspect.isfunction(member) and not name.startswith("_")}


def test_both_engines_offer_the_same_operations():
    sqlite = operations(SqliteMemoryView)
    assert SQLITE_ONLY <= sqlite.keys()
    assert operations(PostgresMemoryView) == {
        name: signature for name, signature in sqlite.items() if name not in SQLITE_ONLY}

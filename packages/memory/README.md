# Valaskjalf Memory

Storage for memory records, shared records and the agent list, plus episode paging. Munnin and
Hermod both use it, so one implementation decides what each of them sees.

| Module | What it offers |
|---|---|
| `postgres_memory`, `sqlite_memory` | The **memory view**: writes, lists, search and agents. Knowledge that carries a project is left out of lists and search. A read by ID still reaches it. |
| `search` | Both searches, `find` (words, best match first) and `grep` (regular expression, newest change first), with their filters, limit and page. The memory view and the project view pass in which records they may show. PostgreSQL only; on SQLite, `find` keeps the older FTS5 matching without filters, and `grep` is refused. |
| `postgres_project` | The **project view**: a project's notes and map, and the episodes and coding rules a coding awakening reads. |
| `opening` | `Storage`, which hands out a view for a signed-in caller's active workspace, or for a workspace you already know. |
| `episode_page` | Pages of an episode's body. It needs no database. |
| `entities`, `references`, `revisions`, `errors` | The records, ID lookup, edit checks and refusals. |

## Use

```python
from valaskjalf_memory.opening import Storage
from valaskjalf_memory.postgres_project import PostgresProjectView
from valaskjalf_workspace_access import PostgresWorkspaceAccess

storage = Storage(
    lambda user_id: PostgresProjectView(dsn, user_id=user_id), PostgresWorkspaceAccess(dsn)
)
notes = storage.for_caller(home_user_id).list_shared_notes(project="my-project")
```

`for_caller` asks Workspace Access on every call, so a revoked grant is refused at once.
`for_workspace` makes no access check. Use it only for local mode, imports and new accounts.

An insert that names an existing ID updates that record within the same account. An ID that
belongs to another account raises `RecordIdUnavailable`, and nothing is saved.

**This package never creates or changes tables.** Munnin owns the migrations and passes its
runner to the memory view as `prepare`, which runs on the first connection.

## Install

Pin this package and Workspace Access to the same full commit:

```toml
[tool.uv.sources]
valaskjalf-memory = { git = "https://github.com/alvseek/valaskjalf.git", rev = "<commit>", subdirectory = "packages/memory" }
valaskjalf-workspace-access = { git = "https://github.com/alvseek/valaskjalf.git", rev = "<commit>" }
```

PostgreSQL needs the `postgres` extra. SQLite needs nothing more.

## Tests

```sh
pip install -e ".[postgres,test]" -e "packages/memory[postgres,test]"
cd packages/memory
MUNNIN_MIGRATIONS=<munnin>/src/munnin/data_entities MEMORY_TEST_POSTGRES_DSN=<dsn> pytest
```

The tests build the schema from Munnin's own migration files. They drop the schema of the
PostgreSQL database they are given, and refuse one whose name does not start with
`pagination_qa_`. Without a DSN the PostgreSQL tests are skipped.

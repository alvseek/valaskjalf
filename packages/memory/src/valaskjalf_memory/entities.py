"""The store's entities: an agent, and the memory that belongs to it.

One memory record = one *item* (one episode / reasoning pattern / emotional moment /
knowledge entry / identity doc) — metadata columns plus a ``full_content`` markdown
blob. The index is a projection over that metadata (a SELECT), never a hand-edited file.
Every item still has one uniform shape; what changed is that an **agent** is no longer
one of the items. It is an entity with a row of its own, so ``MemoryRecord`` extends
``SharedRecord`` by exactly the field the two tables differ by — the owner.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

_DOMAIN_RE = re.compile(r"^[a-z0-9-]+$")
# Kebab-legal but semantically reserved names that must not be used as domains.
# `shared` is reserved because it names the fleet's own memory scope; the older
# `__shared__` sentinel is gone entirely, and the kebab rule rejects it anyway.
_RESERVED_DOMAINS = frozenset({"shared"})


def validate_domain(name: str) -> str:
    """Validate an agent domain name and return it. Kebab-case ``[a-z0-9-]+`` only, and
    not a reserved word. Raises ``ValueError`` otherwise.

    There is no longer a write-permissive variant: fleet-shared memory lives in its own
    table with no ``agent_id`` at all, so every ``agent_id`` reaching the store is a real
    domain and validates the same way on reads and writes."""
    if not _DOMAIN_RE.fullmatch(name) or name in _RESERVED_DOMAINS:
        raise ValueError(
            f"invalid agent domain {name!r}: must match [a-z0-9-]+ and not be reserved "
            f"({sorted(_RESERVED_DOMAINS)})"
        )
    return name


class RecordType(str, Enum):
    """Drives the two read patterns: identity/reasoning/emotional — and the fleet's
    ``user_profile`` — are loaded whole at awaken; episode/knowledge are browsed via
    the index, bodies on demand.

    ``user_profile`` is fleet memory rather than an agent's: who the user is does not
    vary by agent, so it lives in ``shared_record`` alongside reasoning and knowledge.
    It is deliberately *not* the auth identity — that belongs to a future ``user`` table
    fed by verified token claims, and the two hold different facts (an account name vs
    what the user wants agents to call them).

    ``ras`` is fleet memory as well: the universal Reticular Activation triggers, each an
    automatic trigger-to-action protocol (memory recovery, copy-paste). It is loaded whole
    at awaken alongside reasoning and knowledge, and like them it belongs to no agent.

    ``coding_reasoning`` is fleet memory too: the reasoning patterns that only fire for a
    coding agent. It is a type of its own rather than part of ``reasoning`` on purpose:
    ``awaken`` loads ``shared.reasoning`` for every agent, chat agents included, so a
    distinct type is what keeps coding patterns out of a chat awakening. The coding
    awakening reads this lane through its own call."""

    episode = "episode"
    knowledge = "knowledge"
    identity = "identity"
    reasoning = "reasoning"
    emotional = "emotional"
    user_profile = "user_profile"
    ras = "ras"
    coding_reasoning = "coding_reasoning"


#: The record types ``shared_record``'s CHECK admits, in the order the schema lists them.
#: The schema remains the enforcer — this exists so a refusal can *name* the legal values
#: without a second copy of the rule drifting from the first. ``test_schema.py`` pins the
#: two together, which is the only thing that makes naming them here safe.
SHARED_RECORD_TYPES: tuple[RecordType, ...] = (
    RecordType.reasoning,
    RecordType.coding_reasoning,
    RecordType.knowledge,
    RecordType.ras,
    RecordType.user_profile,
)


@dataclass(kw_only=True)
class Agent:
    """An agent — the entity memory belongs to, not a memory item.

    ``uuid`` here is the agent's own "digital soul" id carried in its identity document.
    It is *content*, not a key: a human edits it in a markdown line, so the table is keyed
    on ``(user_id, agent_id)`` instead. There are no lifecycle fields because no operation
    in the system retires an agent."""

    user_id: str
    agent_id: str
    name: str | None = None
    role: str | None = None
    uuid: str | None = None
    created_date: str | None = None


@dataclass(kw_only=True)
class SharedRecord:
    """A fleet-shared memory item — reasoning, knowledge, a universal RAS trigger, or the
    user profile; memory that belongs to no agent.

    ``id`` is the internal rowid (assigned by the store); ``uuid`` is the global/portable
    identity used across stores and for idempotency. ``kw_only`` is required rather than
    stylistic: ``MemoryRecord`` extends this with a mandatory field, which a positional
    dataclass forbids after defaulted ones."""

    uuid: str
    user_id: str
    record_type: RecordType
    full_content: str
    id: int | None = None
    #: Hermod's project scope rides here, and Munnin's own records carry it too: its importer
    #: writes whatever a file's frontmatter declares, which is how 728 of 770 episodes came to
    #: have one. The knowledge reads are what act on it — a `knowledge` row with a `project` is
    #: Hermod's project context, so Munnin's knowledge reads exclude those and its episode reads
    #: keep them (ADR-027).
    project: str | None = None
    title: str | None = None
    # The authored one-line summary of ``full_content``, shown beside the title wherever a
    # list of records is rendered. Populated for project-keyed rows (a project-context entry's
    # summary is what the context index shows); NULL for Munnin's own records until one has a
    # summary worth storing.
    content_summary: str | None = None
    tags: list[str] = field(default_factory=list)
    created_date: str | None = None
    modified_date: str | None = None
    archived_date: str | None = None  # non-NULL = archived (out of hot index, still searchable)
    deleted_date: str | None = None  # non-NULL = soft-deleted tombstone (never surfaced)


@dataclass(kw_only=True)
class MemoryRecord(SharedRecord):
    """An agent-scoped memory item: a ``SharedRecord`` plus the agent that owns it.

    The extension is the point — it is exactly the difference between the two tables, so
    the type says what the schema says. ``agent_id`` is always a real agent; the store
    enforces it with a foreign key, and no sentinel value exists."""

    agent_id: str


@dataclass(kw_only=True)
class EpisodeMetadata:
    """One episode's metadata, with no body.

    The archive rule decides on tags and dates alone, and a scan over a whole agent
    should not pull every body to reach them. This is the projection that read returns;
    anything that needs the text goes through ``get`` or ``query`` instead."""

    uuid: str
    agent_id: str
    project: str | None = None
    title: str | None = None
    content_summary: str | None = None
    tags: list[str] = field(default_factory=list)
    created_date: str | None = None
    modified_date: str | None = None


@dataclass(kw_only=True)
class SearchHit:
    """One match: where it is, what it is, and the plain-text window that matched.

    Deliberately not a ``MemoryRecord``: a truncated excerpt presented as a record would let
    a caller read ``full_content`` and believe it had the document.

    ``agent_id`` is absent (``None``) for fleet-shared memory, which is the same
    self-labelling rule every other merged read uses: presence means an agent owns it.
    ``snippet`` is plain text — no markup, no HTML — because a backend highlight is a
    rendering hint this server does not get to trust into a client's prompt.
    """

    uuid: str
    record_type: RecordType
    snippet: str
    agent_id: str | None = None
    project: str | None = None
    title: str | None = None
    content_summary: str | None = None
    tags: list[str] = field(default_factory=list)
    created_date: str | None = None
    modified_date: str | None = None
    archived_date: str | None = None


@dataclass(kw_only=True)
class GrepHit:
    """One record a regular expression matched: its metadata and the line that matched.

    ``matched_in`` names the field the line comes from: ``text``, ``title``, ``summary`` or
    ``tags`` (one tag is one line). The text is checked first, because only a line of the
    text can say where in a long record the match is. A line longer than 300 characters is
    cut around the match, with ``…`` on each cut side. ``entry`` and ``cursor`` are set for an
    episode whose matching line sits under a dated heading: the heading as written, and its
    timestamp, which the episode page read accepts as a cursor. Like ``SearchHit``, this is
    never the whole body.
    """

    uuid: str
    record_type: RecordType
    matched_in: str
    line: str
    agent_id: str | None = None
    project: str | None = None
    title: str | None = None
    content_summary: str | None = None
    tags: list[str] = field(default_factory=list)
    created_date: str | None = None
    modified_date: str | None = None
    archived_date: str | None = None
    entry: str | None = None
    cursor: str | None = None

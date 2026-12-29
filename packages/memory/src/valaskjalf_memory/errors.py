"""Refusals a service may need to translate into its own error types."""

from __future__ import annotations


class RecordIdUnavailable(ValueError):
    """The ID belongs to a record this write may not replace. Nothing was saved."""

    def __init__(self, uuid: str) -> None:
        self.uuid = uuid
        super().__init__(f"record ID {uuid!r} is not available; use a new one")


class InvalidPattern(ValueError):
    """A regular expression PostgreSQL cannot use, or one outside the accepted size.

    The message gives the reason and never the pattern, so it is safe to log."""


class PatternTimeout(ValueError):
    """A regular expression ran past the time limit and was stopped. Nothing was returned."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        super().__init__(
            f"the pattern took longer than {seconds:g} seconds and was stopped; "
            "make it more specific"
        )


class NeedsPostgres(ValueError):
    """The request uses a search feature that only the PostgreSQL store offers."""

    def __init__(self, feature: str) -> None:
        self.feature = feature
        super().__init__(f"{feature} needs the PostgreSQL store; this one is SQLite")


class MissingAgent(ValueError):
    """An agent-owned write named an agent this account does not have."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(
            f"no agent {agent_id!r} exists for this account. Create it "
            "first, then insert its memory."
        )

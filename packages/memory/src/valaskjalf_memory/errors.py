"""Refusals a service may need to translate into its own error types."""

from __future__ import annotations


class RecordIdUnavailable(ValueError):
    """The ID belongs to a record this write may not replace. Nothing was saved."""

    def __init__(self, uuid: str) -> None:
        self.uuid = uuid
        super().__init__(f"record ID {uuid!r} is not available; use a new one")


class MissingAgent(ValueError):
    """An agent-owned write named an agent this account does not have."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(
            f"no agent {agent_id!r} exists for this account. Create it "
            "first, then insert its memory."
        )

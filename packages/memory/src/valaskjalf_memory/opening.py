"""Open storage for a caller's active workspace, or for a workspace that is already known."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

from valaskjalf_workspace_access import WorkspaceAccess

View = TypeVar("View")


class Storage(Generic[View]):
    """Hands out views, one per workspace.

    ``open_view`` builds a view for a workspace ID. Views are kept, so a view's first-connection
    work runs once per workspace rather than once per request. A process that serves one fixed
    workspace may leave ``access`` out and use ``for_workspace`` only.
    """

    def __init__(
        self, open_view: Callable[[str], View], access: WorkspaceAccess | None = None
    ) -> None:
        self._open_view = open_view
        self._access = access
        self._views: dict[str, View] = {}

    def for_caller(self, home_user_id: str) -> View:
        """The view of the workspace this signed-in account has selected.

        Workspace Access is asked on every call, so a revoked grant is refused at once. Its
        ``WorkspaceAccessDenied`` and ``HomeAccountNotFound`` reach the caller unchanged.
        """
        if self._access is None:
            raise RuntimeError("this storage was opened without workspace access")
        return self.for_workspace(self._access.resolve_workspace(home_user_id).workspace_user_id)

    def for_workspace(self, user_id: str) -> View:
        """The view of a workspace the caller already established.

        For local mode, imports and seeding a new account. Never pass a signed-in user's
        choice here: this makes no access check.
        """
        view = self._views.get(user_id)
        if view is None:
            view = self._views.setdefault(user_id, self._open_view(user_id))
        return view

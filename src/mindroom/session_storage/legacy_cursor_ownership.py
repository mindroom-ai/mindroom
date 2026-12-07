"""Prove which conversation log owns a history-dependent cursor in a shared progress scope."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from mindroom.logging_config import get_logger
from mindroom.session_storage.agent_storage import agent_session_database_path
from mindroom.session_storage.store import open_prepared_conversation_store

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["LegacyCursorOwnership"]

logger = get_logger(__name__)


class _AgentScope(Protocol):
    @property
    def agent_name(self) -> str: ...

    @property
    def execution_identity(self) -> ToolExecutionIdentity | None: ...


# LEGACY_COMPAT: Prove the DB owner of a run-key cursor stored in a shared workspace bucket.
# Legacy format: One workspace progress bucket contains run keys but does not name an agent's conversation DB.
# Last legacy release: v2026.10.725; the next release stores DB-local seq cursors.
# Handling: Read only configured candidate DBs and require every key to match one store that uniquely owns the session.
# Coverage: tests/test_startup_convergence.py::test_bridge_boot_resolves_unique_cursors_in_a_symlinked_workspace,
# tests/test_startup_convergence.py::test_shared_cursor_search_requires_every_candidate_to_open.
@dataclass(slots=True)
class LegacyCursorOwnership[Scope: _AgentScope]:
    """Read-only candidates for one colliding scope, plus the reasons any cursors could not be resolved."""

    stores: list[tuple[Scope, ConversationStore]] = field(default_factory=list)
    incomplete: bool = False
    reasons: Counter[str] = field(default_factory=Counter)

    @classmethod
    def open(cls, scopes: Iterable[Scope], config: Config, runtime_paths: RuntimePaths) -> LegacyCursorOwnership[Scope]:
        """Allow only configured sibling DBs; absence is fine, but an unreadable candidate prevents proof."""
        ownership = cls()
        siblings: dict[Path, dict[str, list[Scope]]] = defaultdict(dict)
        for scope in scopes:
            try:
                path = agent_session_database_path(scope.agent_name, config, runtime_paths, scope.execution_identity)
                siblings[path.parent].setdefault(path.name, []).append(scope)
            except (OSError, ValueError, RuntimeError) as exc:
                ownership.incomplete = True
                logger.warning(
                    "Could not locate a shared cursor's candidate database",
                    agent=scope.agent_name,
                    error=str(exc),
                )
        for directory, names in sorted(siblings.items()):
            for name in sorted(names):
                path = directory / name
                try:
                    if (
                        store := open_prepared_conversation_store(path, allowed_sibling_names=names.keys())
                    ) is not None:
                        ownership.stores.extend((scope, store) for scope in names[name])
                except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as exc:
                    ownership.incomplete = True
                    logger.warning(
                        "Could not open a shared cursor's candidate database",
                        path=str(path),
                        error=str(exc),
                    )
        return ownership

    def resolve(self, session_id: str, keys: Sequence[tuple[int, str]]) -> tuple[Scope, ConversationStore] | None:
        """Require every old run key to match one store and no other store to own the session."""
        if self.incomplete:
            self.reasons["incomplete candidate set"] += 1
            return None
        if not keys:
            self.reasons["invalid marker"] += 1
            return None
        try:
            owners = [candidate for candidate in self.stores if candidate[1].has_session(session_id)]
            matches = [
                (scope, store)
                for scope, store in self.stores
                if all(store.has_run(session_id, run, created_at=created_at) for created_at, run in keys)
            ]
        except (OSError, ValueError, OverflowError, sqlite3.Error):
            self.reasons["unreadable run or session"] += 1
            return None
        if len(owners) > 1 or len(matches) > 1:
            self.reasons["multiple session owners"] += 1
        elif len(matches) != 1 or owners != matches:
            self.reasons["no store matches every marker"] += 1
        else:
            return matches[0]
        return None

    def warn_unresolved(self, *, progress: str, scope: str, count: int) -> None:
        """Report ownership failures and any proven entries the format-specific translator could not convert."""
        if count:
            if remaining := count - sum(self.reasons.values()):
                self.reasons["untranslatable session"] += remaining
            logger.warning(
                "Shared legacy cursors left unresolved",
                progress=progress,
                scope=scope,
                unresolved_count=count,
                reasons=dict(self.reasons),
            )

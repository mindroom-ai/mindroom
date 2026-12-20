"""Execution policy pinned by a workflow session fork and inherited by its jobs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import freeze_delegation_storage

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.delegation.state import DelegationChild

__all__ = ["FORK_POLICY", "SessionForkError", "fork_policy", "require_fork_policy"]

FORK_POLICY = "_fork_policy"


class SessionForkError(ValueError):
    """A fork cannot use the selected history or execution policy."""


def _model_routes(child: DelegationChild, config: Config) -> dict[str, object]:
    # Monthly spend can change between turns. Bind the possible routes, not the current spend decision.
    roots = [child.requested_model_name]
    if config.budgets is not None:
        roots.append(config.budgets.fallback_model)
    # Manual compaction can use the configured model even when automatic compaction is disabled.
    if (summary := config.resolve_scope(child.child_agent_name).history_settings.compaction_config.model) is not None:
        roots.append(summary)
    routes: dict[str, object] = {}
    for root in dict.fromkeys(roots):
        refs = [root, *config.fallback_references(root)] if root in config.models else [root]
        routes[root] = [
            (ref, model.model_dump(mode="json") if (model := config.models.get(ref)) is not None else None)
            for ref in refs
        ]
    return routes


def fork_policy(child: DelegationChild, config: Config) -> str:
    """Save equality evidence, not configuration or resolved credentials, for a child under this cut."""
    scoped = config.get_agent(child.child_agent_name)
    policy = [
        asdict(replace(child_execution_identity(child), session_id=None)),
        child.storage_bindings,
        freeze_delegation_storage(config, (child.caller_agent_name, child.child_agent_name)),
        child.requested_model_name,
        child.agent_mode,
        asdict(child.persona) if child.persona is not None else None,
        child.dedicated_worker,
        child.worker_resource_profile,
        asdict(child.worker_sandbox) if child.worker_sandbox is not None else None,
        scoped.model_dump(mode="json"),
        config.defaults.model_dump(mode="json"),
        config.tool_approval.model_dump(mode="json"),
        _model_routes(child, config),
        [entry.model_dump(mode="json") for entry in config.plugins],
    ]
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_fork_policy(saved: str | None, actual: str) -> None:
    """Do not reinterpret a retained cut under a different policy."""
    if saved != actual:
        msg = "Cannot fork or continue this branch: its agent, model, persona, tools or worker policy changed."
        raise SessionForkError(msg)

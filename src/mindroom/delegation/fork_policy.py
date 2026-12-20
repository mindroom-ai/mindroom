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


def _model_routes(child: DelegationChild, config: Config, summary: str | None) -> dict[str, object]:
    # The turn can switch to any model the caller allows. Pin the route set, not the mutable selected alias.
    allowed = config.get_agent(child.caller_agent_name).allowed_subagent_models
    roots = set(config.models) if allowed is None else set(allowed)
    if config.budgets is not None:
        roots.add(config.budgets.fallback_model)
    # Manual compaction can use the configured model even when automatic compaction is disabled.
    if summary is not None:
        roots.add(summary)
    refs = roots | {ref for root in roots if root in config.models for ref in config.fallback_references(root)}
    return {
        ref: model.model_dump(mode="json") if (model := config.models.get(ref)) is not None else None for ref in refs
    }


def fork_policy(child: DelegationChild, config: Config) -> str:
    """Save equality evidence, not configuration or resolved credentials, for a child under this cut."""
    scoped = config.resolve_agent(child.child_agent_name)
    policy = [
        asdict(replace(child_execution_identity(child), session_id=None)),
        child.storage_bindings,
        freeze_delegation_storage(config, (child.caller_agent_name, child.child_agent_name)),
        child.agent_mode,
        asdict(child.persona) if child.persona is not None else None,
        child.dedicated_worker,
        child.worker_resource_profile,
        asdict(child.worker_sandbox) if child.worker_sandbox is not None else None,
        config.get_agent(child.child_agent_name).model_dump(mode="json"),
        scoped.memory_backend,
        scoped.tools.tool_names,
        scoped.tools.injected,
        config.get_agent(child.caller_agent_name).allow_ai_tags,
        config.ai_policy.model_dump(mode="json") if config.ai_policy is not None else None,
        {name: (server.include_tools, server.exclude_tools) for name, server in config.mcp_servers.items()},
        config.defaults.model_dump(mode="json"),
        config.tool_approval.model_dump(mode="json"),
        _model_routes(child, config, scoped.history_settings.compaction_config.model),
        [entry.model_dump(mode="json") for entry in config.plugins],
    ]
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_fork_policy(saved: str | None, actual: str) -> None:
    """Do not reinterpret a retained cut under a different policy."""
    if saved != actual:
        msg = "Cannot fork or continue this branch: its agent, model, persona, tools or worker policy changed."
        raise SessionForkError(msg)

"""Execution policy pinned by a workflow session fork and inherited by its jobs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import freeze_delegation_storage
from mindroom.workers.placements import placement_for_session

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.delegation.state import DelegationChild

__all__ = [
    "FORK_POLICY",
    "SessionForkError",
    "executed_fork_policy",
    "fork_policy",
    "require_fork_policy",
    "validate_fork_policy",
]

FORK_POLICY = "_fork_policy"


class SessionForkError(ValueError):
    """A fork cannot use the selected history or execution policy."""


def _model_routes(child: DelegationChild, config: Config, summary: str | None) -> dict[str, object]:
    # Being reachable as a fallback does not authorize explicit selection of that model.
    allowed = config.get_agent(child.caller_agent_name).allowed_subagent_models
    budget_fallback = None if config.budgets is None else config.budgets.fallback_model
    roots = set(config.models) if allowed is None else set(allowed)
    if budget_fallback is not None:
        roots.add(budget_fallback)
    # Manual compaction can use the configured model even when automatic compaction is disabled.
    if summary is not None:
        roots.add(summary)
    refs = roots | {ref for root in roots if root in config.models for ref in config.fallback_references(root)}
    return {
        "explicit": None if allowed is None else sorted(set(allowed)),
        "budget_fallback": budget_fallback,
        "summary": summary,
        "routes": {
            ref: model.model_dump(mode="json") if (model := config.models.get(ref)) is not None else None
            for ref in refs
        },
    }


def fork_policy(child: DelegationChild, config: Config) -> str:
    """Pin authored model configuration, including configured hosts, not operator routing or resolved credentials.

    The primary's environment (such as OPENAI_BASE_URL) and network are outside this evidence.
    """
    scoped = config.resolve_agent(child.child_agent_name)
    caller = config.get_agent(child.caller_agent_name)
    policy = [
        asdict(replace(child_execution_identity(child), session_id=None)),
        child.storage_bindings,
        freeze_delegation_storage(config, (child.caller_agent_name, child.child_agent_name)),
        child.agent_mode,
        asdict(child.persona) if child.persona is not None else None,
        (child.dedicated_worker, caller.dedicated_subagent_workers) if child.dedicated_worker else False,
        child.worker_resource_profile,
        child.worker_sandbox.to_stored_dict() if child.worker_sandbox is not None else None,
        config.get_agent(child.child_agent_name).model_dump(mode="json"),
        scoped.memory_backend,
        scoped.tools.tool_names,
        scoped.tools.injected,
        # Keep this slot so old pins match only when the caller's zone still applies or was unset.
        caller.allow_ai_tags if child.caller_agent_name == child.child_agent_name else None,
        config.ai_policy.model_dump(mode="json") if config.ai_policy is not None else None,
        {name: (server.include_tools, server.exclude_tools) for name, server in config.mcp_servers.items()},
        config.defaults.model_dump(mode="json"),
        config.tool_approval.model_dump(mode="json"),
        _model_routes(child, config, scoped.history_settings.compaction_config.model),
        [entry.model_dump(mode="json") for entry in config.plugins],
    ]
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def executed_fork_policy(child: DelegationChild, config: Config) -> str | None:
    """Attest only to the dedicated placement actually bound to this execution."""
    if child.dedicated_worker and placement_for_session(child.session_id) is None:
        return None
    return fork_policy(child, config)


def require_fork_policy(saved: str | None, actual: str) -> None:
    """Do not reinterpret a retained cut under a different policy."""
    if saved != actual:
        msg = "Cannot fork or continue this branch: its agent, model, persona, tools or worker policy changed."
        raise SessionForkError(msg)


def validate_fork_policy(child: DelegationChild, config: Config | str) -> None:
    """Refuse branch work under a config that does not match the retained child's pin."""
    if child.workflow_fork_policy is None:
        return
    if isinstance(config, str):
        # A returned authorization refusal could be mistaken for success from the completed predecessor.
        raise SessionForkError(config)
    require_fork_policy(child.workflow_fork_policy, fork_policy(child, config))

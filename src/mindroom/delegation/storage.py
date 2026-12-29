"""Frozen, path-free storage bindings for retained delegated runs."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING

from mindroom.config.agent import AgentConfig
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import Decoded
from mindroom.session_storage.agent_storage import probe_agent_storage
from mindroom.session_storage.checkpoint import checkpoint_read_errors, retry_checkpoint_read
from mindroom.usage.turn import predecessor_run_ids

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import ProviderCalls
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "delegation_storage_config",
    "delegation_storage_matches",
    "freeze_delegation_storage",
    "open_child_storage",
    "probe_child_storage",
    "read_child_predecessor_calls",
    "read_child_record",
]


def freeze_delegation_storage(config: Config, agent_names: Iterable[str]) -> dict[str, dict[str, object]]:
    """Retain only fields that locate session state and workspace audit records."""
    bindings: dict[str, dict[str, object]] = {}
    for name in agent_names:
        agent = config.get_agent(name)
        bindings[name] = {
            "display_name": name,
            "private": {"per": agent.private.per, "root": agent.private.root} if agent.private is not None else None,
            "worker_scope": None if agent.private is not None else agent.worker_scope or config.defaults.worker_scope,
        }
    return bindings


def delegation_storage_matches(config: Config, bindings: dict[str, dict[str, object]]) -> bool:
    """Check that retained storage bindings still locate the same scope."""
    return bindings.keys() <= config.agents.keys() and bindings == freeze_delegation_storage(config, bindings)


def delegation_storage_config(config: Config, bindings: dict[str, dict[str, object]]) -> Config:
    """Resolve retained storage after config removal without reconstructing capabilities."""
    agents = {**config.agents, **{name: AgentConfig.model_validate(binding) for name, binding in bindings.items()}}
    return config.model_copy(update={"agents": agents})


def open_child_storage(config: Config, paths: RuntimePaths, identity: ToolExecutionIdentity) -> ConversationStore:
    """Open the retained agent storage without resolving any execution grants."""
    return create_scope_session_storage(
        scope=HistoryScope(kind="agent", scope_id=identity.agent_name),
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
    )


def probe_child_storage(
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> ConversationStore | None:
    """Locate a child's existing session storage without materializing its scope."""
    return probe_agent_storage(identity.agent_name, config, paths, identity)


def read_child_record(
    storage: ConversationStore,
    run_id: str,
    identity: ToolExecutionIdentity,
) -> Decoded[RunRecord | None]:
    """Verify the exact replay row's identity without discarding its decode integrity."""
    result = storage.get_run_checkpoint(run_id)
    if not isinstance(run := result.value, RunRecord):
        return Decoded(None)
    if not run.run_id or run.session_id != identity.session_id or run.user_id != identity.requester_id:
        msg = "Delegation session contains an outcome outside its requester identity"
        raise RuntimeError(msg)
    return Decoded(run, result.complete)


def read_child_predecessor_calls(
    storage: ConversationStore,
    run: RunRecord,
    *,
    retry_as: type[Exception] | None = None,
) -> Decoded[ProviderCalls]:
    """Read named predecessors; only admission callers defer on contention rather than using a floor."""
    if not (prior := predecessor_run_ids(run.metadata)):
        return Decoded(())
    assert run.session_id is not None
    try:
        with retry_checkpoint_read(retry_as) if retry_as is not None else nullcontext():
            return storage.run_provider_calls(run.session_id, tuple(prior), include_members=False)
    except checkpoint_read_errors():
        return Decoded((), False)

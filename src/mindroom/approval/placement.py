"""Project the scratch placement of a call from the primary's runtime, never its saved run state."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from mindroom.config.worker_backend import auxiliary_scratch_selected, scratch_workers_enabled
from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.tool_approval_grants import requires_exact_worker_approval
from mindroom.workers.backend_kinds import project_scratch_sandbox, requests_dedicated_worker
from mindroom.workers.backends.kubernetes_config import configured_worker_environments
from mindroom.workers.named import (
    NamedWorkerError,
    named_worker_approval_lock,
    parse_named_worker_sandbox,
    worker_command_approval_digest,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.llm.runs import RunRequirement, ToolExecution
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "approval_arguments",
    "approval_binds_tool",
    "approval_card_arguments",
    "approval_tool_digest",
    "freeze_worker_approval_options",
    "pending_worker_options",
    "requests_approval_placement",
    "scratch_approval_digest",
    "worker_approval_digest",
]


def requests_approval_placement(
    name: str,
    arguments: Mapping[str, object] | None,
    *,
    toolkit_name: str | None = None,
) -> bool:
    """Recognize dedicated subagent and named-worker placements, including workspace-backed named workers."""
    args = arguments or {}
    return (name == "run_subagent" and requests_dedicated_worker(args)) or (
        requires_exact_worker_approval(name, toolkit_name)
        or (name == "run_shell_command" and args.get("worker") is not None)
    )


def _scratch_placement(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
    toolkit_name: str | None,
) -> str | None:
    if not requests_approval_placement(name, arguments, toolkit_name=toolkit_name):
        return None
    if scratch_workers_enabled(runtime_paths):
        return "off-cluster-scratch"
    if name in {"run_shell_command", "run_worker_command"} and auxiliary_scratch_selected(runtime_paths):
        return "auxiliary-kubernetes-scratch"
    return None


def approval_arguments(
    name: str,
    arguments: dict[str, Any] | None,
    runtime_paths: RuntimePaths,
    *,
    toolkit_name: str | None = None,
    agent_name: str | None = None,
) -> dict[str, Any]:
    """Judge the same public arguments the card shows, never the internal image reference."""
    return approval_card_arguments(name, arguments, runtime_paths, toolkit_name=toolkit_name, agent_name=agent_name)[0]


def approval_card_arguments(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
    *,
    toolkit_name: str | None = None,
    agent_name: str | None = None,
    fresh_worker: bool = False,
    worker_options: Mapping[str, object] | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Project the card preview and its binding from one snapshot before any awaits.

    Set ``fresh_worker`` for a call running in a later reply, which cannot inherit this reply's worker lock.
    """
    placement = _scratch_placement(name, arguments, runtime_paths, toolkit_name)
    args = dict(arguments or {})
    if not requires_exact_worker_approval(name, toolkit_name):
        effective = project_scratch_sandbox(args, scratch_placement=placement is not None)
        return effective, None if placement is None else approval_arguments_digest(arguments, placement=placement)
    effective = {**args, **(worker_options or {})}
    locked = (
        None
        if fresh_worker or worker_options is not None
        else named_worker_approval_lock(
            args.get("worker"),
            auxiliary_scratch=placement == "auxiliary-kubernetes-scratch",
            agent_name=agent_name,
        )
    )
    inherited, locked_sandbox = locked or (None, None)
    alias = effective.get("environment")
    selected = configured_worker_environments(runtime_paths).get(alias) if isinstance(alias, str) else inherited
    if alias is None and selected is not None:
        effective["environment"] = selected.alias
    if locked_sandbox is not None and all(args.get(key) is None for key in ("sandbox", "mount_dir", "mount_read_only")):
        effective.update(sandbox=True, **asdict(locked_sandbox))
    scratch = placement is not None or any(effective.get(key) for key in ("environment", "inputs", "outputs"))
    effective = project_scratch_sandbox(effective, scratch_placement=scratch)
    try:
        sandbox, _ = parse_named_worker_sandbox(
            effective.get("sandbox"),
            effective.get("mount_dir"),
            effective.get("mount_read_only"),
            runtime_paths=runtime_paths,
            named=True,
            auxiliary_scratch=placement == "auxiliary-kubernetes-scratch",
        )
    except NamedWorkerError:
        # Keep invalid options visible to policy and on the card; dispatch will refuse them.
        sandbox = None
    return effective, worker_command_approval_digest(args, runtime_paths, selected, sandbox)


def pending_worker_options(
    tool: ToolExecution,
    runtime_paths: RuntimePaths,
    *,
    agent_name: str,
    toolkit_name: str | None,
) -> dict[str, object] | None:
    """Freeze only omitted selectors, before their live fleet (or the absence of one) can change."""
    if not requires_exact_worker_approval(tool.tool_name, toolkit_name):
        return None
    args = tool.tool_args or {}
    effective, _ = approval_card_arguments(
        tool.tool_name,
        args,
        runtime_paths,
        toolkit_name=toolkit_name,
        agent_name=agent_name,
    )
    return {
        key: effective[key]
        for key in ("environment", "sandbox", "mount_dir", "mount_read_only")
        if args.get(key) is None and key in effective
    }


def freeze_worker_approval_options(
    requirements: Iterable[RunRequirement],
    runtime_paths: RuntimePaths,
    agent_name: str,
    functions: Mapping[str, ToolFunction],
) -> None:
    """Capture omitted options before the pause persists and can outlive its named workers."""
    for requirement in requirements:
        tool = requirement.tool_execution
        if (
            requirement.needs_confirmation
            and tool.worker_approval_options is None
            and requirement.member_agent_id in (None, agent_name)
            and (function := functions.get(tool.tool_name)) is not None
        ):
            tool.worker_approval_options = pending_worker_options(
                tool,
                runtime_paths,
                agent_name=agent_name,
                toolkit_name=function.registered_toolkit,
            )


def approval_tool_digest(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
    *,
    toolkit_name: str | None = None,
    agent_name: str | None = None,
    worker_options: Mapping[str, object] | None = None,
) -> str:
    """Bind the original arguments to the current image and the chosen isolation."""
    _, digest = approval_card_arguments(
        name,
        arguments,
        runtime_paths,
        toolkit_name=toolkit_name,
        agent_name=agent_name,
        worker_options=worker_options,
    )
    return digest or approval_arguments_digest(arguments)


def scratch_approval_digest(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
    *,
    toolkit_name: str | None = None,
) -> str | None:
    """Return an exact placement binding for a named worker or scratch call, if one is required."""
    return approval_card_arguments(name, arguments, runtime_paths, toolkit_name=toolkit_name)[1]


def approval_binds_tool(call: ApprovalCall, tool: ToolExecution, runtime_paths: RuntimePaths) -> bool:
    """Check the call's function, arguments, and placement against the live primary's mode."""
    return call.tool_name == tool.tool_name and call.arguments_digest == approval_tool_digest(
        tool.tool_name,
        tool.tool_args,
        runtime_paths,
        toolkit_name=call.toolkit_name,
        agent_name=call.invoking_agent,
        worker_options=tool.worker_approval_options,
    )


def worker_approval_digest(call: ApprovalCall) -> str | None:
    """Extract an exact worker approval's original placement binding before normalizing its arguments."""
    if not call.approved or not requires_exact_worker_approval(call.tool_name, call.toolkit_name):
        return None
    if call.arguments_digest is None:
        msg = "The approved worker placement could not be verified; retry the request."
        raise RuntimeError(msg)
    return call.arguments_digest

"""Project the scratch placement of a call from the primary's runtime, never its saved run state."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.config.worker_backend import scratch_workers_enabled
from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.workers.backend_kinds import requests_dedicated_worker

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.llm.runs import ToolExecution

__all__ = [
    "approval_arguments",
    "approval_binds_tool",
    "approval_tool_digest",
    "requests_approval_placement",
    "scratch_approval_digest",
]


def requests_approval_placement(name: str, arguments: Mapping[str, object] | None) -> bool:
    """Only fresh dedicated subagents and named shell calls can have approval-bound scratch placement."""
    args = arguments or {}
    return (name == "run_subagent" and requests_dedicated_worker(args)) or (
        name == "run_shell_command" and args.get("worker") is not None
    )


def _scratch_placement(name: str, arguments: Mapping[str, object] | None, runtime_paths: RuntimePaths) -> bool:
    return requests_approval_placement(name, arguments) and scratch_workers_enabled(runtime_paths)


def approval_arguments(name: str, arguments: dict[str, Any] | None, runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Show and judge the effective sandbox, preserving explicitly conflicting input for refusal."""
    args = dict(arguments or {})
    if args.get("sandbox") is None and _scratch_placement(name, args, runtime_paths):
        args["sandbox"] = True
    return args


def approval_tool_digest(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
) -> str:
    """Bind the original arguments and live placement, not the display or saved sandbox flags."""
    return scratch_approval_digest(name, arguments, runtime_paths) or approval_arguments_digest(arguments)


def scratch_approval_digest(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Return the scratch binding or no new constraint on ordinary detached approvals."""
    return (
        approval_arguments_digest(arguments, placement="off-cluster-scratch")
        if _scratch_placement(name, arguments, runtime_paths)
        else None
    )


def approval_binds_tool(call: ApprovalCall, tool: ToolExecution, runtime_paths: RuntimePaths) -> bool:
    """Check the call's function, arguments, and placement against the live primary's mode."""
    return call.tool_name == tool.tool_name and call.arguments_digest == approval_tool_digest(
        tool.tool_name,
        tool.tool_args,
        runtime_paths,
    )

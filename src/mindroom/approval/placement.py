"""Project the scratch placement of a call from the primary's runtime, never its saved run state."""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from mindroom.config.worker_backend import auxiliary_scratch_selected, scratch_workers_enabled
from mindroom.event_journal.approval_calls import approval_arguments_digest
from mindroom.workers.backend_kinds import project_scratch_sandbox, requests_dedicated_worker
from mindroom.workers.backends.kubernetes_config import configured_worker_environments, configured_worker_image
from mindroom.workers.named import NamedWorkerError, named_worker_approval_lock, parse_named_worker_sandbox

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.llm.runs import ToolExecution
    from mindroom.workers.models import WorkerEnvironment, WorkerSandboxConfig

__all__ = [
    "approval_arguments",
    "approval_binds_tool",
    "approval_card_arguments",
    "approval_tool_digest",
    "requests_approval_placement",
    "require_worker_command_approval",
    "scratch_approval_digest",
    "worker_approval_digest",
]


def requests_approval_placement(name: str, arguments: Mapping[str, object] | None) -> bool:
    """Only fresh dedicated subagents and named shell calls can have approval-bound scratch placement."""
    args = arguments or {}
    return (name == "run_subagent" and requests_dedicated_worker(args)) or (
        name == "run_worker_command" or (name == "run_shell_command" and args.get("worker") is not None)
    )


def _scratch_placement(name: str, arguments: Mapping[str, object] | None, runtime_paths: RuntimePaths) -> str | None:
    if not requests_approval_placement(name, arguments):
        return None
    if scratch_workers_enabled(runtime_paths):
        return "off-cluster-scratch"
    if name in {"run_shell_command", "run_worker_command"} and auxiliary_scratch_selected(runtime_paths):
        return "auxiliary-kubernetes-scratch"
    return None


def approval_arguments(name: str, arguments: dict[str, Any] | None, runtime_paths: RuntimePaths) -> dict[str, Any]:
    """Judge the same public arguments the card shows, never the internal image reference."""
    return approval_card_arguments(name, arguments, runtime_paths)[0]


def approval_card_arguments(
    name: str,
    arguments: Mapping[str, object] | None,
    runtime_paths: RuntimePaths,
) -> tuple[dict[str, Any], str | None]:
    """Project the card preview and its binding from one snapshot before any awaits."""
    placement = _scratch_placement(name, arguments, runtime_paths)
    args = dict(arguments or {})
    if name != "run_worker_command":
        effective = project_scratch_sandbox(args, scratch_placement=placement is not None)
        return effective, None if placement is None else approval_arguments_digest(arguments, placement=placement)
    inherited, locked_sandbox = named_worker_approval_lock(
        args.get("worker"),
        auxiliary_scratch=placement == "auxiliary-kubernetes-scratch",
    ) or (None, None)
    alias = args.get("environment")
    selected = configured_worker_environments(runtime_paths).get(alias) if isinstance(alias, str) else inherited
    effective = dict(args)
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
    return effective, _worker_command_digest(args, runtime_paths, selected, sandbox, placement)


def _worker_command_digest(
    arguments: Mapping[str, object],
    runtime_paths: RuntimePaths,
    environment: WorkerEnvironment | None,
    sandbox: WorkerSandboxConfig | None,
    placement: str | None,
) -> str:
    return approval_arguments_digest(
        {
            "arguments": dict(arguments),
            "environment": environment.alias if environment is not None else None,
            "image": environment.image if environment is not None else configured_worker_image(runtime_paths),
            "sandbox": sandbox is not None,
            "mount_dir": sandbox.mount_dir if sandbox is not None else None,
            "mount_read_only": sandbox.mount_read_only if sandbox is not None else False,
        },
        placement=placement or "named-worker",
    )


def require_worker_command_approval(
    approved_digest: str,
    arguments: Mapping[str, object],
    runtime_paths: RuntimePaths,
    environment: WorkerEnvironment | None,
    sandbox: WorkerSandboxConfig | None,
) -> None:
    """Compare the approved binding to the effective placement under the fleet's admission lock."""
    placement = _scratch_placement("run_worker_command", arguments, runtime_paths)
    if approved_digest != _worker_command_digest(arguments, runtime_paths, environment, sandbox, placement):
        msg = "The named worker placement changed while approval was pending; retry the request."
        raise NamedWorkerError(msg)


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
    return approval_card_arguments(name, arguments, runtime_paths)[1]


def approval_binds_tool(call: ApprovalCall, tool: ToolExecution, runtime_paths: RuntimePaths) -> bool:
    """Check the call's function, arguments, and placement against the live primary's mode."""
    return call.tool_name == tool.tool_name and call.arguments_digest == approval_tool_digest(
        tool.tool_name,
        tool.tool_args,
        runtime_paths,
    )


def worker_approval_digest(call: ApprovalCall) -> str | None:
    """Extract an exact worker approval's original placement binding before normalizing its arguments."""
    if not call.approved or call.tool_name != "run_worker_command":
        return None
    if call.arguments_digest is None:
        msg = "The approved worker placement could not be verified; retry the request."
        raise RuntimeError(msg)
    return call.arguments_digest

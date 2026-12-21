"""Tool-call approval rule evaluation and public approval API."""

from __future__ import annotations

import importlib.util
import inspect
import json
import threading
from collections.abc import Buffer, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION, WORKER_SHELL_FUNCTION
from mindroom.approval import manager as approval_manager
from mindroom.approval.auto_approve_windows import auto_approve_expires_at
from mindroom.approval.manager import (
    ApprovalActionResult,
)
from mindroom.approval.placement import approval_arguments, approval_card_arguments
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.constants import RuntimePaths, resolve_config_relative_path
from mindroom.logging_config import get_logger
from mindroom.mcp.config import normalize_mcp_tool_name_filter, resolved_mcp_tool_prefix
from mindroom.mcp.toolkit import require_mcp_server_manager
from mindroom.requester_identity import is_human_requester_id, resolve_human_requester_alias
from mindroom.tool_approval_grants import grant_operation, requires_exact_worker_approval
from mindroom.tool_system.approval_exemptions import tool_call_is_approval_exempt
from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context
from mindroom.tool_system.filters import tool_name_allowed
from mindroom.tool_system.runtime_context import current_execution_identity
from mindroom.tool_system.worker_routing import build_agent_toolkit_worker_target, build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path
    from types import ModuleType

    from mindroom.config.main import Config
    from mindroom.config.resolution import ResolvedAgent
    from mindroom.tool_system.declarations import ApprovalAlias
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = [
    "NO_APPROVER_REASON",
    "BackgroundScriptToolOrigin",
    "MatrixApprovalAction",
    "ToolApprovalDecision",
    "ToolApprovalScriptError",
    "approval_policy_names",
    "effective_tool_approval_policy",
    "evaluate_tool_approval",
    "handle_matrix_approval_action",
    "human_gate",
    "is_process_active_approval_card",
    "resolve_tool_approval_approver",
    "scheduled_call_offers_any_arguments",
    "shutdown_approval_runtime",
    "tool_may_require_approval",
    "toolkit_approval_alias",
]

NO_APPROVER_REASON = "No approval recipient is configured; the tool was denied safely."
# The terminal card edit carries the reason twice, and nio encrypts it as ASCII-escaped JSON that base64 grows by 4/3.
# Escaping turns one emoji into 12 bytes, so the reply is bounded by escaped size to keep the edit below the event limit.
_MAX_RESOLUTION_REASON_JSON_BYTES = 2000
_SCRIPT_CACHE: dict[tuple[str, int], ModuleType] = {}
_SCRIPT_CACHE_LOCK = threading.Lock()
logger = get_logger(__name__)


class ToolApprovalScriptError(RuntimeError):
    """One approval-script load or execution failure, or one approval alias judge failure."""


@dataclass(frozen=True, slots=True)
class BackgroundScriptToolOrigin:
    """Durable identity for one background-script tool call."""

    run_id: str
    call_id: str
    requester_id: str
    toolkit_name: str
    function_name: str


@dataclass(frozen=True, slots=True)
class ToolApprovalDecision:
    """A gated call's final approval decision."""

    approved: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class MatrixApprovalAction:
    """One Matrix approval action emitted by a reaction, reply, or custom event."""

    room_id: str
    sender_id: str
    card_event_id: str | None
    status: Literal["approved", "denied"] | None
    reason: str | None
    auto_approve_seconds: int | None = None
    action: Literal["revoke_auto_approval"] | None = None
    grant_id: str | None = None
    current_binding: str | None = None
    scheduled_scope: str | None = None


def _load_script_module(
    script: str,
    runtime_paths: RuntimePaths,
) -> tuple[ModuleType, Path]:
    resolved_path = resolve_config_relative_path(script, runtime_paths)
    if not resolved_path.is_file():
        msg = f"Approval script '{resolved_path}' was not found."
        raise ToolApprovalScriptError(msg)

    mtime_ns = resolved_path.stat().st_mtime_ns
    cache_key = (str(resolved_path), mtime_ns)
    with _SCRIPT_CACHE_LOCK:
        cached_module = _SCRIPT_CACHE.get(cache_key)
    if cached_module is not None:
        return cached_module, resolved_path

    spec = importlib.util.spec_from_file_location(f"mindroom_tool_approval_{uuid4().hex}", resolved_path)
    if spec is None or spec.loader is None:
        msg = f"Approval script '{resolved_path}' could not be loaded."
        raise ToolApprovalScriptError(msg)

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        msg = f"Approval script '{resolved_path}' failed to import with {type(exc).__name__}"
        raise ToolApprovalScriptError(msg) from exc

    with _SCRIPT_CACHE_LOCK:
        cached_module = _SCRIPT_CACHE.get(cache_key)
        if cached_module is not None:
            return cached_module, resolved_path
        stale_keys = [key for key in _SCRIPT_CACHE if key[0] == str(resolved_path) and key != cache_key]
        for stale_key in stale_keys:
            _SCRIPT_CACHE.pop(stale_key, None)
        _SCRIPT_CACHE[cache_key] = module
    return module, resolved_path


# The approved-egress switch's tool asks before each network grant unless an authored rule already requires approval.
_APPROVED_EGRESS_RULE = ApprovalRuleConfig(match="request_network_access", action="require_approval")


def _requires_default_workdir(rule: ApprovalRuleConfig) -> bool:
    """Treat command allowlists as scoped to the default cwd unless they name a workdir matcher."""
    return (
        rule.action == "auto_approve"
        and rule.arguments is not None
        and "args" in rule.arguments
        and "workdir" not in rule.arguments
    )


def _candidate_rules(
    config: Config,
    tool_name: str,
    *,
    agent_name: str | None = None,
    fixed_arguments: Mapping[str, Any] | None = None,
) -> tuple[tuple[ApprovalRuleConfig, ...], bool]:
    """Return ordered rules that could match ``tool_name`` (and ``agent_name`` / ``fixed_arguments``) and whether default is reachable."""
    applicable: list[ApprovalRuleConfig] = []
    for rule in config.tool_approval.rules:
        if not rule.matches_tool(tool_name):
            continue
        if agent_name is not None and not rule.matches_agent(agent_name):
            continue
        if fixed_arguments is not None:
            arg_match = rule.fixed_arguments_match(fixed_arguments)
            if arg_match == "no":
                continue
            arguments_unconditional = arg_match == "full"
            # Without a toolkit owner, keep the fallback reachable for either shell command name.
            if tool_name in {SHELL_FUNCTION, WORKER_SHELL_FUNCTION} and _requires_default_workdir(rule):
                if fixed_arguments.get("workdir") is not None:
                    continue
                arguments_unconditional &= "workdir" in fixed_arguments
        else:
            arguments_unconditional = rule.arguments is None
        applicable.append(rule)
        if arguments_unconditional and rule.mcp_read_only is None and (agent_name is not None or rule.agents is None):
            return tuple(applicable), False
    return tuple(applicable), True


def _mcp_approval_worker_target(
    agent: ResolvedAgent,
    agent_name: str,
    runtime_paths: RuntimePaths,
    requester_id: str | None,
) -> ResolvedWorkerTarget | None:
    identity = current_execution_identity()
    if identity is None:
        if requester_id is None and (context := get_tool_runtime_context()) is not None:
            requester_id = context.requester_id
        identity = build_requester_execution_identity(
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            requester_id=requester_id,
        )
    try:
        return build_agent_toolkit_worker_target(
            agent.policy.effective_execution_scope,
            agent_name,
            is_private=agent.policy.is_private,
            execution_identity=identity,
            runtime_paths=runtime_paths,
        )
    except ValueError:
        return None


def _mcp_tool_allowed(agent: ResolvedAgent | None, owner: str, remote_name: str) -> bool:
    overrides = next(
        (entry.tool_config_overrides for entry in (agent.tools.authored if agent else ()) if entry.name == owner),
        {},
    )
    return tool_name_allowed(
        remote_name,
        include=normalize_mcp_tool_name_filter(cast("list[str] | str | None", overrides.get("include_tools"))),
        exclude=normalize_mcp_tool_name_filter(cast("list[str] | str | None", overrides.get("exclude_tools"))),
    )


async def _is_mcp_read_only(
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: Mapping[str, Any],
    agent_name: str,
    *,
    requester_id: str | None,
    toolkit_name: str | None,
) -> bool:
    if toolkit_name is None and (call := current_tool_call()) is not None and call.function.name == tool_name:
        toolkit_name = call.function.registered_toolkit
    if toolkit_name is None or not toolkit_name.startswith("mcp_"):
        return False
    server_id = toolkit_name.removeprefix("mcp_")
    server = config.mcp_servers.get(server_id)
    if server is None or not server.enabled or (manager := require_mcp_server_manager()) is None:
        return False

    prefix = resolved_mcp_tool_prefix(server_id, server)
    if server.auth is not None and tool_name == f"{prefix}_call_tool":
        remote_name = arguments.get("tool_name")
        if not isinstance(remote_name, str):
            return False
        tool_name = f"{prefix}_{remote_name}"

    agent = config.resolve_agent(agent_name) if agent_name in config.agents else None
    worker_target = None
    if server.auth is not None and (
        agent is None
        or (worker_target := _mcp_approval_worker_target(agent, agent_name, runtime_paths, requester_id)) is None
    ):
        return False
    catalog = await manager.trusted_catalog_for_approval(server_id, expected_config=config, worker_target=worker_target)
    if catalog is None:
        return False
    return any(
        tool.function_name == tool_name
        and tool.read_only_hint is True
        and _mcp_tool_allowed(agent, toolkit_name, tool.remote_name)
        for tool in catalog.tools
    )


async def _matching_tool_approval_rule(
    config: Config,
    tool_name: str,
    *,
    agent_name: str,
    arguments: Mapping[str, Any],
    toolkit_name: str | None,
    resolve_mcp_read_only: Callable[[], Awaitable[bool]] | None,
) -> ApprovalRuleConfig | None:
    overrides_shell_workdir = arguments.get("workdir") is not None and (
        tool_name == SHELL_FUNCTION or requires_exact_worker_approval(tool_name, toolkit_name)
    )
    is_mcp_read_only = None
    rule = None
    for candidate in config.tool_approval.rules:
        if (
            not candidate.matches_tool(tool_name)
            or not candidate.matches_agent(agent_name)
            or (overrides_shell_workdir and _requires_default_workdir(candidate))
            or not candidate.matches_arguments(arguments)
        ):
            continue
        if candidate.mcp_read_only is not None:
            if is_mcp_read_only is None:
                is_mcp_read_only = await resolve_mcp_read_only() if resolve_mcp_read_only is not None else False
            if candidate.mcp_read_only is not is_mcp_read_only:
                continue
        rule = candidate
        break
    if (
        config.approved_egress_enabled
        and _APPROVED_EGRESS_RULE.matches_tool(tool_name)
        and (rule is None or rule.action != "require_approval")
    ):
        return _APPROVED_EGRESS_RULE
    return rule


def effective_tool_approval_policy(
    config: Config,
    tool_name: str,
    *,
    agent_name: str | None = None,
) -> tuple[tuple[str, ...], str | None, bool]:
    """Return the canonical approval policy affecting ``tool_name`` (and ``agent_name`` when given)."""
    applicable, reaches_default = _candidate_rules(config, tool_name, agent_name=agent_name)
    canonical_rules = tuple(json.dumps(rule.model_dump(), sort_keys=True, separators=(",", ":")) for rule in applicable)
    return (
        canonical_rules,
        config.tool_approval.default if reaches_default else None,
        config.approved_egress_enabled and _APPROVED_EGRESS_RULE.matches_tool(tool_name),
    )


def _rule_timeout(rule: ApprovalRuleConfig, default_timeout: float) -> float:
    return default_timeout if rule.timeout_days is None else rule.timeout_days * 86400


def _rules_may_ask(
    config: Config,
    tool_name: str,
    *,
    agent_name: str | None = None,
    fixed_arguments: Mapping[str, Any] | None = None,
    default_timeout_seconds: float | None = None,
) -> tuple[bool, float]:
    """Return whether the rules matching ``tool_name`` may ask about a call of it, and how long its card stays open."""
    applicable, reaches_default = _candidate_rules(
        config,
        tool_name,
        agent_name=agent_name,
        fixed_arguments=fixed_arguments,
    )
    default_timeout = (
        config.tool_approval.timeout_days * 86400 if default_timeout_seconds is None else default_timeout_seconds
    )
    if config.approved_egress_enabled and _APPROVED_EGRESS_RULE.matches_tool(tool_name):
        asking_timeouts = [
            _rule_timeout(rule, default_timeout) if rule.action == "require_approval" else default_timeout
            for rule in applicable
        ]
        if reaches_default:
            asking_timeouts.append(default_timeout)
    else:
        asking_timeouts = [_rule_timeout(rule, default_timeout) for rule in applicable if rule.action != "auto_approve"]
        if reaches_default and config.tool_approval.default == "require_approval":
            asking_timeouts.append(default_timeout)
    if not asking_timeouts:
        return False, default_timeout
    return True, min(asking_timeouts)


def tool_may_require_approval(
    config: Config,
    tool_name: str,
    alias: ApprovalAlias | None = None,
    *,
    agent_name: str | None = None,
    fixed_arguments: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether one tool must use the persisted confirmation boundary.

    A function with an approval ``alias`` must also when the function it is judged as must.
    """
    return _rules_may_ask(config, tool_name, agent_name=agent_name, fixed_arguments=fixed_arguments)[0] or (
        alias is not None and _rules_may_ask(config, alias.judged_as, agent_name=agent_name)[0]
    )


def toolkit_approval_alias(
    config: Config,
    tools: ToolRegistry,
    toolkit: str | None,
    function_name: str,
) -> ApprovalAlias | None:
    """Return the approval alias that the tool ``toolkit`` names declares for its function ``function_name``.

    ``toolkit`` is the registered tool the function comes from, or the authored toolkit a call names, whose preset or
    implied tools each count; None, for a function generated for the agent, declares none.
    """
    if toolkit is None:
        return None
    for name in config.expand_tool_names([toolkit]):
        metadata = tools.get(name)
        if metadata is not None and function_name in metadata.approval_aliases:
            return metadata.approval_aliases[function_name]
    return None


def approval_policy_names(
    config: Config,
    tools: ToolRegistry,
    registered_toolkit: str | None,
    function_name: str,
) -> tuple[str, ...]:
    """Return the tool names whose approval rules judge ``(registered_toolkit, function_name)``."""
    # A scheduled call runs only with the approval its requester gave when it was scheduled.
    if registered_toolkit == "scheduler" and function_name == "run_scheduled_call":
        return ()
    alias = toolkit_approval_alias(config, tools, registered_toolkit, function_name)
    return (function_name, alias.judged_as) if alias is not None else (function_name,)


def resolve_tool_approval_approver(
    config: Config,
    runtime_paths: RuntimePaths,
    requester_id: str | None,
) -> str | None:
    """Return the human requester allowed to resolve one approval request."""
    if requester_id is None or not requester_id.startswith("@") or ":" not in requester_id:
        return None
    canonical_requester_id = resolve_human_requester_alias(requester_id, config, runtime_paths)
    if not is_human_requester_id(canonical_requester_id, config, runtime_paths):
        return None
    return canonical_requester_id


def human_gate(
    runtime_paths: RuntimePaths,
    *,
    approver_id: str | None,
    room_id: str | None,
    thread_id: str | None,
    allow_auto_approve_window: bool = True,
) -> ToolApprovalDecision | None:
    """Decide a gated call that no person needs to or can answer, or return None to ask its approver.

    The approver's auto-approve window in the conversation approves it. A call no one may approve is denied with a
    reason.
    """
    if (
        allow_auto_approve_window
        and auto_approve_expires_at(runtime_paths, room_id=room_id, thread_id=thread_id, requester_id=approver_id)
        is not None
    ):
        return ToolApprovalDecision(approved=True)
    if approver_id is None:
        return ToolApprovalDecision(approved=False, reason=NO_APPROVER_REASON)
    return None


async def evaluate_tool_approval(
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: dict[str, Any],
    agent_name: str,
    alias: ApprovalAlias | None,
    *,
    default_timeout_seconds: float | None = None,
    requester_id: str | None = None,
    toolkit_name: str | None = None,
    arguments_projected: bool = False,
) -> tuple[bool, float]:
    """Return the approval decision for one tool call, and how long its card stays open.

    A call of a function with an approval ``alias`` also needs approval when a call of the function it is judged as,
    one its ``judge`` names, would under that function's own rules; when its arguments cannot tell, whenever those
    rules may ask. ``default_timeout_seconds`` overrides the wait only where a rule does not set its own.
    MCP hints require a registered toolkit owner, supplied via ``toolkit_name`` or the matching active call.
    A function name alone never establishes MCP ownership.
    """
    default_timeout = (
        config.tool_approval.timeout_days * 86400 if default_timeout_seconds is None else default_timeout_seconds
    )
    if not arguments_projected:
        arguments = approval_arguments(
            tool_name,
            arguments,
            runtime_paths,
            toolkit_name=toolkit_name,
            agent_name=agent_name,
        )
    requires_approval, timeout_seconds = await _evaluate_rules(
        config,
        runtime_paths,
        tool_name,
        arguments,
        agent_name,
        default_timeout=default_timeout,
        toolkit_name=toolkit_name,
        resolve_mcp_read_only=partial(
            _is_mcp_read_only,
            config,
            runtime_paths,
            tool_name,
            arguments,
            agent_name,
            requester_id=requester_id,
            toolkit_name=toolkit_name,
        ),
    )
    if requires_approval or alias is None:
        return requires_approval, timeout_seconds
    judged_may_ask, judged_timeout_seconds = _rules_may_ask(
        config,
        alias.judged_as,
        agent_name=agent_name,
        default_timeout_seconds=default_timeout,
    )
    if not judged_may_ask:
        return False, timeout_seconds
    judged_calls = await _judged_calls(alias, tool_name, arguments)
    if judged_calls is None:
        return True, judged_timeout_seconds
    for judged_arguments in judged_calls:
        # An alias projects another function's policy, not a witnessed call to an MCP catalog entry.
        judged = await _evaluate_rules(
            config,
            runtime_paths,
            alias.judged_as,
            dict(judged_arguments),
            agent_name,
            default_timeout=default_timeout,
        )
        if judged[0]:
            return judged
    return False, timeout_seconds


async def _judged_calls(
    alias: ApprovalAlias,
    tool_name: str,
    arguments: dict[str, Any],
) -> Sequence[Mapping[str, object]] | None:
    """Return the calls ``alias``'s judge says one call of ``tool_name`` amounts to, failing as an approval script does.

    The judge runs in a worker thread, so a slow one holds up only the call it judges.
    """
    try:
        judged_calls = await run_blocking_until_complete(alias.judge, arguments)
    except Exception as exc:
        logger.warning("Approval alias judge raised", tool_name=tool_name, exc_info=True)
        msg = f"Approval alias judge of '{tool_name}' failed with {type(exc).__name__}"
        raise ToolApprovalScriptError(msg) from exc
    if judged_calls is None:
        return None
    # Text and binary data are sequences too, but never of calls: an empty one would otherwise approve the call.
    if (
        not isinstance(judged_calls, Sequence)
        or isinstance(judged_calls, str | Buffer)
        or not all(isinstance(call, Mapping) for call in judged_calls)
    ):
        msg = f"Approval alias judge of '{tool_name}' returned neither a sequence of argument mappings nor None."
        raise ToolApprovalScriptError(msg)
    return judged_calls


async def _evaluate_rules(
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: dict[str, Any],
    agent_name: str,
    *,
    default_timeout: float,
    toolkit_name: str | None = None,
    resolve_mcp_read_only: Callable[[], Awaitable[bool]] | None = None,
) -> tuple[bool, float]:
    """Return the decision of the rules that match ``tool_name`` itself for one call of it."""
    if tool_call_is_approval_exempt(tool_name, arguments, runtime_paths):
        return False, default_timeout

    rule = await _matching_tool_approval_rule(
        config,
        tool_name,
        agent_name=agent_name,
        arguments=arguments,
        toolkit_name=toolkit_name,
        resolve_mcp_read_only=resolve_mcp_read_only,
    )
    if rule is None:
        return config.tool_approval.default == "require_approval", default_timeout
    timeout_seconds = _rule_timeout(rule, default_timeout)
    if rule.script is None:
        return rule.action != "auto_approve", timeout_seconds

    module, resolved_path = _load_script_module(rule.script, runtime_paths)
    check = getattr(module, "check", None)
    if not callable(check):
        msg = f"Approval script '{resolved_path}' must define callable check(tool_name, arguments, agent_name)."
        raise ToolApprovalScriptError(msg)
    try:
        result = check(tool_name, arguments, agent_name)
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        logger.warning("Approval script raised", script_path=str(resolved_path), exc_info=True)
        msg = f"Approval script '{resolved_path}' failed with {type(exc).__name__}"
        raise ToolApprovalScriptError(msg) from exc
    if not isinstance(result, bool):
        msg = f"Approval script '{resolved_path}' returned a non-bool result."
        raise ToolApprovalScriptError(msg)
    return result, timeout_seconds


def _bounded_resolution_reason(reason: str) -> str:
    """Return the longest prefix whose ASCII-escaped JSON string body fits the reason budget."""
    escaped_bytes = 0
    for index, character in enumerate(reason):
        escaped_bytes += len(json.dumps(character)) - 2
        if escaped_bytes > _MAX_RESOLUTION_REASON_JSON_BYTES:
            return reason[:index]
    return reason


async def handle_matrix_approval_action(
    action: MatrixApprovalAction,
    *,
    authorize_responder: Callable[[str], bool],
    before_consume: Callable[[], Awaitable[None]] | None = None,
) -> ApprovalActionResult:
    """Resolve a durable continuation card anchored to its Matrix event."""
    manager = approval_manager.get_approval_store()
    if manager is None:
        return ApprovalActionResult(consumed=False)
    sanitized_reason = (
        _bounded_resolution_reason(action.reason.strip())
        if isinstance(action.reason, str) and action.reason.strip()
        else None
    )
    if action.card_event_id is None:
        return ApprovalActionResult(consumed=False)
    if (
        action.action == "revoke_auto_approval"
        and action.grant_id is not None
        and action.status is None
        and action.auto_approve_seconds is None
        and action.scheduled_scope is None
    ):
        return await manager.handle_grant_revocation(
            room_id=action.room_id,
            sender_id=action.sender_id,
            card_event_id=action.card_event_id,
            grant_id=action.grant_id,
            authorize_responder=authorize_responder,
            before_consume=before_consume,
        )
    if (
        action.status is None
        or action.action is not None
        or action.grant_id is not None
        or (action.scheduled_scope is not None and action.auto_approve_seconds is not None)
    ):
        return ApprovalActionResult(consumed=False)
    return await manager.handle_card_response(
        room_id=action.room_id,
        sender_id=action.sender_id,
        card_event_id=action.card_event_id,
        status=action.status,
        reason=sanitized_reason,
        before_consume=before_consume,
        authorize_responder=authorize_responder,
        auto_approve_seconds=action.auto_approve_seconds,
        current_binding=action.current_binding,
        scheduled_scope=action.scheduled_scope,
    )


def scheduled_call_offers_any_arguments(
    config: Config,
    tool_name: str,
    arguments: dict[str, object],
    *,
    requester_id: str,
    approver_id: str,
    authored_confirmation: bool,
    tools: ToolRegistry | None = None,
    toolkit_name: str | None = None,
    runtime_paths: RuntimePaths | None = None,
    agent_name: str | None = None,
) -> bool:
    """Return whether a scheduled call's card may offer approving any arguments.

    Like a timed approval, the broader scope needs requesters who approve their own
    calls. A tool that asks for its own confirmation is approved only for the exact
    call shown. Generic MCP dispatch names its remote tool in the arguments, so
    approving any arguments there would approve every tool on the server.
    """
    if not config.tool_approval.scheduled_any_arguments or approver_id != requester_id or authored_confirmation:
        return False
    if runtime_paths is not None and (
        approval_card_arguments(tool_name, arguments, runtime_paths, toolkit_name=toolkit_name, fresh_worker=True)[1]
        is not None
    ):
        return False
    operation = grant_operation(
        config,
        tool_name,
        arguments,
        tools=tools,
        toolkit_name=toolkit_name,
        runtime_paths=runtime_paths,
        agent_name=agent_name,
        requester_id=requester_id,
    )
    return operation is not None and operation.mcp_server_id is None


def is_process_active_approval_card(card_event_id: str) -> bool:
    """Return whether one approval card is being settled in this process."""
    manager = approval_manager.get_approval_store()
    return manager is not None and manager.has_active_in_memory_approval_card(card_event_id)


async def shutdown_approval_runtime() -> None:
    """Stop approval transport work, drop runtime state, and clear script state."""
    try:
        await approval_manager.shutdown_approval_manager()
    finally:
        with _SCRIPT_CACHE_LOCK:
            _SCRIPT_CACHE.clear()

"""Apply tool approval policy to runtime calls, their aliases, and approval scripts."""

from __future__ import annotations

import importlib.util
import inspect
import threading
from collections.abc import Buffer, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from mindroom.approval import policy
from mindroom.approval.auto_approve_windows import auto_approve_expires_at
from mindroom.approval.placement import approval_arguments, approval_card_arguments
from mindroom.background_tasks import run_blocking_until_complete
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

    from mindroom.config.approval import ApprovalRuleConfig
    from mindroom.config.main import Config
    from mindroom.config.resolution import ResolvedAgent
    from mindroom.tool_system.declarations import ApprovalAlias
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = [
    "NO_APPROVER_REASON",
    "BackgroundScriptToolOrigin",
    "ToolApprovalDecision",
    "ToolApprovalScriptError",
    "approval_policy_names",
    "clear_approval_script_cache",
    "effective_tool_approval_policy",
    "evaluate_tool_approval",
    "human_gate",
    "non_resumable_passthrough_alias",
    "resolve_tool_approval_approver",
    "scheduled_call_offers_any_arguments",
    "tool_may_require_approval",
    "toolkit_approval_alias",
]

NO_APPROVER_REASON = "No approval recipient is configured; the tool was denied safely."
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


def clear_approval_script_cache() -> None:
    """Discard script state when the approval runtime shuts down."""
    with _SCRIPT_CACHE_LOCK:
        _SCRIPT_CACHE.clear()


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


def effective_tool_approval_policy(
    config: Config,
    tool_name: str,
    *,
    agent_name: str | None = None,
) -> tuple[tuple[str, ...], str | None, bool]:
    """Return the canonical approval policy affecting ``tool_name`` (and ``agent_name`` when given)."""
    return policy.effective_policy(
        config.tool_approval,
        tool_name,
        approved_egress_enabled=config.approved_egress_enabled,
        agent_name=agent_name,
    )


def _iter_approval_aliases(alias: ApprovalAlias | tuple[ApprovalAlias, ...] | None) -> tuple[ApprovalAlias, ...]:
    if alias is None:
        return ()
    return alias if isinstance(alias, tuple) else (alias,)


def tool_may_require_approval(
    config: Config,
    tool_name: str,
    alias: ApprovalAlias | tuple[ApprovalAlias, ...] | None = None,
    *,
    agent_name: str | None = None,
    fixed_arguments: Mapping[str, Any] | None = None,
) -> bool:
    """Return whether one tool must use the persisted confirmation boundary.

    A function with an approval ``alias`` must also when the function it is judged as must.
    """
    may_ask = partial(
        policy.rules_may_ask,
        config.tool_approval,
        approved_egress_enabled=config.approved_egress_enabled,
        agent_name=agent_name,
    )
    return may_ask(tool_name, fixed_arguments=fixed_arguments)[0] or any(
        may_ask(item.judged_as)[0] for item in _iter_approval_aliases(alias)
    )


def toolkit_approval_alias(
    config: Config,
    tools: ToolRegistry,
    toolkit: str | None,
    function_name: str,
) -> ApprovalAlias | tuple[ApprovalAlias, ...] | None:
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


def non_resumable_passthrough_alias(
    config: Config,
    tools: ToolRegistry,
    toolkit: str | None,
    function_name: str,
) -> ApprovalAlias | None:
    """Only a single, opted-in alias may be checked without a resumable approval gate."""
    alias = toolkit_approval_alias(config, tools, toolkit, function_name)
    return (
        alias if alias is not None and not isinstance(alias, tuple) and alias.allow_non_resumable_passthrough else None
    )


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
    return tuple(dict.fromkeys((function_name, *(item.judged_as for item in _iter_approval_aliases(alias)))))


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
    alias: ApprovalAlias | tuple[ApprovalAlias, ...] | None,
    *,
    default_timeout_seconds: float | None = None,
    requester_id: str | None = None,
    toolkit_name: str | None = None,
    arguments_projected: bool = False,
) -> tuple[bool, float]:
    """Return the approval decision for one tool call, and how long its card stays open.

    A call of a function with an approval ``alias`` also needs approval when a call of the function it is judged as,
    one its ``judge`` names, would under that function's own rules; when its arguments cannot tell, whenever those
    rules may ask. Equivalent spellings share an allowlist but can add spelling-specific requirements.
    ``default_timeout_seconds`` overrides the wait only where a rule does not set its own.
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
    apply = partial(_apply_rule, config, runtime_paths, agent_name=agent_name, default_timeout=default_timeout)
    original = await _match_rules(
        config,
        runtime_paths,
        tool_name,
        arguments,
        agent_name=agent_name,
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
    aliases = _iter_approval_aliases(alias)
    own_alias = next((item for item in aliases if item.equivalent_spellings and item.judged_as == tool_name), None)

    judge = partial(_evaluate_alias, config, runtime_paths, tool_name, arguments, agent_name, default_timeout)
    own_decision = await apply(tool_name, original) if own_alias is None else await judge(own_alias, original)
    if own_decision is not None and own_decision[0]:
        return own_decision
    for item in aliases:
        if item is not own_alias and (decision := await judge(item)) is not None and decision[0]:
            return decision
    if own_decision is not None:
        return own_decision
    return False, default_timeout if original.rule is None else policy.rule_timeout(original.rule, default_timeout)


@dataclass(frozen=True, slots=True)
class _RuleMatch:
    arguments: dict[str, Any]
    rule: ApprovalRuleConfig | None = None
    exempt: bool = False


async def _evaluate_alias(
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: dict[str, Any],
    agent_name: str,
    default_timeout: float,
    alias: ApprovalAlias,
    original: _RuleMatch | None = None,
) -> tuple[bool, float] | None:
    may_ask, timeout = policy.rules_may_ask(
        config.tool_approval,
        alias.judged_as,
        approved_egress_enabled=config.approved_egress_enabled,
        agent_name=agent_name,
        default_timeout_seconds=default_timeout,
    )
    apply = partial(
        _apply_rule,
        config,
        runtime_paths,
        alias.judged_as,
        agent_name=agent_name,
        default_timeout=default_timeout,
    )
    if not may_ask:
        return await apply(original) if original is not None else None
    calls = await _judged_calls(alias, tool_name, arguments)
    if calls is None:
        if original is not None and (decision := await apply(original))[0]:
            return decision
        return True, timeout
    # A projection does not establish that a call belongs to a registered MCP catalog entry.
    match = partial(_match_rules, config, runtime_paths, alias.judged_as, agent_name=agent_name)
    if alias.equivalent_spellings and calls:
        # Compare the actual call's rule too, even when a new alias supplies different script arguments.
        matches = [
            original if original is not None and original.arguments == args else await match(dict(args))
            for args in calls
        ]
        if original is not None and not any(item is original for item in matches):
            matches.append(original)
        return await _evaluate_spellings(config, matches, apply, default_timeout)
    for args in calls:
        decision = await apply(await match(dict(args)))
        if decision[0]:
            return decision
    return await apply(original) if original is not None else None


async def _evaluate_spellings(
    config: Config,
    matches: list[_RuleMatch],
    apply: Callable[[_RuleMatch], Awaitable[tuple[bool, float]]],
    default_timeout: float,
) -> tuple[bool, float] | None:
    """Run scripts on the first spelling only, and ignore fallbacks shadowed by an earlier allow."""
    rules = config.tool_approval.rules
    primary = matches[0]

    def priority(match: _RuleMatch) -> int:
        if match.rule is None:
            return -1 if match.exempt else len(rules)
        # Only authored rules have an index. The implicit approved-egress requirement is never shadowed.
        return next((index for index, rule in enumerate(rules) if rule is match.rule), -1)

    allows: list[tuple[int, dict[str, Any]]] = []
    for match in sorted(matches, key=priority):
        rank = priority(match)
        if any(
            earlier < rank and (match.rule is None or match.rule.matches_arguments(arguments))
            for earlier, arguments in allows
        ):
            continue
        if match is not primary and match.rule is not None and match.rule.script is not None:
            if primary.rule is not None and match.rule.script == primary.rule.script:
                continue
            # A script selected only by a different spelling must not get invented arguments or silently allow.
            return True, policy.rule_timeout(match.rule, default_timeout)
        decision = await apply(match)
        if decision[0]:
            return decision
        allows.append((rank, match.arguments))
    return None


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


async def _match_rules(
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    agent_name: str,
    toolkit_name: str | None = None,
    resolve_mcp_read_only: Callable[[], Awaitable[bool]] | None = None,
) -> _RuleMatch:
    if tool_call_is_approval_exempt(tool_name, arguments, runtime_paths):
        return _RuleMatch(arguments, exempt=True)
    rule = await policy.match_rule(
        config.tool_approval,
        tool_name,
        approved_egress_enabled=config.approved_egress_enabled,
        agent_name=agent_name,
        arguments=arguments,
        worker_shell=requires_exact_worker_approval(tool_name, toolkit_name),
        resolve_mcp_read_only=resolve_mcp_read_only,
    )
    return _RuleMatch(arguments, rule)


async def _apply_rule(
    config: Config,
    runtime_paths: RuntimePaths,
    tool_name: str,
    match: _RuleMatch,
    *,
    agent_name: str,
    default_timeout: float,
) -> tuple[bool, float]:
    if match.exempt:
        return False, default_timeout
    rule = match.rule
    if rule is None:
        return config.tool_approval.default == "require_approval", default_timeout
    timeout_seconds = policy.rule_timeout(rule, default_timeout)
    if rule.script is None:
        return rule.action != "auto_approve", timeout_seconds

    module, resolved_path = _load_script_module(rule.script, runtime_paths)
    check = getattr(module, "check", None)
    if not callable(check):
        msg = f"Approval script '{resolved_path}' must define callable check(tool_name, arguments, agent_name)."
        raise ToolApprovalScriptError(msg)
    try:
        result = check(tool_name, match.arguments, agent_name)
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

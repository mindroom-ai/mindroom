"""Ordered tool approval rules for concrete calls and conservative preflight checks."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION, WORKER_SHELL_FUNCTION
from mindroom.config.approval import ApprovalRuleConfig

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.config.approval import ToolApprovalConfig

__all__ = ["effective_policy", "match_rule", "rule_timeout", "rules_may_ask"]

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
    approval: ToolApprovalConfig,
    tool_name: str,
    *,
    agent_name: str | None = None,
    fixed_arguments: Mapping[str, Any] | None = None,
) -> tuple[tuple[ApprovalRuleConfig, ...], bool]:
    """Return ordered rules that could match ``tool_name`` (and ``agent_name`` / ``fixed_arguments``) and whether default is reachable."""
    applicable: list[ApprovalRuleConfig] = []
    for rule in approval.rules:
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


async def match_rule(
    approval: ToolApprovalConfig,
    tool_name: str,
    *,
    approved_egress_enabled: bool,
    agent_name: str,
    arguments: Mapping[str, Any],
    worker_shell: bool,
    resolve_mcp_read_only: Callable[[], Awaitable[bool]] | None,
) -> ApprovalRuleConfig | None:
    """Select the first matching rule, consulting the concrete call's MCP evidence only if needed."""
    overrides_shell_workdir = arguments.get("workdir") is not None and (tool_name == SHELL_FUNCTION or worker_shell)
    is_mcp_read_only = None
    rule = None
    for candidate in approval.rules:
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
        approved_egress_enabled
        and _APPROVED_EGRESS_RULE.matches_tool(tool_name)
        and (rule is None or rule.action != "require_approval")
    ):
        return _APPROVED_EGRESS_RULE
    return rule


def effective_policy(
    approval: ToolApprovalConfig,
    tool_name: str,
    *,
    approved_egress_enabled: bool,
    agent_name: str | None = None,
) -> tuple[tuple[str, ...], str | None, bool]:
    """Return the canonical approval policy affecting ``tool_name`` (and ``agent_name`` when given)."""
    applicable, reaches_default = _candidate_rules(approval, tool_name, agent_name=agent_name)
    canonical_rules = tuple(json.dumps(rule.model_dump(), sort_keys=True, separators=(",", ":")) for rule in applicable)
    return (
        canonical_rules,
        approval.default if reaches_default else None,
        approved_egress_enabled and _APPROVED_EGRESS_RULE.matches_tool(tool_name),
    )


def rule_timeout(rule: ApprovalRuleConfig, default_timeout: float) -> float:
    """Return the rule-specific timeout in seconds, falling back to the caller's default."""
    return default_timeout if rule.timeout_days is None else rule.timeout_days * 86400


def rules_may_ask(
    approval: ToolApprovalConfig,
    tool_name: str,
    *,
    approved_egress_enabled: bool,
    agent_name: str | None = None,
    fixed_arguments: Mapping[str, Any] | None = None,
    default_timeout_seconds: float | None = None,
) -> tuple[bool, float]:
    """Return whether the rules matching ``tool_name`` may ask about a call of it, and how long its card stays open."""
    applicable, reaches_default = _candidate_rules(
        approval,
        tool_name,
        agent_name=agent_name,
        fixed_arguments=fixed_arguments,
    )
    default_timeout = approval.timeout_days * 86400 if default_timeout_seconds is None else default_timeout_seconds
    if approved_egress_enabled and _APPROVED_EGRESS_RULE.matches_tool(tool_name):
        asking_timeouts = [
            rule_timeout(rule, default_timeout) if rule.action == "require_approval" else default_timeout
            for rule in applicable
        ]
        if reaches_default:
            asking_timeouts.append(default_timeout)
    else:
        asking_timeouts = [rule_timeout(rule, default_timeout) for rule in applicable if rule.action != "auto_approve"]
        if reaches_default and approval.default == "require_approval":
            asking_timeouts.append(default_timeout)
    if not asking_timeouts:
        return False, default_timeout
    return True, min(asking_timeouts)

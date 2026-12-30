"""Opt-in text fields for ordinary application logs, separate from request and tool records."""

from mindroom.ai_policy import current_ai_policy_scope, payload_logging_opted_out
from mindroom.constants import TEAM_MODEL_PREFIX
from mindroom.logging_config import text_shape
from mindroom.redaction import redact_sensitive_text

__all__ = ["text_log_field"]


def _ordinary_text_allowed(*, allow_team: bool) -> bool:
    scope = current_ai_policy_scope()
    if (
        scope is None
        or not scope.principals
        or scope.logging_attribution_incomplete
        or (not allow_team if scope.team_rosters else len(scope.principals) != 1)
    ):
        return False

    # Shape-only calls should not load the tool runtime (which imports toolkits and parsers).
    from mindroom.tool_system.call_record import tool_call_summary_only  # noqa: PLC0415
    from mindroom.tool_system.runtime_context import (  # noqa: PLC0415
        current_execution_identity,
        logging_attribution_incomplete,
        logging_runtime_config,
    )

    if tool_call_summary_only() or logging_attribution_incomplete():
        return False
    try:
        live = logging_runtime_config(fallback_if_unpublished=False)
    except Exception:
        # A broken publication source must neither authorize text nor prevent the work from running.
        return False
    if live is None or not live.debug.log_llm_requests or any(name not in live.agents for name in scope.principals):
        return False
    identity = current_execution_identity()
    attributed = set(scope.principals)
    for name, roster in scope.team_rosters:
        team = live.teams.get(name) if name is not None else None
        if not roster or (name is not None and (team is None or set(team.agents) != set(roster))):
            return False
        if name is not None:
            attributed.add(name)
            if identity is not None and identity.channel == "openai_compat":
                attributed.add(f"{TEAM_MODEL_PREFIX}{name}")
    return (
        identity is None or {identity.agent_name, identity.recipient} <= attributed
    ) and not payload_logging_opted_out(live, live, None)


def text_log_field(
    name: str,
    text: str,
    *,
    allow_team: bool = True,
    shape_only: bool = False,
) -> dict[str, str | dict[str, int | bool]]:
    """Return the field's text with credentials redacted or its shape, never both."""
    if not shape_only and _ordinary_text_allowed(allow_team=allow_team):
        return {f"{name}_text": redact_sensitive_text(text)}
    return {f"{name}_shape": text_shape(text)}

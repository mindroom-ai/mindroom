"""Ordinary text diagnostics for team turns, independent of request and tool records."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.ai_policy import current_ai_policy_scope, payload_logging_opted_out, team_ai_policy_scope
from mindroom.llm.request_context import current_logging_config
from mindroom.logging_config import text_shape
from mindroom.redaction import redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["team_text_log_field"]


def _text_allowed(member_names: Sequence[str], team_name: str | None) -> bool:
    try:
        live = current_logging_config()
    except Exception:
        return False  # An unavailable publication must not authorize text or interrupt the turn.
    if live is None or not live.debug.log_llm_requests or not member_names:
        return False
    if team_name is not None:
        team = live.teams.get(team_name)
        if team is None or tuple(team.agents) != tuple(member_names):
            return False
    with team_ai_policy_scope(live, member_names, team_name=team_name):
        scope = current_ai_policy_scope()
        return (
            scope is not None
            and set(scope.principals) == set(member_names)
            and all(name in live.agents for name in member_names)
            and not payload_logging_opted_out(live, live, None)
        )


def team_text_log_field(
    field: str,
    text: str,
    member_names: Sequence[str],
    *,
    team_name: str | None = None,
    shape_only: bool = False,
) -> dict[str, str | dict[str, int | bool]]:
    """Return shape, or credential-redacted text if the live team logging policy allows it."""
    if not shape_only and _text_allowed(member_names, team_name):
        return {f"{field}_text": redact_sensitive_text(text)}
    return {f"{field}_shape": text_shape(text)}

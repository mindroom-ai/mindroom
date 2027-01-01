"""Render the date and session context an agent reads every turn."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from mindroom.prompt_rendering.templates import render_prompt_template

if TYPE_CHECKING:
    from mindroom.config.main import Config

__all__ = ["render_session_context"]


def render_session_context(config: Config, timezone: str) -> str:
    """Return the session context for the system prompt, or the transient context in minimal mode.

    It names the current date in ``timezone`` and that timezone, never a clock time, so it changes only once a day.
    """
    now = datetime.now(ZoneInfo(timezone))
    date_context = render_prompt_template(
        config.get_prompt("DATETIME_CONTEXT_TEMPLATE"),
        date_str=now.strftime("%A, %B %d, %Y"),
        timezone_str=timezone,
        timezone_abbrev=now.tzname() or timezone,
    )
    return f"<mindroom_session_context>\n{date_context.strip()}\n</mindroom_session_context>"

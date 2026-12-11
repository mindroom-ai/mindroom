"""Identify trigger tool calls that author scheduled Python."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["has_script_source", "is_script_check_write"]


def has_script_source(arguments: Mapping[str, object]) -> bool:
    """Return whether a source or path was supplied, even if it is invalid."""
    return arguments.get("source") is not None or arguments.get("path") is not None


def is_script_check_write(arguments: Mapping[str, object]) -> bool:
    """Return whether the call creates a script check or replaces its Python source."""
    action = arguments.get("action")
    if not isinstance(action, str):
        return False
    action = action.strip()
    return action == "watch_script" or (action == "update" and has_script_source(arguments))

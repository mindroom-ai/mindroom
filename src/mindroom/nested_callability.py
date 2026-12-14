"""Eligibility shared by nested tools that must return inside their caller's tool call."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.custom_tools.job import is_job_function
from mindroom.delegation.state import is_delegate_toolkit_function

if TYPE_CHECKING:
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["inline_nested_callable"]


def inline_nested_callable(function: ToolFunction) -> bool:
    """Keep approvals, native-only calls, run control, job controls, and child runs with the reply."""
    return not (
        function.gate is not None
        or function.direct_only
        or function.requires_native_run
        or function.controls_run
        or is_job_function(function)
        or is_delegate_toolkit_function(function)
    )

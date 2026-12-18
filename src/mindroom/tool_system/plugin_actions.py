"""Primary runtime binding for SDK actions initiated outside tool calls."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.context_scope import current_tool_call, get_tool_runtime_context

if TYPE_CHECKING:
    from mindroom.runtime_protocols import OrchestratorRuntime

__all__ = ["assert_not_in_tool_call", "bind_plugin_runtime", "get_plugin_runtime", "plugin_runtime_is_current"]

_runtime: OrchestratorRuntime | None = None


def bind_plugin_runtime(runtime: OrchestratorRuntime | None) -> None:
    """Bind the primary orchestrator while it serves plugin actions."""
    global _runtime
    _runtime = runtime


def get_plugin_runtime() -> OrchestratorRuntime | None:
    """Return the current primary orchestrator, if bound."""
    return _runtime


def plugin_runtime_is_current(runtime: OrchestratorRuntime) -> bool:
    """Return whether this runtime is still bound and running."""
    return get_plugin_runtime() is runtime and runtime.running


def assert_not_in_tool_call(api_name: str) -> None:
    """Require an out-of-band caller rather than a running tool."""
    if get_tool_runtime_context() is not None or current_tool_call() is not None:
        msg = f"{api_name}() cannot be called from a tool call"
        raise RuntimeError(msg)

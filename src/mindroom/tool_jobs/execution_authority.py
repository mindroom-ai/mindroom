"""Current function authority rechecked immediately before application entry.

A ``JobTool`` is what admission and grant checks read about one function an actor offers, and a ``JobCall`` is one
call of it; the call a task is running under is bound here, so every cooperative checkpoint can recheck its grant
and a management tool can find the exact call whose result it consumes.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from mindroom.tool_jobs.instances import get_execution_authorizer
from mindroom.tool_system.context_scope import get_detached_requester_context, get_tool_runtime_context

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.invocation import ToolCallContext
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "JobCall",
    "JobTool",
    "authorized_tool_call",
    "check_current_execution_authority",
    "current_execution_grant",
    "current_job_call",
    "enclosing_grant",
    "without_tool_call_authority",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class JobTool:
    """One function a MindRoom-assembled toolkit offers an actor, with the evidence its grant is checked against.

    ``function`` is what the toolkit's configured entry offers, which names the call, its authored toolkit, and
    whether it stops the model step; the function the loop calls and a job runs is the call's own, which can differ,
    as the CLI shell window's does. ``toolkit`` is the concrete toolkit built for the actor, and ``authority`` the
    actor's execution scope and file access with the toolkit's construction, as they were when the actor was built.
    A sandboxed child's toolkit must also remain worker-routed.
    """

    function: ToolFunction
    toolkit: Toolkit
    authority: Mapping[str, Any]
    sandboxed: bool = False

    @property
    def toolkit_name(self) -> str:
        """Return the authored toolkit the actor is offered the function from."""
        assert self.function.toolkit is not None, "a job tool is a function of a configured toolkit"
        return self.function.toolkit


@dataclass(frozen=True, slots=True, kw_only=True)
class JobCall:
    """One call of a ``JobTool``: its arguments, the run it belongs to, and whether a team's run saves it."""

    tool: JobTool
    arguments: Mapping[str, Any]
    context: ToolCallContext
    team: bool


@dataclass(frozen=True)
class _BoundCall:
    """The actor, the call its grant belongs to, and whether that call is the one entering the application."""

    owner: ToolExecutionIdentity
    call: JobCall
    entering: bool


_CALL: ContextVar[_BoundCall | None] = ContextVar("tool_job_call", default=None)


@contextmanager
def _bound_call(current: _BoundCall | None) -> Iterator[None]:
    token = _CALL.set(current)
    try:
        yield
    finally:
        _CALL.reset(token)


@contextmanager
def authorized_tool_call(owner: ToolExecutionIdentity, call: JobCall) -> Iterator[None]:
    """Retain the authenticated actor and exact call across hooks, waits, and result consumption."""
    with _bound_call(_BoundCall(owner, call, entering=True)):
        yield


@contextmanager
def enclosing_grant() -> Iterator[None]:
    """Run a call without a grant of its own, such as a function MindRoom adds beside its assembled toolkits, inside owned work.

    It runs under its enclosing call's grant, which is then checked with that call's own arguments; a call with a
    grant of its own is bound by ``authorized_tool_call`` where it is admitted.
    """
    current = _CALL.get()
    if current is None:
        yield
        return
    with _bound_call(replace(current, entering=False)):
        yield


@contextmanager
def without_tool_call_authority() -> Iterator[None]:
    """Do not carry an outer call's grant or consumption identity into a workflow node's scope."""
    with _bound_call(None):
        yield


def current_job_call() -> JobCall | None:
    """Return the exact call whose result a management tool consumes."""
    current = _CALL.get()
    return current.call if current is not None else None


def current_execution_grant() -> tuple[ToolExecutionIdentity, JobCall] | None:
    """Return the actor and exact tool grant for the entering application, not an enclosing call's grant."""
    if (current := _CALL.get()) is not None and current.entering:
        return current.owner, current.call
    return None


def check_current_execution_authority(
    *,
    arguments: Mapping[str, Any] | None = None,
    require_live: bool = False,
) -> None:
    """Revalidate after each checkpoint, requiring an exact live grant for opt-in scratch calls."""
    current = _CALL.get()
    if current is not None and (current.entering or not require_live):
        context = get_tool_runtime_context() or get_detached_requester_context()
        if context is not None and (authorize := get_execution_authorizer(context.runtime_paths)) is not None:
            accepted = arguments if arguments is not None and current.entering else current.call.arguments
            authorize(current.owner, current.call.tool, accepted)
            return
    if require_live:
        msg = "Auxiliary scratch requires a live tool grant."
        raise PermissionError(msg)
    if current is not None and current.call.tool.sandboxed:
        msg = "The sandbox tool grant cannot be revalidated without a live authorizer"
        raise PermissionError(msg)

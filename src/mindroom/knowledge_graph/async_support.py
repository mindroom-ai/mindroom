"""Async support shared by the graph store, its clients, and ingestion."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Coroutine
    from concurrent.futures import Future

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


@dataclass(frozen=True)
class GraphCall:
    """The graph caller's configuration, runtime loop, and optional live scope guard."""

    config: Callable[[], Config]
    paths: RuntimePaths
    loop: asyncio.AbstractEventLoop
    scope_check: Callable[[], None] | None = None

    def check_scope(self) -> None:
        """Recheck the caller's authority, if the call belongs to a scoped provider."""
        if self.scope_check is not None:
            self.scope_check()


SCOPED_GRAPH_CALL: ContextVar[GraphCall] = ContextVar("scoped_graph_call")


class UnusableExtractionError(ValueError):
    """The extraction model answered with output Graphiti cannot use; repeated ones drop the episode."""


def run_on_loop[T](
    loop: asyncio.AbstractEventLoop,
    coroutine: Coroutine[Any, Any, T],
) -> Coroutine[Any, Any, T]:
    """Submit to another loop with the caller's context, or await directly on the same loop."""
    if loop is asyncio.get_running_loop():
        return coroutine
    return _await_other_loop(asyncio.run_coroutine_threadsafe(coroutine, loop))


async def _await_other_loop[T](future: Future[T]) -> T:
    try:
        return await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise
        # The work was cancelled on its own loop, for example by closing the store, not by this caller; a caller
        # such as an agent's tool call must see an ordinary failure rather than its own turn being cancelled.
        msg = "The work was cancelled on the other event loop"
        raise RuntimeError(msg) from None


async def cancel_tasks(tasks: Collection[asyncio.Task[Any]]) -> None:
    """Cancel and join, without interrupting tasks that are already unwinding cancellation."""
    for task in tasks:
        if not task.cancelling():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["SCOPED_GRAPH_CALL", "GraphCall", "UnusableExtractionError", "cancel_tasks", "run_on_loop"]

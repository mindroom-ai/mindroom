"""Async support shared by the graph store, its clients, and ingestion."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


@dataclass(frozen=True)
class GraphCall:
    """The configuration, runtime loop, and optional scope guard for one graph caller."""

    config: Callable[[], Config]
    paths: RuntimePaths
    loop: asyncio.AbstractEventLoop
    check_scope: Callable[[], None] = lambda: None


SCOPED_GRAPH_CALL: ContextVar[GraphCall] = ContextVar("scoped_graph_call")


class UnusableExtractionError(ValueError):
    """The extraction model answered with output Graphiti cannot use; repeated ones drop the episode."""


async def run_on_loop[T](loop: asyncio.AbstractEventLoop, coroutine: Coroutine[Any, Any, T]) -> T:
    """Await ``coroutine`` on ``loop`` with the caller's context variables; cancelling the caller cancels it."""
    if loop is asyncio.get_running_loop():
        return await coroutine
    future = copy_context().run(asyncio.run_coroutine_threadsafe, coroutine, loop)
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


__all__ = ["SCOPED_GRAPH_CALL", "GraphCall", "UnusableExtractionError", "run_on_loop"]

"""Async support shared by the graph store, its clients, and ingestion."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import wait_for_future_until_complete

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Coroutine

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
    # Publish completion only from the owner task, not from cancellation of the cross-loop waiter.
    result: Future[T] = Future()
    task: asyncio.Task[T] | None = None

    def start() -> None:
        nonlocal task
        task = loop.create_task(coroutine)
        task.add_done_callback(partial(_publish_completion, result))

    def cancel_on_owner() -> None:
        if task is not None and not task.cancelling():
            task.cancel()

    def cancel() -> None:
        if not result.done():
            try:
                loop.call_soon_threadsafe(cancel_on_owner)
            except RuntimeError:
                if not result.done():
                    raise

    try:
        loop.call_soon_threadsafe(start)
    except RuntimeError:
        coroutine.close()
        raise
    return wait_for_future_until_complete(asyncio.wrap_future(result), on_cancel=cancel)


def _publish_completion[T](result: Future[T], completed: asyncio.Task[T]) -> None:
    if completed.cancelled():
        # Shutdown on the owning loop is an outage, not cancellation of the requesting turn.
        result.set_exception(RuntimeError("The work was cancelled on the other event loop"))
    elif (error := completed.exception()) is not None:
        result.set_exception(error)
    else:
        result.set_result(completed.result())


async def cancel_tasks(tasks: Collection[asyncio.Task[Any]]) -> None:
    """Cancel and join, without interrupting tasks that are already unwinding cancellation."""
    for task in tasks:
        if not task.cancelling():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["SCOPED_GRAPH_CALL", "GraphCall", "UnusableExtractionError", "cancel_tasks", "run_on_loop"]

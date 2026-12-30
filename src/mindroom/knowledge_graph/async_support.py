"""Async support shared by the graph store, its clients, and ingestion."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine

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


class _GraphBorrow:
    def __init__(self) -> None:
        self.owner = asyncio.current_task()
        self.tasks: set[asyncio.Task[Any]] = set()
        self.sealed = False


_GRAPH_BORROW: ContextVar[_GraphBorrow | None] = ContextVar("graph_borrow", default=None)


def enroll_graph_task() -> None:
    """Keep scoped Graphiti siblings on the lease through retries and follow-up work."""
    if (borrow := _GRAPH_BORROW.get()) is None:
        return
    if borrow.sealed:
        raise asyncio.CancelledError
    task = asyncio.current_task()
    assert task is not None
    if task is not borrow.owner and task not in borrow.tasks:
        borrow.tasks.add(task)
        task.add_done_callback(borrow.tasks.discard)


@asynccontextmanager
async def scoped_graph_borrow(close: Callable[[], Awaitable[None]]) -> AsyncIterator[None]:
    """Join siblings left by Graphiti's gathers before closing the scoped adapter."""
    borrow = _GraphBorrow()
    token = _GRAPH_BORROW.set(borrow)

    async def finish() -> None:
        await cancel_tasks(tuple(borrow.tasks))
        await close()

    try:
        yield
    finally:
        borrow.sealed = True
        _GRAPH_BORROW.reset(token)
        await run_coroutine_until_complete(finish())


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


__all__ = [
    "SCOPED_GRAPH_CALL",
    "GraphCall",
    "UnusableExtractionError",
    "cancel_tasks",
    "enroll_graph_task",
    "run_on_loop",
    "scoped_graph_borrow",
]

"""One FIFO lane per conversation database for storage operations started from async code.

An operation opens its store and runs off the event loop; operations on one database run one at a time, in the
order they reach its lane, so they never wait on each other for the database's write lock. A caller waits for its
lane on the event loop, so operations queued on a busy database hold no default-executor thread.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_coroutine_until_complete

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Executor

    from mindroom.session_storage.store import ConversationStore

_LOCK = threading.Lock()
# A lane lives while an operation holds it; the next operation on an idle database starts a fresh one.
_LANES: weakref.WeakValueDictionary[str, ThreadPoolExecutor] = weakref.WeakValueDictionary()
_PG_EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="conversation-postgres")
_PG_TAILS: dict[tuple[str, str | None], Future[None]] = {}
_STDLIB_TO_THREAD = asyncio.to_thread


class _ContextCall[Result]:
    """Release the copied context and callable before the executor settles its future."""

    __slots__ = ("_args", "_context", "_fn")

    def __init__(self, context: contextvars.Context, fn: Callable[..., Result], args: tuple[object, ...]) -> None:
        self._context: contextvars.Context | None = context
        self._fn: Callable[..., Result] | None = fn
        self._args: tuple[object, ...] | None = args

    def run(self) -> Result:
        """Take the call out of the work item, which the worker may hold past completion."""
        context, fn, args = self._context, self._fn, self._args
        self._context = self._fn = self._args = None
        if context is None or fn is None or args is None:
            msg = "Storage context call already ran"
            raise RuntimeError(msg)
        try:
            return context.run(fn, *args)
        finally:
            # An exception's traceback may retain this frame.
            context = fn = args = None


def _submit_in_context[Result](
    executor: Executor | None,
    fn: Callable[..., Result],
    /,
    *args: object,
) -> asyncio.Future[Result]:
    call = _ContextCall(contextvars.copy_context(), fn, args)
    if executor is None:
        return asyncio.get_running_loop().run_in_executor(None, call.run)
    return asyncio.wrap_future(executor.submit(call.run))


def _lane(store: ConversationStore) -> ThreadPoolExecutor:
    target = str(store.identity_key)
    with _LOCK:
        lane = _LANES.get(target)
        if lane is None:
            lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix="conversation-store")
            _LANES[target] = lane
        return lane


async def _postgres_lane[Result](
    store: ConversationStore,
    operation: Callable[[ConversationStore], Result],
    session_id: str | None,
) -> Result:
    key = str(store.identity_key), session_id
    ticket: Future[None] = Future()
    with _LOCK:
        previous = _PG_TAILS.get(key)
        _PG_TAILS[key] = ticket
    try:
        if previous is not None:
            await asyncio.wrap_future(previous)
        return await _submit_in_context(_PG_EXECUTOR, operation, store)
    finally:
        ticket.set_result(None)
        with _LOCK:
            if _PG_TAILS.get(key) is ticket:
                del _PG_TAILS[key]


async def _run_in_lane[Result](
    open_store: Callable[[], ConversationStore],
    operation: Callable[[ConversationStore], Result],
    *,
    session_id: str | None = None,
) -> Result:
    if asyncio.to_thread is _STDLIB_TO_THREAD:
        store = await _submit_in_context(None, open_store)
    else:
        # Lifecycle fuzz tests replace to_thread to run blocking work inline.
        store = await asyncio.to_thread(open_store)
    if store.is_postgres:
        return await _postgres_lane(store, operation, session_id)
    # This reference keeps the lane alive while the operation waits in it or runs.
    lane = _lane(store)
    return await _submit_in_context(lane, operation, store)


async def run_session_storage_operation[Result](
    open_store: Callable[[], ConversationStore],
    operation: Callable[[ConversationStore], Result],
    *,
    session_id: str | None = None,
) -> Result:
    """Open a store and run one synchronous operation on it in its database's lane.

    Cancelling the caller waits for the operation to finish before the cancellation propagates, so a started
    write always completes.
    """
    return await run_coroutine_until_complete(_run_in_lane(open_store, operation, session_id=session_id))


__all__ = [
    "run_session_storage_operation",
]

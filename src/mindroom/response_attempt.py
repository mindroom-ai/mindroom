"""Run one visible response attempt with cancellation tracking."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.cancellation import (
    classify_cancel_source,
    current_task_is_process_shutdown,
    request_task_cancel,
    task_cancel_source_from_message,
)
from mindroom.final_delivery import Cancelled
from mindroom.logging_config import bound_log_context
from mindroom.matrix.presence import is_user_online
from mindroom.orchestration.runtime import log_cancelled_response
from mindroom.tool_system.events import StreamingLifecycleSuspensionError
from mindroom.tool_system.runtime_context import payload_logging_vetoed

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

    import nio
    import structlog

    from mindroom.message_target import MessageTarget

_FORWARDED_CANCEL_WAIT_SECONDS = 10.0


def _log_attempt_unwind_failure(
    task: asyncio.Task[Any],
    *,
    logger: structlog.stdlib.BoundLogger,
    payload_vetoed: Callable[[], bool],
) -> None:
    """Consume one finished attempt task's outcome, reporting unwind failures.

    Without this, a task that errors while unwinding from the forced cancel
    surfaces only via asyncio's GC-time unretrieved-exception handler.
    """
    error = task.exception() if not task.cancelled() else None
    if error is not None:
        logger.error(
            "Response attempt task failed while unwinding forwarded cancellation",
            task_name=task.get_name(),
            error_type=type(error).__name__,
            error=None if payload_vetoed() else str(error),
        )


async def _wait_for_process_shutdown_child(task: asyncio.Task[Any]) -> None:
    """Keep the awaiting owner alive until its process-tagged child finishes."""
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                request_task_cancel(task, process_shutdown=True)
        except Exception:
            break


async def _forward_cancel_to_attempt_task(
    task: asyncio.Task[Any],
    exc: asyncio.CancelledError,
    *,
    logger: structlog.stdlib.BoundLogger,
    payload_vetoed: Callable[[], bool] = payload_logging_vetoed,
) -> None:
    """Cancel the attempt task when the awaiting chain was cancelled instead, and own it until it exits.

    Sync-restart recovery cancels the dispatch chain, not the attempt task it
    awaits; without forwarding, the generation keeps running as an orphan and
    races the cancelled-note delivery for the same visible message. Waiting
    for its exit, past a warning, keeps a straggler's last progress write
    before the span's ending. A further cancellation of this owner is
    forwarded too and raised once the attempt exited.
    """
    if task.done():
        _log_attempt_unwind_failure(task, logger=logger, payload_vetoed=payload_vetoed)
        return
    request_task_cancel(
        task,
        cancel_source=task_cancel_source_from_message(str(exc.args[0]) if exc.args else None),
        process_shutdown=current_task_is_process_shutdown(),
    )
    cancelled: asyncio.CancelledError | None = None
    warned = False
    while not task.done():
        if current_task_is_process_shutdown():
            # A process stop can upgrade a generic cancellation already in flight.
            # Retag and retain the same child under the process-shutdown wait.
            request_task_cancel(task, process_shutdown=True)
            await _wait_for_process_shutdown_child(task)
            _log_attempt_unwind_failure(task, logger=logger, payload_vetoed=payload_vetoed)
            return
        try:
            await asyncio.wait({task}, timeout=None if warned else _FORWARDED_CANCEL_WAIT_SECONDS)
        except asyncio.CancelledError as error:
            cancelled = error
            request_task_cancel(task, process_shutdown=current_task_is_process_shutdown())
            continue
        if not task.done():
            warned = True
            logger.warning(
                "Response attempt task did not finish after forwarded cancellation; waiting for it to exit",
                task_name=task.get_name(),
            )
    _log_attempt_unwind_failure(task, logger=logger, payload_vetoed=payload_vetoed)
    if cancelled is not None:
        raise cancelled


async def run_cancellable_span_work[T](
    *,
    register: Callable[[asyncio.Task[Any]], None],
    coroutine: Coroutine[Any, Any, T],
    logger: structlog.stdlib.BoundLogger,
    payload_vetoed: Callable[[], bool] = payload_logging_vetoed,
) -> T | Cancelled:
    """Run one span-owned coroutine in a registered task; return its result or span cancellation.

    Cancelling the registered child task via ``SpanRegistry`` returns ``Cancelled(...)`` with its
    original cancel source preserved. Cancelling the awaiting outer task (such as sync restart or
    process shutdown) forwards cancellation to the child, waits for it to unwind, and re-raises.
    """
    task: asyncio.Task[T] = asyncio.create_task(coroutine)
    register(task)
    try:
        await asyncio.wait({task})
    except asyncio.CancelledError as caught_cancellation:
        await _forward_cancel_to_attempt_task(task, caught_cancellation, logger=logger, payload_vetoed=payload_vetoed)
        raise
    try:
        return task.result()
    except asyncio.CancelledError as child_cancellation:
        if current_task_is_process_shutdown():
            raise
        return Cancelled(classify_cancel_source(child_cancellation))


async def add_stop_button_if_wanted(
    *,
    client: nio.AsyncClient,
    logger: structlog.stdlib.BoundLogger,
    show_stop_button: bool,
    user_id: str | None,
    message_id: str,
    add_stop_button: Callable[[str], Awaitable[None]],
) -> None:
    """Show the Stop button on ``message_id`` when configured and the requester is online."""
    if not show_stop_button:
        return
    if user_id is not None:
        user_is_online = await is_user_online(client, user_id)
        logger.info(
            "Stop button decision",
            message_id=message_id,
            user_online=user_is_online,
            show_button=user_is_online,
        )
        if not user_is_online:
            return
    logger.info("Adding stop button", message_id=message_id)
    await add_stop_button(message_id)


@dataclass(frozen=True)
class ResponseAttemptDeps:
    """Collaborators needed to run a visible response attempt."""

    client: nio.AsyncClient
    logger: structlog.stdlib.BoundLogger
    show_stop_button: Callable[[], bool]
    payload_vetoed: Callable[[], bool] = payload_logging_vetoed


@dataclass(frozen=True)
class SpanAttempt:
    """A reply span owns the attempt: the span registry cancels it and the reply records its Stop button."""

    # Told the attempt task as soon as it exists, so a Stop on the span cancels exactly it.
    register: Callable[[asyncio.Task[Any]], None]
    # Shows the Stop button on the reply's event, best effort.
    add_stop_button: Callable[[str], Awaitable[None]]
    # Returns the reply's event once the reply shows one in the room.
    reply_event: Callable[[], Coroutine[Any, Any, str | None]]


@dataclass(frozen=True)
class ResponseAttemptRequest[T]:
    """Inputs for one cancellable response attempt, whose coroutine returns what it delivered."""

    target: MessageTarget
    response_function: Callable[[str | None], Coroutine[Any, Any, T]]
    # The reply span this attempt executes.
    span: SpanAttempt
    existing_event_id: str | None = None
    user_id: str | None = None


@dataclass(frozen=True)
class ResponseAttemptRunner:
    """Own the attempt task of one reply span: its registration, Stop button, and cleanup.

    Sending the turn's placeholder is deliberately not part of this: the
    durable ``INITIAL`` outbox row is the only thing allowed to put one in the
    room. A second sender here would send under a transaction ID nothing owns,
    so a placeholder the homeserver accepted without confirming would sit
    beside the one recovery replays -- two "Thinking..." messages for one turn,
    only one of which the answer ever edits.
    """

    deps: ResponseAttemptDeps

    async def run[T](self, request: ResponseAttemptRequest[T]) -> T | Cancelled:
        """Run one response coroutine as its reply span's attempt; return its result, or how a cancellation ended it.

        A process shutdown's cancellation raises instead: the successor runtime replays the turn.
        """
        logger, payload_vetoed = self.deps.logger, self.deps.payload_vetoed
        with bound_log_context(**request.target.log_context):
            message_id = request.existing_event_id
            task: asyncio.Task[T] = asyncio.create_task(request.response_function(message_id))
            request.span.register(task)
            # Whether the attempt had ended before it was awaited, so awaiting it raised the attempt's own outcome.
            ended_before_awaited = False
            try:
                button_event_id = await self._reply_event_while_running(request, task)
                if button_event_id is not None:
                    await add_stop_button_if_wanted(
                        client=self.deps.client,
                        logger=self.deps.logger,
                        show_stop_button=self.deps.show_stop_button(),
                        user_id=request.user_id,
                        message_id=button_event_id,
                        add_stop_button=request.span.add_stop_button,
                    )

                ended_before_awaited = task.done()
                return await asyncio.shield(task)
            except asyncio.CancelledError as caught_cancellation:
                cancellation = caught_cancellation
                # Only the first read of a cancelled task's outcome keeps its provenance, so read it here only when
                # awaiting the attempt did not already raise it.
                if task.done() and task.cancelled() and not ended_before_awaited:
                    try:
                        task.result()
                    except asyncio.CancelledError as child_cancellation:
                        cancellation = child_cancellation
                await _forward_cancel_to_attempt_task(task, cancellation, logger=logger, payload_vetoed=payload_vetoed)
                log_cancelled_response(
                    self.deps.logger,
                    exc=cancellation,
                    message_id=message_id or task.get_name(),
                    restart_message="Response interrupted by sync restart",
                    user_stop_message="Response cancelled by user",
                    interrupted_message="Response interrupted — traceback for diagnosis",
                )
                if current_task_is_process_shutdown():
                    raise
                if task.done() and not task.cancelled() and task.exception() is None:
                    # The attempt delivered before this owner's cancellation landed: its delivery ends the turn.
                    return task.result()
                return Cancelled(classify_cancel_source(cancellation))
            except StreamingLifecycleSuspensionError:
                raise
            except Exception as error:
                fields = (
                    {"error_type": type(error).__name__, "exc_info": False}
                    if payload_vetoed()
                    else {"error": str(error)}
                )
                logger.exception("Error during response generation", **fields)
                # What failed around the attempt, such as recording its Stop button, must not leave the attempt
                # running after its span ends, where a Stop no longer reaches it.
                if not task.done():
                    await _forward_cancel_to_attempt_task(
                        task,
                        asyncio.CancelledError(),
                        logger=logger,
                        payload_vetoed=payload_vetoed,
                    )
                raise

    async def _reply_event_while_running(
        self,
        request: ResponseAttemptRequest,
        task: asyncio.Task[Any],
    ) -> str | None:
        """Return the reply's event once it shows one while the attempt runs, which the Stop button goes on.

        That is the placeholder or earlier answer the attempt adopted, or else
        the first event the attempt sends itself: a reply without a placeholder,
        such as an adaptive participation reply, shows nothing until its stream
        sends something. An attempt that ends first leaves nothing to stop.
        """
        shown = asyncio.create_task(request.span.reply_event())
        try:
            await asyncio.wait((task, shown), return_when=asyncio.FIRST_COMPLETED)
        finally:
            shown.cancel()
        return None if task.done() else shown.result()


__all__ = [
    "ResponseAttemptDeps",
    "ResponseAttemptRequest",
    "ResponseAttemptRunner",
    "SpanAttempt",
    "add_stop_button_if_wanted",
    "run_cancellable_span_work",
]

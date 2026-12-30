"""Own detached inbox responses until they finish, or until a shutdown drain has seen them end."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mindroom.authorization import ReplyMembershipPendingError
from mindroom.bot_runtime_view import RunPhase
from mindroom.cancellation import request_task_cancel
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_shutdown_diagnostics import (
    ResponseShutdownPhase,
    ResponseShutdownPhaseTrace,
    context_with_response_shutdown_trace,
)
from mindroom.runtime_shutdown import GENERIC_SHUTDOWN, ORDERLY_SHUTDOWN, ResponseShutdownTimeoutError
from mindroom.turn_record import RevisionSnapshotChangedError

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import structlog

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.reply_scope import ReplyRuntime
    from mindroom.runtime_shutdown import RuntimeShutdownIntent
    from mindroom.turn_store import TurnClaim

__all__ = ["InboxResponses"]

_PROCESS_SHUTDOWN_CANCEL_RETRY_SECONDS = 0.01


async def _cancel_pending_responses(
    pending: set[asyncio.Task[None]],
    *,
    timeout_seconds: float,
    shutdown_intent: RuntimeShutdownIntent,
) -> set[asyncio.Task[None]]:
    """Cancel pending responses without extending the caller's cleanup window."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, timeout_seconds)
    while pending:
        for task in pending:
            request_task_cancel(
                task,
                cancel_source=shutdown_intent.cancel_source,
                process_shutdown=shutdown_intent.hands_off_unfinished_work,
            )
        remaining_seconds = max(0.0, deadline - loop.time())
        window_expired = remaining_seconds == 0.0
        wait_seconds = remaining_seconds
        if shutdown_intent.stop_reason == "shutdown":
            wait_seconds = min(wait_seconds, _PROCESS_SHUTDOWN_CANCEL_RETRY_SECONDS)
        _done, pending = await asyncio.wait(pending, timeout=wait_seconds)
        if window_expired or shutdown_intent.stop_reason != "shutdown":
            break
    return pending


@dataclass
class _InboxResponseOwnership:
    """Own a response through terminal cleanup."""

    shutdown_phase_trace: ResponseShutdownPhaseTrace
    source_event_ids: frozenset[str]
    room_id: str
    # Released when the task ends, before its sources go back to the journal.
    claim: TurnClaim | None = None
    # Set once a shutdown cancels the task, which stays owned until a drain has seen it end.
    drain_intent: RuntimeShutdownIntent | None = None


@dataclass
class InboxResponses:
    """Own one entity's detached inbox responses through terminal cleanup."""

    logger: structlog.stdlib.BoundLogger
    # This bot instance's owner of durable reply records.
    replies: ReplyRuntime
    retry_approval_sources: Callable[[str, tuple[str, ...]], None]
    # Whose run phase decides whether orderly process shutdown closed task ownership.
    runtime: BotRuntimeView
    _inbox_response_tasks: dict[asyncio.Task[None], _InboxResponseOwnership] = field(default_factory=dict, init=False)

    def track_inbox_response(
        self,
        response: Coroutine[Any, Any, None],
        *,
        name: str,
        room_id: str,
        claim: TurnClaim | None = None,
        source_event_ids: tuple[str, ...] = (),
    ) -> asyncio.Task[None]:
        """Own one detached inbox response, and the turn claim handed to it, until it completes or a drain settles it.

        Its sources go back to the journal when it finishes, unless a deferred
        claim of them waits for what blocks it, which retries them then.
        """
        if self.runtime.phase is RunPhase.SHUTTING_DOWN:
            response.close()
            if claim is not None:
                claim.release()
            raise ResponseAdmissionRefusedError
        shutdown_phase_trace = ResponseShutdownPhaseTrace()
        task = asyncio.create_task(
            response,
            name=name,
            context=context_with_response_shutdown_trace(shutdown_phase_trace),
        )
        self._inbox_response_tasks[task] = _InboxResponseOwnership(
            shutdown_phase_trace=shutdown_phase_trace,
            source_event_ids=frozenset(source_event_ids),
            room_id=room_id,
            claim=claim,
        )
        # A done callback rather than the coroutine's own cleanup, so a task cancelled before its first step still
        # releases its claim.
        task.add_done_callback(self._finish_inbox_response_task)
        return task

    def has_live_inbox_response(self, source_event_id: str) -> bool:
        """Return whether a managed response task still owns one journal source."""
        return any(
            (not task.done() or ownership.drain_intent is None) and source_event_id in ownership.source_event_ids
            for task, ownership in self._inbox_response_tasks.items()
        )

    @property
    def pending_inbox_response_count(self) -> int:
        """Return an event-loop-local snapshot of the unsettled responses this inbox owns."""
        return len(self._inbox_response_tasks)

    @property
    def pending_response_phase_counts(self) -> dict[str, int]:
        """Count the unsettled responses this inbox owns in each phase."""
        counts: dict[str, int] = {}
        for task, ownership in self._inbox_response_tasks.items():
            phase = ownership.shutdown_phase_trace.phase
            if task.done() and ownership.drain_intent is not None:
                phase = ResponseShutdownPhase.ENDED.value
            counts[phase] = counts.get(phase, 0) + 1
        return dict(sorted(counts.items()))

    def _finish_inbox_response_task(self, task: asyncio.Task[None]) -> None:
        ownership = self._inbox_response_tasks.get(task)
        if ownership is not None and ownership.drain_intent is None:
            self._inbox_response_tasks.pop(task)
        if ownership is not None and ownership.claim is not None:
            ownership.claim.release()
        if (
            ownership is not None
            and ownership.source_event_ids
            # A deferred claim is retried by what blocks it once that resolves, not here at once in a loop.
            and not self.replies.waits_to_claim(ownership.source_event_ids)
        ):
            self.retry_approval_sources(ownership.room_id, tuple(ownership.source_event_ids))
        if task.cancelled():
            return
        error = task.exception()
        if isinstance(error, ResponseAdmissionRefusedError):
            # The Matrix callback awaiting this pre-lock task surfaces the
            # refusal into sync-checkpoint failure accounting.
            return
        if isinstance(error, (ReplyMembershipPendingError, RevisionSnapshotChangedError)):
            self.logger.info(
                "inbox_response_task_retrying",
                task_name=task.get_name(),
                exception_type=error.__class__.__name__,
                error=str(error),
            )
            return
        if error is not None:
            self.logger.error(
                "inbox_response_task_failed",
                task_name=task.get_name(),
                exception_type=error.__class__.__name__,
                error=str(error),
            )

    def begin_process_shutdown(self) -> None:
        """Signal owned responses before other orderly-shutdown drains spend the budget."""
        for task, ownership in tuple(self._inbox_response_tasks.items()):
            if ownership.drain_intent == ORDERLY_SHUTDOWN:
                continue
            if task.done() and ownership.drain_intent is None:
                # Its cleanup callback, already queued, releases a response that ended by itself.
                continue
            ownership.drain_intent = ORDERLY_SHUTDOWN
            if not task.done():
                request_task_cancel(task, process_shutdown=True)

    async def finish_process_shutdown(
        self,
        *,
        timeout_seconds: float,
    ) -> None:
        """Finish retained response ownership inside an explicit final budget."""
        await self.drain_inbox_responses(
            cancel_after_seconds=max(0.0, timeout_seconds) / 2,
            shutdown_intent=ORDERLY_SHUTDOWN,
        )

    async def drain_inbox_responses(
        self,
        *,
        cancel_after_seconds: float | None = None,
        shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN,
    ) -> bool:
        """Settle detached inbox responses: graceful drains await, bounded grace cancels.

        Generic bounded cancellation returns False because the interrupted work
        has no durable restart contract. Orderly process cancellation returns
        True once every task is terminal, because the next process replays the
        sources they leave pending. The grace period uses two
        ``cancel_after_seconds`` windows: one waiting for completion and one
        letting cancelled tasks run cleanup. Orderly process shutdown repeats
        its cancellation signal inside the same second window so finite
        cancellation-resistant cleanup cannot strand ownership. A task that
        remains live after that cleanup window fails the shutdown boundary;
        callers must not release resources it can still use.
        """
        ownerships = self._inbox_response_tasks.copy()
        if not ownerships:
            return True
        loop = asyncio.get_running_loop()
        deadline = None if cancel_after_seconds is None else loop.time() + 2 * max(0.0, cancel_after_seconds)
        if cancel_after_seconds is None:
            await asyncio.gather(*ownerships, return_exceptions=True)
            pending: set[asyncio.Task[None]] = set()
        else:
            _done, pending = await asyncio.wait(ownerships, timeout=max(0.0, cancel_after_seconds))
        cancelled = bool(pending)
        for task in pending:
            # Retain the same record before cancellation can run its done callback.
            if ownerships[task].drain_intent is None:
                ownerships[task].drain_intent = GENERIC_SHUTDOWN
        if pending:
            assert deadline is not None
            pending = await _cancel_pending_responses(
                pending,
                timeout_seconds=max(0.0, deadline - loop.time()),
                shutdown_intent=shutdown_intent,
            )
        if pending:
            msg = f"{len(pending)} response tasks did not stop within bounded cleanup"
            raise ResponseShutdownTimeoutError(msg)
        # Both gather and a timed wait can observe done tasks before their cleanup callbacks run.
        await asyncio.sleep(0)
        for task, ownership in ownerships.items():
            if ownership.drain_intent is not None:
                self._inbox_response_tasks.pop(task, None)
        process_shutdown = any(ownership.drain_intent == ORDERLY_SHUTDOWN for ownership in ownerships.values())
        return process_shutdown or not cancelled

    async def wait_for_source_owned_inbox_responses(self) -> None:
        """Wait for detached responses that still own durable journal sources."""
        tasks = [task for task, ownership in self._inbox_response_tasks.items() if ownership.source_event_ids]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            # A terminal task can still have its claim release and source retry queued.
            await asyncio.sleep(0)

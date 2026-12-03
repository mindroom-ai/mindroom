"""Manager-owned startup recovery and unavailable approval-owner settlement."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from mindroom.approval.continuation_rules import (
    DiscardUnavailable,
    OwnerUnavailable,
    continuation_facts,
    next_step,
)
from mindroom.approval.failure import prepare_approval_failure, read_final
from mindroom.cancellation import current_task_is_process_shutdown
from mindroom.event_journal import ApprovalFailure
from mindroom.logging_config import get_logger
from mindroom.reply_lifecycle import ApprovalFailureKind
from mindroom.scheduling.run_telemetry import record_schedule_outcome

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from mindroom.approval.manager import ApprovalManager
    from mindroom.event_journal import ApprovalContinuation, EventJournalStore

logger = get_logger(__name__)
_STARTUP_CLEANUP_INITIAL_RETRY_SECONDS = 1.0
_STARTUP_CLEANUP_MAX_RETRY_SECONDS = 30.0
_STARTUP_CLEANUP_ATTEMPTS_BEFORE_ESCALATION = 10
_UNAVAILABLE_OWNER_SCAN_LIMIT = 100
_UPGRADE_REASON = "MindRoom was upgraded while this approval was pending. Ask again."


@dataclass
class ApprovalRecovery:
    """Retain startup gates across transport binding; the manager owns task shutdown."""

    deliver_unavailable_notice: Callable[[ApprovalContinuation, str], Awaitable[bool]]
    journal_provider: Callable[[], EventJournalStore] | None = None
    entity_configured: Callable[[str], bool] | None = None
    entity_permanently_unavailable: Callable[[str], bool] | None = None
    # Whether the config starts no owner account, the sender of every card from before cards recorded their sender.
    owner_absent: Callable[[], bool] | None = None
    recover_unavailable_final: Callable[[str, ApprovalContinuation], Awaitable[bool]] | None = None
    cancel_delegations: Callable[[ApprovalContinuation, str], Awaitable[None]] | None = None
    manager: ApprovalManager | None = None
    _startup_runtime_support_ready_for_cleanup: bool = field(default=False, init=False, repr=False)
    _startup_cleanup_done: bool = field(default=False, init=False, repr=False)
    _startup_cleanup_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _startup_cleanup_retry: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _startup_cleanup_retry_delay: float = field(
        default=_STARTUP_CLEANUP_INITIAL_RETRY_SECONDS,
        init=False,
        repr=False,
    )
    _startup_cleanup_attempts: int = field(default=0, init=False, repr=False)

    def bind(self, manager: ApprovalManager) -> None:
        """Attach the runtime owner without losing readiness observed during bootstrap."""
        self.manager = manager
        if self._startup_runtime_support_ready_for_cleanup and not self._startup_cleanup_done:
            self._schedule_startup_cleanup_retry()

    def _unavailable_entity_reason(self, entity_name: str) -> str | None:
        if self.entity_permanently_unavailable is not None and self.entity_permanently_unavailable(entity_name):
            return f"Requesting agent '{entity_name}' could not start and is unavailable."
        if self.entity_configured is None or self.entity_configured(entity_name):
            return None
        return _removed_entity_reason(entity_name)

    async def reconcile_unavailable_entities(self, entity_names: Iterable[str]) -> None:
        """Fail closed continuations whose owner cannot ever run them."""
        names = set(entity_names)
        if names and await self._reconcile_unavailable_owner_pages(names, self._unavailable_entity_reason):
            self._retry_unsettled_owners()

    async def reconcile_removed_entities(self, entity_names: set[str]) -> set[str]:
        """Settle the continuations of entities being removed, before the config that removes them is published.

        Returns the entities whose settlement is still unresolved. No retry is
        scheduled here: a retry would judge them by the config still in force,
        which lists them, so the caller settles them again once the removal is
        published.
        """
        return await self._reconcile_unavailable_owner_pages(entity_names, _removed_entity_reason)

    def _retry_unsettled_owners(self) -> None:
        self._startup_cleanup_done = False
        self._schedule_startup_cleanup_retry()

    async def _reconcile_unavailable_owner_pages(
        self,
        entity_names: set[str] | None,
        reason_for: Callable[[str], str | None],
    ) -> set[str]:
        """Settle unavailable owners across one complete cursor scan; return the owners left unsettled."""
        journal = None if self.journal_provider is None else self.journal_provider()
        if journal is None:
            return set()
        unsettled: set[str] = set()
        cursor: str | None = None
        while True:
            owners = await journal.approval_continuations(limit=_UNAVAILABLE_OWNER_SCAN_LIMIT, after=cursor)
            if not owners:
                break
            cursor = owners[-1][1].approval_id
            for principal_id, continuation in owners:
                if entity_names is not None and continuation.entity_name not in entity_names:
                    continue
                reason = reason_for(continuation.entity_name)
                if reason is not None and not await self._discard_unavailable(principal_id, continuation, reason):
                    unsettled.add(continuation.entity_name)
            if len(owners) < _UNAVAILABLE_OWNER_SCAN_LIMIT:
                break
        return unsettled

    async def _discard_unavailable(
        self,
        principal_id: str,
        continuation: ApprovalContinuation,
        reason: str,
    ) -> bool:
        """Expire visible cards, then atomically release the removed owner's sources."""
        assert self.journal_provider is not None
        store = self.journal_provider().principal(principal_id)
        current = await store.approvals.approval_continuation(continuation.approval_id)
        if current is None:
            return True
        final, final_span_outcome = await read_final(store, current)
        facts = continuation_facts(current, runtime_generation=None, final=final, final_span_outcome=final_span_outcome)
        if not isinstance(next_step(facts, OwnerUnavailable()), DiscardUnavailable):
            # Its final answer is the entity's to recover, under the entity's own principal.
            return self.recover_unavailable_final is not None and await self.recover_unavailable_final(
                principal_id,
                current,
            )
        manager = self.manager
        # The bot of an owner the config no longer lists had its chance to edit its cards before it stopped; one that
        # can never start has no bot to edit them.
        removed = (self.entity_configured is not None and not self.entity_configured(current.entity_name)) or (
            self.entity_permanently_unavailable is not None and self.entity_permanently_unavailable(current.entity_name)
        )
        current = await prepare_approval_failure(
            current,
            ApprovalFailure(ApprovalFailureKind.ERROR, reason),
            request_failure=partial(
                store.approvals.request_approval_failure,
                current.approval_id,
                expected_state=current.state,
                expected_generation=current.generation,
                expected_runtime_generation=current.runtime_generation,
            ),
            expire_cards=None if manager is None else partial(manager.expire_continuation_cards, unedited=removed),
        )
        if current is None:
            return False
        if self.cancel_delegations is not None:
            await self.cancel_delegations(current, reason)
        if not await self.deliver_unavailable_notice(current, reason):
            return False
        # No bot of the gone entity is there to run what the discard's commit left for afterwards; the conversation
        # its approval held learns of the end from the approval signals.
        effects = await store.approvals.discard_unavailable_approval_continuation(current.approval_id)
        if effects is None:
            return False
        if manager is not None and current.scheduled_task_id is not None and not current_task_is_process_shutdown():
            await asyncio.to_thread(
                record_schedule_outcome,
                manager.runtime_paths,
                current.room_id,
                current.scheduled_task_id,
                outcome="failed",
                error=reason,
                source_event_id=current.scheduled_source_event_id or current.source_event_ids[0],
            )
        return True

    async def _end_cards_without_sender(self) -> None:
        """Expire every pending card the router sent before cards recorded their sender.

        Each paused turn resumes as after a timeout; a later call finds only a card whose edit waits for a router bot.
        A router the config no longer starts never edits its card, which then retires unedited, keeping its pending look.
        """
        # LEGACY_COMPAT: Approval cards the router sent, stored without a sender; see legacy_approval_records.py.
        assert self.manager is not None
        absent = self.owner_absent is not None and self.owner_absent()
        await self.manager.expire_cards(lambda card: card.sender_principal_id is None, _UPGRADE_REASON, absent)

    def reset_startup_cleanup_gate(self) -> None:
        """Reset one-shot startup approval cleanup state."""
        self._startup_runtime_support_ready_for_cleanup = False
        self._startup_cleanup_done = False
        self._startup_cleanup_retry_delay = _STARTUP_CLEANUP_INITIAL_RETRY_SECONDS
        self._startup_cleanup_attempts = 0
        retry = self._startup_cleanup_retry
        self._startup_cleanup_retry = None
        if retry is not None:
            retry.cancel()

    async def close(self) -> None:
        """Stop retry work before the approval manager releases its runtime."""
        retry = self._startup_cleanup_retry
        self._startup_cleanup_retry = None
        if retry is not None and not retry.done():
            retry.cancel()
            await asyncio.gather(retry, return_exceptions=True)

    async def mark_startup_runtime_support_ready(self) -> None:
        """Record that startup cleanup may use runtime services."""
        self._startup_runtime_support_ready_for_cleanup = True
        await self._run_startup_cleanup_if_ready()

    async def _run_startup_cleanup_if_ready(self) -> None:
        """Retry approval-card recovery and unavailable-owner cleanup until both finish."""
        if self.manager is None or self._startup_cleanup_done or not self._startup_runtime_support_ready_for_cleanup:
            return
        async with self._startup_cleanup_lock:
            if self._startup_cleanup_done:
                return
            self._startup_cleanup_attempts += 1
            cards_recovered = await self._recover_approval_cards_on_startup()
            owners_settled = False
            try:
                owners_settled = not await self._reconcile_unavailable_owner_pages(
                    None,
                    self._unavailable_entity_reason,
                )
            except Exception:
                logger.warning(
                    "tool_approval_unavailable_owner_cleanup_failed",
                    attempt=self._startup_cleanup_attempts,
                    exc_info=True,
                )
            if not cards_recovered or not owners_settled:
                self._schedule_startup_cleanup_retry()
                return
            self._startup_cleanup_done = True
            self._retire_startup_cleanup_retry()

    async def _recover_approval_cards_on_startup(self) -> bool:
        """Recover current approval-card transport obligations."""
        try:
            manager = self.manager
            if manager is None:
                return False
            await self._end_cards_without_sender()
            sweep = await manager.recover_cards_on_startup()
            manager.ensure_deadline_sweep()
        except Exception as exc:
            logger.warning(
                "tool_approval_startup_recovery_failed",
                error=str(exc),
                attempt=self._startup_cleanup_attempts,
                exc_info=True,
            )
            return False
        logger.info(
            "approval_startup_recovery_finished",
            attempt=self._startup_cleanup_attempts,
            scanned=sweep.scanned,
            retired=sweep.discarded,
            owed_count=sweep.failed,
        )
        if not sweep.complete:
            incomplete = (
                logger.error
                if self._startup_cleanup_attempts >= _STARTUP_CLEANUP_ATTEMPTS_BEFORE_ESCALATION
                else logger.warning
            )
            incomplete(
                "tool_approval_startup_recovery_incomplete",
                owed_count=sweep.failed,
                attempt=self._startup_cleanup_attempts,
            )
        return sweep.complete

    def _schedule_startup_cleanup_retry(self) -> None:
        """Arrange a later cleanup pass after a transient failure."""
        pending = self._startup_cleanup_retry
        if pending is not None and not pending.done() and pending is not asyncio.current_task():
            return
        self._startup_cleanup_retry = asyncio.create_task(
            self._run_startup_cleanup_after_delay(),
            name="approval_startup_cleanup_retry",
        )

    def _retire_startup_cleanup_retry(self) -> None:
        retry = self._startup_cleanup_retry
        self._startup_cleanup_retry = None
        if retry is not None and not retry.done() and retry is not asyncio.current_task():
            retry.cancel()

    async def _run_startup_cleanup_after_delay(self) -> None:
        delay = self._startup_cleanup_retry_delay
        self._startup_cleanup_retry_delay = min(delay * 2, _STARTUP_CLEANUP_MAX_RETRY_SECONDS)
        await asyncio.sleep(delay)
        await self._run_startup_cleanup_if_ready()


def _removed_entity_reason(entity_name: str) -> str:
    return f"Requesting agent '{entity_name}' is no longer available."

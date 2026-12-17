"""ReactiveTriggerService runtime: live tag observer, room message poller, and async delivery drainer."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal
from weakref import WeakValueDictionary

import nio
from pydantic import ValidationError

from mindroom.agent_activity.recorder import ActivityContext, record_activity
from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_agent_reply_in_room
from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete, run_coroutine_until_complete
from mindroom.event_journal.models import ConversationCursor
from mindroom.event_sources import EventSourceDeliveryReceipts, EventSourceReceiptReadError, EventSourceRegistry
from mindroom.hooks.execution import judgment_observation
from mindroom.logging_config import get_logger
from mindroom.matrix.agent_authored import carries_agent_authored_marker
from mindroom.matrix.conversation_reads import projected_visible_messages
from mindroom.matrix.room_reconciliation import RoomStateSnapshot, read_room_state
from mindroom.matrix.transport_progress import is_unfinished_reply
from mindroom.matrix_content_keys import is_quiet_progress
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.reactive_triggers.dispatch import (
    DispatchResult,
    RoomOwnerAccess,
    check_reactive_source_access,
    check_reactive_target_access,
    check_room_source_owner_authorization,
    dispatch_reactive_trigger,
    dispatch_reactive_trigger_health_notice,
    reactive_trigger_transaction_id,
)
from mindroom.reactive_triggers.github_pr import GitHubPRPoller
from mindroom.reactive_triggers.matching import (
    is_human_room_trigger_actor,
    is_reactive_trigger_event_content,
    matches_room_message,
    observed_room_message_denials,
)
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    FiringRecord,
    ReactiveTriggerRecord,
    RoomCursor,
    RoomMessageSourceSpec,
    ScriptCheckSourceSpec,
    ThreadTagSourceSpec,
    TriggerEvent,
)
from mindroom.reactive_triggers.notices import EventSourceNoticeLock, EventSourceNotices
from mindroom.reactive_triggers.script_check_poller import ScriptCheckPoller, ScriptCheckTickRunner
from mindroom.reactive_triggers.store import FIRING_RETENTION_SECONDS, ReactiveTriggerStore, ReactiveTriggerStoreError
from mindroom.reactive_triggers.triage import evaluate_triage
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_historical_managed_entity_id,
    is_human_requester_id,
    is_managed_entity_id,
    is_persisted_managed_entity_id,
    managed_entity_user_ids,
)
from mindroom.thread_tags import (
    RESOLVED_THREAD_TAG,
    THREAD_TAG_ORIGINAL_TS,
    THREAD_TAGS_EVENT_TYPE,
    is_valid_thread_tag_original_ts,
    parse_thread_tag_record,
    parse_thread_tag_state_key,
)
from mindroom.turn_restrictions import (
    ALL_CAPABILITIES,
    AUTOMATION_WRITE_CAPABILITY,
    UNRESTRICTED,
    extract_derived_turn_restrictions,
)

if TYPE_CHECKING:
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.context import HookBindings
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.reactive_triggers.models import TriggerHealthNoticeRecord
    from mindroom.reactive_triggers.store import EventSourceNoticeKey, RetryResult

__all__ = ["ReactiveTriggerService"]

logger = get_logger(__name__)

_POLL_INTERVAL_SECONDS = 5.0
_GITHUB_PR_POLL_INTERVAL_SECONDS = 15.0
_SCRIPT_CHECK_POLL_INTERVAL_SECONDS = 15.0
_PRUNE_INTERVAL_SECONDS = 3600.0
_RESTORE_RETRY_DELAY_SECONDS = 30.0
_READ_TIMEOUT_SECONDS = 60.0
_UNFINISHED_WAIT_SECONDS = 300.0
_REFETCH_WAIT_SECONDS = 600.0
_ROOM_MEMBER_CACHE_TTL_SECONDS = 30.0
_MAX_MESSAGES_PER_POLL = 50
_MAX_FIRINGS_PER_DRAIN = 50
_MAX_OBSERVED_STATE_EVENTS = 2048
_STORE_PERSIST_ERRORS = (ReactiveTriggerStoreError, sqlite3.Error)

_MessageDecision = Literal["allow", "skip", "hold"]


def _signal_wake_event(event: asyncio.Event, running_loop: asyncio.AbstractEventLoop | None) -> None:
    if running_loop is not None and not running_loop.is_closed():
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is running_loop:
            event.set()
        else:
            running_loop.call_soon_threadsafe(event.set)
        return
    event.set()


def _enqueue_matched_rules(
    store: ReactiveTriggerStore,
    rules: Sequence[ReactiveTriggerRecord],
    *,
    dedupe_key: str,
    event: TriggerEvent,
) -> int:
    return sum(
        1 for rule in rules if store.enqueue_firing(rule.trigger_id, dedupe_key, event, expected_rule_uid=rule.rule_uid)
    )


def _is_rule_expired(rule: ReactiveTriggerRecord, now: float) -> bool:
    """Return whether a rule has an expires_at timestamp at or before now."""
    return rule.expires_at is not None and now >= rule.expires_at


def _joined_members_from_snapshot(room_state: RoomStateSnapshot) -> frozenset[str]:
    """Extract currently joined Matrix user IDs from an authoritative room state snapshot."""
    room_state.require_fetched("m.room.member")
    return frozenset(
        state_key
        for (event_type, state_key), content in room_state.events.items()
        if event_type == "m.room.member" and content.get("membership") == "join"
    )


def _joined_members_from_raw_events(events: Sequence[object]) -> frozenset[str]:
    """Extract currently joined Matrix user IDs from raw RoomGetStateResponse state events."""
    joined: set[str] = set()
    for raw_event in events:
        if not isinstance(raw_event, Mapping):
            continue
        if raw_event.get("type") != "m.room.member":
            continue
        state_key = raw_event.get("state_key")
        content = raw_event.get("content")
        if isinstance(state_key, str) and isinstance(content, Mapping) and content.get("membership") == "join":
            joined.add(state_key)
    return frozenset(joined)


def _owner_joined_in_members(
    joined_members: frozenset[str],
    owner_user_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether the rule owner (or an equivalent human alias) is in the joined member set."""
    return any(user_id in joined_members for user_id in equivalent_requester_ids(owner_user_id, config, runtime_paths))


@dataclass(frozen=True, slots=True)
class _ThreadTagObservation:
    thread_root_id: str
    tag: str
    tag_present: bool = False
    state_event_id: str | None = None
    actor: str | None = None
    claims_no_tools: bool = False
    claims_import: bool = False


def _extract_thread_tag_observation(source: Mapping[str, object]) -> _ThreadTagObservation | None:
    """Parse a raw Matrix thread tag state event; restriction claims still need sender authentication."""
    if source.get("type") != THREAD_TAGS_EVENT_TYPE:
        return None
    parsed = parse_thread_tag_state_key(source.get("state_key"))
    if parsed is None:
        return None
    thread_root_id, tag = parsed
    content = source.get("content")
    tag_present = parse_thread_tag_record(tag, content) is not None
    raw_event_id = source.get("event_id")
    state_event_id = raw_event_id if isinstance(raw_event_id, str) and raw_event_id else None
    raw_sender = source.get("sender")
    actor = raw_sender if isinstance(raw_sender, str) and raw_sender else None
    claims_no_tools = (
        tag == RESOLVED_THREAD_TAG
        and not tag_present
        and isinstance(content, Mapping)
        and extract_derived_turn_restrictions(content).no_tools
    )
    # LEGACY_COMPAT: Only bridge republications preserve the legacy server clock in flat tag content.
    # Legacy format and last legacy release: see legacy_thread_tags.py.
    # Handling: Sync and recovery checkpoint an authenticated republication without firing an addition.
    # Coverage: tests/test_reactive_triggers_service.py::test_tag_import_checkpoints_without_replaying_and_rearms.
    stamp = content.get(THREAD_TAG_ORIGINAL_TS) if isinstance(content, Mapping) else None
    claims_import = (
        tag_present
        and state_event_id is not None
        and is_valid_thread_tag_original_ts(stamp, source.get("origin_server_ts"))
    )
    return _ThreadTagObservation(
        thread_root_id,
        tag,
        tag_present,
        state_event_id,
        actor,
        claims_no_tools,
        claims_import,
    )


def _snapshot_thread_tags(events: Sequence[object]) -> dict[tuple[str, str], _ThreadTagObservation]:
    """Index raw room state events by (thread_root_id, tag)."""
    snapshot_tags: dict[tuple[str, str], _ThreadTagObservation] = {}
    for raw_event in events:
        if not isinstance(raw_event, Mapping):
            continue
        observed = _extract_thread_tag_observation(raw_event)
        if observed is None:
            continue
        snapshot_tags[(observed.thread_root_id, observed.tag)] = observed
    return snapshot_tags


class ReactiveTriggerService:
    """Runtime service coordinating reactive trigger observers, room polling, triage, and dispatch."""

    name = "reactive_triggers"

    def __init__(
        self,
        *,
        runtime_paths: RuntimePaths,
        config_provider: Callable[[], Config],
        bots: Callable[[], Mapping[str, AgentBot]],
        memberships: AgentReplyMembershipIndex,
        store: ReactiveTriggerStore | None = None,
        script_check_runner: ScriptCheckTickRunner | None = None,
        hook_bindings: Callable[[], HookBindings] | None = None,
    ) -> None:
        """Initialize the reactive trigger service and its supervised delivery loop."""
        self.runtime_paths = runtime_paths
        self.config_provider = config_provider
        self.bots = bots
        self.memberships = memberships
        self._hook_bindings = hook_bindings
        if store is not None:
            self._store: ReactiveTriggerStore | None = store
        elif runtime_paths.control_state_root is not None:
            self._store = ReactiveTriggerStore(runtime_paths)
        else:
            self._store = None

        self._poll_interval_seconds = _POLL_INTERVAL_SECONDS
        self._github_pr_poll_interval_seconds = _GITHUB_PR_POLL_INTERVAL_SECONDS
        self._script_check_poll_interval_seconds = _SCRIPT_CHECK_POLL_INTERVAL_SECONDS
        self._wake_event = asyncio.Event()
        self._running_loop: asyncio.AbstractEventLoop | None = None
        self._loop = SupervisedLoop(self.name, self._run)
        self._script_check_wake_event = asyncio.Event()
        self._script_check_running_loop: asyncio.AbstractEventLoop | None = None
        self._script_check_loop = SupervisedLoop(f"{self.name}_script_checks", self._run_script_checks)

        self._restored_rooms: set[str] = set()
        self._restore_locks: dict[str, asyncio.Lock] = {}
        self._restore_retries: dict[str, asyncio.Task[None]] = {}
        self._reconcile_task: asyncio.Task[None] | None = None
        self._github_pr_poll_task: asyncio.Task[None] | None = None
        self._pr_poll_requested = False
        self._script_checks_stopped = False
        self._process_shutting_down = False
        self._github_pr_poller = (
            None
            if self._store is None
            else GitHubPRPoller(
                store=self._store,
                config_provider=self.config_provider,
                runtime_paths=self.runtime_paths,
                on_enqueued=lambda: self.notify_work(poll_github_prs=False, poll_script_checks=False),
            )
        )
        self._script_check_poller = (
            None
            if self._store is None
            else ScriptCheckPoller(
                store=self._store,
                config_provider=self.config_provider,
                runtime_paths=self.runtime_paths,
                tick_runner=script_check_runner,
                on_enqueued=lambda: self.notify_work(poll_github_prs=False, poll_script_checks=False),
                on_slot_freed=self._wake_script_checks,
            )
        )
        self._live_during_restore: dict[str, set[tuple[str, str]]] = {}
        self._tag_observe_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._observed_state_events: OrderedDict[tuple[str, str, str, str, bool], None] = OrderedDict()

        self._unfinished_waits: dict[str, tuple[str, float]] = {}
        self._refetch_waits: dict[str, tuple[str, float]] = {}
        self._room_member_cache: dict[str, tuple[frozenset[str], float]] = {}

        self._in_flight_firing_ids: set[int] = set()
        self._in_flight_trigger_ids: set[str] = set()
        self._notice_locks: WeakValueDictionary[EventSourceNoticeKey, EventSourceNoticeLock] = WeakValueDictionary()
        self._next_opportunistic_prune_at = 0.0
        notices = EventSourceNotices(
            store=self._store,
            config_provider=self.config_provider,
            runtime_paths=self.runtime_paths,
            bots=self.bots,
            locks=self._notice_locks,
            prune_if_idle=self._prune_notices_if_idle,
        )
        self.event_sources = EventSourceRegistry(
            config_provider=self.config_provider,
            emit_handler=self._emit_event,
            receipt_handler=self._lookup_delivery_receipts,
            notice_handler=notices.deliver,
            notice_receipt_handler=notices.receipt,
        )

    @property
    def store(self) -> ReactiveTriggerStore | None:
        """Return the backing reactive trigger store when running in primary control state."""
        return self._store

    async def watched_thread_tags(self, room_id: str) -> set[tuple[str, str]]:
        """Return protected pairs for legacy conversion, regardless of delivery config."""
        if self._store is None:
            return set()
        return await asyncio.to_thread(self._store.watched_thread_tags, room_id, now=time.time())

    async def sync(self, config: Config) -> None:
        """Start or stop the background loop to match the active reactive trigger policy."""
        if self._process_shutting_down:
            return
        if self._store is not None and config.triggers.is_reactive_active:
            await self.sync_script_checks(config)
            if self._process_shutting_down:
                return
            self._loop.start()
            self._schedule_thread_tag_reconcile()
            self.notify_work(poll_script_checks=False)
        else:
            await self.stop()

    def set_script_check_runner(self, runner: ScriptCheckTickRunner | None) -> None:
        """Bind or clear the script_check tick runner callable."""
        if self._script_check_poller is not None:
            self._script_check_poller.set_tick_runner(runner)
        if runner is not None and not self._script_checks_stopped:
            self._wake_script_checks()

    def start_script_checks(self) -> None:  # privata: ignore — paired lifecycle entrypoint with stop_script_checks().
        """Start or wake script polling without starting reactive delivery."""
        if self._process_shutting_down or self._script_check_poller is None:
            return
        self._script_checks_stopped = False
        self._script_check_poller.resume()
        self._script_check_loop.start()
        self._wake_script_checks()

    async def sync_script_checks(self, config: Config) -> None:
        """Match script polling to policy independently of reactive delivery."""
        if self._process_shutting_down:
            return
        if self._store is not None and config.triggers.is_reactive_active and config.triggers.script_check_enabled:
            self.start_script_checks()
        else:
            await self.stop_script_checks()

    def begin_shutdown(self) -> None:
        """Permanently close tick and diagnostic wake admission for process shutdown."""
        self._process_shutting_down = True
        self._close_script_check_admission()

    def _close_script_check_admission(self) -> None:
        self._script_checks_stopped = True
        if self._script_check_poller is not None:
            self._script_check_poller.close_admission()
        self._wake_script_checks()

    async def stop_script_checks(self, *, drain_cleanup: bool = True) -> None:
        """Stop admitting ticks, join active polls, and drain or cancel runner cleanup."""
        self._close_script_check_admission()
        await self._script_check_loop.stop()
        if self._script_check_poller is not None:
            await self._script_check_poller.stop(drain_cleanup=drain_cleanup)

    async def stop(self) -> None:
        """Stop the background loop, cancel reconcile/restore/poll tasks, and reset transient wait/restore caches."""
        self._close_script_check_admission()
        reconcile_task = self._reconcile_task
        self._reconcile_task = None
        if reconcile_task is not None:
            reconcile_task.cancel()
        retries = list(self._restore_retries.values())
        self._restore_retries.clear()
        for retry in retries:
            retry.cancel()
        tasks_to_await = [*retries, *([reconcile_task] if reconcile_task is not None else [])]
        # Cancel the drainer before waiting on other tasks, including on config reload.
        await self._loop.stop()
        if tasks_to_await:
            await asyncio.gather(*tasks_to_await, return_exceptions=True)
        await self.stop_script_checks()
        self._restored_rooms.clear()
        self._refetch_waits.clear()
        self._unfinished_waits.clear()
        self._room_member_cache.clear()
        self._observed_state_events.clear()

    def notify_work(self, *, poll_github_prs: bool = True, poll_script_checks: bool = True) -> None:
        """Wake delivery, optionally requesting eager polling of GitHub PRs or script checks."""
        if poll_github_prs:
            self._pr_poll_requested = True
        if poll_script_checks and not self._script_checks_stopped:
            self._wake_script_checks()
        _signal_wake_event(self._wake_event, self._running_loop)

    def _wake_script_checks(self) -> None:
        _signal_wake_event(self._script_check_wake_event, self._script_check_running_loop)

    async def _emit_event(
        self,
        source_id: str,
        event: TriggerEvent,
        *,
        owner_user_ids: Collection[str] | None = None,
        audience: object = None,
        dedupe_key: str | None = None,
    ) -> int:
        """Fan out one normalized event from a registered EventSource to matching enabled rules."""
        store = self._store
        config = self.config_provider()
        source = self.event_sources.get(source_id)
        if store is None or not config.triggers.is_reactive_active or source is None:
            return 0
        if event.source_type != "external_event" or event.source_id != source_id:
            msg = f"Event source_type/source_id mismatch for {source_id!r}"
            raise ValueError(msg)
        event = event.model_copy(
            update={
                "denied_capabilities": tuple(
                    sorted({AUTOMATION_WRITE_CAPABILITY, *source.denied_capabilities, *event.denied_capabilities}),
                ),
            },
        )
        effective_dedupe_key = event.event_id if dedupe_key is None else dedupe_key.strip()
        if not effective_dedupe_key:
            msg = "dedupe_key must not be empty"
            raise ValueError(msg)

        allowed_owners = (
            {uid for owner in owner_user_ids for uid in equivalent_requester_ids(owner, config, self.runtime_paths)}
            if owner_user_ids is not None
            else None
        )
        if allowed_owners is not None and not allowed_owners:
            return 0

        now = time.time()
        candidates = await asyncio.to_thread(store.list_active_external_rules, source_id, now, registered=True)
        if allowed_owners is not None:
            candidates = [rule for rule in candidates if rule.owner_user_id in allowed_owners]
        if not candidates:
            return 0

        bound_trigger_ids = (
            await asyncio.to_thread(
                store.get_bound_thread_keys,
                [rule.trigger_id for rule in candidates],
                event.thread_key,
                now=now,
            )
            if event.thread_key is not None
            else frozenset()
        )
        matched_rules = [
            rule
            for rule in candidates
            if source.matches_rule(
                rule,
                event,
                audience=audience,
                has_thread_binding=rule.trigger_id in bound_trigger_ids,
            )
        ]
        if not matched_rules:
            return 0

        enqueued = await asyncio.to_thread(
            _enqueue_matched_rules,
            store,
            matched_rules,
            dedupe_key=effective_dedupe_key,
            event=event,
        )
        if enqueued > 0:
            self.notify_work(poll_github_prs=False)
        return enqueued

    async def _lookup_delivery_receipts(
        self,
        source_id: str,
        *,
        owner_user_id: str,
        event_id: str | None,
        dedupe_key: str | None,
        trigger_id: str | None,
        room_id: str | None,
    ) -> EventSourceDeliveryReceipts:
        store = self._store
        if store is None:
            msg = "Event source delivery receipt store is unavailable"
            raise EventSourceReceiptReadError(msg)
        config = self.config_provider()
        owners = equivalent_requester_ids(owner_user_id, config, self.runtime_paths)
        try:
            receipts = await asyncio.to_thread(
                store.delivery_receipts,
                source_id=source_id,
                owner_user_ids=owners,
                runtime_paths=self.runtime_paths,
                event_id=event_id,
                dedupe_key=dedupe_key,
                trigger_id=trigger_id,
                room_id=room_id,
            )
        except _STORE_PERSIST_ERRORS as exc:
            msg = "Could not read event source delivery receipts"
            raise EventSourceReceiptReadError(msg) from exc
        return EventSourceDeliveryReceipts(
            source_id=source_id,
            outcome="found" if receipts else "unknown",
            receipts=receipts,
            retention_seconds=FIRING_RETENTION_SECONDS,
        )

    def _schedule_thread_tag_reconcile(self) -> None:
        """Schedule background thread_tag reconciliation without blocking config hot-reload."""
        if self._reconcile_task is not None and not self._reconcile_task.done():
            return
        task = asyncio.create_task(self._reconcile_unrestored_thread_tag_rooms())
        self._reconcile_task = task

        def _clear_task(done_task: asyncio.Task[None]) -> None:
            if self._reconcile_task is done_task:
                self._reconcile_task = None

        task.add_done_callback(_clear_task)

    async def _reconcile_unrestored_thread_tag_rooms(self) -> None:
        """Reconcile joined rooms with enabled thread_tag rules that are not yet marked restored."""
        if self._store is None:
            return
        try:
            now = time.time()
            rules = await asyncio.to_thread(
                self._store.list_triggers,
                include_disabled=False,
                source_type="thread_tag",
            )
            room_ids = sorted(
                {
                    rule.source.room_id
                    for rule in rules
                    if isinstance(rule.source, ThreadTagSourceSpec)
                    and not _is_rule_expired(rule, now)
                    and rule.source.room_id not in self._restored_rooms
                },
            )
            for room_id in room_ids:
                bot = self._pick_bot_for_room(room_id)
                if bot is not None:
                    await self.restore_room(bot, room_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Reactive trigger thread_tag sync reconciliation failed")

    async def _poll_github_prs_once(self) -> int:
        """Poll due github_pr triggers once and return the number of enqueued firings."""
        return 0 if self._github_pr_poller is None else await self._github_pr_poller.poll_due_once()

    async def _reconcile_idle_webhook_github_pr_watches(self) -> None:
        if (
            self._store is not None
            and self._github_pr_poller is not None
            and self.config_provider().triggers.is_reactive_active
        ):
            await asyncio.to_thread(self._store.nudge_idle_webhook_github_pr_checkpoints, now=time.time())

    def _schedule_github_pr_poll(self) -> None:
        if self._github_pr_poller is None:
            return
        if self._github_pr_poll_task is not None and not self._github_pr_poll_task.done():
            self._pr_poll_requested = True
            return

        async def _poll() -> None:
            try:
                await self._run_guarded(self._poll_github_prs_once, "Reactive trigger github_pr poll failed")
            finally:
                if self._github_pr_poll_task is asyncio.current_task():
                    self._github_pr_poll_task = None
                    if self._pr_poll_requested:
                        self.notify_work(poll_github_prs=True, poll_script_checks=False)

        self._github_pr_poll_task = asyncio.create_task(_poll())

    async def _poll_script_checks_once(self) -> int:
        """Poll due script_check triggers once and return the number of enqueued firings."""
        if self._script_check_poller is None or self._script_checks_stopped:
            return 0
        return await self._script_check_poller.poll_due_once()

    async def _schedule_script_check_poll(self) -> None:
        if self._script_check_poller is None or self._script_checks_stopped:
            return
        await self._run_guarded(self._script_check_poller.admit_due, "Reactive trigger script_check poll failed")

    async def _run_guarded(self, coro: Callable[[], Awaitable[object]], error_message: str) -> None:
        try:
            await coro()
        except Exception:
            logger.exception(error_message)

    async def _run_script_checks(self) -> None:
        self._script_check_running_loop = asyncio.get_running_loop()
        try:
            while True:
                self._script_check_wake_event.clear()
                if self._script_checks_stopped:
                    # Admission can close before the supervisor is stopped. Do not return and restart.
                    await self._script_check_wake_event.wait()
                    continue
                await self._schedule_script_check_poll()
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(self._script_check_poll_interval_seconds):
                        await self._script_check_wake_event.wait()
        finally:
            self._script_check_running_loop = None

    async def _run(self) -> None:
        """Poll trigger sources, drain due firings and health notices on wakeup, and prune hourly."""
        next_poll_at = 0.0
        next_github_pr_poll_at = 0.0
        next_prune_at = time.monotonic() + _PRUNE_INTERVAL_SECONDS
        async with contextlib.AsyncExitStack() as stack:
            if self._github_pr_poller is not None:
                await stack.enter_async_context(self._github_pr_poller.connections())
            # Drain any in-flight poll before the stack closes its client.
            stack.push_async_callback(self._finish_poll_loop)
            self._running_loop = asyncio.get_running_loop()
            await self._run_guarded(
                self._reconcile_idle_webhook_github_pr_watches,
                "Reactive trigger github_pr startup reconcile failed",
            )
            while True:
                now_mono = time.monotonic()
                if now_mono >= next_poll_at:
                    await self._run_guarded(self._poll_room_messages_once, "Reactive trigger room message poll failed")
                    next_poll_at = time.monotonic() + self._poll_interval_seconds

                self._wake_event.clear()
                if self._pr_poll_requested or now_mono >= next_github_pr_poll_at:
                    self._pr_poll_requested = False
                    self._schedule_github_pr_poll()
                    next_github_pr_poll_at = time.monotonic() + self._github_pr_poll_interval_seconds

                await self._run_guarded(self._drain_due_firings_once, "Reactive trigger firing drain failed")
                await self._run_guarded(
                    self._drain_due_health_notices_once,
                    "Reactive trigger health notice drain failed",
                )

                now_mono = time.monotonic()
                if now_mono >= next_prune_at:
                    await self._run_guarded(self._prune_old_firings, "Reactive trigger firing prune failed")
                    next_prune_at = now_mono + _PRUNE_INTERVAL_SECONDS

                due = min(self._poll_interval_seconds, next_poll_at - now_mono, next_github_pr_poll_at - now_mono)
                wait_seconds = max(0.0, due)
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(wait_seconds):
                        await self._wake_event.wait()

    async def _finish_poll_loop(self) -> None:
        self._running_loop = None
        if (poll_task := self._github_pr_poll_task) is not None:
            self._github_pr_poll_task = None
            poll_task.cancel()
            await asyncio.gather(poll_task, return_exceptions=True)

    async def _prune_notices_if_idle(self) -> None:
        now = time.monotonic()
        if not self._loop.running and now >= self._next_opportunistic_prune_at:
            self._next_opportunistic_prune_at = now + _PRUNE_INTERVAL_SECONDS
            await self._run_guarded(self._prune_old_firings, "Event source notice opportunistic prune failed")

    async def _prune_old_firings(self) -> int:
        """Prune finished firing ledger rows older than retention."""
        if self._store is None:
            return 0
        return await asyncio.to_thread(self._store.prune_old_firings)

    async def observe_state_event(self, room_id: str, source: Mapping[str, object]) -> None:
        """Observe one live raw Matrix thread tag state event for enabled thread_tag rules."""
        if self._store is None:
            return
        config = self.config_provider()
        if not config.triggers.is_reactive_active:
            return
        observed = _extract_thread_tag_observation(source)
        if observed is None:
            return
        key = (observed.thread_root_id, observed.tag)
        dedupe_key = (
            (room_id, observed.state_event_id, *key, observed.tag_present)
            if observed.state_event_id is not None
            else None
        )
        if self._seen_state_event(dedupe_key):
            return
        if (live_keys := self._live_during_restore.get(room_id)) is not None:
            live_keys.add(key)

        async with self._tag_observe_lock(room_id):
            if self._seen_state_event(dedupe_key):
                return
            enqueued = await run_blocking_until_complete(self._handle_thread_tag_observation, room_id, observed, config)
            if dedupe_key is not None:
                self._observed_state_events[dedupe_key] = None
                while len(self._observed_state_events) > _MAX_OBSERVED_STATE_EVENTS:
                    self._observed_state_events.popitem(last=False)
            if enqueued:
                self.notify_work()

    def _tag_observe_lock(self, room_id: str) -> asyncio.Lock:
        lock = self._tag_observe_locks.get(room_id)
        if lock is None:
            self._tag_observe_locks[room_id] = lock = asyncio.Lock()
        return lock

    def _seen_state_event(self, dedupe_key: tuple[str, str, str, str, bool] | None) -> bool:
        if dedupe_key is None or dedupe_key not in self._observed_state_events:
            return False
        self._observed_state_events.move_to_end(dedupe_key)
        return True

    def _handle_thread_tag_observation(
        self,
        room_id: str,
        observed: _ThreadTagObservation,
        config: Config,
    ) -> bool:
        """Reconcile a tag observation, returning whether any enabled rule enqueued a firing."""
        now = time.time()
        enqueued = False
        for rule in self._enabled_thread_tag_rules_for_room_sync(room_id, now=now):
            assert isinstance(rule.source, ThreadTagSourceSpec)
            if rule.source.thread_id != observed.thread_root_id or rule.source.tag.lower() != observed.tag:
                continue
            enqueued |= self._handle_thread_tag_observation_for_rule(
                rule=rule,
                room_id=room_id,
                observed=observed,
                config=config,
                now=now,
                allow_enqueue=is_human_requester_id(rule.owner_user_id, config, self.runtime_paths),
            )
        return enqueued

    def _handle_thread_tag_observation_for_rule(
        self,
        *,
        rule: ReactiveTriggerRecord,
        room_id: str,
        observed: _ThreadTagObservation,
        config: Config,
        now: float,
        allow_enqueue: bool = True,
    ) -> bool:
        """Apply transition logic for one rule, returning whether its checkpoint update enqueued a firing."""
        assert self._store is not None
        assert isinstance(rule.source, ThreadTagSourceSpec)
        tag_present, state_event_id = observed.tag_present, observed.state_event_id

        checkpoint = self._store.get_thread_checkpoint(rule.trigger_id)
        if (
            checkpoint is not None
            and checkpoint.tag_present == tag_present
            and state_event_id == checkpoint.state_event_id
        ):
            return False

        actor = observed.actor
        authenticated_import = (
            observed.claims_import
            and actor is not None
            and is_historical_managed_entity_id(actor, config, self.runtime_paths)
        )
        matches_transition = (
            not authenticated_import
            and allow_enqueue
            and checkpoint is not None
            and checkpoint.tag_present != tag_present
            and (
                (rule.source.transition == "added" and tag_present)
                or (rule.source.transition == "removed" and not tag_present)
            )
        )
        event: TriggerEvent | None = None
        if matches_transition and actor is not None:
            thread_root_id, tag = observed.thread_root_id, observed.tag
            persisted_bot = is_historical_managed_entity_id(actor, config, self.runtime_paths)
            event = TriggerEvent(
                source_type="thread_tag",
                source_id=room_id,
                kind=f"thread_tag.{rule.source.transition}",
                event_id=state_event_id
                or f"tag:{room_id}:{thread_root_id}:{tag}:{rule.source.transition}:{int(now * 1000)}",
                timestamp=now,
                room_id=room_id,
                thread_id=thread_root_id,
                actor=actor,
                denied_capabilities=(ALL_CAPABILITIES,)
                if persisted_bot or is_managed_entity_id(actor, config, self.runtime_paths)
                else (),
                no_tools=observed.claims_no_tools and persisted_bot,
                data={
                    "room_id": room_id,
                    "thread_id": thread_root_id,
                    "tag": tag,
                    "transition": rule.source.transition,
                    "state_event_id": state_event_id,
                },
            )
        return self._store.update_thread_checkpoint_and_enqueue(
            rule.trigger_id,
            tag_present=tag_present,
            state_event_id=state_event_id,
            firing_dedupe_key=None if event is None else event.event_id,
            event=event,
            expected_rule_uid=rule.rule_uid,
        )

    async def restore_room(self, bot: AgentBot, room_id: str) -> None:
        """Reconcile thread_tag rules against room state on startup/join without reading rooms lacking rules."""
        client = bot.client
        if self._store is None or client is None or not self.config_provider().triggers.is_reactive_active:
            return
        if self._still_watched(bot, room_id):
            return
        if not await self._enabled_thread_tag_rules_for_room(room_id, now=time.time()):
            return

        async with self._restore_locks.setdefault(room_id, asyncio.Lock()):
            await self._restore_room_locked(bot, client, room_id)

    async def _restore_room_locked(
        self,
        bot: AgentBot,
        client: nio.AsyncClient,
        room_id: str,
    ) -> None:
        """Read room state under the per-room lock and reconcile thread_tag rules not touched live."""
        if self._still_watched(bot, room_id):
            return
        rules = await self._enabled_thread_tag_rules_for_room(room_id, now=time.time())
        if not rules:
            return

        self._restored_rooms.discard(room_id)
        live_keys = self._live_during_restore[room_id] = set()
        try:
            response = await read_filtered_room_state(client, room_id, ("m.room.member", THREAD_TAGS_EVENT_TYPE))
            if not isinstance(response, nio.RoomGetStateResponse):
                logger.warning("reactive_triggers_room_state_unread", room_id=room_id, error=str(response))
                self._retry_restore_later(room_id)
                return
            async with self._tag_observe_lock(room_id):
                joined_members = _joined_members_from_raw_events(response.events)
                self._room_member_cache[room_id] = (joined_members, time.monotonic())
                config = self.config_provider()
                enqueued = await run_blocking_until_complete(
                    self._reconcile_room_state_snapshot,
                    room_id,
                    rules,
                    response.events,
                    frozenset(live_keys),
                    joined_members,
                    config,
                )
                if enqueued:
                    self.notify_work()
            self._restored_rooms.add(room_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("reactive_triggers_restore_failed", agent=bot.agent_name, room_id=room_id)
            self._retry_restore_later(room_id)
        finally:
            self._live_during_restore.pop(room_id, None)

    def _reconcile_room_state_snapshot(
        self,
        room_id: str,
        rules: Sequence[ReactiveTriggerRecord],
        events: Sequence[object],
        live_keys: frozenset[tuple[str, str]],
        joined_members: frozenset[str],
        config: Config,
    ) -> bool:
        """Reconcile rules not superseded by live events, returning whether any enqueued a firing."""
        snapshot_tags = _snapshot_thread_tags(events)
        reconcile_now = time.time()
        enqueued = False
        for rule in rules:
            if not isinstance(rule.source, ThreadTagSourceSpec):
                continue
            key = (rule.source.thread_id, rule.source.tag.lower())
            if key in live_keys:
                continue
            allow_enqueue = is_human_requester_id(
                rule.owner_user_id,
                config,
                self.runtime_paths,
            ) and _owner_joined_in_members(
                joined_members,
                rule.owner_user_id,
                config,
                self.runtime_paths,
            )
            enqueued |= self._handle_thread_tag_observation_for_rule(
                rule=rule,
                room_id=room_id,
                observed=snapshot_tags.get(key) or _ThreadTagObservation(*key),
                config=config,
                now=reconcile_now,
                allow_enqueue=allow_enqueue,
            )
        return enqueued

    async def _enabled_thread_tag_rules_for_room(self, room_id: str, *, now: float) -> list[ReactiveTriggerRecord]:
        return await asyncio.to_thread(self._enabled_thread_tag_rules_for_room_sync, room_id, now=now)

    def _enabled_thread_tag_rules_for_room_sync(self, room_id: str, *, now: float) -> list[ReactiveTriggerRecord]:
        """Return enabled, unexpired thread_tag rules watching room_id."""
        assert self._store is not None
        rules = self._store.list_triggers(
            include_disabled=False,
            source_type="thread_tag",
            source_room_id=room_id,
        )
        return [
            rule for rule in rules if isinstance(rule.source, ThreadTagSourceSpec) and not _is_rule_expired(rule, now)
        ]

    def _retry_restore_later(self, room_id: str) -> None:
        """Schedule a retry for room state restoration unless one is already pending."""
        pending = self._restore_retries.get(room_id)
        if pending is None or pending is asyncio.current_task():
            self._restore_retries[room_id] = asyncio.create_task(self._retry_restore(room_id))

    async def _retry_restore(self, room_id: str) -> None:
        """Retry restoring one room after a transient state read failure."""
        try:
            await asyncio.sleep(_RESTORE_RETRY_DELAY_SECONDS)
            joined = next(self._joined_bots(room_id), None)
            if joined is None or room_id in self._restored_rooms:
                return
            await self.restore_room(joined[0], room_id)
        finally:
            if self._restore_retries.get(room_id) is asyncio.current_task():
                del self._restore_retries[room_id]

    def _still_watched(self, bot: AgentBot, room_id: str) -> bool:
        """Return whether room_id was restored and another running bot is currently joined to it."""
        return room_id in self._restored_rooms and any(
            other is not bot for other, _client in self._joined_bots(room_id)
        )

    def _joined_bots(self, room_id: str) -> Iterator[tuple[AgentBot, nio.AsyncClient]]:
        """Yield running bots currently joined to room_id in deterministic name order."""
        bots = self.bots()
        for name in sorted(bots):
            bot = bots[name]
            client = bot.client
            if bot.running and client is not None and isinstance(client.rooms, Mapping) and room_id in client.rooms:
                yield bot, client

    def _joined_bot(self, room_id: str, agent_name: str) -> AgentBot | None:
        bot = self.bots().get(agent_name)
        if (
            bot is not None
            and bot.running
            and bot.client is not None
            and isinstance(bot.client.rooms, Mapping)
            and room_id in bot.client.rooms
        ):
            return bot
        return None

    def _pick_bot_for_room(self, room_id: str, *, preferred_agent: str | None = None) -> AgentBot | None:
        """Pick a running bot joined to room_id, preferring preferred_agent when available."""
        if preferred_agent is not None:
            preferred = self._joined_bot(room_id, preferred_agent)
            if preferred is not None:
                return preferred
        joined = next(self._joined_bots(room_id), None)
        return joined[0] if joined is not None else None

    def _pick_bot_for_source(self, rule: ReactiveTriggerRecord) -> AgentBot | None:
        """Pick a running bot joined to the rule's watched source room, when the rule watches a Matrix room."""
        source = rule.source
        if isinstance(source, (RoomMessageSourceSpec, ThreadTagSourceSpec)):
            return self._pick_bot_for_room(source.room_id, preferred_agent=rule.target.agent)
        if isinstance(source, ScriptCheckSourceSpec):
            return self._pick_bot_for_room(source.room_id, preferred_agent=source.agent)
        return None

    async def _get_room_joined_members(
        self,
        client: nio.AsyncClient,
        room_id: str,
        poll_failed_rooms: set[str],
    ) -> frozenset[str] | None:
        """Return joined member IDs for room_id using a short-TTL cache, failing closed on unreadable state."""
        if room_id in poll_failed_rooms:
            return None
        now_mono = time.monotonic()
        cached = self._room_member_cache.get(room_id)
        if cached is not None and now_mono - cached[1] < _ROOM_MEMBER_CACHE_TTL_SECONDS:
            return cached[0]

        room_state = await read_room_state(client, room_id, event_types=("m.room.member",))
        if room_state is None:
            self._room_member_cache.pop(room_id, None)
            poll_failed_rooms.add(room_id)
            return None

        members = _joined_members_from_snapshot(room_state)
        self._room_member_cache[room_id] = (members, time.monotonic())
        return members

    async def _poll_room_messages_once(self) -> None:
        """Poll visible messages for all enabled room_message rules, doing zero journal reads when none exist."""
        if self._store is None:
            return
        config = self.config_provider()
        if not config.triggers.is_reactive_active:
            return

        now = time.time()
        all_rules = await asyncio.to_thread(
            self._store.list_triggers,
            include_disabled=False,
            source_type="room_message",
        )
        active_rules = [
            rule
            for rule in all_rules
            if isinstance(rule.source, RoomMessageSourceSpec) and not _is_rule_expired(rule, now)
        ]
        if not active_rules:
            return

        rules_by_room: dict[str, list[ReactiveTriggerRecord]] = {}
        for rule in active_rules:
            assert isinstance(rule.source, RoomMessageSourceSpec)
            rules_by_room.setdefault(rule.source.room_id, []).append(rule)

        repaired_pairs: set[tuple[str, str]] = set()
        poll_failed_rooms: set[str] = set()

        for source_room_id, room_rules in rules_by_room.items():
            for rule in room_rules:
                bot = self._pick_bot_for_room(source_room_id, preferred_agent=rule.target.agent)
                if bot is None or bot.client is None:
                    continue
                try:
                    await self._poll_room_message_rule(
                        rule=rule,
                        bot=bot,
                        source_room_id=source_room_id,
                        config=config,
                        now=now,
                        repaired_pairs=repaired_pairs,
                        poll_failed_rooms=poll_failed_rooms,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception(
                        "Reactive trigger room message rule poll failed",
                        trigger_id=rule.trigger_id,
                        room_id=source_room_id,
                    )

    async def _poll_room_message_rule(
        self,
        *,
        rule: ReactiveTriggerRecord,
        bot: AgentBot,
        source_room_id: str,
        config: Config,
        now: float,
        repaired_pairs: set[tuple[str, str]],
        poll_failed_rooms: set[str],
    ) -> None:
        """Poll one room_message rule from its durable cursor, enqueue matches, and advance its cursor."""
        assert self._store is not None
        assert isinstance(rule.source, RoomMessageSourceSpec)
        assert bot.client is not None

        reader = bot.conversation_reader
        cursor = await asyncio.to_thread(self._store.get_room_cursor, rule.trigger_id)
        if cursor is None:
            cursor = RoomCursor(created_ts=int(rule.created_at * 1000), logical_event_id="")
            if not await asyncio.to_thread(
                self._store.advance_room_cursor,
                rule.trigger_id,
                cursor,
                expected_rule_uid=rule.rule_uid,
            ):
                return

        repair_key = (bot.agent_name, source_room_id)
        if repair_key not in repaired_pairs:
            async with asyncio.timeout(_READ_TIMEOUT_SECONDS):
                await reader.hydrator.repair_room_history(source_room_id)
            repaired_pairs.add(repair_key)

        now_ms = int(now * 1000)
        after = ConversationCursor(created_ts=cursor.created_ts, logical_event_id=cursor.logical_event_id)
        async with asyncio.timeout(_READ_TIMEOUT_SECONDS):
            page = await reader.read_room_after(source_room_id, after, _MAX_MESSAGES_PER_POLL, now_ms)

        if page.refresh_pending:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(_READ_TIMEOUT_SECONDS):
                    await reader.hydrator.resolve_refreshes(page.refresh_pending)

        if await self._handle_stuck_refetch(
            rule=rule,
            bot=bot,
            source_room_id=source_room_id,
            after=after,
            now_ms=now_ms,
            last_cursor=page.last_cursor,
            stopped_at=page.stopped_at,
        ):
            return

        messages = projected_visible_messages(page)[:_MAX_MESSAGES_PER_POLL]
        if not messages:
            return

        observed_room = bot.client.rooms.get(source_room_id) if isinstance(bot.client.rooms, Mapping) else None
        for msg in messages:
            should_continue = await self._process_room_message(
                rule=rule,
                bot=bot,
                source_room_id=source_room_id,
                msg=msg,
                config=config,
                observed_room=observed_room,
                poll_failed_rooms=poll_failed_rooms,
            )
            if not should_continue:
                break

    async def _handle_stuck_refetch(
        self,
        *,
        rule: ReactiveTriggerRecord,
        bot: AgentBot,
        source_room_id: str,
        after: ConversationCursor,
        now_ms: int,
        last_cursor: ConversationCursor | None,
        stopped_at: ConversationCursor | None,
    ) -> bool:
        """Track refetch waits and skip a permanently stuck refetch after _REFETCH_WAIT_SECONDS."""
        assert self._store is not None
        if stopped_at is None:
            self._refetch_waits.pop(rule.trigger_id, None)
            return False

        now_mono = time.monotonic()
        wait = self._refetch_waits.get(rule.trigger_id)
        if wait is None or wait[0] != stopped_at.logical_event_id:
            self._refetch_waits[rule.trigger_id] = (stopped_at.logical_event_id, now_mono)
            waited = 0.0
        else:
            waited = now_mono - wait[1]

        if last_cursor is not None or waited < _REFETCH_WAIT_SECONDS:
            return False

        async with asyncio.timeout(_READ_TIMEOUT_SECONDS):
            retried = await bot.conversation_reader.read_room_after(source_room_id, after, 1, now_ms)
        if retried.last_cursor is None and retried.stopped_at == stopped_at:
            self._refetch_waits.pop(rule.trigger_id, None)
            logger.warning(
                "reactive_trigger_refetch_skipped",
                trigger_id=rule.trigger_id,
                room_id=source_room_id,
                event_id=stopped_at.logical_event_id,
            )
            await asyncio.to_thread(
                self._store.advance_room_cursor,
                rule.trigger_id,
                RoomCursor(created_ts=stopped_at.created_ts, logical_event_id=stopped_at.logical_event_id),
                expected_rule_uid=rule.rule_uid,
            )
        return True

    def _should_hold_unfinished_reply(self, trigger_id: str, msg: ResolvedVisibleMessage) -> bool:
        """Hold on an eligible unfinished reply until _UNFINISHED_WAIT_SECONDS elapses, then proceed."""
        if not is_unfinished_reply(msg.content):
            self._unfinished_waits.pop(trigger_id, None)
            return False

        now_mono = time.monotonic()
        wait = self._unfinished_waits.get(trigger_id)
        if wait is None or wait[0] != msg.event_id:
            self._unfinished_waits[trigger_id] = (msg.event_id, now_mono)
            return True
        if now_mono - wait[1] < _UNFINISHED_WAIT_SECONDS:
            return True

        self._unfinished_waits.pop(trigger_id, None)
        return False

    async def _process_room_message(
        self,
        *,
        rule: ReactiveTriggerRecord,
        bot: AgentBot,
        source_room_id: str,
        msg: ResolvedVisibleMessage,
        config: Config,
        observed_room: nio.MatrixRoom | None,
        poll_failed_rooms: set[str],
    ) -> bool:
        """Evaluate one visible room message for one rule and return whether polling should continue."""
        assert self._store is not None
        assert isinstance(rule.source, RoomMessageSourceSpec)

        msg_cursor = RoomCursor(created_ts=msg.timestamp, logical_event_id=msg.event_id)
        decision = await self._check_room_message_eligibility(
            rule=rule,
            bot=bot,
            source_room_id=source_room_id,
            msg=msg,
            config=config,
            observed_room=observed_room,
            poll_failed_rooms=poll_failed_rooms,
        )
        if decision == "hold":
            return False
        if decision == "skip":
            self._unfinished_waits.pop(rule.trigger_id, None)
            return await asyncio.to_thread(
                self._store.advance_room_cursor,
                rule.trigger_id,
                msg_cursor,
                expected_rule_uid=rule.rule_uid,
            )

        self._unfinished_waits.pop(rule.trigger_id, None)
        policy = (
            observed_room_message_denials(
                msg.sender,
                msg.content,
                config=config,
                runtime_paths=self.runtime_paths,
                room_id=source_room_id,
            )
            if rule.source.include_bots
            else UNRESTRICTED
        )
        event = TriggerEvent(
            source_type="room_message",
            source_id=source_room_id,
            kind="room.message",
            event_id=msg.event_id,
            timestamp=msg.timestamp / 1000.0,
            room_id=source_room_id,
            thread_id=msg.thread_id,
            actor=msg.sender,
            text=msg.body,
            denied_capabilities=tuple(sorted(policy.denied)),
            no_tools=policy.no_tools,
            data={
                "room_id": source_room_id,
                "event_id": msg.event_id,
                "thread_id": msg.thread_id,
                "sender": msg.sender,
            },
        )
        if matches_room_message(rule.source, event, config=config, runtime_paths=self.runtime_paths):
            enqueued = await asyncio.to_thread(
                self._store.enqueue_firing,
                rule.trigger_id,
                msg.event_id,
                event,
                advance_cursor=msg_cursor,
                expected_rule_uid=rule.rule_uid,
            )
            if enqueued:
                self.notify_work()
        else:
            return await asyncio.to_thread(
                self._store.advance_room_cursor,
                rule.trigger_id,
                msg_cursor,
                expected_rule_uid=rule.rule_uid,
            )
        return True

    async def _check_room_message_eligibility(
        self,
        *,
        rule: ReactiveTriggerRecord,
        bot: AgentBot,
        source_room_id: str,
        msg: ResolvedVisibleMessage,
        config: Config,
        observed_room: nio.MatrixRoom | None,
        poll_failed_rooms: set[str],
    ) -> _MessageDecision:
        """Check loop guard, bot filter, owner membership, sender authorization, and bounded unfinished wait."""
        assert isinstance(rule.source, RoomMessageSourceSpec)
        assert bot.client is not None

        sender_is_human = is_human_room_trigger_actor(msg.sender, config, self.runtime_paths, room_id=source_room_id)
        if (
            is_reactive_trigger_event_content(msg.content)
            or not is_human_requester_id(rule.owner_user_id, config, self.runtime_paths)
            or msg.sender in managed_entity_user_ids(rule.target.agent, config, self.runtime_paths)
            or (sender_is_human and carries_agent_authored_marker(msg.content))
            or (not rule.source.include_bots and not sender_is_human)
            or (
                is_quiet_progress(msg.content)
                and bot.ingress_validator.sender_is_trusted_for_ingress_metadata(msg.sender)
            )
        ):
            return "skip"

        joined_members = await self._get_room_joined_members(bot.client, source_room_id, poll_failed_rooms)
        if joined_members is None:
            return "hold"
        if not _owner_joined_in_members(joined_members, rule.owner_user_id, config, self.runtime_paths):
            return "skip"

        sender_decision = self._check_room_message_sender_authorization(
            rule=rule,
            bot=bot,
            source_room_id=source_room_id,
            msg=msg,
            config=config,
            observed_room=observed_room,
        )
        if sender_decision != "allow":
            return sender_decision
        return "hold" if self._should_hold_unfinished_reply(rule.trigger_id, msg) else "allow"

    def _check_room_message_sender_authorization(
        self,
        *,
        rule: ReactiveTriggerRecord,
        bot: AgentBot,
        source_room_id: str,
        msg: ResolvedVisibleMessage,
        config: Config,
        observed_room: nio.MatrixRoom | None,
    ) -> _MessageDecision:
        assert isinstance(rule.source, RoomMessageSourceSpec)
        if rule.source.include_bots and is_persisted_managed_entity_id(msg.sender, config, self.runtime_paths):
            owner_check = check_room_source_owner_authorization(
                rule=rule,
                source_room_id=source_room_id,
                source_bot=bot,
                config=config,
                runtime_paths=self.runtime_paths,
                memberships=self.memberships,
            )
            if owner_check is not None:
                return "hold" if owner_check.status == "retry" else "skip"
            return "allow"

        requester_id = self._classify_message_requester(bot, source_room_id, msg)
        try:
            sender_allowed = is_sender_allowed_for_agent_reply_in_room(
                requester_id,
                bot.agent_name,
                config,
                source_room_id,
                self.runtime_paths,
                self.memberships,
                require_resolved_membership=True,
                observed_room=observed_room,
            )
        except ReplyMembershipPendingError:
            return "hold"
        return "allow" if sender_allowed else "skip"

    @staticmethod
    def _classify_message_requester(
        bot: AgentBot,
        room_id: str,
        msg: ResolvedVisibleMessage,
    ) -> str:
        """Resolve the sender requester ID via ingress_validator when available."""
        ingress_validator = getattr(bot, "ingress_validator", None)
        if ingress_validator is None:
            return msg.sender
        facts = ingress_validator.classify_source(msg.sender, {"content": msg.content}, room_id=room_id)
        return facts.run_requester_id

    async def _drain_due_firings_once(self) -> None:
        """Drain due pending and claimed firings, serializing concurrent executions per trigger_id."""
        if self._store is None:
            return
        due_firings = await asyncio.to_thread(self._store.list_due_firings, limit=_MAX_FIRINGS_PER_DRAIN)
        for firing in due_firings:
            if firing.id in self._in_flight_firing_ids or firing.trigger_id in self._in_flight_trigger_ids:
                continue
            self._in_flight_firing_ids.add(firing.id)
            self._in_flight_trigger_ids.add(firing.trigger_id)
            try:
                await self._process_firing(firing)
            finally:
                self._in_flight_firing_ids.discard(firing.id)
                self._in_flight_trigger_ids.discard(firing.trigger_id)

    async def _drain_due_health_notices_once(self) -> int:
        """Deliver due failure and recovery notices in order and return the number delivered."""
        store = self._store
        if store is None:
            return 0
        sent = 0
        for notice in await asyncio.to_thread(store.list_due_health_notices):
            try:
                sent += await self._process_health_notice(store, notice)
            except Exception:
                logger.exception("Reactive trigger health notice processing failed", trigger_id=notice.trigger_id)
                await self._run_store_update_safe(store.defer_health_notice, notice.id)
        return sent

    async def _process_health_notice(self, store: ReactiveTriggerStore, notice: TriggerHealthNoticeRecord) -> int:
        sent = 0
        for kind in ("failed", "recovered"):
            if kind == "failed" and notice.failure_sent_at is not None:
                continue
            if kind == "recovered" and notice.recovered_at is None:
                break
            rule = await asyncio.to_thread(store.get_trigger, notice.trigger_id)
            if rule is None or rule.rule_uid != notice.rule_uid or _is_rule_expired(rule, time.time()):
                await self._run_store_update_safe(store.delete_health_notice, notice.id)
                break
            terminal = rule.disabled_reason in ("once_consumed", "pr_closed")
            if not rule.enabled and (not terminal or notice.recovered_at is None):
                # A terminal poll can commit recovery after the drain took its snapshot.
                await self._run_store_update_safe(store.delete_health_notice, notice.id, unless_recovered=terminal)
                break
            result = await dispatch_reactive_trigger_health_notice(
                rule=rule,
                notice=notice,
                kind=kind,
                target_bot=self.bots().get(rule.target.agent),
                source_bot=self._pick_bot_for_source(rule),
                config=self.config_provider(),
                runtime_paths=self.runtime_paths,
                memberships=self.memberships,
                before_auto_wake=partial(self._recheck_health_wake, store, rule, notice.id),
                is_wake_allowed=self._is_health_wake_allowed,
            )
            if result.status == "retry":
                if result.reason != "stale_health_wake":
                    await self._run_store_update_safe(store.defer_health_notice, notice.id)
                break
            delivered = result.status == "delivered"
            sent += int(delivered)
            if not delivered or kind == "recovered":
                await self._run_store_update_safe(store.delete_health_notice, notice.id, shield=delivered)
                break
            if not await self._run_store_update_safe(store.mark_health_notice_failure_sent, notice.id, shield=True):
                break
        return sent

    def _is_health_wake_allowed(self) -> bool:
        return not self._process_shutting_down and not self._script_checks_stopped

    async def _recheck_health_wake(
        self,
        store: ReactiveTriggerStore,
        rule: ReactiveTriggerRecord,
        notice_id: int,
    ) -> bool:
        live = await asyncio.to_thread(store.get_open_health_notice_rule, notice_id, rule_uid=rule.rule_uid)
        return (
            self._is_health_wake_allowed()
            and live is not None
            and (live.source, live.target, live.owner_user_id) == (rule.source, rule.target, rule.owner_user_id)
        )

    async def _load_firing_rule(
        self,
        store: ReactiveTriggerStore,
        firing: FiringRecord,
    ) -> ReactiveTriggerRecord | None:
        rule = await asyncio.to_thread(store.get_trigger, firing.trigger_id)
        if rule is not None:
            if rule.rule_uid == firing.rule_uid:
                return rule
            reason = "rule_replaced"
        else:
            identity = await asyncio.to_thread(store.get_trigger_row_identity, firing.trigger_id)
            if identity is not None and identity[0] == firing.rule_uid:
                # The same rule is still present but unreadable. Fail its firing without retrying.
                update = store.mark_delivery_retry if firing.status == "claimed" else store.defer_pending_firing
                await self._run_store_update_safe(update, firing.id, "unreadable_rule", max_attempts=1)
                return None
            reason = "rule_missing" if identity is None else "rule_replaced"
        await self._run_store_update_safe(store.mark_skipped, firing.id, reason)
        return None

    async def _process_firing(self, firing: FiringRecord) -> None:
        """Run pre-checks, triage, atomic claim, and Matrix dispatch for one due firing."""
        assert self._store is not None
        store = self._store
        rule = None
        try:
            config = self.config_provider()
            rule = await self._load_firing_rule(store, firing)
            if rule is None:
                return

            triage_reason = firing.triage_reason
            if firing.status == "pending":
                claimed_ok, triage_reason = await self._triage_and_claim_pending_firing(firing=firing, rule=rule)
                if not claimed_ok:
                    return
                firing = firing.model_copy(update={"status": "claimed"})
                # Triage can outlive a rule update, including a change to the wake's tool policy.
                rule = await self._load_firing_rule(store, firing)
                if rule is None:
                    return
            if (not rule.enabled and rule.disabled_reason not in ("once_consumed", "pr_closed")) or _is_rule_expired(
                rule,
                time.time(),
            ):
                await self._skip_firing(firing, rule, config, "disabled_or_expired")
                return

            config = self.config_provider()
            result = await dispatch_reactive_trigger(
                rule=rule,
                firing=firing,
                triage_reason=triage_reason,
                store=store,
                target_bot=self.bots().get(rule.target.agent),
                source_bot=self._pick_bot_for_source(rule),
                config=config,
                config_provider=self.config_provider,
                runtime_paths=self.runtime_paths,
                memberships=self.memberships,
                event_sources=self.event_sources,
            )
            # Let the commit and its projection finish together if the drainer is stopped during settlement.
            await run_coroutine_until_complete(self._record_dispatch_result(firing, rule, config, result))
        except Exception as exc:  # Cancellation propagates without settling.
            logger.exception(
                "Reactive trigger firing processing failed",
                firing_id=firing.id,
                trigger_id=firing.trigger_id,
            )
            if firing.status == "pending" and self._live_reactive_config() is None:
                return
            reason = f"unexpected_error:{type(exc).__name__}"
            max_attempts = 1 if isinstance(exc, (ValidationError, json.JSONDecodeError)) else 5
            if rule is not None and firing.status in ("claimed", "pending"):
                result = DispatchResult("failed" if max_attempts == 1 else "retry", reason=reason)
                await run_coroutine_until_complete(
                    self._record_dispatch_result(firing, rule, config, result)
                    if firing.status == "claimed"
                    else self._record_pending_retry(firing, rule, config, reason, max_attempts=max_attempts),
                )
            elif firing.status in ("claimed", "pending"):
                update = store.mark_delivery_retry if firing.status == "claimed" else store.defer_pending_firing
                await self._run_store_update_safe(update, firing.id, reason, max_attempts=max_attempts)

    async def _skip_firing(
        self,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
        config: Config,
        reason: str,
    ) -> None:
        await run_coroutine_until_complete(
            self._record_dispatch_result(firing, rule, config, DispatchResult("skipped", reason=reason)),
        )

    async def _apply_pending_rejection(
        self,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
        config: Config,
        rejection: DispatchResult,
        *,
        default_skip_reason: str,
        default_retry_reason: str,
    ) -> None:
        if rejection.status == "skipped":
            await self._skip_firing(firing, rule, config, rejection.reason or default_skip_reason)
        else:
            await run_coroutine_until_complete(
                self._record_pending_retry(firing, rule, config, rejection.reason or default_retry_reason),
            )

    async def _record_pending_retry(
        self,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
        config: Config,
        reason: str,
        *,
        max_attempts: int = 5,
    ) -> RetryResult | None:
        """Defer before claim, project terminal failure, and return the committed disposition."""
        assert self._store is not None
        retry = await self._run_store_update_safe(
            self._store.defer_pending_firing,
            firing.id,
            reason,
            max_attempts=max_attempts,
        )
        if retry == "failed":
            self._project_firing_activity(firing, rule, config, "failed")
        return retry

    def _live_reactive_config(self) -> Config | None:
        """Return the live config while reactive triggers remain active and the process is not shutting down."""
        if self._process_shutting_down:
            return None
        config = self.config_provider()
        return config if config.triggers.is_reactive_active else None

    async def _check_pending_access(  # noqa: PLR0911 - stop before mutating after each awaited access check
        self,
        *,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
        config: Config,
        check_claim_guards: bool,
    ) -> bool:
        """Return True when policy, rule state, target/source access, and optional claim guards allow proceeding."""
        assert self._store is not None
        store = self._store
        if self._live_reactive_config() is None:
            return False
        if not rule.enabled or _is_rule_expired(rule, time.time()):
            await self._skip_firing(firing, rule, config, "disabled_or_expired")
            return False

        room_states: dict[str, RoomOwnerAccess] = {}
        target_bot = self.bots().get(rule.target.agent)
        target_rejection = await check_reactive_target_access(
            rule=rule,
            target_bot=target_bot,
            config=config,
            runtime_paths=self.runtime_paths,
            memberships=self.memberships,
            room_states=room_states,
        )
        if self._live_reactive_config() is None:
            return False
        if target_rejection is not None:
            await self._apply_pending_rejection(
                firing,
                rule,
                config,
                target_rejection,
                default_skip_reason="target_not_authorized",
                default_retry_reason="target_retry",
            )
            return False

        if check_claim_guards:
            guard_status = await asyncio.to_thread(
                store.can_claim_now,
                firing.id,
                policy_max_fires_per_hour=config.triggers.max_fires_per_hour,
            )
            if self._live_reactive_config() is None or guard_status == "missing":
                return False
            if guard_status != "ok":
                await self._skip_firing(firing, rule, config, guard_status)
                return False

        source_bot = target_bot if isinstance(rule.source, ExternalEventSourceSpec) else self._pick_bot_for_source(rule)
        source_rejection = await check_reactive_source_access(
            rule=rule,
            event=firing.event,
            source_bot=source_bot,
            config=config,
            runtime_paths=self.runtime_paths,
            memberships=self.memberships,
            known_room_states=room_states,
            event_sources=self.event_sources,
        )
        if self._live_reactive_config() is None:
            return False
        if source_rejection is not None:
            await self._apply_pending_rejection(
                firing,
                rule,
                config,
                source_rejection,
                default_skip_reason="source_not_authorized",
                default_retry_reason="source_retry",
            )
            return False
        return True

    async def _triage_and_claim_pending_firing(
        self,
        *,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
    ) -> tuple[bool, str | None]:
        """Validate policy/target/guards/source access, run optional triage, recheck config, and atomically claim."""
        assert self._store is not None
        store = self._store
        if (live_config := self._live_reactive_config()) is None or not await self._check_pending_access(
            firing=firing,
            rule=rule,
            config=live_config,
            check_claim_guards=True,
        ):
            return False, None

        triage_reason: str | None = None
        if rule.triage is not None:
            with judgment_observation(
                self._hook_bindings() if self._hook_bindings is not None else None,
                live_config,
                self.runtime_paths,
                owner=self,
                agent_name=rule.target.agent,
                room_id=rule.target.room_id,
                thread_id=rule.target.thread_id,
            ):
                outcome = await evaluate_triage(
                    rule,
                    firing.event,
                    config=live_config,
                    runtime_paths=self.runtime_paths,
                )
            if (live_config := self._live_reactive_config()) is None:
                return False, None
            if not outcome.act:
                failure = outcome.failure
                if outcome.retryable and failure is not None:
                    retry = await run_coroutine_until_complete(
                        self._record_pending_retry(firing, rule, live_config, failure),
                    )
                    if retry is not None:
                        logger.info(
                            "Reactive trigger triage deferred"
                            if retry == "retrying"
                            else "Reactive trigger triage exhausted",
                            firing_id=firing.id,
                            trigger_id=firing.trigger_id,
                            failure=failure,
                        )
                else:
                    await self._run_store_update_safe(store.mark_triaged_no, firing.id, failure or outcome.reason)
                return False, None
            triage_reason = outcome.reason
            if not await self._check_pending_access(
                firing=firing,
                rule=rule,
                config=live_config,
                check_claim_guards=False,
            ):
                return False, None

        if (live_config := self._live_reactive_config()) is None:
            return False, None
        claim_status = await asyncio.to_thread(
            store.claim_firing,
            firing.id,
            triage_reason=triage_reason,
            policy_max_fires_per_hour=live_config.triggers.max_fires_per_hour,
        )
        return claim_status == "claimed", triage_reason

    async def _record_dispatch_result(
        self,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
        config: Config,
        result: DispatchResult,
    ) -> None:
        """Persist a dispatch attempt and project only a committed terminal state."""
        assert self._store is not None
        store = self._store
        if result.status == "delivered" and result.matrix_event_id is not None:
            if not await self._run_store_update_safe(store.mark_delivered, firing.id, result.matrix_event_id):
                return
            settled = "delivered"
        elif result.status == "skipped":
            if not await self._run_store_update_safe(store.mark_skipped, firing.id, result.reason or "skipped"):
                return
            settled = "skipped"
        else:
            reason = "missing_matrix_event_id" if result.status == "delivered" else result.reason or result.status
            retry = await self._run_store_update_safe(
                store.mark_delivery_retry,
                firing.id,
                reason,
                max_attempts=1 if result.status == "failed" else 5,
            )
            if retry != "failed":
                return
            settled = "failed"
        self._project_firing_activity(
            firing,
            rule,
            config,
            settled,
            thread_id=result.thread_id,
            matrix_event_id=result.matrix_event_id,
        )

    def _project_firing_activity(
        self,
        firing: FiringRecord,
        rule: ReactiveTriggerRecord,
        config: Config,
        settled: Literal["delivered", "skipped", "failed"],
        *,
        thread_id: str | None = None,
        matrix_event_id: str | None = None,
    ) -> None:
        """Project a terminal firing that already committed to the ledger."""
        record_activity(
            config,
            self.runtime_paths,
            ActivityContext(
                rule.target.agent,
                rule.owner_user_id,
                rule.target.room_id,
                thread_id or (None if rule.target.thread_id == "origin" else rule.target.thread_id),
                matrix_event_id if settled == "delivered" else None,
            ),
            "reactive_trigger",
            (reactive_trigger_transaction_id(firing),),
            "completed" if settled == "delivered" else "failed",
            "Reactive trigger delivery",
            raw_status=settled,
        )

    async def _run_store_update_safe[Result](
        self,
        fn: Callable[..., Result],
        *args: object,
        shield: bool = False,
        **kwargs: object,
    ) -> Result | None:
        try:
            coro = asyncio.to_thread(fn, *args, **kwargs)
            return await (asyncio.shield(coro) if shield else coro)
        except _STORE_PERSIST_ERRORS:
            logger.warning(
                "Failed to persist reactive trigger update",
                operation=getattr(fn, "__name__", "store_update"),
                exc_info=True,
            )
            return None

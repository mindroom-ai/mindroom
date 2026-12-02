"""Schedule idle compaction and cache keep-warm from finished Matrix response turns."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from mindroom.ai_policy import entity_ai_policy_scope, with_ai_policy_scope
from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.budgets.pricing import model_prices, price_run_usage
from mindroom.config.models import resolve_prompt_cache_keep_warm
from mindroom.history.compaction import ConversationChangedError, SummaryBudgetExceededError
from mindroom.history.idle_compaction import (
    compact_idle_scope,
    fast_below_idle_threshold,
    idle_compaction_window,
    idle_policy_eligible,
    idle_session_blocked,
    latest_idle_answer,
    resolve_idle_compaction_threshold,
    resolve_idle_prompt_cache_policy,
)
from mindroom.history.idle_keep_warm import (
    cached_anchor_tokens,
    idle_keep_warm_window,
    keep_warm_idle_scope,
    keep_warm_ping_cap,
    keep_warm_policy_eligible,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.session_context import load_scope_session, scope_session_database_path
from mindroom.history.storage import redacted_scope_history_events, remove_history_of_redacted_events
from mindroom.history.summary_fork import has_fork_frame, warm_frame_key
from mindroom.history.types import HistoryScope
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.llm.request_identity import is_v2_stamp
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.providers import registry as provider_registry
from mindroom.thread_tags import RESOLVED_THREAD_TAG, ThreadTagsError, get_thread_tag_content, parse_thread_tag_record
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.compaction import CompactionCommitGuard
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import ResolvedHistorySettings
    from mindroom.llm.messages import Message
    from mindroom.llm.usage import HelperUsage
    from mindroom.message_target import MessageTarget

logger = get_logger(__name__)
_INITIAL_DELAY_SECONDS = 1.0
_TRANSIENT_RETRY_SECONDS = 1.0
_MAX_PING_ANCHORS = 512


class _CandidateKey(NamedTuple):
    entity_name: str
    execution_identity_key: str | None
    session_id: str


class _PingAnchor(NamedTuple):
    key: _CandidateKey
    answer_id: str
    request_identity: str
    cache_routing: str


def _ping_anchor(key: _CandidateKey, answer: Message | None) -> _PingAnchor | None:
    if answer is None:
        return None
    stamp, route = answer.meta.request_identity, answer.meta.cache_routing
    return (
        _PingAnchor(key, answer.id, stamp, route)
        if stamp and route and is_v2_stamp(stamp) and is_v2_stamp(route)
        else None
    )


@dataclass(frozen=True, slots=True)
class _PendingCandidate:
    target: MessageTarget
    requester_id: str | None
    wake_at: float
    retried: bool = False
    compaction_checked: bool = False


def _idle_log_context(key: _CandidateKey, candidate: _PendingCandidate, correlation_id: str) -> dict[str, str]:
    fields = {
        "agent_id": key.entity_name,
        "session_id": key.session_id,
        "requester_id": candidate.requester_id,
        "room_id": candidate.target.room_id,
        "thread_id": candidate.target.resolved_thread_id,
        "correlation_id": correlation_id,
        "kind": "idle_compaction",
    }
    return {name: value for name, value in fields.items() if value is not None}


def _enabled_history(config: Config, entity: str, *, threaded: bool) -> ResolvedHistorySettings | None:
    if entity not in config.agents and entity not in config.teams:
        return None
    history = config.resolve_scope(entity).history_settings
    if history.replays_whole_history and (
        history.idle_compaction_enabled or (threaded and resolve_prompt_cache_keep_warm(config, entity).enabled)
    ):
        return history
    return None


def _execution_identity_key(config: Config, entity: str, requester_id: str | None) -> str | None:
    # Only private agent histories partition the session store by requester. Teams and shared agents coalesce.
    agent = config.agents.get(entity)
    return requester_id if agent is not None and agent.private is not None else None


@dataclass
class IdleCompactionService:
    """Own the in-memory due queue and discard it on shutdown."""

    name = "idle_compaction"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bot_provider: Callable[[str], AgentBot | None]
    budget_monitor: BudgetMonitor | None
    clock: Callable[[], float] = time.time
    _pending: dict[_CandidateKey, _PendingCandidate] = field(default_factory=dict, init=False, repr=False)
    _ping_progress: OrderedDict[_PingAnchor, int | None] = field(default_factory=OrderedDict, init=False, repr=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _loop: SupervisedLoop = field(init=False, repr=False)
    _sleep_until: float | None = field(default=None, init=False, repr=False)
    _stopped: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Supervise the single idle worker."""
        self._loop = SupervisedLoop("idle_compaction_worker", self._run)

    def note_turn_finished(self, entity_name: str, target: MessageTarget, requester_id: str | None) -> None:
        """Coalesce finished turns without opening stores or resolving model overrides."""
        if self._stopped:
            return
        config = self.config_provider()
        if (history := _enabled_history(config, entity_name, threaded=not target.is_room_mode)) is None:
            return
        idle = history.compaction_config.idle
        key = _CandidateKey(entity_name, _execution_identity_key(config, entity_name, requester_id), target.session_id)
        # An override gives a provisional deadline. Otherwise the worker finds the route's deadline on its first wake.
        override = (
            idle.idle_seconds
            if idle is not None
            and (target.is_room_mode or not resolve_prompt_cache_keep_warm(config, entity_name).enabled)
            else None
        )
        wake_at = self.clock() + (override or _INITIAL_DELAY_SECONDS)
        self._pending[key] = _PendingCandidate(target, requester_id, wake_at)
        if self._sleep_until is None or wake_at < self._sleep_until:
            self._wake.set()

    async def sync(self, config: Config) -> None:
        """Recheck queued scopes and deadlines under a newly published config."""
        self._stopped = False
        now = self.clock()
        for key, candidate in self._pending.copy().items():
            if _enabled_history(config, key.entity_name, threaded=not candidate.target.is_room_mode) is None:
                del self._pending[key]
            else:
                self._pending[key] = replace(candidate, wake_at=now, compaction_checked=False, retried=False)
        self._loop.start()
        self._wake.set()

    async def stop(self) -> None:
        """Forget queued turns and cancel any active compaction."""
        self._stopped = True
        self._pending.clear()
        await self._loop.stop()
        self._ping_progress.clear()

    def _remember_ping(self, anchor: _PingAnchor, count: int | None) -> None:
        self._ping_progress[anchor] = count
        self._ping_progress.move_to_end(anchor)
        if len(self._ping_progress) > _MAX_PING_ANCHORS:
            self._ping_progress.popitem(last=False)

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            self._sleep_until = None
            if not self._pending:
                await self._wake.wait()
                continue
            key, candidate = min(self._pending.items(), key=lambda item: item[1].wake_at)
            if (delay := candidate.wake_at - self.clock()) <= 0:
                await self._process_candidate(key, candidate)
                continue
            self._sleep_until = candidate.wake_at
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=delay)

    async def _process_candidate(self, key: _CandidateKey, candidate: _PendingCandidate) -> None:
        correlation_id = f"idle-compact:{uuid4().hex}"
        log_context = _idle_log_context(key, candidate, correlation_id)
        with bound_log_context(**log_context), bind_llm_request_log_context(**log_context):
            try:
                await self._attempt(key, candidate, correlation_id)
            except ConversationChangedError:
                logger.debug("Idle compaction no longer eligible", entity=key.entity_name)
            except SummaryBudgetExceededError as exc:
                logger.warning(
                    "Idle compaction skipped",
                    kind="idle",
                    reason="summary_budget_exceeded",
                    entity=key.entity_name,
                    error=str(exc),
                )
            except Exception:
                logger.warning("Idle compaction failed", entity=key.entity_name, exc_info=True)
            finally:
                if self._pending.get(key) is candidate:
                    del self._pending[key]

    async def _attempt(self, key: _CandidateKey, candidate: _PendingCandidate, correlation_id: str) -> None:  # noqa: C901, PLR0911, PLR0912, PLR0915
        entity, session_id = key.entity_name, key.session_id
        target, requester_id = candidate.target, candidate.requester_id
        room, thread = target.room_id, target.resolved_thread_id
        config = self.config_provider()
        history = _enabled_history(config, entity, threaded=thread is not None)
        if (
            history is None
            or key.execution_identity_key != _execution_identity_key(config, entity, requester_id)
            or (bot := self.bot_provider(entity)) is None
            or (client := bot.client) is None
            or room not in client.rooms
        ):
            return
        paths = self.runtime_paths
        turn_model = resolve_turn_model(
            config,
            paths,
            ModelScope(entity, room, thread),
            TurnBudget(self.budget_monitor, requester_id, log_fallback=False),
        )
        model_name = turn_model.model_name
        idle = history.compaction_config.idle
        policy = resolve_idle_prompt_cache_policy(config, model_name)
        keep_warm_cfg = resolve_prompt_cache_keep_warm(config, entity)
        model_config = config.models.get(model_name)
        effective_cap = keep_warm_ping_cap(keep_warm_cfg, model_config)
        compaction_active = (
            idle is not None
            and history.idle_compaction_enabled
            and not candidate.compaction_checked
            and idle_policy_eligible(policy, idle.idle_seconds)
        )
        keep_warm_active = (
            keep_warm_cfg.enabled and thread is not None and keep_warm_policy_eligible(policy) and effective_cap > 0
        )
        if not (compaction_active or keep_warm_active):
            return
        scope = HistoryScope("team" if entity in config.teams else "agent", entity)
        identity = bot.tool_runtime_support.build_execution_identity(target=target, user_id=requester_id)

        def load_warm_session() -> ScopeSessionContext | None:
            path = scope_session_database_path(
                scope=scope,
                config=config,
                runtime_paths=paths,
                execution_identity=identity,
            )
            # No SQLite (including the journal) without a frame for this exact store and scope.
            if not has_fork_frame(warm_frame_key(path, scope, session_id)):
                return None
            return load_scope_session(scope, session_id, paths, config, identity)

        context = await run_blocking_until_complete(load_warm_session)
        if context is None or (session := context.session) is None or idle_session_blocked(session):
            return
        runs = scope_visible_runs(session)
        now = self.clock()
        compaction_window = (
            idle_compaction_window(
                session.updated_at,
                runs,
                policy=policy,
                idle_seconds_override=idle.idle_seconds,
                now=now,
            )
            if compaction_active and idle is not None
            else None
        )
        answer = latest_idle_answer(runs)
        anchor = _ping_anchor(key, answer)
        pings_sent = self._ping_progress.get(anchor, 0) if anchor is not None else None
        if anchor is not None and anchor in self._ping_progress:
            self._ping_progress.move_to_end(anchor)
        keep_warm_window = (
            idle_keep_warm_window(session.updated_at, runs, policy=policy, now=now)
            if keep_warm_active
            and pings_sent is not None
            and pings_sent < effective_cap
            and answer is not None
            and cached_anchor_tokens(answer) >= keep_warm_cfg.min_tokens
            else None
        )
        # A ping cannot precede compaction, even with an explicit idle delay.
        window = compaction_window or keep_warm_window
        if window is None or self._pending.get(key) is not candidate:
            return

        def schedule(update: _PendingCandidate) -> None:
            if self._pending.get(key) is candidate:
                self._pending[key] = update

        fire_at, warm_expires_at = window
        if fire_at > now:
            schedule(replace(candidate, wake_at=fire_at))
            return

        def retry() -> None:
            wake_at = self.clock() + _TRANSIENT_RETRY_SECONDS
            if not candidate.retried and wake_at < warm_expires_at:
                schedule(replace(candidate, wake_at=wake_at, retried=True))

        blockers = bot.idle_blocker(room, thread)
        sync_blocked, journal_blocked = blockers
        if sync_blocked() or bot.is_conversation_busy(room, thread) or await journal_blocked():
            retry()
            return
        redactions = partial(bot.redacted_history_events_for_room, room)
        if compaction_window is not None:
            if await remove_history_of_redacted_events(context.storage, session, redactions):
                runs = scope_visible_runs(session)
                anchor = _ping_anchor(key, latest_idle_answer(runs))
                keep_warm_window = None
        elif await redacted_scope_history_events(context.storage, session, redactions):
            return
        inputs = resolve_history_preparation_inputs(
            config=config,
            history_settings=history,
            active_model_name=model_name,
            active_context_window=turn_model.context_window,
        )
        threshold = (
            resolve_idle_compaction_threshold(inputs.execution_plan, idle)
            if compaction_window is not None and idle is not None
            else None
        )
        if not runs or (
            threshold is not None
            and fast_below_idle_threshold(runs, model_config=model_config, idle_threshold=threshold)
        ):
            threshold = None
        if threshold is None:
            if keep_warm_window is None:
                return
            if keep_warm_window[0] > self.clock():
                schedule(replace(candidate, wake_at=keep_warm_window[0], compaction_checked=True, retried=False))
                return
        if thread is not None:
            try:
                content = await get_thread_tag_content(client, room, thread, RESOLVED_THREAD_TAG)
            except ThreadTagsError:
                retry()
                return
            if parse_thread_tag_record(RESOLVED_THREAD_TAG, content) is not None:
                return

        def before_request() -> None:
            if (
                self._stopped
                or self._pending.get(key) is not candidate
                or self.config_provider() is not config
                or sync_blocked()
            ):
                raise ConversationChangedError

        def check_compaction_allowed() -> None:
            before_request()
            current = config.resolve_scope(entity).history_settings
            if not (current.idle_compaction_enabled and current.replays_whole_history):
                raise ConversationChangedError

        if self.clock() >= warm_expires_at:
            if threshold is not None:
                logger.info(
                    "Idle compaction skipped",
                    kind="idle",
                    reason="cache_cold",
                    scope=scope.key,
                    session_id=session_id,
                    model_name=model_name,
                    threshold_tokens=threshold,
                )
            return
        before_request()
        tool_context = bot.tool_runtime_support.build_turn_context(
            target,
            user_id=requester_id,
            active_model_name=model_name,
            turn_id=correlation_id,
        )

        def on_usage(usage: HelperUsage) -> None:
            if self.budget_monitor is not None:
                amount, unknown, _ = price_run_usage(
                    usage.metrics,
                    usage.provider_calls,
                    model_provider=usage.provider,
                    model_id=usage.model,
                    prices=model_prices(self.config_provider()),
                )
                self.budget_monitor.response_finished(
                    requester_id,
                    None if unknown else amount,
                    datetime.fromtimestamp(usage.created_at, tz=UTC),
                )

        @with_ai_policy_scope(lambda **_: entity_ai_policy_scope(config, entity))
        async def run_idle_work(guard: CompactionCommitGuard) -> None:
            model = await asyncio.to_thread(
                provider_registry.build_model_provider,
                config,
                paths,
                model_name,
                execution_identity=identity,
                purpose="chat",
            )
            with tool_runtime_context(tool_context):
                if threshold is not None:
                    dispatched = False

                    def before_compaction() -> None:
                        nonlocal dispatched
                        check_compaction_allowed()
                        dispatched = True
                        if anchor is not None:
                            self._remember_ping(anchor, None)

                    outcome = await compact_idle_scope(
                        context,
                        inputs,
                        model,
                        config,
                        idle_threshold=threshold,
                        guard_commit=guard,
                        before_request=before_compaction,
                        clock=self.clock,
                    )
                    if dispatched or outcome is not None:
                        return
                if keep_warm_window is None:
                    return
                if keep_warm_window[0] > self.clock():
                    schedule(replace(candidate, wake_at=keep_warm_window[0], compaction_checked=True, retried=False))
                    return
                assert anchor is not None
                assert pings_sent is not None
                sent = False
                refreshed = None

                def before_ping() -> None:
                    nonlocal sent
                    before_request()
                    sent = True

                try:
                    refreshed = await keep_warm_idle_scope(
                        context,
                        inputs,
                        model,
                        config,
                        runtime_paths=paths,
                        runs=runs,
                        answer_id=anchor.answer_id,
                        min_tokens=keep_warm_cfg.min_tokens,
                        requester_id=requester_id,
                        before_request=before_ping,
                        can_touch=lambda: not self._stopped,
                        clock=self.clock,
                        on_usage=on_usage,
                    )
                finally:
                    if refreshed is not None or sent:
                        # sync() and fixed replies may requeue this same answer while its ping is in flight.
                        self._remember_ping(anchor, pings_sent + 1 if refreshed else None)
                if (
                    refreshed
                    and pings_sent + 1 < effective_cap
                    and (
                        next_window := idle_keep_warm_window(session.updated_at, runs, policy=policy, now=self.clock())
                    )
                ):
                    schedule(replace(candidate, wake_at=next_window[0], compaction_checked=True, retried=False))

        await bot.run_idle_compaction(
            target,
            blockers,
            run_idle_work,
            before_request=check_compaction_allowed,
            activity_error=ConversationChangedError,
        )

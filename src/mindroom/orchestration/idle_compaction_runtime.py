"""Schedule idle compaction from finished Matrix response turns."""

from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, NamedTuple
from uuid import uuid4

from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.budgets.monitor import budget_allows_model_fallback, budget_fallback_model, budget_model
from mindroom.history.compaction import ConversationChangedError
from mindroom.history.idle_compaction import (
    compact_idle_scope,
    fast_below_idle_threshold,
    idle_compaction_window,
    idle_policy_eligible,
    idle_scheduled_history_limit,
    idle_session_blocked,
    latest_idle_answer,
    resolve_idle_compaction_threshold,
    resolve_idle_prompt_cache_policy,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.session_context import load_scope_session, scope_session_storage_identity
from mindroom.history.storage import remove_history_of_redacted_events
from mindroom.history.summarizer import load_summarizer
from mindroom.history.summary_call import SummaryBudgetExceededError
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import has_fork_frame, warm_frame_key
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.providers import registry as provider_registry
from mindroom.thread_tags import RESOLVED_THREAD_TAG, ThreadTagsError, get_thread_tag_content, parse_thread_tag_record
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.summarizer import Summarizer
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.types import ResolvedHistorySettings
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.message_target import MessageTarget
    from mindroom.response_admission import ResponseAdmissionGate

__all__ = ["IdleCompactionService"]

logger = get_logger(__name__)
_INITIAL_DELAY_SECONDS = 1.0
_COLD_QUIET_SECONDS = 60
_SHORT_WARM_TIMEOUT_SECONDS = 60.0
_TRANSIENT_RETRY_SECONDS = 1.0
_REPLACEMENT_CANCELLATION = "idle_compaction_replacement"


type _Work = Literal["warm", "long_warm", "cold"]


class _CandidateKey(NamedTuple):
    entity_name: str
    execution_identity_key: str | None
    session_id: str


@dataclass(frozen=True, slots=True)
class _PendingCandidate:
    target: MessageTarget
    requester_id: str | None
    wake_at: float
    finished_at: float
    work: _Work
    retried: bool = False


def _idle_log_context(key: _CandidateKey, candidate: _PendingCandidate, correlation_id: str) -> dict[str, str]:
    fields = {
        "agent_id": key.entity_name,
        "session_id": key.session_id,
        "room_id": candidate.target.room_id,
        "thread_id": candidate.target.resolved_thread_id,
        "correlation_id": correlation_id,
        "kind": "idle_compaction",
    }
    return {name: value for name, value in fields.items() if value is not None}


def _enabled_history(config: Config, entity: str) -> ResolvedHistorySettings | None:
    if entity not in config.agents and entity not in config.teams:
        return None
    history = config.resolve_scope(entity).history_settings
    return history if history.idle_compaction_enabled and history.replays_whole_history else None


def _execution_identity_key(config: Config, entity: str, requester_id: str | None) -> str | None:
    # Only private agent histories partition the session store by requester. Teams and shared agents coalesce.
    agent = config.agents.get(entity)
    return requester_id if agent is not None and agent.private is not None else None


def _idle_timeout_seconds(history: ResolvedHistorySettings) -> float:
    compaction = history.compaction_config
    assert compaction.idle is not None
    return min(compaction.idle.timeout_seconds, compaction.timeout_seconds)


def _warm_work(history: ResolvedHistorySettings) -> _Work:
    return "long_warm" if _idle_timeout_seconds(history) > _SHORT_WARM_TIMEOUT_SECONDS else "warm"


def _cancel(task: asyncio.Task[None], message: str | None = None) -> None:
    # A commit already handed to storage must drain; don't repeatedly cancel its cleanup.
    if not task.cancelling():
        task.cancel(message)


@dataclass
class IdleCompactionService:
    """Own the in-memory due queue and discard it on shutdown."""

    name = "idle_compaction"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bot_provider: Callable[[str], AgentBot | None]
    budget_monitor: BudgetMonitor | None
    admission: ResponseAdmissionGate
    clock: Callable[[], float] = time.time
    plugin_generation: Callable[[], object] = lambda: None
    _pending: dict[_CandidateKey, _PendingCandidate] = field(default_factory=dict, init=False, repr=False)
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _loop: SupervisedLoop = field(init=False, repr=False)
    _sleep_until: float | None = field(default=None, init=False, repr=False)
    _stopped: bool = field(default=False, init=False, repr=False)
    _long_attempt: tuple[_CandidateKey, asyncio.Task[None]] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Supervise the single idle worker."""
        self._loop = SupervisedLoop("idle_compaction_worker", self._run)

    def note_turn_finished(self, entity_name: str, target: MessageTarget, requester_id: str | None) -> None:
        """Coalesce finished turns without opening stores or resolving model overrides."""
        if self._stopped:
            return
        config = self.config_provider()
        if (history := _enabled_history(config, entity_name)) is None:
            return
        idle = history.compaction_config.idle
        assert idle is not None
        key = _CandidateKey(entity_name, _execution_identity_key(config, entity_name, requester_id), target.session_id)
        # An override gives a provisional deadline. Otherwise the worker finds the route's deadline on its first wake.
        now = self.clock()
        wake_at = now + (idle.idle_seconds or _INITIAL_DELAY_SECONDS)
        self._pending[key] = _PendingCandidate(target, requester_id, wake_at, now, work=_warm_work(history))
        if self._sleep_until is None or wake_at < self._sleep_until:
            self._wake.set()

    async def sync(self, config: Config) -> None:
        """Recheck queued scopes and deadlines under a newly published config."""
        if self._stopped:
            return
        for key, candidate in self._pending.copy().items():
            self._queue_recheck(key, candidate, config)
        await self._stop_long_task(_REPLACEMENT_CANCELLATION)
        if not self._stopped:
            self._loop.start()
            self._wake.set()

    def preempt_for_replacement(self) -> None:
        """Interrupt long work for this replacement, without waiting for provider cleanup."""
        if self._long_attempt is not None:
            _cancel(self._long_attempt[1], _REPLACEMENT_CANCELLATION)

    def bot_state_changed(self) -> None:
        """Wake parked work on first sync or permanent startup failure."""
        self._wake.set()

    def begin_shutdown(self) -> None:
        """Fence new idle work before API grace, cancelling long work without interrupting handed-off writes."""
        self._stopped = True
        self._pending.clear()
        if self._long_attempt is not None:
            _cancel(self._long_attempt[1])

    async def stop(self) -> None:
        """Drain idle work and stop the queue worker."""
        self.begin_shutdown()
        await self._stop_long_task()
        await self._loop.stop()

    async def _stop_long_task(self, message: str | None = None) -> None:
        if self._long_attempt is not None:
            _, task = self._long_attempt
            _cancel(task, message)
            await asyncio.gather(task, return_exceptions=True)

    def _long_task_finished(self, _task: asyncio.Task[None]) -> None:
        self._long_attempt = None
        self._wake.set()

    def _queue_recheck(self, key: _CandidateKey, candidate: _PendingCandidate, config: Config) -> None:
        if (history := _enabled_history(config, key.entity_name)) is None:
            if self._pending.get(key) is candidate:
                del self._pending[key]
            return
        updated = replace(candidate, wake_at=self.clock(), work=_warm_work(history), retried=False)
        self._reschedule(key, candidate, updated)

    def _reschedule(self, key: _CandidateKey, candidate: _PendingCandidate, updated: _PendingCandidate) -> None:
        if not self._stopped and self._pending.get(key, candidate) is candidate:
            self._pending[key] = updated

    def _awaiting_first_sync(self, entity: str) -> bool:
        bot = self.bot_provider(entity)
        return bot is not None and not (bot.running and bot.first_sync_complete)

    async def _run(self) -> None:
        while True:
            await self.admission.wait_for_idle_work()
            self._wake.clear()
            self._sleep_until = None
            due = min(
                (
                    (key, candidate)
                    for key, candidate in self._pending.items()
                    if not self._awaiting_first_sync(key.entity_name)
                    and (self._long_attempt is None or (candidate.work == "warm" and key != self._long_attempt[0]))
                ),
                key=lambda item: item[1].wake_at,
                default=None,
            )
            if due is None:
                await self._wake.wait()
                continue
            key, candidate = due
            if (delay := candidate.wake_at - self.clock()) <= 0:
                if candidate.work != "warm":
                    task = asyncio.create_task(self._process_candidate(key, candidate), name="idle_compaction_long")
                    self._long_attempt = key, task
                    task.add_done_callback(self._long_task_finished)
                else:
                    await self._process_candidate(key, candidate)
                continue
            self._sleep_until = candidate.wake_at
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=delay)

    def _is_published(self, config: Config, generation: object) -> bool:
        return self.config_provider() is config and self.plugin_generation() is generation

    def _retire_undispatched(
        self,
        key: _CandidateKey,
        candidate: _PendingCandidate,
        config: Config,
        generation: object,
    ) -> None:
        if self._pending.get(key) is not candidate:
            return
        if not self._is_published(config, generation):
            self._queue_recheck(key, candidate, self.config_provider())
        elif self.admission.can_start_idle_work and not self._awaiting_first_sync(key.entity_name):
            del self._pending[key]

    async def _process_candidate(self, key: _CandidateKey, candidate: _PendingCandidate) -> None:
        if self._pending.get(key) is not candidate:
            return
        config, generation = self.config_provider(), self.plugin_generation()
        committed = False

        def mark_committed() -> None:
            nonlocal committed
            committed = True

        correlation_id = f"idle-compact:{uuid4().hex}"
        log_context = _idle_log_context(key, candidate, correlation_id)
        with bound_log_context(**log_context), bind_llm_request_log_context(**log_context), ExitStack() as owner_logs:
            try:
                await self._attempt(key, candidate, config, generation, correlation_id, owner_logs, mark_committed)
            except asyncio.CancelledError as exc:
                if not committed and exc.args == (_REPLACEMENT_CANCELLATION,):
                    self._queue_recheck(key, candidate, self.config_provider())
                raise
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
                self._retire_undispatched(key, candidate, config, generation)

    async def _attempt(  # noqa: C901, PLR0911, PLR0912, PLR0915
        self,
        key: _CandidateKey,
        candidate: _PendingCandidate,
        config: Config,
        generation: object,
        correlation_id: str,
        owner_logs: ExitStack,
        mark_committed: Callable[[], None],
    ) -> None:
        entity, session_id = key.entity_name, key.session_id
        target, requester_id = candidate.target, candidate.requester_id
        room, thread = target.room_id, target.resolved_thread_id
        history = _enabled_history(config, entity)
        if (
            history is None
            or key.execution_identity_key != _execution_identity_key(config, entity, requester_id)
            or (bot := self.bot_provider(entity)) is None
            or (client := bot.client) is None
            or room not in client.rooms
        ):
            return
        paths = self.runtime_paths
        requested = resolve_turn_model(config, paths, ModelScope(entity, room, thread), None).model_name
        idle = history.compaction_config.idle
        assert idle is not None
        private = entity in config.agents and config.agents[entity].private is not None
        model_name = (
            budget_model(config, paths, self.budget_monitor, requester_id, requested, log_fallback=False)
            if private
            else requested
        )
        policy = resolve_idle_prompt_cache_policy(config, model_name)
        # A shared scope's fallback could be warm even if its requested route cannot be.
        if (
            not idle.allow_cold
            and not idle_policy_eligible(policy, idle.idle_seconds)
            and (
                private
                or (fallback := budget_fallback_model(config, self.budget_monitor, requested)) is None
                or not idle_policy_eligible(resolve_idle_prompt_cache_policy(config, fallback), idle.idle_seconds)
            )
        ):
            return
        scope = HistoryScope("team" if entity in config.teams else "agent", entity)
        storage_execution_identity = (
            bot.tool_runtime_support.build_execution_identity(target=target, user_id=requester_id) if private else None
        )

        def load_idle_session() -> ScopeSessionContext | None:
            if not idle.allow_cold:
                storage_identity = scope_session_storage_identity(
                    scope=scope,
                    config=config,
                    runtime_paths=paths,
                    execution_identity=storage_execution_identity,
                )
                # Don't load history just to discover an absent frame on a warm-only route.
                if storage_identity is None or not has_fork_frame(warm_frame_key(storage_identity, scope, session_id)):
                    return None
            return load_scope_session(scope, session_id, paths, config, storage_execution_identity)

        context = await run_blocking_until_complete(load_idle_session)
        if context is None or (session := context.session) is None or idle_session_blocked(session):
            return
        runs = scope_visible_runs(session)
        anchor = latest_idle_answer(runs)
        if anchor is None or (private and anchor[1] != requester_id):
            return  # Never bind a private store to another user's execution identity.
        answer_run_id, owner, _ = anchor
        scheduled_limit = idle_scheduled_history_limit(runs, answer_run_id)
        if scheduled_limit == 0:
            return
        # Keep the stored owner bound through the caller's failure logs.
        if owner is not None:
            owner_logs.enter_context(bound_log_context(requester_id=owner))
            owner_logs.enter_context(bind_llm_request_log_context(requester_id=owner))
        if not private:
            model_name = budget_model(config, paths, self.budget_monitor, owner, requested, log_fallback=False)
            policy = resolve_idle_prompt_cache_policy(config, model_name)
        inputs = resolve_history_preparation_inputs(
            config=config,
            history_settings=history,
            active_model_name=model_name,
        )
        plan = replace(
            inputs.execution_plan,
            compaction_timeout_seconds=_idle_timeout_seconds(history),
        )
        inputs = replace(inputs, execution_plan=plan)
        cold = candidate.work == "cold"
        now = self.clock()
        if cold and not idle.allow_cold:
            return
        cold_at = max(candidate.finished_at, session.updated_at) + (idle.idle_seconds or _COLD_QUIET_SECONDS)

        def reschedule(updated: _PendingCandidate) -> None:
            current = self.config_provider()
            if current is config:
                self._reschedule(key, candidate, updated)
            else:
                self._queue_recheck(key, candidate, current)

        def queue_cold() -> None:
            if (current := self.config_provider()) is not config:
                self._queue_recheck(key, candidate, current)
            elif idle.allow_cold:
                reschedule(replace(candidate, wake_at=cold_at, work="cold"))

        warm_threshold, warm_expires_at = None, None
        fire_at = cold_at
        if not cold:
            warm_threshold = resolve_idle_compaction_threshold(plan, idle)
            window = (
                idle_compaction_window(
                    session.updated_at,
                    runs,
                    policy=policy,
                    idle_seconds_override=idle.idle_seconds,
                    now=now,
                )
                if warm_threshold is not None
                and (
                    not idle.allow_cold
                    or (
                        scheduled_limit is None
                        and has_fork_frame(warm_frame_key(context.storage.identity_key, scope, session_id))
                    )
                )
                else None
            )
            if window is None:
                queue_cold()
                return
            fire_at, warm_expires_at = window
        if fire_at > now:
            reschedule(replace(candidate, wake_at=fire_at))
            return

        def retry() -> None:
            wake_at = self.clock() + _TRANSIENT_RETRY_SECONDS
            if not candidate.retried and (warm_expires_at is None or wake_at < warm_expires_at):
                reschedule(replace(candidate, wake_at=wake_at, retried=True))

        sync_blocked, journal_blocked = bot.idle_blocker(room, thread)
        if sync_blocked() or bot.is_conversation_busy(room, thread) or await journal_blocked():
            retry()
            return
        model_config = config.models.get(model_name)

        def below_warm_threshold(visible: Sequence[AnyRunRecord]) -> bool:
            return warm_threshold is not None and fast_below_idle_threshold(
                visible,
                model_config=model_config,
                idle_threshold=warm_threshold,
            )

        if below_warm_threshold(runs):
            return
        if thread is not None:
            try:
                content = await get_thread_tag_content(client, room, thread, RESOLVED_THREAD_TAG)
            except ThreadTagsError:
                retry()
                return
            if parse_thread_tag_record(RESOLVED_THREAD_TAG, content) is not None:
                return

        task = asyncio.current_task()
        assert task is not None

        def before_request() -> None:
            # The provider is bound to this config, including its AI policy and model destination.
            if (
                self._stopped
                or task.cancelling()
                or self.bot_provider(entity) is not bot
                or not bot.running
                or not bot.first_sync_complete
                or not bot.accepting_work
                or (candidate.work != "warm" and sync_blocked())
                or self._pending.get(key, candidate) is not candidate
                or not self._is_published(config, generation)
                or _enabled_history(config, entity) is None
            ):
                raise ConversationChangedError
            if cold and not budget_allows_model_fallback(
                config,
                config,
                paths,
                self.budget_monitor,
                owner,
                plan.compaction_model_name,
            ):
                raise ConversationChangedError

        def dispatch() -> None:
            before_request()
            # Only an actual send transfers ownership; subsequent chunks have nothing to dequeue.
            self._pending.pop(key, None)

        def warm_expired() -> bool:
            if warm_expires_at is None or self.clock() < warm_expires_at:
                return False
            logger.info(
                "Idle compaction skipped",
                kind="idle",
                reason="cache_cold",
                scope=scope.key,
                session_id=session_id,
                model_name=model_name,
                threshold_tokens=warm_threshold,
            )
            return True

        before_request()
        tool_context = bot.tool_runtime_support.build_turn_context(
            target,
            user_id=owner,
            active_model_name=model_name,
            turn_id=correlation_id,
        )
        redactions = partial(bot.redacted_history_events_for_room, room)

        async def cold_summarizer(on_usage: SummaryUsageRecorder) -> Summarizer:
            before_request()
            summarizer = await asyncio.to_thread(
                load_summarizer,
                replace(plan, compaction_fallbacks=()),
                history,
                config=config,
                runtime_paths=paths,
                session_id=session_id,
                scope=scope,
                execution_identity=tool_context.execution_identity,
                on_usage=on_usage,
            )
            return replace(summarizer, before_request=before_request)

        with entity_ai_policy_scope(config, entity):
            model = await provider_registry.abuild_model_provider(
                config,
                paths,
                model_name,
                execution_identity=tool_context.execution_identity,
                purpose="chat",
            )

            async def locked_compact() -> bool:
                # Re-check sync_blocked() after awaiting journal_blocked() in case a blocker appeared during the await.
                if sync_blocked() or await journal_blocked() or sync_blocked():
                    return True
                before_request()
                if warm_expired():
                    queue_cold()
                    return False
                reloaded = await run_blocking_until_complete(context.storage.load_session, session_id)
                if reloaded is None or idle_session_blocked(reloaded):
                    return False
                if latest_idle_answer(scope_visible_runs(reloaded)) != anchor:
                    return False
                if await remove_history_of_redacted_events(context.storage, reloaded, redactions):
                    visible_runs = scope_visible_runs(reloaded)
                    if latest_idle_answer(visible_runs) != anchor or below_warm_threshold(visible_runs):
                        return False
                with tool_runtime_context(tool_context):
                    result = await compact_idle_scope(
                        context=replace(context, session=reloaded),
                        inputs=inputs,
                        model=model,
                        config=config,
                        idle_threshold=warm_threshold,
                        cold_summarizer=cold_summarizer if cold else None,
                        before_request=before_request,
                        on_dispatch=dispatch,
                        on_commit=mark_committed,
                        clock=self.clock,
                    )
                if result == "warm_miss":
                    queue_cold()
                return False

            if not self.admission.can_start_idle_work:
                return
            ran, should_retry = await bot.try_run_locked(
                target,
                locked_compact,
                preempt=partial(_cancel, task) if candidate.work != "warm" else None,
            )
        if not ran or should_retry:
            retry()

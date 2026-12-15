"""Schedule idle compaction and cache keep-warm from finished Matrix response turns."""

from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.budgets.monitor import budget_fallback_model, budget_model
from mindroom.budgets.pricing import model_prices
from mindroom.config.models import resolve_prompt_cache_keep_warm
from mindroom.history.compaction import ConversationChangedError
from mindroom.history.idle_compaction import (
    compact_idle_scope,
    fast_below_idle_threshold,
    idle_session_blocked,
    latest_idle_answer,
    resolve_idle_compaction_threshold,
    resolve_idle_prompt_cache_policy,
)
from mindroom.history.idle_keep_warm import keep_warm_idle_scope
from mindroom.history.idle_policy import (
    idle_policy_eligible,
    plan_idle_action,
    refresh_budget,
    same_replay_config,
    supports_refresh,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.session_context import load_scope_session, scope_session_storage_identity
from mindroom.history.storage import redacted_scope_history_events, remove_history_of_redacted_events
from mindroom.history.summary_call import SummaryBudgetExceededError
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import has_fork_frame, invalidate_warm_leases, lookup_warm_lease, warm_frame_key
from mindroom.llm.request_context import (
    bind_llm_request_log_context,
    current_llm_request_log_context,
    new_llm_request_log_context,
)
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.providers import registry as provider_registry
from mindroom.providers.credentials import prompt_cache_credential_version
from mindroom.providers.identity import model_identity
from mindroom.session_ids import create_session_id
from mindroom.thread_tags import RESOLVED_THREAD_TAG, ThreadTagsError, get_thread_tag_content, parse_thread_tag_record
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_model import ModelScope, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import HistoryPreparationInputs, ResolvedHistorySettings
    from mindroom.history.warm_frames import WarmCacheLease
    from mindroom.llm.provider import ModelProvider
    from mindroom.message_target import MessageTarget

__all__ = ["IdleCompactionService"]

logger = get_logger(__name__)
_INITIAL_DELAY_SECONDS = 1.0
_TRANSIENT_RETRY_SECONDS = 1.0
_KEEP_WARM_LOG_KIND = "prompt_cache_keep_warm"


class _CandidateKey(NamedTuple):
    entity_name: str
    execution_identity_key: str | None
    session_id: str


@dataclass(frozen=True, slots=True)
class _PendingCandidate:
    target: MessageTarget
    requester_id: str | None
    wake_at: float
    retried: bool = False
    compaction_checked: bool = False


def _idle_log_context(key: _CandidateKey, target: MessageTarget, correlation_id: str) -> dict[str, str | None]:
    return {
        "agent_id": key.entity_name,
        "session_id": key.session_id,
        "room_id": target.room_id,
        "thread_id": target.resolved_thread_id,
        "correlation_id": correlation_id,
        "kind": "idle_compaction",
    }


def _keep_warm_target(target: MessageTarget) -> bool:
    """Only real Matrix thread sessions are eligible, not a child session using a parent's delivery target."""
    thread = target.resolved_thread_id
    return thread is not None and target.session_id == create_session_id(target.room_id, thread)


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
        threaded = _keep_warm_target(target)
        if (history := _enabled_history(config, entity_name, threaded=threaded)) is None:
            return
        idle = history.compaction_config.idle
        key = _CandidateKey(entity_name, _execution_identity_key(config, entity_name, requester_id), target.session_id)
        # An override gives a provisional deadline. Otherwise the worker finds the route's deadline on its first wake.
        delay = _INITIAL_DELAY_SECONDS
        if (
            idle
            and idle.idle_seconds
            and not (threaded and resolve_prompt_cache_keep_warm(config, entity_name).enabled)
        ):
            delay = idle.idle_seconds
        wake_at = self.clock() + delay
        self._pending[key] = _PendingCandidate(target, requester_id, wake_at)
        if self._sleep_until is None or wake_at < self._sleep_until:
            self._wake.set()

    def on_config_published(self, previous: Config, config: Config, *, plugins_changed: bool) -> None:
        """Invalidate opportunities before reloaded prompt or tool settings can race an idle send."""
        if plugins_changed or not same_replay_config(previous, config):
            invalidate_warm_leases()

    async def sync(self, config: Config) -> None:
        """Recheck queued scopes and deadlines under a newly published config."""
        self._stopped = False
        now = self.clock()
        self._pending = {
            key: replace(candidate, wake_at=now, compaction_checked=False, retried=False)
            for key, candidate in self._pending.items()
            if _enabled_history(config, key.entity_name, threaded=_keep_warm_target(candidate.target)) is not None
        }
        self._loop.start()
        self._wake.set()

    async def stop(self) -> None:
        """Forget queued turns and cancel any active compaction."""
        self._stopped = True
        self._pending.clear()
        await self._loop.stop()
        invalidate_warm_leases()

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
        fields = _idle_log_context(key, candidate.target, correlation_id)
        with bound_log_context(**fields), new_llm_request_log_context(**fields), ExitStack() as attempt_logs:
            try:
                await self._attempt(key, candidate, correlation_id, attempt_logs)
            except Exception as exc:
                refreshing = current_llm_request_log_context().get("kind") == _KEEP_WARM_LOG_KIND
                if isinstance(exc, ConversationChangedError):
                    event = (
                        "Prompt cache keep-warm no longer eligible"
                        if refreshing
                        else "Idle compaction no longer eligible"
                    )
                    logger.debug(event, entity=key.entity_name)
                elif not refreshing and isinstance(exc, SummaryBudgetExceededError):
                    logger.warning(
                        "Idle compaction skipped",
                        kind="idle",
                        reason="summary_budget_exceeded",
                        entity=key.entity_name,
                        error=str(exc),
                    )
                else:
                    event = "Prompt cache keep-warm failed" if refreshing else "Idle compaction failed"
                    logger.warning(event, entity=key.entity_name, exc_info=True)
            finally:
                if self._pending.get(key) is candidate:
                    del self._pending[key]

    def _notify_budget(self, payer: str | None, cost: float | None, at: float) -> None:
        if self.budget_monitor is not None:
            self.budget_monitor.response_finished(payer, cost, datetime.fromtimestamp(at, tz=UTC))

    async def _dispatch_compaction(
        self,
        context: ScopeSessionContext,
        inputs: HistoryPreparationInputs,
        model: ModelProvider,
        config: Config,
        threshold: int,
        check_current: Callable[[], None],
        lease: WarmCacheLease | None,
    ) -> bool:
        """Return true if compaction consumed the turn's opportunity, even if its write failed."""
        dispatched = False

        def reserve() -> None:
            nonlocal dispatched
            dispatched = True
            if lease is not None:
                lease.stopped = True

        result = await compact_idle_scope(
            context,
            inputs,
            model,
            config,
            idle_threshold=threshold,
            before_request=check_current,
            on_dispatch=reserve,
            clock=self.clock,
        )
        return dispatched or result is not None

    async def _attempt(  # noqa: C901, PLR0911, PLR0912, PLR0915 - coordinate one candidate and its race checks
        self,
        key: _CandidateKey,
        candidate: _PendingCandidate,
        turn_id: str,
        attempt_logs: ExitStack,
    ) -> None:
        entity, session_id = key.entity_name, key.session_id
        target, requester_id = candidate.target, candidate.requester_id
        room, thread = target.room_id, target.resolved_thread_id
        config = self.config_provider()
        threaded = _keep_warm_target(target)
        history = _enabled_history(config, entity, threaded=threaded)
        bot = self.bot_provider(entity)
        if (
            history is None
            or key.execution_identity_key != _execution_identity_key(config, entity, requester_id)
            or bot is None
            or (client := bot.client) is None
            or room not in client.rooms
        ):
            return
        keep = resolve_prompt_cache_keep_warm(config, entity) if threaded else None
        idle = history.compaction_config.idle if history.idle_compaction_enabled else None
        idle = idle.model_copy() if idle is not None else None

        def bind_refresh_logs() -> None:
            # Keep the selected action bound through errors handled by _process_candidate.
            attempt_logs.enter_context(bound_log_context(kind=_KEEP_WARM_LOG_KIND))
            attempt_logs.enter_context(bind_llm_request_log_context(kind=_KEEP_WARM_LOG_KIND))

        if idle is None:
            bind_refresh_logs()
        paths = self.runtime_paths
        requested = resolve_turn_model(config, paths, ModelScope(entity, room, thread), None).model_name
        private = entity in config.agents and config.agents[entity].private is not None
        model_name = (
            budget_model(config, paths, self.budget_monitor, requester_id, requested, log_fallback=False)
            if private
            else requested
        )

        def eligible(name: str) -> bool:
            policy = resolve_idle_prompt_cache_policy(config, name)
            return (idle is not None and idle_policy_eligible(policy, idle.idle_seconds)) or (
                keep is not None and keep.enabled and keep.max_pings > 0 and supports_refresh(policy)
            )

        # A shared scope still needs probing if its stored owner's budget could choose an eligible fallback.
        if not eligible(model_name) and (
            private
            or (fallback := budget_fallback_model(config, self.budget_monitor, requested)) is None
            or not eligible(fallback)
        ):
            return
        scope = HistoryScope("team" if entity in config.teams else "agent", entity)
        tools = bot.tool_runtime_support
        storage_execution_identity = (
            tools.build_execution_identity(target=target, user_id=requester_id) if private else None
        )

        def load_warm_session() -> ScopeSessionContext | None:
            storage_identity = scope_session_storage_identity(
                scope=scope,
                config=config,
                runtime_paths=paths,
                execution_identity=storage_execution_identity,
            )
            # Don't load history or check the journal without a frame for this exact store and scope.
            if storage_identity is None or not has_fork_frame(warm_frame_key(storage_identity, scope, session_id)):
                return None
            return load_scope_session(scope, session_id, paths, config, storage_execution_identity)

        context = await run_blocking_until_complete(load_warm_session)
        if context is None or (session := context.session) is None or idle_session_blocked(session):
            return
        runs = scope_visible_runs(session)
        anchor = latest_idle_answer(runs)
        if anchor is None or self._pending.get(key) is not candidate:
            return
        _, payer, answer = anchor
        if private and payer != requester_id:
            return  # Never bind a private store to another user's execution identity.
        # Keep the stored owner bound through the caller's failure logs, including an ownerless answer.
        attempt_logs.enter_context(bound_log_context(requester_id=payer))
        attempt_logs.enter_context(bind_llm_request_log_context(requester_id=payer))
        if not private:
            model_name = budget_model(config, paths, self.budget_monitor, payer, requested, log_fallback=False)
        model_config = config.models[model_name]
        policy = resolve_idle_prompt_cache_policy(config, model_name)
        lease = lookup_warm_lease(warm_frame_key(context.storage.identity_key, scope, key.session_id), answer)
        if lease is not None and lease.credential_version != await asyncio.to_thread(
            prompt_cache_credential_version,
            model_name,
            model_config,
            paths,
        ):
            lease = None
        budget = None
        if lease is not None and keep is not None and keep.enabled and supports_refresh(policy):
            identity_for_price = model_identity(model_config)
            priced = model_prices(config).get((identity_for_price.provider, identity_for_price.id))
            budget = refresh_budget(answer, model_config, priced)
        plan = partial(
            plan_idle_action,
            updated_at=session.updated_at,
            answer=answer,
            lease=lease,
            policy=policy,
            keep_warm=keep,
            budget=budget,
        )
        checked = candidate.compaction_checked
        now = self.clock()
        action = plan(now=now, idle=None if checked else idle)
        if action is None:
            return

        def schedule(at: float, *, retry: bool = False) -> None:
            if self._pending.get(key) is candidate:
                self._pending[key] = replace(candidate, wake_at=at, retried=retry, compaction_checked=checked)

        if action.due > now:
            schedule(action.due)
            return
        if action.kind == "refresh" and idle is not None:
            bind_refresh_logs()
        inputs = resolve_history_preparation_inputs(
            config=config,
            history_settings=history,
            active_model_name=model_name,
            active_context_window=config.get_model_context_window(model_name),
        )
        threshold = (
            resolve_idle_compaction_threshold(inputs.execution_plan, idle)
            if action.kind == "compact" and idle is not None
            else None
        )
        if (
            action.kind == "compact"
            and plan(now=now, idle=None) is None
            and (
                threshold is None
                or fast_below_idle_threshold(runs, model_config=model_config, idle_threshold=threshold)
            )
        ):
            return
        sync_blocked, journal_blocked = bot.idle_blocker(room, thread)

        def retry() -> None:
            at = self.clock() + _TRANSIENT_RETRY_SECONDS
            if not candidate.retried and at < action.expires:
                schedule(at, retry=True)

        if sync_blocked() or bot.is_conversation_busy(room, thread) or await journal_blocked():
            retry()
            return
        if thread is not None:
            try:
                content = await get_thread_tag_content(client, room, thread, RESOLVED_THREAD_TAG)
            except ThreadTagsError:
                retry()
                return
            if parse_thread_tag_record(RESOLVED_THREAD_TAG, content) is not None:
                return

        def check_current() -> None:
            if (
                self._stopped
                or not bot.running
                or not bot.accepting_work
                or self._pending.get(key) is not candidate
                or self.config_provider() is not config
                or sync_blocked()
            ):
                raise ConversationChangedError
            current = _enabled_history(config, entity, threaded=threaded)
            current_idle = (
                current.compaction_config.idle if current is not None and current.idle_compaction_enabled else None
            )
            if (
                current is None
                or current_idle != idle
                or (threaded and resolve_prompt_cache_keep_warm(config, entity) != keep)
            ):
                raise ConversationChangedError

        async def work() -> bool:  # noqa: C901, PLR0911, PLR0912 - one lock owns validation and dispatch
            nonlocal checked
            if sync_blocked() or await journal_blocked() or sync_blocked():
                return True
            check_current()
            reloaded = await run_blocking_until_complete(context.storage.load_session, session_id)
            if reloaded is None or idle_session_blocked(reloaded):
                return False
            current_runs = scope_visible_runs(reloaded)
            if latest_idle_answer(current_runs) != anchor:
                return False
            if self.clock() >= action.expires:
                if action.kind == "compact":
                    logger.info(
                        "Idle compaction skipped",
                        kind="idle",
                        reason="cache_cold",
                        scope=scope.key,
                        session_id=session_id,
                        model_name=model_name,
                        threshold_tokens=threshold,
                    )
                return False
            current = replace(context, session=reloaded)
            build_model = partial(
                provider_registry.abuild_model_provider,
                config,
                paths,
                model_name,
                execution_identity=tool_context.execution_identity,
                purpose="chat",
            )
            model = None
            if action.kind == "compact" and idle is not None:
                checked = True
                if threshold is not None and not fast_below_idle_threshold(
                    current_runs,
                    model_config=model_config,
                    idle_threshold=threshold,
                ):
                    removed = await remove_history_of_redacted_events(current.storage, reloaded, redactions)
                    if removed:
                        current_runs = scope_visible_runs(reloaded)
                        if latest_idle_answer(current_runs) != anchor or fast_below_idle_threshold(
                            current_runs,
                            model_config=model_config,
                            idle_threshold=threshold,
                        ):
                            return False
                    check_current()
                    model = await build_model()
                    if (
                        await self._dispatch_compaction(
                            current,
                            inputs,
                            model,
                            config,
                            threshold,
                            check_current,
                            lease,
                        )
                        or removed
                    ):
                        return False
            follow = plan(now=self.clock(), idle=None)
            if follow is None:
                return False
            if follow.due > self.clock():
                schedule(follow.due)
                return False
            if action.kind == "compact":
                bind_refresh_logs()
            if model is None:
                if await redacted_scope_history_events(current.storage, reloaded, redactions):
                    return False
                check_current()
                model = await build_model()
            assert lease is not None
            assert budget is not None
            if lease.payer != payer:
                return False
            refreshed = await keep_warm_idle_scope(
                current,
                model,
                config,
                runs=current_runs,
                answer=answer,
                lease=lease,
                covered_tokens=budget.cached_tokens,
                requester_id=payer,
                timeout_seconds=inputs.execution_plan.compaction_timeout_seconds,
                check_current=check_current,
                clock=self.clock,
                on_usage=partial(self._notify_budget, payer),
            )
            if refreshed and (next_action := plan(now=self.clock(), idle=None if checked else idle)) is not None:
                schedule(next_action.due)
            return False

        redactions = partial(bot.redacted_history_events_for_room, room)
        tool_context = tools.build_turn_context(target, user_id=payer, active_model_name=model_name, turn_id=turn_id)
        with entity_ai_policy_scope(config, entity), tool_runtime_context(tool_context):
            ran, blocked = await bot.try_run_locked(target, work)
        if not ran or blocked:
            retry()

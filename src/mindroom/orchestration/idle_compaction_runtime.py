"""Schedule idle compaction and cache keep-warm from finished Matrix response turns."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.budgets.pricing import model_prices
from mindroom.config.models import CompactionOverrideConfig, resolve_prompt_cache_keep_warm
from mindroom.history.compaction import ConversationChangedError
from mindroom.history.idle_compaction import (
    compact_idle_scope,
    fast_below_idle_threshold,
    idle_session_blocked,
    latest_idle_anchor,
    load_framed_idle_session,
    reload_anchored_idle_session,
    resolve_idle_compaction_threshold,
    resolve_idle_prompt_cache_policy,
)
from mindroom.history.idle_keep_warm import keep_warm_idle_scope
from mindroom.history.idle_policy import idle_policy_eligible, plan_idle_action, refresh_budget, supports_refresh
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.storage import redacted_scope_history_events, remove_history_of_redacted_events
from mindroom.history.summary_call import SummaryBudgetExceededError
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import invalidate_warm_leases, lookup_warm_lease, warm_frame_key
from mindroom.llm.request_context import new_llm_request_log_context
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.providers import registry as provider_registry
from mindroom.providers.credentials import prompt_cache_credential_version
from mindroom.providers.identity import model_identity, session_warm_key
from mindroom.session_ids import create_session_id
from mindroom.thread_tags import RESOLVED_THREAD_TAG, ThreadTagsError, get_thread_tag_content, parse_thread_tag_record
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.agent import AgentConfig, TeamConfig
    from mindroom.config.main import Config
    from mindroom.config.models import DefaultsConfig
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


def _without_idle_tuning(config: Config) -> dict[str, object]:
    """Compare live config objects, ignoring spend/deadline knobs, not prompt, tool, or credential changes."""

    def normalized(scope: DefaultsConfig | AgentConfig | TeamConfig) -> tuple[object, dict[str, object] | None]:
        compaction = scope.compaction
        authored = (
            compaction.model_dump(exclude={"idle"}, exclude_unset=isinstance(compaction, CompactionOverrideConfig))
            if compaction is not None
            else None
        )
        return scope.model_copy(update={"compaction": None, "prompt_cache_keep_warm": None}), authored or None

    return {
        **vars(config),
        "defaults": normalized(config.defaults),
        "agents": {key: normalized(agent) for key, agent in config.agents.items()},
        "teams": {key: normalized(team) for key, team in config.teams.items()},
        "models": {key: model.model_copy(update={"pricing": None}) for key, model in config.models.items()},
    }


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
        if plugins_changed or _without_idle_tuning(previous) != _without_idle_tuning(config):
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
        with bound_log_context(**_idle_log_context(key, candidate.target, correlation_id)):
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
        log_context: dict[str, str | None],
    ) -> bool:
        """Return true if compaction consumed the turn's opportunity, even if its write failed."""
        dispatched = False

        def reserve() -> None:
            nonlocal dispatched
            dispatched = True
            if lease is not None:
                lease.stopped = True

        fields = {**log_context, "kind": "idle_compaction"}
        with bound_log_context(**fields), new_llm_request_log_context(**fields):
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

    async def _attempt(self, key: _CandidateKey, candidate: _PendingCandidate, turn_id: str) -> None:  # noqa: C901, PLR0911, PLR0912, PLR0915 - coordinate one candidate and its race checks
        entity = key.entity_name
        target, user_id = candidate.target, candidate.requester_id
        room, thread = target.room_id, target.resolved_thread_id
        config = self.config_provider()
        threaded = _keep_warm_target(target)
        history = _enabled_history(config, entity, threaded=threaded)
        bot = self.bot_provider(entity)
        if (
            history is None
            or key.execution_identity_key != _execution_identity_key(config, entity, user_id)
            or bot is None
            or (client := bot.client) is None
            or room not in client.rooms
        ):
            return
        keep = resolve_prompt_cache_keep_warm(config, entity) if threaded else None
        idle = history.compaction_config.idle if history.idle_compaction_enabled else None
        idle = idle.model_copy() if idle is not None else None
        paths = self.runtime_paths
        model_scope = ModelScope(entity, room, thread)
        requested = resolve_turn_model(config, paths, model_scope, None).model_name
        fallback = config.budgets.fallback_model if config.budgets is not None else requested
        for name in {requested, fallback}:
            candidate_policy = resolve_idle_prompt_cache_policy(config, name)
            if (idle is not None and idle_policy_eligible(candidate_policy, idle.idle_seconds)) or (
                keep is not None and keep.enabled and keep.max_pings and supports_refresh(candidate_policy)
            ):
                break
        else:
            return
        scope = HistoryScope("team" if entity in config.teams else "agent", entity)
        tools = bot.tool_runtime_support
        identity = tools.build_execution_identity(target=target, user_id=user_id)
        context = await run_blocking_until_complete(
            partial(load_framed_idle_session, scope, key.session_id, paths, config, identity),
        )
        if context is None or (session := context.session) is None or idle_session_blocked(session):
            return
        runs = scope_visible_runs(session)
        if (latest := latest_idle_anchor(runs)) is None or self._pending.get(key) is not candidate:
            return
        run, answer = latest
        payer = run.user_id
        if user_id != payer:
            if key.execution_identity_key != _execution_identity_key(config, entity, payer):
                return
            identity = tools.build_execution_identity(target=target, user_id=payer)
        turn_model = resolve_turn_model(
            config,
            paths,
            model_scope,
            TurnBudget(self.budget_monitor, payer, log_fallback=False),
        )
        model_name = turn_model.model_name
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
            anchored = await reload_anchored_idle_session(context, (run.run_id, answer.id))
            if anchored is None:
                return False
            if self.clock() >= action.expires:
                if action.kind == "compact":
                    logger.info(
                        "Idle compaction skipped",
                        kind="idle",
                        reason="cache_cold",
                        scope=scope.key,
                        session_id=key.session_id,
                        model_name=model_name,
                    )
                return False
            current, current_runs, anchor_run = anchored
            assert current.session is not None
            inputs = resolve_history_preparation_inputs(
                config=config,
                history_settings=history,
                active_model_name=model_name,
                active_context_window=turn_model.context_window,
            )
            build_model = partial(
                provider_registry.abuild_model_provider,
                config,
                paths,
                model_name,
                execution_identity=identity,
                purpose="chat",
            )
            model = None
            if action.kind == "compact" and idle is not None:
                checked = True
                threshold = resolve_idle_compaction_threshold(inputs.execution_plan, idle)
                if threshold is not None and not fast_below_idle_threshold(
                    current_runs,
                    model_config=model_config,
                    idle_threshold=threshold,
                ):
                    removed = bool(
                        await remove_history_of_redacted_events(current.storage, current.session, redactions),
                    )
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
                            log_context,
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
            if model is None:
                if await redacted_scope_history_events(current.storage, current.session, redactions):
                    return False
                check_current()
                model = await build_model()
            assert lease is not None
            assert budget is not None
            if anchor_run.user_id != payer or lease.payer != payer:
                return False
            hint = await asyncio.to_thread(
                session_warm_key,
                current.storage.path.parent.parent,
                entity,
                key.session_id,
                model_config,
                model_name=model_name,
                runtime_paths=paths,
                built_endpoint=model.identity.endpoint,
            )
            fields = {**log_context, "kind": "prompt_cache_keep_warm"}
            with bound_log_context(**fields), new_llm_request_log_context(**fields):
                refreshed = await keep_warm_idle_scope(
                    current,
                    model,
                    config,
                    runs=current_runs,
                    answer=answer,
                    lease=lease,
                    covered_tokens=budget.cached_tokens,
                    session_hint=hint,
                    requester_id=payer,
                    timeout_seconds=inputs.execution_plan.compaction_timeout_seconds,
                    check_current=check_current,
                    clock=self.clock,
                    on_usage=partial(self._notify_budget, payer),
                )
            if refreshed and (next_action := plan(now=self.clock(), idle=None if checked else idle)) is not None:
                schedule(next_action.due)
            return False

        log_context = {**_idle_log_context(key, target, turn_id), "requester_id": payer}
        redactions = partial(bot.redacted_history_events_for_room, room)
        tool_context = tools.build_turn_context(target, user_id=payer, active_model_name=model_name, turn_id=turn_id)
        with entity_ai_policy_scope(config, entity), tool_runtime_context(tool_context):
            ran, blocked = await bot.try_run_locked(target, work)
        if not ran or blocked:
            retry()

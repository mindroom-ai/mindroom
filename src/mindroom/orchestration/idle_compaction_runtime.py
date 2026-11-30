"""Compact active-since-enable Matrix conversations after their prompt caches go cold."""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass, field
from functools import partial
from math import ceil
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.config.models import IdleCompactionConfig
from mindroom.constants import tracking_dir
from mindroom.contacts.turns import contact_session_check
from mindroom.durable_write import write_json_file_durable
from mindroom.history import session_runs
from mindroom.history.compaction import ConversationChangedError, SummaryBudgetExceededError
from mindroom.history.idle_compaction import (
    assess_conversation_quietness,
    compact_idle_scope,
    evaluate_idle_candidate,
    fast_below_idle_threshold,
    idle_session_blocked,
    resolve_idle_compaction_threshold,
    resolve_idle_prompt_cache_policy,
)
from mindroom.history.policy import locked_history_settings, resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.session_context import (
    create_scope_session_storage,
    load_scope_session,
    scope_session_database_path,
)
from mindroom.history.storage import remove_history_of_redacted_events
from mindroom.history.types import HistoryScope
from mindroom.llm.errors import ContextWindowExceeded, ModelSafeguardRefusal
from mindroom.logging_config import get_logger
from mindroom.message_target import MessageTarget
from mindroom.providers import registry as provider_registry
from mindroom.requester_identity import agent_instances
from mindroom.room_model_policy import (
    RoomModelPolicyViolation,
    refresh_room_model_policy,
    resolve_room_model_policy,
    room_model_policy_scope,
)
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.thread_tags import RESOLVED_THREAD_TAG, get_thread_tag_content, parse_thread_tag_record
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from nio import AsyncClient

    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.compaction import CompactionCommitGuard
    from mindroom.history.types import CompactionOutcome
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)
_DEFAULT_SWEEP = IdleCompactionConfig()


class _IdleCompactionDisabledError(RuntimeError):
    """The latest config no longer permits idle compaction for this scope."""


@dataclass(frozen=True)
class _CompactionScope:
    scope: HistoryScope
    execution_identity: ToolExecutionIdentity | None
    state_key: str
    progress: session_runs.IdleEntityProgress
    requester_id: str | None = None

    @property
    def entity_name(self) -> str:
        return self.scope.scope_id


class _AttemptResult(NamedTuple):
    """The result of sizing or compacting one snapshot; deferred attempts leave its cursor alone."""

    compaction: CompactionOutcome | None = None
    deadline: float | None = None
    deferred: bool = False


def _sweep_settings(config: Config) -> IdleCompactionConfig:
    defaults = config.defaults.compaction
    return (defaults.idle if defaults is not None else None) or _DEFAULT_SWEEP


def _idle_enabled(config: Config, name: str) -> bool:
    history = config.resolve_scope(name).history_settings
    return history.idle_compaction_enabled and history.replays_whole_history


def _ready_client(bot: AgentBot) -> AsyncClient | None:
    return bot.client if bot.running and bot.first_sync_complete and bot.accepting_work else None


@dataclass
class _IdleCompactionWorker:
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    bot_provider: Callable[[str], AgentBot | None]
    budget_monitor: BudgetMonitor | None
    wake_event: asyncio.Event
    clock: Callable[[], float] = time.time
    _passes: int = field(default=0, init=False)
    _state: session_runs.IdleCompactionState = field(
        default_factory=lambda: {"started_at": 0, "entities": {}},
        init=False,
    )
    _state_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def run(self) -> None:
        """Sweep until cancelled, reading current settings again on every wake."""
        while True:
            self.wake_event.clear()
            config = self.config_provider()
            interval = (_sweep_settings(config) if config is not None else _DEFAULT_SWEEP).sweep_interval_seconds
            if config is not None:
                await self._run_cycle(config)
            with suppress(TimeoutError):
                await asyncio.wait_for(self.wake_event.wait(), timeout=interval)

    def _require_enabled_config(self, scope: _CompactionScope) -> Config:
        config = self.config_provider()
        if config is None or self._state["entities"].get(scope.entity_name) is not scope.progress:
            raise _IdleCompactionDisabledError
        entities = config.agents if scope.scope.kind == "agent" else config.teams
        name = scope.entity_name
        if name in entities and _idle_enabled(config, name):
            return config
        raise _IdleCompactionDisabledError

    def _enumerate_scopes(
        self,
        config: Config,
        enabled: dict[str, session_runs.IdleEntityProgress],
    ) -> list[_CompactionScope]:
        storage_root = self.runtime_paths.storage_root.expanduser().resolve()
        scopes: list[_CompactionScope] = []
        for name, requester in agent_instances(config, self.runtime_paths, (n for n in enabled if n in config.agents)):
            identity = None
            if requester is not None:
                identity = build_requester_execution_identity(
                    agent_name=name,
                    runtime_paths=self.runtime_paths,
                    requester_id=requester,
                )
            try:
                state_root = resolve_agent_storage(name, config, self.runtime_paths, identity).state_root
                key = state_root.relative_to(storage_root).as_posix()
            except ValueError as exc:
                logger.warning("Idle compaction skipped invalid agent storage root", entity=name, error=str(exc))
                continue
            scopes.append(_CompactionScope(HistoryScope("agent", name), identity, key, enabled[name], requester))
        scopes.extend(
            _CompactionScope(HistoryScope("team", name), None, f"teams/{name}", enabled[name])
            for name in enabled
            if name in config.teams
        )
        return scopes

    async def _run_cycle(self, config: Config) -> None:
        settings, now = _sweep_settings(config), self.clock()
        async with self._state_lock:
            enabled = {name: progress for name, progress in self._state["entities"].items() if progress is not None}
            scopes = await asyncio.to_thread(self._enumerate_scopes, config, enabled)
            first_seen = max(self._state["started_at"], int(now) - settings.sweep_interval_seconds)
            for scope in scopes:
                scope.progress["watermarks"].setdefault(scope.state_key, scope.progress["restarted_at"] or first_seen)
        try:
            start = self._passes % len(scopes) if scopes else 0
            self._passes += 1
            budget = settings.max_sessions_per_cycle
            for scope in scopes[start:] + scopes[:start]:
                if budget <= 0:
                    break
                bot = self.bot_provider(scope.entity_name)
                if bot is None or _ready_client(bot) is None:
                    continue
                try:
                    scope_config = self._require_enabled_config(scope)
                    watermark, due = await asyncio.to_thread(self._due, scope_config, scope, now)
                    async with self._state_lock:
                        scope.progress["watermarks"][scope.state_key] = watermark
                        cursors = scope.progress["scopes"].get(scope.state_key, {})
                        session_runs.retire_idle_cursors(cursors, watermark)
                    floor = max(0, budget - settings.max_sessions_per_scope_per_cycle)
                    for session_id, updated_at in due:
                        live = self._require_enabled_config(scope)
                        budget -= await self._process_session(live, scope, session_id, updated_at, now=now)
                        if budget <= floor:
                            break
                except _IdleCompactionDisabledError:
                    continue
                except Exception:
                    logger.exception(
                        "Idle compaction scope sweep failed",
                        entity=scope.entity_name,
                        scope=scope.state_key,
                    )
        finally:
            async with self._state_lock:
                await self._persist(self._state)

    def _due(self, config: Config, scope: _CompactionScope, now: float) -> tuple[int, list[tuple[str, int]]]:
        watermark = scope.progress["watermarks"][scope.state_key]
        key, paths, identity = scope.scope, self.runtime_paths, scope.execution_identity
        path = scope_session_database_path(scope=key, config=config, runtime_paths=paths, execution_identity=identity)
        if not path.is_file():
            return watermark, []
        storage = create_scope_session_storage(
            scope=key,
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
        )
        cursors = scope.progress["scopes"].get(scope.state_key, {})
        contact = contact_session_check(config, paths, scope.entity_name) if key.kind == "agent" else None
        return session_runs.scan_idle_sessions(
            storage,
            cursors,
            watermark=watermark,
            now=now,
            stale_before=ceil(now - _sweep_settings(config).stale_ttl_seconds),
            contact=contact,
        )

    async def _process_session(  # noqa: C901
        self,
        config: Config,
        scope: _CompactionScope,
        session_id: str,
        updated_at: int,
        *,
        now: float,
    ) -> int:
        cursor = scope.progress["scopes"].get(scope.state_key, {}).get(session_id)
        log = logger.bind(entity=scope.entity_name, scope=scope.state_key, session_id=session_id)
        deadline, spent, failed = None, 1, False
        try:
            attempt = await self._attempt(config, scope, session_id, updated_at, now)
            if attempt.deferred and updated_at >= ceil(now - _sweep_settings(config).stale_ttl_seconds):
                return 0
            deadline, result = attempt.deadline, attempt.compaction
            if result is None:
                spent = 0
            elif result.runs_after:
                log.warning("Idle compaction stopped early", runs_after=result.runs_after)
                failed = True
            else:
                log.info("Idle compaction completed", runs_before=result.runs_before)
        except _IdleCompactionDisabledError:
            # This attempt may already have paid for its summary; keep the cursor but count the attempt.
            return 1
        except (RoomModelPolicyViolation, ConversationChangedError) as exc:
            log.info("Idle compaction aborted", reason=str(exc) or "Activity, history, or room model policy changed")
            spent, failed = (0 if isinstance(exc, RoomModelPolicyViolation) else 1), True
        except (SummaryBudgetExceededError, ModelSafeguardRefusal, ContextWindowExceeded) as exc:
            log.warning("Idle compaction cannot summarize snapshot", error_type=type(exc).__name__, reason=str(exc))
        except Exception:
            log.warning("Idle compaction failed", exc_info=True)
            failed = True

        entry = cursor.copy() if cursor else session_runs.Cursor(updated_at=0, failures=0, failing_since=0, retry_at=0)
        entry.pop("quiet_basis", None)
        if failed:
            settings, failed_at = _sweep_settings(config), self.clock()
            session_runs.back_off(
                entry,
                failed_at,
                first_seconds=settings.retry_cooldown_seconds,
                max_seconds=settings.max_retry_cooldown_seconds,
            )
            failed = failed_at - entry["failing_since"] < settings.stale_ttl_seconds
        if deadline is not None:
            entry.update(retry_at=deadline, quiet_basis=updated_at, failures=0, failing_since=0)
        elif not failed:
            session_runs.caught_up(entry, updated_at)
        async with self._state_lock:
            # Do not revive retired progress or save deadlines calculated under a replaced config.
            if self._state["entities"].get(scope.entity_name) is scope.progress and (
                deadline is None or config is self.config_provider()
            ):
                scope.progress["scopes"].setdefault(scope.state_key, {})[session_id] = entry
        return spent

    async def _attempt(  # noqa: C901, PLR0911, PLR0912
        self,
        config: Config,
        scope: _CompactionScope,
        session_id: str,
        updated_at: int,
        now: float,
    ) -> _AttemptResult:
        bot = self.bot_provider(scope.entity_name)
        if bot is None or _ready_client(bot) is None:
            return _AttemptResult(deferred=True)
        context = await run_blocking_until_complete(
            load_scope_session,
            scope.scope,
            session_id,
            self.runtime_paths,
            config,
            scope.execution_identity,
        )
        session = context.session
        if session is None:
            return _AttemptResult()
        if idle_session_blocked(session):
            return _AttemptResult(deferred=True)
        runs = scope_visible_runs(session)
        location = session_runs.matrix_location(session_id, runs)
        if location is None or ((client := _ready_client(bot)) is not None and location[0] not in client.rooms):
            return _AttemptResult()
        room_id, thread_id, latest_requester = location
        sync_blocked, journal_blocked = bot.idle_blocker(room_id, thread_id)
        if client is None or sync_blocked() or bot.is_conversation_busy(room_id, thread_id) or await journal_blocked():
            return _AttemptResult(deferred=True)

        room_policy = await refresh_room_model_policy(config, self.runtime_paths, room_id, client)
        with room_model_policy_scope(room_policy):
            requester_id = scope.requester_id or latest_requester
            turn_model = resolve_turn_model(
                config,
                self.runtime_paths,
                ModelScope(scope.entity_name, room_id, thread_id),
                TurnBudget(self.budget_monitor, requester_id, log_fallback=False),
            )
            history = locked_history_settings(
                config,
                self.runtime_paths,
                config.resolve_scope(scope.entity_name).history_settings,
                turn_model.model_name,
                room_id,
            )
            idle = history.compaction_config.idle
            assert idle is not None
            cache_policy = resolve_idle_prompt_cache_policy(config, turn_model.model_name)
            deadline, cache_state = assess_conversation_quietness(
                updated_at,
                runs,
                policy=cache_policy,
                idle_seconds_override=idle.idle_seconds,
                now=now,
            )
            if deadline > now:
                return _AttemptResult(deadline=deadline)
            # The context is already loaded to discover the Matrix target. Scrub that same snapshot before sizing it.
            if await remove_history_of_redacted_events(
                context.storage,
                session,
                partial(bot.redacted_history_events_for_room, room_id),
            ):
                runs = scope_visible_runs(session)
                if idle_session_blocked(session):
                    return _AttemptResult(deferred=True)
                if not runs:
                    return _AttemptResult()
            inputs = resolve_history_preparation_inputs(
                config=config,
                history_settings=history,
                active_model_name=turn_model.model_name,
                active_context_window=turn_model.context_window,
            )
            threshold = resolve_idle_compaction_threshold(inputs.execution_plan, idle)
            model_config = config.models.get(turn_model.model_name)
            if (
                threshold is None
                or not inputs.execution_plan.text_compaction_available
                or fast_below_idle_threshold(runs, model_config=model_config, idle_threshold=threshold)
            ):
                return _AttemptResult()
            if thread_id is not None:
                if (client := _ready_client(bot)) is None:
                    return _AttemptResult(deferred=True)
                content = await get_thread_tag_content(client, room_id, thread_id, RESOLVED_THREAD_TAG)
                if parse_thread_tag_record(RESOLVED_THREAD_TAG, content) is not None:
                    return _AttemptResult()
            model = await asyncio.to_thread(
                provider_registry.build_model_provider,
                config,
                self.runtime_paths,
                turn_model.model_name,
                execution_identity=scope.execution_identity,
            )
            decision = await asyncio.to_thread(
                evaluate_idle_candidate,
                session=session,
                visible_runs=runs,
                inputs=inputs,
                model=model,
                model_config=model_config,
                idle_threshold=threshold,
                cache_state=cache_state,
            )
            if decision is None:
                return _AttemptResult()
            if await journal_blocked() or sync_blocked():
                raise ConversationChangedError
            target = MessageTarget.resolve(room_id, thread_id, None, room_mode=thread_id is None)
            tool_context = bot.tool_runtime_support.build_turn_context(
                target,
                user_id=requester_id,
                active_model_name=turn_model.model_name,
                turn_id=f"idle-compact:{uuid4().hex}",
            )

            def before_request() -> None:
                live_config = self._require_enabled_config(scope)
                if resolve_room_model_policy(live_config, self.runtime_paths, room_id) != room_policy:
                    raise ConversationChangedError

            async def compact(guard: CompactionCommitGuard) -> CompactionOutcome | None:
                with tool_runtime_context(tool_context):
                    return await compact_idle_scope(
                        context=context,
                        inputs=inputs,
                        model=model,
                        config=config,
                        runtime_paths=self.runtime_paths,
                        decision=decision,
                        guard_commit=guard,
                        before_request=before_request,
                    )

            return _AttemptResult(
                compaction=await bot.run_idle_compaction(
                    target,
                    (sync_blocked, journal_blocked),
                    compact,
                    before_request=before_request,
                    activity_error=ConversationChangedError,
                ),
            )

    def _state_path(self) -> Path:
        return tracking_dir(self.runtime_paths) / "idle_compaction.json"

    async def sync_progress(self, config: Config, *, reload: bool = False) -> bool:
        """Publish enablement and retire the old progress before waking a sweep."""
        now = self.clock()
        enabled = {name: _idle_enabled(config, name) for name in (*config.agents, *config.teams)}
        async with self._state_lock:
            if not self._state["entities"]:
                self._state = await run_blocking_until_complete(self._load_state, now)
            previous = self._state["entities"]
            entities = session_runs.reconcile_idle_entities(previous, enabled, restart_at=ceil(now), reset_quiet=reload)
            if entities and (reload or entities != previous):
                await self._persist({**self._state, "entities": entities})
        return any(enabled.values())

    def _load_state(self, now: float) -> session_runs.IdleCompactionState:
        try:
            return session_runs.parse_idle_compaction_state(self._state_path().read_bytes())
        except FileNotFoundError:
            pass
        except ValueError:
            logger.warning("Idle compaction progress was unreadable; starting over")
        return {"started_at": int(now), "entities": {}}

    async def _persist(self, state: session_runs.IdleCompactionState) -> None:
        await run_blocking_until_complete(write_json_file_durable, self._state_path(), state)
        self._state = state


@dataclass
class IdleCompactionService:
    """Manage the idle compaction sweeper across startup, config reloads, and shutdown."""

    name = "idle_compaction"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config]
    bot_provider: Callable[[str], AgentBot | None]
    budget_monitor: BudgetMonitor | None
    _wake: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _loop: SupervisedLoop = field(init=False, repr=False)
    _worker: _IdleCompactionWorker = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Build one worker whose sweep rotation survives config syncs."""
        self._worker = _IdleCompactionWorker(
            self.runtime_paths,
            self.config_provider,
            self.bot_provider,
            self.budget_monitor,
            self._wake,
        )
        self._loop = SupervisedLoop("idle_compaction_worker", self._worker.run)

    async def sync(self, config: Config) -> None:
        """Start or wake the sweeper only while some configured entity enables it."""
        if await self._worker.sync_progress(config, reload=True):
            # A reload may be triggered by a turn; only the candidate's room may scope its history.
            Context().run(self._loop.start)
            self._wake.set()
        else:
            await self.stop()

    async def stop(self) -> None:
        """Cancel and await the idle worker."""
        await self._loop.stop()

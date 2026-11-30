"""Compact active-since-enable Matrix conversations after their prompt caches go cold."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from math import ceil
from typing import TYPE_CHECKING, Literal, TypedDict
from uuid import uuid4

from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.config.models import IdleCompactionConfig
from mindroom.constants import tracking_dir
from mindroom.contacts.turns import contact_session_check
from mindroom.durable_write import write_json_file_durable
from mindroom.history.compaction import ConversationChangedError, SummaryBudgetExceededError
from mindroom.history.idle_compaction import (
    assess_conversation_quietness,
    compact_idle_scope,
    evaluate_idle_candidate,
    fast_below_idle_threshold,
    resolve_idle_compaction_threshold,
    resolve_idle_prompt_cache_policy,
)
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import scope_visible_runs
from mindroom.history.session_context import (
    create_scope_session_storage,
    load_scope_session,
    scope_session_database_path,
)
from mindroom.history.session_runs import DELEGATION_SESSION_PREFIX, Cursor, back_off, caught_up, updated_sessions
from mindroom.history.storage import (
    has_queued_force_compaction,
    read_scope_state,
    remove_history_of_redacted_events,
)
from mindroom.history.types import HistoryScope
from mindroom.llm.errors import ContextWindowExceeded, ModelSafeguardRefusal
from mindroom.llm.runs import RunStatus
from mindroom.logging_config import get_logger
from mindroom.message_target import MessageTarget
from mindroom.providers import registry as provider_registry
from mindroom.requester_identity import agent_instances
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_ids import create_session_id
from mindroom.tool_jobs.runtime import get_background_runtime
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Sequence
    from pathlib import Path
    from typing import Any

    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.compaction import CompactionCommitGuard
    from mindroom.history.types import CompactionOutcome
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession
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
    progress: _EntityProgress
    requester_id: str | None = None

    @property
    def entity_name(self) -> str:
        return self.scope.scope_id


class _EntityProgress(TypedDict):
    restarted_at: int | None
    scopes: dict[str, dict[str, Cursor]]
    watermarks: dict[str, int]


class _IdleCompactionState(TypedDict):
    started_at: int
    entities: dict[str, _EntityProgress | None]


def _sweep_settings(config: Config) -> IdleCompactionConfig:
    defaults = config.defaults.compaction
    return (defaults.idle if defaults is not None else None) or _DEFAULT_SWEEP


def _matrix_location(session_id: str, runs: Sequence[AnyRunRecord]) -> tuple[str, str | None, str | None] | None:
    for run in reversed(runs):
        metadata = run.metadata or {}
        room_id, requester_id = metadata.get("room_id"), metadata.get("requester_id")
        if not isinstance(room_id, str) or not room_id:
            continue
        thread_id = session_id.removeprefix(f"{room_id}:") if session_id.startswith(f"{room_id}:") else None
        if create_session_id(room_id, thread_id) == session_id:
            return room_id, thread_id, requester_id if isinstance(requester_id, str) else None
        break
    return None


def _ready(bot: AgentBot) -> bool:
    return bot.running and bot.first_sync_complete and bot.accepting_work and bot.client is not None


def _session_busy(session: ConversationSession) -> bool:
    return read_scope_state(session).force_compact_before_next_run or any(
        run.status is RunStatus.paused for run in session.runs
    )


@dataclass
class _IdleCompactionWorker:
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    bot_provider: Callable[[str], AgentBot | None]
    budget_monitor: BudgetMonitor | None
    wake_event: asyncio.Event
    clock: Callable[[], float] = time.time
    _passes: int = field(default=0, init=False)
    _state: _IdleCompactionState = field(default_factory=lambda: {"started_at": 0, "entities": {}}, init=False)
    _state_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)

    async def run(self) -> None:
        """Sweep until cancelled, reading current settings again on every wake."""
        while True:
            self.wake_event.clear()
            config = self.config_provider()
            interval = _DEFAULT_SWEEP.sweep_interval_seconds
            if config is not None:
                await self._run_cycle(config)
                interval = _sweep_settings(config).sweep_interval_seconds
            with suppress(TimeoutError):
                await asyncio.wait_for(self.wake_event.wait(), timeout=interval)

    def _require_enabled_config(self, scope: _CompactionScope) -> Config:
        config = self.config_provider()
        if config is None or self._state["entities"].get(scope.entity_name) is not scope.progress:
            raise _IdleCompactionDisabledError
        entities = config.agents if scope.scope.kind == "agent" else config.teams
        name = scope.entity_name
        if name in entities and (history := config.resolve_scope(name).history_settings).idle_compaction_enabled:
            if history.replays_whole_history:
                return config
            logger.debug("Idle compaction deferred for bounded history", entity=name, scope=scope.state_key)
        raise _IdleCompactionDisabledError

    def _enumerate_scopes(self, config: Config, enabled: dict[str, _EntityProgress]) -> list[_CompactionScope]:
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
            new = [scope for scope in scopes if scope.state_key not in scope.progress["watermarks"]]
            for scope in new:
                scope.progress["watermarks"][scope.state_key] = scope.progress["restarted_at"] or first_seen
            if new:
                await self._persist(self._state)

        start = self._passes % len(scopes) if scopes else 0
        self._passes += 1
        budget = settings.max_sessions_per_cycle
        for scope in scopes[start:] + scopes[:start]:
            if budget <= 0:
                break
            bot = self.bot_provider(scope.entity_name)
            if bot is None or not _ready(bot):
                continue
            try:
                scope_config = self._require_enabled_config(scope)
                due = await asyncio.to_thread(self._due, scope_config, scope, now)
                limit = min(budget, settings.max_sessions_per_scope_per_cycle)
                for session_id, updated_at in due:
                    attempt_config = self._require_enabled_config(scope)
                    spent = await self._process_session(attempt_config, scope, session_id, updated_at, now=now)
                    budget -= spent
                    limit -= spent
                    if limit <= 0:
                        break
            except _IdleCompactionDisabledError:
                continue
            except Exception:
                logger.exception("Idle compaction scope sweep failed", entity=scope.entity_name, scope=scope.state_key)

    def _due(self, config: Config, scope: _CompactionScope, now: float) -> list[tuple[str, int]]:
        path = scope_session_database_path(
            scope=scope.scope,
            config=config,
            runtime_paths=self.runtime_paths,
            execution_identity=scope.execution_identity,
        )
        if not path.is_file():
            return []
        storage = create_scope_session_storage(
            scope=scope.scope,
            config=config,
            runtime_paths=self.runtime_paths,
            execution_identity=scope.execution_identity,
        )
        cursors = scope.progress["scopes"].get(scope.state_key, {})
        contact = (
            contact_session_check(config, self.runtime_paths, scope.entity_name)
            if scope.scope.kind == "agent"
            else None
        )
        since = scope.progress["watermarks"][scope.state_key] - 1
        return [
            (session_id, updated_at)
            for session_id, updated_at in updated_sessions(storage, since=since)
            if not session_id.startswith(DELEGATION_SESSION_PREFIX)
            and not (contact is not None and contact(session_id))
            and ((c := cursors.get(session_id)) is None or c["updated_at"] < updated_at)
            and (c is None or c["retry_at"] <= now or c.get("quiet_basis", updated_at) < updated_at)
            and not has_queued_force_compaction(storage, session_id)
        ]

    def _sync_busy(self, bot: AgentBot, entity_name: str, room_id: str, thread_id: str | None) -> bool:
        if (
            not _ready(bot)
            or bot.client is None
            or room_id not in bot.client.rooms
            or bot.has_pending_coalesced_messages(room_id, thread_id)
            or (bot.call_manager is not None and bot.call_manager.live_call(room_id) is not None)
        ):
            return True
        runtime = get_background_runtime(self.runtime_paths)
        if runtime is None:
            return False

        def matches(recipient: str, room: str | None, thread: str | None) -> bool:
            return recipient == entity_name and room == room_id and (thread_id is None or thread == thread_id)

        return any(
            matches(job.owner.recipient, job.owner.room_id, job.owner.resolved_thread_id) for job in runtime.live_jobs()
        ) or any(matches(*key[:3]) for key in runtime.follow_up_candidate_revisions())

    async def _async_busy(self, bot: AgentBot, room_id: str, thread_id: str | None) -> bool:
        store = bot.journal_principal()
        return (
            await store.room_history_recovery(room_id) is not None
            or await store.has_pending_for_conversation(room_id=room_id, thread_id=thread_id)
            or any(
                reply.room_id == room_id and (thread_id is None or reply.thread_id == thread_id)
                for reply in await store.replies.with_pending_work()
            )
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
            result = await self._attempt(config, scope, session_id, updated_at, now)
            if result is False:
                return 0
            if result is None or isinstance(result, (int, float)):
                deadline, spent = result, 0
            elif result.runs_after:
                log.warning("Idle compaction stopped early", runs_after=result.runs_after)
                failed = True
            else:
                log.info("Idle compaction completed", runs_before=result.runs_before)
        except _IdleCompactionDisabledError:
            # This attempt may already have paid for its summary; keep the cursor but count the attempt.
            return 1
        except ConversationChangedError:
            log.info("Idle compaction aborted because conversation became active or history changed")
            failed = True
        except (SummaryBudgetExceededError, ModelSafeguardRefusal, ContextWindowExceeded) as exc:
            log.warning("Idle compaction cannot summarize snapshot", error_type=type(exc).__name__, reason=str(exc))
        except Exception:
            log.warning("Idle compaction failed", exc_info=True)
            failed = True

        entry = cursor.copy() if cursor else Cursor(updated_at=0, failures=0, failing_since=0, retry_at=0)
        entry.pop("quiet_basis", None)
        if failed:
            settings, failed_at = _sweep_settings(config), self.clock()
            back_off(
                entry,
                failed_at,
                first_seconds=settings.retry_cooldown_seconds,
                max_seconds=settings.max_retry_cooldown_seconds,
            )
            failed = failed_at - entry["failing_since"] < settings.stale_ttl_seconds
        if deadline is not None:
            entry.update(retry_at=deadline, quiet_basis=updated_at)
        elif not failed:
            caught_up(entry, updated_at)
        async with self._state_lock:
            # Do not revive retired progress or save deadlines calculated under a replaced config.
            if self._state["entities"].get(scope.entity_name) is scope.progress and (
                deadline is None or config is self.config_provider()
            ):
                scope.progress["scopes"].setdefault(scope.state_key, {})[session_id] = entry
                await self._persist(self._state)
        return spent

    async def _attempt(  # noqa: C901, PLR0911
        self,
        config: Config,
        scope: _CompactionScope,
        session_id: str,
        updated_at: int,
        now: float,
    ) -> CompactionOutcome | Literal[False] | float | None:
        """Return False if busy, a deadline if not quiet, None to skip, or the completed attempt."""
        bot = self.bot_provider(scope.entity_name)
        if bot is None or not _ready(bot):
            return False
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
            return None
        if _session_busy(session):
            return False
        runs = scope_visible_runs(session)
        location = _matrix_location(session_id, runs)
        if location is None:
            return None
        room_id, thread_id, latest_requester = location
        if (
            self._sync_busy(bot, scope.entity_name, room_id, thread_id)
            or bot.is_conversation_busy(room_id, thread_id)
            or await self._async_busy(bot, room_id, thread_id)
        ):
            return False

        requester_id = scope.requester_id or latest_requester
        turn_model = resolve_turn_model(
            config,
            self.runtime_paths,
            ModelScope(scope.entity_name, room_id, thread_id),
            TurnBudget(self.budget_monitor, requester_id, log_fallback=False),
        )
        history = config.resolve_scope(scope.entity_name).history_settings
        idle = history.compaction_config.idle
        assert idle is not None
        policy = resolve_idle_prompt_cache_policy(config, turn_model.model_name)
        deadline, cache_state = assess_conversation_quietness(
            updated_at,
            runs,
            policy=policy,
            idle_seconds_override=idle.idle_seconds,
            now=now,
        )
        if deadline > now:
            return deadline
        # The context is already loaded to discover the Matrix target. Scrub that same snapshot before sizing it.
        if await remove_history_of_redacted_events(
            context.storage,
            session,
            partial(bot.redacted_history_events_for_room, room_id),
        ):
            runs = scope_visible_runs(session)
            if _session_busy(session):
                return False
            if not runs:
                return None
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
            return None
        model = await asyncio.to_thread(
            provider_registry.build_model_provider,
            config,
            self.runtime_paths,
            turn_model.model_name,
            execution_identity=scope.execution_identity,
        )
        decision = await evaluate_idle_candidate(
            session=session,
            visible_runs=runs,
            inputs=inputs,
            model=model,
            model_config=model_config,
            idle_threshold=threshold,
            cache_state=cache_state,
        )
        if not decision.qualifies:
            return None
        if await self._async_busy(bot, room_id, thread_id) or self._sync_busy(
            bot,
            scope.entity_name,
            room_id,
            thread_id,
        ):
            raise ConversationChangedError
        target = MessageTarget.resolve(room_id, thread_id, None, room_mode=thread_id is None)
        tool_context = bot.tool_runtime_support.build_turn_context(
            target,
            user_id=requester_id,
            active_model_name=turn_model.model_name,
            turn_id=f"idle-compact:{uuid4().hex}",
        )

        def before_request() -> None:
            self._require_enabled_config(scope)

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

        return await self._watch_and_compact(bot, target, scope, compact)

    async def _watch_and_compact(
        self,
        bot: AgentBot,
        target: MessageTarget,
        scope: _CompactionScope,
        compact: Callable[[CompactionCommitGuard], Coroutine[Any, Any, CompactionOutcome | None]],
    ) -> CompactionOutcome | None:
        room_id, thread_id = target.room_id, target.resolved_thread_id
        active = asyncio.Event()
        committing = False

        def is_still_idle() -> bool:
            self._require_enabled_config(scope)
            return not active.is_set() and not self._sync_busy(bot, scope.entity_name, room_id, thread_id)

        async def guard_commit(operation: Callable[[], Awaitable[bool]]) -> bool:
            async def commit() -> bool:
                nonlocal committing
                # Defer activity cancellation until the SQLite write finishes.
                committing = True
                try:
                    return await operation()
                finally:
                    committing = False
                    if active.is_set():
                        task.cancel()

            if await self._async_busy(bot, room_id, thread_id):
                return False
            return await bot.run_idle_commit(room_id, thread_id, is_still_idle=is_still_idle, operation=commit)

        def on_active() -> None:
            active.set()
            if not committing:
                task.cancel()

        task = asyncio.create_task(compact(guard_commit))
        with bot.watch_conversation_activity(room_id, thread_id, on_active):
            try:
                return await task
            except asyncio.CancelledError:
                # A simultaneous service stop takes precedence over an activity-triggered child cancellation.
                worker = asyncio.current_task()
                if not active.is_set() or (worker is not None and worker.cancelling()):
                    raise
                raise ConversationChangedError from None

    def _state_path(self) -> Path:
        return tracking_dir(self.runtime_paths) / "idle_compaction.json"

    async def sync_progress(self, config: Config, *, reload: bool = False) -> bool:
        """Publish enablement and retire the old progress before waking a sweep."""
        names, now = (*config.agents, *config.teams), self.clock()
        enabled = {name for name in names if config.resolve_scope(name).history_settings.idle_compaction_enabled}
        async with self._state_lock:
            if not self._state["entities"]:
                self._state = await run_blocking_until_complete(self._load_state, now)
            previous = self._state["entities"]
            entities = {name: previous.get(name) if name in enabled else None for name in (*names, *previous)}
            for name in enabled:
                since = ceil(now) if name in previous else None
                entities[name] = entities[name] or _EntityProgress(restarted_at=since, scopes={}, watermarks={})
            for progress in entities.values() if reload else ():
                for sessions in progress["scopes"].values() if progress else ():
                    for cursor in sessions.values():
                        if "quiet_basis" in cursor or not cursor["failures"]:
                            cursor["retry_at"] = 0
            if entities and (reload or entities != previous):
                await self._persist({**self._state, "entities": entities})
        return bool(enabled)

    def _load_state(self, now: float) -> _IdleCompactionState:
        try:
            state = json.loads(self._state_path().read_text(encoding="utf-8"))
            if isinstance(state, dict) and "scopes" not in state:
                return state
        except FileNotFoundError:
            pass
        except ValueError:
            logger.warning("Idle compaction progress was unreadable; starting over")
        return {"started_at": int(now), "entities": {}}

    async def _persist(self, state: _IdleCompactionState) -> None:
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
            self._loop.start()
            self._wake.set()
        else:
            await self.stop()

    async def stop(self) -> None:
        """Cancel and await the idle worker."""
        await self._loop.stop()

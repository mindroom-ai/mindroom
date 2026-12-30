"""The runtime's one knowledge refresh scheduler: which bases are refreshing, and how many children run at once.

Each process has one scheduler, shared by the bots, the API, and file memory, so its task map is the only answer to
"is this base refreshing" and its limit bounds every refresh child the process starts.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import suppress
from contextvars import Context
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.ai_policy import AIPolicyError, allowed_tags, intersect_allowlists
from mindroom.config.models import fallback_references
from mindroom.embeddings.health_state import (
    EmbedderHealthRecorder,
    capture_embedder_health_recorder,
)
from mindroom.knowledge.refresh_policy import agent_knowledge_refresh_allowed
from mindroom.knowledge.registry import (
    KnowledgeRefreshTarget,
    resolve_refresh_target,
)
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.knowledge.refresh_runner import KnowledgeRefreshResult
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["KnowledgeRefreshScheduler", "runtime_refresh_scheduler"]

logger = get_logger(__name__)
_DEFAULT_MAX_CONCURRENT_REFRESHES = 1
_MAX_CONCURRENT_REFRESHES_ENV = "MINDROOM_KNOWLEDGE_REFRESH_CONCURRENCY"
#: On-access refreshes remembered for their cooldown; private knowledge has one target per requester.
_MAX_SCHEDULED_COOLDOWNS = 512


def _max_concurrent_refreshes(runtime_paths: RuntimePaths) -> int:
    raw_value = runtime_paths.env_value(_MAX_CONCURRENT_REFRESHES_ENV)
    if raw_value is None:
        return _DEFAULT_MAX_CONCURRENT_REFRESHES
    try:
        value = int(raw_value)
    except ValueError as exc:
        msg = f"{_MAX_CONCURRENT_REFRESHES_ENV} must be an integer, got {raw_value!r}"
        raise ValueError(msg) from exc
    if value < 1:
        msg = f"{_MAX_CONCURRENT_REFRESHES_ENV} must be at least 1, got {value}"
        raise ValueError(msg)
    return value


def _chunk_context_route(
    config: Config,
    base_id: str,
) -> tuple[tuple[tuple[str, ModelConfig], ...], frozenset[str] | None] | None:
    """Describe the context route and its permissions for this semantic base only."""
    base = config.knowledge_bases.get(base_id)
    if base is None or base.mode != "semantic" or (model := base.chunk_context_model) is None:
        return None
    refs = (model, *fallback_references(config.models, model))
    return tuple((ref, config.models[ref]) for ref in refs), allowed_tags(config.ai_policy, "memory")


def _refresh_policy_changed(base_id: str) -> AIPolicyError:
    hint = "AI destinations or policy changed; retry after reload."
    return AIPolicyError(purpose="embedding", destination=base_id, tags=(), accepted=frozenset(), hint=hint)


def _agent_allowlist(config: Config, agent_name: str) -> frozenset[str] | None:
    agent = config.agents.get(agent_name)
    return intersect_allowlists(agent.allow_ai_tags if agent is not None else None)


def _agent_refresh_routes_changed(saved: Config, live: Config, base_id: str) -> bool:
    return (
        saved.memory.embedder != live.memory.embedder
        or saved.get_knowledge_base_config(base_id).mode != live.get_knowledge_base_config(base_id).mode
        or _chunk_context_route(saved, base_id) != _chunk_context_route(live, base_id)
    )


def _check_agent_refresh_policy(
    agent_name: str,
    base_id: str,
    saved: Config,
    live: Config,
    incoming: Config,
) -> Config | None:
    """Veto disallowed work; return the effective live config if an agent restriction applies."""
    overlay = saved.runtime_knowledge_base_overlay(base_id)

    def checked(candidate: Config) -> Config:
        if overlay is not None and candidate is not saved:
            candidate = candidate.with_runtime_knowledge_base_overlay(base_id, overlay)
        if not agent_knowledge_refresh_allowed(agent_name, candidate, base_id):
            raise _refresh_policy_changed(base_id)
        return candidate

    effective_live = checked(live)
    live_tags = _agent_allowlist(live, agent_name)
    incoming_tags = live_tags
    if incoming is not live:
        effective_incoming = checked(incoming)
        incoming_tags = _agent_allowlist(incoming, agent_name)
        if (live_tags is not None or incoming_tags is not None) and _agent_refresh_routes_changed(
            effective_live,
            effective_incoming,
            base_id,
        ):
            raise _refresh_policy_changed(base_id)

    # An incoming-only cap must not be checked on current routes and then dispatch stale, uncapped routes.
    saved_tags = _agent_allowlist(saved, agent_name)
    if saved_tags is None and live_tags is None and incoming_tags is None:
        return None
    if saved is not live and (saved_tags != live_tags or _agent_refresh_routes_changed(saved, effective_live, base_id)):
        raise _refresh_policy_changed(base_id)
    return effective_live


@dataclass(frozen=True, slots=True)
class _ScheduledRefresh:
    config: Config
    runtime_paths: RuntimePaths
    execution_identity: ToolExecutionIdentity | None
    health_recorder: EmbedderHealthRecorder
    force_reindex: bool = False
    policy_agent: str | None = None
    #: Callers of ``refresh_now`` waiting for the refresh that serves this request.
    waiters: tuple[asyncio.Future[KnowledgeRefreshResult], ...] = ()

    def absorbing(self, earlier: _ScheduledRefresh) -> _ScheduledRefresh:
        """Return this request, standing in for an earlier one still queued: a forced rebuild covers a plain refresh."""
        return replace(
            self,
            force_reindex=self.force_reindex or earlier.force_reindex,
            policy_agent=self.policy_agent or earlier.policy_agent,
            waiters=(*earlier.waiters, *self.waiters),
        )


@dataclass(slots=True)
class KnowledgeRefreshScheduler:
    """Run at most one refresh per base, queue one more behind it, and bound concurrent refresh children."""

    max_concurrent_refreshes: int = _DEFAULT_MAX_CONCURRENT_REFRESHES
    config_provider: Callable[[], Config] | None = None
    # An incoming config can veto a refresh but never replace the published config.
    policy_config_provider: Callable[[], Config] | None = None
    _tasks: dict[KnowledgeRefreshTarget, asyncio.Task[None]] = field(default_factory=dict, init=False)
    _pending: dict[KnowledgeRefreshTarget, _ScheduledRefresh] = field(default_factory=dict, init=False)
    _scheduled_at: dict[Hashable, float] = field(default_factory=dict, init=False)
    _shutting_down: bool = field(default=False, init=False)
    _refresh_slots: asyncio.Semaphore | None = field(default=None, init=False)

    def schedule_refresh(
        self,
        base_id: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None = None,
        policy_agent: str | None = None,
    ) -> None:
        """Schedule a background refresh for one resolved knowledge binding."""
        self._schedule(
            base_id,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            policy_agent=policy_agent,
        )

    def schedule_refresh_after_cooldown(
        self,
        base_id: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None,
        cooldown_key: Hashable,
        cooldown_seconds: float,
        policy_agent: str | None = None,
    ) -> bool:
        """Schedule a refresh unless one with ``cooldown_key`` was scheduled within ``cooldown_seconds``."""
        now = time.monotonic()
        last_scheduled_at = self._scheduled_at.get(cooldown_key)
        if last_scheduled_at is not None and now - last_scheduled_at < cooldown_seconds:
            return False
        self._scheduled_at[cooldown_key] = now
        for stale in sorted(self._scheduled_at, key=self._scheduled_at.__getitem__)[:-_MAX_SCHEDULED_COOLDOWNS]:
            del self._scheduled_at[stale]
        self._schedule(
            base_id,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            policy_agent=policy_agent,
        )
        return True

    def is_refreshing(self, target: KnowledgeRefreshTarget) -> bool:
        """Return whether a refresh of ``target`` is running or waiting for a slot."""
        return target in self._tasks

    async def refresh_now(
        self,
        base_id: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None = None,
        force_reindex: bool = False,
    ) -> KnowledgeRefreshResult:
        """Schedule a refresh and wait for it, behind any refresh of the same base already running.

        The refresh is shared with background requests for the base and keeps running if this caller stops waiting.
        """
        if self._shutting_down:
            msg = "Knowledge refresh scheduler is shutting down"
            raise RuntimeError(msg)
        waiter: asyncio.Future[KnowledgeRefreshResult] = asyncio.get_running_loop().create_future()
        self._schedule(
            base_id,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            force_reindex=force_reindex,
            waiter=waiter,
        )
        return await waiter

    async def shutdown(self) -> None:
        """Cancel in-flight background refresh tasks; requests made after it, as during the runtime's exit, are skipped."""
        self._shutting_down = True
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for request in self._pending.values():
            _cancel_waiters(request)
        self._pending.clear()
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task

    def _schedule(
        self,
        base_id: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        execution_identity: ToolExecutionIdentity | None,
        force_reindex: bool = False,
        waiter: asyncio.Future[KnowledgeRefreshResult] | None = None,
        policy_agent: str | None = None,
    ) -> None:
        if self._shutting_down:
            logger.debug("Skipping knowledge refresh schedule after shutdown", base_id=base_id)
            return
        health_recorder = capture_embedder_health_recorder(config)
        try:
            target = resolve_refresh_target(
                base_id,
                config=config,
                runtime_paths=runtime_paths,
                execution_identity=execution_identity,
                create=False,
            )
        except ValueError as exc:
            logger.exception("Could not resolve knowledge binding for refresh", base_id=base_id)
            if waiter is not None:
                waiter.set_exception(exc)
            return

        request = _ScheduledRefresh(
            # Config reloads replace the object, so retaining this generation
            # avoids a CPU-heavy deep copy on the event loop.
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=execution_identity,
            health_recorder=health_recorder,
            force_reindex=force_reindex,
            policy_agent=policy_agent,
            waiters=() if waiter is None else (waiter,),
        )
        if target in self._tasks:
            earlier = self._pending.get(target)
            self._pending[target] = request if earlier is None else request.absorbing(earlier)
            return
        self._start_task(target, request)

    def _start_task(self, target: KnowledgeRefreshTarget, request: _ScheduledRefresh) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("Skipping knowledge refresh schedule without a running event loop", base_id=target.base_id)
            _cancel_waiters(request)
            return
        # A tool call can schedule a refresh that outlives it, and a turn's contextvars hold its Agent and tools.
        context = Context()
        task = loop.create_task(
            self._run_refresh(target, request),
            name=f"knowledge_refresh:{target.base_id}",
            context=context,
        )
        self._tasks[target] = task
        task.add_done_callback(partial(self._handle_done, target, request), context=context)

    def _handle_done(
        self,
        target: KnowledgeRefreshTarget,
        request: _ScheduledRefresh,
        task: asyncio.Task[None],
    ) -> None:
        if self._tasks.get(target) is task:
            self._tasks.pop(target, None)
        if task.cancelled():
            # Also a task cancelled before it first ran, whose waiters nothing else would answer.
            _cancel_waiters(request)
            return
        if (error := task.exception()) is not None:
            logger.error("Background knowledge refresh failed", base_id=target.base_id, exc_info=error)
        pending_request = self._pending.pop(target, None)
        if pending_request is not None and not self._shutting_down:
            self._start_task(target, pending_request)

    async def _run_refresh(self, target: KnowledgeRefreshTarget, request: _ScheduledRefresh) -> None:
        from mindroom.knowledge.refresh_runner import refresh_knowledge_binding_in_subprocess  # noqa: PLC0415

        try:
            async with self._refresh_semaphore():
                config = self._current_config(target, request)
                result = await refresh_knowledge_binding_in_subprocess(
                    target.base_id,
                    config=config,
                    runtime_paths=request.runtime_paths,
                    execution_identity=request.execution_identity,
                    force_reindex=request.force_reindex,
                    health_recorder=(
                        request.health_recorder
                        if config is request.config
                        else capture_embedder_health_recorder(config)
                    ),
                )
        except Exception as exc:
            answered = [waiter for waiter in request.waiters if not waiter.done()]
            for waiter in answered:
                waiter.set_exception(exc)
            if answered:
                return
            raise
        for waiter in request.waiters:
            if not waiter.done():
                waiter.set_result(result)

    def _current_config(self, target: KnowledgeRefreshTarget, request: _ScheduledRefresh) -> Config:
        saved = request.config
        live = (self.config_provider() if self.config_provider is not None else None) or saved
        base_id = target.base_id
        saved_base = saved.knowledge_bases.get(base_id)
        # Check the published base before reattaching any overlay from the request.
        live_base = live.knowledge_bases.get(base_id)
        incoming = self.policy_config_provider() if self.policy_config_provider is not None else live
        incoming_base = incoming.knowledge_bases.get(base_id)
        files_only = (
            saved_base is not None
            and saved_base.mode == "files"
            and live_base is not None
            and live_base.mode == "files"
            and (incoming_base is None or incoming_base.mode == "files")
        )
        if (
            incoming is not live
            and not files_only
            and (incoming.ai_policy is not None or live.ai_policy is not None)
            and (
                incoming.memory.embedder != live.memory.embedder
                or allowed_tags(incoming.ai_policy, "embedding") != allowed_tags(live.ai_policy, "embedding")
                or _chunk_context_route(incoming, base_id) != _chunk_context_route(live, base_id)
            )
        ):
            raise _refresh_policy_changed(base_id)
        agent_live = (
            _check_agent_refresh_policy(request.policy_agent, base_id, saved, live, incoming)
            if request.policy_agent is not None
            else None
        )
        staged = live.model_stage is not None or saved.model_stage is not None
        policy_active = live.ai_policy is not None or saved.ai_policy is not None or agent_live is not None
        if live is saved or (not staged and not policy_active):
            return saved
        saved_model = saved_base.chunk_context_model if saved_base else None
        live_model = live_base.chunk_context_model if live_base else None
        model = saved_model or live_model
        refs = (model, *fallback_references(live.models, model)) if model and model in live.models else (model,)
        if (
            saved.ai_policy != live.ai_policy
            or saved.memory.embedder != live.memory.embedder
            or (saved_base and live_base and (saved_base.mode, saved_model) != (live_base.mode, live_model))
            or any(saved.models.get(ref) != live.models.get(ref) for ref in refs if ref is not None)
        ):
            if not policy_active:
                msg = "Knowledge refresh configuration changed; retry after reload."
                raise ValueError(msg)
            raise _refresh_policy_changed(base_id)
        stage_changed = staged and (
            saved.model_stage != live.model_stage
            or [entry.reload_state() for entry in saved.plugins] != [entry.reload_state() for entry in live.plugins]
        )
        if agent_live is not None:
            live = agent_live
        elif (overlay := saved.runtime_knowledge_base_overlay(base_id)) is not None:
            live = live.with_runtime_knowledge_base_overlay(base_id, overlay)
        elif live_base is None and saved_base is not None and not stage_changed:
            # A dashboard save may precede runtime reload.
            return saved
        if target != resolve_refresh_target(
            base_id,
            config=live,
            runtime_paths=request.runtime_paths,
            execution_identity=request.execution_identity,
        ):
            msg = f"Knowledge binding for {base_id!r} changed while waiting to refresh"
            raise ValueError(msg)
        return live

    def _refresh_semaphore(self) -> asyncio.Semaphore:
        if self._refresh_slots is None:
            self._refresh_slots = asyncio.Semaphore(max(self.max_concurrent_refreshes, 1))
        return self._refresh_slots


def _cancel_waiters(request: _ScheduledRefresh) -> None:
    for waiter in request.waiters:
        waiter.cancel()


_runtime_scheduler: KnowledgeRefreshScheduler | None = None


def runtime_refresh_scheduler(
    runtime_paths: RuntimePaths,
) -> KnowledgeRefreshScheduler:
    """Return this process's one refresh scheduler, created with its runtime's refresh limit; a bad value raises.

    The bots, the API, and file memory all schedule through it, so one limit bounds every refresh child.
    """
    global _runtime_scheduler
    if _runtime_scheduler is None:
        _runtime_scheduler = KnowledgeRefreshScheduler(
            max_concurrent_refreshes=_max_concurrent_refreshes(runtime_paths),
        )
    return _runtime_scheduler

"""Debounced config reload and shared response-admission replacement lifecycle."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.config.commit import config_write_lock
from mindroom.config.load_attempt import ConfigLoad, SyncModeChangeError, load_config_attempt
from mindroom.config.reload_status import ConfigReloadStatus
from mindroom.config.yaml_includes import source_files_fingerprint
from mindroom.database_runtime import pending_database_restart
from mindroom.event_journal.opening import describe_event_journal, pending_event_journal_restart
from mindroom.logging_config import get_logger
from mindroom.orchestration.config_updates import build_config_update_plan, configured_entity_names, plugin_change_paths
from mindroom.orchestration.runtime import cancel_logged_task, create_logged_task, request_logged_task_cancel
from mindroom.startup_pinned_settings import has_pending_restart

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
    from pathlib import Path

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.orchestration.config_updates import ConfigUpdatePlan
    from mindroom.response_admission import ResponseAdmissionGate

__all__ = ["ConfigReloadLifecycle", "load_published_config", "load_startup_config"]

logger = get_logger(__name__)

_CONFIG_RELOAD_DEBOUNCE_SECONDS = 2.0
_REPLACEMENT_DRAIN_IDLE_POLL_SECONDS = 0.5
_REPLACEMENT_DRAIN_WARNING_AFTER_SECONDS = 30.0
_REPLACEMENT_DRAIN_WARNING_INTERVAL_SECONDS = 30.0
# The in-flight count includes responses still queued behind a conversation lock,
# so a busy install may never observe a fully idle moment. Bound the wait rather
# than letting a replacement be deferred forever.
_REPLACEMENT_DRAIN_FORCE_AFTER_SECONDS = 600.0


@dataclass
class _ReplacementDrainState:
    """Track response-drain state for one replacement apply."""

    wait_started_at: float | None = None
    last_warning_at: float | None = None

    @property
    def waiting_for_idle(self) -> bool:
        """Return whether a response-drain window has started."""
        return self.wait_started_at is not None

    def begin_wait(self, *, now: float) -> None:
        """Start a fresh response-drain window."""
        self.wait_started_at = now
        self.last_warning_at = None

    def wait_seconds(self, now: float) -> float:
        """Return how long the current drain window has been waiting."""
        if self.wait_started_at is None:
            return 0.0
        return now - self.wait_started_at

    def should_warn(
        self,
        *,
        now: float,
        warning_after_seconds: float,
        warning_interval_seconds: float,
    ) -> bool:
        """Return whether the current drain should emit a warning."""
        if self.wait_started_at is None or self.wait_seconds(now) < warning_after_seconds:
            return False
        if self.last_warning_at is None:
            return True
        return now - self.last_warning_at >= warning_interval_seconds

    def mark_warning(self, now: float) -> None:
        """Record the time a drain warning was logged."""
        self.last_warning_at = now

    def should_force_apply(self, *, now: float, force_after_seconds: float) -> bool:
        """Return whether the drain has waited long enough to stop deferring."""
        return self.wait_started_at is not None and self.wait_seconds(now) >= force_after_seconds


def load_published_config(
    runtime_paths: RuntimePaths,
    *,
    api_enabled: bool,
    shutdown_pending: Callable[[], bool] | None = None,
    validate: Callable[[Config], None] | None = None,
) -> ConfigLoad:
    """Load the config once, publishing it to the embedded dashboard API when one runs.

    With the API embedded, this load is the dashboard's only one, so the runtime
    and the dashboard always see the same validated config.
    """
    if shutdown_pending is not None and shutdown_pending():
        return ConfigLoad(config=None, source_fingerprint=None, source_files=None, uses_includes=None, superseded=True)
    if not api_enabled:
        return load_config_attempt(runtime_paths, validate=validate)
    from mindroom.api import main as api_main  # noqa: PLC0415
    from mindroom.api.config_lifecycle import load_config_into_app  # noqa: PLC0415

    return load_config_into_app(runtime_paths, api_main.app, shutdown_pending=shutdown_pending, validate=validate)


async def load_startup_config(runtime_paths: RuntimePaths, *, api_enabled: bool) -> Config:
    """Bind the embedded API to this runtime and load the config startup applies.

    The API serves only after this returns, so no request sees it without config,
    and the dashboard keeps that config while the homeserver is unreachable.
    A failed load fails startup.
    """
    if api_enabled:
        from mindroom.api import main as api_main  # noqa: PLC0415

        api_main.initialize_api_app(api_main.app, runtime_paths)
    # Config validation executes plugin modules and walks the filesystem;
    # keep it off the event loop (#1260).
    published = await asyncio.to_thread(load_published_config, runtime_paths, api_enabled=api_enabled)
    return published.loaded_config()


@dataclass
class ConfigReloadLifecycle:
    """Own debounced config reloads and serialized replacement admission.

    The orchestrator stays the owner of applying a plan (restarting bots,
    reconciling accounts and rooms). This collaborator owns when a config
    reload runs, how it is diffed into a plan, and the global admission window
    shared by config reloads and asynchronous MCP catalog replacements.
    """

    runtime_paths: RuntimePaths
    is_running: Callable[[], bool]
    current_config: Callable[[], Config]
    agent_bots: Callable[[], Mapping[str, AgentBot]]
    load_config: Callable[[], ConfigLoad]
    apply_update_plan: Callable[[Config, ConfigUpdatePlan], Awaitable[bool]]
    response_admission_gate: ResponseAdmissionGate
    before_runtime_replacement: Callable[[], Awaitable[None]]
    # Rebinds runtime consumers of the published API config: a load that changes no effective
    # config, such as a comment edit, still advances the API generation they are bound to.
    rebind_published_config_consumers: Callable[[], None]
    # Releases the background script launch fence a reload took; launches read the applied config this publishes.
    finish_reload: Callable[[], Awaitable[None]]
    # Presentation writes run after reply admission reopens.
    after_reload: Callable[[], Awaitable[None]]
    # Shared with manual plugin reloads and MCP catalog-change handling so no
    # two publication flows can interleave their read-plan-apply sequences.
    config_update_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    shutdown_pending: Callable[[], bool] = lambda: False
    matrix_enabled: bool = True
    _response_admission_apply_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    _reload_task: asyncio.Task | None = field(default=None, init=False)
    _requested_at: float | None = field(default=None, init=False)
    # Set by process shutdown, after which no file edit is loaded or applied.
    _cancelled: bool = field(default=False, init=False)
    # Every file the config watcher covers besides config.yaml: the files of the last load that succeeded, even when
    # it changed nothing, plus the files each failed load since then reached.
    watched_source_files: frozenset[Path] = field(default=frozenset(), init=False)
    # The last config whose complete update plan returned successfully.
    _fully_applied_config: Config | None = field(default=None, init=False, repr=False)
    # A transition target that may have published only part of its runtime state.
    _incomplete_config: Config | None = field(default=None, init=False, repr=False)
    # Saves must not promise a conflicting mode while this roster is entering service.
    _admitted_config: Config | None = field(default=None, init=False, repr=False)
    status: ConfigReloadStatus = field(default_factory=ConfigReloadStatus, init=False)

    @property
    def fully_applied_config(self) -> Config | None:
        """Return the last config whose complete update plan returned, never a pending or failed transition."""
        return self._fully_applied_config

    def _record_applied(self, config: Config) -> None:
        """Acknowledge source bytes only after their complete runtime publication."""
        self._fully_applied_config = config
        self.status = ConfigReloadStatus(
            status="restart_required" if has_pending_restart(config, self.runtime_paths) else "applied",
            fingerprint=config.source_fingerprint,
        )

    def _warn_pending_store_restarts(self, config: Config) -> None:
        # Saved store edits are adopted for display, but cannot move the running stores.
        if pending_event_journal_restart(config, self.runtime_paths):
            logger.warning(
                "config_reload_event_journal_pending_restart",
                reason="the event journal in force was opened at startup and cannot change until restart",
                requested=describe_event_journal(config.event_journal, self.runtime_paths),
            )

        if pending_database_restart(config, self.runtime_paths):
            logger.warning(
                "config_reload_database_pending_restart",
                reason="session storage and workflow run database settings are pinned until restart",
            )

    def request_reload(self) -> None:
        """Queue a debounced config reload; startup applies a request made before the runtime runs once it publishes."""
        if self.shutting_down:
            return
        self._requested_at = asyncio.get_running_loop().time()
        if self._reload_task is not None and not self._reload_task.done():
            logger.info("Configuration reload already queued; extending debounce window")
            return
        if not self.is_running():
            logger.info("Configuration change recorded until the runtime runs")
            if not self._starting():
                return
        else:
            self.status = ConfigReloadStatus(status="pending")
            logger.info("Queued configuration reload")
        self._reload_task = create_logged_task(
            self._run_reload_loop(),
            name="config_reload",
            failure_message="Queued config reload failed",
            context=Context(),
        )

    def record_load_sources(self, source_files: frozenset[Path] | None, *, loaded: bool) -> None:
        """Keep the config watcher on every file a load read.

        A failed load adds the files it reached, so fixing a newly added include
        file that the last good config never read still triggers the retry.
        """
        if loaded:
            self.watched_source_files = source_files or frozenset()
        elif source_files:
            self.watched_source_files |= source_files

    @property
    def shutting_down(self) -> bool:
        """Return whether the signal or the runtime has closed reload admission."""
        return self._cancelled or self.shutdown_pending()

    def _starting(self) -> bool:
        """Return whether the runtime has not run yet, as opposed to having stopped."""
        return not self.shutting_down and not self.is_running() and self._fully_applied_config is None

    def startup_published(self, config: Config) -> None:
        """Acknowledge startup's config and reopen admission, under the apply lock; reload if its files changed since."""
        self.response_admission_gate.startup_hold = False
        self.response_admission_gate.reopen()
        if self._fully_applied_config is not None:
            # A reload that ran while startup waited for first syncs keeps the last-good and incomplete records.
            return
        self._record_applied(config)
        if self._requested_at is not None or _source_fingerprint_on_disk(config, self.runtime_paths) != (
            config.source_fingerprint
        ):
            self.request_reload()

    def begin_shutdown(self) -> None:
        """Close admission and cancel a queued reload without waiting for its cleanup."""
        if self._cancelled:
            return
        self._cancelled = True
        self._requested_at = None
        request_logged_task_cancel(self._reload_task)

    async def cancel(self) -> None:
        """Join the reload cancelled at shutdown, without cancelling its cleanup again."""
        self.begin_shutdown()
        await cancel_logged_task(self._reload_task)
        self._reload_task = None
        self.status = ConfigReloadStatus()

    async def _load_reload_snapshot(self) -> ConfigLoad | None:
        # Config validation executes plugin modules and walks the filesystem;
        # keep it off the event loop (#1260). The load runs before the admission
        # lock, so the embedded dashboard sees an edit as soon as it loads, even
        # while another replacement drains responses; a dashboard save against
        # the previous config would otherwise overwrite the edit. The runtime
        # adopts nothing until planning under the admission lock succeeds.
        async with self.config_update_lock:
            if self.shutting_down:
                return None
            published = await asyncio.to_thread(self.load_config)
        # A dashboard save or runtime swap committed during the load may have
        # superseded this read. Let the watcher queue the reload of the newer edit.
        if self.shutting_down or published.superseded:
            return None
        self.record_load_sources(published.source_files, loaded=published.config is not None)
        if isinstance(published.error, SyncModeChangeError):
            self.rebind_published_config_consumers()
        return published

    def validate_matrix_sync_mode(self, config: Config) -> None:
        """Require storage evidence before switching the transport of any retained Matrix bot."""
        current = self.current_config()
        requested = config.matrix_sync.mode
        if not self.matrix_enabled:
            return
        names = set(configured_entity_names(config))
        if (
            (admitted := self._admitted_config) is not None
            and requested != admitted.matrix_sync.mode
            and (entering := names.intersection(configured_entity_names(admitted)))
        ):
            msg = (
                f"Cannot switch Matrix sync mode for {min(entering)}: a {admitted.matrix_sync.mode} reload is applying."
            )
            raise SyncModeChangeError(msg)
        if requested == current.matrix_sync.mode:
            return
        # The configured roster also covers startup before the fleet is built.
        bots = self.agent_bots()
        retained = {name: bots.get(name) for name in names}
        configured = set(configured_entity_names(current))
        proven = any(bot is not None and bot.stored_sync_mode == requested for bot in retained.values())
        for name, bot in sorted(retained.items()):
            if bot is None and name not in configured:
                continue
            mode = bot.stored_sync_mode if bot is not None else None
            if mode is None and proven and bot is not None and not (bot.running or bot.opening_sync_store):
                continue  # Recovery can restart a deferred bot on the restored config.
            if mode != requested:
                reason = f"storage is bound to {mode}" if mode is not None else "storage mode is not yet known"
                msg = (
                    f"Cannot switch Matrix sync mode for {name}: {reason}. "
                    f"Restore matrix_sync.mode: {mode or current.matrix_sync.mode}."
                )
                raise SyncModeChangeError(msg)

    async def _update_config(self) -> bool | None:
        """Reload config, returning whether agents changed or ``None`` when superseded."""
        published = await self._load_reload_snapshot()
        if published is None:
            return None
        if published.error is not None:
            self.status = ConfigReloadStatus(status="failed", fingerprint=published.failure_receipt_fingerprint)
        new_config = published.loaded_config()
        self.status = ConfigReloadStatus(status="pending", fingerprint=new_config.source_fingerprint)
        async with self._response_admission_apply_lock:
            if self.shutting_down:
                return None
            runtime_config = self.current_config()
            if self._fully_applied_config is None:
                self._fully_applied_config = runtime_config
            current_config = self._fully_applied_config
            self.validate_matrix_sync_mode(new_config)

            self._warn_pending_store_restarts(new_config)

            current_effective_config = current_config.effective_reload_state()
            new_effective_config = new_config.effective_reload_state()
            runtime_effective_config = runtime_config.effective_reload_state()
            if (
                self._incomplete_config is None
                and current_effective_config == new_effective_config == runtime_effective_config
            ):
                logger.info("Configuration content unchanged; skipping publication")
                self._record_applied(new_config)
                self.rebind_published_config_consumers()
                return False
            repair_config = self._incomplete_config
            if repair_config is None and runtime_effective_config != current_effective_config:
                repair_config = runtime_config
            requested_plan = None
            if repair_config is not None:
                logger.warning(
                    "config_reload_repairing_partial_publication",
                    action="restore last successful config before applying requested config",
                )
            else:
                # The bot inventory changes only under the admission lock held here,
                # so this plan is still exact when the apply runs after any drain.
                requested_plan = self._plan_config_transition(current_config, new_config)

            updated: bool | None = None

            async def apply_update_steps() -> None:
                nonlocal updated
                updated = await self._apply_config_update_steps(
                    fully_applied_config=current_config,
                    requested_config=new_config,
                    repair_config=repair_config,
                    requested_plan=requested_plan,
                )

            applied = await self._apply_after_response_drain(
                apply_update_steps,
                operation_name="configuration reload",
                request_is_current=self._reload_publication_is_current,
                wait_for_idle=requested_plan is None or requested_plan.requires_response_drain,
            )
            if not applied or updated is None or self.shutting_down:
                return None
            await self.after_reload()
            return updated

    def _admit_config_apply(self, config: Config) -> bool:
        """Reserve the incoming roster before account prep, or yield to a write that won first."""
        with config_write_lock(self.runtime_paths):
            if _source_fingerprint_on_disk(config, self.runtime_paths) != config.source_fingerprint:
                return False
            self._admitted_config = config
            return True

    @property
    def changing_sync_mode(self) -> bool:
        """Whether a reload has been admitted but not yet published its new transport."""
        admitted = self._admitted_config
        return admitted is not None and admitted.matrix_sync.mode != self.current_config().matrix_sync.mode

    async def _apply_config_update_steps(
        self,
        *,
        fully_applied_config: Config,
        requested_config: Config,
        repair_config: Config | None,
        requested_plan: ConfigUpdatePlan | None,
    ) -> bool | None:
        """Restore the last-good state when needed, then apply the requested config."""
        updated = False
        async with self.config_update_lock:
            try:
                if (
                    not await run_blocking_until_complete(self._admit_config_apply, requested_config)
                    or self.shutting_down
                ):
                    return None
                self.validate_matrix_sync_mode(requested_config)
                if repair_config is not None:
                    self._incomplete_config = repair_config
                    repair_plan = self._plan_config_transition(repair_config, fully_applied_config)
                    updated = await self.apply_update_plan(repair_config, repair_plan)
                    self._incomplete_config = None
                if self.shutting_down:
                    return updated
                if fully_applied_config.effective_reload_state() != requested_config.effective_reload_state():
                    self._incomplete_config = requested_config
                    plan = requested_plan or self._plan_config_transition(fully_applied_config, requested_config)
                    requested_updated = await self.apply_update_plan(fully_applied_config, plan)
                    updated = updated or requested_updated
                    self._incomplete_config = None
                self._fully_applied_config = requested_config
            finally:
                self._admitted_config = None
                # New script launches read the applied config, so the reload's launch fence ends only once it is
                # published or the reload failed, and still under the lock, so a plugin reload waiting for it never
                # shares a fence this reload then ends.
                await self.finish_reload()
        if not self.shutting_down:
            self._record_applied(requested_config)
        return updated

    def _plan_config_transition(self, current_config: Config, new_config: Config) -> ConfigUpdatePlan:
        """Build one config transition plan against the current bot inventory."""
        return build_config_update_plan(
            current_config=current_config,
            new_config=new_config,
            bots=self.agent_bots(),
            plugin_changes=plugin_change_paths(current_config, new_config),
        )

    def _reload_publication_is_current(self) -> bool:
        """Allow direct updates, but skip queued snapshots superseded before publication."""
        if self.shutting_down:
            return False
        if asyncio.current_task() is not self._reload_task:
            return True
        return self.is_running() and self._requested_at is None

    async def _wait_for_reload_debounce(
        self,
        requested_at: float,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Sleep until the debounce window closes for a queued reload request."""
        reload_at = requested_at + _CONFIG_RELOAD_DEBOUNCE_SECONDS
        delay_seconds = reload_at - loop.time()
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

    async def _should_defer_replacement_for_active_responses(
        self,
        *,
        drain_state: _ReplacementDrainState,
        active_response_count: int,
        loop: asyncio.AbstractEventLoop,
        operation_name: str,
    ) -> bool:
        """Return whether one replacement apply should keep waiting for responses.

        Only called with responses actually in flight: the caller applies
        immediately when ``close_if_idle()`` succeeds.
        """
        now = loop.time()
        if not drain_state.waiting_for_idle:
            logger.info(
                "Deferring replacement until active responses finish",
                operation=operation_name,
                active_response_count=active_response_count,
            )
            drain_state.begin_wait(now=now)
        elif drain_state.should_warn(
            now=now,
            warning_after_seconds=_REPLACEMENT_DRAIN_WARNING_AFTER_SECONDS,
            warning_interval_seconds=_REPLACEMENT_DRAIN_WARNING_INTERVAL_SECONDS,
        ):
            logger.warning(
                "Replacement still waiting for active responses to finish",
                operation=operation_name,
                active_response_count=active_response_count,
                drain_wait_seconds=round(drain_state.wait_seconds(now), 1),
            )
            drain_state.mark_warning(now)

        if drain_state.should_force_apply(
            now=now,
            force_after_seconds=_REPLACEMENT_DRAIN_FORCE_AFTER_SECONDS,
        ):
            logger.error(
                "Applying replacement while responses are still active",
                operation=operation_name,
                active_response_count=active_response_count,
                drain_wait_seconds=round(drain_state.wait_seconds(now), 1),
                timeout_seconds=_REPLACEMENT_DRAIN_FORCE_AFTER_SECONDS,
            )
            return False

        await asyncio.sleep(_REPLACEMENT_DRAIN_IDLE_POLL_SECONDS)
        return True

    async def _apply_with_closed_admission(
        self,
        operation: Callable[[], Awaitable[None]],
        *,
        replaces_runtime: bool,
    ) -> None:
        """Apply one replacement with admission already closed, then always reopen it.

        Callers must close the gate immediately before calling, with no await in
        between, so nothing can be admitted into the window. Only an operation
        that replaces runtime runs the replacement hook, which cancels exports.

        The gate is closed but not held for the duration: applying the plan stops
        bots, and stopping a bot drains its detached responses, so holding the
        gate here would stall that drain until it cancelled the very responses
        this flow exists to protect.
        """
        assert self.response_admission_gate.closed, "admission must be closed before applying"
        try:
            if replaces_runtime:
                await self.before_runtime_replacement()
            await operation()
        finally:
            self.response_admission_gate.reopen()

    @asynccontextmanager
    async def startup_publication_admission(self) -> AsyncIterator[asyncio.Lock]:
        """Hold response admission closed until startup publishes, and reopen it between runtime replacements.

        Startup's wait for first syncs does not hold the apply lock, so a reload can replace a bot that never syncs.
        Startup publishes under the yielded apply lock, so never while a replacement is mid-apply.
        """
        gate = self.response_admission_gate
        gate.startup_hold = True
        gate.close()
        try:
            yield self._response_admission_apply_lock
        finally:
            if gate.startup_hold:
                # Startup ended unpublished.
                async with self._response_admission_apply_lock:
                    gate.startup_hold = False
                    gate.reopen()
        await self.after_reload()

    async def apply_with_response_admission(
        self,
        operation: Callable[[], Awaitable[None]],
        *,
        operation_name: str,
        request_is_current: Callable[[], bool],
    ) -> None:
        """Run one global serialized replacement after a bounded response drain.

        Config reloads acquire the same serialization lock from their debounced
        task and use the same drain helper. MCP catalog changes call this from
        an orchestrator-owned background task so an admitted tool call cannot
        wait on its own slot. The drain defers for at most 600 seconds before
        closing admission over a forced apply.
        """
        async with self._response_admission_apply_lock:
            await self._apply_after_response_drain(
                operation,
                operation_name=operation_name,
                request_is_current=request_is_current,
            )

    async def _apply_after_response_drain(
        self,
        operation: Callable[[], Awaitable[None]],
        *,
        operation_name: str,
        request_is_current: Callable[[], bool],
        wait_for_idle: bool = True,
    ) -> bool:
        """Drain responses, and report whether the serialized operation was applied.

        ``wait_for_idle=False`` is only for an operation that replaces no runtime,
        so it neither waits for responses nor runs the replacement hook.
        """
        loop = asyncio.get_running_loop()
        drain_state = _ReplacementDrainState()
        while request_is_current():
            if self.response_admission_gate.close_if_idle():
                if drain_state.waiting_for_idle:
                    logger.info(
                        "Active responses finished; applying replacement",
                        operation=operation_name,
                    )
                break
            if wait_for_idle and await self._should_defer_replacement_for_active_responses(
                drain_state=drain_state,
                active_response_count=self.response_admission_gate.in_flight_response_count,
                loop=loop,
                operation_name=operation_name,
            ):
                continue
            self.response_admission_gate.close()
            break
        else:
            return False

        await self._apply_with_closed_admission(operation, replaces_runtime=wait_for_idle)
        return True

    async def _apply_queued_config_reload(self) -> None:
        """Apply one queued config reload attempt and log the result."""
        if self.shutting_down:
            return
        self._requested_at = None
        self.status = ConfigReloadStatus(status="pending")
        logger.info("Configuration file changed, checking for updates...")
        try:
            updated = await self._update_config()
        except Exception as exc:
            if self.status.status != "failed":
                self.status = ConfigReloadStatus(status="failed", fingerprint=self.status.fingerprint)
            if isinstance(exc, SyncModeChangeError):
                logger.warning("config_reload_matrix_sync_mode_rejected", action=str(exc))
            else:
                logger.exception("Configuration update failed; will retry if a new change is queued")
            return
        if updated is None:
            logger.info("Configuration reload superseded before publication; skipping")
        elif updated:
            logger.info("Configuration update applied to affected agents")
        else:
            logger.info("Configuration update applied without restarting agents")

    async def _run_reload_loop(self) -> None:
        """Apply queued config reloads after debounce and response drain."""
        current_task = asyncio.current_task()
        loop = asyncio.get_running_loop()

        try:
            while not self.shutting_down and self._requested_at is not None:
                requested_at = self._requested_at
                await self._wait_for_reload_debounce(requested_at, loop)
                if self._requested_at != requested_at:
                    # A newer config change superseded the current one.
                    continue
                if self.is_running():
                    await self._apply_queued_config_reload()
                    continue
                if not self._starting():
                    return
                # Startup applies the kept request once it publishes, but the
                # dashboard loads the edit now, so a dashboard save made while
                # MindRoom starts cannot write over it.
                await self._load_reload_snapshot()
                if self._requested_at == requested_at:
                    return
        finally:
            if self._reload_task is current_task:
                self._reload_task = None


def _source_fingerprint_on_disk(config: Config, runtime_paths: RuntimePaths) -> str | None:
    """Return the fingerprint of the files ``config`` was loaded from, as they are now; None if one is gone."""
    if not config.source_files:
        return config.source_fingerprint
    try:
        digests = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in config.source_files}
    except OSError:
        return None
    return source_files_fingerprint(runtime_paths.config_path, digests)

"""Schedule evidence-gated skill reviews per agent, private instance, and conversation."""

from __future__ import annotations

import asyncio
import contextvars
import difflib
import json
import re
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Protocol

from mindroom.background_tasks import create_background_task, retry_delay_seconds, run_blocking_until_complete
from mindroom.constants import DEFAULT_COMPACTION_TIMEOUT_SECONDS, SKIP_MENTIONS_KEY
from mindroom.entity_resolution import persisted_bot_user_ids
from mindroom.history.run_visibility import is_model_history_visible_run
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix_content_keys import SKILL_REVIEW_NOTICE_CONTENT_KEY
from mindroom.redaction import redact_sensitive_text
from mindroom.requester_identity import is_human_requester_id
from mindroom.runtime_resolution import resolve_agent_execution, resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.auto_compact import (
    AUTO_COMPACTION_COOLDOWN_SECONDS,
    AutoCompactionOutcome,
    compact_recent_oversized_skill,
)
from mindroom.skill_learning.library import archive_unused_skills
from mindroom.skill_learning.reviewer import editor_model_name, review_conversation
from mindroom.skill_learning.tools import ReviewFile, ReviewProgress, library_turn
from mindroom.skill_learning.transcript import (
    P3Evidence,
    build_session_digest,
    p3_signals,
    run_called_skill_manage,
    turn_p3_evidence,
    unreviewed_runs,
)
from mindroom.tool_system.runtime_context import payload_logging_vetoed
from mindroom.tool_system.skills import agent_workspace_skills_root

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection
    from pathlib import Path

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.llm.runs import RunRecord
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["SkillReviewRunner"]

logger = get_logger(__name__)
# Diff characters a notice carries per file and in total, so the event stays far below Matrix's 64 KiB limit.
_NOTICE_FILE_DIFF_CHARS = 4_000
_NOTICE_DIFF_CHARS = 12_000
_MAX_RECENT_ENTRIES = 1024
_MIN_COMPACTION_ERROR_BACKOFF_SECONDS = 300
_MIN_AUTO_COMPACTION_TIMEOUT_SECONDS = int(DEFAULT_COMPACTION_TIMEOUT_SECONDS)
_INITIAL_SKILL_COMPACTION_BACKOFF_SECONDS = 3_600


def _store_recent[K, T](entries: OrderedDict[K, T], key: K, value: T) -> None:
    entries[key] = value
    entries.move_to_end(key)
    if len(entries) > _MAX_RECENT_ENTRIES:
        entries.popitem(last=False)


class _NoticeBot(Protocol):
    """The agent bot a review's notice is sent as."""

    running: bool
    client: nio.AsyncClient | None

    async def latest_thread_event_id_if_needed(self, room_id: str, thread_id: str) -> str | None: ...


@dataclass(frozen=True)
class _ReviewScope:
    """A conversation and the execution identity of the turn that triggered its review."""

    agent: str
    session: str
    identity: ToolExecutionIdentity | None

    def key(self, config: Config, runtime_paths: RuntimePaths) -> str:
        """Return the conversation's key: its agent, private worker scope, and session."""
        execution = resolve_agent_execution(self.agent, config, runtime_paths, execution_identity=self.identity)
        worker = f"{execution.worker_key}:" if execution.is_private else ""
        return f"{self.agent}:{worker}{self.session}"


def _load_turn_runs(config: Config, runtime_paths: RuntimePaths, scope: _ReviewScope, run_id: str) -> list[RunRecord]:
    storage = create_session_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    runs = storage.agent_run_with_predecessor(scope.session, scope.agent, run_id)
    return runs if runs and is_model_history_visible_run(runs[0]) else []


def _qualified_transcript(
    config: Config,
    runtime_paths: RuntimePaths,
    scope: _ReviewScope,
    after_run_id: str | None,
    through_run_id: str,
    is_human_sender: Callable[[str], bool],
) -> str | None:
    storage = create_session_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    session = storage.load_session(scope.session)
    if session is None:
        return None
    runs = unreviewed_runs(session, after_run_id=after_run_id, include_interrupted=True)
    end = next((i for i, run in enumerate(runs, 1) if run.run_id == through_run_id), 0)
    runs = runs[:end]
    if not p3_signals(runs, is_human_sender=is_human_sender):
        return None
    summary = session.summary.text if session.summary is not None else None
    return build_session_digest(runs, summary=summary, is_human_sender=is_human_sender)


def _review_log_context(scope: _ReviewScope, correlation_id: str) -> dict[str, str]:
    """Return the log fields of the reviewed conversation and the response that made it due."""
    identity = scope.identity
    fields = {
        "agent_id": scope.agent,
        "session_id": scope.session,
        "requester_id": identity.requester_id if identity is not None else None,
        "room_id": identity.room_id if identity is not None else None,
        "thread_id": identity.resolved_thread_id if identity is not None else None,
        "correlation_id": correlation_id,
        # Like the review's usage rows.
        "kind": "skill_learning",
    }
    return {key: value for key, value in fields.items() if value is not None}


def _skills_root(config: Config, runtime_paths: RuntimePaths, scope: _ReviewScope) -> Path:
    """Return the workspace skills directory that this conversation's reviews maintain."""
    storage = resolve_agent_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    return agent_workspace_skills_root(storage.workspace(config, runtime_paths).root)


@dataclass
class _WorkspaceCompactionState:
    agent: str
    next_at: float = float("-inf")
    failures: int = 0
    # Keep recent failures in retry order, keyed by (directory, editor alias or None for publication).
    skill_backoff: OrderedDict[tuple[str, str | None], tuple[int, float]] = field(default_factory=OrderedDict)


@dataclass
class SkillReviewRunner:
    """Own skill review, compaction, and earned notice lifecycles."""

    runtime_paths: RuntimePaths
    bot_provider: Callable[[str], _NoticeBot | None]
    logging_config_provider: Callable[[], Config | None] | None = None
    _watermarks: OrderedDict[str, str] = field(default_factory=OrderedDict, init=False)
    _last_attempt_at: OrderedDict[str, float] = field(default_factory=OrderedDict, init=False)
    _pending: OrderedDict[str, P3Evidence] = field(default_factory=OrderedDict, init=False)
    _reviews: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False)
    _notices: dict[asyncio.Task[None], str] = field(default_factory=dict, init=False)
    _compactions: dict[Path, tuple[str, asyncio.Task[None]]] = field(default_factory=dict, init=False)
    _compaction_state: OrderedDict[Path, _WorkspaceCompactionState] = field(default_factory=OrderedDict, init=False)
    # Work from a review shares one agent lifetime. Invalidation retires the token before draining.
    _lifetimes: dict[str, object] = field(default_factory=dict, init=False)
    _fenced_agents: set[str] = field(default_factory=set, init=False)
    _stopped: bool = field(default=False, init=False)

    def cancel(
        self,
        config: Config,
        *,
        agent_name: str,
        session_id: str,
        identity: ToolExecutionIdentity | None,
    ) -> None:
        """Stop the superseded review, without cancelling its notice or workspace compaction."""
        key = _ReviewScope(agent_name, session_id, identity).key(config, self.runtime_paths)
        if (task := self._reviews.get(key)) is not None and not task.cancelling():
            task.cancel()

    def _is_current(self, agent: str, lifetime: object) -> bool:
        return not self._stopped and self._lifetimes.get(agent) is lifetime

    def _remember(self, key: str, evidence: P3Evidence) -> P3Evidence:
        if evidence.error_count or evidence.signals() or evidence.retry_candidate:
            pending = self._pending.get(key, P3Evidence())
            pending.merge(evidence)
            _store_recent(self._pending, key, pending)
        return self._pending.get(key, evidence)

    async def maybe_review(
        self,
        config: Config,
        *,
        agent_name: str,
        session_id: str,
        identity: ToolExecutionIdentity | None,
        run_id: str,
        correlation_id: str,
    ) -> None:
        """Read the just-finished run and its predecessor; check qualifying evidence in the background."""
        if (
            self._stopped
            or agent_name in self._fenced_agents
            or (agent := config.agents.get(agent_name)) is None
            or not agent.skill_learning.enabled
        ):
            return
        settings = agent.skill_learning
        scope = _ReviewScope(agent_name, session_id, identity)
        key = scope.key(config, self.runtime_paths)
        lifetime = self._lifetimes.setdefault(agent_name, object())
        runs = await asyncio.to_thread(_load_turn_runs, config, self.runtime_paths, scope, run_id)
        if not self._is_current(agent_name, lifetime) or not runs:
            return
        run = runs[0]
        historical_bots = persisted_bot_user_ids(self.runtime_paths)

        def is_human_sender(sender: str) -> bool:
            return sender not in historical_bots and is_human_requester_id(sender, config, self.runtime_paths)

        after_run_id = self._watermarks.get(key)
        predecessor = runs[1] if len(runs) > 1 and runs[1].run_id != after_run_id else None
        turn = turn_p3_evidence(run, previous=predecessor, is_human_sender=is_human_sender)
        if turn is None:
            return
        if run_called_skill_manage(run):
            _store_recent(self._watermarks, key, run_id)
            self._pending.pop(key, None)
            return
        evidence = self._remember(key, turn)
        running = self._reviews.get(key)
        if (
            (running is not None and not running.done())
            or time.monotonic() - self._last_attempt_at.get(key, float("-inf")) < settings.cooldown_seconds
            or not (evidence.signals() or evidence.retry_candidate)
        ):
            return
        # Later turns accumulate independently while this candidate is being checked.
        self._pending.pop(key, None)
        task = create_background_task(
            self._review(config, scope, correlation_id, key, run_id, after_run_id, evidence, lifetime, is_human_sender),
            name=f"skill_review:{agent_name}",
            # Keep the response's turn state, such as queued messages, out of the review.
            context=contextvars.Context(),
        )
        self._reviews[key] = task

        def forget(done: asyncio.Task[None]) -> None:
            if self._reviews.get(key) is done:
                del self._reviews[key]
            # The task owns this window of pending evidence until it advances the watermark. Restore it even if
            # cancellation arrived before the coroutine started or the agent's lifetime was retired by a reload.
            if (
                not self._stopped
                and self._watermarks.get(key) == after_run_id
                and (done.cancelled() or done.exception() is not None or not self._is_current(agent_name, lifetime))
            ):
                self._remember(key, evidence)

        task.add_done_callback(forget, context=contextvars.Context())

    @asynccontextmanager
    async def fence_agents(self, agents: Collection[str]) -> AsyncIterator[None]:
        """Drain affected work and block new handoffs while these bots are being torn down."""
        self._fenced_agents.update(agents)
        try:
            if agents:
                await self._invalidate(agents)
            yield
        finally:
            self._fenced_agents.difference_update(agents)

    async def on_config_reload(self, previous_config: Config, new_config: Config) -> None:
        """Invalidate and drain all work using the previous configuration."""
        if self._lifetimes:
            await self._invalidate(set(self._lifetimes))
        # A bot restart retires in-flight work, not its evidence. Only drop scopes no longer in this config.
        retired = previous_config.agents.keys() - new_config.agents.keys()
        for name in previous_config.agents.keys() & new_config.agents.keys():
            previous, current = previous_config.agents[name].private, new_config.agents[name].private
            if (previous.per if previous else None) != (current.per if current else None):
                retired.add(name)
        if retired:
            for scopes in (self._pending, self._watermarks, self._last_attempt_at):
                for key in list(scopes):
                    if key.partition(":")[0] in retired:
                        del scopes[key]
        for root, state in list(self._compaction_state.items()):
            if state.agent in retired:
                del self._compaction_state[root]
                continue
            state.next_at = float("-inf") if state.failures else state.next_at
            state.failures = 0
            state.skill_backoff.clear()

    def begin_shutdown(self) -> None:
        """Fence new reviews and notice sends before the first shutdown await."""
        self._stopped = True

    async def stop(self) -> None:
        """Fence and drain skill maintenance and notices before their bots stop."""
        self.begin_shutdown()
        await self._invalidate(None)

    async def _invalidate(self, agents: Collection[str] | None) -> None:
        if agents is None:
            self._lifetimes.clear()
            self._pending.clear()
        else:
            for name in agents:
                self._lifetimes.pop(name, None)
        tasks = [task for key, task in self._reviews.items() if agents is None or key.partition(":")[0] in agents]
        tasks.extend(task for task, name in self._notices.items() if agents is None or name in agents)
        tasks.extend(task for name, task in self._compactions.values() if agents is None or name in agents)
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _review(
        self,
        config: Config,
        scope: _ReviewScope,
        correlation_id: str,
        key: str,
        run_id: str,
        after_run_id: str | None,
        evidence: P3Evidence,
        lifetime: object,
        is_human_sender: Callable[[str], bool],
    ) -> None:
        transcript = await asyncio.to_thread(
            _qualified_transcript,
            config,
            self.runtime_paths,
            scope,
            after_run_id,
            run_id,
            is_human_sender,
        )
        if not self._is_current(scope.agent, lifetime) or self._watermarks.get(key) != after_run_id:
            return
        if transcript is None:
            # A retry phrase alone isn't enough. Keep partial friction evidence, not the unconfirmed cue.
            if not evidence.signals():
                self._remember(key, P3Evidence(error_count=evidence.error_count, recovery=evidence.recovery))
            return
        previous_attempt = self._last_attempt_at.get(key)
        attempt_at = time.monotonic()
        _store_recent(self._last_attempt_at, key, attempt_at)
        progress = ReviewProgress()
        log_context = _review_log_context(scope, correlation_id)
        try:
            with bound_log_context(**log_context), bind_llm_request_log_context(**log_context):
                skills_root = await self._run_review(config, scope, transcript, lifetime, progress)
        except asyncio.CancelledError:
            if not progress.changes and self._last_attempt_at.get(key) == attempt_at:
                if previous_attempt is None:
                    self._last_attempt_at.pop(key, None)
                else:
                    self._last_attempt_at[key] = previous_attempt
            raise
        # A later chat skill_manage call may have moved this watermark while the review ran.
        if self._is_current(scope.agent, lifetime) and self._watermarks.get(key) == after_run_id:
            _store_recent(self._watermarks, key, run_id)
            if skills_root is not None:
                self._maybe_schedule_compaction(config, scope, skills_root, correlation_id, lifetime)

    def _maybe_schedule_compaction(
        self,
        config: Config,
        scope: _ReviewScope,
        skills_root: Path,
        correlation_id: str,
        lifetime: object,
    ) -> None:
        if scope.agent in self._fenced_agents or not self._is_current(scope.agent, lifetime):
            return
        if (running := self._compactions.get(skills_root)) is not None and not running[1].done():
            return
        state = self._compaction_state.get(skills_root) or _WorkspaceCompactionState(scope.agent)
        if time.monotonic() < state.next_at:
            return
        task = create_background_task(
            self._compact(config, scope, skills_root, correlation_id, lifetime, state),
            name=f"skill_compact:{scope.agent}",
            context=contextvars.Context(),
        )
        self._compactions[skills_root] = (scope.agent, task)

        def forget(done: asyncio.Task[None]) -> None:
            if self._compactions.get(skills_root) == (scope.agent, done):
                del self._compactions[skills_root]

        task.add_done_callback(forget, context=contextvars.Context())

    async def _compact(
        self,
        config: Config,
        scope: _ReviewScope,
        skills_root: Path,
        correlation_id: str,
        lifetime: object,
        state: _WorkspaceCompactionState,
    ) -> None:
        log_context = _review_log_context(scope, correlation_id)
        payload_vetoed = partial(
            payload_logging_vetoed,
            config,
            scope.agent,
            logging_config_provider=self.logging_config_provider,
        )

        def cool_off() -> None:
            state.agent = scope.agent
            state.failures = 0
            state.next_at = time.monotonic() + AUTO_COMPACTION_COOLDOWN_SECONDS
            _store_recent(self._compaction_state, skills_root, state)

        def on_applied(outcome: AutoCompactionOutcome) -> None:
            # Record success before reload can reset failure backoff.
            for key in tuple(state.skill_backoff):
                if key[0] == outcome.directory:
                    del state.skill_backoff[key]
            cool_off()
            logger.info(
                "Automatically compacted learned skill",
                skill=outcome.name,
                before=outcome.before,
                after=outcome.after,
                backup_path=outcome.backup_path,
                summary=None if payload_vetoed() else outcome.summary,
            )

        with bound_log_context(**log_context), bind_llm_request_log_context(**log_context):
            try:
                settings = config.agents[scope.agent].skill_learning
                model_name = editor_model_name(config, self.runtime_paths, scope.agent, scope.identity)
                relevant_failures = [
                    (directory, next_at)
                    for (directory, alias), (_, next_at) in state.skill_backoff.items()
                    if alias is None or alias == model_name
                ]
                now = time.monotonic()
                outcome = await compact_recent_oversized_skill(
                    config,
                    self.runtime_paths,
                    scope.agent,
                    skills_root=skills_root,
                    model_name=model_name,
                    session_id=scope.session,
                    identity=scope.identity,
                    can_apply=lambda: self._is_current(scope.agent, lifetime),
                    timeout_seconds=max(settings.timeout_seconds, _MIN_AUTO_COMPACTION_TIMEOUT_SECONDS),
                    on_applied=on_applied,
                    excluded_directories=frozenset(
                        directory for directory, next_at in relevant_failures if now < next_at
                    ),
                    retry_order=tuple(directory for directory, _ in relevant_failures),
                    logging_config_provider=self.logging_config_provider,
                )
            except Exception as exc:
                outcome = AutoCompactionOutcome(
                    "error",
                    error=redact_sensitive_text(str(exc) or type(exc).__name__, max_length=500),
                )
            if not self._is_current(scope.agent, lifetime):
                return
            if outcome.status == "changed":
                cool_off()
                logger.info("Skill changed during automatic compaction; leaving it alone", skill=outcome.name)
            elif outcome.status == "error":
                state.agent = scope.agent
                now = time.monotonic()
                if outcome.directory is None:
                    state.failures += 1
                    backoff = retry_delay_seconds(
                        state.failures,
                        initial_delay_seconds=_MIN_COMPACTION_ERROR_BACKOFF_SECONDS,
                        max_delay_seconds=AUTO_COMPACTION_COOLDOWN_SECONDS,
                    )
                    state.next_at = now + backoff
                else:
                    state.failures = 0
                    state.next_at = now
                    key = outcome.directory, outcome.retry_model
                    count = state.skill_backoff.get(key, (0, 0.0))[0] + 1
                    backoff = retry_delay_seconds(
                        count,
                        initial_delay_seconds=_INITIAL_SKILL_COMPACTION_BACKOFF_SECONDS,
                        max_delay_seconds=AUTO_COMPACTION_COOLDOWN_SECONDS,
                    )
                    _store_recent(state.skill_backoff, key, (count, now + backoff))
                _store_recent(self._compaction_state, skills_root, state)
                logger.warning(
                    "Automatic skill compaction failed",
                    skill=outcome.name,
                    error=None if payload_vetoed() else outcome.error,
                    backoff=backoff,
                )

    async def _run_review(
        self,
        config: Config,
        scope: _ReviewScope,
        transcript: str,
        lifetime: object,
        progress: ReviewProgress,
    ) -> Path | None:
        settings = config.agents[scope.agent].skill_learning
        try:
            skills_root = await asyncio.to_thread(_skills_root, config, self.runtime_paths, scope)
            # Archival moves whole skill directories, so a chat skill_manage call waits instead of writing into one.
            async with library_turn(skills_root):
                archived = await run_blocking_until_complete(
                    partial(
                        archive_unused_skills,
                        skills_root,
                        archive_after_days=settings.archive_after_days,
                        now=datetime.now(UTC),
                    ),
                )
            if archived:
                logger.info("Archived unused learned skills", archived=archived)
            succeeded = await asyncio.wait_for(
                review_conversation(
                    config=config,
                    runtime_paths=self.runtime_paths,
                    agent_name=scope.agent,
                    session_id=scope.session,
                    identity=scope.identity,
                    skills_root=skills_root,
                    progress=progress,
                    transcript=transcript,
                    logging_config_provider=self.logging_config_provider,
                ),
                timeout=settings.timeout_seconds,
            )
        except TimeoutError:
            logger.info("Skill review reached its timeout")
            return None
        except Exception:
            logger.exception(
                "Skill review failed",
                exc_info=not payload_logging_vetoed(
                    config,
                    scope.agent,
                    logging_config_provider=self.logging_config_provider,
                ),
            )
            return None
        finally:
            # The notice runs on its own, so a new response that stops the review after its writes landed cannot stop
            # the notice too; shutdown and config invalidation send none.
            if settings.notify and progress.changes and self._is_current(scope.agent, lifetime):
                task = create_background_task(
                    self._notify(scope, progress, lifetime),
                    name=f"skill_notice:{scope.agent}",
                )
                self._notices[task] = scope.agent
                task.add_done_callback(lambda done: self._notices.pop(done, None))
        logger.info("Skill review finished", changed=sorted(progress.changes))
        return skills_root if succeeded else None

    async def _notify(self, scope: _ReviewScope, progress: ReviewProgress, lifetime: object) -> None:
        """Tell the conversation which skills its review changed, like Hermes' self-improvement summary."""
        if not self._is_current(scope.agent, lifetime):
            return
        identity = scope.identity
        bot = self.bot_provider(scope.agent)
        client = bot.client if bot is not None and bot.running else None
        if bot is None or client is None or identity is None or identity.channel != "matrix" or not identity.room_id:
            return
        changes = progress.changes
        body = "💾 Skill review: " + " · ".join(f"{action} `{name}`" for name, action in sorted(changes.items()))
        thread_id = identity.resolved_thread_id
        # Like approval events, the reply fallback names the thread's newest event for clients without threads.
        latest = await bot.latest_thread_event_id_if_needed(identity.room_id, thread_id) if thread_id else None

        def write_allowed() -> bool:
            return self._is_current(scope.agent, lifetime) and bot.running and bot.client is client

        if not write_allowed():
            return
        content = build_message_content(
            body,
            thread_event_id=thread_id,
            latest_thread_event_id=latest or thread_id,
            # The marker keeps the notice out of later model context, like compaction notices.
            extra_content={
                "msgtype": "m.notice",
                SKILL_REVIEW_NOTICE_CONTENT_KEY: {"changes": changes, "files": _notice_files(progress.files)},
                SKIP_MENTIONS_KEY: True,
            },
        )
        sent = await send_message_result(
            client,
            identity.room_id,
            content,
            provenance=UNRESTRICTED_OUTPUT,
            write_allowed=write_allowed,
        )
        if sent is None and write_allowed():
            logger.warning("Could not post skill review notice")


def _notice_files(files: dict[tuple[str, str], ReviewFile]) -> list[dict[str, object]]:
    """Describe each file a review changed, with exact line counts and a diff cut at whole lines to fit the budgets."""
    budget = _NOTICE_DIFF_CHARS
    entries: list[dict[str, object]] = []
    for (directory, relative_path), file in files.items():
        if file.before is None and file.after is None:
            continue
        # Lines split on newlines only, so a changed final newline or another line separator is a changed line.
        before, after = (re.findall(r"[^\n]*\n|[^\n]+\Z", text or "") for text in (file.before, file.after))
        # The first two lines are the ---/+++ headers.
        lines = [
            line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
            for line in difflib.unified_diff(before, after, n=2)
        ][2:]
        # A line counts at its escaped JSON size, the most it can add to the event.
        kept, used, limit = 0, 0, min(_NOTICE_FILE_DIFF_CHARS, budget)
        while kept < len(lines) and used + (size := len(json.dumps(lines[kept]))) <= limit:
            used += size
            kept += 1
        diff = "".join(lines[:kept])
        budget -= used
        entry: dict[str, object] = {
            "skill": file.skill,
            "path": f"{directory}/{relative_path}",
            "action": "created" if file.before is None else "removed" if file.after is None else "updated",
            "added": sum(line.startswith("+") for line in lines),
            "removed": sum(line.startswith("-") for line in lines),
        }
        if kept or not lines:
            entry["diff"] = diff
        entries.append({**entry, "diff_truncated": kept < len(lines)})
    return entries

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

from mindroom.background_tasks import create_background_task, run_blocking_until_complete
from mindroom.constants import SKILL_REVIEW_NOTICE_CONTENT_KEY, SKIP_MENTIONS_KEY
from mindroom.entity_resolution import prepared_entity_names_by_user_id
from mindroom.history.run_visibility import is_model_history_visible_run
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.llm.runs import RunRecord
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.requester_identity import mindroom_user_id
from mindroom.runtime_resolution import resolve_agent_execution, resolve_agent_storage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.library import archive_unused_skills
from mindroom.skill_learning.reviewer import review_conversation
from mindroom.skill_learning.tools import ReviewFile, ReviewProgress, library_turn
from mindroom.skill_learning.transcript import (
    P3Evidence,
    build_session_digest,
    p3_signals,
    run_called_skill_manage,
    turn_p3_evidence,
    unreviewed_runs,
)
from mindroom.tool_system.skills import agent_workspace_skills_root

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection
    from pathlib import Path

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["SkillReviewRunner"]

logger = get_logger(__name__)
# Diff characters a notice carries per file and in total, so the event stays far below Matrix's 64 KiB limit.
_NOTICE_FILE_DIFF_CHARS = 4_000
_NOTICE_DIFF_CHARS = 12_000
_MAX_PENDING_CONVERSATIONS = 1024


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


def _managed_senders(config: Config, runtime_paths: RuntimePaths) -> frozenset[str]:
    ids = frozenset(prepared_entity_names_by_user_id(config, runtime_paths))
    internal_user = mindroom_user_id(config, runtime_paths)
    return ids if internal_user is None else ids | {internal_user}


def _load_run(config: Config, runtime_paths: RuntimePaths, scope: _ReviewScope, run_id: str) -> RunRecord | None:
    storage = create_session_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    run = storage.get_run(run_id)
    if (
        isinstance(run, RunRecord)
        and run.agent_id == scope.agent
        and run.session_id == scope.session
        and is_model_history_visible_run(run)
    ):
        return run
    return None


def _qualified_transcript(
    config: Config,
    runtime_paths: RuntimePaths,
    scope: _ReviewScope,
    after_run_id: str | None,
    through_run_id: str,
    managed_senders: Collection[str],
) -> str | None:
    storage = create_session_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    session = storage.load_session(scope.session)
    if session is None:
        return None
    runs = unreviewed_runs(session, after_run_id=after_run_id, include_interrupted=True)
    end = next((i for i, run in enumerate(runs, 1) if run.run_id == through_run_id), 0)
    runs = runs[:end]
    if not p3_signals(runs, managed_senders=managed_senders):
        return None
    summary = session.summary.text if session.summary is not None else None
    return build_session_digest(runs, summary=summary, managed_senders=managed_senders)


def _shared_review_inputs(config: Config) -> tuple[object, ...]:
    """Config used by review providers, model selection, prompts, skill catalog and requester scoping."""
    return (
        config.ai_policy,
        config.models,
        config.room_models,
        config.defaults,
        config.plugins,
        config.debug,
        config.budgets,
        config.bot_accounts,
        config.get_prompt("SKILL_REVIEW_PROMPT"),
        config.get_prompt("SKILL_TRIAGE_PROMPT"),
        config.get_prompt("CODEX_DEFAULT_INSTRUCTIONS"),
        config.get_prompt("INLINE_MEDIA_FALLBACK_PROMPT"),
    )


def _agent_review_inputs(config: Config, name: str) -> tuple[object, ...] | None:
    """Agent inputs used by the reviewer, standing context, catalog, workspace and provider policy."""
    if (agent := config.agents.get(name)) is None:
        return None
    return (
        agent.skill_learning,
        agent.allow_ai_tags,
        agent.model,
        agent.private,
        agent.context_files,
        agent.worker_scope,
        agent.skills,
    )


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
class SkillReviewRunner:
    """Own per-conversation review gating and the lifecycle of reviews and earned notices."""

    runtime_paths: RuntimePaths
    bot_provider: Callable[[str], _NoticeBot | None]
    _watermarks: dict[str, str] = field(default_factory=dict, init=False)
    _last_attempt_at: dict[str, float] = field(default_factory=dict, init=False)
    _pending: OrderedDict[str, P3Evidence] = field(default_factory=OrderedDict, init=False)
    _reviews: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False)
    _notices: dict[asyncio.Task[None], str] = field(default_factory=dict, init=False)
    # A handoff, review and its notice share one agent lifetime. Invalidation retires the token before draining.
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
        """Stop the review a new reply supersedes, without cancelling its earned notice."""
        key = _ReviewScope(agent_name, session_id, identity).key(config, self.runtime_paths)
        if (task := self._reviews.get(key)) is not None and not task.cancelling():
            task.cancel()

    def _is_current(self, agent: str, lifetime: object) -> bool:
        return not self._stopped and self._lifetimes.get(agent) is lifetime

    def _remember(self, key: str, evidence: P3Evidence) -> P3Evidence:
        if evidence.error_count or evidence.signals() or evidence.retry_candidate:
            self._pending.setdefault(key, P3Evidence()).merge(evidence)
            self._pending.move_to_end(key)
            if len(self._pending) > _MAX_PENDING_CONVERSATIONS:
                self._pending.popitem(last=False)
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
        """Read only the just-finished run; check the conversation in the background if evidence qualifies."""
        if self._stopped or agent_name in self._fenced_agents or (agent := config.agents.get(agent_name)) is None:
            return
        settings = agent.skill_learning
        if not settings.enabled:
            return
        scope = _ReviewScope(agent_name, session_id, identity)
        key = scope.key(config, self.runtime_paths)
        lifetime = self._lifetimes.setdefault(agent_name, object())
        run = await asyncio.to_thread(_load_run, config, self.runtime_paths, scope, run_id)
        if not self._is_current(agent_name, lifetime) or run is None:
            return
        if run_called_skill_manage(run):
            self._watermarks[key] = run_id
            self._pending.pop(key, None)
            return
        managed = _managed_senders(config, self.runtime_paths)
        evidence = self._remember(key, turn_p3_evidence(run, managed_senders=managed))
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
            self._review(config, scope, correlation_id, key, run_id, evidence, lifetime, managed),
            name=f"skill_review:{agent_name}",
            # Keep the response's turn state, such as queued messages, out of the review.
            context=contextvars.Context(),
        )
        self._reviews[key] = task

        def forget(done: asyncio.Task[None]) -> None:
            if self._reviews.get(key) is done:
                del self._reviews[key]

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
        """Invalidate and drain the work that relied on inputs changed by config publication."""
        if not self._lifetimes:
            return
        # A managed account roster change can change which historical messages count as human.
        shared_changed = _shared_review_inputs(previous_config) != _shared_review_inputs(new_config) or (
            _managed_senders(previous_config, self.runtime_paths) != _managed_senders(new_config, self.runtime_paths)
        )
        affected = {
            name
            for name in self._lifetimes
            if shared_changed or _agent_review_inputs(previous_config, name) != _agent_review_inputs(new_config, name)
        }
        if affected:
            await self._invalidate(affected)

    def begin_shutdown(self) -> None:
        """Fence new reviews and notice sends before the first shutdown await."""
        self._stopped = True

    async def stop(self) -> None:
        """Fence and drain both reviews and notices before their bots stop."""
        self.begin_shutdown()
        await self._invalidate(None)

    async def _invalidate(self, agents: Collection[str] | None) -> None:
        if agents is None:
            self._lifetimes.clear()
        else:
            for name in agents:
                self._lifetimes.pop(name, None)
        for key in list(self._pending):
            if agents is None or key.partition(":")[0] in agents:
                del self._pending[key]
        tasks = [task for key, task in self._reviews.items() if agents is None or key.partition(":")[0] in agents]
        tasks.extend(task for task, name in self._notices.items() if agents is None or name in agents)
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
        evidence: P3Evidence,
        lifetime: object,
        managed_senders: Collection[str],
    ) -> None:
        after_run_id = self._watermarks.get(key)
        try:
            transcript = await asyncio.to_thread(
                _qualified_transcript,
                config,
                self.runtime_paths,
                scope,
                after_run_id,
                run_id,
                managed_senders,
            )
            if not self._is_current(scope.agent, lifetime) or self._watermarks.get(key) != after_run_id:
                return
            if transcript is None:
                # A retry phrase alone isn't enough. Keep partial friction evidence, not the unconfirmed cue.
                if not evidence.signals():
                    evidence.retry_candidate = False
                    self._remember(key, evidence)
                return
            self._last_attempt_at[key] = time.monotonic()
            log_context = _review_log_context(scope, correlation_id)
            with bound_log_context(**log_context), bind_llm_request_log_context(**log_context):
                await self._run_review(config, scope, transcript, lifetime)
        except asyncio.CancelledError:
            if self._is_current(scope.agent, lifetime) and self._watermarks.get(key) == after_run_id:
                self._remember(key, evidence)
            raise
        # A later chat skill_manage call may have moved this watermark while the review ran.
        if self._is_current(scope.agent, lifetime) and self._watermarks.get(key) == after_run_id:
            self._watermarks[key] = run_id

    async def _run_review(
        self,
        config: Config,
        scope: _ReviewScope,
        transcript: str,
        lifetime: object,
    ) -> None:
        settings = config.agents[scope.agent].skill_learning
        progress = ReviewProgress()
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
            await asyncio.wait_for(
                review_conversation(
                    config=config,
                    runtime_paths=self.runtime_paths,
                    agent_name=scope.agent,
                    session_id=scope.session,
                    identity=scope.identity,
                    skills_root=skills_root,
                    progress=progress,
                    transcript=transcript,
                ),
                timeout=settings.timeout_seconds,
            )
        except TimeoutError:
            logger.info("Skill review reached its timeout")
        except Exception:
            logger.exception("Skill review failed")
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
        if not self._is_current(scope.agent, lifetime) or not bot.running or bot.client is not client:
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
        if await send_message_result(client, identity.room_id, content, provenance=UNRESTRICTED_OUTPUT) is None:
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

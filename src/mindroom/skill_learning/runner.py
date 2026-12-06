"""Schedule evidence-gated skill reviews per agent, private instance, and conversation."""

from __future__ import annotations

import asyncio
import contextvars
import difflib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Protocol

from mindroom.background_tasks import create_background_task, run_blocking_until_complete
from mindroom.constants import SKILL_REVIEW_NOTICE_CONTENT_KEY, SKIP_MENTIONS_KEY
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.runtime_resolution import resolve_agent_execution, resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.library import archive_unused_skills
from mindroom.skill_learning.reviewer import review_conversation
from mindroom.skill_learning.tools import ReviewFile, ReviewProgress, library_turn
from mindroom.skill_learning.transcript import p3_signals, run_called_skill_manage, unreviewed_runs
from mindroom.tool_system.skills import agent_workspace_skills_root

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["SkillReviewRunner"]

logger = get_logger(__name__)
# Diff characters a notice carries per file and in total, so the event stays far below Matrix's 64 KiB limit.
_NOTICE_FILE_DIFF_CHARS = 4_000
_NOTICE_DIFF_CHARS = 12_000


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


@dataclass
class _ReviewAttempt:
    """A review's config generation (None after invalidation) and the runs it covers."""

    generation: int | None
    agent: str
    latest_run_id: str


def _load_session(config: Config, runtime_paths: RuntimePaths, scope: _ReviewScope) -> ConversationSession | None:
    storage = create_session_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    return storage.load_session(scope.session)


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
    runtime = resolve_agent_runtime(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    return agent_workspace_skills_root(runtime.workspace.root)


@dataclass
class SkillReviewRunner:
    """Own the process's watermarks, cooldowns, and running reviews, at most one per conversation."""

    runtime_paths: RuntimePaths
    bot_provider: Callable[[str], _NoticeBot | None]
    _watermarks: dict[str, str] = field(default_factory=dict, init=False)
    _last_attempt_at: dict[str, float] = field(default_factory=dict, init=False)
    _reviews: dict[str, tuple[_ReviewAttempt, asyncio.Task[None]]] = field(default_factory=dict, init=False)
    _generation: int = field(default=0, init=False)
    _stopped: bool = field(default=False, init=False)

    def cancel(
        self,
        config: Config,
        *,
        agent_name: str,
        session_id: str,
        identity: ToolExecutionIdentity | None,
    ) -> None:
        """Stop a conversation's review because a response starts in it."""
        key = _ReviewScope(agent_name, session_id, identity).key(config, self.runtime_paths)
        if (running := self._reviews.get(key)) is not None and not running[1].cancelling():
            running[1].cancel()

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
        """Check unreviewed evidence on turn completion and schedule a review only if qualified."""
        settings = config.agents[agent_name].skill_learning
        if self._stopped or not settings.enabled:
            return
        scope = _ReviewScope(agent_name, session_id, identity)
        key = scope.key(config, self.runtime_paths)
        generation = self._generation
        session = await asyncio.to_thread(_load_session, config, self.runtime_paths, scope)
        if self._stopped or generation != self._generation or session is None:
            return
        after_run_id = self._watermarks.get(key)
        runs = unreviewed_runs(session, after_run_id=after_run_id)
        end = next((i for i, run in enumerate(runs, 1) if run.run_id == run_id), 0)
        if not end:
            return
        if run_called_skill_manage(runs[end - 1]):
            self._watermarks[key] = run_id
            return
        now = time.monotonic()
        running = self._reviews.get(key)
        if (
            (running is not None and not running[1].done())
            or now - self._last_attempt_at.get(key, float("-inf")) < settings.cooldown_seconds
            or not p3_signals(runs[:end])
        ):
            return
        self._last_attempt_at[key] = now
        attempt = _ReviewAttempt(generation, agent_name, run_id)
        task = create_background_task(
            self._review(config, scope, correlation_id, key, after_run_id, attempt),
            name=f"skill_review:{agent_name}",
            # Keep the response's turn state, such as queued messages, out of the review.
            context=contextvars.Context(),
        )
        self._reviews[key] = (attempt, task)

        def forget(done: asyncio.Task[None]) -> None:
            if self._reviews.get(key) == (attempt, done):
                del self._reviews[key]

        task.add_done_callback(forget, context=contextvars.Context())

    async def on_config_reload(self, previous_config: Config, new_config: Config) -> None:
        """Invalidate and drain running reviews that relied on settings that have changed."""
        self._generation += 1
        all_changed = previous_config.ai_policy != new_config.ai_policy or previous_config.models != new_config.models
        cancelled = []
        for attempt, task in self._reviews.values():
            name = attempt.agent
            previous, current = previous_config.agents.get(name), new_config.agents.get(name)
            if (
                all_changed
                or current is None
                or (
                    previous is not None
                    and (
                        previous.skill_learning != current.skill_learning
                        or previous.allow_ai_tags != current.allow_ai_tags
                    )
                )
            ):
                attempt.generation = None
                if not task.cancelling():
                    task.cancel()
                cancelled.append(task)
        await asyncio.gather(*cancelled, return_exceptions=True)

    async def stop(self) -> None:
        """Stop every running review."""
        self._stopped = True
        tasks = [task for _, task in self._reviews.values()]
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
        after_run_id: str | None,
        attempt: _ReviewAttempt,
    ) -> None:
        # The review runs in a fresh context, so it binds its conversation's fields, as the response's turn did, for
        # its LLM usage, request, and notice logs.
        log_context = _review_log_context(scope, correlation_id)
        with bound_log_context(**log_context), bind_llm_request_log_context(**log_context):
            await self._run_review(config, scope, after_run_id, attempt)
        # A later chat skill_manage call may have moved this watermark while the review ran.
        if attempt.generation is not None and not self._stopped and self._watermarks.get(key) == after_run_id:
            self._watermarks[key] = attempt.latest_run_id

    async def _run_review(
        self,
        config: Config,
        scope: _ReviewScope,
        after_run_id: str | None,
        attempt: _ReviewAttempt,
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
                    after_run_id=after_run_id,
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
            if settings.notify and progress.changes and not self._stopped and attempt.generation is not None:
                create_background_task(self._notify(scope, progress), name=f"skill_notice:{scope.agent}")
        logger.info("Skill review finished", changed=sorted(progress.changes))

    async def _notify(self, scope: _ReviewScope, progress: ReviewProgress) -> None:
        """Tell the conversation which skills its review changed, like Hermes' self-improvement summary."""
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

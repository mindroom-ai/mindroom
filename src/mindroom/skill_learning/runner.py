"""Reply counts and the skill reviews they start.

Like Hermes' counter, each completed response to a person adds its model replies, one per tool-calling step plus the
final answer, to its conversation's count, and a ``skill_manage`` call restarts the count. Once the count reaches the
review interval it restarts and a review starts in the background, so it never delays a reply; a response starting in
the same conversation cancels the running review. Counts live in memory, like Hermes', so a restart forgets them.
Conversations are keyed by agent, private worker scope, and session, never by requester, so a shared thread is
reviewed once however many people talk in it.
"""

from __future__ import annotations

import asyncio
import contextvars
import difflib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Protocol

from mindroom.background_tasks import create_background_task, run_blocking_until_complete
from mindroom.constants import SKILL_REVIEW_NOTICE_CONTENT_KEY, SKIP_MENTIONS_KEY
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.llm.runs import RunRecord
from mindroom.logging_config import bound_log_context, get_logger
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.thread_forks import read_thread_fork_ancestry
from mindroom.room_model_policy import (
    RoomLockState,
    RoomModelPolicy,
    current_room_model_policy,
    resolve_room_model_policy,
    room_lock_state,
    room_model_policy_scope,
)
from mindroom.room_settings import refresh_allowed_models, room_history_cutoff_ms
from mindroom.runtime_resolution import resolve_agent_execution, resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning.library import archive_unused_skills
from mindroom.skill_learning.reviewer import review_conversation
from mindroom.skill_learning.tools import ReviewFile, ReviewProgress, library_turn
from mindroom.skill_learning.transcript import count_model_replies
from mindroom.tool_system.skills import agent_workspace_skills_root

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.skill_learning.capture import CapturedRequest
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)
# Diff characters a notice carries per file and in total, so the event stays far below Matrix's 64 KiB limit.
_NOTICE_FILE_DIFF_CHARS = 4_000
_NOTICE_DIFF_CHARS = 12_000
# The child plus the eight parents a Matrix fork can inherit history from.


class _NoticeBot(Protocol):
    """The agent bot a review's notice is sent as."""

    running: bool
    client: nio.AsyncClient | None

    async def latest_thread_event_id_if_needed(self, room_id: str, thread_id: str) -> str | None: ...


@dataclass(frozen=True)
class _ReviewScope:
    """One conversation a review covers, with the scope of the latest person whose response counted in it."""

    agent: str
    session: str
    identity: ToolExecutionIdentity | None

    def key(self, config: Config, runtime_paths: RuntimePaths) -> str:
        """Return the conversation's key: its agent, private worker scope, and session."""
        execution = resolve_agent_execution(self.agent, config, runtime_paths, execution_identity=self.identity)
        worker = f"{execution.worker_key}:" if execution.is_private else ""
        return f"{self.agent}:{worker}{self.session}"


def _response_replies(
    config: Config,
    runtime_paths: RuntimePaths,
    scope: _ReviewScope,
    run_id: str,
) -> tuple[int, bool]:
    storage = create_session_storage(scope.agent, config, runtime_paths, execution_identity=scope.identity)
    run = storage.get_run(run_id)
    return count_model_replies(run if isinstance(run, RunRecord) else None)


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
    """Own the process's reply counts and running skill reviews, at most one per conversation."""

    runtime_paths: RuntimePaths
    bot_provider: Callable[[str], _NoticeBot | None]
    _replies: dict[str, int] = field(default_factory=dict, init=False)
    _reviews: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False)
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
        if (task := self._reviews.get(key)) is not None:
            task.cancel()

    async def count(
        self,
        config: Config,
        *,
        agent_name: str,
        session_id: str,
        identity: ToolExecutionIdentity | None,
        run_id: str,
        captured: CapturedRequest | None,
        correlation_id: str,
    ) -> None:
        """Add a person's completed response to its conversation's count, and start a review once the count is due.

        ``captured`` is the response's final model request, which the review forks when it belongs to ``run_id``, and
        ``correlation_id`` is the response's, which the review's logs carry.
        """
        if isinstance(current_room_model_policy(), RoomModelPolicy):
            return
        room_id = identity.room_id if identity is not None else None
        if room_id is not None and resolve_room_model_policy(config, self.runtime_paths, room_id) is not None:
            return
        scope = _ReviewScope(agent_name, session_id, identity)
        replies, restarted = await asyncio.to_thread(_response_replies, config, self.runtime_paths, scope, run_id)
        key = scope.key(config, self.runtime_paths)
        replies += 0 if restarted else self._replies.get(key, 0)
        running = self._reviews.get(key)
        if (
            replies < config.agents[scope.agent].skill_learning.review_interval
            or self._stopped
            or (running is not None and not running.done())
        ):
            self._replies[key] = replies
            return
        # Like Hermes, the count restarts when a review starts.
        self._replies[key] = 0
        task = create_background_task(
            self._review(
                config,
                scope,
                captured if captured is not None and captured.run_id == run_id else None,
                correlation_id,
            ),
            name=f"skill_review:{scope.agent}",
            # A fresh context keeps the response's turn state, such as its log fields and queued messages, out of
            # the review.
            context=contextvars.Context(),
        )
        self._reviews[key] = task
        task.add_done_callback(lambda done: self._reviews.pop(key) if self._reviews.get(key) is done else None)

    async def stop(self) -> None:
        """Stop every running review."""
        self._stopped = True
        tasks = list(self._reviews.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _review(
        self,
        config: Config,
        scope: _ReviewScope,
        captured: CapturedRequest | None,
        correlation_id: str,
    ) -> None:
        # The review runs in a fresh context, so it binds its conversation's fields, as the response's turn did, for
        # its LLM usage, request, and notice logs.
        log_context = _review_log_context(scope, correlation_id)
        room_id = log_context.get("room_id")

        def may_learn() -> bool:
            return (
                room_id is None
                or room_lock_state(config, self.runtime_paths, room_id, require_observed=True) is RoomLockState.UNLOCKED
            )

        client = None
        if room_id is not None:
            bot = self.bot_provider(scope.agent)
            client = bot.client if bot is not None and bot.running else None
            if client is not None:
                await refresh_allowed_models(client, self.runtime_paths, room_id)
        if not may_learn():
            return
        with (
            room_model_policy_scope(None),
            bound_log_context(**log_context),
            bind_llm_request_log_context(**log_context),
        ):
            await self._run_review(config, scope, captured, may_learn, client=client)

    async def _run_review(
        self,
        config: Config,
        scope: _ReviewScope,
        captured: CapturedRequest | None,
        may_learn: Callable[[], bool],
        *,
        client: nio.AsyncClient | None,
    ) -> None:
        settings = config.agents[scope.agent].skill_learning
        progress = ReviewProgress()
        try:
            identity = scope.identity
            room_id = identity.room_id if identity is not None else None
            thread_id = identity.resolved_thread_id if identity is not None else None
            thread_started_at_ms = None
            parents: tuple[tuple[str, int], ...] = ()
            if room_id is not None and thread_id is not None:
                if client is None:
                    return
                origin = await read_thread_fork_ancestry(client, room_id, thread_id)
                if origin is None:
                    return
                thread_started_at_ms, parents = origin[0][1], origin[1:]

            def still_allowed() -> bool:
                # A new fork can carry old parent history in a capture, stored turns, or a summary, none of
                # which records enough provenance to replay only the safe parts.
                return may_learn() and all(
                    (cutoff := room_history_cutoff_ms(self.runtime_paths, parent_room)) is None or timestamp > cutoff
                    for parent_room, timestamp in parents
                )

            skills_root = await asyncio.to_thread(_skills_root, config, self.runtime_paths, scope)
            # Archival moves whole skill directories, so a chat skill_manage call waits instead of writing into one.
            async with library_turn(skills_root):
                if not still_allowed():
                    return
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
                    captured=captured,
                    progress=progress,
                    may_learn=still_allowed,
                    thread_started_at_ms=thread_started_at_ms,
                ),
                timeout=settings.timeout_seconds,
            )
        except TimeoutError:
            logger.info("Skill review reached its timeout")
        except Exception:
            logger.exception("Skill review failed")
        finally:
            # The notice runs on its own, so a new response that stops the review after its writes landed cannot stop
            # the notice too; shutdown sends none.
            if settings.notify and progress.changes and not self._stopped:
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
        if await send_message_result(client, identity.room_id, content) is None:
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

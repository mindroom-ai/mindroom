"""Background auto-flush for file-backed memory: the new finished turns of conversations become daily notes.

Stored sessions are the source of truth; one progress file below `tracking/` records how far each conversation's log
has been flushed, so a restart resumes where the last pass stopped, and each note names its last turn's place, so a
retry never writes it twice.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from bisect import bisect_right, insort_right
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING, TypedDict
from uuid import uuid4

from mindroom.agent_loop.helper import complete_prompt
from mindroom.ai_policy import AIPolicyError, agent_ai_policy_scope
from mindroom.background_tasks import SupervisedLoop, run_blocking_until_complete
from mindroom.config.resolution import entity_model_name, memory_backend
from mindroom.constants import tracking_dir
from mindroom.contacts.turns import contact_session_check
from mindroom.durable_write import write_json_file_durable
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.history.conversation_text import is_draft_run, one_line, utterances
from mindroom.history.session_runs import (
    DELEGATION_SESSION_PREFIX,
    Cursor,
    back_off,
    caught_up,
    due_conversations,
    start_seq,
    unredacted,
)
from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.llm.provider import RequestOverrides
from mindroom.logging_config import get_logger
from mindroom.memory.functions import append_agent_daily_memory, list_all_agent_memories
from mindroom.memory.legacy_auto_flush import (
    migrate_auto_flush_progress,
    released_flush_start,
    released_note_covers,
    released_note_turns,
    remove_legacy_flush_queue,
)
from mindroom.memory.prompting import redact_memory_text
from mindroom.memory.shared import daily_memory_refresh_loop
from mindroom.private_storage.private_instance_identity_store import is_recorded_private_instance
from mindroom.providers import registry as provider_registry
from mindroom.requester_identity import agent_instances, is_access_checked_requester_id, resolve_human_requester_alias
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.session_storage.activity import subscribe_session_activity
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import build_requester_execution_identity

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.config.memory import MemoryAutoFlushConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_runs import DueConversation, RedactedEventIds
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.memory.shared import MemoryResult
    from mindroom.session_storage.activity import SessionActivity
    from mindroom.session_storage.store import LoggedRun
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["FlushConversationState", "FlushScope", "MemoryAutoFlushService", "migrate_legacy_auto_flush_state"]

logger = get_logger(__name__)

_STATE_FILENAME = "memory_auto_flush.json"
_DISABLED_POLL_SECONDS = 30
_MAX_LINE_CHARS = 500
_TAG_PREFIX = "[auto_flush:"
type _Target = tuple[str, str | None]
type _ConfigFingerprint = tuple[tuple[str, ...], tuple[str, ...], dict[str, object]]


@dataclass(frozen=True)
class FlushScope:
    """One file-memory agent, or one requester's private instance of it, and its key in the progress file."""

    agent_name: str
    execution_identity: ToolExecutionIdentity | None
    key: str


class FlushConversationState(Cursor):
    """Persisted memory auto-flush progress for one conversation."""

    # The log place of the last turn flushed or given up; None until the conversation is first read, when its turns from
    # before auto-flush started are skipped.
    seq: int | None


class _FlushState(TypedDict):
    started_at: int
    # Each file-memory agent's start; in any of the agent's scopes, turns created before it that had finished when their
    # conversation was first read are never flushed.
    agents: dict[str, int]
    # Each scope's conversations by session ID.
    scopes: dict[str, dict[str, FlushConversationState]]


@dataclass
class _ScopeMemoryCache:
    """One lazy read per scope per pass, including reads that fail."""

    _load: asyncio.Task[list[MemoryResult]] | None = None

    async def get(self, scope: FlushScope, config: Config, runtime_paths: RuntimePaths) -> list[MemoryResult]:
        """Load the scope's memories on first use and share the list with later conversations."""
        if self._load is None:
            read = list_all_agent_memories(
                scope.agent_name,
                config,
                runtime_paths,
                limit=sys.maxsize,
                execution_identity=scope.execution_identity,
            )
            self._load = asyncio.create_task(read)
        return await self._load


def _auto_flush_enabled(config: Config) -> bool:
    """Return whether file-memory auto-flush is enabled."""
    return config.memory.auto_flush.enabled and config.uses_file_memory()


def _file_memory_agents(config: Config) -> list[str]:
    return [name for name in config.agents if memory_backend(config, name) == "file"]


def _config_fingerprint(config: Config) -> _ConfigFingerprint:
    """Snapshot the settings that affect scheduling, eligibility and extraction, even on in-place edits."""
    agent_fields = {"memory_backend", "private", "worker_scope", "allow_ai_tags", "contacts", "model"}
    settings = config.model_dump(
        include={
            "memory": {"backend", "auto_flush"},
            "agents": {"__all__": agent_fields},
            "defaults": {"worker_scope"},
            "ai_policy": True,
            "authorization": {"aliases"},
            "bot_accounts": True,
            "mindroom_user": {"username"},
            "models": {"__all__": {"provider", "id", "api", "host", "tags", "fallbacks"}},
            "prompts": True,
        },
    )
    return tuple(config.agents), tuple(config.teams), settings


def _flush_scope(
    config: Config,
    runtime_paths: RuntimePaths,
    storage_root: Path,
    target: _Target,
    *,
    strict: bool = False,
) -> FlushScope | None:
    agent_name, requester_id = target
    identity = (
        None
        if requester_id is None
        else build_requester_execution_identity(
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            requester_id=requester_id,
        )
    )
    resolved = resolve_agent_storage(agent_name, config, runtime_paths, identity)
    if requester_id is not None and (
        (worker_key := resolved.execution.worker_key) is None
        or not is_recorded_private_instance(storage_root, worker_key, requester_id, strict=strict)
    ):
        return None
    # The state root is unique per agent and per private instance, and stable across restarts.
    return FlushScope(agent_name, identity, resolved.state_root.relative_to(storage_root).as_posix())


def _flush_scopes(config: Config, runtime_paths: RuntimePaths, agent_names: list[str]) -> list[FlushScope]:
    """Resolve the current scope keys for legacy cursor migration."""
    storage_root = runtime_paths.storage_root.expanduser().resolve()
    return [
        scope
        for target in agent_instances(config, runtime_paths, agent_names, strict=True)
        if (scope := _flush_scope(config, runtime_paths, storage_root, target)) is not None
    ]


def _new_conversation() -> FlushConversationState:
    return {"updated_at": 0, "seq": None, "failures": 0, "failing_since": 0, "retry_at": 0}


async def migrate_legacy_auto_flush_state(
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    blockers: list[str] | None = None,
) -> int:
    """Convert the old progress cursors before the auto-flush worker starts, even if disabled."""
    return await run_blocking_until_complete(
        partial(migrate_auto_flush_progress, blockers=blockers),
        tracking_dir(runtime_paths) / _STATE_FILENAME,
        runtime_paths,
        config,
        _flush_scopes,
        _new_conversation,
    )


def _progress(
    conversations: dict[str, FlushConversationState],
    session_id: str,
    turns: list[LoggedRun],
    started_at: int,
) -> tuple[FlushConversationState, int]:
    """Return the conversation's progress and the place its unflushed turns follow, fixed when it is first read."""
    entry = conversations.setdefault(session_id, _new_conversation())
    if (seq := entry.get("seq")) is not None:
        return entry, seq
    seq = released_flush_start(entry, turns)
    if seq is None:
        # A conversation first seen now starts with the turns after auto-flush started, so history is never flushed.
        seq = start_seq(turns, older=lambda run: run.created_at < started_at)
    # Rebuilt rather than updated, so a released entry's `marker` and `recheck_at` leave the file.
    current: FlushConversationState = {
        "updated_at": entry["updated_at"],
        "seq": seq,
        "failures": entry["failures"],
        "failing_since": entry["failing_since"],
        "retry_at": entry["retry_at"],
    }
    conversations[session_id] = current
    return current, seq


def _run_lines(run: AnyRunRecord) -> list[str]:
    """Return what was said in one turn as the ``speaker: text`` lines auto-flush extracts memories from."""
    if is_draft_run(run):
        return []  # Do not send draft input or output to a background model with its own tool policy.
    lines: list[str] = []
    for said in utterances(run):
        cleaned = one_line(redact_memory_text(said.unredacted))
        if not cleaned:
            continue
        if len(cleaned) > _MAX_LINE_CHARS:
            cleaned = f"{cleaned[: _MAX_LINE_CHARS - 3]}..."
        lines.append(f"{said.sender or 'assistant'}: {cleaned}")
    return lines


def _newest_lines(lines: list[str], *, max_messages: int, max_chars: int) -> list[str]:
    """Return the newest lines within one extraction's limits, oldest first."""
    selected: list[str] = []
    char_count = 0
    for line in reversed(lines):
        next_count = char_count + len(line) + 1
        if selected and next_count > max_chars:
            break
        selected.append(line)
        char_count = next_count
        if len(selected) >= max_messages:
            break
    selected.reverse()
    return selected


def _next_batch(turns: list[LoggedRun], settings: MemoryAutoFlushConfig) -> tuple[list[LoggedRun], list[str]]:
    """Return the oldest turns whose lines fit one extraction, and those lines; a turn too long alone keeps its newest."""
    limits = {
        "max_messages": settings.extractor.max_messages_per_flush,
        "max_chars": settings.extractor.max_chars_per_flush,
    }
    batch: list[LoggedRun] = []
    lines: list[str] = []
    for turn in turns:
        candidate = [*lines, *_run_lines(turn.run)]
        # Turns with no lines at the start of a batch, such as an automation's, ride along with the turn after them.
        if lines and len(_newest_lines(candidate, **limits)) < len(candidate):
            break
        batch.append(turn)
        lines = candidate
    return batch, _newest_lines(lines, **limits)


def _flush_tag(session_id: str, seq: int) -> str:
    return f"{_TAG_PREFIX}{session_id}@{seq}]"


def _unflushed_turns(
    pending: list[LoggedRun],
    turns: list[LoggedRun],
    session_id: str,
    memories: list[MemoryResult],
) -> list[LoggedRun]:
    """Return the pending turns no note written before its progress was saved already covers.

    A note covers the turns placed at or before the turn it names, its batch's last.
    """
    notes = [memory.get("memory", "") for memory in memories]
    prefix = f"{_TAG_PREFIX}{session_id}@"
    places = [note[len(prefix) :].partition("]")[0] for note in notes if note.startswith(prefix)]
    through = max((int(place) for place in places if place.isdigit()), default=0)
    named = released_note_turns(notes, session_id, turns)
    return [turn for turn in pending if turn.seq > through and not released_note_covers(named, turn)]


def _record_failure(entry: FlushConversationState, settings: MemoryAutoFlushConfig, failed_at: float) -> bool:
    """Count one failed attempt, back off from when it failed, and return whether to give up on the failing turns."""
    back_off(
        entry,
        failed_at,
        first_seconds=settings.retry_cooldown_seconds,
        max_seconds=settings.max_retry_cooldown_seconds,
    )
    return failed_at - entry["failing_since"] >= settings.stale_ttl_seconds


def _record_unreadable(
    entry: FlushConversationState,
    settings: MemoryAutoFlushConfig,
    updated_at: int,
    failed_at: float,
) -> None:
    """Back off a conversation that could not be read, and once that has failed for long enough, wait until it changes."""
    if _record_failure(entry, settings, failed_at):
        caught_up(entry, updated_at)


def _next_recheck(
    next_due_at: float | None,
    entry: FlushConversationState | None,
    updated_at: int,
    now: float,
) -> float | None:
    """Fold an uncaught-up conversation into a scope's next deadline, honoring any retry delay."""
    if entry is not None and entry["updated_at"] >= updated_at:
        return next_due_at
    ready_at = entry["retry_at"] if entry is not None and entry["retry_at"] > now else 0.0
    return ready_at if next_due_at is None else min(next_due_at, ready_at)


def _record_progress(
    entry: FlushConversationState,
    pending: list[LoggedRun],
    fresh: list[LoggedRun],
    done: list[LoggedRun],
    updated_at: int,
) -> None:
    """Move past the turns flushed or given up, and mark the conversation caught up when none of ``fresh`` is left.

    ``fresh`` are the pending turns no note covers yet and ``done`` the first of them, flushed or given up.
    """
    if len(done) < len(fresh):
        # A long backlog spreads over passes; the conversation stays due because its recorded update time is unchanged.
        entry.update(seq=done[-1].seq, failures=0, failing_since=0, retry_at=0)
        return
    if pending:
        entry["seq"] = pending[-1].seq
    caught_up(entry, updated_at)


def _normalize_extractor_line(line: str, no_reply_token: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.upper() == no_reply_token.upper():
        return None
    if stripped.startswith(("- ", "* ")):
        stripped = stripped[2:].strip()
    stripped = re.sub(r"^\d+\.\s+", "", stripped)
    return stripped or None


def _sanitize_extractor_output(raw_output: str, no_reply_token: str) -> str | None:
    unique: dict[str, str] = {}
    for line in raw_output.splitlines():
        if (normalized := _normalize_extractor_line(line, no_reply_token)) is not None:
            unique.setdefault(normalized.lower(), normalized)
    return " | ".join(list(unique.values())[:10]) or None


def _file_memory_list_order(memory: MemoryResult) -> tuple[bool, str]:
    """Match file listing order: structured entries first, then handwritten lines, each in file order."""
    metadata = memory["metadata"]
    assert metadata is not None
    source_file: str = metadata["source_file"]
    return memory["id"] == f"file:{source_file}:{metadata.get('line')}", source_file


def _existing_memory_context(memories: list[MemoryResult], config: Config) -> str:
    """Return a few of the agent's memories for the extractor to avoid repeating."""
    context_config = config.memory.auto_flush.extractor.include_memory_context
    if context_config.memory_snippets <= 0:
        return ""

    snippets: list[str] = []
    for memory in reversed(memories[: context_config.memory_snippets * 8]):
        text = memory.get("memory", "").strip()
        if not text:
            continue
        if len(text) > context_config.snippet_max_chars:
            text = f"{text[: context_config.snippet_max_chars - 3]}..."
        snippets.append(f"- {text}")
        if len(snippets) >= context_config.memory_snippets:
            break

    snippets.reverse()
    return "\n".join(snippets)


async def _extract_memory_summary(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    session_id: str,
    lines: list[str],
    existing_context: str,
    execution_identity: ToolExecutionIdentity | None,
) -> str | None:
    extractor = config.memory.auto_flush.extractor
    existing_block = (
        config.render_prompt("MEMORY_EXISTING_SNIPPETS_TEMPLATE", existing_context=existing_context)
        if existing_context
        else config.get_prompt("MEMORY_NO_EXISTING_SNIPPETS")
    )
    excerpt = "\n".join(lines)
    prompt = config.render_prompt(
        "MEMORY_AUTO_FLUSH_EXTRACT_PROMPT_TEMPLATE",
        no_reply_token=extractor.no_reply_token,
        existing_block=existing_block,
        excerpt=excerpt,
    )

    model_name = extractor.model or entity_model_name(config, agent_name)
    response = await complete_prompt(
        provider_registry.build_model_provider(config, runtime_paths, model_name, purpose="memory"),
        prompt,
        instructions=["Extract durable memory statements for long-term memory storage."],
        run_id=uuid4().hex,
        overrides=RequestOverrides(prompt_cache=False),
    )
    await record_helper_usage(
        response.usage,
        owner=HelperUsageOwner(
            storage_factory=partial(
                create_session_storage,
                agent_name,
                config,
                runtime_paths,
                execution_identity=execution_identity,
            ),
            session_id=session_id,
        ),
        kind="memory_auto_flush",
        requester_id=execution_identity.requester_id if execution_identity is not None else None,
    )
    return _sanitize_extractor_output(response.content, extractor.no_reply_token)


@dataclass
class _MemoryAutoFlushWorker:
    """At each tick, flush quiet conversations in the file-memory scopes that still have work."""

    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    redacted_event_ids: RedactedEventIds
    clock: Callable[[], float] = time.time
    _wake_event: asyncio.Event = field(default_factory=asyncio.Event, kw_only=True)
    _storage_root: Path = field(init=False)
    _unsubscribe: Callable[[], None] = field(init=False, repr=False)
    _fingerprint: _ConfigFingerprint | None = field(default=None, init=False, repr=False)
    # Agents still to reconcile, with requesters already enqueued by a partial listing.
    _undiscovered_agents: dict[str, set[str | None]] = field(default_factory=dict, init=False)
    _pending: dict[_Target, float] = field(default_factory=dict, init=False)
    _pending_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _last_start: _Target | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Listen before listing any scopes so that writes racing discovery are not lost."""
        self._storage_root = self.runtime_paths.storage_root.expanduser().resolve()
        self._unsubscribe = subscribe_session_activity(self._on_activity)

    def _on_activity(self, event: SessionActivity) -> None:
        scope = event.scope
        if scope.storage_root == self._storage_root and scope.owner.kind == "agent":
            self._enqueue((scope.owner.scope_id, scope.requester_id), 0.0)

    def _enqueue(self, target: _Target, ready_at: float) -> None:
        with self._pending_lock:
            self._pending[target] = min(self._pending.get(target, ready_at), ready_at)

    async def run(self) -> None:
        """Run flush passes until cancelled."""
        while True:
            # A config sync during a pass should cause another pass. Conversation writes never wake this timer.
            self._wake_event.clear()
            config = self.config_provider()
            interval = _DISABLED_POLL_SECONDS
            if config is not None and _auto_flush_enabled(config):
                try:
                    await self._run_cycle(config)
                except Exception:
                    # A failed pass, such as an unwritable progress file, must not end flushing until a restart.
                    logger.exception("Memory auto-flush pass failed")
                interval = config.memory.auto_flush.flush_interval_seconds
            with suppress(TimeoutError):
                await asyncio.wait_for(self._wake_event.wait(), timeout=interval)

    async def _run_cycle(self, config: Config) -> None:
        """Flush up to ``max_sessions_per_cycle`` quiet conversations with new turns."""
        settings = config.memory.auto_flush
        now = self.clock()
        fingerprint = _config_fingerprint(config)
        state = None
        if fingerprint != self._fingerprint:
            agent_names = _file_memory_agents(config)
            state = await self._load_pass_state(config, now, agent_names)
            await self._prune_pending(config)
            self._undiscovered_agents = {name: set() for name in agent_names}
            self._fingerprint = fingerprint
        if self._undiscovered_agents:
            await self._reconcile(config)

        targets = self._ready_targets(config, now)
        if not targets:
            return
        if state is None:
            state = await self._load_pass_state(config, now, _file_memory_agents(config))
        budget = settings.batch.max_sessions_per_cycle
        for target in targets:
            if budget <= 0 or self._superseded(config):
                break
            limit = min(budget, settings.batch.max_sessions_per_agent_per_cycle)
            budget -= await self._process_target(config, target, state, now, limit)

    async def _load_pass_state(self, config: Config, now: float, agent_names: list[str]) -> _FlushState:
        state = await asyncio.to_thread(self._load_state, now)
        # An agent first seen after the start, such as one switched to file memory, starts one pass interval before it
        # was seen, so its older history is never flushed. Its private instances share that start, so an instance keeps
        # all its turns however late it is first listed.
        new_agents = [name for name in agent_names if name not in state["agents"]]
        for name in new_agents:
            state["agents"][name] = max(state["started_at"], int(now) - config.memory.auto_flush.flush_interval_seconds)
        if new_agents:
            await self._persist(state)
        return state

    def _discover_targets(self, config: Config) -> tuple[list[_Target], set[str]]:
        """Find verified keys and mark any agent whose discovery should be retried."""
        discovered: list[_Target] = []
        incomplete: set[str] = set()
        for name in self._undiscovered_agents:
            try:
                discovered.extend(
                    agent_instances(config, self.runtime_paths, (name,), strict=True, owner_read_failures=incomplete),
                )
            except OSError as exc:
                logger.warning("Memory auto-flush could not list agent instances", agent=name, error=str(exc))
                incomplete.add(name)
        return discovered, incomplete

    async def _reconcile(self, config: Config) -> None:
        """Enqueue verified keys once, retrying incomplete listings without reopening healthy scopes."""
        discovered, incomplete = await asyncio.to_thread(self._discover_targets, config)
        remaining = self._undiscovered_agents
        for agent_name, requester_id in discovered:
            seen = remaining[agent_name]
            if requester_id not in seen:
                self._enqueue((agent_name, requester_id), 0.0)
                seen.add(requester_id)
        self._undiscovered_agents = {name: seen for name, seen in remaining.items() if name in incomplete}

    async def _prune_pending(self, config: Config) -> None:
        with self._pending_lock:
            targets = tuple(self._pending)
        invalid = await asyncio.to_thread(lambda: [key for key in targets if not self._eligible(config, key)])
        with self._pending_lock:
            for target in invalid:
                self._pending.pop(target, None)

    def _eligible(self, config: Config, target: _Target) -> bool:
        agent_name, requester_id = target
        agent = config.agents.get(agent_name)
        return (
            agent is not None
            and memory_backend(config, agent_name) == "file"
            and (agent.private is None) == (requester_id is None)
            and (
                requester_id is None
                or (
                    is_access_checked_requester_id(requester_id, config, self.runtime_paths)
                    and resolve_human_requester_alias(requester_id, config, self.runtime_paths) == requester_id
                )
            )
        )

    def _ready_targets(self, config: Config, now: float) -> list[_Target]:
        with self._pending_lock:
            targets = [target for target, ready_at in self._pending.items() if ready_at <= now]
            # Any ready scope skipped by the pass budget stays immediately eligible.
            self._pending.update(dict.fromkeys(targets, 0.0))
        if not targets:
            return targets

        agent_order = {agent_name: index for index, agent_name in enumerate(config.agents)}

        def order(target: _Target) -> tuple[int, str, str]:
            agent_name, requester_id = target
            return agent_order.get(agent_name, -1), agent_name, requester_id or ""

        targets.sort(key=order)
        # Start after last pass's first scope even when the ready set has changed.
        start = bisect_right(targets, order(self._last_start), key=order) if self._last_start is not None else 0
        targets = targets[start:] + targets[:start]
        self._last_start = targets[0]
        return targets

    async def _process_target(self, config: Config, target: _Target, state: _FlushState, now: float, limit: int) -> int:
        # A write during the scan or extraction re-enqueues this target and wins over any later deadline.
        with self._pending_lock:
            self._pending.pop(target, None)
        retain_at: float | None = 0.0  # A scan interrupted by reload or failure is still dirty.
        spent = 0
        try:
            result = await asyncio.to_thread(self._due, config, target, state, now, limit)
            if self._superseded(config):
                return spent
            if result is None:
                retain_at = None
                return spent
            scope, due, state_changed, next_due_at = result
            if state_changed:
                await self._persist(state)
            memory_cache = _ScopeMemoryCache()
            for conversation in due:
                if self._superseded(config):
                    return spent
                spent += await self._flush(config, scope, state, conversation, memory_cache=memory_cache)
                entry = state["scopes"][scope.key].get(conversation.session_id)
                next_due_at = _next_recheck(next_due_at, entry, conversation.updated_at, now)
            if not self._superseded(config):
                retain_at = next_due_at
        except Exception:
            # One agent or private instance whose conversations cannot be listed must not stop the others.
            logger.exception("Memory auto-flush failed for an agent", agent=target[0])
        finally:
            if retain_at is not None:
                self._enqueue(target, retain_at)
        return spent

    def _superseded(self, config: Config) -> bool:
        return self.config_provider() is not config

    def _due(
        self,
        config: Config,
        target: _Target,
        state: _FlushState,
        now: float,
        limit: int,
    ) -> tuple[FlushScope, list[DueConversation], bool, float | None] | None:
        """Resolve the scope and list its quiet conversations, any progress change, and its next deadline."""
        if not self._eligible(config, target):
            return None
        scope = _flush_scope(config, self.runtime_paths, self._storage_root, target, strict=True)
        if scope is None:
            return None
        settings = config.memory.auto_flush
        storage = create_session_storage(
            scope.agent_name,
            config,
            self.runtime_paths,
            execution_identity=scope.execution_identity,
        )
        conversations = state["scopes"].setdefault(scope.key, {})
        in_contact_room = contact_session_check(config, self.runtime_paths, scope.agent_name)
        scan = due_conversations(
            storage,
            conversations,
            agent_name=scope.agent_name,
            # Update times are whole seconds, so one in the start's own second is listed too.
            since=state["agents"][scope.agent_name] - 1,
            now=now,
            idle_seconds=settings.idle_seconds,
            limit=limit,
            # A delegated task's prompt comes from another agent, so it is not the delegate's conversation.
            skip=lambda session_id: session_id.startswith(DELEGATION_SESSION_PREFIX) or in_contact_room(session_id),
        )
        for session_id, updated_at in scan.empty:
            caught_up(conversations.setdefault(session_id, _new_conversation()), updated_at)
        for unreadable in scan.unreadable:
            # One conversation that cannot be read backs off instead of blocking the agent's others.
            logger.error(
                "Memory auto-flush could not read a conversation",
                agent=scope.agent_name,
                session_id=unreadable.session_id,
                exc_info=unreadable.error,
            )
            entry = conversations.setdefault(unreadable.session_id, _new_conversation())
            _record_unreadable(entry, settings, unreadable.updated_at, self.clock())
            scan.next_due_at = _next_recheck(scan.next_due_at, entry, unreadable.updated_at, now)
        return scope, scan.due, bool(scan.empty or scan.unreadable), scan.next_due_at

    async def _flush(  # noqa: C901
        self,
        config: Config,
        scope: FlushScope,
        state: _FlushState,
        conversation: DueConversation,
        *,
        memory_cache: _ScopeMemoryCache | None = None,
    ) -> int:
        """Flush the oldest new turns of one conversation and return how much of the pass budget that spent."""
        settings = config.memory.auto_flush
        session_id = conversation.session_id
        conversations = state["scopes"][scope.key]
        try:
            kept = await unredacted(conversation, scope.agent_name, self.redacted_event_ids)
        except Exception:
            # A conversation whose redactions cannot be checked backs off like one that cannot be read.
            logger.exception(
                "Memory auto-flush could not check a conversation for redactions",
                agent=scope.agent_name,
                session_id=session_id,
            )
            _record_unreadable(
                conversations.setdefault(session_id, _new_conversation()),
                settings,
                conversation.updated_at,
                self.clock(),
            )
            await self._persist(state)
            return 0
        if kept is None or self._superseded(config):
            # Wait for a later pass if the agent cannot check redactions yet or the settings changed.
            return 0
        entry, start = _progress(conversations, session_id, conversation.turns, state["agents"][scope.agent_name])
        pending = fresh = [turn for turn in kept if turn.seq > start]
        batch: list[LoggedRun] = []
        try:
            if pending:
                memories = await (memory_cache or _ScopeMemoryCache()).get(scope, config, self.runtime_paths)
                if self._superseded(config):
                    return 0
                # A note written by an attempt whose progress was not saved already covers its turns.
                fresh = _unflushed_turns(pending, conversation.turns, session_id, memories)
                batch, lines = _next_batch(fresh, settings)
                if lines:
                    with agent_ai_policy_scope(config, scope.agent_name):
                        await self._write_note(config, scope, session_id, batch[-1], lines, memories)
        except ModelSafeguardRefusal:
            # The model refuses the same turns every time, so they are given up at once instead of retried.
            logger.warning(
                "Memory auto-flush gave up on turns the model's safeguards refused",
                agent=scope.agent_name,
                session_id=session_id,
            )
            batch = _next_batch(fresh, settings)[0]
        except AIPolicyError:
            return 0
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                logger.warning(
                    "Memory auto-flush timed out",
                    agent=scope.agent_name,
                    session_id=session_id,
                    timeout_seconds=settings.extractor.max_extraction_seconds,
                )
            else:
                logger.exception("Memory auto-flush failed", agent=scope.agent_name, session_id=session_id)
            if not _record_failure(entry, settings, self.clock()):
                await self._persist(state)
                return 1
            logger.warning(
                "Memory auto-flush gave up on turns it kept failing to flush",
                agent=scope.agent_name,
                session_id=session_id,
            )
            batch = _next_batch(fresh, settings)[0]
        _record_progress(entry, pending, fresh, batch, conversation.updated_at)
        await self._persist(state)
        return 1

    async def _write_note(
        self,
        config: Config,
        scope: FlushScope,
        session_id: str,
        last_turn: LoggedRun,
        lines: list[str],
        memories: list[MemoryResult],
    ) -> None:
        """Extract durable memories from the lines and append them to today's daily note, tagged with the last turn."""
        async with asyncio.timeout(config.memory.auto_flush.extractor.max_extraction_seconds):
            summary = await _extract_memory_summary(
                config=config,
                runtime_paths=self.runtime_paths,
                agent_name=scope.agent_name,
                session_id=session_id,
                lines=lines,
                existing_context=_existing_memory_context(memories, config),
                execution_identity=scope.execution_identity,
            )
        if summary is not None:
            note_text = f"{_flush_tag(session_id, last_turn.seq)} {summary}"
            token = daily_memory_refresh_loop.set(asyncio.get_running_loop())
            try:
                # Finish the append before cancellation so a new pass cannot race the write and repeat the note.
                note = await run_blocking_until_complete(
                    append_agent_daily_memory,
                    note_text,
                    scope.agent_name,
                    config,
                    self.runtime_paths,
                    scope.execution_identity,
                )
            finally:
                daily_memory_refresh_loop.reset(token)
            # The append belongs after this file's structured entries, not after the unstructured tail.
            insort_right(memories, note, key=_file_memory_list_order)

    def _state_path(self) -> Path:
        return tracking_dir(self.runtime_paths) / _STATE_FILENAME

    def _load_state(self, now: float) -> _FlushState:
        try:
            return json.loads(self._state_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            remove_legacy_flush_queue(self.runtime_paths.storage_root)
        except ValueError:
            # Starting over skips turns not flushed yet but never flushes earlier conversation again.
            logger.warning("Memory auto-flush progress was unreadable; starting over")
        # Saved at once, so turns from before this start are never flushed, even for conversations first seen later.
        state: _FlushState = {"started_at": int(now), "agents": {}, "scopes": {}}
        write_json_file_durable(self._state_path(), state)
        return state

    async def _persist(self, state: _FlushState) -> None:
        await asyncio.to_thread(write_json_file_durable, self._state_path(), state)


@dataclass
class MemoryAutoFlushService:
    """Run the auto-flush worker while the config enables auto-flush."""

    name = "memory_auto_flush"
    runtime_paths: RuntimePaths
    config_provider: Callable[[], Config | None]
    redacted_event_ids: RedactedEventIds
    _loop: SupervisedLoop = field(init=False)
    _wake_event: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    def __post_init__(self) -> None:
        """Create the supervised worker loop."""
        self._loop = SupervisedLoop("memory_auto_flush_worker", self._run_worker)

    async def sync(self, config: Config) -> None:
        """Start the worker when ``config`` enables auto-flush, and stop it otherwise."""
        if _auto_flush_enabled(config):
            self._loop.start()
            self._wake_event.set()
        else:
            await self.stop()

    async def stop(self) -> None:
        """Stop the worker without waiting for its pass."""
        # A pass saves each conversation's progress and a retried note is never written twice, so cancelling loses
        # nothing.
        await self._loop.stop()

    async def _run_worker(self) -> None:
        worker = _MemoryAutoFlushWorker(
            runtime_paths=self.runtime_paths,
            config_provider=self.config_provider,
            redacted_event_ids=self.redacted_event_ids,
            _wake_event=self._wake_event,
        )
        try:
            await worker.run()
        finally:
            worker._unsubscribe()

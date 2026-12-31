"""Verify and copy portable delegation history."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.delegation.fork_policy import SessionForkError
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import (
    delegation_storage_config,
    freeze_delegation_storage,
    open_child_storage,
    probe_child_storage,
)
from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.types import history_scope_state_from_metadata, owner_scope
from mindroom.llm.message_meta import UNSET
from mindroom.llm.messages import media_items
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics
from mindroom.native_compaction import native_history_is_copyable
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY
from mindroom.session_storage.checkpoint import checkpoint_read_errors
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.turn import predecessor_run_ids

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild

__all__ = [
    "SubagentForkCut",
    "copy_refusal_reason",
    "prepare_fork_seed",
    "save_fork_seed",
    "seed_fork_child",
    "verify_subagent_fork_history",
]


def _paired_calls(run: RunRecord) -> bool:
    pending: set[str] = set()
    for message in run.messages:
        for call in message.tool_calls or ():
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or call_id in pending:
                return False
            pending.add(call_id)
        if message.role == "tool":
            if message.tool_call_id is None or message.tool_call_id not in pending:
                return False
            pending.remove(message.tool_call_id)
    return not pending


def copy_refusal_reason(run: RunRecord, pruned: Mapping[str, int]) -> str | None:
    """Explain why a replay row cannot be copied without losing history."""
    if not _paired_calls(run):
        return "unpaired tool calls"
    for message in run.messages:
        if message.id in pruned:
            return "pruned tool output"
        if message.meta.compaction_summary is not None:
            return "compacted messages"
        if not native_history_is_copyable(message):
            return "a native checkpoint"
        if any(media.content is None for _, media in media_items(message)):
            return "missing media content"
    return None


def prepare_fork_seed(child: DelegationChild, inherited: Sequence[RunRecord]) -> list[RunRecord]:
    """Copy messages without sharing the source run's identity, billing, or replay state."""
    identity = child_execution_identity(child)
    return [
        RunRecord(
            run_id=uuid4().hex,
            session_id=child.session_id,
            user_id=identity.requester_id,
            agent_id=child.child_agent_name,
            status=RunStatus.completed,
            messages=[
                replace(
                    message,
                    from_history=False,
                    metrics=MessageMetrics(),
                    meta=replace(
                        message.meta,
                        aggregate_usage=False,
                        request_identity=None,
                        cache_routing=None,
                        # The new runs do not inherit the source's native replay basis.
                        native_compaction=UNSET,
                    ),
                )
                for message in record.messages
            ],
        )
        for record in inherited
    ]


async def save_fork_seed(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    runs: Sequence[RunRecord],
) -> None:
    """Save the verified prefix before the destination can run."""
    identity = child_execution_identity(child)
    session = ConversationSession(session_id=child.session_id, kind="agent", owner_id=child.child_agent_name)
    try:
        await run_session_storage_operation(
            partial(open_child_storage, delegation_storage_config(config, child.storage_bindings), paths, identity),
            lambda store: store.save_replay_seed(session, runs),
            session_id=child.session_id,
        )
    except checkpoint_read_errors() as exc:
        msg = "Cannot fork: could not save the copied history."
        raise SessionForkError(msg) from exc


async def seed_fork_child(child: DelegationChild, cut: SubagentForkCut, config: Config, paths: RuntimePaths) -> None:
    """Save a new subagent's history before its handle can be recovered."""

    def prepare() -> list[RunRecord]:
        rows = []
        for turn in cut.turns:
            copied = prepare_fork_seed(child, turn)
            # Keep the turn boundary using only the new rows' IDs.
            for previous, run in pairwise(copied):
                run.metadata = {CONTINUED_RUNS_METADATA_KEY: [previous.run_id]}
            rows.extend(copied)
        return rows

    runs = await asyncio.to_thread(prepare)
    await save_fork_seed(child, config, paths, runs)


@dataclass(frozen=True)
class SubagentForkCut:
    """A verified prefix of one subagent's completed turns."""

    source_subagent_id: str
    storage_bindings: dict[str, dict[str, object]]
    turns: tuple[tuple[RunRecord, ...], ...]

    @property
    def at_turn(self) -> int:
        """Return the last included turn number."""
        return len(self.turns)


def _completed_turns(session: ConversationSession, requester_id: str | None) -> list[list[RunRecord]]:
    scope = owner_scope(session)
    turns: list[list[RunRecord]] = []
    turn_ids: set[str] = set()
    for run in session.runs:
        if not replays_in_scope(run, scope):
            continue
        if (
            not isinstance(run, RunRecord)
            or run.session_id != session.session_id
            or run.user_id != requester_id
            or run.status is not RunStatus.completed
        ):
            msg = "Cannot fork subagent: its replay contains an unsettled or mismatched run."
            raise SessionForkError(msg)
        if not turn_ids.intersection(predecessor_run_ids(run.metadata)):
            turns.append([])
            turn_ids.clear()
        turns[-1].append(run)
        turn_ids.add(run.run_id)
    return turns


def _read_subagent_fork_history(
    source: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    at_turn: int | None,
) -> SubagentForkCut:
    identity = child_execution_identity(source)
    bindings = source.storage_bindings or freeze_delegation_storage(
        config,
        (source.caller_agent_name, source.child_agent_name),
    )
    store = probe_child_storage(delegation_storage_config(config, bindings), paths, identity)
    session = None if store is None else store.load_session(source.session_id, exact_video=True)
    if session is None or session.kind != "agent" or session.owner_id != source.child_agent_name:
        msg = "Cannot fork subagent: its session history is unavailable."
        raise SessionForkError(msg)
    if session.summary is not None:
        msg = "Cannot fork subagent: its session history has been compacted."
        raise SessionForkError(msg)
    turns = _completed_turns(session, identity.requester_id)
    if not turns:
        msg = "Cannot fork subagent: it has no completed turns to fork."
        raise SessionForkError(msg)
    selected = len(turns) if at_turn is None else at_turn
    if selected > len(turns):
        msg = f"Cannot fork subagent at turn {selected}: only {len(turns)} completed turn(s) available."
        raise SessionForkError(msg)
    prefix = tuple(tuple(turn) for turn in turns[:selected])
    pruned = history_scope_state_from_metadata(session.metadata).pruned_tool_output_map()
    for run in (run for turn in prefix for run in turn):
        if reason := copy_refusal_reason(run, pruned):
            msg = f"Cannot fork subagent: its session history contains {reason}."
            raise SessionForkError(msg)
    return SubagentForkCut(source.subagent_id, bindings, prefix)


async def verify_subagent_fork_history(
    source: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    at_turn: int | None,
) -> SubagentForkCut:
    """Read and verify the source's replay without opening a destination."""
    try:
        return await asyncio.to_thread(_read_subagent_fork_history, source, config, paths, at_turn)
    except SessionForkError:
        raise
    except checkpoint_read_errors() as exc:
        msg = "Cannot fork subagent: its session history could not be read."
        raise SessionForkError(msg) from exc

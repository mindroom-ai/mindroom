"""Server-pinned replay history for workflow session forks."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, replace
from functools import partial
from typing import TYPE_CHECKING, TypedDict, cast
from uuid import uuid4

from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import open_child_storage, probe_child_storage
from mindroom.history.types import history_scope_state_from_metadata
from mindroom.llm.message_meta import UNSET
from mindroom.llm.messages import media_items
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics
from mindroom.session_storage.checkpoint import checkpoint_read_errors
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.types import ConversationSession
from mindroom.workflow_runs.replay import result_digest

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.usage import Decoded
    from mindroom.session_storage.store import ConversationStore
    from mindroom.workflow_runs.models import WorkflowNode

__all__ = [
    "FORK_HISTORY",
    "FORK_POLICY",
    "ForkCut",
    "ForkHistoryError",
    "HistorySlice",
    "extend_fork_history",
    "fork_cut",
    "fork_policy",
    "pin_turn_history",
    "require_fork_policy",
    "use_fork_history",
]

FORK_HISTORY = "_fork_history"
FORK_POLICY = "_fork_policy"
_HISTORY_UNAVAILABLE = "Cannot fork or continue this branch: its exact session history is unavailable or compacted."
_CONFIG_CHANGED = "Cannot fork or continue this branch: its agent, model, persona, tools or worker policy changed."


class ForkHistoryError(ValueError):
    """A fork cannot use the selected history or execution policy."""


class HistorySlice(TypedDict):
    """The exact replay rows added by one settled SDK turn, including its schema corrections."""

    session_id: str
    runs: list[tuple[str, str]]


class ForkCut(TypedDict):
    """A durable cut with no source grants, paths, or live child handles."""

    policy: str
    history: list[HistorySlice]


def fork_cut(session: WorkflowNode) -> ForkCut | None:
    """Read the cut saved by registration, not the session's mutable dispatch links."""
    return cast("ForkCut | None", session.request.get("fork"))


def fork_policy(child: DelegationChild, config: Config) -> str:
    """Save equality evidence, not configuration or resolved credentials, for a fresh child under this cut."""
    scoped = config.get_agent(child.child_agent_name)
    model = config.models.get(child.requested_model_name) or config.models.get(
        child.requested_model_name.partition("@")[0],
    )
    return result_digest(
        [
            asdict(replace(child_execution_identity(child), session_id=None)),
            child.storage_bindings,
            child.requested_model_name,
            child.agent_mode,
            asdict(child.persona) if child.persona is not None else None,
            child.dedicated_worker,
            child.worker_resource_profile,
            asdict(child.worker_sandbox) if child.worker_sandbox is not None else None,
            scoped.model_dump(mode="json"),
            config.defaults.model_dump(mode="json"),
            config.tool_approval.model_dump(mode="json"),
            model.model_dump(mode="json") if model is not None else None,
            [entry.model_dump(mode="json") for entry in config.plugins],
        ],
    )


def require_fork_policy(saved: str | None, actual: str) -> None:
    """Do not reinterpret a retained cut under a different policy."""
    if saved != actual:
        raise ForkHistoryError(_CONFIG_CHANGED)


def _message_digest(run: RunRecord) -> str:
    return result_digest([message.to_dict() for message in run.messages])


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


def pin_turn_history(
    node: WorkflowNode,
    child: DelegationChild,
    records: Sequence[Decoded[RunRecord | None]],
) -> str:
    """Pin exactly the settled replay records, not tool/audit evidence or billing rows."""
    earlier = node.links.get(FORK_HISTORY)
    pins: HistorySlice | None = {"session_id": child.session_id, "runs": []} if earlier is None else json.loads(earlier)
    if pins is None or pins["session_id"] != child.session_id:
        return "null"
    for record in records:
        run = record.value
        if not record.complete or run is None or run.status is not RunStatus.completed:
            return "null"
        pins["runs"].append((run.run_id, _message_digest(run)))
    return json.dumps(pins, separators=(",", ":"))


def extend_fork_history(session: WorkflowNode, turns: Sequence[WorkflowNode]) -> list[HistorySlice]:
    """Flatten original run pins, even after a branch restarts on a fresh child seeded from them."""
    cut = fork_cut(session)
    history = [] if cut is None else list(cut["history"])
    child_sessions: set[str] = set()
    for turn in turns:
        pinned: HistorySlice | None = json.loads(turn.links.get(FORK_HISTORY, "null"))
        if pinned is None:
            raise ForkHistoryError(_HISTORY_UNAVAILABLE)
        child_sessions.add(pinned["session_id"])
        history.append(pinned)
    # Ordinary sessions can fall back to a text transcript instead of continuing the old child.
    if cut is None and len(child_sessions) > 1:
        raise ForkHistoryError(_HISTORY_UNAVAILABLE)
    return history


def _read_fork_history(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    history: Sequence[HistorySlice],
) -> list[RunRecord]:
    """Recheck the live replay view so deletes, folds, and tool pruning never revive removed content."""
    identity = child_execution_identity(child)
    records = []
    sessions: dict[str, tuple[ConversationSession, dict[str, int], dict[str, int]]] = {}
    last_index: dict[str, int] = {}
    for part in history:
        session_id = part["session_id"]
        if session_id not in sessions:
            store = probe_child_storage(config, paths, replace(identity, session_id=session_id))
            session = None if store is None else store.load_session(session_id)
            if session is None or session.summary is not None or session.owner_id != child.child_agent_name:
                raise ForkHistoryError(_HISTORY_UNAVAILABLE)
            sessions[session_id] = (
                session,
                history_scope_state_from_metadata(session.metadata).pruned_tool_output_map(),
                {run.run_id: pos for pos, run in enumerate(session.runs)},
            )
        session, pruned, index = sessions[session_id]
        for run_id, digest in part["runs"]:
            pos = index.get(run_id, -1)
            if pos <= last_index.get(session_id, -1):
                raise ForkHistoryError(_HISTORY_UNAVAILABLE)
            last_index[session_id] = pos
            run = session.runs[pos]
            if (
                not isinstance(run, RunRecord)
                or run.session_id != session_id
                or run.user_id != identity.requester_id
                or run.agent_id != child.child_agent_name
                or run.parent_run_id is not None
                or run.status is not RunStatus.completed
                or not _paired_calls(run)
                or _message_digest(run) != digest
                or any(
                    msg.id in pruned
                    or msg.meta.compaction_summary is not None
                    or msg.meta.native_compaction is not UNSET
                    or any(media.content is None for _, media in media_items(msg))
                    for msg in run.messages
                )
            ):
                raise ForkHistoryError(_HISTORY_UNAVAILABLE)
            records.append(run)
    return records


async def use_fork_history(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    history: Sequence[HistorySlice],
    *,
    seed: bool,
) -> None:
    """Verify a cut and, for a fresh child, save only completed typed messages before its job starts."""
    if not history:
        return
    try:
        records = await asyncio.to_thread(_read_fork_history, child, config, paths, history)
    except checkpoint_read_errors() as exc:
        raise ForkHistoryError(_HISTORY_UNAVAILABLE) from exc
    if not seed:
        return
    identity = child_execution_identity(child)
    session = ConversationSession(session_id=child.session_id, kind="agent", owner_id=child.child_agent_name)

    def write(store: ConversationStore) -> None:
        for record in records:
            messages = [
                replace(
                    message,
                    from_history=False,
                    metrics=MessageMetrics(),
                    meta=replace(message.meta, aggregate_usage=False, request_identity=None, cache_routing=None),
                )
                for message in record.messages
            ]
            copied = RunRecord(
                run_id=uuid4().hex,
                session_id=session.session_id,
                user_id=identity.requester_id,
                agent_id=child.child_agent_name,
                status=RunStatus.completed,
                messages=messages,
            )
            if store.save_run(session, copied, record_usage=False) != "written":
                raise ForkHistoryError(_HISTORY_UNAVAILABLE)

    await run_session_storage_operation(
        partial(open_child_storage, config, paths, identity),
        write,
        session_id=child.session_id,
    )

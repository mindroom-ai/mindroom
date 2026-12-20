"""Server-pinned replay history for workflow session forks."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, TypedDict, cast
from uuid import uuid4

from mindroom.delegation.fork_policy import FORK_POLICY, SessionForkError, fork_policy, require_fork_policy
from mindroom.delegation.state import RESTART_INTERRUPTION_REASON, child_execution_identity
from mindroom.delegation.storage import (
    delegation_storage_config,
    open_child_storage,
    probe_child_storage,
    read_child_record,
)
from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.types import history_scope_state_from_metadata, owner_scope
from mindroom.llm.message_meta import UNSET
from mindroom.llm.messages import media_items
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, native_history_is_copyable
from mindroom.session_storage.checkpoint import checkpoint_read_errors
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.turn import predecessor_run_ids
from mindroom.workflow_runs.models import WorkflowNodeState
from mindroom.workflow_runs.replay import result_digest

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.llm.usage import Decoded
    from mindroom.workflow_runs.models import WorkflowNode
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "FORK_HISTORY",
    "FORK_SEED",
    "ForkCut",
    "HistorySlice",
    "extend_fork_history",
    "fork_cut",
    "fork_seed",
    "fork_seed_owner_links",
    "pin_turn_history",
    "prepare_session_turn",
    "save_fork_seed",
    "verify_fork_history",
]

FORK_HISTORY = "_fork_history"
FORK_SEED = "_fork_seed"
_HISTORY_UNAVAILABLE = "Cannot fork or continue this branch: its exact session history is unavailable or compacted."


class HistorySlice(TypedDict):
    """The exact replay rows added by one settled SDK turn, including its schema corrections."""

    session_id: str
    runs: list[tuple[str, str]]


class _ForkSeed(HistorySlice):
    """The copied prefix and exact turn boundaries owned by one registration generation."""

    registration: int
    inherited: int
    covered: list[tuple[str, str, int, int]]  # Turn key, digest, generation, and exclusive row offset.


class ForkCut(TypedDict):
    """A durable cut with no source grants, paths, or live child handles."""

    policy: str
    history: list[HistorySlice]


def fork_cut(session: WorkflowNode) -> ForkCut | None:
    """Read the cut saved by registration, not the session's mutable dispatch links."""
    return cast("ForkCut | None", session.request.get("fork"))


def fork_seed(node: WorkflowNode) -> _ForkSeed | None:
    """Read the private seed published by the registration or pending on a correcting turn."""
    raw = node.links.get(FORK_SEED)
    return json.loads(raw) if raw is not None else None


def _message_digest(run: RunRecord) -> str:
    messages = [message.to_dict() for message in run.messages]
    for message in messages:
        if AFTER_CHECKPOINT_KEY in (data := message.get("provider_data") or {}):
            # The store may stamp this checkpoint after settlement without changing the answer.
            if rest := {key: value for key, value in data.items() if key != AFTER_CHECKPOINT_KEY}:
                message["provider_data"] = rest
            else:
                del message["provider_data"]
    return result_digest(messages)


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


def _billing_only_restart(run: RunRecord, child: DelegationChild) -> bool:
    return (
        run.status is RunStatus.error
        and run.error == RESTART_INTERRUPTION_REASON
        and run.parent_run_id is None
        and run.agent_id == child.child_agent_name
        and not (run.content or run.tools or run.nested_tool_calls)
        and not any(
            msg.tool_calls
            or msg.role == "tool"
            or (msg.role == "assistant" and (msg.content is not None or msg.meta.cut_off_text is not None))
            for msg in run.messages
        )
    )


def pin_turn_history(
    node: WorkflowNode,
    child: DelegationChild,
    records: Sequence[Decoded[RunRecord | None]],
    config: Config,
    paths: RuntimePaths,
) -> str:
    """Pin exactly the settled replay records, not tool/audit evidence or billing rows."""
    earlier = node.links.get(FORK_HISTORY)
    pins: HistorySlice | None = {"session_id": child.session_id, "runs": []} if earlier is None else json.loads(earlier)
    if pins is None or pins["session_id"] != child.session_id:
        return "null"
    completed: dict[str, RunRecord] = {}
    predecessors: set[str] = set()
    for index, record in enumerate(records):
        run = record.value
        if not record.complete or run is None:
            return "null"
        if run.status is RunStatus.completed:
            completed[run.run_id] = run
        elif index == len(records) - 1 or not _billing_only_restart(run, child):
            # Only older restart attempts can be billing-only; the current job must supply its replay row.
            return "null"
        predecessors.update(predecessor_run_ids(run.metadata))
    if predecessors - completed.keys():
        try:
            ordered = _with_predecessors(child, config, paths, completed, predecessors)
        except checkpoint_read_errors():
            return "null"
    else:
        ordered = list(completed.values())
    if ordered is None or (
        child.workflow_fork_policy is None
        and (
            (policy := node.links.get(FORK_POLICY)) is None
            or any((run.metadata or {}).get(FORK_POLICY) != policy for run in ordered)
        )
    ):
        return "null"
    pins["runs"].extend((run.run_id, _message_digest(run)) for run in ordered)
    return json.dumps(pins, separators=(",", ":"))


def _with_predecessors(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    completed: dict[str, RunRecord],
    predecessors: set[str],
) -> list[RunRecord] | None:
    # Billing provenance identifies the attempts, but the session log determines their order.
    identity = child_execution_identity(child)
    store = probe_child_storage(delegation_storage_config(config, child.storage_bindings), paths, identity)
    if store is None:
        return None
    needed = set(completed) | predecessors
    ordered: list[RunRecord] = []
    for row in store.list_runs(child.session_id):
        if row.run_id not in needed:
            continue
        run = completed.get(row.run_id)
        if run is None:
            verified = read_child_record(store, row.run_id, identity)
            run = verified.value
            if not verified.complete or run is None:
                return None
        if run.parent_run_id is not None or run.agent_id != child.child_agent_name:
            return None
        needed.remove(run.run_id)
        if run.status is RunStatus.completed:
            ordered.append(run)
    return None if needed else ordered


def _seed_prefix(seed: _ForkSeed, turns: Sequence[WorkflowNode]) -> list[HistorySlice]:
    if "covered" not in seed or not 0 <= (offset := seed["inherited"]) <= len(seed["runs"]):
        raise SessionForkError(_HISTORY_UNAVAILABLE)
    session_id, runs = seed["session_id"], seed["runs"]
    history: list[HistorySlice] = [{"session_id": session_id, "runs": runs[:offset]}]
    for turn, (key, digest, generation, end) in zip(turns, seed["covered"], strict=False):
        if (turn.key, turn.digest, turn.generation) != (key, digest, generation) or not offset < end <= len(runs):
            raise SessionForkError(_HISTORY_UNAVAILABLE)
        history.append({"session_id": session_id, "runs": runs[offset:end]})
        offset = end
    return history


def extend_fork_history(
    session: WorkflowNode,
    turns: Sequence[WorkflowNode],
    policy: str,
    *,
    pending: _ForkSeed | None = None,
) -> ForkCut:
    """Select the authoritative copied prefix and append only its later same-child rows."""
    cut = fork_cut(session)
    history: list[HistorySlice] = []
    covered = 0
    if cut is not None:
        require_fork_policy(cut["policy"], policy)
        if (seed := pending or fork_seed(session)) is None:
            if turns:
                raise SessionForkError(_HISTORY_UNAVAILABLE)
            history = list(cut["history"])
        else:
            history = _seed_prefix(seed, turns)
            covered = min(len(turns), len(seed["covered"]))
    for turn in turns[covered:]:
        pinned: HistorySlice | None = json.loads(turn.links.get(FORK_HISTORY, "null"))
        if pinned is None:
            raise SessionForkError(_HISTORY_UNAVAILABLE)
        require_fork_policy(turn.links.get(FORK_POLICY), policy)
        history.append(pinned)
    # Ordinary sessions can fall back to a text transcript instead of continuing the old child.
    if len({part["session_id"] for part in history}) > 1:
        raise SessionForkError(_HISTORY_UNAVAILABLE)
    return {"policy": policy, "history": history}


def _read_fork_history(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    history: Sequence[HistorySlice],
    *,
    local: bool,
) -> list[RunRecord]:
    """Verify an exact source cut or the retained rows of an already seeded branch."""
    if not any(part["runs"] for part in history):
        return []
    session_id = history[0]["session_id"]
    if local and session_id != child.session_id:
        raise SessionForkError(_HISTORY_UNAVAILABLE)
    identity = child_execution_identity(child)
    store = probe_child_storage(config, paths, replace(identity, session_id=session_id))
    session = None if store is None else store.load_session(session_id)
    if store is None or session is None or session.owner_id != child.child_agent_name:
        raise SessionForkError(_HISTORY_UNAVAILABLE)
    if session.summary is not None and not local:
        raise SessionForkError(_HISTORY_UNAVAILABLE)
    # Local compaction hides covered runs without deleting them. Check the stored prefix, but let normal
    # continuation use only the live replay view (including its summary and tool-output pruning).
    rows = store.list_runs(session_id) if session.summary is not None else session.runs
    if not local:
        scope = owner_scope(session)
        rows = [run for run in rows if replays_in_scope(run, scope)]
    pruned = history_scope_state_from_metadata(session.metadata).pruned_tool_output_map()
    index = {run.run_id: pos for pos, run in enumerate(rows)}
    records = []
    last_index = -1
    for part in history:
        for run_id, digest in part["runs"]:
            pos = index.get(run_id, -1)
            # Copy every visible row through the cut, but ignore later advances in the source.
            if pos <= last_index or (not local and pos != last_index + 1):
                raise SessionForkError(_HISTORY_UNAVAILABLE)
            last_index = pos
            run = rows[pos]
            if (
                not isinstance(run, RunRecord)
                or run.session_id != session_id
                or run.user_id != identity.requester_id
                or run.agent_id != child.child_agent_name
                or run.parent_run_id is not None
                or run.status is not RunStatus.completed
                or _message_digest(run) != digest
                or (not local and not _can_copy(run, pruned))
            ):
                raise SessionForkError(_HISTORY_UNAVAILABLE)
            records.append(run)
    return records


def _can_copy(run: RunRecord, pruned: Mapping[str, int]) -> bool:
    return _paired_calls(run) and not any(
        msg.id in pruned
        or msg.meta.compaction_summary is not None
        or not native_history_is_copyable(msg)
        or any(media.content is None for _, media in media_items(msg))
        for msg in run.messages
    )


async def verify_fork_history(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    cut: ForkCut,
    *,
    local: bool = False,
) -> list[RunRecord]:
    """Verify and return pinned rows without copying them."""
    try:
        return await asyncio.to_thread(_read_fork_history, child, config, paths, cut["history"], local=local)
    except SessionForkError:
        raise  # Preserve the distinction from a storage failure (also caught as ValueError below).
    except checkpoint_read_errors() as exc:
        raise SessionForkError(_HISTORY_UNAVAILABLE) from exc


async def prepare_session_turn(
    store: WorkflowRunStore,
    node: WorkflowNode,
    session: WorkflowNode,
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    *,
    attempt: int,
    correction: bool,
) -> tuple[dict[str, str], list[RunRecord]]:
    """Pin the turn's policy and verify or prepare the exact replay prefix for a fork."""
    policy = fork_policy(child, config)
    links = {FORK_POLICY: policy}
    if fork_cut(session) is None:
        # Repair ordinary answers without attesting to old runs under a different policy.
        return ({} if correction and node.links.get(FORK_POLICY) != policy else links), []

    turns = await asyncio.to_thread(store.session_turns, node.run_id, session.key)
    boundary = cast("int", node.request["turn"])
    # A recovered job can still name an earlier attempt than the replayed prefix.
    earlier = sorted(
        (
            turn
            for turn in turns
            if turn.attempt == attempt
            and turn.state is WorkflowNodeState.COMPLETED
            and not turn.stale
            and cast("int", turn.request["turn"]) < boundary
        ),
        key=lambda turn: (cast("int", turn.request["turn"]), turn.seq),
    )
    if correction:
        if child.previous_delegation_id is None:
            msg = "Cannot correct this branch: its previous child is unavailable."
            raise SessionForkError(msg)
        earlier.append(node)
    cut = extend_fork_history(session, earlier, policy, pending=fork_seed(node) if correction else None)
    if child.previous_delegation_id is not None:
        await verify_fork_history(child, config, paths, cut, local=True)
        return links, []
    records = await verify_fork_history(child, config, paths, cut)
    pins, rows = await asyncio.to_thread(_prepare_seed, child, records)
    history = cut["history"]
    split = len(history) - len(earlier)
    offset = inherited = sum(len(part["runs"]) for part in history[:split])
    covered = []
    for turn, part in zip(earlier, history[split:], strict=True):
        offset += len(part["runs"])
        covered.append((turn.key, turn.digest, turn.generation, offset))
    seed = _ForkSeed(**pins, registration=session.generation, inherited=inherited, covered=covered)
    links[FORK_SEED] = json.dumps(seed, separators=(",", ":"))
    return links, rows


def fork_seed_owner_links(node: WorkflowNode) -> tuple[int, dict[str, str]] | None:
    """Publish the successfully copied prefix without including the answer just produced."""
    if (seed := fork_seed(node)) is None:
        return None
    return seed["registration"], {FORK_SEED: node.links[FORK_SEED]}


def _prepare_seed(child: DelegationChild, inherited: Sequence[RunRecord]) -> tuple[HistorySlice, list[RunRecord]]:
    """Prepare copied messages and their pins without touching the destination store."""
    identity = child_execution_identity(child)
    pins: HistorySlice = {"session_id": child.session_id, "runs": []}
    runs = []
    for record in inherited:
        messages = [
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
        ]
        copied = RunRecord(
            run_id=uuid4().hex,
            session_id=child.session_id,
            user_id=identity.requester_id,
            agent_id=child.child_agent_name,
            status=RunStatus.completed,
            messages=messages,
        )
        runs.append(copied)
        pins["runs"].append((copied.run_id, _message_digest(copied)))
    return pins, runs


async def save_fork_seed(
    child: DelegationChild,
    config: Config,
    paths: RuntimePaths,
    runs: Sequence[RunRecord],
) -> None:
    """Persist the verified seed after dispatch claims it and before the job starts."""
    identity = child_execution_identity(child)
    session = ConversationSession(session_id=child.session_id, kind="agent", owner_id=child.child_agent_name)
    try:
        await run_session_storage_operation(
            partial(open_child_storage, config, paths, identity),
            lambda store: store.save_replay_seed(session, runs),
            session_id=child.session_id,
        )
    except checkpoint_read_errors() as exc:
        raise SessionForkError(_HISTORY_UNAVAILABLE) from exc

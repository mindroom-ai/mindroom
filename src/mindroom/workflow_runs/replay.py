"""The replay rules of workflow runs, as pure functions: digests, lane keys, the decision for a call, dirty lanes."""

from __future__ import annotations

import hashlib
import json
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, cast

from mindroom.script_runs.models import ScriptCallRecord, ScriptCallState, ScriptToolGrant
from mindroom.workers.backend_kinds import requests_dedicated_worker
from mindroom.workflow_runs.models import (
    ATTEMPT_DURABLE_WAITS,
    LIVE_NODE_STATES,
    NodeProtection,
    NodeReceipt,
    WorkflowNode,
    WorkflowNodeState,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from mindroom.workflow_runs.models import NodeRequest

__all__ = [
    "CALLING_NODE",
    "DIRTY_AGENT_PREFIX",
    "DIRTY_DIGEST",
    "INTERRUPTED",
    "NO_AGENTS",
    "OUT_OF_TIME",
    "OWNER_NOT_READY",
    "RUN_ENDED",
    "TIMED_PREFIX",
    "Action",
    "Outcome",
    "Prefix",
    "call_outcome",
    "calling_node",
    "changed",
    "decide",
    "fanout_branch",
    "has_amendment_proof",
    "indeterminate",
    "is_direct_agent",
    "is_dirty_digest",
    "mandatory_history",
    "may_have_written",
    "nested_key",
    "node_digest",
    "ordinary_digest",
    "owns_child_group",
    "parent_group",
    "parse_timestamp",
    "receipt",
    "result_digest",
    "saved_workflow",
    "sdk_transcript",
    "split_key",
    "unless_proven",
    "wire_digest",
]

type Action = Literal[
    "hit",
    "attach",
    "raise_indeterminate",
    "run",
    "current",
    "identity",
    "reconcile",
    "recorded",
    "mismatch",
]
type Outcome = tuple[WorkflowNodeState, object, dict[str, object] | None]

# Written onto earlier-attempt rows after a node that ran, so they rerun without colliding with explicit reruns ('').
DIRTY_DIGEST = "dirty"
DIRTY_AGENT_PREFIX = f"{DIRTY_DIGEST}:"
_UNPROVEN = "unproven:"
_WIRE = "wire-v1:"
INTERRUPTED: dict[str, object] = {"kind": "interrupted", "message": "The call was interrupted before its tool ran."}
# How the engine's wait for an agent with a timeout is named, before its job's ID.
TIMED_PREFIX = "timed:"
OWNER_NOT_READY = "The run's agent is not ready in the run's room yet. Try again in a moment."
NO_AGENTS = "A workflow runs agents as background tool jobs. Set background_tool_jobs.enabled: true."
RUN_ENDED = "The run ended before the agent did."
OUT_OF_TIME = (
    'The run used its {hours:g} hours of working time. workflow_write(action="resume", run_id=...) continues it.'
)
_SHELL_COMMAND = ScriptToolGrant("shell", "run_shell_command")
# The node of the script's tool call that the current task runs, for a call of the `workflow` toolkit made in it.
CALLING_NODE: ContextVar[tuple[str, str, int] | None] = ContextVar("workflow_calling_node", default=None)


def node_digest(kind: str, args: dict[str, object]) -> str:
    """Return the SHA-256 of a call's kind and arguments in canonical JSON."""
    return result_digest({"kind": kind, "args": args})


def result_digest(result: object) -> str:
    """Return the SHA-256 of a result in canonical JSON, which tells 1 from 1.0 and from true as the script may."""
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def split_key(key: str) -> tuple[str, int]:
    """Split a node key `lane@index` (or child key `lane@index?<hash>`) into its lane and index."""
    lane, _, index = key.rpartition("@")
    return lane, int(index.partition("?")[0])


def sdk_transcript(nodes: Iterable[WorkflowNode], attempt: int) -> Iterator[WorkflowNode]:
    """The current SDK calls, including rows that cannot prove an amendment."""
    for node in nodes:
        if node.attempt != attempt or node.stale:
            continue
        if node.wire_digest is None and (
            (node.kind == "ask" and "?" in node.key.rpartition("@")[2])
            or (node.kind == "group" and "child_run_id" in node.links)
        ):
            continue
        yield node


def wire_digest(request: NodeRequest, *, reused: WorkflowNode | None = None) -> str:
    """Identify a raw SDK call; opaque inputs and loose cache hits grant recovery identity, not proof."""
    identity = {
        key: request.meta[key]
        for key in ("timeout", "members", "name", "inputs", "max_concurrent")
        if key in request.meta
    }
    identity["cached"] = request.meta.get("cached") is not False
    opaque = request.meta.get("opaque_inputs") is True
    if opaque:
        identity["opaque_inputs"] = True
    # Unlike ordinary cache identity, tool arguments and JSON state values can observe object order.
    raw = json.dumps([request.kind, request.args, identity], separators=(",", ":"), ensure_ascii=False)
    digest = _WIRE + hashlib.sha256(raw.encode("utf-8", errors="surrogatepass")).hexdigest()
    inputs = identity.get("inputs")
    missing_inputs = (
        request.kind == "group"
        and request.args.get("op") in ("run", "foreach")
        and not (isinstance(inputs, str) and inputs.startswith("ordered:"))
    )
    if opaque or missing_inputs or (reused is not None and reused.wire_digest != digest):
        return _UNPROVEN + digest
    return digest


def is_dirty_digest(digest: str) -> bool:
    """A dirty agent retains its original digest, but its result is still invalidated."""
    return digest == DIRTY_DIGEST or digest.startswith(DIRTY_AGENT_PREFIX)


def is_direct_agent(node: WorkflowNode) -> bool:
    """A broker-gated delegation displays as an agent but retains the original tool identity."""
    if node.kind != "agent":
        return False
    digest = node.digest.removeprefix(DIRTY_AGENT_PREFIX)
    if digest == node_digest("agent", node.request):
        return True
    if node.request.get("sandbox") is not True:
        return False
    # Scratch placement may have made an implied sandbox explicit only in the stored request.
    unprojected = {key: value for key, value in node.request.items() if key != "sandbox"}
    return requests_dedicated_worker(unprojected) and digest == node_digest("agent", unprojected)


def _unstarted_wait(node: WorkflowNode) -> bool:
    return node.state is WorkflowNodeState.QUEUED and node.kind in ATTEMPT_DURABLE_WAITS


def mandatory_history(node: WorkflowNode) -> bool:
    """Read the recovery obligation independently of this generation's position in its lane."""
    return node.protected is NodeProtection.SEALED or not (
        node.abandoned or (_unstarted_wait(node) and "event_id" not in node.links)
    )


def has_amendment_proof(node: WorkflowNode) -> bool:
    """A joined prefix needs an exact request and a settled, replayable result."""
    return (node.wire_digest or "").startswith(_WIRE) and node.state not in LIVE_NODE_STATES


def saved_workflow(node: WorkflowNode | None, name: str) -> str | None:
    """The exact source identity named by this saved `run()` group, if any."""
    if (
        node is not None
        and node.kind == "group"
        and node.request.get("op") == "run"
        and node.request.get("name") == name
    ):
        sha256 = node.request.get("source_sha256")
        return sha256 if isinstance(sha256, str) else None
    return None


def ordinary_digest(request: NodeRequest, saved: WorkflowNode | None) -> str:
    """Compare a bare tool to its saved owner without resolving today's catalog."""
    digest = node_digest(request.kind, request.args)
    if saved is not None and request.kind == "tool" and "toolkit" not in request.args:
        if saved.kind == "tool" and saved.digest and not is_dirty_digest(saved.digest):
            bare = {k: v for k, v in saved.request.items() if k != "toolkit"}
            if node_digest("tool", bare) == digest:
                return saved.digest
        elif saved.kind == "agent" and request.args.get("function") == "run_subagent":
            return node_digest("tool", request.args | {"toolkit": "delegate"})
    return digest


@dataclass(slots=True)
class _Entry:
    node: WorkflowNode
    seen: bool = False
    delivered: bool = False
    joined: bool = False


@dataclass(slots=True)
class Prefix:
    """A transient view of one protected prefix, in original sequence order."""

    entries: dict[str, _Entry] = field(default_factory=dict)
    failure: str | None = None

    @classmethod
    def load(cls, rows: Iterable[WorkflowNode]) -> Prefix:
        """Load the prefix and infer which groups must already have joined."""
        rows = list(rows)
        last: dict[str, int] = {}
        for row in rows:
            last[row.lane] = max(last.get(row.lane, -1), row.idx)
        entries = {
            row.key: _Entry(row, joined=row.protected is NodeProtection.SEALED or last[row.lane] > row.idx)
            for row in rows
        }
        return cls(entries)

    def refresh(self, node: WorkflowNode | None) -> None:
        """Retire matching obligations after late settlement without losing their structural position."""
        entry = None if node is None else self.entries.get(node.key)
        if node is not None and entry is not None and node.generation == entry.node.generation and node.abandoned:
            entry.node = replace(entry.node, abandoned=True)

    def out_of_order(self, node: WorkflowNode, *, strict: bool) -> bool:
        """A retry may revisit a proved key, but a lane may not skip earlier recorded calls."""
        if node.idx == 0 or self.seen(node):
            return False
        for idx in range(node.idx - 1, -1, -1):
            before = self.entries.get(f"{node.lane}@{idx}")
            if before is None:
                return strict
            if mandatory_history(before.node):
                return not before.seen
        return False

    def mark(self, key: str) -> None:
        """Mark an admitted entry, not a source lookup or a speculative result read."""
        if (entry := self.entries.get(key)) is not None:
            entry.seen = True

    def seen(self, node: WorkflowNode) -> bool:
        """Return whether the caller has admitted this exact saved generation."""
        entry = self.entries.get(node.key)
        return entry is not None and entry.seen and entry.node.generation == node.generation

    def deliver(self, node: WorkflowNode) -> None:
        """Cover an admitted result only after streaming its full body."""
        assert self.seen(node)
        self.entries[node.key].delivered = True

    def omitted(self, *, require_delivery: bool = False) -> WorkflowNode | None:
        """Return the first call without sufficient coverage for this crossing."""
        for entry in self.entries.values():
            node = entry.node
            spilled = require_delivery and node.state is WorkflowNodeState.COMPLETED and node.result_file is not None
            if mandatory_history(node) and (not entry.seen or (spilled and not entry.delivered)):
                return node
        return None

    def closed_parent(self, key: str) -> WorkflowNode | None:
        """Find an enclosing group proven joined, including by a subsequent call in its parent's lane."""
        lane, _ = split_key(key)
        while (parent := parent_group(lane)) is not None:
            if (entry := self.entries.get(parent)) is not None and entry.joined:
                return entry.node
            lane = lane.rpartition("/")[0]
        return None


def parse_timestamp(text: str | None, *, utc: bool = False) -> datetime | None:
    """Read a stored timestamp, optionally interpreting offset-free values as UTC."""
    try:
        date = datetime.fromisoformat(text) if text is not None else None
    except (TypeError, ValueError):
        return None
    return date.replace(tzinfo=UTC) if utc and date is not None and date.tzinfo is None else date


def owns_child_group(parent: WorkflowNode, group: WorkflowNode) -> bool:
    """Whether a nested display group belongs to this generation of the parent call."""
    if parent.kind == "group":
        return False
    if (parent_gen := group.links.get("parent_generation")) is not None:
        return parent_gen == str(parent.generation)
    if parent.generation == 1:
        return True
    # An unstamped group that predates the current call belongs to an earlier generation.
    group_start = parse_timestamp(group.started_at, utc=True)
    parent_start = parse_timestamp(parent.started_at, utc=True)
    return group_start is None or parent_start is None or group_start >= parent_start


def fanout_branch(
    node: WorkflowNode,
    get_node: Callable[[str, str], WorkflowNode | None],
) -> tuple[WorkflowNode, int] | None:
    """Find the nearest current fan-out and branch index, looking through inline saved workflows only."""
    if node.stale:
        return None
    lane = node.lane
    while (key := parent_group(lane)) is not None:
        group = get_node(node.run_id, key)
        if group is None or group.stale or group.attempt != node.attempt or group.kind != "group":
            break
        op = group.request.get("op")
        if op in ("parallel", "foreach"):
            members = group.members or ()
            return (group, members.index(lane)) if lane in members else None
        if op != "run" or group.state is not WorkflowNodeState.COMPLETED or group.members != (lane,):
            break
        lane, _ = split_key(key)
    return None


def parent_group(lane: str) -> str | None:
    """Return the key of the group node that opened *lane*, or `None` for the root lane."""
    if not lane:
        return None
    parent_lane, _, segment = lane.rpartition("/")
    return f"{parent_lane}@{segment.partition(':')[0]}"


def may_have_written(started: bool | None) -> bool:
    """Return whether work that was handed over and ended without a result may have had an effect.

    The one rule of what may run again, asked by every path that ends a node: a stop, a timeout, a failure, a
    restart. *started* says whether the node's tool was invoked, or whether its agent started a tool call, and is
    None when no record can say. Only a record that proves the work did not start makes it safe to run again;
    anything else ends `indeterminate` and runs again only when a resume names it in `rerun`.
    """
    return started is not False


def decide(  # noqa: C901, PLR0911, PLR0912 - one outcome classification across replay policies
    saved: WorkflowNode | None,
    digest: str | None,
    *,
    cached: bool,
    attempt: int | None = None,
    wire: str | None = None,
    members: tuple[str, ...] | None = None,
    strict: bool = False,
    reconciled: bool = True,
) -> Action:
    """Interpret a node once for ordinary retry/resume, protected recovery or read-only validation."""
    if saved is None:
        return "run"
    live = saved.state in LIVE_NODE_STATES
    current = saved.attempt == attempt and not saved.stale
    if not strict and saved.protected is NodeProtection.RECOVERING and not mandatory_history(saved):
        # Work proved unstarted is outside the cut and can be replaced without relaxing proof of effects.
        return "run"
    if strict or saved.protected:
        proof = saved.wire_digest
        if strict or saved.protected is NodeProtection.SEALED:
            if not has_amendment_proof(saved) or proof != wire:
                return "mismatch"
        elif proof is None:
            # LEGACY_COMPAT: Older SDK rows have ordinary identity but no wire digest.
            # Last legacy release: v2026.12.552 (no wire evidence).
            # Handling: Same-source recovery can use ordinary identity, without granting amendment proof.
            # Coverage: tests/test_workflow_replay.py::test_missing_wire_recovers_but_cannot_prove_an_edit.
            if digest is None:
                return "identity"
            if (digest, members) != (saved.digest, saved.members):
                return "mismatch"
        elif wire is None or proof not in (wire, _UNPROVEN + wire):
            return "mismatch"
        if not live:
            return "recorded"
    if current:
        return "current"
    if _unstarted_wait(saved):
        return "run"
    if live and not reconciled:
        return "reconcile"
    if saved.state is WorkflowNodeState.INDETERMINATE:
        return "run" if not saved.digest else "raise_indeterminate"
    if saved.protected:
        return "attach"
    if digest is None:
        return "identity"
    if (
        saved.state is WorkflowNodeState.FAILED
        and (saved.error or {}).get("kind") == "skipped"
        and saved.digest.removeprefix(DIRTY_AGENT_PREFIX) == digest
        and is_direct_agent(saved)
    ):
        # Only a settled skip may reuse the original identity of a dirty call, never as amendment proof.
        return "hit"
    if saved.digest != digest:
        return "run"
    if live:
        return "attach"
    return "hit" if saved.state is WorkflowNodeState.COMPLETED and cached else "run"


def calling_node() -> tuple[str, str, int] | None:
    """Return the run, the key and the generation of the script's tool call this context runs in, if it runs in one."""
    return CALLING_NODE.get()


def nested_key(outer: tuple[str, str, int], source: bytes, args: object) -> str:
    """Return the key of a run inside a run: the call it is made in, its script and its arguments, and no call ID.

    A call that is made again under another ID, in the same turn or in a continued one, finds the run it started
    by this key: it waits for a run that still runs, and gets the report of one that ended.
    """
    identity = [*outer, hashlib.sha256(source).hexdigest(), args]
    return "nested:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def changed(node: WorkflowNode, outcome: Outcome) -> bool:
    """Return whether a call that runs on every resume answered something else than before, which dirties what follows.

    Its handle holds the digest of the earlier result, compared whole and as JSON. The live call and the look at the
    receipt of a call whose attempt died both ask, and save the answer with the node's end.
    """
    same_as = node.handle.same_as if node.handle is not None else None
    state, result, _ = outcome
    return same_as is not None and not (state is WorkflowNodeState.COMPLETED and result_digest(result) == same_as)


def indeterminate(node: WorkflowNode, said: object = None, *, cause: str | None = None) -> Outcome:
    """Return the end of a call that may have run, with what its tool *said* when it failed after it was invoked."""
    message = (
        f"This call may already have run (attempt {node.attempt}). Check its effect; "
        f'to run it again call workflow_write(action="resume", run_id=..., rerun=["{node.public_id}"]).'
    )
    message = f"{said}\n\n{message}" if said else message
    error: dict[str, object] = {"kind": "indeterminate", "message": message}
    if cause is not None:
        error["cause"] = cause
    return WorkflowNodeState.INDETERMINATE, None, error


def unless_proven(node: WorkflowNode, started: bool | None, safe: Outcome, said: object = None) -> Outcome:
    """Return how a node that ended without a result ends: as *safe* to run again only if its record proves that."""
    return indeterminate(node, said) if may_have_written(started) else safe


def _completed_outcome(node: WorkflowNode, call: ScriptCallRecord) -> Outcome:
    """Return how the node of a call that answered ends; a shell command ended only if its exit status says so."""
    facts = call.metadata or {}
    if call.grant != _SHELL_COMMAND:
        return WorkflowNodeState.COMPLETED, call.result, None
    if facts.get("not_started"):
        # The shell tool refused before any command ran, and its text says why.
        return WorkflowNodeState.FAILED, None, {"kind": "failed", "message": str(call.result)}
    if facts.get("exit_code") is None:
        # No status says the command ended: its answer was lost on the way, so it may have run.
        return indeterminate(node)
    return WorkflowNodeState.COMPLETED, {"output": call.result, "exit_code": facts["exit_code"]}, None


def call_outcome(node: WorkflowNode, call: ScriptCallRecord) -> tuple[Outcome, bool]:
    """Read an outcome and whether the broker found an unfinished call still before its effect."""
    if call.state is ScriptCallState.COMPLETED:
        return _completed_outcome(node, call), False
    details = cast("dict[str, object]", call.error if isinstance(call.error, dict) else {})
    refusal = "denied" if details.get("kind") == "approval_denied" else "failed"
    # A failed receipt without the stamp is a refusal. Without either, the call was claimed and still waited for
    # hooks or approval when its attempt ended.
    failed = call.state is ScriptCallState.FAILED
    safe = {"kind": refusal, "message": details.get("message")} if failed else INTERRUPTED
    # With the stamp the tool was invoked: whatever failed then, the tool, a check of its result or the way back,
    # the call may have had its effect, unless the call's own word says it never left for its tool.
    started = call.effect_started_at is not None and not details.get("not_started")
    said = details.get("message") if failed else None
    abandoned = not failed and call.effect_started_at is None
    return unless_proven(node, started, (WorkflowNodeState.FAILED, None, safe), said), abandoned


def receipt(node: WorkflowNode) -> NodeReceipt:
    """Return what the script is told about *node*; a result too large for the row is named, not inlined."""
    node_id = node.public_id
    spilled = node.result_file is not None
    raw = node.links.get("stop_reason")
    return NodeReceipt(
        id=node_id,
        state=node.state,
        cached=False,
        result=None if spilled else node.result,
        error=node.error,
        result_ref=f"results/{node_id}" if spilled else None,
        stop_reason=raw if isinstance(raw, str) and raw else None,
    )

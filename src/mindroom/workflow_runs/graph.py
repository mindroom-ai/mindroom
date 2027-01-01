"""The graph of a workflow run as frames and cards show it, as pure functions: rows, the fitting of a snapshot, deltas.

A script's data dependencies are invisible, so the graph shows what the engine knows: phases, the groups that calls
ran in, and the calls. Every text is bounded here, in what is shown, and never in the run.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from os.path import commonprefix
from typing import TYPE_CHECKING, Any

from mindroom.redaction import MAX_CANONICAL_JSON_INTEGER, REDACTION_FAILED, redact_sensitive_text
from mindroom.workflow_runs.models import TERMINAL_RUN_STATES, WorkflowNodeState, display_run_status
from mindroom.workflow_runs.replay import parent_group

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from mindroom.workflow_runs.models import WorkflowNode, WorkflowRun

__all__ = [
    "AGENT_KINDS",
    "FAN_OUT_OPS",
    "LOG_LINES",
    "MESSAGE_LINES",
    "REPLACE",
    "Graph",
    "fit_snapshot",
    "graph_delta",
    "graph_meta",
    "graph_rows",
    "is_shell_command",
    "node_label",
    "projected_cost_usd",
    "redacted_title",
]

# What `graph_delta` answers when the frame after a snapshot cannot be a delta.
REPLACE = "replace"
_NAME_CHARS = 80
_MATRIX_INTEGER_DIGITS = len(str(MAX_CANONICAL_JSON_INTEGER))
_TEXT_CHARS = 200
_DESCRIPTION_CHARS = 300
# How many of its newest log lines a snapshot shows: a client that adds a delta's lines keeps as many.
LOG_LINES = 20
MESSAGE_LINES = 50
_COUNTED = ("queued", "running", "waiting", "completed", "failed")
_USAGE = ("input_tokens", "output_tokens", "tool_calls", "cost_usd")
# A call that was cancelled or may have run is counted with the failed ones wherever calls are counted by status.
_AS_FAILED = frozenset({WorkflowNodeState.FAILED, WorkflowNodeState.CANCELLED, WorkflowNodeState.INDETERMINATE})
AGENT_KINDS = frozenset({"agent", "turn"})
FAN_OUT_OPS = frozenset({"foreach", "parallel"})
_PREVIEW_KINDS = frozenset({"agent", "turn", "tool"})
_GROUP_LABEL_DELIMITER = re.compile(r" *(?:[\u2013\u2014/·|-] *|: +)| +")
_SHELL_SETUP = frozenset({"set", "export", "cd", "mkdir", "mktemp", "echo", "base64", "cat"})
_SHELL_CONTROL = re.compile(r"if|then|elif|else|fi|for|while|until|case|esac|do|done|function|select|coproc")
_SHELL_SEPARATOR = frozenset({"&&", "||", ";", "|"})
# Keep quotes on tokens: a literal ';' or 'command' must never turn into syntax or an executable label.
_SHELL_TOKEN = re.compile(
    r"[ \t]+|#[^\n]*|&&|\|\||[;|]|[0-9]*>>?(?![>|&;])|"
    r"""(?:[^\s"'`$\\;&|<>(){}\[\]]+|\$(?!["'])|'[^']*'|"(?:[^"`\\$]|\$(?!\(|\{|\[))*")+""",
)
_SHELL_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*=")
_MKTEMP_PREAMBLE = re.compile(
    r"""^[ \t]*[A-Za-z_][A-Za-z_0-9]*=("?)\$\(mktemp(?: +-[A-Za-z]+)*\)\1[ \t]*(?:;|&&|$)""",
)
_EXECUTABLE = re.compile(r"(?:[A-Za-z0-9_./+-]*/)?([A-Za-z0-9_][A-Za-z0-9_.+-]*)")
_DURATION = re.compile(r"[0-9]+(?:\.[0-9]+)?[smhd]?")

type _Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Graph:
    """Every row of a run's current view, before any is left out to fit a frame."""

    phases: list[str]
    groups: list[_Row]
    nodes: list[_Row]
    edges: list[_Row]
    log: list[str]
    messages: list[_Row] = field(default_factory=list)
    omitted_messages: int = 0


def _shell_basename(words: Sequence[str], *, assignments: bool = True) -> str | None:
    """Find the executable after simple wrappers; None means setup, an empty string means uncertain."""
    tokens = iter(words)
    for word in tokens:
        if assignments and _SHELL_ASSIGNMENT.match(word):
            continue
        if word.startswith("-"):
            return ""  # An unhandled wrapper option can contain a path, not an executable.
        match = _EXECUTABLE.fullmatch(word)
        if match is None or _SHELL_CONTROL.fullmatch(exe := match[1]):
            return ""
        if exe == "timeout":
            if not _DURATION.fullmatch(next(tokens, "")):
                return ""
        elif exe != "env":
            return None if exe in _SHELL_SETUP else exe
        assignments = exe == "env"
    return None


def _shell_segments(line: str) -> list[list[str]] | None:
    """Tokenize a simple line; reject constructs like heredocs and arbitrary substitution."""
    segments: list[list[str]] = [[]]
    pos = 0
    for match in _SHELL_TOKEN.finditer(line):
        if match.start() != pos:
            return None
        pos, token = match.end(), match[0]
        if token in _SHELL_SEPARATOR:
            if not segments[-1]:
                return None
            segments.append([])
        elif not token.isspace() and not token.startswith("#"):
            segments[-1].append(token)
    return segments if pos == len(line) else None


def _shell_executable(arguments: object) -> str | None:
    """Describe only an executable in a simple shell command; never inspect a nested script or literal."""
    command = arguments.get("args") if isinstance(arguments, dict) else None
    if isinstance(command, list) and all(isinstance(word, str) for word in command):
        return _shell_basename(command, assignments=False) or None
    if isinstance(command, str):
        for line in command.split("\n"):
            if (segments := _shell_segments(_MKTEMP_PREAMBLE.sub("", line))) is None:
                break
            for words in segments:
                if (basename := _shell_basename(words)) is not None:
                    return basename or None
    return None


def is_shell_command(kind: str, request: Mapping[str, Any]) -> bool:
    """Return whether the request calls the shell command tool."""
    return kind == "tool" and (request.get("toolkit"), request.get("function")) == ("shell", "run_shell_command")


def node_label(kind: str, args: Mapping[str, object], name: object = None) -> str:
    """Return what a call is shown as: its name, else the first line of its prompt or question.

    A call with neither is named by its function, operation, or shell executable. Its label goes into the call's job,
    the room and the run's view, so it is redacted and cut to 80 characters.
    """
    name = name.strip() if isinstance(name, str) else name
    text: object
    if not name and is_shell_command(kind, args):
        exe = _shell_executable(args.get("arguments"))
        text = f"Shell · {exe}" if exe else "Shell"
    else:
        text = name or args.get("prompt") or (args.get("message") if kind == "turn" else None) or args.get("question")
    if not text:
        if kind == "tool":
            toolkit, function = args.get("toolkit"), args.get("function")
            text = f"{toolkit}.{function}" if toolkit else function
        elif kind == "send" and args.get("to"):
            text = f"send -> {args.get('to')}"
        elif kind == "state" and args.get("op"):
            text = f"state.{args.get('op')}({args.get('key')})" if args.get("key") else f"state.{args.get('op')}"
        else:
            text = args.get("op") or args.get("type") or kind
    return redact_sensitive_text(str(text).strip().partition("\n")[0], max_length=_NAME_CHARS)


def redacted_title(title: str | None) -> str | None:
    """Return a room-safe workflow title or node name, redacted and capped at 80 characters."""
    return redact_sensitive_text(title, max_length=_NAME_CHARS) if title else None


def _redacted_text(value: str | None, *, max_length: int) -> str | None:
    """Return room-safe, single-line workflow text."""
    if not value or not value.strip():
        return None
    # Shell credentials and other patterns need their original line boundaries.
    redacted = redact_sensitive_text(value)
    single_line = " ".join(redacted.split())
    return redact_sensitive_text(single_line, max_length=max_length) if single_line else None


def projected_cost_usd(turn_costs: Sequence[float], open_agents: int, spent: float) -> float:
    """Return what a run will have cost if each agent still to end costs what a finished turn cost on average.

    The average is over every finished turn, failed ones and schema corrections included.
    """
    return spent + (sum(turn_costs) / len(turn_costs) * open_agents if turn_costs else 0.0)


def _epoch(timestamp: str | None) -> int | None:
    return None if timestamp is None else int(datetime.fromisoformat(timestamp).timestamp())


def _bucket(state: WorkflowNodeState) -> str:
    return "failed" if state in _AS_FAILED else state.value


def _display_state(node: WorkflowNode) -> WorkflowNodeState:
    # Chat has no timer wait label: a waiting row with an unknown reason looks like a request for a person.
    if node.state is WorkflowNodeState.WAITING and node.waiting_on == "timer":
        return WorkflowNodeState.RUNNING
    return node.state


def graph_meta(
    run: WorkflowRun,
    nodes: Iterable[WorkflowNode],
    usage: Mapping[str, object],
    *,
    large: bool,
    show_status: bool = True,
) -> dict[str, object]:
    """Return what every frame says about its run; the counts are of every current call, shown or not."""
    calls = [node for node in nodes if not node.stale and node.kind != "group"]
    counts = dict.fromkeys((*_COUNTED, "indeterminate", "cached"), 0)
    for node in calls:
        state = _display_state(node)
        counts["indeterminate" if state is WorkflowNodeState.INDETERMINATE else _bucket(state)] += 1
        counts["cached"] += node.cached and node.state is WorkflowNodeState.COMPLETED
    meta: dict[str, object] = {
        "agent": run.agent_name,
        "thread_id": run.thread_root_event_id,
        "title": redacted_title(run.title),
        "status": display_run_status(run, calls),
        "attempt": run.attempt,
        "started_at": _epoch(run.created_at),
        "ended_at": _epoch(run.finished_at) if run.state in TERMINAL_RUN_STATES else None,
        "max_concurrent": run.max_concurrent,
        "max_cost_usd": run.max_cost_usd,
        "large": large,
        "counts": counts,
        "usage": {name: usage[name] for name in (*_USAGE, "attempt_cost_usd", "projected_cost_usd", "cost_unknown")},
    }
    if (description := _redacted_text(run.description, max_length=_DESCRIPTION_CHARS)) is not None:
        meta["description"] = description
    if (
        show_status
        and run.state not in TERMINAL_RUN_STATES
        and (status_text := _redacted_text(run.status_text, max_length=_TEXT_CHARS)) is not None
    ):
        meta["status_text"] = status_text
    return meta


def _natural_number(value: object) -> int | None:
    """Read a nonnegative integer link or lane suffix without admitting invalid Matrix numbers."""
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= _MATRIX_INTEGER_DIGITS:
        number = int(value)
        if number <= MAX_CANONICAL_JSON_INTEGER:
            return number
    return None


def _fallback_branch(lane: str, group: WorkflowNode | None) -> int | None:
    if group is None or not isinstance(op := group.request.get("op"), str) or op not in FAN_OUT_OPS:
        return 0
    if op != "parallel" and group.members is not None:
        return None
    _, separator, suffix = lane.rpartition(":p")
    return _natural_number(suffix) if separator else None


def _compact(row: _Row) -> _Row:
    return {key: value for key, value in row.items() if value is not None}


def _child_names_by_group(nodes: Iterable[WorkflowNode]) -> dict[str, list[str]]:
    by_group: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        if node.kind != "group" and (parent := parent_group(node.lane)) is not None:
            by_group[parent].append((node.name or "").strip())
    return by_group


def _shared_name_prefix(names: Sequence[str]) -> str | None:
    if len(names) < 2 or not all(names):
        return None
    # Splitting first could remove context that identifies a credential, such as the @ in a URL.
    safe_names = [redact_sensitive_text(name) for name in names]
    if REDACTION_FAILED in safe_names or not (shared := commonprefix(safe_names)):
        return None
    # The same split must leave a delimiter and a nonempty suffix in every child name.
    boundaries = (
        {m.start() for m in _GROUP_LABEL_DELIMITER.finditer(name) if m.start() <= len(shared) and m.end() < len(name)}
        for name in safe_names
    )
    common = next(boundaries)
    for child_boundaries in boundaries:
        common.intersection_update(child_boundaries)
        if not common:
            return None
    return shared[: max(common)] or None


def _group_label(node: WorkflowNode, kind: str, names: Sequence[str]) -> str | None:
    label = node.label.strip()
    if not label or label in (kind, "group"):
        label = _shared_name_prefix(names) if kind in FAN_OUT_OPS else None
    return redacted_title(label)


def graph_rows(
    nodes: Iterable[WorkflowNode],
    usage_by_node: Mapping[str, Mapping[str, object]],
    edges: Iterable[tuple[str, str, int]],
    log: Sequence[str],
    *,
    inside: Mapping[str, Mapping[str, int]] | None = None,
    messages: Sequence[_Row] = (),
    omitted_messages: int = 0,
    previews: Mapping[str, str] | None = None,
) -> Graph:
    """Return the rows of the current view of a run: its phases, groups, calls, message edges and newest log lines.

    A group counts every call in it, at any depth. *inside* gives, by the key of the group of a run inside this
    one, how many calls of that run are in each state. A call's error is cut to 200 characters.
    """
    current = [node for node in nodes if not node.stale]
    ids: dict[str | None, str] = {node.key: node.public_id for node in current}
    phases = list(dict.fromkeys(node.phase for node in current if node.phase))
    phase_index: dict[str | None, int] = {phase: i for i, phase in enumerate(phases)}
    group_nodes = {node.key: node for node in current if node.kind == "group"}
    member_index = {key: {lane: i for i, lane in enumerate(node.members or ())} for key, node in group_nodes.items()}
    child_names = _child_names_by_group(current)

    def _sibling_order(lane: str, idx: int, parent: str | None) -> list[int] | None:
        key = parent or ""
        if (branch := member_index.get(key, {}).get(lane)) is None:
            branch = _fallback_branch(lane, group_nodes.get(key))
        return [branch, idx] if branch is not None else None

    groups: dict[str, _Row] = {}
    for node in group_nodes.values():
        kind = str(node.request.get("op") or "group")
        # A nested run displays under its caller, but lane order still comes from its enclosing group.
        lane = node.lane.partition("@")[0] if kind == "workflow" else node.lane
        parent = parent_group(lane)
        groups[node.key] = _compact(
            {
                "id": ids[node.key],
                "kind": kind,
                "order": _sibling_order(lane, node.idx, parent),
                "total": 0,
                "done": 0,
                "failed": 0,
                "phase": phase_index.get(node.phase),
                "parent": ids.get(node.lane if kind == "workflow" else parent),
                "label": _group_label(node, kind, child_names.get(node.key, ())),
                "branches": len(node.members) if node.members else None,
            },
        )

    def count(key: str | None, state: str, number: int = 1) -> None:
        while key is not None and (group := groups.get(key)) is not None:
            group["total"] += number
            group["done"] += number * (state == "completed")
            group["failed"] += number * (state == "failed")
            key = parent_group(group_nodes[key].lane)

    session_turns = Counter(node.session_key for node in current if node.kind == "turn" and node.session_key)
    rows: list[_Row] = []
    for node in current:
        if node.kind == "group":
            for state, number in (inside or {}).get(node.key, {}).items():
                count(node.key, _bucket(WorkflowNodeState(state)), number)
            continue
        state = _display_state(node)
        parent = parent_group(node.lane)
        count(parent, _bucket(state))
        used, links = usage_by_node.get(node.key, {}), node.links
        usage = {name: used.get(name) or 0 for name in _USAGE}
        wait_ms = _natural_number(links.get("worker_wait_ms")) or 0
        turns = (
            session_turns[node.key]
            if node.kind == "session"
            else (int(links.get("turn", "1")) if node.kind in AGENT_KINDS else 0)
        )
        message = None if node.error is None else str(node.error.get("message") or node.error.get("kind") or "")
        row: _Row = {
            "id": ids[node.key],
            "kind": node.kind,
            "label": node.label,
            "name": redacted_title(node.name),
            "phase": phase_index.get(node.phase),
            "group": ids[parent] if parent in groups else None,
            "status": state.value,
            "order": _sibling_order(node.lane, node.idx, parent),
            "waiting_on": node.waiting_on,
            "agent": links.get("agent"),
            "model": links.get("model"),
            "run": links.get("delegation_id"),
            "job": links.get("job_id"),
            "session": ids.get(node.session_key) if node.session_key else None,
            "turns": turns if node.kind == "session" or turns > 0 else None,
            "started_at": _epoch(node.started_at),
            "ended_at": _epoch(node.ended_at),
            "cached": node.cached or None,
            "error": None if message is None else redact_sensitive_text(message, max_length=_TEXT_CHARS),
            "usage": usage if node.kind in AGENT_KINDS or node.kind == "session" or any(usage.values()) else None,
            "sandbox": (links.get("sandbox") == "true") or None,
            "worker_wait_ms": wait_ms if wait_ms >= 1000 else None,
        }
        if (
            previews
            and node.state is WorkflowNodeState.COMPLETED
            and node.kind in _PREVIEW_KINDS
            and (raw := previews.get(node.key))
            and (trimmed := raw.strip())
        ):
            row["preview"] = redact_sensitive_text(trimmed, max_length=_TEXT_CHARS)
        rows.append(_compact(row))
    return Graph(
        phases=[phase[:_NAME_CHARS] for phase in phases],
        groups=list(groups.values()),
        nodes=rows,
        edges=[
            {"from": sender, "to": receiver, "kind": "message", "count": number} for sender, receiver, number in edges
        ],
        log=[line[:_TEXT_CHARS] for line in log[-LOG_LINES:]],
        messages=list(messages[-MESSAGE_LINES:]),
        omitted_messages=omitted_messages + max(0, len(messages) - MESSAGE_LINES),
    )


def _order(row: _Row) -> tuple[int, int]:
    """Put human waits first, then failed, active (including timers), queued, completed newest first."""
    status, number = row["status"], int(row["id"][1:])
    if status == "waiting" and row.get("waiting_on") != "peer":
        return 0, number
    if status in ("failed", "cancelled", "indeterminate"):
        return 1, number
    if status == "queued":
        return 3, number
    return (4, -(row.get("ended_at") or 0)) if status == "completed" else (2, number)


def fit_snapshot(graph: Graph, *, fits: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    """Return the largest snapshot of *graph* that *fits*, with a count of everything it leaves out.

    Calls are added in the order a person can act on them, then edges (busiest first), then messages (newest kept).
    When the groups alone do not fit, the innermost ones are left out and no call is shown; the group around them
    still counts their calls. When that does not fit either, the log, then the groups, then the phase names are left
    out. What remains then, the counts, has a fixed size, so a frame can always be sent.
    """
    calls = sorted(graph.nodes, key=_order)
    # Index the sorted positions once; each probe only needs the count after its visible prefix.
    positions_by_bucket: dict[str, list[int]] = defaultdict(list)
    for position, row in enumerate(calls):
        positions_by_bucket[_bucket(WorkflowNodeState(row["status"]))].append(position)
    edges = sorted(graph.edges, key=lambda edge: -edge["count"])
    extra_omitted_messages = max(0, len(graph.messages) - MESSAGE_LINES)
    messages = list(graph.messages[-MESSAGE_LINES:])
    depths: dict[str, int] = {}
    for group in graph.groups:
        # A group comes after the group around it, and the call a nested run is under is in no group that counts here.
        depths[group["id"]] = depths.get(group.get("parent") or "", -1) + 1
    deepest = max(depths.values(), default=0)

    def built(shown: int, depth: int, *, log: bool = True, phases: bool = True) -> dict[str, Any]:
        groups = [group for group in graph.groups if depths[group["id"]] <= depth]
        shown_edges = min(len(edges), max(0, shown - len(calls)))
        shown_messages = min(len(messages), max(0, shown - len(calls) - len(edges)))
        omitted = dict.fromkeys(_COUNTED, 0)
        for bucket, positions in positions_by_bucket.items():
            omitted[bucket] = len(positions) - bisect_left(positions, shown)
        omitted |= {
            "edges": len(edges) - shown_edges,
            "messages": graph.omitted_messages + extra_omitted_messages + (len(messages) - shown_messages),
            "groups": len(graph.groups) - len(groups),
            "phases": 0 if phases else len(graph.phases),
            "log": 0 if log else len(graph.log),
        }
        return {
            "phases": graph.phases if phases else [],
            "groups": groups,
            # Calls are shown only with every group: each names its own.
            "nodes": calls[:shown],
            "edges": edges[:shown_edges],
            "messages": messages[-shown_messages:] if shown_messages else [],
            "omitted": omitted,
            "log": graph.log if log else [],
        }

    if not fits(built(0, deepest)):
        if deepest and fits(built(0, 0)):
            depth = bisect_left(range(1, deepest + 1), True, key=lambda d: not fits(built(0, d)))
            return built(0, depth)
        reduced = (built(0, 0, log=False), built(0, -1, log=False))
        return next((form for form in reduced if fits(form)), built(0, -1, log=False, phases=False))
    total = len(calls) + len(edges) + len(messages)
    shown = bisect_left(range(1, total + 1), True, key=lambda n: not fits(built(n, deepest)))
    return built(shown, deepest)


def _append_suffix[T](was: Sequence[T], now: Sequence[T], window: int) -> list[T] | str | None:
    """Return items appended since *was*, None if unchanged, or `REPLACE` when an existing item went or changed."""
    kept = next(size for size in range(min(len(was), len(now)), -1, -1) if was[len(was) - size :] == now[:size])
    if kept < len(was) and not (len(now) == window and kept > 0):
        return REPLACE
    return list(now[kept:]) or None


def graph_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any] | str | None:
    """Return what changed from one snapshot to the next: changed rows, new log lines, and new messages.

    None when nothing did. `REPLACE` when a row went, or the phases or the counts of what was left out changed: the
    frame that follows is a snapshot then. A client adds `log_append` / `messages_append` and keeps the newest
    `LOG_LINES` / `MESSAGE_LINES` entries.
    """
    if before["phases"] != after["phases"] or before["omitted"] != after["omitted"]:
        return REPLACE
    delta: dict[str, Any] = {}
    for rows, identity in (("groups", ("id",)), ("nodes", ("id",)), ("edges", ("from", "to"))):
        old = {tuple(row[name] for name in identity): row for row in before[rows]}
        new = {tuple(row[name] for name in identity): row for row in after[rows]}
        if old.keys() - new.keys():
            return REPLACE
        if changed := [row for key, row in new.items() if old.get(key) != row]:
            delta[rows] = changed
    for key, append_key, window in (
        ("log", "log_append", LOG_LINES),
        ("messages", "messages_append", MESSAGE_LINES),
    ):
        appended = _append_suffix(before[key], after[key], window)
        if appended is REPLACE:
            return REPLACE
        if appended is not None:
            delta[append_key] = appended
    return delta or None

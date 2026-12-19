"""Exactly-once peer messages and shared state for workflow runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom.redaction import redact_sensitive_text
from mindroom.workflow_runs.models import LIVE_NODE_STATES, WorkflowNode, WorkflowNodeState
from mindroom.workflow_runs.postgres_backend import PostgresConnection
from mindroom.workflow_runs.store import (
    WorkflowRunStore,
    WorkflowRunStoreError,
    is_sandboxed_workflow_request,
    redact_json_text,
    require_live_control,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Sequence

    from mindroom.workflow_runs.store import WorkflowConnection, WorkflowRow

__all__ = [
    "MAX_PEER_BYTES",
    "NodeRef",
    "PeerTooLargeError",
    "PeerUnreachableError",
    "ack_unread",
    "all_messages",
    "all_state",
    "finish_inbox",
    "get_state",
    "is_sandboxed_workflow_request",
    "list_peers",
    "message_edges",
    "peek_unread",
    "peer_op_id",
    "prepare_script_peer",
    "read_call",
    "send",
    "session_turn_message",
    "set_state",
    "steer",
    "valid_wait_seconds",
    "visible_messages",
    "visible_messages_with_omitted",
]

MAX_PEER_BYTES = 1024 * 1024
_NAME_CHARS = 80
_TEXT_CHARS = 200
_PREVIEW_READ_CHARS = _TEXT_CHARS + 512
_MAX_FULL_PREVIEW_BYTES = 64 * 1024
_TRAILING_TOKEN_RE = re.compile(r"\S+\Z")

_LIVE = frozenset(state.value for state in LIVE_NODE_STATES)
_UNREACHABLE = "'{name}' has finished and will not read this. Use spawn() to keep an agent you want to talk to."
_TOO_LARGE = "Too large ({size:,} bytes, limit 1 MiB). Write it to a workspace file and send the path."
_SKIP = object()


class PeerUnreachableError(WorkflowRunStoreError):
    """Raised when all matches for a peer name are sandboxed or finished."""


class PeerTooLargeError(WorkflowRunStoreError):
    """Raised when a peer message or shared-state value exceeds the 1 MiB limit."""


@dataclass(frozen=True, slots=True)
class NodeRef:
    """Identity of a workflow sender or reader (script, agent node, or session turn)."""

    key: str
    generation: int
    name: str
    session_key: str | None = None


_OWNER_SENDER = NodeRef("!owner", 1, "owner")
_SCRIPT_READER = NodeRef("script", 1, "script")


def peer_op_id(node_key: str, gen: int, model_run_id: str, call_id: str, op: str, args: object) -> str:
    """Return the deterministic op_id for one agent peer tool call (idempotent across retries)."""
    parts = [node_key, gen, model_run_id, call_id, op, args]
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _check_size(raw: bytes) -> None:
    if len(raw) > MAX_PEER_BYTES:
        raise PeerTooLargeError(_TOO_LARGE.format(size=len(raw)))


def _saved_reply(conn: WorkflowConnection, run_id: str, op_id: str) -> object:
    q = "SELECT result_json FROM workflow_peer_calls WHERE run_id = ? AND op_id = ?"
    row = conn.execute(q, (run_id, op_id)).fetchone()
    return _SKIP if row is None else json.loads(row["result_json"])


def _once(
    store: WorkflowRunStore,
    run_id: str,
    op_id: str,
    effect: Callable[[WorkflowConnection], object],
    changed: str | None = None,
) -> object:
    def record(conn: WorkflowConnection) -> object:
        if (saved := _saved_reply(conn, run_id, op_id)) is not _SKIP:
            return saved
        if (result := effect(conn)) is not _SKIP:
            conn.execute(
                "INSERT INTO workflow_peer_calls VALUES (?, ?, ?)",
                (run_id, op_id, json.dumps(result, separators=(",", ":"))),
            )
        return result

    return store.write(record, run_id=run_id, changed=changed)


def _unread_query(
    conn: WorkflowConnection,
    run_id: str,
    reader: NodeRef,
    names: Collection[str],
) -> tuple[str, tuple[object, ...]]:
    pg = isinstance(conn, PostgresConnection)
    in_names = "= ANY(?::text[])" if pg else "IN (SELECT value FROM json_each(?))"
    frozen_keys = (
        "SELECT json_array_elements_text(recipient_keys_json::json)"
        if pg
        else "SELECT value FROM json_each(recipient_keys_json)"
    )
    q = (
        "SELECT seq, sender_key, sender_name, text, created_at FROM workflow_messages m "  # noqa: S608 - fixed dialect fragments
        "WHERE run_id = ? AND withdrawn = 0 AND seq > COALESCE(("
        "  SELECT seq FROM workflow_cursors WHERE run_id = ? AND reader_key = ? AND reader_generation = ?"
        f"), 0) AND recipient_name {in_names} "
        "AND (? = 1 OR sender_key != ?) AND sender_key != ? AND sender_key != ? "
        "AND NOT EXISTS (SELECT 1 FROM workflow_nodes n WHERE n.run_id = m.run_id "
        "  AND n.session_key = ? AND n.key = m.sender_key) "
        "AND (recipient_name != '*' OR recipient_keys_json IS NULL "
        f"  OR ? IN ({frozen_keys})) "
        "ORDER BY seq"
    )
    reader_key = reader.session_key or reader.key
    return q, (
        run_id,
        run_id,
        reader.key,
        reader.generation,
        list(names) if pg else json.dumps(list(names)),
        int(reader == _SCRIPT_READER),
        _OWNER_SENDER.key,
        reader.key,
        reader.key if reader.session_key is None else reader.session_key,
        reader.session_key,
        reader_key,
    )


@contextmanager
def peek_unread(
    store: WorkflowRunStore,
    run_id: str,
    reader: NodeRef,
    names: Collection[str],
) -> Iterator[Iterator[tuple[int, dict[str, str]]]]:
    """Stream the inbox in sequence order without moving its cursor, stopping when the caller has enough."""
    with store.read_connection() as conn:
        sql, params = _unread_query(conn, run_id, reader, names)
        query = conn.stream(sql, params) if isinstance(conn, PostgresConnection) else closing(conn.execute(sql, params))
        with query as rows:
            yield ((int(row["seq"]), _message_payload(row)) for row in rows)


def _all_state_rows(conn: WorkflowConnection, run_id: str) -> dict[str, object]:
    q = "SELECT key, value_json FROM workflow_state WHERE run_id = ? ORDER BY key ASC"
    return {r["key"]: json.loads(r["value_json"]) for r in conn.execute(q, (run_id,)).fetchall()}


def steer(
    store: WorkflowRunStore,
    run_id: str,
    *,
    op_id: str,
    text: str,
    epoch: int | None,
    refusal: Callable[[], str | None] | None = None,
) -> dict[str, object]:
    """Deliver authenticated owner mail to the same inbox that receives script peers."""
    return send(
        store,
        run_id,
        op_id=op_id,
        sender=_OWNER_SENDER,
        to="script",
        text=text,
        owner_epoch=epoch,
        refusal=refusal,
    )


def send(
    store: WorkflowRunStore,
    run_id: str,
    *,
    op_id: str,
    sender: NodeRef,
    to: str,
    text: str,
    owner_epoch: int | None = None,
    refusal: Callable[[], str | None] | None = None,
) -> dict[str, object]:
    """Send one message in one transaction keyed by *op_id*; freeze `*` recipients at send time."""
    effect = partial(_send, run_id=run_id, sender=sender, to=to, text=text, owner_epoch=owner_epoch, refusal=refusal)
    return cast("dict[str, object]", _once(store, run_id, op_id, effect, changed=run_id))


def _send(
    conn: WorkflowConnection,
    *,
    run_id: str,
    sender: NodeRef,
    to: str,
    text: str,
    owner_epoch: int | None = None,
    refusal: Callable[[], str | None] | None = None,
) -> dict[str, object]:
    if not to:
        msg = "Recipient 'to' must be a non-empty peer name, '*', or 'script'."
        raise WorkflowRunStoreError(msg)
    raw_text = text.encode("utf-8")
    _check_size(raw_text)

    if sender == _OWNER_SENDER:
        require_live_control(conn, run_id, owner_epoch, refusal=refusal)
    pg = isinstance(conn, PostgresConnection)
    frozen, delivered = None, 1
    if to != "script":
        projection = "sandboxed" if pg else "request_json"
        peer_membership = "JOIN workflow_peer_names p USING (run_id, key)" if pg else ""
        q = (
            f"SELECT key, kind, name, state, session_key, {projection} FROM workflow_nodes n {peer_membership} "  # noqa: S608
            "WHERE run_id = ? AND stale = 0 "
            "AND attempt = (SELECT attempt FROM workflow_runs WHERE run_id = ?) "
            "AND kind IN ('agent', 'session')"
        )
        rows = conn.execute(q, (run_id, run_id)).fetchall()
        matching = rows if to == "*" else [r for r in rows if r["name"] == to]
        live = [
            r
            for r in matching
            if (r["state"] == WorkflowNodeState.COMPLETED if r["kind"] == "session" else r["state"] in _LIVE)
        ]
        deliverable = [
            r
            for r in live
            if not (r["sandboxed"] if pg else is_sandboxed_workflow_request(json.loads(r["request_json"])))
        ]
        if to != "*" and matching and not deliverable:
            msg = f"'{to}' is sandboxed and will not read this." if live else _UNREACHABLE.format(name=to)
            raise PeerUnreachableError(msg)
        recipients = [
            r["key"]
            for r in deliverable
            if r["key"] not in (sender.key, sender.session_key)
            and (sender.session_key is None or r["session_key"] != sender.session_key)
        ]
        delivered = len(recipients)
        if to == "*":
            frozen = json.dumps(recipients, separators=(",", ":"))
    seq_q = "SELECT COALESCE(MAX(seq), 0) + 1 AS seq FROM workflow_messages WHERE run_id = ?"
    next_row = conn.execute(seq_q, (run_id,)).fetchone()
    assert next_row is not None
    seq = int(next_row["seq"])
    ins = (
        "INSERT INTO workflow_messages "
        "(run_id, seq, sender_key, sender_generation, sender_name, recipient_name, recipient_keys_json, text, withdrawn, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)"
    )
    now = datetime.now(UTC).isoformat()
    conn.execute(
        ins,
        (run_id, seq, sender.key, sender.generation, sender.name, to, frozen, raw_text if pg else text, now),
    )
    return {"delivered": delivered, "held": to != "script" and delivered == 0}


def _message_payload(row: WorkflowRow) -> dict[str, str]:
    return {
        "from": row["sender_name"],
        "text": _message_text(row),
        "sent_at": row["created_at"],
        **({"origin": "owner"} if row["sender_key"] == _OWNER_SENDER.key else {}),
    }


def _message_text(row: WorkflowRow, *, truncated: bool = False) -> str:
    text = row["text"]
    if isinstance(text, bytes):
        if truncated:
            # The SQL prefix is at most four bytes per requested character. Match SQLite substr on text,
            # which counts characters, stops at NUL, and never hands off partial UTF-8 characters.
            return text.decode("utf-8", errors="ignore").partition("\0")[0][:_PREVIEW_READ_CHARS]
        return text.decode("utf-8")
    return text


def _ack_unread(conn: WorkflowConnection, run_id: str, reader: NodeRef, seqs: Sequence[int]) -> None:
    if not seqs:
        return
    if isinstance(conn, PostgresConnection):
        conn.execute(
            "WITH cursor_write AS ("
            "  INSERT INTO workflow_cursors AS c VALUES (?, ?, ?, ?) "
            "  ON CONFLICT (run_id, reader_key, reader_generation) DO UPDATE SET seq = GREATEST(c.seq, excluded.seq)"
            ") UPDATE workflow_messages SET was_read = 1 WHERE run_id = ? AND seq = ANY(?::bigint[])",
            (run_id, reader.key, reader.generation, seqs[-1], run_id, list(seqs)),
        )
        return
    q = (
        "INSERT INTO workflow_cursors VALUES (?, ?, ?, ?) "
        "ON CONFLICT(run_id, reader_key, reader_generation) DO UPDATE SET seq = MAX(seq, excluded.seq)"
    )
    conn.execute(q, (run_id, reader.key, reader.generation, seqs[-1]))
    conn.executemany(
        "UPDATE workflow_messages SET was_read = 1 WHERE run_id = ? AND seq = ?",
        ((run_id, s) for s in seqs),
    )


def ack_unread(store: WorkflowRunStore, run_id: str, reader: NodeRef, seqs: Sequence[int]) -> None:
    """Acknowledge the delivered prefix (ordered sequence IDs), without rewinding the reader's cursor."""
    if seqs:
        store.write(lambda conn: _ack_unread(conn, run_id, reader, seqs), run_id=run_id)


def read_call(
    store: WorkflowRunStore,
    run_id: str,
    *,
    op_id: str,
    reader: NodeRef,
    names: Collection[str],
    record_empty: bool = True,
    empty_note: str | None = None,
) -> dict[str, object] | None:
    """Read unread messages for *reader* in one transaction keyed by *op_id*, or None if empty and `not record_empty`."""
    saved = _once(
        store,
        run_id,
        op_id,
        lambda conn: _read_reply(conn, run_id, reader, names, record_empty=record_empty, empty_note=empty_note),
    )
    return None if saved is _SKIP else cast("dict[str, object]", saved)


def _read_reply(
    conn: WorkflowConnection,
    run_id: str,
    reader: NodeRef,
    names: Collection[str],
    *,
    record_empty: bool = True,
    empty_note: str | None = None,
) -> object:
    query, params = _unread_query(conn, run_id, reader, names)
    matched = conn.execute(query, params).fetchall()
    if not matched and not record_empty:
        return _SKIP
    _ack_unread(conn, run_id, reader, [int(row["seq"]) for row in matched])
    return {
        "messages": [_message_payload(row) for row in matched],
        **({"note": empty_note} if not matched and empty_note else {}),
    }


def get_state(store: WorkflowRunStore, run_id: str, *, op_id: str, key: str | None = None) -> dict[str, object]:
    """Read one key (`{found, value, version}`) or all keys (`{k: v}`) in a transaction keyed by *op_id*."""
    return cast("dict[str, object]", _once(store, run_id, op_id, partial(_get_state, run_id=run_id, key=key)))


def _get_state(conn: WorkflowConnection, *, run_id: str, key: str | None) -> dict[str, object]:
    if key is None:
        return _all_state_rows(conn, run_id)
    q = "SELECT version, value_json FROM workflow_state WHERE run_id = ? AND key = ?"
    row = conn.execute(q, (run_id, key)).fetchone()
    if row is None:
        return {"found": False, "value": None, "version": 0}
    return {"found": True, "value": json.loads(row["value_json"]), "version": row["version"]}


def set_state(
    store: WorkflowRunStore,
    run_id: str,
    *,
    op_id: str,
    key: str,
    value: object,
    expected_version: int | None = None,
) -> dict[str, object]:
    """Write one key if its version matches (0 for absent, None for unconditional), or return the conflict."""
    effect = partial(_set_state, run_id=run_id, key=key, value=value, expected_version=expected_version)
    return cast("dict[str, object]", _once(store, run_id, op_id, effect))


def _set_state(
    conn: WorkflowConnection,
    *,
    run_id: str,
    key: str,
    value: object,
    expected_version: int | None,
) -> dict[str, object]:
    if expected_version is not None and (
        isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 0
    ):
        msg = "expected_version must be a non-negative integer or None."
        raise WorkflowRunStoreError(msg)
    encoded = json.dumps(value, allow_nan=False, separators=(",", ":"))
    _check_size(encoded.encode("utf-8"))

    # The run lock serializes the comparison, write, and recording of the outcome.
    if expected_version is not None:
        # A child can be allowed to write without being allowed to read the value.
        q = "SELECT version FROM workflow_state WHERE run_id = ? AND key = ?"
        row = conn.execute(q, (run_id, key)).fetchone()
        version = 0 if row is None else row["version"]
        if expected_version != version:
            return {"key": key, "saved": False, "conflict": True, "version": version}
    q = (
        "INSERT INTO workflow_state (run_id, key, value_json) VALUES (?, ?, ?) ON CONFLICT(run_id, key) "
        "DO UPDATE SET value_json = excluded.value_json, version = workflow_state.version + 1 RETURNING version"
    )
    row = conn.execute(q, (run_id, key, encoded)).fetchone()
    assert row is not None
    return {"key": key, "saved": True, "version": row["version"]}


def valid_wait_seconds(value: object) -> float:
    """Return *value* as a finite non-negative float, or raise `WorkflowRunStoreError`."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(wait := float(value))
        or wait < 0
    ):
        msg = "wait_seconds must be a finite non-negative number."
        raise WorkflowRunStoreError(msg)
    return wait


def _script_effect(conn: WorkflowConnection, node: WorkflowNode) -> object:
    run_id, args = node.run_id, node.request
    if node.kind == "send":
        return _send(
            conn,
            run_id=run_id,
            sender=NodeRef(node.key, node.generation, "script"),
            to=str(args.get("to") or ""),
            text=str(args.get("text") or ""),
        )
    if node.kind == "inbox":
        raw = args.get("wait_seconds")
        wait = 0 if raw is None else valid_wait_seconds(raw)
        return _read_reply(conn, run_id, _SCRIPT_READER, ("script",), record_empty=wait <= 0)
    op, key = args.get("op"), str(args.get("key") or "")
    if op in ("get", "get_versioned"):
        return _get_state(conn, run_id=run_id, key=key)
    if op in ("set", "set_versioned"):
        version = cast("int | None", args.get("expected_version"))
        if op == "set_versioned" and version is None:
            msg = "expected_version is required for set_versioned."
            raise WorkflowRunStoreError(msg)
        return _set_state(conn, run_id=run_id, key=key, value=args.get("value"), expected_version=version)
    msg = f"Unknown state operation '{op}'."
    raise WorkflowRunStoreError(msg)


def prepare_script_peer(conn: WorkflowConnection, node: WorkflowNode) -> WorkflowNode:
    """Apply a script peer call inside its node insert, or leave an empty inbox waiting."""
    # LEGACY_COMPAT: Older script peer calls could commit receipts before claiming a node.
    # Last legacy release: v2026.12.552; the node now records the effect in the same transaction.
    # Handling: Preserve deduplication on ordinary replay without manufacturing exact request evidence.
    # Coverage: tests/test_workflow_peers.py::test_resume_after_migration_separates_versioned_calls_from_orphaned_receipts.
    op_id = f"{node.key}:{node.generation}"
    if node.kind == "state" and (
        node.request.get("op") in ("get_versioned", "set_versioned") or node.request.get("expected_version") is not None
    ):
        op_id = f"{op_id}:{node.digest}"
    if (prior := _saved_reply(conn, node.run_id, op_id)) is not _SKIP:
        return replace(node, result=prior, ended_at=node.started_at, wire_digest=None)
    try:
        value = _script_effect(conn, node)
    except WorkflowRunStoreError as exc:
        return replace(
            node,
            state=WorkflowNodeState.FAILED,
            error={"kind": "failed", "message": str(exc)},
            ended_at=node.started_at,
        )
    if value is _SKIP:
        return replace(node, state=WorkflowNodeState.WAITING, waiting_on="peer")
    return replace(node, result=value, ended_at=node.started_at)


def finish_inbox(
    store: WorkflowRunStore,
    node: WorkflowNode,
    epoch: int,
    *,
    recover: bool = False,
    empty_note: str | None = None,
) -> bool:
    """Settle a still-waiting generation with its mail, or recover only its committed legacy receipt."""

    def read(conn: WorkflowConnection) -> object | None:
        result = _saved_reply(conn, node.run_id, f"{node.key}:{node.generation}")
        if result is _SKIP and not recover:
            result = _read_reply(
                conn,
                node.run_id,
                _SCRIPT_READER,
                ("script",),
                record_empty=empty_note is not None,
                empty_note=empty_note,
            )
        return None if result is _SKIP else result

    return store.settle_node(
        node.run_id,
        node.key,
        node.generation,
        epoch,
        state=WorkflowNodeState.COMPLETED,
        waiting_result=read,
    )


def session_turn_message(
    conn: WorkflowConnection,
    node: WorkflowNode,
    *,
    session: WorkflowNode,
    prev_turn: WorkflowNode | None,
    prefix: str,
) -> WorkflowNode:
    """Seed and drain between-turn mail in the transaction that claims this session turn."""
    message = str(node.request["message"])
    run_id = node.run_id
    if not is_sandboxed_workflow_request(session.request):
        start = 0
        if prev_turn is not None:
            q = "SELECT seq FROM workflow_cursors WHERE run_id = ? AND reader_key = ? AND reader_generation = ?"
            row = conn.execute(q, (run_id, prev_turn.key, prev_turn.generation)).fetchone()
            start = 0 if row is None else int(row["seq"])
        # An older writer may have advanced this generation's cursor before claiming its node.
        conn.execute(
            "INSERT INTO workflow_cursors VALUES (?, ?, ?, ?) "
            "ON CONFLICT (run_id, reader_key, reader_generation) DO UPDATE SET seq = excluded.seq",
            (run_id, node.key, node.generation, start),
        )
        if prev_turn is not None:
            name = session.name or str(session.request.get("name") or "")
            reader = NodeRef(node.key, node.generation, name or f"n{session.seq}", session.key)
            names = (name, "*") if name else ("*",)
            reply = cast("dict[str, list[dict[str, str]]]", _read_reply(conn, run_id, reader, names))
            if msgs := reply["messages"]:
                lines = "\n".join(f"{m['from']}: {m['text']}" for m in msgs)
                message = f"Messages received since your last turn:\n{lines}\n\n{message}"
    return replace(node, request=node.request | {"prompt": prefix + message, "effective_message": message})


def list_peers(store: WorkflowRunStore, run_id: str) -> list[dict[str, object]]:
    """Return `name`, `status` and `label` of every current agent and session in *run_id*."""
    nodes = store.nodes(run_id, light=True)
    turns = {n.session_key: n for n in nodes if n.kind == "turn" and n.session_key}
    out: list[dict[str, object]] = []
    for n in nodes:
        if n.kind == "agent":
            out.append({"id": f"n{n.seq}", "name": n.name, "status": n.state.value, "label": n.label})
        elif n.kind == "session":
            status = n.state.value
            if n.state is WorkflowNodeState.COMPLETED:
                t = turns.get(n.key)
                status = t.state.value if t and t.state in LIVE_NODE_STATES else "idle"
            out.append({"id": f"n{n.seq}", "name": n.name, "status": status, "label": n.label, "session": True})
    return out


def _message_index(
    nodes: Iterable[WorkflowNode],
) -> tuple[dict[str, str], dict[str, int], dict[str, str], dict[str, list[str]]]:
    current = [n for n in nodes if not n.stale]
    ids = {n.key: f"n{n.seq}" for n in current}
    gens = {n.key: n.generation for n in current}
    sess_of = {n.key: n.session_key for n in current if n.session_key}
    by_name: dict[str, list[str]] = {}
    for n in current:
        if n.kind in ("agent", "session") and n.name:
            by_name.setdefault(n.name, []).append(ids[n.key])
    return ids, gens, sess_of, by_name


def _resolved_recipients(
    row: WorkflowRow,
    from_id: str,
    ids: dict[str, str],
    sess_of: dict[str, str],
    by_name: dict[str, list[str]],
) -> list[str]:
    self_ids = {from_id} | ({ids[s]} if (s := sess_of.get(row["sender_key"])) and s in ids else set())
    frozen = row["recipient_keys_json"]
    pool = (
        [ids[k] for k in json.loads(frozen) if k in ids]
        if frozen is not None
        else by_name.get(row["recipient_name"], ())
    )
    return [to_id for to_id in pool if to_id not in self_ids]


def message_edges(store: WorkflowRunStore, run_id: str, nodes: Iterable[WorkflowNode]) -> list[tuple[str, str, int]]:
    """Aggregate non-withdrawn current-generation messages into `(from_id, to_id, count)` graph edges."""
    ids, gens, sess_of, by_name = _message_index(nodes)
    q = (
        "SELECT sender_key, sender_generation, recipient_name, recipient_keys_json "
        "FROM workflow_messages WHERE run_id = ? AND withdrawn = 0"
    )
    with store.read_connection() as conn:
        rows = conn.execute(q, (run_id,)).fetchall()
    counts: Counter[tuple[str, str]] = Counter()
    for r in rows:
        sender_key = r["sender_key"]
        if (from_id := ids.get(sender_key)) is None or int(r["sender_generation"]) != gens[sender_key]:
            continue
        for to_id in _resolved_recipients(r, from_id, ids, sess_of, by_name):
            counts[(from_id, to_id)] += 1
    return [(s, r, c) for (s, r), c in sorted(counts.items())]


_VISIBLE_FROM = (
    "FROM workflow_messages m "
    "JOIN workflow_nodes n "
    "  ON n.run_id = m.run_id AND n.key = m.sender_key AND n.stale = 0 AND n.generation = m.sender_generation "
    "WHERE m.run_id = ? AND m.withdrawn = 0"
)


def visible_messages_with_omitted(
    store: WorkflowRunStore,
    run_id: str,
    nodes: Iterable[WorkflowNode],
    *,
    limit: int = 50,
) -> tuple[list[dict[str, Any]], int]:
    """Return `(messages, omitted)` for the newest *limit* redacted current-generation peer messages, oldest first."""
    count_q = f"SELECT COUNT(*) AS total {_VISIBLE_FROM}"
    if limit <= 0:
        with store.read_connection() as conn:
            row = conn.execute(count_q, (run_id,)).fetchone()
            assert row is not None
            return [], int(row["total"])
    ids, gens, sess_of, by_name = _message_index(nodes)
    q = (
        # Keep the window and sort narrow: fetch message bodies only after limiting to the newest IDs.
        f"WITH newest AS (SELECT m.run_id, m.seq, COUNT(*) OVER () AS total {_VISIBLE_FROM} "  # noqa: S608 - fixed visibility clause
        "ORDER BY m.seq DESC LIMIT ?) "
        "SELECT newest.total, "
        "m.seq, m.sender_key, m.sender_generation, m.sender_name, m.recipient_name, m.recipient_keys_json, "
        "CASE WHEN octet_length(m.text) <= ? THEN m.text ELSE substr(m.text, 1, ?) END AS text, "
        "octet_length(m.text) > ? AS truncated_text, m.created_at "
        "FROM newest JOIN workflow_messages m ON m.run_id = newest.run_id AND m.seq = newest.seq "
        "ORDER BY newest.seq DESC"
    )
    with store.read_connection() as conn:
        rows = conn.execute(
            q,
            (
                run_id,
                limit,
                _MAX_FULL_PREVIEW_BYTES,
                _PREVIEW_READ_CHARS * (4 if store.is_postgres else 1),
                _MAX_FULL_PREVIEW_BYTES,
            ),
        ).fetchall()
    omitted = int(rows[0]["total"]) - len(rows) if rows else 0
    out: list[dict[str, Any]] = []
    for r in reversed(rows):
        sender_key = r["sender_key"]
        if (from_id := ids.get(sender_key)) is None or int(r["sender_generation"]) != gens[sender_key]:
            continue
        raw_text = _message_text(r, truncated=bool(r["truncated_text"]))
        if r["truncated_text"]:
            raw_text = (
                "[truncated]" if raw_text.lstrip().startswith(("{", "[")) else _TRAILING_TOKEN_RE.sub("", raw_text)
            )
        targets = _resolved_recipients(r, from_id, ids, sess_of, by_name)
        out.append(
            {
                "seq": int(r["seq"]),
                "from": from_id,
                "from_name": redact_sensitive_text(r["sender_name"], max_length=_NAME_CHARS),
                "to": targets[0] if len(targets) == 1 else None,
                "to_name": redact_sensitive_text(r["recipient_name"], max_length=_NAME_CHARS),
                "text": redact_sensitive_text(redact_json_text(raw_text), max_length=_TEXT_CHARS),
                "sent_at": int(datetime.fromisoformat(r["created_at"]).timestamp()),
            },
        )
    return out, omitted


def visible_messages(
    store: WorkflowRunStore,
    run_id: str,
    nodes: Iterable[WorkflowNode],
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return the newest *limit* redacted peer message previews for current-generation senders, oldest first."""
    return visible_messages_with_omitted(store, run_id, nodes, limit=limit)[0]


def all_messages(store: WorkflowRunStore, run_id: str) -> list[dict[str, Any]]:
    """Return the full, uncapped message history of *run_id* (for owner-checked `workflow_read(action="get", ..., messages=True)`)."""
    q = "SELECT seq, sender_key, sender_name, recipient_name, text, withdrawn, created_at FROM workflow_messages WHERE run_id = ? ORDER BY seq ASC"
    with store.read_connection() as conn:
        rows = conn.execute(q, (run_id,)).fetchall()
    return [
        {
            "seq": int(r["seq"]),
            "from": r["sender_name"],
            "sender_key": r["sender_key"],
            "to": r["recipient_name"],
            "text": _message_text(r),
            "withdrawn": bool(r["withdrawn"]),
            "sent_at": r["created_at"],
        }
        for r in rows
    ]


def all_state(store: WorkflowRunStore, run_id: str) -> dict[str, object]:
    """Return all full, uncapped shared-state values of *run_id* (for owner-checked `workflow_read(action="get", ..., messages=True)`)."""
    with store.read_connection() as conn:
        return _all_state_rows(conn, run_id)

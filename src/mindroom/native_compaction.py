"""Non-destructive provider checkpoint selection shared by replay and history budgeting.

A checkpoint lives on the assistant message which produced it or which it consumed. Canonical messages
remain available for another model and for the portable text compactor.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.llm.messages import UNSET
from mindroom.llm.provider import NativeCompactionReplay
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord

logger = get_logger(__name__)


AFTER_CHECKPOINT_KEY = "mindroom_native_after_checkpoint"


def native_compaction_route(
    *,
    provider: str,
    model_id: str,
    endpoint: str,
    history_generation: str,
    protocol: str | None = None,
) -> str:
    """Return the replay route one model, endpoint, history generation, and protocol share."""
    parts = [provider, model_id, endpoint, history_generation]
    if protocol is not None:
        parts.append(protocol)
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def native_checkpoint_state(
    items: Sequence[dict[str, Any]],
    settings: NativeCompactionReplay | None,
    *,
    checkpoint_prefix: bool = False,
    on_demand: bool = False,
) -> dict[str, Any] | None:
    """Return the native-compaction metadata a completed response stores: its settings and latest checkpoint.

    Every completed response records its route, None when native compaction is off, because approval rebuilds and
    signed-thinking replay need it even when the provider did not compact on this request. A checkpoint in ``items``
    means the provider compacted on this request, which no other MindRoom log reports. ``checkpoint_prefix`` marks
    output whose own request replayed a checkpoint.
    """
    if settings is None:
        return None
    state: dict[str, Any] = {"route": settings.route, "threshold": settings.threshold}
    if settings.basis is not None:
        state["basis"] = settings.basis
    if on_demand:
        blocks = [item for item in items if item.get("type") == "compaction"]
        items = blocks if on_demand_checkpoint_item(blocks) is not None else []
    last = next((index for index in range(len(items) - 1, -1, -1) if _is_checkpoint(items[index])), None)
    state["checkpoint_prefix"] = checkpoint_prefix or last is not None
    if last is not None:
        state["items"] = list(items[last:])
        logger.info(
            "Native compaction checkpoint",
            threshold_tokens=settings.threshold,
            checkpoint_chars=len(json.dumps([items[last]], ensure_ascii=False)),
        )
    return state


def recorded_native_settings(message: Message) -> NativeCompactionReplay | None:
    """Read the effective native policy from one completed assistant response."""
    state = message.meta.native_compaction
    if message.role != "assistant" or not isinstance(state, dict):
        return None
    route, threshold = state.get("route"), state.get("threshold")
    if not isinstance(route, str) or not route or "threshold" not in state:
        return None
    if threshold is not None and (type(threshold) is not int or threshold <= 0):
        return None
    basis = state.get("basis")
    return NativeCompactionReplay(route=route, threshold=threshold, basis=basis if isinstance(basis, str) else None)


def native_replay_route_matches(message: Message, route: str | None) -> bool | None:
    """Compare effective prefix provenance; None means legacy history without it."""
    state = message.meta.native_compaction
    if state is UNSET:
        return None
    if state is None:
        return route is None
    if not isinstance(state, dict) or not isinstance(state.get("route"), str):
        return False
    # Missing provenance cannot prove that legacy thinking used canonical input.
    prefix_route = state["route"] if state.get("checkpoint_prefix", True) else None
    return prefix_route == route


def _is_checkpoint(item: dict[str, Any]) -> bool:
    if item.get("type") != "compaction":
        return False
    # Claude's explicit null summary is a no-op, even when other fields exist.
    if "content" in item:
        return isinstance(item["content"], str) and bool(item["content"].strip())
    return isinstance(ciphertext := item.get("encrypted_content"), str) and bool(ciphertext.strip())


def on_demand_checkpoint_item(items: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Accept exactly one compaction item: signed Claude text or opaque Responses state."""
    if len(items) != 1 or not _is_checkpoint(item := items[0]):
        return None
    if "content" in item and not (isinstance(signature := item.get("signature"), str) and signature.strip()):
        return None
    return item


def _after_state(message: Message) -> object:
    return (message.provider_data or {}).get(AFTER_CHECKPOINT_KEY)


def _checkpoint_items(message: Message, route: str | None, checkpoint: object) -> list[dict[str, Any]]:
    if (
        route is None
        or message.role != "assistant"
        or not isinstance(checkpoint, dict)
        or checkpoint.get("route") != route
    ):
        return []
    items = checkpoint.get("items")
    if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
        return []
    return items if _is_checkpoint(items[0]) else []


def after_checkpoint_items(message: Message, route: str | None) -> list[dict[str, Any]]:
    """Read the post-answer checkpoint on its own replay route."""
    state = _after_state(message)
    if not isinstance(state, dict) or not isinstance(basis := state.get("basis"), str) or not basis:
        return []
    items = _checkpoint_items(message, route, state)
    return items if on_demand_checkpoint_item(items) is not None else []


def checkpoint_items(message: Message, route: str | None) -> list[dict[str, Any]]:
    """Prefer the checkpoint that consumed this answer over the one that produced it."""
    return after_checkpoint_items(message, route) or _checkpoint_items(message, route, message.meta.native_compaction)


@dataclass(frozen=True, slots=True)
class NativeCheckpoint:
    """A provider-native compaction checkpoint produced on one assistant message."""

    message_id: str
    route: str
    summary: str | None
    encrypted: bool


def extract_native_checkpoint(message: Message) -> NativeCheckpoint | None:
    """Return the native checkpoint produced on ``message``, or None when ``message`` produced none."""
    state = message.meta.native_compaction
    if not isinstance(state, dict) or not isinstance(route := state.get("route"), str) or not route:
        return None
    items = _checkpoint_items(message, route, state)
    if not items:
        return None
    content = items[0].get("content")
    if isinstance(content, str):
        return NativeCheckpoint(message_id=message.id, route=route, summary=content, encrypted=False)
    return NativeCheckpoint(message_id=message.id, route=route, summary=None, encrypted=True)


def native_checkpoint_id(message: Message) -> str | None:
    """Return the message's id when the provider compacted on it, whatever its route, else None."""
    state = _after_state(message)
    if message.id and isinstance(state, dict) and after_checkpoint_items(message, state.get("route")):
        return f"{message.id}:after"
    checkpoint = extract_native_checkpoint(message)
    return checkpoint.message_id if checkpoint is not None else None


def replay_basis(summary: str | None, runs: Sequence[AnyRunRecord]) -> str:
    """Identify the history a request replays: the summary in force and the runs after it, in order."""
    return hashlib.sha256(json.dumps([summary, [run.run_id for run in runs]]).encode()).hexdigest()


def _checkpoint_states(message: Message, route: str | None = None) -> Iterator[tuple[bool, dict[str, Any]]]:
    for after, state in ((True, _after_state(message)), (False, message.meta.native_compaction)):
        if isinstance(state, dict):
            match_route = state.get("route") if route is None else route
            valid = (
                after_checkpoint_items(message, match_route)
                if after
                else _checkpoint_items(message, match_route, state)
            )
            if valid:
                yield after, state


def request_replay_basis(
    summary: str | None,
    runs: Sequence[AnyRunRecord],
    route: str,
    *,
    require_known_basis: bool = False,
) -> str:
    """Return the replay basis, or empty if a checkpoint cannot cover the requested history.

    Normal replay accepts a legacy checkpoint with a missing basis. A whole-scope compaction requires proof,
    including for older checkpoints on the route that the newest checkpoint could have built on.
    """
    for index in range(len(runs) - 1, -1, -1):
        for message in reversed(runs[index].messages):
            for after, checkpoint in _checkpoint_states(message, route):
                recorded = checkpoint.get("basis")
                if recorded != replay_basis(summary, runs[: index + after]) and (
                    require_known_basis or recorded is not None
                ):
                    return ""
                if not require_known_basis:
                    return replay_basis(summary, runs)
    return replay_basis(summary, runs)


def iter_readable_checkpoints(runs: Sequence[AnyRunRecord]) -> Iterator[tuple[int, int, bool, str, str]]:
    """Yield (run, position, after_answer, basis, summary) newest-first for readable checkpoints."""
    for index in range(len(runs) - 1, -1, -1):
        messages = runs[index].messages
        for position in range(len(messages) - 1, -1, -1):
            for after, checkpoint in _checkpoint_states(messages[position]):
                item = checkpoint["items"][0]
                if isinstance(basis := checkpoint.get("basis"), str) and isinstance(
                    content := item.get("content"),
                    str,
                ):
                    yield index, position, after, basis, content


def checkpoint_tail(messages: Sequence[Message], checkpoint: int) -> list[Message]:
    """Return what replaying the checkpoint on ``messages[checkpoint]`` keeps: it, its tail, and the system messages."""
    return [message for index, message in enumerate(messages) if index >= checkpoint or message.role == "system"]


@dataclass(frozen=True, slots=True)
class _NativeReplay:
    """What a request replays of its messages: the one projection its wire, its size, and its usage anchor read.

    ``messages`` are the latest checkpoint with its tail and the system messages, or every message when none stands.
    Those before ``encrypted_from`` go without provider-encrypted state. ``boundary`` indexes the request's message
    the replay starts over at, -1 for none: usage an answer up to it reported sized another replay.
    """

    messages: list[Message]
    encrypted_from: int = 0
    boundary: int = -1


def native_replay(
    messages: Sequence[Message],
    route: str | None,
    *,
    reset_scope: str | None = None,
    stripped: bool = False,
) -> _NativeReplay:
    """Project ``messages`` from the latest checkpoint on ``route`` or reset on ``reset_scope``, whichever is later.

    A checkpoint stands for what precedes it. A reset keeps every message and sends those before it without encrypted
    state, as a ``stripped`` request sends them all.
    """
    if stripped:
        return _NativeReplay(list(messages), encrypted_from=len(messages), boundary=len(messages))
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if checkpoint_items(message, route):
            return _NativeReplay(checkpoint_tail(messages, index), boundary=index)
        if (
            reset_scope is not None
            and message.role == "assistant"
            and message.meta.encrypted_replay_reset == reset_scope
        ):
            return _NativeReplay(list(messages), encrypted_from=index, boundary=index)
    return _NativeReplay(list(messages))


def native_replay_messages(messages: Sequence[Message], route: str | None) -> list[Message]:
    """Project the latest checkpoint plus tail, retaining current system messages."""
    return native_replay(messages, route).messages

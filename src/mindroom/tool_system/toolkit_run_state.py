"""The versioned, run-local checkpoint shared by native and CLI approval continuations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from mindroom.constants import TOOLKIT_RUN_STATE_KEY
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.toolkits import toolkit_has_local_calls

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

__all__ = [
    "ToolkitRunState",
    "checkpoint_metadata",
    "checkpoint_states",
    "restore_toolkit_states",
    "run_state_checkpoint",
    "snapshot_toolkit_states",
    "without_toolkit_state",
]


@dataclass(frozen=True, slots=True)
class ToolkitRunState:
    """A local toolkit's callbacks; a composite (key=None) contributes multiple snapshots."""

    key: str | None
    snapshot: Callable[[], Mapping[str, Any] | None]
    restore: Callable[[Mapping[str, Any] | None], None]


def run_state_checkpoint(
    toolkit: Toolkit,
    *,
    authored_name: str,
    registered_name: str | None,
) -> ToolkitRunState | None:
    """Attach checkpointing only to local toolkits that implement it."""
    cls = type(toolkit)
    if cls.snapshot_run_state is Toolkit.snapshot_run_state and cls.restore_run_state is Toolkit.restore_run_state:
        return None
    if not toolkit_has_local_calls(toolkit):
        return None
    key = quote(authored_name, safe="")
    if registered_name is not None and registered_name != authored_name:
        key += ":" + quote(registered_name, safe="")
    return ToolkitRunState(key, toolkit.snapshot_run_state, toolkit.restore_run_state)


def _json_states(states: Mapping[str, Any]) -> dict[str, Any]:
    if not all(isinstance(key, str) and isinstance(state, Mapping) for key, state in states.items()):
        msg = "Toolkit checkpoint snapshots must be JSON mappings"
        raise TypeError(msg)
    return json.loads(json.dumps({key: dict(state) for key, state in states.items()}, allow_nan=False))


def checkpoint_states(metadata: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Read v1 snapshots, distinguishing untouched toolkits from a missing or invalid envelope."""
    envelope = (metadata or {}).get(TOOLKIT_RUN_STATE_KEY)
    if not isinstance(envelope, dict) or type(envelope.get("version")) is not int or envelope["version"] != 1:
        return None
    states = envelope.get("toolkits")
    if not isinstance(states, dict):
        return None
    try:
        return _json_states(states)
    except (ValueError, TypeError, RecursionError):
        return None


def snapshot_toolkit_states(checkpoints: Iterable[ToolkitRunState]) -> dict[str, Any] | None:
    """Collect snapshots; an untouched stateful toolkit still requires an empty v1 envelope."""
    states = None
    for checkpoint in checkpoints:
        state = checkpoint.snapshot()
        if checkpoint.key is not None:
            if states is None:
                states = {}
            if state is not None:
                states[checkpoint.key] = state
        elif state is not None:
            states = {**(states or {}), **state}
    return states


def restore_toolkit_states(checkpoints: Iterable[ToolkitRunState], states: Mapping[str, Any] | None) -> None:
    """Restore a resumed run before connecting or executing any tools."""
    for checkpoint in checkpoints:
        if checkpoint.key is None or states is None:
            checkpoint.restore(states)
        elif checkpoint.key in states:
            checkpoint.restore(states[checkpoint.key])


def without_toolkit_state(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """Remove internal state without mutating metadata shared with a run context or changing an untouched row."""
    if metadata is not None and TOOLKIT_RUN_STATE_KEY in metadata:
        return {key: value for key, value in metadata.items() if key != TOOLKIT_RUN_STATE_KEY} or None
    return metadata


def checkpoint_metadata(metadata: dict[str, Any] | None, states: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Write a private, JSON-only snapshot, or leave runs with no stateful toolkits alone."""
    if states is None:
        return without_toolkit_state(metadata)
    return {**(metadata or {}), TOOLKIT_RUN_STATE_KEY: {"version": 1, "toolkits": _json_states(states)}}

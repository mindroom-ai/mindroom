"""Bounded conversation mode choices in primary-only storage for each agent state root."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, cast

from mindroom.constants import primary_records_dir
from mindroom.durable_write import load_cached_override_records, write_bounded_override_records
from mindroom.file_locks import advisory_file_lock

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

__all__ = ["AgentMode", "clear_agent_mode", "resolve_agent_mode", "resolve_agent_mode_override", "set_agent_mode"]

AgentMode = Literal["standard", "minimal"]
_MAX_TRACKED_CHOICES = 1000


def _key(agent_name: str, session_id: str) -> str:
    return json.dumps([agent_name, session_id], separators=(",", ":"))


def _valid(key: str, record: dict[object, object]) -> bool:
    return (
        all(isinstance(record.get(field), str) for field in ("agent", "session", "mode", "set_at"))
        and record["mode"] in {"standard", "minimal"}
        and key == _key(cast("str", record["agent"]), cast("str", record["session"]))
    )


def _path(runtime_paths: RuntimePaths, state_root: Path) -> Path:
    # Workers can write state roots, so the choices and their lock live where only the primary writes.
    return primary_records_dir(state_root, runtime_paths) / "agent_modes.json"


def resolve_agent_mode(runtime_paths: RuntimePaths, state_root: Path, agent_name: str, session_id: str) -> AgentMode:
    """Resolve only this agent/conversation, defaulting safely to standard."""
    return resolve_agent_mode_override(runtime_paths, state_root, agent_name, session_id) or "standard"


def resolve_agent_mode_override(
    runtime_paths: RuntimePaths,
    state_root: Path,
    agent_name: str,
    session_id: str,
) -> AgentMode | None:
    """Return the explicit conversation pin, including a pin to standard mode."""
    path = _path(runtime_paths, state_root)
    record = load_cached_override_records(path, _valid).get(_key(agent_name, session_id))
    return cast("AgentMode", record["mode"]) if record is not None else None


def set_agent_mode(
    runtime_paths: RuntimePaths,
    state_root: Path,
    agent_name: str,
    session_id: str,
    mode: AgentMode,
) -> None:
    """Atomically replace a choice without losing concurrent updates."""
    path = _path(runtime_paths, state_root)
    with advisory_file_lock(path.with_suffix(".lock")):
        records = load_cached_override_records(path, _valid)
        records[_key(agent_name, session_id)] = {
            "agent": agent_name,
            "session": session_id,
            "mode": mode,
            "set_at": datetime.now(UTC).isoformat(),
        }
        write_bounded_override_records(path, records, max_records=_MAX_TRACKED_CHOICES)


def clear_agent_mode(runtime_paths: RuntimePaths, state_root: Path, agent_name: str, session_id: str) -> bool:
    """Reset one choice, retaining every other agent and conversation."""
    path = _path(runtime_paths, state_root)
    with advisory_file_lock(path.with_suffix(".lock")):
        records = load_cached_override_records(path, _valid)
        if records.pop(_key(agent_name, session_id), None) is None:
            return False
        write_bounded_override_records(path, records, max_records=_MAX_TRACKED_CHOICES)
    return True

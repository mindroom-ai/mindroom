"""The versioned, run-local checkpoint shared by native and CLI approval continuations."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from stat import S_ISDIR, S_ISREG
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import tracking_dir
from mindroom.durable_write import fsync_directory_durable, write_json_file_durable
from mindroom.tool_system.authoring import implements_run_state
from mindroom.tool_system.toolkits import toolkit_has_local_calls

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.authoring import Toolkit

__all__ = [
    "InitialToolkitState",
    "RunToolkitCheckpoint",
    "ToolkitRunState",
    "adelete_toolkit_run_state",
    "aload_toolkit_run_state",
    "asave_toolkit_run_state",
    "run_state_checkpoint",
    "snapshot_toolkit_states",
]


@dataclass(frozen=True, slots=True)
class InitialToolkitState:
    """State carried within a reply: a missing envelope or a null entry must fail closed."""

    states: dict[str, Any] | None
    refused_keys: frozenset[str] = frozenset()

    @classmethod
    def capture(cls, checkpoints: tuple[ToolkitRunState, ...]) -> InitialToolkitState | None:
        """Carry the live state only when this build has stateful toolkits."""
        states = snapshot_toolkit_states(checkpoints)
        refused_keys = frozenset().union(*(checkpoint.refused_keys() for checkpoint in checkpoints))
        if states is None and not refused_keys:
            return None
        return cls(_json_states(states) if states is not None else None, refused_keys)

    def durable_states(self) -> dict[str, Any] | None:
        """Return durable per-toolkit snapshots, encoding refused keys as null."""
        if self.states is None:
            return None
        return {**self.states, **dict.fromkeys(self.refused_keys, None)}

    def restore(self, checkpoints: Iterable[ToolkitRunState]) -> None:
        """Restore a fresh build without sharing mutable state or losing an existing refusal."""
        checkpoints = tuple(checkpoints)
        _restore_toolkit_states(checkpoints, deepcopy(self.states))
        if self.states is not None and self.refused_keys:
            # Some toolkits encode an exact refusal reason in their snapshot; preserve it when they do.
            for checkpoint in checkpoints:
                if checkpoint.key in self.refused_keys and not checkpoint.refused_keys():
                    checkpoint.restore(None)

    def merge(self, other: InitialToolkitState) -> InitialToolkitState:
        """Take the latest snapshots without replacing an earlier refusal with healthy state."""
        if self.states is None or other.states is None:
            return InitialToolkitState(None)
        keep = self.refused_keys - other.refused_keys
        updates = {key: value for key, value in other.states.items() if key not in keep}
        return InitialToolkitState(self.states | updates, self.refused_keys | other.refused_keys)


def _no_refused_keys() -> frozenset[str]:
    return frozenset()


@dataclass(frozen=True, slots=True)
class ToolkitRunState:
    """A local toolkit's callbacks; a composite (key=None) contributes multiple snapshots."""

    key: str | None
    snapshot: Callable[[], Mapping[str, Any] | None]
    restore: Callable[[Mapping[str, Any] | None], None]
    refused_keys: Callable[[], frozenset[str]] = _no_refused_keys


@dataclass(frozen=True, slots=True)
class RunToolkitCheckpoint:
    """Bind the primary-only checkpoint to this run, independently of the persisted record's metadata."""

    runtime_paths: RuntimePaths | None
    session_id: str
    run_id: str
    agent_id: str | None
    toolkits: tuple[ToolkitRunState, ...]

    async def restore(self, *, resuming: bool) -> None:
        """Restore a paused run before connecting any toolkit."""
        if resuming and self.toolkits:
            states = await aload_toolkit_run_state(
                self.runtime_paths,
                session_id=self.session_id,
                run_id=self.run_id,
                agent_id=self.agent_id,
            )
            _restore_toolkit_states(self.toolkits, states)

    async def finish(self, *, paused: bool, resuming: bool) -> None:
        """Save state before publishing a pause, or discard it for a terminal run."""
        if paused and self.toolkits:
            captured = InitialToolkitState.capture(self.toolkits)
            await asave_toolkit_run_state(
                self.runtime_paths,
                session_id=self.session_id,
                run_id=self.run_id,
                agent_id=self.agent_id,
                states=None if captured is None else captured.durable_states(),
            )
        elif not paused and (self.toolkits or resuming):
            await self.discard()

    async def discard(self, preserve: Callable[[], bool] | None = None) -> None:
        """Remove terminal state unless a pending approval owns the checkpoint."""
        if self.runtime_paths is not None and not (preserve and preserve()):
            await adelete_toolkit_run_state(
                self.runtime_paths,
                session_id=self.session_id,
                run_id=self.run_id,
            )


def run_state_checkpoint(
    toolkit: Toolkit,
    *,
    registered_name: str,
) -> ToolkitRunState | None:
    """Attach checkpointing only to local toolkits that implement it."""
    if not implements_run_state(type(toolkit)):
        return None
    if not toolkit_has_local_calls(toolkit):
        return None
    return ToolkitRunState(
        registered_name,
        toolkit.snapshot_run_state,
        toolkit.restore_run_state,
        lambda: frozenset({registered_name}) if toolkit.run_state_refused() else frozenset(),
    )


def _json_states(states: Mapping[str, Any]) -> dict[str, Any]:
    if not all(isinstance(key, str) and (state is None or isinstance(state, Mapping)) for key, state in states.items()):
        msg = "Toolkit checkpoint snapshots must be JSON mappings"
        raise TypeError(msg)
    snapshots = {key: None if state is None else dict(state) for key, state in states.items()}
    return json.loads(json.dumps(snapshots, allow_nan=False))


def snapshot_toolkit_states(checkpoints: Iterable[ToolkitRunState]) -> dict[str, Any] | None:
    """Collect snapshots, distinguishing an empty envelope from having no checkpoint callbacks."""
    states = None
    for checkpoint in checkpoints:
        state = checkpoint.snapshot()
        if checkpoint.key is not None:
            states = {} if states is None else states
            states[checkpoint.key] = state
        elif state is not None:
            states = {**(states or {}), **state}
    return states


def _restore_toolkit_states(checkpoints: Iterable[ToolkitRunState], states: Mapping[str, Any] | None) -> None:
    """Restore a resumed run before connecting or executing any tools."""
    for checkpoint in checkpoints:
        if checkpoint.key is None or states is None:
            checkpoint.restore(states)
        else:
            checkpoint.restore(states.get(checkpoint.key))


def _checkpoint_path(runtime_paths: RuntimePaths, session_id: str, run_id: str, *, create: bool = False) -> Path:
    # Both directories are primary-only. Refuse pre-existing links rather than letting mkdir or open traverse them.
    tracking = tracking_dir(runtime_paths)
    directory = tracking / "toolkit_run_state"
    for parent in (tracking, directory):
        if create:
            try:
                parent.mkdir(mode=0o700, parents=parent == tracking)
            except FileExistsError:
                pass
            else:
                fsync_directory_durable(parent.parent)
        if not S_ISDIR(parent.lstat().st_mode):
            msg = f"Toolkit checkpoint parent is not a real directory: {parent}"
            raise NotADirectoryError(msg)
    digest = sha256(f"{session_id}\0{run_id}".encode()).hexdigest()
    return directory / f"{digest}.json"


def _check_regular_file(path: Path) -> None:
    if not S_ISREG(path.lstat().st_mode):
        msg = f"Toolkit checkpoint is not a regular file: {path}"
        raise OSError(msg)


def _save_toolkit_run_state(
    runtime_paths: RuntimePaths | None,
    *,
    session_id: str,
    run_id: str,
    agent_id: str | None,
    states: Mapping[str, Any] | None,
) -> None:
    """Publish a paused run's local toolkit state before publishing the paused run itself."""
    if runtime_paths is None:
        # An unstored run cannot publish a durable checkpoint. Any attempted resume will fail closed.
        return
    if states is None:
        _delete_toolkit_run_state(runtime_paths, session_id=session_id, run_id=run_id)
        return
    path = _checkpoint_path(runtime_paths, session_id, run_id, create=True)
    with suppress(FileNotFoundError):
        _check_regular_file(path)
    write_json_file_durable(
        path,
        {
            "version": 1,
            "session_id": session_id,
            "run_id": run_id,
            "agent_id": agent_id,
            "toolkits": _json_states(states),
        },
        strict_atomic_replace=True,
    )


def _open_state_file(path: str, flags: int) -> int:
    # The lstat also rejects non-regular files; O_NOFOLLOW protects the actual open on supported platforms.
    if os.name != "nt":
        flags |= os.O_NOFOLLOW | os.O_NONBLOCK
    return os.open(path, flags)


def _load_toolkit_run_state(
    runtime_paths: RuntimePaths | None,
    *,
    session_id: str,
    run_id: str,
    agent_id: str | None,
) -> dict[str, Any] | None:
    """Load only a valid snapshot for this run; absence is not proof of untouched toolkits."""
    if runtime_paths is None:
        return None
    try:
        path = _checkpoint_path(runtime_paths, session_id, run_id)
        _check_regular_file(path)
        with open(path, encoding="utf-8", opener=_open_state_file) as stream:
            envelope = json.load(stream)
        if (
            not isinstance(envelope, dict)
            or envelope.keys() != {"version", "session_id", "run_id", "agent_id", "toolkits"}
            or type(envelope["version"]) is not int
            or envelope["version"] != 1
            or envelope["session_id"] != session_id
            or envelope["run_id"] != run_id
            or envelope["agent_id"] != agent_id
            or not isinstance(envelope["toolkits"], dict)
        ):
            return None
        return _json_states(envelope["toolkits"])
    except (OSError, ValueError, TypeError, RecursionError):
        return None


def _delete_toolkit_run_state(runtime_paths: RuntimePaths | None, *, session_id: str, run_id: str) -> None:
    """Best-effort removal of one run's state, without traversing any checkpoint symlinks."""
    if runtime_paths is None:
        return
    with suppress(OSError):
        path = _checkpoint_path(runtime_paths, session_id, run_id)
        _check_regular_file(path)
        path.unlink()


async def aload_toolkit_run_state(
    runtime_paths: RuntimePaths | None,
    *,
    session_id: str,
    run_id: str,
    agent_id: str | None,
) -> dict[str, Any] | None:
    """Load a checkpoint off the event loop."""
    return await run_blocking_until_complete(
        partial(_load_toolkit_run_state, runtime_paths, session_id=session_id, run_id=run_id, agent_id=agent_id),
    )


async def asave_toolkit_run_state(
    runtime_paths: RuntimePaths | None,
    *,
    session_id: str,
    run_id: str,
    agent_id: str | None,
    states: Mapping[str, Any] | None,
) -> None:
    """Publish a checkpoint off the event loop, draining the write on cancellation."""
    await run_blocking_until_complete(
        partial(
            _save_toolkit_run_state,
            runtime_paths,
            session_id=session_id,
            run_id=run_id,
            agent_id=agent_id,
            states=states,
        ),
    )


async def adelete_toolkit_run_state(runtime_paths: RuntimePaths | None, *, session_id: str, run_id: str) -> None:
    """Discard a checkpoint off the event loop, draining the unlink on cancellation."""
    await run_blocking_until_complete(
        partial(_delete_toolkit_run_state, runtime_paths, session_id=session_id, run_id=run_id),
    )

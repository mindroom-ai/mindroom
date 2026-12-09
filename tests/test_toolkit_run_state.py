"""The trusted toolkit checkpoint store never follows symlinks or mistakes missing state for untouched."""

from __future__ import annotations

from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mindroom.constants import tracking_dir
from mindroom.tool_system.toolkit_run_state import (
    InitialToolkitState,
    ToolkitRunState,
    adelete_toolkit_run_state,
    aload_toolkit_run_state,
    asave_toolkit_run_state,
)
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


def test_captured_state_owns_its_nested_json() -> None:
    """Neither the old toolkit's cleanup nor the next toolkit can mutate the carried state."""
    live = {"nested": [{"cwd": "project"}]}
    restore = Mock()
    checkpoint = ToolkitRunState("project", lambda: live, restore)
    state = InitialToolkitState.capture((checkpoint,))
    assert state is not None
    live["nested"][0]["cwd"] = "closed"
    live["nested"].append({"cwd": "elsewhere"})
    expected = {"project": {"nested": [{"cwd": "project"}]}}
    assert state.states == expected
    state.restore((checkpoint,))
    restore.call_args.args[0]["nested"].clear()
    assert state.states == expected


@pytest.mark.parametrize("states", [None, {"project": {"cwd": "project"}}])
def test_capture_does_not_drop_a_composite_refusal(states: dict | None) -> None:
    """Even a composite with no snapshot, or a snapshot that looks healthy, can be refused."""
    refused = frozenset({"project"})
    checkpoint = ToolkitRunState(None, lambda: states, Mock(), lambda: refused)
    state = InitialToolkitState.capture((checkpoint,))
    assert state == InitialToolkitState(states, refused_keys=refused)


def test_merging_snapshots_keeps_the_refusal_reason_and_updates_healthy_siblings() -> None:
    """A later healthy snapshot must not replace a self-describing refusal."""
    reason = {"daytona": {"config_changed": True}}
    refused = InitialToolkitState(reason, frozenset({"daytona"}))
    healthy = InitialToolkitState({"daytona": {"cwd": "/"}, "project": {"cwd": "/work"}})
    assert refused.merge(healthy) == InitialToolkitState(reason | {"project": {"cwd": "/work"}}, refused.refused_keys)
    assert refused.merge(InitialToolkitState(None)) == InitialToolkitState(None)


@pytest.mark.asyncio
async def test_untouched_toolkits_have_an_explicit_checkpoint(tmp_path: Path) -> None:
    """No state leaves no directory; an untouched stateful run gets a durable, identity-bound empty object."""
    paths = test_runtime_paths(tmp_path)
    paths.storage_root.mkdir(exist_ok=True)
    identity = {"session_id": "session", "run_id": "run"}
    save = partial(asave_toolkit_run_state, paths, agent_id=None, **identity)
    load = partial(aload_toolkit_run_state, paths, agent_id=None, **identity)

    await save(states=None)
    assert not tracking_dir(paths).exists()
    assert await load() is None
    await save(states={})
    assert await load() == {}
    assert await load(agent_id="different-agent") is None
    assert await load(session_id="another-session") is None
    assert await load(run_id="another-run") is None
    await save(states=None)
    assert await load() is None
    assert not list((tracking_dir(paths) / "toolkit_run_state").iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("component", ["tracking", "toolkit_run_state", "checkpoint"])
async def test_symlinks_are_refused_without_modifying_their_target(tmp_path: Path, component: str) -> None:
    """Read, overwrite, and delete all refuse a link at any level owned by the checkpoint store."""
    paths = test_runtime_paths(tmp_path)
    paths.storage_root.mkdir(exist_ok=True)
    identity = {"session_id": "session", "run_id": "run"}
    save = partial(asave_toolkit_run_state, paths, agent_id="agent", **identity)
    await save(states={})
    tracking = tracking_dir(paths)
    directory = tracking / "toolkit_run_state"
    filename = sha256(b"session\0run").hexdigest() + ".json"
    link = {"tracking": tracking, "toolkit_run_state": directory, "checkpoint": directory / filename}[component]
    target = tmp_path / "target"
    link.rename(target)
    link.symlink_to(target, target_is_directory=component != "checkpoint")
    payload = target / (directory / filename).relative_to(link)
    original = payload.read_bytes()

    assert await aload_toolkit_run_state(paths, agent_id="agent", **identity) is None
    with pytest.raises(OSError, match="Toolkit checkpoint"):
        await save(states={"daytona": {"working_directory": "/elsewhere"}})
    await adelete_toolkit_run_state(paths, **identity)
    assert link.is_symlink()
    assert payload.read_bytes() == original

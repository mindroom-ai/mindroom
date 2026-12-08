"""The trusted toolkit checkpoint store never follows symlinks or mistakes missing state for untouched."""

from __future__ import annotations

from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING

import pytest

from mindroom.constants import tracking_dir
from mindroom.tool_system.toolkit_run_state import (
    adelete_toolkit_run_state,
    aload_toolkit_run_state,
    asave_toolkit_run_state,
)
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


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

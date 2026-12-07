"""A headless invocation with temporary storage owns the CLI processes that use it."""

from __future__ import annotations

import asyncio
import threading
from functools import partial
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pytest

from mindroom import _headless_config, logging_config
from mindroom.headless import HeadlessSession, run_agent
from mindroom.providers.claude_code import session as session_module
from tests.providers.claude_code.support import fake_cli, text_turn

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio


@pytest.fixture
def temp_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Expose invocation-owned directories and restore the test runner's logging mode."""
    monkeypatch.setattr(logging_config, "_library_logging", False)
    root = tmp_path / "owned"
    root.mkdir()
    monkeypatch.setattr(_headless_config, "TemporaryDirectory", partial(TemporaryDirectory, dir=root))
    return root


def _model(cli_path: Path) -> dict[str, object]:
    return {"provider": "claude_code", "id": "claude-invented-1", "extra_kwargs": {"cli_path": str(cli_path)}}


async def test_session_exit_retires_only_its_own_parked_process(temp_roots: Path, tmp_path: Path) -> None:
    """Closing the temporary session retires its process but not another invocation's parked process."""
    cli = fake_cli(tmp_path, {"turns": [text_turn("Persistent")]}, {"turns": [text_turn("Temporary")]})
    model = _model(cli.path)
    async with HeadlessSession.from_agent(model=model, tools=["file"], storage=cli.storage_root) as persistent:
        assert (await persistent.send("First")).text == "Persistent"
        (unowned,) = session_module.SESSIONS.resting.values()
        async with HeadlessSession.from_agent(model=model, tools=["file"]) as temporary:
            assert (await temporary.send("Second")).text == "Temporary"
            assert len(session_module.SESSIONS.resting) == 2
        assert list(session_module.SESSIONS.resting.values()) == [unowned]
        assert len(cli.events("exit")) == 1
        assert not list(temp_roots.iterdir())


async def test_cancelled_invocation_drains_cli_start_before_deleting_storage(
    temp_roots: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launch thread and the process it starts must finish before temporary storage is removed."""
    cli = fake_cli(tmp_path, {"turns": [text_turn("Unused")]})
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    prepare = session_module._prepare

    def held_prepare(
        root: Path,
        system: str,
        provider: str,
        cli_path: str | None,
    ) -> tuple[Path, Path | None, Path, Path]:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return prepare(root, system, provider, cli_path)

    monkeypatch.setattr(session_module, "_prepare", held_prepare)
    turn = asyncio.create_task(run_agent("Go", model=_model(cli.path), tools=["file"]))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        turn.cancel()
        done, _ = await asyncio.wait({turn}, timeout=0.2)
        assert not done
        assert list(temp_roots.iterdir())
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await turn
    assert not list(temp_roots.iterdir())
    assert session_module.SESSIONS.live == set()
    assert len(cli.events("spawn")) == len(cli.events("exit")) == 1

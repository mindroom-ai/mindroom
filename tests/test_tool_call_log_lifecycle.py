"""Tool-call writers must finish before the owner releases runtime storage."""

from __future__ import annotations

import asyncio
import json
import logging.handlers
import threading
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pytest

from mindroom import _headless_config, headless, logging_config, orchestrator
from mindroom.cli import headless as headless_cli
from mindroom.constants import tracking_dir
from mindroom.file_locks import file_lock_is_held
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.headless_cli_helpers import cli_fixture, configured_agent, run_state  # noqa: F401 - pytest fixture.
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers
from tests.test_tool_calls import _record_test_call

if TYPE_CHECKING:
    from typing import TextIO

    from mindroom.constants import RuntimePaths
    from tests.headless_cli_helpers import Cli


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["sdk", "cli"])
async def test_temporary_headless_storage_waits_for_the_tool_log_writer(
    owner: str,
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first open may be pending when the turn settles; it cannot recreate a deleted root."""
    temporary_roots = cli.home / "temporary"
    temporary_roots.mkdir()
    module = _headless_config if owner == "sdk" else headless_cli
    monkeypatch.setattr(module, "TemporaryDirectory", partial(TemporaryDirectory, dir=temporary_roots))
    stalled, release = threading.Event(), threading.Event()
    writers: list[threading.Thread] = []
    opened_in_time: list[bool] = []
    open_file = logging_config._RotatingLogFile._open
    enqueue_sentinel = logging.handlers.QueueListener.enqueue_sentinel

    def stall_first_open(handler: logging_config._RotatingLogFile) -> TextIO:
        path = Path(handler.baseFilename)
        if path.name == "tool_calls.jsonl" and path.is_relative_to(temporary_roots):
            writers.append(threading.current_thread())
            stalled.set()
            assert release.wait(10)
            opened_in_time.append(path.parent.parent.is_dir())
        return open_file(handler)

    def release_on_stop(listener: logging.handlers.QueueListener) -> None:
        enqueue_sentinel(listener)
        if any(
            isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).name == "tool_calls.jsonl"
            for handler in listener.handlers
        ):
            release.set()

    async def wait_for_writer() -> None:
        assert await asyncio.to_thread(stalled.wait, 5), "tool call did not start the writer"

    monkeypatch.setattr(logging_config._RotatingLogFile, "_open", stall_first_open)
    monkeypatch.setattr(logging.handlers.QueueListener, "enqueue_sentinel", release_on_stop)
    (cli.home / "note.txt").write_text("Hello")
    config = configured_agent(tools=["file"]) | {"debug": {"log_llm_requests": True}}
    model = ScriptedModel(
        [calls(tool_call("read_file", "read", path="note.txt")), [Await(wait_for_writer), *answer("Done")]],
    )
    install_model_providers(monkeypatch, {"default": model})

    try:
        if owner == "sdk":
            turn = await headless.run_turn(config, agent="coder", prompt="Read it", workdir=cli.home)
            assert turn.text == "Done"
        else:
            cli.config(config)
            result = await asyncio.to_thread(cli.invoke, "run", "Read it", "-a", "coder", "--ephemeral")
            assert run_state(result)["text"] == "Done"

        [writer] = writers
        assert not writer.is_alive()
        assert opened_in_time == [True]
        assert not list(temporary_roots.iterdir())
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["normal", "error", "cancelled"])
async def test_runtime_lock_handoff_waits_for_the_tool_log_writer(
    outcome: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outgoing runtime cannot append to the tool log under the next owner's lock."""
    runtime_paths = test_runtime_paths(tmp_path)
    tracking = tracking_dir(runtime_paths)
    lock_path, log_path = tracking / "runtime.lock", tracking / "tool_calls.jsonl"
    stalled, release = threading.Event(), threading.Event()
    stop = asyncio.Event()
    producer_stopped = asyncio.Event()
    open_file = logging.FileHandler._open

    def stall_first_open(handler: logging.FileHandler) -> TextIO:
        if handler.baseFilename == str(log_path):
            stalled.set()
            assert release.wait(10)
        return open_file(handler)

    async def runtime(_log_level: str, paths: RuntimePaths, **_kwargs: object) -> None:
        _record_test_call(paths, 42)
        try:
            await stop.wait()
            if outcome == "error":
                msg = "runtime failed"
                raise RuntimeError(msg)
        finally:
            asyncio.get_running_loop().call_soon(producer_stopped.set)

    monkeypatch.setattr(logging.FileHandler, "_open", stall_first_open)
    monkeypatch.setattr(orchestrator, "_run_runtime", runtime)
    completion = {
        "normal": nullcontext(),
        "error": pytest.raises(RuntimeError, match="runtime failed"),
        "cancelled": pytest.raises(asyncio.CancelledError),
    }[outcome]
    running = asyncio.create_task(orchestrator.main("INFO", runtime_paths, api=False))
    try:
        assert await asyncio.to_thread(stalled.wait, 5)
        if outcome == "cancelled":
            running.cancel()
        else:
            stop.set()
        await asyncio.wait_for(producer_stopped.wait(), timeout=5)
        assert file_lock_is_held(lock_path)
        assert not log_path.exists()
        if outcome == "cancelled":
            running.cancel()
            await asyncio.sleep(0)
            assert file_lock_is_held(lock_path)
    finally:
        stop.set()
        release.set()
        with completion:
            await running

    assert not file_lock_is_held(lock_path)
    assert json.loads(log_path.read_text())["result"] == 42

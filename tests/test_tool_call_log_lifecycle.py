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
    from typing import Any, TextIO

    from mindroom.constants import RuntimePaths
    from tests.headless_cli_helpers import Cli


async def _run_with_explicit_storage(
    owner: str,
    config: dict[str, Any],
    cli: Cli,
    storage: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if owner == "explicit":
        turn = await headless.run_turn(config, agent="coder", prompt="Read it", workdir=cli.home, storage=storage)
        assert turn.text == "Done"
    else:
        monkeypatch.setenv("MINDROOM_SANDBOX_EXECUTION_MODE", "local")
        config["agents"]["coder"].update(tools=["file", "workflow"], default_subagent_model="default")
        workflow = await headless.run_workflow(
            config,
            agent="coder",
            storage=storage,
            workdir=cli.home,
            source='from mindroom.workflow import agent\ndef main(args): return agent("Read it")',
        )
        assert workflow.result == "Done"


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["sdk", "cli", "explicit", "workflow"])
async def test_temporary_headless_storage_waits_for_the_tool_log_writer(
    owner: str,
    cli: Cli,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first open may be pending when the turn settles; it cannot recreate a deleted root."""
    temporary_roots = cli.home / "temporary"
    temporary_roots.mkdir()
    if owner in {"sdk", "cli"}:
        module = _headless_config if owner == "sdk" else headless_cli
        monkeypatch.setattr(module, "TemporaryDirectory", partial(TemporaryDirectory, dir=temporary_roots))
    stalled, release = threading.Event(), threading.Event()
    opens: list[tuple[threading.Thread, bool]] = []
    open_file = logging_config._RotatingLogFile._open
    flush = logging_config._QueuedLogHandler.flush

    def stall_first_open(handler: logging_config._RotatingLogFile) -> TextIO:
        path = Path(handler.baseFilename)
        if path.name == "tool_calls.jsonl" and path.is_relative_to(temporary_roots):
            stalled.set()
            assert release.wait(10)
            opens.append((threading.current_thread(), path.parent.parent.is_dir()))
        return open_file(handler)

    def release_on_flush(handler: logging_config._QueuedLogHandler) -> None:
        if Path(handler.output).is_relative_to(temporary_roots):
            release.set()
        flush(handler)

    async def wait_for_writer() -> None:
        assert await asyncio.to_thread(stalled.wait, 5), "tool call did not start the writer"

    monkeypatch.setattr(logging_config._RotatingLogFile, "_open", stall_first_open)
    monkeypatch.setattr(logging_config._QueuedLogHandler, "flush", release_on_flush)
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
        elif owner == "cli":
            cli.config(config)
            result = await asyncio.to_thread(cli.invoke, "run", "Read it", "-a", "coder", "--ephemeral")
            assert run_state(result)["text"] == "Done"
        else:
            with TemporaryDirectory(dir=temporary_roots) as storage:
                await _run_with_explicit_storage(owner, config, cli, storage, monkeypatch)
                log_path = Path(storage) / "tracking" / "tool_calls.jsonl"
                [record] = log_path.read_text().splitlines()
                assert json.loads(record)["tool_name"] == "read_file"

        [(writer, opened_in_time)] = opens
        assert writer.is_alive() == (owner in {"explicit", "workflow"})
        assert opened_in_time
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

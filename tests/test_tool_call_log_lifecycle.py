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

from mindroom import headless, orchestrator
from mindroom.cli import headless as headless_cli
from mindroom.constants import tracking_dir
from mindroom.file_locks import file_lock_is_held
from mindroom.headless_runtime import config as _headless_config
from mindroom.plugin_testing import load_plugin
from mindroom.tool_system import tool_calls
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.headless_cli_helpers import cli_fixture, configured_agent, run_state  # noqa: F401 - pytest fixture.
from tests.runtime_fixture_helpers import flush_tool_call_logs, test_runtime_paths
from tests.support.turn_mocks import install_model_providers
from tests.test_plugin_testing import ALICE, CONFIG, EXAMPLE, ROOM, SETTINGS
from tests.test_tool_calls import _record_test_call

if TYPE_CHECKING:
    from typing import Any, TextIO

    from mindroom.constants import RuntimePaths
    from tests.headless_cli_helpers import Cli


async def _run_headless_owner(
    owner: str,
    config: dict[str, Any],
    cli: Cli,
    temporary_roots: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if owner == "sdk":
        turn = await headless.run_turn(config, agent="coder", prompt="Read it", workdir=cli.home)
        assert turn.text == "Done"
    elif owner == "cli":
        cli.config(config)
        result = await asyncio.to_thread(cli.invoke, "run", "Read it", "-a", "coder", "--ephemeral")
        assert run_state(result)["text"] == "Done"
    else:
        with TemporaryDirectory(dir=temporary_roots) as storage:
            if owner == "explicit":
                turn = await headless.run_turn(
                    config,
                    agent="coder",
                    prompt="Read it",
                    workdir=cli.home,
                    storage=storage,
                )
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
            log_path = Path(storage) / "tracking" / "tool_calls.jsonl"
            assert json.loads(log_path.read_text())["tool_name"] == "read_file"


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
    stalled, release, draining = threading.Event(), threading.Event(), threading.Event()
    opened: list[Path] = []
    writer = tool_calls._TOOL_CALL_WRITER
    open_file, sync = tool_calls._RotatingLogFile._open, writer.sync

    def stall_first_open(handler: tool_calls._RotatingLogFile) -> TextIO:
        path = Path(handler.baseFilename)
        opened.append(path)
        stalled.set()
        assert release.wait(10)
        assert path.parent.parent.is_dir(), "writer would recreate deleted storage"
        return open_file(handler)

    def observe_drain(item: tool_calls._DrainItem | tool_calls._StopItem) -> tool_calls._Notices:
        if isinstance(item, tool_calls._DrainItem) and item.close_path is not None:
            draining.set()
        return sync(item)

    async def wait_for_writer() -> None:
        assert await asyncio.to_thread(stalled.wait, 5), "tool call did not start the writer"

    monkeypatch.setattr(tool_calls._RotatingLogFile, "_open", stall_first_open)
    monkeypatch.setattr(writer, "sync", observe_drain)
    (cli.home / "note.txt").write_text("Hello")
    config = configured_agent(tools=["file"]) | {"debug": {"log_llm_requests": True}}
    model = ScriptedModel(
        [calls(tool_call("read_file", "read", path="note.txt")), [Await(wait_for_writer), *answer("Done")]],
    )
    install_model_providers(monkeypatch, {"default": model})

    running = asyncio.create_task(_run_headless_owner(owner, config, cli, temporary_roots, monkeypatch))
    try:
        assert await asyncio.to_thread(draining.wait, 5)
        [log_path] = opened
        root = log_path.parent.parent
        assert root.is_dir()
        assert not running.done()
    finally:
        release.set()
        await running

    assert writer._thread is not None
    assert writer._thread.is_alive()
    assert log_path not in writer._handlers
    assert not root.exists()
    assert not list(temporary_roots.iterdir())


def test_load_plugin_drains_and_closes_its_tool_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call can return while the writer is stalled, but the plugin context must drain and close its file."""
    log_path = tmp_path / "mindroom_data" / "tracking" / "tool_calls.jsonl"
    stalled, release = threading.Event(), threading.Event()
    streams: list[TextIO] = []
    writer = tool_calls._TOOL_CALL_WRITER
    open_file, sync = tool_calls._RotatingLogFile._open, writer.sync

    def stall_open(handler: tool_calls._RotatingLogFile) -> TextIO:
        stalled.set()
        assert release.wait(10)
        stream = open_file(handler)
        streams.append(stream)
        return stream

    def release_on_close(item: tool_calls._DrainItem | tool_calls._StopItem) -> tool_calls._Notices:
        if isinstance(item, tool_calls._DrainItem) and item.close_path == log_path:
            release.set()
        return sync(item)

    monkeypatch.setattr(tool_calls._RotatingLogFile, "_open", stall_open)
    monkeypatch.setattr(writer, "sync", release_on_close)
    config = CONFIG | {"debug": {"log_llm_requests": True}}
    try:
        with load_plugin(EXAMPLE, tmp_path, config=config, settings=SETTINGS) as plugin:
            plugin.add_room(ROOM, members={ALICE: "Alice"})
            call = plugin.call_tool("greeter", "greet", {"name": "Ann"}, agent="helper", sender=ALICE, room=ROOM)
            assert asyncio.run(call).status == "ok"
            assert stalled.wait(5)
            assert not log_path.exists()

        assert release.is_set(), "load_plugin exited without draining its tool log"
        assert json.loads(log_path.read_text())["arguments"] == {"name": "Ann"}
        [stream] = streams
        assert stream.closed
        assert log_path not in writer._handlers
    finally:
        release.set()


@pytest.mark.asyncio
async def test_closing_caller_storage_does_not_accumulate_writers_or_handlers(tmp_path: Path) -> None:
    """Short-lived roots release their files without spawning a new thread for each root."""
    writer = tool_calls._TOOL_CALL_WRITER
    for index in range(4):
        paths = test_runtime_paths(tmp_path / str(index))
        _record_test_call(paths, index)
        await tool_calls.aclose_tool_call_logs(paths.storage_root)
        log_path = tracking_dir(paths) / "tool_calls.jsonl"
        assert json.loads(log_path.read_text())["result"] == index
        assert not writer._handlers
        assert [thread for thread in threading.enumerate() if thread.name == "mindroom-tool-call-log-writer"] == [
            writer._thread,
        ]


@pytest.mark.asyncio
async def test_closing_symlinked_storage_releases_the_resolved_tool_log(tmp_path: Path) -> None:
    """The CLI can close the root it was given even when the writer used its resolved path."""
    paths = test_runtime_paths(tmp_path)
    log_path = tracking_dir(paths) / "tool_calls.jsonl"
    alias = tmp_path / "alias"
    alias.symlink_to(paths.storage_root, target_is_directory=True)
    _record_test_call(paths, 0)
    await asyncio.to_thread(flush_tool_call_logs)
    handlers = tool_calls._TOOL_CALL_WRITER._handlers
    stream = handlers[log_path].stream
    assert not stream.closed

    await tool_calls.aclose_tool_call_logs(alias)

    assert log_path not in handlers
    assert stream.closed


@pytest.mark.asyncio
async def test_live_session_can_keep_logging_after_another_closes_its_shared_root(tmp_path: Path) -> None:
    """Closing one session's file does not prevent another session from reopening and appending to it."""
    paths = test_runtime_paths(tmp_path)
    storage, config = paths.storage_root, configured_agent(tools=["file"])
    log_path = tracking_dir(paths) / "tool_calls.jsonl"
    writer = tool_calls._TOOL_CALL_WRITER
    async with headless.HeadlessSession(config, agent="coder", workdir=tmp_path, storage=storage):
        async with headless.HeadlessSession(config, agent="coder", workdir=tmp_path, storage=storage):
            _record_test_call(paths, 0)
        assert log_path not in writer._handlers
        assert json.loads(log_path.read_text())["result"] == 0
        _record_test_call(paths, 1)

    assert log_path not in writer._handlers
    assert [json.loads(line)["result"] for line in log_path.read_text().splitlines()] == [0, 1]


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

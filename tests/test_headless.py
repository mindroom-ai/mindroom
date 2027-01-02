"""Headless runs: one configured agent's turn from another Python program, without Matrix or `mindroom run`."""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import pickle
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import httpx
import nio
import pytest
import structlog
from httpx2 import _utils as model_proxy

from mindroom import headless, logging_config
from mindroom.budgets.run_budget import current_run_cost_budget, current_wall_time_budget
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.headless import (
    HeadlessConfigError,
    HeadlessRun,
    HeadlessSession,
    RunCostBudget,
    WallTimeBudget,
    run_turn,
    validate_config,
)
from mindroom.history.run_checkpoint import FAILED_TURN_NOTE
from mindroom.llm.errors import ProviderError
from mindroom.llm.media import File
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelIdentity, ModelRequest, TurnCompleted, complete
from mindroom.llm.request_context import bind_request_headers
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.memory.functions import add_agent_memory
from mindroom.providers import model_http_client
from mindroom.providers.errors import missing_api_key_error
from mindroom.shell.output_capture import ShellOutputDestination
from mindroom.tool_system.context_scope import get_detached_requester_context
from mindroom.tool_system.output_files import current_tool_workdir
from tests.budget_helpers import COUNT_SCHEMA, priced_model
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary
from tests.identity_helpers import persist_entity_accounts
from tests.memory_test_support import TestMemoryEmbedder, offline_vector_memory
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.providers.anthropic_family_support import claude_message
from tests.providers.family_support import FAMILIES, gemini_chunk
from tests.providers.golden_support import Wire, pipeline_provider, sse_response, streamed_reply
from tests.public_fetch_helpers import public_dns, serve_routes
from tests.support.common import requires_linux
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    import httpx2

    from mindroom.llm.provider import StreamEvent


def _config(**agent: object) -> dict[str, Any]:
    return {
        "administrators": ["@alice:localhost"],
        "models": {"default": {"provider": "openai", "id": "scripted"}},
        "memory": "none",
        "defaults": {"allow_shell_without_worker": True},
        "agents": {"coder": {"display_name": "Coder", "tools": ["shell", "file"], **agent}},
    }


def _path_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> dict[str, str | Path]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = {"storage": tmp_path / "storage", "config_dir": tmp_path / "cfg", "workdir": tmp_path}
    if form == "relative":
        return {key: str(path.relative_to(tmp_path)) for key, path in paths.items()}
    if form == "tilde":
        return {key: f"~/{path.relative_to(tmp_path)}" for key, path in paths.items()}
    return {key: str(path) if form in ("absolute", key) else path for key, path in paths.items()}


def _install(monkeypatch: pytest.MonkeyPatch, *steps: object) -> ScriptedProvider:
    provider = ScriptedProvider(steps=list(steps))
    provider.install(monkeypatch)
    return provider


def _last_tool_result(request: ModelRequest) -> str:
    return str([message for message in request.messages if message.role == "tool"][-1].content)


def _unnumbered(text: str) -> str:
    """Return a ``read_file`` result without its line-number gutter and pagination note."""
    return "\n".join(line.split("| ", 1)[1] for line in text.splitlines() if "| " in line)


def _sent(request: ModelRequest, role: str | None = None) -> str:
    """Return the content of a request's messages, or only of those with ``role``, as one string."""
    return str([message.content for message in request.messages if role is None or message.role == role])


def _files(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def _processes_running(marker: str) -> list[int]:
    """Return the processes whose command line holds ``marker``."""
    pids = []
    for proc in Path("/proc").iterdir():
        try:
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if marker in command:
            pids.append(int(proc.name))
    return pids


@pytest.fixture(autouse=True)
def _structlog_logging_after_the_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """A headless call switches the process to library logging; later tests on this worker log through structlog."""
    monkeypatch.setattr(logging_config, "_library_logging", False)


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    """Return an empty directory for the tools to work in."""
    path = tmp_path / "work"
    path.mkdir()
    return path


@pytest.mark.asyncio
async def test_run_turn_runs_tools_and_returns_text(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scripted shell call runs in the workdir, and the result holds the reply and the agent's tool calls."""
    provider = _install(monkeypatch, [("run_shell_command", {"args": "echo hi > out.txt"})], "finished")
    result = await run_turn(_config(), agent="coder", prompt="do it", storage=tmp_path / "storage", workdir=workdir)

    assert (result.text, result.completed, result.failed, result.tool_calls) == ("finished", True, False, 1)
    assert result.run_metadata["io.mindroom.ai_run"]["status"] == "completed"
    assert (workdir / "out.txt").read_text() == "hi\n"
    # A headless turn makes no request of its own, such as routing or a thread title.
    assert len(provider.requests) == 2
    # No Matrix room: the prompt neither describes one nor attributes the prompt to the requester's Matrix ID.
    sent = _sent(provider.requests[0])
    assert "MindRoom selects which messages reach you" not in sent
    assert "@alice:localhost" not in sent


@pytest.mark.asyncio
async def test_run_turn_closes_pooled_model_connections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The event loop's pooled model connections are closed when the turn ends, since the caller owns the loop."""
    model_http_client._loop_client()
    _install(monkeypatch, "hello")
    await run_turn(_config(), agent="coder", prompt="hi", storage=tmp_path / "storage")

    assert asyncio.get_running_loop() not in model_http_client._LOOP_CLIENTS


@pytest.mark.asyncio
async def test_run_turn_needs_no_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No account is prepared beforehand and no Matrix client is ever built; the accounts it records hold no secret."""

    def no_client(*_args: object, **_kwargs: object) -> None:
        msg = "a headless run built a Matrix client"
        raise AssertionError(msg)

    monkeypatch.setattr(nio.AsyncClient, "__init__", no_client)
    _install(monkeypatch, "hello")
    storage = tmp_path / "storage"
    config = _config()
    config["mindroom_user"] = {"username": "mindroom_owner"}
    result = await run_turn(config, agent="coder", prompt="hi", storage=storage)

    assert (result.text, result.completed) == ("hello", True)
    runtime_paths = resolve_runtime_paths(config_path=storage / "config.yaml", storage_path=storage)
    accounts = matrix_state_for_runtime(runtime_paths).accounts
    assert {"agent_router", "agent_coder", "agent_user"} <= set(accounts)
    assert accounts["agent_user"].username == "mindroom_owner"
    assert all(account.password is None and account.access_token is None for account in accounts.values())


@pytest.mark.asyncio
async def test_run_turn_delegates_to_itself(tmp_path: Path, workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With itself in `delegate_to`, the agent's `run_subagent` runs a copy in the same workdir and returns its answer."""
    provider = _install(
        monkeypatch,
        [("run_subagent", {"agent_name": "coder", "task": "print the working directory"})],
        [("run_shell_command", {"args": "pwd"})],
        "the child's answer",
        "done",
    )
    storage = tmp_path / "storage"
    result = await run_turn(
        _config(delegate_to=["coder"]),
        agent="coder",
        prompt="go",
        storage=storage,
        workdir=workdir,
        max_model_calls=2,
    )

    assert (result.text, result.tool_calls) == ("done", 1)
    assert (result.stop_reason, result.model_calls) == ("completed", 2)
    assert len(provider.requests) == 4
    assert _last_tool_result(provider.requests[2]).splitlines()[-1] == str(workdir)
    assert json.loads(_last_tool_result(provider.requests[3]))["result"] == "the child's answer"
    assert _files(workdir) == []
    assert any(name.endswith("/run.json") for name in _files(storage))


@pytest.mark.asyncio
async def test_delegation_stops_at_depth_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The third nested copy is offered no `run_subagent`; its call fails as a tool error, and every turn completes."""
    deeper = [("run_subagent", {"agent_name": "coder", "task": "go deeper"})]
    provider = _install(monkeypatch, deeper, deeper, deeper, deeper, "c3", "c2", "c1", "lead")
    result = await run_turn(_config(delegate_to=["coder"]), agent="coder", prompt="go", storage=tmp_path / "storage")

    assert (result.text, result.completed) == ("lead", True)
    offered = ["run_subagent" in offered_tools(request) for request in provider.requests]
    assert offered == [True, True, True, False, False, True, True, True]
    assert _last_tool_result(provider.requests[4]) == "Error: The requested tool does not exist or is not available."


@requires_linux(reason="finds the shell's child process through /proc")
@pytest.mark.asyncio
@pytest.mark.parametrize("in_subagent", [False, True])
async def test_cancellation_stops_shell_children(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_subagent: bool,
) -> None:
    """Cancelling the call during a long shell command raises promptly and leaves no process running."""
    marker = f"sleep 613.{int(in_subagent)}25"
    shell = [("run_shell_command", {"args": marker, "kill_after": 900})]
    steps = [[("run_subagent", {"agent_name": "coder", "task": "wait"})], shell] if in_subagent else [shell]
    _install(monkeypatch, *steps)
    turn = asyncio.create_task(
        run_turn(_config(delegate_to=["coder"]), agent="coder", prompt="wait", storage=tmp_path / "storage"),
    )
    async with asyncio.timeout(30):
        while not _processes_running(marker):  # noqa: ASYNC110 - polls a process another program starts
            await asyncio.sleep(0.01)

    started = time.monotonic()
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert time.monotonic() - started < 5
    assert _processes_running(marker) == []


def _plugin(tmp_path: Path) -> str:
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "mindroom.plugin.json").write_text(json.dumps({"name": "demo"}))
    return str(plugin)


def _credentialed_storage(tmp_path: Path, config: dict[str, Any]) -> None:
    storage = tmp_path / "storage"
    runtime_paths = resolve_runtime_paths(config_path=storage / "config.yaml", storage_path=storage)
    persist_entity_accounts(validate_config(config, agent="coder", storage=storage), runtime_paths)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        pytest.param(
            lambda c, _p: c.update(teams={"crew": {"display_name": "Crew", "role": "r", "agents": ["coder"]}}),
            "'crew' is a team",
            id="team",
        ),
        pytest.param(
            lambda c, _p: c["agents"]["coder"].update(worker_tools=["shell"]),
            "agent 'coder' runs shell in a worker",
            id="worker-tools",
        ),
        pytest.param(
            lambda c, _p: c["agents"]["helper"].update(tools=["shell"], worker_tools=["shell"]),
            "agent 'helper' runs shell in a worker",
            id="subagent-worker-tools",
        ),
        pytest.param(
            lambda c, _p: c.pop("defaults"),
            "shell runs in this process; set defaults.allow_shell_without_worker: true",
            id="shell-without-worker",
        ),
        pytest.param(
            lambda c, _p: c.pop("defaults") and c["agents"]["coder"].update(worker_tools=["shell"]),
            "shell runs in this process; set defaults.allow_shell_without_worker: true",
            id="worker-shell-without-worker",
        ),
        pytest.param(
            lambda c, _p: (
                c.update(
                    mcp_servers={
                        "docs": {
                            "transport": "streamable-http",
                            "url": "https://example.com/mcp",
                            "auth": {"type": "oauth"},
                        },
                    },
                )
                or c["agents"]["coder"]["tools"].append("mcp_docs")
            ),
            "agent 'coder': OAuth-backed MCP server 'docs' (tool 'mcp_docs') needs a running MindRoom",
            id="mcp-oauth",
        ),
        pytest.param(lambda c, _p: c.update(administrators=[]), "administrators is empty", id="no-administrators"),
        pytest.param(
            lambda c, p: (
                c.update(knowledge_bases={"docs": {"path": str(p)}})
                or c["agents"]["coder"].update(knowledge_bases=["docs"])
            ),
            "knowledge bases need a running MindRoom",
            id="knowledge",
        ),
        pytest.param(
            lambda c, _p: c["agents"]["coder"].update(memory_backend="file", memory_search={"mode": "semantic"}),
            "semantic memory_search needs a running MindRoom",
            id="semantic-memory",
        ),
        pytest.param(
            lambda c, _p: (
                c.update(knowledge_graph={"model": "default"}) or c["agents"]["coder"].update(knowledge_graph=True)
            ),
            "the knowledge graph needs a running MindRoom",
            id="knowledge-graph",
        ),
        pytest.param(
            lambda c, p: _credentialed_storage(p, c),
            "give headless runs a storage of their own",
            id="storage",
        ),
    ],
)
@pytest.mark.asyncio
async def test_run_turn_refuses_what_needs_a_running_mindroom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[dict[str, Any], Path], object],
    problem: str,
) -> None:
    """Each refusal names its setting, and the turn never reaches the model; one case refuses a subagent's tools."""
    provider = _install(monkeypatch)
    config = _config(delegate_to=["helper"])
    config["agents"]["helper"] = {"display_name": "Helper"}
    change(config, tmp_path)
    agent = "crew" if "teams" in config else "coder"
    with pytest.raises(HeadlessConfigError) as raised:
        await run_turn(config, agent=agent, prompt="hi", storage=tmp_path / "storage")

    assert any(problem in item for item in raised.value.problems), raised.value.problems
    assert provider.requests == []


@pytest.mark.asyncio
async def test_mem0_memory_runs_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stored vector facts are recalled into a headless turn as they are in Matrix."""
    provider = _install(monkeypatch, "noted")
    config = _config()
    config.pop("memory")
    root = tmp_path / "storage"
    paths = resolve_runtime_paths(config_path=root / "config.yaml", storage_path=root, process_env={})
    async with offline_vector_memory():
        await add_agent_memory("I like PINEAPPLE", "coder", Config.model_validate(config), paths)
        result = await run_turn(config, agent="coder", prompt="What do I like?", storage=root)

    assert result.completed
    assert "PINEAPPLE" in _sent(provider.requests[0])


@pytest.mark.asyncio
async def test_workdir_is_shell_cwd_and_file_base(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`shell` runs in the workdir and `file` resolves relative names against it; MindRoom's state stays in storage."""
    provider = _install(
        monkeypatch,
        [("run_shell_command", {"args": "pwd"}), ("write_file", {"path": "a.txt", "content": "a"})],
        "done",
    )
    storage = tmp_path / "storage"
    monkeypatch.chdir(tmp_path)
    await run_turn(_config(), agent="coder", prompt="go", storage=storage, workdir=Path(workdir.name))

    shell_result = next(message for message in provider.requests[1].messages if message.role == "tool")
    assert str(shell_result.content).splitlines()[-1] == str(workdir)
    assert _files(workdir) == ["a.txt"]
    assert (storage / "agent_state" / "agents" / "coder" / "sessions" / "coder.db").is_file()
    # The system prompt leaves out its notes on writing into the workspace, since the tools resolve relative paths in
    # the workdir; the shell's description is checked beside a profile it writes.
    system = _sent(provider.requests[0], "system")
    assert "MINDROOM_AGENT_WORKSPACE" not in system
    assert "skills/<skill-name>/" not in system


@pytest.mark.asyncio
async def test_run_turn_refuses_a_missing_workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A workdir that is not an existing directory is refused with the config's own problems, also by validation."""
    provider = _install(monkeypatch)
    config = _config()
    config.pop("defaults")
    with pytest.raises(HeadlessConfigError) as raised:
        await run_turn(config, agent="coder", prompt="go", storage=tmp_path / "storage", workdir=tmp_path / "nope")

    assert raised.value.problems == [
        "agent 'coder': shell runs in this process; set defaults.allow_shell_without_worker: true",
        f"workdir {tmp_path / 'nope'} is not an existing directory",
    ]
    assert provider.requests == []
    with pytest.raises(HeadlessConfigError, match="is not an existing directory"):
        validate_config(_config(), agent="coder", storage=tmp_path / "storage", workdir=tmp_path / "nope")


@pytest.mark.asyncio
async def test_a_disabled_plugin_is_not_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plugin entry with `enabled: false` never loads, so it needs no running MindRoom."""
    _install(monkeypatch, "hello")
    config = _config()
    config["plugins"] = [{"path": _plugin(tmp_path), "enabled": False}]
    result = await run_turn(config, agent="coder", prompt="hi", storage=tmp_path / "storage")
    assert result.completed


@pytest.mark.asyncio
async def test_default_base_dir_is_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a workdir, the tools work in the agent's workspace, as they do in Matrix."""
    provider = _install(monkeypatch, [("run_shell_command", {"args": "pwd"})], "done")
    storage = tmp_path / "storage"
    await run_turn(_config(), agent="coder", prompt="go", storage=storage)

    assert _last_tool_result(provider.requests[1]).splitlines()[-1] == str(storage / "agents" / "coder" / "workspace")
    system = _sent(provider.requests[0], "system")
    assert "agent workspace and attachments only" in system
    assert "Workdir:" not in system
    assert "skills/<skill-name>/" in system


@dataclasses.dataclass
class _ReadsSavedOutput(ScriptedProvider):
    """Read a large file, then read back the start of the saved output by the path its receipt names, or write it."""

    write_back: bool = False

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if len(self.requests) == 2:
            receipt = ast.literal_eval(_last_tool_result(request))
            path = receipt["mindroom_tool_output"]["path"]
            call = (
                ("write_file", {"path": path, "content": "x"})
                if self.write_back
                else ("read_file", {"path": path, "limit": 2})
            )
            self.steps.insert(0, [call])
        async for event in super().stream(request):
            yield event


def _saving_config(**agent: object) -> dict[str, Any]:
    """Return a config that saves any tool output over 1 KiB, so one ``read_file`` page is saved."""
    config = _config(**agent)
    config["defaults"]["tool_output_auto_save_threshold_bytes"] = 1024
    return config


def _reads_saved_output(*, write_back: bool = False) -> _ReadsSavedOutput:
    return _ReadsSavedOutput(
        steps=[
            [("run_shell_command", {"args": "seq 1 20000 > big.txt"})],
            [("read_file", {"path": "big.txt"})],
            "done",
        ],
        write_back=write_back,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("file_access", ["workspace", "unrestricted"])
async def test_saved_output_is_read_back_through_file(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_access: str,
) -> None:
    """A tool output over the save threshold stays in storage, and `file` reads it back by its receipt's path."""
    provider = _reads_saved_output()
    provider.install(monkeypatch)
    storage = tmp_path / "storage"
    await run_turn(
        _saving_config(file_access=file_access),
        agent="coder",
        prompt="go",
        storage=storage,
        workdir=workdir,
    )

    assert _last_tool_result(provider.requests[3]).splitlines()[:2] == ["1|    1| 1", "2|    2| 2"]
    assert _files(workdir) == ["big.txt"]
    (saved,) = (storage / "agents" / "coder" / "workspace" / "mindroom_tool_outputs").iterdir()
    assert saved.read_text().startswith("   1| 1\n   2| 2\n")


@pytest.mark.asyncio
async def test_saved_outputs_are_read_only_under_workspace_access(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `file_access: workspace`, `file` may read the saved outputs beside a workdir but not write them."""
    provider = _reads_saved_output(write_back=True)
    provider.install(monkeypatch)
    storage = tmp_path / "storage"
    await run_turn(_saving_config(), agent="coder", prompt="go", storage=storage, workdir=workdir)

    assert "is in the saved tool outputs directory you can only read." in _last_tool_result(provider.requests[3])
    (saved,) = (storage / "agents" / "coder" / "workspace" / "mindroom_tool_outputs").iterdir()
    assert saved.read_text().startswith("   1| 1\n   2| 2\n")


@pytest.mark.asyncio
async def test_shell_redirect_receipt_names_the_saved_file(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shell command redirected with `mindroom_output_path` in workdir mode names the file it wrote by absolute path."""
    provider = _install(
        monkeypatch,
        [("run_shell_command", {"args": "seq 1 3", "mindroom_output_path": "out.txt"})],
        "done",
    )
    storage = tmp_path / "storage"
    await run_turn(_config(), agent="coder", prompt="go", storage=storage, workdir=workdir)

    receipt = ast.literal_eval(_last_tool_result(provider.requests[1]))["mindroom_tool_output"]
    saved = storage / "agents" / "coder" / "workspace" / "mindroom_tool_outputs" / "out.txt"
    assert receipt["path"] == str(saved.resolve())
    assert saved.read_text().endswith("1\n2\n3\n")
    assert _files(workdir) == []


def test_shell_output_destination_keeps_the_workdir_flag_across_the_supervisor() -> None:
    """A worker's shell supervisor receives the destination as a payload, so the flag must survive it."""
    destination = ShellOutputDestination(workspace_root="/w", path="out.txt", max_bytes=1, tools_use_workdir=True)

    assert ShellOutputDestination.from_payload(dataclasses.asdict(destination)) == destination


@pytest.mark.parametrize("form", ["path", "absolute", "relative", "tilde", "storage", "config_dir", "workdir"])
def test_validate_config_accepts_path_forms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    """Validation accepts path spellings interchangeably, including for a config-relative plugin."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    _plugin(config_dir)
    config = _config()
    config["plugins"] = [{"path": "./plugin", "required": True}]
    validated = validate_config(config, agent="coder", **_path_options(tmp_path, monkeypatch, form))
    assert set(validated.agents) == {"coder"}


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["run_turn", "run_agent", "run_team", "session"])
@pytest.mark.parametrize("form", ["path", "relative", "tilde"])
async def test_headless_turn_accepts_path_forms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    form: str,
) -> None:
    """Each SDK turn binds the same canonical paths for its tools and runtime."""

    async def check_paths() -> None:
        context = get_detached_requester_context()
        assert context is not None
        assert context.runtime_paths.config_path == tmp_path / "cfg" / "config.yaml"
        assert context.runtime_paths.config_dir == tmp_path / "cfg"
        assert context.runtime_paths.storage_root == tmp_path / "storage"
        assert current_tool_workdir() == tmp_path

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(check_paths), *answer("done")]])})
    options = _path_options(tmp_path, monkeypatch, form)
    config = _config()
    if entrypoint == "run_turn":
        result = await run_turn(config, agent="coder", prompt="go", **options)
    elif entrypoint == "run_agent":
        result = await headless.run_agent("go", model="scripted", **options)
    elif entrypoint == "run_team":
        config["teams"] = {"crew": {"display_name": "Crew", "role": "Plan", "agents": ["coder"]}}
        result = await headless.run_team(config, team="crew", prompt="go", **options)
    else:
        async with HeadlessSession(config, agent="coder", **options) as session:
            result = await session.send("go")
    assert (result.completed, result.text) == (True, "done")


def test_validate_config_returns_the_config_or_names_every_problem(tmp_path: Path) -> None:
    """A config headless runs can serve validates to its `Config`; a refusal lists each problem, not only the first."""
    assert set(validate_config(_config(), agent="coder", storage=tmp_path / "storage").agents) == {"coder"}
    with pytest.raises(HeadlessConfigError, match="requester '' is not in administrators"):
        validate_config(_config(), agent="coder", storage=tmp_path / "storage", requester_id="")
    with pytest.raises(HeadlessConfigError) as raised:
        validate_config(_config(), agent="ghost", storage=tmp_path / "storage", requester_id="@bob:localhost")

    assert raised.value.problems == [
        "no agent named 'ghost' is configured",
        "requester '@bob:localhost' is not in administrators",
    ]


def test_validate_config_preserves_postgres_settings_without_storage() -> None:
    """Only a running invocation may override storage; preflight preserves the configured target."""
    session_storage = {
        "backend": "postgres",
        "postgres_schema": "headless_sessions",
        "expected_generation": "12345678-1234-5678-9abc-0123456789ab",
    }

    validated = validate_config(_config() | {"session_storage": session_storage}, agent="coder")

    assert validated.session_storage.model_dump(exclude_unset=True) == session_storage


# A program that imports MindRoom as a library: argv is its structlog setup, a plugin directory, and a storage.
_LIBRARY_PROGRAM = """
import sys
from pathlib import Path

import structlog

if sys.argv[1] == "structlog":
    structlog.configure(wrapper_class=structlog.stdlib.BoundLogger, logger_factory=structlog.stdlib.LoggerFactory())

from mindroom.headless import validate_config
from mindroom.logging_config import get_logger

config = {
    "administrators": ["@alice:localhost"],
    "models": {"default": {"provider": "openai", "id": "scripted"}},
    "agents": {"coder": {"display_name": "Coder"}},
    "plugins": [sys.argv[2]],
}
validate_config(config, agent="coder", storage=Path(sys.argv[3]))


def fail(extra_header):
    git_env = {"GIT_CONFIG_VALUE_0": extra_header}
    raise ValueError(f"api_key=api-secret, git failed with {', '.join(git_env)} configured")


# Only `fail`'s frame locals hold this value, which no redaction rule matches; the source lines show its name.
header = "frame-local-" + "header"
try:
    fail(header)
except ValueError:
    get_logger("mindroom.example").exception("Request failed")
get_logger("mindroom.example").info("Prompt sent")
"""


@pytest.mark.parametrize("structlog_setup", ["none", "structlog"])
def test_a_library_program_gets_warnings_on_stderr_and_nothing_on_stdout(tmp_path: Path, structlog_setup: str) -> None:
    """MindRoom's records reach stderr at WARNING and above, redacted and with one traceback, whatever structlog setup."""
    completed = subprocess.run(
        [sys.executable, "-c", _LIBRARY_PROGRAM, structlog_setup, _plugin(tmp_path), str(tmp_path / "storage")],
        capture_output=True,
        check=True,
        text=True,
        timeout=60,
    )

    assert completed.stdout == ""
    assert completed.stderr.count("Loading non-bundled plugin") == 1
    assert completed.stderr.count("Traceback (most recent call last):") == 1
    assert "git failed with GIT_CONFIG_VALUE_0 configured" in completed.stderr
    assert "api-secret" not in completed.stderr
    assert "frame-local-header" not in completed.stderr
    assert "Prompt sent" not in completed.stderr


def test_the_programs_own_structlog_loggers_keep_its_setup_after_a_headless_call(tmp_path: Path) -> None:
    """MindRoom leaves structlog configured as the program set it, so the program's own loggers render through it."""
    with structlog.testing.capture_logs() as program_records:
        program_config = structlog.get_config()
        validate_config(_config(), agent="coder", storage=tmp_path / "storage")
        structlog.get_logger("program").info("program_event")

        assert structlog.get_config() == program_config
    assert program_records == [{"event": "program_event", "log_level": "info"}]


@pytest.mark.asyncio
async def test_workdir_may_be_a_link_under_home(tmp_path: Path, workdir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A workdir given as `~/<link to a directory>` is that directory, for `file` as for `shell`."""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "link").symlink_to(workdir)
    provider = _install(
        monkeypatch,
        [("write_file", {"path": "a.txt", "content": "a"}), ("run_shell_command", {"args": "pwd"})],
        "done",
    )
    await run_turn(_config(), agent="coder", prompt="go", storage=tmp_path / "storage", workdir=Path("~/link"))

    assert _files(workdir) == ["a.txt"]
    assert _last_tool_result(provider.requests[1]).splitlines()[-1] == str(workdir.resolve())


@pytest.mark.asyncio
async def test_concurrent_turns_close_model_connections_once_after_the_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn that ends while another still runs leaves the loop's pooled model connections to the last one to end."""
    slow_streaming, fast_done = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        slow_streaming.set()
        await fast_done.wait()

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(hold), *answer("slow")], answer("fast")])})
    closes: list[bool] = []

    async def close() -> None:
        closes.append(fast_done.is_set())

    monkeypatch.setattr(headless, "aclose_model_http_client", close)
    slow_turn = asyncio.create_task(run_turn(_config(), agent="coder", prompt="slow", storage=tmp_path / "slow"))
    await asyncio.wait_for(slow_streaming.wait(), 10)
    fast = await run_turn(_config(), agent="coder", prompt="fast", storage=tmp_path / "fast")
    fast_done.set()
    slow = await slow_turn

    assert (fast.text, slow.text) == ("fast", "slow")
    assert closes == [True]


def test_a_refusal_survives_pickling() -> None:
    """A refusal pickled, as a process pool sends it from its worker, keeps its message and problems."""
    error = pickle.loads(pickle.dumps(HeadlessConfigError(["first problem", "second problem"])))  # noqa: S301

    assert (str(error), error.problems) == ("first problem; second problem", ["first problem", "second problem"])


@pytest.mark.asyncio
async def test_file_memory_runs_headless(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent's file memory reaches its prompt as it does in Matrix."""
    provider = _install(monkeypatch, "noted")
    storage = tmp_path / "storage"
    memory = storage / "agents" / "coder" / "workspace" / "MEMORY.md"
    memory.parent.mkdir(parents=True)
    memory.write_text("The user likes PINEAPPLE.\n")
    config = _config(memory_backend="file")
    config.pop("memory")
    result = await run_turn(config, agent="coder", prompt="what do I like?", storage=storage)

    assert result.completed
    assert "PINEAPPLE" in _sent(provider.requests[0])


@pytest.mark.asyncio
async def test_subagent_redirect_receipt_names_the_saved_file(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `run_subagent` answer redirected with `mindroom_output_path` beside a workdir is saved with the saved outputs."""
    call = {"agent_name": "coder", "task": "answer", "mindroom_output_path": "child.txt"}
    provider = _install(monkeypatch, [("run_subagent", call)], "the child's answer", "done")
    storage = tmp_path / "storage"
    await run_turn(_config(delegate_to=["coder"]), agent="coder", prompt="go", storage=storage, workdir=workdir)

    saved = storage / "agents" / "coder" / "workspace" / "mindroom_tool_outputs" / "child.txt"
    receipt = ast.literal_eval(_last_tool_result(provider.requests[2]))["mindroom_tool_output"]
    assert receipt["path"] == str(saved.resolve())
    assert saved.read_text().startswith("the child's answer")
    assert _files(workdir) == []


@pytest.mark.asyncio
async def test_failed_subagent_keeps_requested_output_file(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parent sees a failed direct child's error and ID, not a receipt for its requested report."""

    async def fail_child() -> None:
        message = "Could not generate the report."
        raise ProviderError(message, provider="Synthetic")

    call = tool_call(
        "run_subagent",
        "report",
        agent_name="coder",
        task="Write report",
        mindroom_output_path="report.txt",
    )
    model = ScriptedModel([calls(call), [Await(fail_child)], answer("done")])
    install_model_providers(monkeypatch, {"default": model})
    storage = tmp_path / "storage"
    report = storage / "agents" / "coder" / "workspace" / "mindroom_tool_outputs" / "report.txt"
    report.parent.mkdir(parents=True)
    report.write_text("existing report")

    result = await run_turn(
        _config(delegate_to=["coder"]),
        agent="coder",
        prompt="go",
        storage=storage,
        workdir=workdir,
    )

    assert result.completed
    assert report.read_text() == "existing report"
    [reply] = [message for message in model.requests[-1].messages if message.role == "tool"]
    assert reply.tool_call_error is True
    assert "Could not generate the report." in str(reply.content)
    assert "Subagent ID: " in str(reply.content)


_PROFILE = "---\ndescription: A helper\n---\nYou are HELPER-PROFILE.\n"


@dataclasses.dataclass
class _FollowsTheWorkspacePath(ScriptedProvider):
    """Save a profile at the workspace the prompt names, run it, and read the child's record the receipt names.

    Without a workspace path in the prompt, the profile path stays relative, as the profile description reads.
    """

    root: str = ""

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if not self.requests:
            found = re.search(r"Your workspace, [^`]* is `([^`]+)`", _sent(request, "system"))
            self.root = f"{found.group(1)}/" if found else ""
            path = f"{self.root}subagents/helper.md"
            self.steps = [[("write_file", {"path": path, "content": _PROFILE})], *self.steps]
        if len(self.requests) == 3:
            record = re.search(r"record: (?:\w+:)?(\S+)", json.loads(_last_tool_result(request))["receipt"])
            self.steps.insert(0, [("read_file", {"path": f"{record.group(1) if record else ''}/run.json"})])
        async for event in super().stream(request):
            yield event


@pytest.mark.asyncio
async def test_a_profile_and_a_record_are_found_where_the_prompt_says(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Beside a workdir the prompt names the workspace, so a profile `file` saves there runs and its record reads."""
    provider = _FollowsTheWorkspacePath(steps=[[("run_subagent", {"task": "go", "profile": "helper"})], "ran", "done"])
    provider.install(monkeypatch)
    storage = tmp_path / "storage"
    config = _config(delegate_to=["coder"], file_access="unrestricted")
    await run_turn(config, agent="coder", prompt="go", storage=storage, workdir=workdir)

    assert provider.root == f"{storage.resolve() / 'agents' / 'coder' / 'workspace'}/"
    assert "You are HELPER-PROFILE." in _sent(provider.requests[2], "system")
    assert json.loads(_last_tool_result(provider.requests[3]))["result"] == "ran"
    assert json.loads(_unnumbered(_last_tool_result(provider.requests[4])))["status"] == "completed"
    assert _files(workdir) == []


@pytest.mark.asyncio
async def test_a_profile_the_shell_writes_to_its_workspace_variable_runs_beside_a_workdir(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Beside a workdir, the shell is described as running there, and `$MINDROOM_AGENT_WORKSPACE` names the workspace."""
    command = (
        'pwd; echo "$MINDROOM_AGENT_WORKSPACE"; mkdir -p "$MINDROOM_AGENT_WORKSPACE/subagents"; '
        f'printf %s {shlex.quote(_PROFILE)} > "$MINDROOM_AGENT_WORKSPACE/subagents/helper.md"'
    )
    provider = _install(
        monkeypatch,
        [("run_shell_command", {"args": command})],
        [("run_subagent", {"task": "go", "profile": "helper"})],
        "ran",
        "done",
    )
    storage = tmp_path / "storage"
    await run_turn(_config(delegate_to=["coder"]), agent="coder", prompt="go", storage=storage, workdir=workdir)

    (shell,) = (tool for tool in provider.requests[0].tools if tool.name == "run_shell_command")
    assert "The command runs in the workdir as its working directory" in shell.description
    assert "runs in your agent workspace" not in shell.description
    workspace = storage.resolve() / "agents" / "coder" / "workspace"
    assert _last_tool_result(provider.requests[1]).splitlines()[-2:] == [str(workdir.resolve()), str(workspace)]
    assert "You are HELPER-PROFILE." in _sent(provider.requests[2], "system")
    assert json.loads(_last_tool_result(provider.requests[3]))["result"] == "ran"
    assert _files(workdir) == []


@dataclasses.dataclass
class _ReadsTheReceiptRecord(ScriptedProvider):
    """Delegate, then read the child's record where the receipt names it, as a model would."""

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if len(self.requests) == 2:
            record = re.search(r"record: (?:\w+:)?(\S+)", json.loads(_last_tool_result(request))["receipt"])
            self.steps.insert(0, [("read_file", {"path": f"{record.group(1) if record else ''}/run.json"})])
        async for event in super().stream(request):
            yield event


@pytest.mark.asyncio
async def test_another_agents_record_is_found_where_the_receipt_says(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Beside a workdir, a receipt names another agent's record by its path in that agent's workspace."""
    provider = _ReadsTheReceiptRecord(
        steps=[[("run_subagent", {"agent_name": "helper", "task": "go"})], "helped", "done"],
    )
    provider.install(monkeypatch)
    config = _config(delegate_to=["helper"], file_access="unrestricted")
    config["agents"]["helper"] = {"display_name": "Helper"}
    await run_turn(config, agent="coder", prompt="go", storage=tmp_path / "storage", workdir=workdir)

    assert json.loads(_unnumbered(_last_tool_result(provider.requests[3])))["status"] == "completed"
    assert _files(workdir) == []


@pytest.mark.asyncio
async def test_the_prompt_says_where_the_tools_work_beside_a_workdir(
    tmp_path: Path,
    workdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """File access names the workdir for `filesystem`, and output paths are relative to the saved outputs."""
    provider = _install(monkeypatch, "done")
    await run_turn(_config(), agent="coder", prompt="go", storage=tmp_path / "storage", workdir=workdir)

    system = _sent(provider.requests[0], "system")
    assert "(`filesystem`: the workdir and your saved tool outputs, read-only outside the workdir;" in system
    assert f"- Workdir: `{workdir}`, where `shell` runs and `filesystem` resolves relative paths; " in system
    assert "code that `python` runs uses this process's current directory, so give it absolute paths." in system
    by_name = {tool.name: tool for tool in provider.requests[0].tools}
    assert "mindroom_output_path" not in by_name["write_file"].parameters["properties"]
    grep_output_path = by_name["grep"].parameters["properties"]["mindroom_output_path"]
    assert "default" not in grep_output_path
    assert grep_output_path["description"].startswith("Optional path under saved tool outputs dir:")


@pytest.mark.asyncio
async def test_the_identity_names_no_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A headless agent is told it answers a program, not that the OpenAI-compatible API exposes it."""
    provider = _install(monkeypatch, "done")
    await run_turn(_config(), agent="coder", prompt="go", storage=tmp_path / "storage")

    system = _sent(provider.requests[0], "system")
    assert "You are Coder, the MindRoom agent `coder`, answering a prompt from another program." in system
    assert "OpenAI-compatible" not in system


@pytest.mark.asyncio
async def test_an_authored_matrix_identity_still_opens_the_headless_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operator's own Matrix identity prompt still applies headless, without a Matrix ID or an API to name."""
    provider = _install(monkeypatch, "done")
    config = _config()
    template = "I am {display_name} ({matrix_id}).\n{openai_compat_history_guidance}"
    config["prompts"] = {"AGENT_IDENTITY_CONTEXT_TEMPLATE": template}
    await run_turn(config, agent="coder", prompt="go", storage=tmp_path / "storage")

    system = _sent(provider.requests[0], "system")
    assert "I am Coder (not available in a headless run)." in system
    assert "You are Coder, the MindRoom agent `coder`, answering a prompt from another program." in system
    assert "OpenAI-compatible" not in system
    assert "`role: body`" not in system


@pytest.mark.asyncio
async def test_a_missing_provider_key_names_the_variable_and_the_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no dashboard to open, the reply names the key's variable and the `.env` file that may hold it."""

    async def no_key() -> None:
        error = missing_api_key_error("OPENAI_API_KEY", provider="OpenAI")
        raise error

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(no_key)]])})
    storage = tmp_path / "storage"
    result = await run_turn(_config(), agent="coder", prompt="go", storage=storage)

    assert result.failed
    assert result.text == (
        "🔑 No AI provider key is set up yet, so I can't reply. "
        "OPENAI_API_KEY not set. Please set the OPENAI_API_KEY environment variable. "
        f"A `.env` file at {storage.resolve() / '.env'} works too."
    )


# A model on each route that sends a run's request headers, with headers its config authors under the names they set.
# Authored in other letter cases than the callback's names, which still name the same headers.
_AUTHORED_HEADERS = {"X-Run": "authored", "x-static": "kept"}
_AUTHORED_EXTRA_HEADERS = {"X-Depth": "authored", "x-extra": "kept"}
_OPENAI_ROUTE = {
    "provider": "openai",
    "id": "gpt-6-astra",
    "api_key": "test-key",
    "extra_kwargs": {
        "base_url": "https://gateway.example/v1",
        "default_headers": _AUTHORED_HEADERS,
        "extra_headers": _AUTHORED_EXTRA_HEADERS,
    },
}
_HEADER_ROUTES: dict[str, dict[str, Any]] = {
    "chat": {**_OPENAI_ROUTE, "api": "chat_completions"},
    "responses": {**_OPENAI_ROUTE, "api": "responses"},
    "anthropic": {
        "provider": "anthropic",
        "id": "claude-sonnet-5-6",
        "api_key": "test-key",
        "extra_kwargs": {
            "base_url": "https://gateway.example",
            "default_headers": _AUTHORED_HEADERS,
            "request_params": {"extra_headers": _AUTHORED_EXTRA_HEADERS},
        },
    },
}
_SUMMARY_PROMPT_MARKER = "durable conversation handoff summary"

type _Reply = str | tuple[str, dict[str, object]]


def _wire_reply(route: str, reply: _Reply, number: int) -> httpx.Response:
    """Return ``reply``, a text or one tool call, as ``route`` streams it; ``number`` keeps its IDs unique in the turn."""
    text, call = (reply, None) if isinstance(reply, str) else ("", reply)
    if route == "chat":
        message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if call is not None:
            message["tool_calls"] = [tool_call(call[0], f"call_{number}", **call[1])]
        choice = {"index": 0, "message": message, "finish_reason": "stop" if call is None else "tool_calls"}
        usage = {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}
        body = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-6-astra"}
        return streamed_reply({**body, "choices": [choice], "usage": usage})
    if route == "responses":
        item = (
            {
                "id": f"msg_{number}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
            if call is None
            else {
                "id": f"fc_{number}",
                "type": "function_call",
                "call_id": f"call_{number}",
                "name": call[0],
                "arguments": json.dumps(call[1]),
                "status": "completed",
            }
        )
        usage = {"input_tokens": 40, "output_tokens": 9, "total_tokens": 49}
        body = {"id": f"resp_{number}", "object": "response", "created_at": 1, "model": "gpt-6-astra"}
        return streamed_reply({**body, "status": "completed", "output": [item], "usage": usage})
    block = (
        {"type": "text", "text": text}
        if call is None
        else {"type": "tool_use", "id": f"toolu_{number}", "name": call[0], "input": call[1]}
    )
    stop_reason = "end_turn" if call is None else "tool_use"
    message = claude_message([block], stop_reason=stop_reason, usage={"input_tokens": 40, "output_tokens": 9})
    message["id"] = f"msg_{number}"
    return streamed_reply(message)


def _model_server(monkeypatch: pytest.MonkeyPatch, route: str, *replies: _Reply | Callable[[str], _Reply]) -> Wire:
    """Answer the turn's model requests on ``route`` with ``replies`` in order, and a summary request with a summary.

    A callable reply is called with the request's body. The returned wire records every request sent.
    """
    pending = list(replies)

    def respond(request: httpx2.Request) -> httpx.Response:
        body = request.content.decode()
        reply = formatted_summary("the summary") if _SUMMARY_PROMPT_MARKER in body else pending.pop(0)
        return _wire_reply(route, reply if isinstance(reply, str | tuple) else reply(body), len(wire.requests))

    wire = Wire(respond)
    monkeypatch.setattr(model_http_client, "_loop_client", lambda: wire.client)
    return wire


@pytest.mark.asyncio
async def test_a_headless_cutoff_on_the_last_model_request_is_a_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty cutoff must fail the reply when there is no request left to correct it."""
    cutoff = TurnCompleted(
        message=Message(role="assistant", reasoning_content="Thinking..."),
        stop_reason="output_limit",
    )
    model = ScriptedModel([[cutoff]])
    install_model_providers(monkeypatch, {"default": model})

    async with HeadlessSession(_config(), agent="coder", storage=tmp_path / "storage", workdir=tmp_path) as session:
        result = await session.send("Check the result.", max_model_calls=1)

    assert result.failed
    assert not result.completed
    assert result.stop_reason == "error"
    assert result.model_calls == len(model.requests) == 1
    assert result.error is not None
    assert "while reasoning" in result.error.message
    assert result.run_metadata["io.mindroom.ai_run"]["error"]["code"] == "output_limit"


@pytest.mark.asyncio
async def test_a_headless_failure_replays_the_exact_claude_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error after a corrective request keeps that request's wire prefix, including its earlier signed thought."""
    completed_call = claude_message(
        [
            {"type": "thinking", "thinking": "Check first.", "signature": "test-signature"},
            {"type": "tool_use", "id": "toolu_check", "name": "run_shell_command", "input": {"args": "printf ready"}},
        ],
        stop_reason="tool_use",
    )
    cut_off = claude_message(
        [
            {"type": "thinking", "thinking": "Too long.", "signature": "discarded-signature"},
        ],
        stop_reason="max_tokens",
    )
    failed = sse_response(
        [
            {"type": "message_start", "message": claude_message([]) | {"stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Still checking."}},
            {"type": "error", "error": {"type": "api_error", "message": "Server failed"}},
        ],
        named=True,
    )
    wire = Wire(
        streamed_reply(completed_call),
        streamed_reply(cut_off),
        failed,
        _wire_reply("anthropic", "Continued.", 4),
    )
    monkeypatch.setattr(model_http_client, "_loop_client", lambda: wire.client)
    config = _config()
    model = _HEADER_ROUTES["anthropic"]
    # Cache breakpoint placement changes with the request; compare the wire prompt without those hints.
    config["models"]["default"] = {
        **model,
        "extra_kwargs": {**model["extra_kwargs"], "cache_system_prompt": False},
    }

    async with HeadlessSession(config, agent="coder", storage=tmp_path / "storage", workdir=tmp_path) as session:
        first = await session.send("Check the result.")
        second = await session.send("Continue.")

    assert first.failed
    assert not first.completed
    assert first.stop_reason == "error"
    assert first.run_metadata["io.mindroom.ai_run"]["status"] == "error"
    assert first.run_metadata["io.mindroom.ai_run"]["usage"]["input_tokens"] == 120
    assert first.error is not None
    assert first.error.type == "provider_unavailable"
    assert second.text == "Continued."
    assert len(wire.requests) == 4
    sent, replayed = wire.body(2)["messages"], wire.body(3)["messages"]
    assert "test-signature" in json.dumps(sent)
    assert "discarded-signature" not in json.dumps(sent)
    assert "Keep reasoning brief" in json.dumps(sent)
    assert json.dumps(replayed[: len(sent)]) == json.dumps(sent)
    assert [turn["role"] for turn in replayed[len(sent) :]] == ["assistant", "user"]
    assert FAILED_TURN_NOTE in json.dumps(replayed[-2])


def _continue_first_subagent(body: str) -> _Reply:
    """Continue the subagent whose receipt the lead's request holds."""
    match = re.search(r"Subagent ID: (\w+)", body)
    assert match is not None
    return ("continue_subagent", {"subagent_id": match[1], "message": "once more"})


def _header_config(route: str, **model: object) -> dict[str, Any]:
    """The lead `coder` delegates to `helper`, which delegates back, on a model served on ``route``."""
    config = _config(delegate_to=["helper"])
    config["models"] = {"default": {**_HEADER_ROUTES[route], **model}}
    config["agents"]["helper"] = {"display_name": "Helper", "tools": ["shell"], "delegate_to": ["coder"]}
    return config


def _run_headers(run: HeadlessRun) -> dict[str, str]:
    return {
        "x-agent": run.agent_name,
        "x-run": run.subagent_id or "lead",
        "x-parent": run.parent_subagent_id or "-",
        "x-depth": str(run.depth),
    }


def _sent_run(request: httpx2.Request) -> tuple[str, ...]:
    return tuple(request.headers[name] for name in ("x-agent", "x-run", "x-parent", "x-depth"))


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _HEADER_ROUTES)
async def test_request_headers_follow_the_run(route: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each model request carries the headers of the run that sent it, over the ones the model's config authors.

    The lead's subagent runs a nested one, and the lead's follow-up to its subagent keeps that subagent's ID.
    """
    wire = _model_server(
        monkeypatch,
        route,
        ("run_subagent", {"agent_name": "helper", "task": "plan it"}),
        ("run_subagent", {"agent_name": "coder", "task": "check it"}),
        "checked",
        "planned",
        _continue_first_subagent,
        "planned again",
        "done",
    )
    result = await run_turn(
        _header_config(route),
        agent="coder",
        prompt="go",
        storage=tmp_path / "storage",
        request_headers=_run_headers,
    )

    assert result.text == "done"
    runs = [_sent_run(request) for request in wire.requests]
    child_id, nested_id = runs[1][1], runs[2][1]
    lead, child, nested = (
        ("coder", "lead", "-", "0"),
        ("helper", child_id, "-", "1"),
        ("coder", nested_id, child_id, "2"),
    )
    assert len({"lead", child_id, nested_id}) == 3
    assert runs == [lead, child, nested, child, lead, child, lead]
    assert {(request.headers["x-static"], request.headers["x-extra"]) for request in wire.requests} == {
        ("kept", "kept"),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_headless_gateway_headers_do_not_reach_memory_extraction(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool add sends the chat credential only to the chat gateway, not the separate extractor."""
    config = _config(tools=["memory"])
    config["models"]["default"] = _HEADER_ROUTES["chat"]
    config["memory"] = {
        "backend": "vector",
        "llm": {
            "provider": provider,
            "config": {"api_key": "test-extraction", f"{provider}_base_url": "https://extraction.example"},
        },
    }

    def respond(request: httpx2.Request) -> httpx.Response:
        if request.url.host == "extraction.example":
            route = "chat" if provider == "openai" else "anthropic"
            return _wire_reply(route, '{"memory":[{"text":"The launch is Friday."}]}', 2)
        if len(wire.requests) == 1:
            return _wire_reply("chat", ("memory", {"action": "add", "content": "The launch is Friday."}), 1)
        return _wire_reply("chat", "done", 3)

    wire = Wire(respond)
    monkeypatch.setattr(model_http_client, "_loop_client", lambda: wire.client)
    monkeypatch.setattr("mindroom.memory.config.create_configured_embedder", lambda *_a, **_kw: TestMemoryEmbedder())
    async with wire.client:
        result = await run_turn(
            config,
            agent="coder",
            prompt="Remember the launch date.",
            storage=tmp_path / "storage",
            request_headers=lambda _: {"Authorization": "Bearer test-gateway", "X-Run": "headless"},
        )

    assert result.text == "done"
    first, extraction, last = wire.requests
    assert [request.url.host for request in (first, extraction, last)] == [
        "gateway.example",
        "extraction.example",
        "gateway.example",
    ]
    for request in (first, last):
        assert request.headers["Authorization"] == "Bearer test-gateway"
        assert request.headers["X-Run"] == "headless"
    assert "Memorized: The launch is Friday." in last.content.decode()
    if provider == "openai":
        assert extraction.headers["Authorization"] == "Bearer test-extraction"
    else:
        assert extraction.headers.get("Authorization") is None
        assert extraction.headers["X-Api-Key"] == "test-extraction"
    assert "X-Run" not in extraction.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("route", _HEADER_ROUTES)
async def test_requests_carry_the_authored_headers_without_request_headers(
    route: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a callback, a request carries the headers the model's config authors, not an earlier turn's callback ones."""
    wire = _model_server(monkeypatch, route, "done", "done")
    config = _header_config(route)
    await run_turn(config, agent="coder", prompt="go", storage=tmp_path / "storage", request_headers=_run_headers)
    await run_turn(config, agent="coder", prompt="go", storage=tmp_path / "storage")

    request = wire.requests[-1]
    assert {name: request.headers.get(name) for name in ("x-run", "x-static", "x-depth", "x-extra", "x-agent")} == {
        "x-run": "authored",
        "x-static": "kept",
        "x-depth": "authored",
        "x-extra": "kept",
        "x-agent": None,
    }


@pytest.mark.asyncio
async def test_gemini_headless_headers_overlay_client_and_generation_options(tmp_path: Path) -> None:
    """A bound turn overrides both authored layers without changing the unbound turn's headers."""
    wire = Wire(lambda _: sse_response([gemini_chunk({"text": "done"}, finish=True)]))
    async with httpx.AsyncClient(transport=wire.transport) as client:
        config = _config()
        config["models"]["default"] = {
            **FAMILIES["gemini"].config,
            "extra_kwargs": {
                "client_params": {
                    "http_options": {
                        "httpx_async_client": client,
                        "headers": {"X-Run": "client", "x-static": "kept"},
                    },
                },
                "generation_config": {"http_options": {"headers": {"x-dropped": "old"}}},
                "generative_model_kwargs": {"httpOptions": {"headers": {"x-RUN": "authored", "X-Extra": "kept"}}},
            },
        }
        storage = tmp_path / "storage"
        bound = await run_turn(config, agent="coder", prompt="go", storage=storage, request_headers=_run_headers)
        unbound = await run_turn(config, agent="coder", prompt="go", storage=storage)
    assert bound.text == unbound.text == "done"
    assert [request.headers.get_list("x-run") for request in wire.requests] == [["lead"], ["authored"]]
    assert [request.headers.get("x-agent") for request in wire.requests] == ["coder", None]
    for request in wire.requests:
        assert (request.headers["x-static"], request.headers["x-extra"]) == ("kept", "kept")
        assert "x-dropped" not in request.headers


@pytest.mark.asyncio
async def test_compaction_request_carries_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A subagent that calls compact_context sends its mid-turn summary request with that subagent's headers."""
    wire = _model_server(
        monkeypatch,
        "chat",
        ("run_subagent", {"agent_name": "helper", "task": "plan it"}),
        ("compact_context", {}),
        "planned",
        _continue_first_subagent,
        "planned again",
        "done",
    )
    config = _header_config("chat", context_window=200_000)
    config["agents"]["helper"]["tools"] = ["compact_context"]
    await run_turn(config, agent="coder", prompt="go", storage=tmp_path / "storage", request_headers=_run_headers)

    runs = [_sent_run(request) for request in wire.requests]
    summaries = [
        index for index, request in enumerate(wire.requests) if _SUMMARY_PROMPT_MARKER in request.content.decode()
    ]
    child_id = runs[1][1]
    assert child_id != "lead"
    # Compaction runs immediately mid-turn inside the subagent's turn and does not re-run on the follow-up.
    assert summaries == [2]
    assert runs[2] == ("helper", child_id, "-", "1")


@pytest.mark.asyncio
async def test_headers_not_sent_to_other_hosts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A media URL the route does not send is downloaded without the run's headers, which only the model request reads."""
    public_dns(monkeypatch)
    monkeypatch.setattr(model_proxy, "get_environment_proxies", dict)
    monkeypatch.setattr(model_http_client, "_loop_client", lambda: pytest.fail("Unexpected use of the model client"))
    media_url = "https://media.example/report.pdf"
    media_requests = serve_routes(
        monkeypatch,
        {media_url: httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF-1.4\n%%EOF\n")},
    )
    family = FAMILIES["openai_chat"]
    wire = Wire(family.reply())
    headers = Mock(return_value={"x-run": "lead"})
    file = File(url=media_url)
    with bind_request_headers(headers):
        await complete(
            pipeline_provider(family.adapter(tmp_path, wire)),
            ModelRequest(messages=[Message(role="user", content="Read it.", files=[file])]),
        )

    (download,) = media_requests
    assert (download.url.host, download.headers.get("x-run")) == ("media.example", None)
    assert [request.headers.get("x-run") for request in wire.requests] == ["lead"]
    headers.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("output", ["valid", "invalid", "partial"])
async def test_structured_reply_at_the_cost_cap(monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    """An accepted final answer still needs validation; a tool-batch cutoff is not a final answer."""
    config = _config()
    config["models"]["default"] = priced_model()
    text = '{"count":2}' if output == "valid" else '{"count":"draft"}'
    metrics = usage(100_000, 0)
    turn = (
        calls(tool_call("run_shell_command", "work", args="echo 2"), content=text, metrics=metrics)
        if output == "partial"
        else answer(text, metrics)
    )
    model = ScriptedModel([turn], identity=ModelIdentity(id="scripted", provider="OpenAI"))
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(config, agent="coder", prompt="Count", max_cost_usd=0.1, schema=COUNT_SCHEMA)

    assert result.text == text
    assert result.model_calls == 1
    if output == "invalid":
        assert (result.failed, result.completed, result.stop_reason) == (True, False, "error")
        assert result.error is not None
        assert result.error.type == "invalid_structured_output"
        assert result.parsed is None
    else:
        assert (result.completed, result.stop_reason) == (True, "max_cost_usd")
        assert result.parsed == ({"count": 2} if output == "valid" else None)


@pytest.mark.asyncio
async def test_structured_reply_at_cost_cap_ignores_earlier_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    """At the cost cap, parse the final answer without losing the earlier streamed text."""
    config = _config()
    config["models"]["default"] = priced_model()
    draft = '```json\n{"count": 1}\n```'
    final = '{"count": 2}'
    metrics = usage(50_000, 0)
    model = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "work", args="echo 2"), content=draft, metrics=metrics),
            answer(final, metrics),
        ],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": model})
    result = await run_turn(config, agent="coder", prompt="Count", max_cost_usd=0.1, schema=COUNT_SCHEMA)

    assert (result.stop_reason, result.model_calls, result.tool_calls) == ("max_cost_usd", 2, 1)
    assert result.parsed == {"count": 2}
    assert result.text == f"{draft}\n\n{final}"


@pytest.mark.asyncio
async def test_parallel_subagents_stop_at_the_child_pool_and_leave_root_synthesis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent siblings get tool-free wrap-ups; a follow-up cannot run after spending their pool."""
    config = _config(delegate_to=["a", "b"])
    config["models"] = {"default": priced_model(), "a": priced_model("a"), "b": priced_model("b")}
    config["agents"].update({name: {"display_name": name, "model": name, "tools": ["shell"]} for name in ("a", "b")})
    marker = tmp_path / "wrap-up-tool-ran"
    meet = asyncio.Barrier(2)
    left_wrap = asyncio.Event()

    async def siblings_admitted() -> None:
        async with asyncio.timeout(5):
            await meet.wait()

    async def left_wrapping() -> None:
        left_wrap.set()

    left = ScriptedModel(
        [
            [
                Await(siblings_admitted),
                *calls(tool_call("run_shell_command", "left", args="printf left"), metrics=usage(380_000, 0)),
            ],
            [
                Await(left_wrapping),
                *calls(
                    tool_call("run_shell_command", "wrap", args=f"echo ran > {shlex.quote(str(marker))}"),
                    content="left partial",
                    metrics=usage(40_000, 0),
                ),
            ],
        ],
        identity=ModelIdentity(id="a", provider="OpenAI"),
    )
    right = ScriptedModel(
        [
            [
                Await(siblings_admitted),
                Await(left_wrap.wait),
                # Even before left's wrap-up is charged, the siblings have spent their shared pool.
                *calls(tool_call("run_shell_command", "right", args="printf right"), metrics=usage(380_000, 0)),
            ],
            answer("right partial", usage(10_000, 0)),
        ],
        identity=ModelIdentity(id="b", provider="OpenAI"),
    )
    lead = ScriptedModel(
        [
            calls(
                *(
                    tool_call("run_subagent", name, agent_name=name, task="Investigate", title="Investigate task")
                    for name in ("a", "b")
                ),
                metrics=usage(20_000, 0),
            ),
            calls(tool_call("continue_subagent", "follow", subagent_id="a" * 32, message="More")),
            answer("Combined findings", usage(100_000, 0)),
        ],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "a": left, "b": right})

    result = await run_turn(config, agent="coder", prompt="Investigate", max_cost_usd=1)

    assert (result.stop_reason, result.text) == ("completed", "Combined findings")
    assert len(left.requests) == len(right.requests) == 2
    assert "run_shell_command" in offered_tools(left.requests[0])
    assert not marker.exists()
    for request in (left.requests[1], right.requests[1]):
        assert not request.tools
        assert "synthesize your partial findings" in _sent(request, "user")
    assert "left partial" in _sent(lead.requests[1], "tool")
    refusal = json.loads(_last_tool_result(lead.requests[-1]))["budget_stopped"]
    assert refusal["limiting_scope"] == "child_pool"
    assert refusal["can_admit_children"] is False
    assert "guidance" not in refusal
    status = result.run_metadata["run_cost_budget"]
    assert status["child_spend_usd"] == pytest.approx(0.81)
    assert status["run_spend_usd"] == pytest.approx(0.93)


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone_child", [False, True])
async def test_child_request_is_charged_before_grandchild_admission(
    monkeypatch: pytest.MonkeyPatch,
    standalone_child: bool,
) -> None:
    """A completed request cannot spend the pool and then start another agent from its tool batch."""
    config = _config(delegate_to=["child"])
    config["models"] = {name: priced_model(name) for name in ("default", "child", "grandchild")}
    config["agents"].update(
        child={"display_name": "Child", "model": "child", "delegate_to": ["grandchild"]},
        grandchild={"display_name": "Grandchild", "model": "grandchild"},
    )
    lead = ScriptedModel(
        [
            calls(
                tool_call(
                    "run_subagent",
                    "child",
                    agent_name="child",
                    task="Look",
                    max_cost_usd=0.1 if standalone_child else None,
                ),
                metrics=usage(50_000, 0),
            ),
            answer("Synthesized", usage(30_000, 0)),
        ],
        identity=ModelIdentity(id="default", provider="OpenAI"),
    )
    child = ScriptedModel(
        [
            calls(
                tool_call("run_subagent", "grandchild", agent_name="grandchild", task="Look"),
                metrics=usage(110_000 if standalone_child else 800_000, 0),
            ),
            answer("Partial findings"),
        ],
        identity=ModelIdentity(id="child", provider="OpenAI"),
    )
    grandchild = ScriptedModel(
        [answer("Grandchild answer", usage(200_000, 0))],
        identity=ModelIdentity(id="grandchild", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "child": child, "grandchild": grandchild})

    result = await run_turn(config, agent="coder", prompt="Go", max_cost_usd=None if standalone_child else 1)

    assert not grandchild.requests
    assert (result.stop_reason, result.text) == ("completed", "Synthesized")
    if standalone_child:
        assert len(child.requests) == 1
        assert json.loads(_last_tool_result(lead.requests[-1]))["budget_stopped"]["child_spend_usd"] == pytest.approx(
            0.11,
        )
        return
    refusal = json.loads(_last_tool_result(child.requests[-1]))["budget_stopped"]
    assert refusal["child_spend_usd"] == pytest.approx(0.8)
    assert refusal["run_remaining_usd"] == pytest.approx(0.15)
    assert refusal["limiting_scope"] == "child_pool"


@pytest.mark.asyncio
@pytest.mark.parametrize(("tokens", "wraps"), [(95_000, True), (100_000, False)])
@pytest.mark.parametrize("lead_limit", [None, 1.0], ids=["standalone", "shared"])
@pytest.mark.parametrize("follow_up", [False, True], ids=["fresh", "follow-up"])
async def test_standalone_child_wraps_only_below_its_hard_cap(
    monkeypatch: pytest.MonkeyPatch,
    tokens: int,
    wraps: bool,
    lead_limit: float | None,
    follow_up: bool,
) -> None:
    """An uncapped lead's $0.10 child can synthesize tool-free at $0.095 but cannot request again at $0.10."""
    config = _config(delegate_to=["coder"])
    config["models"]["worker"] = priced_model("worker")
    lead = ScriptedModel(
        [calls(tool_call("run_subagent", "child", task="Look", model="worker", max_cost_usd=0.10)), answer("Done")],
        identity=ModelIdentity(id="default", provider="OpenAI"),
    )
    worker = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "probe", args="echo probe"), metrics=usage(tokens, 0)),
            answer("Partial", usage(3_000, 0)),
        ],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})

    async with HeadlessSession(config, agent="coder", max_cost_usd=lead_limit) as session:
        if follow_up:
            lead.turns[:] = [calls(tool_call("run_subagent", "first", task="Start", model="worker")), answer("Started")]
            worker.turns.insert(0, answer("Initial answer"))
            assert (await session.send("Start")).text == "Started"
            function, args = _continue_first_subagent(_last_tool_result(lead.requests[-1]))
            lead.turns[:] = [calls(tool_call(function, "child", **args, max_cost_usd=0.10)), answer("Done")]
        assert (await session.send("Look")).text == "Done"

    assert [bool(request.tools) for request in worker.requests[int(follow_up) :]] == (
        [True, False] if wraps else [True]
    )
    report = json.loads(_last_tool_result(lead.requests[-1]))
    stop = report["budget_stopped"]
    assert stop["limiting_scope"] == "explicit_cap"
    assert stop["explicit_cap_usd"] == 0.10
    assert stop["explicit_spend_usd"] == pytest.approx(tokens / 1_000_000)
    assert stop["explicit_remaining_usd"] == pytest.approx(max(0, 0.10 - tokens / 1_000_000))
    assert stop["can_admit_children"] is True
    settled = (tokens + (3_000 if wraps else 0)) / 1_000_000
    assert stop["child_spend_usd"] == pytest.approx(settled)
    if lead_limit is None:
        assert stop["child_remaining_usd"] is None
        assert not {"run_cap_usd", "run_spend_usd", "run_remaining_usd", "child_pool_cap_usd"} & stop.keys()
    else:
        assert stop["run_cap_usd"] == lead_limit
        assert stop["run_spend_usd"] == pytest.approx(settled)
        assert stop["run_remaining_usd"] == pytest.approx(lead_limit - settled)
        assert stop["child_remaining_usd"] == pytest.approx(0.75 * lead_limit - settled)
    assert ("Partial" in report["result"]) is wraps


@pytest.mark.asyncio
async def test_session_and_per_send_cost_limits_both_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    """The final text is kept at the cap, and a spent session cannot launch another model request."""
    model = ScriptedModel(
        [answer("First", usage(200_000, 0)), answer("Second", usage(300_000, 0))],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession.from_agent(model=priced_model(), max_cost_usd=0.5) as session:
        first = await session.send("First", max_cost_usd=0.1)
        second = await session.send("Second", max_cost_usd=1)
        stopped = await session.send("Do not start")

    assert (first.text, first.stop_reason) == ("First", "max_cost_usd")
    assert (second.text, second.stop_reason) == ("Second", "max_cost_usd")
    assert (stopped.stop_reason, stopped.model_calls) == ("max_cost_usd", 0)
    assert stopped.run_metadata["run_cost_budget"]["run_spend_usd"] == pytest.approx(0.5)
    assert len(model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_fraction", "send_limit", "send_fraction"),
    [(0.75, None, 0.1), (0.1, None, 1.0), (0.75, 10, 0.1)],
)
async def test_send_fraction_applies_under_the_session_cap(
    monkeypatch: pytest.MonkeyPatch,
    session_fraction: float,
    send_limit: float | None,
    send_fraction: float,
) -> None:
    """A send can tighten the child reserve, but neither a larger cap nor a larger fraction loosens it."""
    config = _config(delegate_to=["coder"])
    config["models"]["default"] = priced_model()
    model = ScriptedModel(
        [
            calls(tool_call("run_subagent", "child", task="Look")),
            calls(tool_call("run_shell_command", "work", args="echo work"), metrics=usage(250_000, 0)),
            answer("Child findings"),
            answer("Final synthesis"),
        ],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession(
        config,
        agent="coder",
        max_cost_usd=1,
        child_budget_fraction=session_fraction,
    ) as session:
        result = await session.send("Go", max_cost_usd=send_limit, child_budget_fraction=send_fraction)

    assert not model.requests[2].tools
    assert result.text == "Final synthesis"
    assert "budget_stopped" in _last_tool_result(model.requests[-1])


@pytest.mark.asyncio
async def test_unpriced_model_warns_and_reports_unknown_spend(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A budget does not crash unpriced mock models or report their cost as known."""
    _install(monkeypatch, "Unpriced answer")
    result = await run_turn(_config(), agent="coder", prompt="Hi", max_cost_usd=1)
    assert result.text == "Unpriced answer"
    assert result.run_metadata["run_cost_budget"]["cost_unknown"] is True
    assert "headless_cost_budget_unpriced_model" in caplog.text


@pytest.mark.asyncio
async def test_headless_session_uses_the_supplied_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Passing a ledger shares its cap and fraction; an already expired wall window remains advisory."""
    budget = RunCostBudget(1, 0.35)
    wall = WallTimeBudget(time.monotonic() - 2, 1)
    with pytest.raises(ValueError, match="either max_cost_usd or cost_budget"):
        HeadlessSession.from_agent(model=priced_model(), max_cost_usd=1, cost_budget=budget)

    async def check_scope() -> None:
        assert current_run_cost_budget() is budget
        assert current_wall_time_budget() is wall

    model = ScriptedModel(
        [[Await(check_scope), *answer("Done")]],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": model})
    async with HeadlessSession.from_agent(model=priced_model(), cost_budget=budget, wall_budget=wall) as session:
        assert (await session.send("First")).text == "Done"
        budget.record_observed_total_usd(1.1)
        stopped = await session.send("Second")
    assert (stopped.model_calls, stopped.stop_reason) == (0, "max_cost_usd")
    assert current_run_cost_budget() is current_wall_time_budget() is None


@pytest.mark.asyncio
async def test_capped_send_stops_its_child_when_the_host_ledger_is_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A child in a capped send honors the host cap beyond the supplied session ledger."""
    config = _config(delegate_to=["coder"])
    config["models"] = {"default": priced_model(), "worker": priced_model("worker")}
    host = RunCostBudget(1)
    session_budget = host.for_send(0.8, 0.75)

    async def observe_host_spend() -> None:
        send_budget = current_run_cost_budget()
        assert send_budget is not None
        assert send_budget is not session_budget
        send_budget.record_observed_total_usd(1.1)

    lead = ScriptedModel([calls(tool_call("run_subagent", "child", task="Look", model="worker"))])
    worker = ScriptedModel(
        [
            [Await(observe_host_spend), *calls(tool_call("run_shell_command", "work", args="echo work"))],
            answer("Unnecessary request", usage(50_000, 0)),
        ],
        identity=ModelIdentity(id="worker", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": lead, "worker": worker})
    async with HeadlessSession(config, agent="coder", cost_budget=session_budget) as session:
        result = await session.send("Go", max_cost_usd=0.5)

    assert len(worker.requests) == 1
    assert (result.model_calls, result.stop_reason) == (1, "max_cost_usd")
    assert host.total_spend_usd == pytest.approx(1.1)


@pytest.mark.asyncio
async def test_budget_hard_stops_child_without_spending_a_wrap_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lead's tool-request charge counts before delegation; at 90% there is no wrap-up."""
    config = _config(delegate_to=["coder"])
    config["models"]["default"] = priced_model()
    model = ScriptedModel(
        [
            calls(tool_call("run_subagent", "child", task="Look", max_cost_usd=0.01), metrics=usage(890_000, 0)),
            calls(tool_call("run_shell_command", "probe", args="echo probe"), metrics=usage(20_000, 0)),
            answer("Synthesized", usage(20_000, 0)),
        ],
        identity=ModelIdentity(id="scripted", provider="OpenAI"),
    )
    install_model_providers(monkeypatch, {"default": model})

    result = await run_turn(config, agent="coder", prompt="Go", max_cost_usd=1)

    assert (result.stop_reason, result.text, result.model_calls) == ("completed", "Synthesized", 2)
    assert len(model.requests) == 3
    refusal = json.loads(_last_tool_result(model.requests[-1]))["budget_stopped"]
    assert refusal["limiting_scope"] == "explicit_cap"
    assert "guidance" not in refusal

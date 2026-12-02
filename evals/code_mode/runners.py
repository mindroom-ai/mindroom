"""Real benchmark runners; importable offline without importing MindRoom or starting a model."""

# ruff: noqa: PLC0415 -- Keep the real MindRoom runtime imports worker-local.

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import signal
import socket
import sys
import tempfile
import time
from collections import Counter
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

from .ops_mcp_server import DECOMMISSIONED, DECOMMISSIONED_ERROR, RATE_LIMITED_ERROR, RATE_LIMITED_NODE, trace_path
from .tasks import TASKS_BY_ID

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator, Sequence

    from nio import AsyncClient

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_loop.model_loop import LoopEvent, LoopHooks
    from mindroom.agent_loop.spec import RunContext
    from mindroom.agent_loop.tools import NestedToolHost, PreparedTools
    from mindroom.ai import TurnResult
    from mindroom.constants import RuntimePaths
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord, RunRequirement, ToolExecution
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.relation_lookup import RelationLookup
    from mindroom.runtime_protocols import OrchestratorRuntime

    from .ops_mcp_server import AuditEntry, JSONObject

ROOT = Path(__file__).resolve().parents[2]
_CHECKOUT_IMPORT_PATH = (str(ROOT), str(ROOT / "src"))
OPS = Path(__file__).with_name("ops_mcp_server.py").resolve()
SCRATCH_PREFIX = "mindroom-code-mode-eval-"
MINDROOM_ARMS = ("mindroom_monty", "mindroom_monty_only", "mindroom_minimal", "mindroom_cli", "mindroom_direct")
ARMS = (*MINDROOM_ARMS, "pi_codemode")
CLI_ARMS = ("mindroom_minimal", "mindroom_cli")
SHARED_PROMPT = (
    "You are an ops assistant with access to the 'ops' MCP server. Solve the user's request accurately and "
    "concisely using the available tools, and end your final answer with a single fenced json code block "
    "matching the requested schema."
)
# Pi 1.7.0's published OpenRouter catalog, base rates in USD/M tokens. Unknown models have no estimate.
_DEFAULT_PRICE = {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5}
PRICES = dict.fromkeys(("anthropic/claude-sonnet-5.5", "openai/gpt-6.2-sol"), _DEFAULT_PRICE)
_CLI_SHELL_CALL_ID = "MINDROOM_EVAL_SHELL_CALL_ID"


@dataclass(frozen=True)
class RunSpec:
    """Parameters for one isolated task, arm, model, and repetition."""

    task_id: str
    arm: str
    model: str
    python_bin: str = sys.executable
    pi_bin: str = "pi"
    thinking: str = "medium"
    timeout_s: float = 180.0
    seed: int = 1


@dataclass
class RunResult:
    """Verification and comparable telemetry for a single benchmark cell."""

    task_id: str
    arm: str
    model: str
    seed: int = 1
    passed: bool = False
    answer_passed: bool = False
    procedure_passed: bool | None = None
    answer_notes: str = "Not verified"
    procedure_notes: str = "Not evaluated"
    turns: int = 0
    code_mode_calls: int = 0
    help_calls: int = 0
    top_level_tool_calls: int = 0
    nested_tool_calls: int = 0
    mcp_server_calls: int = 0
    script_errors: int = 0
    expected_faults: int = 0
    unexpected_tool_errors: int = 0
    first_turn_input_tokens: int | None = None
    input_tokens: int = 0  # Standardized: neither cache reads nor cache writes.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None
    elapsed_s: float = 0.0
    loop_elapsed_s: float | None = None
    error: str | None = None
    final_text_preview: str = ""
    call_trace: list[dict[str, Any]] = field(default_factory=list)
    raw_usage: dict[str, Any] = field(default_factory=dict)

    def set_total(self) -> None:
        """Recompute the standardized token total from disjoint usage buckets."""
        # Cache writes are part of non-hit prompt tokens; do not drop or double-count them.
        self.total_tokens = self.input_tokens + self.cache_write_tokens + self.cache_read_tokens + self.output_tokens


def _outcome(result: RunResult, final_text: str, state_file: Path, entries: list[AuditEntry]) -> None:
    result.final_text_preview = final_text[:1600]
    if not state_file.exists():
        result.error = result.error or "MCP state file was not created (server did not start)"
        result.passed = False
        return
    state = json.loads(state_file.read_text(encoding="utf-8"))
    verification = TASKS_BY_ID[result.task_id].verify(final_text, state, entries)
    result.answer_passed = verification.answer_passed
    result.answer_notes = verification.answer_notes
    result.procedure_passed = verification.procedure_passed
    result.procedure_notes = verification.procedure_notes
    result.passed = not result.error and verification.passed


def _tool_key(name: str) -> str:
    for prefix in ("mcp__ops__", "mcp_ops.ops_", "mcp_ops.", "ops_"):
        if name.startswith(prefix):
            return "ops:" + name[len(prefix) :]
    return name


def _count_tool_errors(result: RunResult, entries: list[AuditEntry]) -> None:
    # Merge observations by tool so an MCP failure reported in both layers counts once, while local failures
    # (e.g. unknown tools and invalid arguments that never reached MCP) can still contribute.
    failed_parent_ids = {e["parent_id"] for e in result.call_trace if e.get("parent_id") and e.get("is_error")}
    observed: Counter[str] = Counter()
    for entry in result.call_trace:
        failed_nested = [call for call in entry.get("nested", ()) if call.get("status") == "error"]
        for call in failed_nested:
            observed[_tool_key(call["name"])] += 1
        for name, count in entry.get("nested_errors", {}).items():
            observed[_tool_key(name)] += count
        if entry.get("is_error") and not entry.get("is_script") and entry["tool"] != "codemode":
            if entry["tool"] in ("run_shell_command", "bash") and (
                failed_nested or entry.get("id") in failed_parent_ids
            ):
                continue  # The failed child already accounts for the shell's nonzero exit.
            observed[_tool_key(entry["tool"])] += 1
    audited: Counter[str] = Counter()
    expected = set()
    for entry in entries:
        if (error := entry["error"]) is None:
            continue
        audited["ops:" + entry["tool"]] += 1
        if result.task_id == "partial_failure_batch" and entry["tool"] == "get_node_health":
            node = entry["arguments"]["node_id"]
            if (node in DECOMMISSIONED and error == DECOMMISSIONED_ERROR) or (
                node == RATE_LIMITED_NODE and error == RATE_LIMITED_ERROR
            ):
                expected.add(node)  # Redundant permanent failures are unexpected, not additional injected faults.
    result.expected_faults = len(expected)
    result.unexpected_tool_errors = sum((observed | audited).values()) - result.expected_faults


def _audit(result: RunResult, state_file: Path) -> list[AuditEntry]:
    path = trace_path(state_file)
    entries: list[AuditEntry] = (
        [json.loads(line) for line in path.read_bytes().split(b"\n") if line] if path.exists() else []
    )
    result.call_trace.extend({"source": "mcp_server", **entry} for entry in entries)
    result.mcp_server_calls = len(entries)
    if result.arm == "mindroom_direct":
        result.top_level_tool_calls = max(result.top_level_tool_calls, len(entries))
    _count_tool_errors(result, entries)
    return entries


def _isolated_process_options(directory: Path, cwd: Path | None = None) -> dict[str, Any]:
    # Pass only the model credential plus ordinary OS/runtime inputs. Do not inherit active MindRoom/Pi settings.
    keys = ("PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "OPENROUTER_API_KEY")
    process_variables = {key: os.environ[key] for key in keys if key in os.environ}
    process_variables.update(
        HOME=str(directory),
        TMPDIR=str(directory),
        MINDROOM_NO_AUTO_INSTALL_TOOLS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(_CHECKOUT_IMPORT_PATH),
    )
    return {
        "cwd": cwd or directory,
        "env": process_variables,
        "start_new_session": True,
        "stdin": asyncio.subprocess.DEVNULL,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }


async def _drain(stream: asyncio.StreamReader, consume: Callable[[bytes], None]) -> None:
    while data := await stream.read(65536):
        consume(data)


def _process_group_signal(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, sig)


async def _subprocess(
    command: list[str],
    directory: Path,
    timeout_s: float,
    consume: Callable[[bytes], None],
    *,
    cwd: Path | None = None,
) -> tuple[int | None, str, bool, float]:
    """Consume both pipes while running, and reap the process group on deadline or caller cancellation."""
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(*command, **_isolated_process_options(directory, cwd))
    stderr = bytearray()

    def stderr_tail(data: bytes) -> None:
        stderr.extend(data)
        del stderr[:-8192]

    assert proc.stdout is not None
    assert proc.stderr is not None
    readers = asyncio.gather(_drain(proc.stdout, consume), _drain(proc.stderr, stderr_tail), proc.wait())
    timed_out = False
    try:
        await asyncio.wait_for(asyncio.shield(readers), timeout_s)
    except TimeoutError:
        timed_out = True
    finally:
        runtime_s = time.monotonic() - started
        # Even if the process exited, clean up any remaining same-group grandchildren.
        _process_group_signal(proc, signal.SIGTERM)
        try:
            await asyncio.wait_for(asyncio.shield(readers), 0.5)
        except TimeoutError:
            pass
        finally:
            _process_group_signal(proc, signal.SIGKILL)
            await proc.wait()
            if not readers.done():
                readers.cancel()
                with suppress(asyncio.CancelledError):
                    await readers
    return proc.returncode, stderr.decode("utf-8", errors="replace").strip(), timed_out, runtime_s


@asynccontextmanager
async def _cli_server(enabled: bool) -> AsyncIterator[TurnToolRegistry | None]:
    """A single real loopback API in each CLI worker process."""
    if not enabled:
        yield None
        return
    import uvicorn
    from fastapi import FastAPI

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.api.agent_cli import bind_agent_cli_registry, router
    from mindroom.runtime_state import clear_api_server_address, set_api_server_address

    class _WorkerServer(uvicorn.Server):
        @contextmanager
        def capture_signals(self) -> Iterator[None]:
            # SIGTERM is handled by the worker, so MCP and shell scopes unwind before exit.
            yield

    registry = TurnToolRegistry()
    app = FastAPI()
    app.include_router(router)
    bind_agent_cli_registry(app, registry)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = _WorkerServer(uvicorn.Config(app, log_level="error", lifespan="off", ws="none"))
        serving = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if serving.done():
                    await serving
                    msg = "MindRoom CLI API did not start"
                    raise RuntimeError(msg)
                await asyncio.sleep(0.01)
            set_api_server_address("127.0.0.1", port)
            yield registry
        finally:
            clear_api_server_address()
            server.should_exit = True
            await serving


def _install_cli_recorder(directory: Path) -> Path:
    cli_log = directory / "cli_calls.jsonl"
    shim = directory / "bin" / "mindroom-agent"
    shim.parent.mkdir(mode=0o700)
    script = (
        "import json, os, sys, traceback\n"
        f"sys.path[:0] = {_CHECKOUT_IMPORT_PATH!r}\n"
        f"os.environ['PYTHONPATH'] = {os.pathsep.join(_CHECKOUT_IMPORT_PATH)!r}\n"
        "sys.argv[0] = 'mindroom-agent'\n"
        f"entry = dict(argv=sys.argv[1:], call_id=os.environ.get({_CLI_SHELL_CALL_ID!r}))\n"
        "rc = 1\n"
        "try:\n"
        "    from mindroom.agent_cli.main import main\n"
        "    rc = main()\n"
        "except SystemExit as exc:\n"
        "    rc = int(exc.code or 0) if exc.code is None or isinstance(exc.code, int) else 1\n"
        "    raise\n"
        "except BaseException:\n"
        "    traceback.print_exc()\n"
        "finally:\n"
        "    entry['returncode'] = rc\n"
        f"    with open({str(cli_log.absolute())!r}, 'ab', buffering=0) as log:\n"
        "        log.write((json.dumps(entry) + '\\n').encode())\n"
        "sys.exit(rc)\n"
    )
    shim.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -P -c {shlex.quote(script)} "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o700)
    return cli_log


@contextmanager
def _record_cli_shell_calls(cli_log: Path | None) -> Iterator[dict[str, str]]:
    window_parents: dict[str, str] = {}
    if cli_log is None:
        yield window_parents
        return

    from mindroom.agent_cli.lifetime import current_cli_lifetime
    from mindroom.agent_cli.shell_contract import AGENT_CLI_WINDOW_ENV
    from mindroom.tool_system.context_scope import current_call
    from mindroom.tool_system.tool_environment import ToolEnvironment
    from mindroom.tools import shell

    original = shell.current_tool_environment

    def recorded_environment() -> ToolEnvironment:
        call = current_call()
        environment = original()
        # Receipts name the logical parent, not the window credential exported to the command.
        if call and call.call_id and (window := environment.values.get(AGENT_CLI_WINDOW_ENV)):
            lifetime = current_cli_lifetime()
            owner = lifetime.owner if lifetime is not None else None
            parent = owner.window_parent(window) if owner is not None else None
            window_parents.setdefault(parent or window, call.call_id)
        # The CLI grant prepends MindRoom's own launcher to PATH. Put the recorder ahead of that launcher, too.
        return environment.then(
            ToolEnvironment(
                path_prepend=(str(cli_log.parent / "bin"),),
                values={_CLI_SHELL_CALL_ID: call.call_id if call is not None else None},
            ),
        )

    with patch.object(shell, "current_tool_environment", recorded_environment):
        yield window_parents


def _cli_metrics(result: RunResult, cli_log: Path | None) -> set[str]:
    script_calls: set[str] = set()
    if cli_log is None or not cli_log.exists():
        return script_calls
    # Read only complete records in case cancellation snapshots telemetry during a concurrent append.
    for line in cli_log.read_bytes().rpartition(b"\n")[0].splitlines():
        entry = json.loads(line)
        argv = entry["argv"]
        if argv[:1] != ["python"]:
            continue
        _, *args = argv
        # Only the CLI's mode can request help; flags after -c, stdin or a filename are script arguments.
        if args[:1] == ["--max-output"]:
            args = args[2:]
        elif args and args[0].startswith("--max-output="):
            args = args[1:]
        if args and args[0] in ("--help", "-h"):
            result.help_calls += 1
        else:
            result.code_mode_calls += 1
            result.script_errors += entry["returncode"] != 0
            if entry["call_id"] is not None:
                script_calls.add(entry["call_id"])
    return script_calls


def _mindroom_metrics(
    result: RunResult,
    turn: TurnResult | None,
    records: list[AnyRunRecord],
    metadata: JSONObject,
    cli_log: Path | None = None,
    *,
    window_parents: dict[str, str] | None = None,
) -> None:
    from mindroom.llm.usage import TokenCounts

    completed = turn.completed if turn is not None else None
    usage = metadata.get("usage")
    if not usage:
        counts = (
            completed.usage.tokens
            if completed is not None and completed.usage is not None
            else sum((record.metrics.tokens for record in records if record.metrics is not None), TokenCounts())
        )
        usage = counts.to_dict()
    result.raw_usage = usage
    result.cache_read_tokens = usage.get("cache_read_tokens", 0)
    result.cache_write_tokens = usage.get("cache_write_tokens", 0)
    result.input_tokens = max(0, usage.get("input_tokens", 0) - result.cache_read_tokens - result.cache_write_tokens)
    result.output_tokens = usage.get("output_tokens", 0)
    result.set_total()
    cost = metadata.get("cost", {}).get("usd")
    result.cost_usd = float(cost) if cost is not None else None

    assistants = [m for record in records for m in record.messages if m.role == "assistant"]
    result.turns = len(assistants)
    result.first_turn_input_tokens = (assistants[0].metrics.tokens.input_tokens or None) if assistants else None
    result.nested_tool_calls = sum(record.nested_tool_calls for record in records)
    tools = [tool for record in records for tool in (record.tools or ())]
    if not records and completed:
        tools = list(completed.tool_executions)
    # Replace the loop snapshot (which may have been captured during cancellation) before appending the server audit.
    result.code_mode_calls = result.help_calls = result.top_level_tool_calls = result.script_errors = 0
    result.call_trace.clear()
    _mindroom_tool_metrics(result, tools, _cli_metrics(result, cli_log))
    if result.arm in CLI_ARMS and completed:
        # Shell CLI dispatch is recorded in the reply trace, not as an extra model tool message.
        nested = [(call, parent) for call in completed.completed_tools if (parent := call.parent_bash_call_id)]
        result.nested_tool_calls = max(result.nested_tool_calls, len(nested))
        parents = window_parents or {}
        result.call_trace.extend(
            {
                "source": "cli",
                "id": call.tool_call_id,
                "tool": call.tool_name,
                "parent_id": parents.get(parent, parent),
                "is_error": call.is_error,
                "arguments_preview": call.args_preview,
                "result_preview": call.result_preview,
            }
            for call, parent in nested
        )


def _mindroom_tool_metrics(result: RunResult, tools: list[ToolExecution], cli_script_calls: set[str]) -> None:
    for tool in tools:
        script = tool.tool_name == "code_mode" or tool.tool_call_id in cli_script_calls
        result.top_level_tool_calls += 1
        nested_errors: Counter[str] = Counter()
        if tool.tool_name == "code_mode":
            result.code_mode_calls += 1
            result.script_errors += bool(tool.is_error)
            # Include guest-side schema/lookup failures which never reached the MCP server. The generated
            # summary is the last paragraph; an abridged large summary is supplemented by the server audit.
            summary = (tool.result or "").rsplit("\n\n", 1)[-1]
            if summary.startswith("Tool calls: "):
                for name, count in re.findall(r"(?:\(|, )([\w.:-]+) failed x(\d+)(?=[,)])", summary):
                    nested_errors[name] += int(count)
        preview = (tool.result or "")[:600] if (tool.is_error or script) else ""
        result.call_trace.append(
            {
                "source": "agent",
                "id": tool.tool_call_id,
                "tool": tool.tool_name,
                "arguments": tool.tool_args,
                "is_error": bool(tool.is_error),
                "is_script": script,
                **({"nested_errors": dict(nested_errors)} if nested_errors else {}),
                **({"result_preview": preview} if preview else {}),
            },
        )


@contextmanager
def _measure_mindroom_loop(result: RunResult, cli_log: Path | None) -> Iterator[None]:
    """Worker-local patch at the native loop boundary, after toolkits and nested binders are set up."""
    from mindroom.agent_loop import run as loop_driver
    from mindroom.llm.provider import DeferredTools
    from mindroom.tool_system.context_bound_streams import closing_async_stream

    original = loop_driver.run_model_loop

    async def measured(
        model: ModelProvider,
        messages: list[Message],
        tools: PreparedTools,
        *,
        record: AnyRunRecord,
        run: RunContext,
        hooks: LoopHooks,
        max_tool_calls_per_turn: int | None,
        request_template: ModelRequest,
        resumed: Sequence[RunRequirement] | None = None,
        nested_host: NestedToolHost | None = None,
    ) -> AsyncIterator[LoopEvent]:
        if result.arm in ("mindroom_monty", "mindroom_monty_only") and "code_mode" not in tools.functions:
            msg = "Code Mode tool was not built; install mindroom[code_mode]"
            raise RuntimeError(msg)
        if result.arm == "mindroom_monty_only":
            # Keep the original NestedToolHost (which owns the full, connected toolkit catalog).
            # Strip both declarations and native dispatch; hidden tools can only be called through Monty.
            if nested_host is None or not any(
                fn.registered_toolkit == "mcp_ops" for tk in nested_host.toolkits for fn in tk.functions
            ):
                msg = "The Monty-only loop has no nested ops MCP catalog"
                raise RuntimeError(msg)
            tools = replace(tools, functions={"code_mode": tools.functions["code_mode"]})
            request_template = replace(request_template, deferred_tools=DeferredTools())
        started = time.monotonic()
        try:
            stream = original(
                model,
                messages,
                tools,
                record=record,
                run=run,
                hooks=hooks,
                max_tool_calls_per_turn=max_tool_calls_per_turn,
                request_template=request_template,
                resumed=resumed,
                nested_host=nested_host,
            )
            async with closing_async_stream(stream):
                async for event in stream:
                    yield event
        except (asyncio.CancelledError, GeneratorExit):
            # Read the live record before turn cancellation exits without final usage metadata.
            _mindroom_metrics(result, None, [replace(record, messages=messages)], {}, cli_log)
            raise
        finally:
            result.loop_elapsed_s = (result.loop_elapsed_s or 0.0) + (time.monotonic() - started)

    with patch.object(loop_driver, "run_model_loop", measured):
        yield


def _mindroom_paths(directory: Path, *, cli: bool) -> tuple[RuntimePaths, Path | None]:
    from mindroom.constants import resolve_runtime_paths

    runtime_vars = {
        key: os.environ[key] for key in ("OPENROUTER_API_KEY", "PATH", "HOME", "TMPDIR") if key in os.environ
    }
    cli_log = None
    if cli:
        path = runtime_vars.get("PATH", os.defpath)
        cli_log = _install_cli_recorder(directory)
        runtime_vars["PATH"] = os.pathsep.join((str(directory / "bin"), path))
    runtime_vars.update(
        MATRIX_HOMESERVER="https://example.test",
        MATRIX_SERVER_NAME="example.test",
        MINDROOM_NO_AUTO_INSTALL_TOOLS="1",
    )
    paths = resolve_runtime_paths(
        config_path=directory / "config.yaml",
        storage_path=directory / "storage",
        process_env=runtime_vars,
    )
    return paths, cli_log


async def _mindroom_turn(spec: RunSpec, state_file: Path, result: RunResult) -> str:
    from mindroom import ai
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.runtime import validate_config_with_runtime
    from mindroom.constants import AI_RUN_METADATA_KEY
    from mindroom.entity_resolution import persist_offline_entity_accounts
    from mindroom.logging_config import use_library_logging
    from mindroom.mcp.manager import MCPServerManager
    from mindroom.mcp.toolkit import mcp_server_manager_scope
    from mindroom.message_target import MessageTarget
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.session_storage.agent_storage import create_session_storage
    from mindroom.tool_system.plugins import config_plugins
    from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context

    use_library_logging()
    cli = spec.arm in CLI_ARMS
    paths, cli_log = _mindroom_paths(state_file.parent, cli=cli)
    minimal = spec.arm == "mindroom_minimal"
    deferred = {"mcp_ops": {"defer": True}}
    # For Monty-only, build MCP eagerly so no search instructions are injected. The worker narrows it only
    # after the nested host captured the full catalog, immediately before the model loop prepares requests.
    tools = {
        "mindroom_monty": ["code_mode", deferred],
        "mindroom_monty_only": ["code_mode", "mcp_ops"],
        "mindroom_cli": ["shell", deferred],
        "mindroom_minimal": ["shell", deferred],
        "mindroom_direct": ["mcp_ops"],
    }[spec.arm]
    instructions = [SHARED_PROMPT]
    model = {
        "provider": "openrouter",
        "id": spec.model,
        "reasoning": {"levels": [spec.thinking], "default": spec.thinking},
    }
    if spec.model in PRICES:
        model["pricing"] = PRICES[spec.model]
    requester = "@operator:example.test"
    config = validate_config_with_runtime(
        {
            "administrators": [requester],
            "models": {"default": model},
            "memory": {"backend": "none"},
            "timezone": "UTC",
            "defaults": {"tools": [], "allow_shell_without_worker": cli, "max_tool_calls_per_turn": 100},
            "agents": {
                "bench": {
                    "display_name": "Ops benchmark",
                    "tools": tools,
                    "minimal_instructions" if minimal else "instructions": instructions,
                },
            },
            "mcp_servers": {
                "ops": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": ["-B", str(OPS), "--state-file", str(state_file)],
                },
            },
        },
        paths,
    )
    persist_offline_entity_accounts(config, paths)
    async with _cli_server(cli) as registry:
        manager = MCPServerManager(paths)
        try:
            await manager.sync_servers(config)
            manager.get_catalog("ops")  # Fail immediately if stdio discovery failed.
            target = MessageTarget("!bench:example.test", None, None, "$bench:example.test", "benchmark-session")
            correlation_id = "benchmark-correlation"
            orchestrator = SimpleNamespace(config=config, agent_cli_registry=registry, budgets=None) if cli else None
            runtime = ToolRuntimeContext(
                agent_name="bench",
                target=target,
                requester_id=requester,
                # There is no Matrix transport or history in this benchmark. Tools use only the ops MCP client.
                client=cast("AsyncClient", SimpleNamespace()),
                conversation_reader=cast("ConversationReader", SimpleNamespace()),
                relations=cast("RelationLookup", SimpleNamespace()),
                config=config,
                runtime_paths=paths,
                plugins=config_plugins(config, paths),
                agent_reply_memberships=AgentReplyMembershipIndex(),
                membership_turn_id="$bench:example.test",
                orchestrator=cast("OrchestratorRuntime | None", orchestrator),
                turn_id="benchmark-turn",
                correlation_id=correlation_id,
            )
            ctx = ResponseTurnContext(
                entity_label="bench",
                session_id=target.session_id,
                run_id=None,
                correlation_id=correlation_id,
                reply_to_event_id=target.reply_to_event_id,
                room_id=target.room_id,
                thread_id=None,
                requester_id=requester,
                matrix_run_metadata=None,
                execution_identity=runtime.execution_identity,
                prompt=TASKS_BY_ID[spec.task_id].prompt,
                thread_history=[],
                show_tool_calls=False,
                include_interactive_questions=False,
                inline_tools=True,
                agent_mode="minimal" if minimal else "standard",
            )
            with (
                mcp_server_manager_scope(manager),
                tool_runtime_context(runtime),
                _record_cli_shell_calls(cli_log) as window_parents,
                _measure_mindroom_loop(result, cli_log),
            ):
                turn = await ai.ai_response(ctx, paths, config)
            metadata = turn.run_metadata.get(AI_RUN_METADATA_KEY, {})
            # This is a brand-new session for each cell; use its stored runs for turns and nested tool counts.
            records = create_session_storage(
                "bench",
                config,
                paths,
                execution_identity=ctx.execution_identity,
            ).list_runs(target.session_id)
            _mindroom_metrics(result, turn, records, metadata, cli_log, window_parents=window_parents)
            if metadata.get("status") != "completed":
                result.error = f"MindRoom {metadata.get('status', 'did not complete')}: {turn.text[:600]}"
            # Like Pi, grade the terminal assistant message, not the concatenated display text.
            messages = records[-1].messages if records else ()
            return next((m.get_content_string() for m in reversed(messages) if m.role == "assistant"), turn.text)
        finally:
            await manager.shutdown()


async def run_single_mindroom(spec: RunSpec, directory: Path, *, result: RunResult | None = None) -> RunResult:
    """Worker-only entry point. The parent gives each worker its own process group and wall-clock deadline."""
    if result is None:
        result = RunResult(spec.task_id, spec.arm, spec.model, seed=spec.seed)
    state_file = directory / "ops-state.json"
    final_text = ""
    try:
        final_text = await asyncio.wait_for(_mindroom_turn(spec, state_file, result), spec.timeout_s)
    except TimeoutError:
        result.error = f"Timed out after {spec.timeout_s:g}s"
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        _outcome(result, final_text, state_file, _audit(result, state_file))
    return result


async def run_arm(spec: RunSpec, *, pi_cwd: Path | None = None) -> RunResult:
    """Run one isolated benchmark cell, preserving metrics available even when the answer fails."""
    started = time.monotonic()
    result = RunResult(spec.task_id, spec.arm, spec.model, seed=spec.seed)
    if Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT):
        result.error = "Set TMPDIR to a writable directory outside the checkout"
        return result
    with tempfile.TemporaryDirectory(prefix=SCRATCH_PREFIX) as scratch:
        directory = Path(scratch)
        try:
            if spec.arm == "pi_codemode":
                from .pi import run_pi_codemode  # Avoid a cycle with the shared runner helpers.

                await run_pi_codemode(spec, directory, result, cwd=pi_cwd)
            else:
                cmd = [
                    spec.python_bin,
                    "-B",
                    "-m",
                    "evals.code_mode.run",
                    "--internal-mindroom-run",
                    json.dumps(asdict(spec)),
                ]
                # Let the worker cancel its own turn, persist partial metrics, and exit first.
                code, stderr, timed_out, _ = await _subprocess(cmd, directory, spec.timeout_s + 5.0, lambda _: None)
                worker_result = directory / "result.json"
                if worker_result.exists():
                    result = RunResult(**json.loads(worker_result.read_text(encoding="utf-8")))
                if timed_out or code != 0 or not worker_result.exists():
                    if not worker_result.exists():
                        state_file = directory / "ops-state.json"
                        _outcome(result, "", state_file, _audit(result, state_file))
                    result.passed = False
                    result.error = (
                        f"Timed out after {spec.timeout_s:g}s"
                        if timed_out
                        else f"MindRoom worker exited {code} without a usable result: {stderr[-1200:]}"
                    )
        except Exception as exc:
            result.passed = False
            result.error = f"{type(exc).__name__}: {exc}"
    result.elapsed_s = time.monotonic() - started
    return result

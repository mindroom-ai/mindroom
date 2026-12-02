"""Real benchmark runners; importable offline without importing MindRoom or starting a model."""

# ruff: noqa: PLC0415 -- Keep the real MindRoom runtime imports worker-local.

from __future__ import annotations

import asyncio
import json
import math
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
from datetime import datetime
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
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord, RunRequirement, ToolExecution
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.relation_lookup import RelationLookup
    from mindroom.runtime_protocols import OrchestratorRuntime

    from .ops_mcp_server import AuditEntry, JSONObject

ROOT = Path(__file__).resolve().parents[2]
OPS = Path(__file__).with_name("ops_mcp_server.py").resolve()
SCRATCH_PREFIX = "mindroom-code-mode-eval-"
PI_CWD = Path(tempfile.gettempdir()) / "mindroom-code-mode-eval-pi-cwd"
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
    procedure_passed: bool = False
    answer_notes: str = "Not verified"
    procedure_notes: str = "Not verified"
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


def _text(message: JSONObject) -> str:
    return "".join(block["text"] for block in message.get("content", []) if block.get("type") == "text")


def _pi_timestamp(event: JSONObject) -> float | None:
    if isinstance(value := event.get("timestampMs"), (int, float)) and math.isfinite(value):
        return value / 1000
    if isinstance(value := event.get("timestamp"), (int, float)) and math.isfinite(value):
        return value / 1000 if abs(value) >= 1e11 else float(value)  # JS epoch ms vs. epoch seconds.
    if isinstance(value, str):
        with suppress(ValueError, OSError, OverflowError):
            return datetime.fromisoformat(value).timestamp()
    return None


class PiJSONL:
    """Incremental Pi 1.7.0 JSON-mode parser using LF-only framing and final event counters."""

    def __init__(self, result: RunResult) -> None:
        self.result = result
        self.final_text = ""
        self._pending = b""
        self._started: dict[str, Any] = {}
        self._finished: dict[str, JSONObject] = {}
        self._nested_ids: set[str] = set()
        self._parse_error: str | None = None
        self._seen_assistant = False
        self._agent_start: float | None = None

    def feed(self, data: bytes) -> None:
        """Consume a possibly incomplete chunk of JSON Lines output."""
        *lines, self._pending = (self._pending + data).split(b"\n")
        for line in lines:
            self._line(line)

    def _line(self, line: bytes) -> None:
        if not line.strip():
            return
        try:
            self._event(json.loads(line.decode("utf-8")))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self._parse_error = self._parse_error or f"Invalid Pi JSONL record: {exc}"

    def _event(self, event: JSONObject) -> None:
        kind = event["type"]
        result = self.result
        if kind == "agent_start":
            self._agent_start = self._agent_start or _pi_timestamp(event)
        elif kind == "agent_settled":
            ended = _pi_timestamp(event)
            if self._agent_start is not None and ended is not None and ended >= self._agent_start:
                result.loop_elapsed_s = ended - self._agent_start
            if event.get("aborted"):
                result.error = result.error or "Pi aborted"
        elif kind == "turn_end":
            result.turns += 1
            for message in event.get("toolResults", []):
                self._tool(message, message)
        elif kind == "message_end":
            self._message_end(event["message"])
        elif kind == "tool_execution_start":
            self._started[event["toolCallId"]] = event.get("args")
        elif kind == "tool_execution_end":
            self._tool(event, event.get("result") or {})

    def _message_end(self, message: JSONObject) -> None:
        if message.get("role") == "toolResult":
            self._tool(message, message)
        if message.get("role") != "assistant":
            return
        result = self.result
        usage = message.get("usage") or {}
        if not self._seen_assistant:
            result.first_turn_input_tokens = (
                sum((usage.get(k) or 0) for k in ("input", "cacheRead", "cacheWrite")) or None
            )
            self._seen_assistant = True
        if usage:
            for key in ("input", "output", "cacheRead", "cacheWrite", "totalTokens"):
                result.raw_usage[key] = result.raw_usage.get(key, 0) + (usage.get(key) or 0)
            # Pi's cost.total prefers OpenRouter's reported cost when available.
            if (cost := (usage.get("cost") or {}).get("total")) is not None:
                result.cost_usd = (result.cost_usd or 0.0) + cost
        self.final_text = _text(message)
        if message.get("stopReason") in ("error", "aborted"):
            result.error = message.get("errorMessage") or message["stopReason"]
        else:
            result.error = None  # Pi may recover via its built-in retry.

    def _tool(self, event: JSONObject, outcome: JSONObject) -> None:
        call_id = event["toolCallId"]
        name = event["toolName"]
        # A result can appear in tool_execution_end, message_end, and turn_end; count only once.
        entry = self._finished.setdefault(call_id, {"source": "agent", "id": call_id, "tool": name})
        entry["is_error"] = bool(entry.get("is_error") or event.get("isError") or outcome.get("isError"))
        if name == "codemode":
            calls = (outcome.get("details") or {}).get("calls")
            if isinstance(calls, list):
                entry["nested"] = calls
                self._nested_ids.update(call["id"] for call in calls if isinstance(call.get("id"), str))
            # Compatibility with a result whose details were stripped by the transport, or failed before dispatch.
            if not entry["is_error"]:
                entry["is_error"] = _text(outcome).startswith(("Script failed\n", "Script error:\n"))
        if entry["is_error"] and (text := _text(outcome)):
            entry["result_preview"] = text[:600]
        if "durationMs" in event:
            entry["duration_ms"] = event["durationMs"]

    def finish(self) -> None:
        """Drain the final line and consolidate usage, calls, and errors."""
        if self._pending:
            self._line(self._pending)
            self._pending = b""
        result = self.result
        for call_id, entry in self._finished.items():
            if call_id in self._nested_ids:  # Already represented in the script's authoritative details.calls.
                continue
            if call_id in self._started:
                entry["arguments"] = self._started[call_id]
            result.call_trace.append(entry)
            result.top_level_tool_calls += 1
            if entry["tool"] == "codemode":
                calls = entry.get("nested", [])
                result.code_mode_calls += 1
                result.script_errors += entry["is_error"]
                result.nested_tool_calls += len(calls)
        result.input_tokens = result.raw_usage.get("input", 0)
        result.output_tokens = result.raw_usage.get("output", 0)
        result.cache_read_tokens = result.raw_usage.get("cacheRead", 0)
        result.cache_write_tokens = result.raw_usage.get("cacheWrite", 0)
        result.set_total()
        _count_tool_errors(result, [])
        result.error = result.error or self._parse_error


def _outcome(result: RunResult, final_text: str, state_file: Path, entries: list[AuditEntry]) -> None:
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    result.final_text_preview = final_text[:1600]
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
    observed: Counter[str] = Counter()
    for entry in result.call_trace:
        for call in entry.get("nested", ()):
            if call.get("status") == "error":
                observed[_tool_key(call["name"])] += 1
        for name, count in entry.get("nested_errors", {}).items():
            observed[_tool_key(name)] += count
        if entry.get("is_error") and not entry.get("is_script") and entry["tool"] != "codemode":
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
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "src"))),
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
    command: list[str], directory: Path, timeout_s: float, consume: Callable[[bytes], None], *, cwd: Path | None = None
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


async def run_pi_codemode(spec: RunSpec, directory: Path, result: RunResult) -> None:
    """Run Pi with its built-in MCP and Code Mode extensions only."""
    state_file = directory / "ops-state.json"
    agent_dir = directory / "pi-agent"
    agent_dir.mkdir()
    (agent_dir / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "ops": {
                        "command": spec.python_bin,
                        "args": ["-B", str(OPS), "--state-file", str(state_file)],
                        "exposure": "codemode",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cmd = [
        spec.pi_bin,
        "--mode",
        "json",
        "-p",
        "--provider",
        "openrouter",
        "--model",
        spec.model,
        "--thinking",
        spec.thinking,
        "--agent-dir",
        str(agent_dir),
        "--append-system-prompt",
        SHARED_PROMPT,
        "--no-session",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--no-builtin-tools",
        "--no-extensions",
        "-e",
        "builtin:mcp",
        "-e",
        "builtin:codemode",
        "--",
        TASKS_BY_ID[spec.task_id].prompt,
    ]
    parser = PiJSONL(result)
    PI_CWD.mkdir(mode=0o700, exist_ok=True)
    if PI_CWD.is_symlink() or PI_CWD.resolve().is_relative_to(ROOT):
        msg = "The Pi working directory must be outside the checkout and must not be a symlink"
        raise ValueError(msg)
    code, stderr, timed_out, runtime_s = await _subprocess(cmd, directory, spec.timeout_s, parser.feed, cwd=PI_CWD)
    parser.finish()
    if result.loop_elapsed_s is None:
        result.loop_elapsed_s = runtime_s
    if timed_out:
        result.error = f"Timed out after {spec.timeout_s:g}s"
    elif code:
        result.error = result.error or f"Pi exited {code}: {stderr[-1200:]}"
    _outcome(result, parser.final_text, state_file, _audit(result, state_file))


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


def _cli_python_calls(command: str | list[str]) -> tuple[int, int]:
    """Classify explicit CLI python invocations in shell commands, not flags inside Python source."""
    executions = help_calls = 0
    boundaries = frozenset(";&|()\n")
    lexer = shlex.shlex(
        shlex.join(command) if isinstance(command, list) else command, posix=True, punctuation_chars=";&|()<>\n"
    )
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:  # Bash will report the broken command.
        return 0, 0
    for i, token in enumerate(tokens):
        if i and not boundaries.issuperset(tokens[i - 1]):
            continue
        args = tokens[i:]
        if token in ("command", "exec"):
            args = args[1:]
        if len(args) < 2 or args[0].rsplit("/", 1)[-1] != "mindroom-agent" or args[1] != "python":
            continue
        args = args[2:]
        if args and args[0] == "--max-output":
            args = args[2:]
        elif args and args[0].startswith("--max-output="):
            args = args[1:]
        mode = args[0] if args else "-"
        if mode in ("--help", "-h"):
            help_calls += 1
        elif mode in ("-c", "-") or not mode.startswith("-"):
            executions += 1
    return executions, help_calls


def _mindroom_metrics(result: RunResult, turn: TurnResult, records: list[AnyRunRecord], metadata: JSONObject) -> None:
    usage = metadata.get("usage", {})
    if not usage and turn.completed is not None and turn.completed.usage is not None:
        usage = turn.completed.usage.tokens.to_dict()
    result.raw_usage = usage
    result.cache_read_tokens = usage.get("cache_read_tokens", 0)
    result.cache_write_tokens = usage.get("cache_write_tokens", 0)
    result.input_tokens = max(0, usage.get("input_tokens", 0) - result.cache_read_tokens - result.cache_write_tokens)
    result.output_tokens = usage.get("output_tokens", 0)
    result.set_total()
    if (cost := metadata.get("cost", {}).get("usd")) is not None:
        result.cost_usd = float(cost)

    assistants = [m for record in records for m in record.messages if m.role == "assistant"]
    result.turns = len(assistants)
    if assistants:
        result.first_turn_input_tokens = assistants[0].metrics.tokens.input_tokens or None
    result.nested_tool_calls = sum(record.nested_tool_calls for record in records)
    tools = [tool for record in records for tool in (record.tools or ())]
    if not records and turn.completed:
        tools = list(turn.completed.tool_executions)
    _mindroom_tool_metrics(result, tools)
    if result.arm in CLI_ARMS and turn.completed:
        # Shell CLI dispatch is recorded in the reply trace, not as an extra model tool message.
        nested = [call for call in turn.completed.completed_tools if call.parent_bash_call_id]
        result.nested_tool_calls = max(result.nested_tool_calls, len(nested))
        result.call_trace.extend(
            {
                "source": "cli",
                "id": call.tool_call_id,
                "tool": call.tool_name,
                "parent_id": call.parent_bash_call_id,
                "is_error": call.is_error,
                "arguments_preview": call.args_preview,
                "result_preview": call.result_preview,
            }
            for call in nested
        )


def _mindroom_tool_metrics(result: RunResult, tools: list[ToolExecution]) -> None:
    for tool in tools:
        script = tool.tool_name == "code_mode"
        if tool.tool_name in ("run_shell_command", "bash"):
            args = tool.tool_args or {}
            executions, help_calls = _cli_python_calls(args.get("command") or args.get("args") or "")
            result.code_mode_calls += executions
            result.help_calls += help_calls
            script = bool(executions)
        result.top_level_tool_calls += 1
        nested_errors: Counter[str] = Counter()
        if tool.tool_name == "code_mode":
            result.code_mode_calls += 1
            # Include guest-side schema/lookup failures which never reached the MCP server. The generated
            # summary is the last paragraph; an abridged large summary is supplemented by the server audit.
            summary = (tool.result or "").rsplit("\n\n", 1)[-1]
            if summary.startswith("Tool calls: "):
                for name, count in re.findall(r"(?:\(|, )([\w.:-]+) failed x(\d+)(?=[,)])", summary):
                    nested_errors[name] += int(count)
        result.script_errors += bool(script and tool.is_error)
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
            }
        )


@contextmanager
def _measure_mindroom_loop(result: RunResult) -> Iterator[None]:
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
        finally:
            result.loop_elapsed_s = (result.loop_elapsed_s or 0.0) + (time.monotonic() - started)

    with patch.object(loop_driver, "run_model_loop", measured):
        yield


async def _mindroom_turn(spec: RunSpec, state_file: Path, result: RunResult) -> str:
    from mindroom import ai
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.runtime import validate_config_with_runtime
    from mindroom.constants import AI_RUN_METADATA_KEY, resolve_runtime_paths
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
    directory = state_file.parent
    runtime_vars = {
        key: os.environ[key] for key in ("OPENROUTER_API_KEY", "PATH", "HOME", "TMPDIR") if key in os.environ
    }
    runtime_vars.update(MATRIX_HOMESERVER="https://example.test", MATRIX_SERVER_NAME="example.test")
    paths = resolve_runtime_paths(
        config_path=directory / "config.yaml", storage_path=directory / "storage", process_env=runtime_vars
    )
    cli = spec.arm in CLI_ARMS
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
                }
            },
            "mcp_servers": {
                "ops": {
                    "transport": "stdio",
                    "command": sys.executable,
                    "args": ["-B", str(OPS), "--state-file", str(state_file)],
                }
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
            with mcp_server_manager_scope(manager), tool_runtime_context(runtime), _measure_mindroom_loop(result):
                turn = await ai.ai_response(ctx, paths, config)
            metadata = turn.run_metadata.get(AI_RUN_METADATA_KEY, {})
            # CompletedAttempt has tool_executions/usage, not a record. Read authoritative stored run(s) for turns
            # and Monty's nested_tool_calls; this is a brand-new session for each benchmark cell.
            store = create_session_storage("bench", config, paths, execution_identity=ctx.execution_identity)
            records = store.list_runs(target.session_id)
            _mindroom_metrics(result, turn, records, metadata)
            if metadata.get("status") != "completed":
                result.error = f"MindRoom {metadata.get('status', 'did not complete')}: {turn.text[:600]}"
            return turn.text
        finally:
            await manager.shutdown()


async def run_single_mindroom(spec: RunSpec, directory: Path) -> RunResult:
    """Worker-only entry point. The parent gives each worker its own process group and wall-clock deadline."""
    result = RunResult(spec.task_id, spec.arm, spec.model, seed=spec.seed)
    state_file = directory / "ops-state.json"
    final_text = ""
    try:
        final_text = await asyncio.wait_for(_mindroom_turn(spec, state_file, result), spec.timeout_s)
    except TimeoutError:
        result.error = f"Timed out after {spec.timeout_s:g}s"
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    _outcome(result, final_text, state_file, _audit(result, state_file))
    return result


async def run_arm(spec: RunSpec) -> RunResult:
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
                await run_pi_codemode(spec, directory, result)
            else:
                cmd = [
                    spec.python_bin,
                    "-B",
                    "-m",
                    "evals.code_mode.run",
                    "--internal-mindroom-run",
                    json.dumps(asdict(spec)),
                ]
                code, stderr, timed_out, _ = await _subprocess(cmd, directory, spec.timeout_s, lambda _: None)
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

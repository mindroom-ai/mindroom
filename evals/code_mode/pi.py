"""Optional Pi Code Mode arm and streaming JSONL adapter."""

from __future__ import annotations

import json
import math
import tempfile
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .runners import OPS, ROOT, SCRATCH_PREFIX, SHARED_PROMPT, _audit, _count_tool_errors, _outcome, _subprocess
from .tasks import TASKS_BY_ID

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .ops_mcp_server import JSONObject
    from .runners import RunResult, RunSpec


@contextmanager
def pi_working_directory(*, enabled: bool) -> Iterator[Path | None]:
    """Keep a fixed Pi cwd across cells, without sharing it with other benchmark invocations."""
    if not enabled:
        yield None
        return
    if Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT):
        msg = "Set TMPDIR to a writable directory outside the checkout"
        raise ValueError(msg)
    with tempfile.TemporaryDirectory(prefix=f"{SCRATCH_PREFIX}pi-") as scratch:
        yield Path(scratch)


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


async def run_pi_codemode(spec: RunSpec, directory: Path, result: RunResult, *, cwd: Path | None) -> None:
    """Run Pi with its built-in MCP and Code Mode extensions only."""
    if cwd is None:
        msg = "The Pi arm requires an invocation scratch directory"
        raise ValueError(msg)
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
                    },
                },
            },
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
    code, stderr, timed_out, runtime_s = await _subprocess(cmd, directory, spec.timeout_s, parser.feed, cwd=cwd)
    parser.finish()
    if result.loop_elapsed_s is None:
        result.loop_elapsed_s = runtime_s
    if timed_out:
        result.error = f"Timed out after {spec.timeout_s:g}s"
    elif code:
        result.error = result.error or f"Pi exited {code}: {stderr[-1200:]}"
    _outcome(result, parser.final_text, state_file, _audit(result, state_file))

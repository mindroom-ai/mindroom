"""Offline Code Mode benchmarks with synthetic MCP data and scripted model responses."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from evals.code_mode import run, runners
from evals.code_mode.ops_mcp_server import (
    BAD_INCIDENT,
    DECOMMISSIONED,
    DECOMMISSIONED_ERROR,
    NODES,
    RATE_LIMITED_ERROR,
    RATE_LIMITED_NODE,
    compute_ground_truth,
    trace_path,
)
from evals.code_mode.runners import (
    MINDROOM_ARMS,
    OPS,
    ROOT,
    PiJSONL,
    RunResult,
    RunSpec,
    _audit,
    _cli_python_calls,
    run_arm,
    run_single_mindroom,
)
from evals.code_mode.tasks import TASKS, TASKS_BY_ID, extract_answer
from mindroom import ai
from mindroom.llm.messages import Message
from mindroom.llm.provider import Capabilities, ModelIdentity, TokenCounter, TurnCompleted
from mindroom.llm.usage import MessageMetrics, TokenCounts
from tests.fakes.request_sizing import PlainRequestSizing

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mcp.types import CallToolResult

    from evals.code_mode.ops_mcp_server import AuditEntry, JSONObject
    from evals.code_mode.tasks import TaskSpec
    from mindroom.llm.provider import ModelRequest, StreamEvent


def _text(result: CallToolResult) -> str:
    assert len(result.content) == 1
    message = result.content[0]
    assert isinstance(message, TextContent)
    return message.text


async def _json_call(session: ClientSession, tool: str, **arguments: object) -> JSONObject:
    result = await session.call_tool(tool, arguments)
    assert not result.is_error, result.content
    assert result.structured_content is not None
    return result.structured_content


async def _check_pagination(session: ClientSession) -> None:
    async def invalid(tool: str, cursor: str, **arguments: object) -> None:
        result = await session.call_tool(tool, {"cursor": cursor, **arguments})
        assert result.is_error
        assert "Invalid cursor" in _text(result)

    # Even a correctly guessed hash is rejected before the server has issued it.
    digest = hashlib.sha256(repr((("list_incidents", "all", "all"), 20, 40)).encode()).hexdigest()[:16]
    predicted = f"cur_{digest}"
    await invalid("list_incidents", predicted)
    await invalid("list_incidents", "20")
    first = await _json_call(session, "list_services", tier="critical", limit=2)
    assert len(first["items"]) == 2
    assert all(row["tier"] == "critical" for row in first["items"])
    cursor = first["next_cursor"]
    assert re.fullmatch(r"cur_[0-9a-f]+", cursor)
    await invalid("list_services", cursor, tier="standard", limit=2)
    await invalid("list_services", cursor, tier="critical", limit=3)
    second = await _json_call(session, "list_services", tier="critical", limit=2, cursor=cursor)
    assert not {row["service_id"] for row in first["items"]} & {row["service_id"] for row in second["items"]}

    cursor = None
    rows: list[JSONObject] = []
    for page_number in range(9):
        page = await _json_call(session, "list_incidents", cursor=cursor, limit=20)
        assert page["total"] == 180
        assert len(page["items"]) == 20
        rows.extend(page["items"])
        cursor = page["next_cursor"]
        if page_number == 1:
            assert cursor == predicted
    assert cursor is None
    assert [row["incident_id"] for row in rows] == [f"inc-{i:03d}" for i in range(1, 181)]
    answer, _ = compute_ground_truth()["paginated_incidents"]
    assert [row["incident_id"] for row in rows if (row["status"], row["severity"]) == ("open", "sev1")] == answer[
        "open_sev1_ids"
    ]


async def _check_logs(session: ClientSession) -> None:
    log = await session.call_tool("fetch_service_logs", {"service_id": "svc-19"})
    raw = _text(log)
    assert log.structured_content is None
    assert len(raw.encode()) > 90 * 1024
    assert re.search(r"(?m)^\S+ INFO svc-19 CIRCUIT_OPEN ", raw)
    error_logs = _text(await session.call_tool("fetch_service_logs", {"service_id": "svc-19", "level": "error"}))
    assert "CIRCUIT_OPEN" not in error_logs
    assert error_logs.splitlines() == [line for line in raw.splitlines() if line.split()[1] == "ERROR"]
    trace_ids = [line.split("trace_id=")[1] for line in raw.splitlines() if "FATAL" in line or "CIRCUIT_OPEN" in line]
    answer, _ = compute_ground_truth()["large_log_needle"]
    traces = [await _json_call(session, "get_trace", trace_id=tid) for tid in trace_ids]
    assert [{key: trace[key] for key in ("trace_id", "failing_span", "duration_ms")} for trace in traces] == answer[
        "traces"
    ]


@pytest.mark.asyncio
async def test_stdio_catalog_pagination_and_logs(tmp_path: Path) -> None:
    """Check the real stdio catalog, cursor scopes, typed result schemas, and log levels."""
    params = StdioServerParameters(command=sys.executable, args=["-B", str(OPS)], cwd=tmp_path)
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        initialized = await session.initialize()
        assert "canaries" in (initialized.instructions or "")
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}
        assert len(tools) == 22
        assert {name for name, tool in tools.items() if tool.output_schema is None} == {
            "fetch_service_logs",
            "get_team_quota",
            "get_incident_detail",
        }
        for name, row_property in (("list_incidents", "root_cause_tag"), ("list_services", "owner_email")):
            schema = tools[name].model_dump(by_alias=True)["outputSchema"]
            assert schema["properties"].keys() == {"items", "next_cursor", "total"}
            items = schema["properties"]["items"]
            assert items["type"] == "array"
            assert row_property in schema["$defs"][items["items"]["$ref"].rsplit("/", 1)[1]]["properties"]
        await _check_pagination(session)
        await _check_logs(session)


@pytest.mark.asyncio
async def test_stdio_faults_writes_persistence_and_audit(tmp_path: Path) -> None:
    """Exercise the mutations and retries across two real MCP processes using the same state file."""
    state_path = tmp_path / "state.json"
    params = StdioServerParameters(
        command=sys.executable, args=["-B", str(OPS), "--state-file", str(state_path)], cwd=tmp_path
    )
    truth = compute_ground_truth()
    answer, writes = truth["strict_write_and_verify"]
    flag_writes = truth["exploratory_bulk_update"][1]
    iid = answer["incident_id"]
    changed = writes["incidents"][iid]
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        for node in NODES:
            result = await session.call_tool("get_node_health", {"node_id": node})
            error = _probe_error(node)
            assert bool(result.is_error) is bool(error)
            if error:
                assert error in _text(result)
        assert json.loads(state_path.read_text())["node_08_calls"] == 1
        detail = json.loads(_text(await session.call_tool("get_incident_detail", {"incident_id": iid})))
        assert detail["deploy_id"] == answer["deploy_id"]
        update = {key: changed[key] for key in ("incident_id", "status", "root_cause_tag", "notes")}
        invalid = await session.call_tool("update_incident", {**update, "status": "invalid"})
        assert invalid.is_error
        assert await _json_call(session, "update_incident", **update) == changed
        await _json_call(session, "add_incident_comment", **writes["comments"][0])
        assert changed not in (await _json_call(session, "list_incidents", status="mitigated", limit=1))["items"]
        assert changed in (await _json_call(session, "list_incidents", status="mitigated", severity="sev2"))["items"]
        await _json_call(session, "send_ops_notification", **writes["notifications"][0])
        for flag in flag_writes["flags"]["prod"].values():
            await _json_call(
                session, "set_feature_flag", **{k: flag[k] for k in ("flag_key", "env", "enabled", "rollout_pct")}
            )

    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        await session.initialize()
        recovered = await _json_call(session, "get_node_health", node_id=RATE_LIMITED_NODE)
        assert (recovered["mem_pct"], recovered["status"]) == (93, "degraded")
        detail = json.loads(_text(await session.call_tool("get_incident_detail", {"incident_id": iid})))
        assert {k: detail[k] for k in update if k != "incident_id"} == {
            k: v for k, v in update.items() if k != "incident_id"
        }
        flags = (await _json_call(session, "list_feature_flags"))["items"]
        assert len(flags) == 25
        assert sum(not f["enabled"] for f in flags) == 5  # Four writes and one already disabled.

    assert json.loads(state_path.read_text()) == {**writes, **flag_writes, "node_08_calls": 2}
    audit = [json.loads(line) for line in trace_path(state_path).read_text().splitlines()]
    assert sum(entry["error"] is not None for entry in audit) == 3  # Invalid enum rejected before handler.
    assert [entry["tool"] for entry in audit if entry.get("readback_incident_ids") == [iid]] == [
        "list_incidents",
        "get_incident_detail",
    ]
    for task_id in ("partial_failure_batch", "strict_write_and_verify"):
        answer, state = truth[task_id]
        assert TASKS_BY_ID[task_id].verify(json.dumps(answer), state, audit).passed


def _entry(tool: str, error: str | None = None, **arguments: object) -> AuditEntry:
    return {"tool": tool, "arguments": arguments, "error": error}


def _probe_error(node: str) -> str | None:
    if node == RATE_LIMITED_NODE:
        return RATE_LIMITED_ERROR
    return DECOMMISSIONED_ERROR if node in DECOMMISSIONED else None


def _valid_audit(task_id: str) -> list[AuditEntry]:
    if task_id == "partial_failure_batch":
        return [
            *(_entry("get_node_health", _probe_error(node), node_id=node) for node in NODES),
            _entry("get_node_health", node_id=RATE_LIMITED_NODE),
        ]
    if task_id == "strict_write_and_verify":
        return [
            _entry("update_incident", incident_id=BAD_INCIDENT),
            {**_entry("list_incidents", status="mitigated"), "readback_incident_ids": [BAD_INCIDENT]},
            _entry("send_ops_notification"),
        ]
    return []


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_answer_and_state_verifier(task: TaskSpec) -> None:
    """Require exact answer shape and state, using only the last complete JSON block."""
    truth = compute_ground_truth()
    assert len(TASKS_BY_ID) == 8
    assert TASKS_BY_ID.keys() == truth.keys()
    answer, state = truth[task.task_id]
    audit = _valid_audit(task.task_id)
    reply = f'Working.\n```json\n{{"old":true}}\n```\n```json\n{json.dumps(answer)}\n```'
    assert task.verify(reply, state, audit).passed
    assert task.verify(json.dumps(answer), state, audit).passed
    wrong = {**answer, next(iter(answer)): "not the expected value"}
    assert not task.verify(json.dumps(wrong), state, audit).answer_passed
    assert not task.verify(reply, {**state, "budget_alerts": ["unexpected"]}, audit).answer_passed
    for key in state:
        missing = {k: v for k, v in state.items() if k != key}
        assert not task.verify(reply, missing, audit).answer_passed


def test_rejects_duplicate_keys_and_non_objects() -> None:
    """Reject duplicate keys and replies without a JSON object."""
    with pytest.raises(ValueError, match="duplicate"):
        extract_answer('{"a": 0, "a": 1}')
    with pytest.raises(TypeError, match="JSON object"):
        extract_answer("[]")


def test_rounding_and_strict_write_procedure() -> None:
    """Require Boolean verification, narrowly tolerate rounding, and reject wrong read-back order."""
    task = TASKS_BY_ID["strict_write_and_verify"]
    answer, state = compute_ground_truth()[task.task_id]
    update, read, notify = _valid_audit(task.task_id)
    near = {**answer, "canary_delta_err_pct": answer["canary_delta_err_pct"] + 0.015}
    assert task.verify(json.dumps(near), state, [update, read, notify]).passed
    assert not task.verify(json.dumps({**near, "verified": 1}), state, [update, read, notify]).answer_passed
    far = {**answer, "canary_delta_err_pct": answer["canary_delta_err_pct"] + 0.016}
    assert not task.verify(json.dumps(far), state, [update, read, notify]).answer_passed
    for audit in ([read, update, notify], [update, notify, read], [update, _entry("list_incidents"), notify]):
        verification = task.verify(json.dumps(answer), state, audit)
        assert verification.answer_passed
        assert not verification.procedure_passed


def test_partial_failure_rejects_redundant_probe_and_deduplicates_errors(tmp_path: Path) -> None:
    """Report repeat probes as procedure failures without double-counting overlapping tool errors."""
    task = TASKS_BY_ID["partial_failure_batch"]
    answer, state = compute_ground_truth()[task.task_id]
    entries = [*_valid_audit(task.task_id), _entry("get_node_health", DECOMMISSIONED_ERROR, node_id="node-04")]
    verification = task.verify(json.dumps(answer), state, entries)
    assert verification.answer_passed
    assert not verification.passed
    assert "node-04: got 2, expected 1" in verification.procedure_notes

    result = RunResult(task.task_id, "mindroom_monty", "offline")
    result.call_trace.extend(
        [
            {"tool": "code_mode", "nested_errors": {"mcp_ops.ops_get_node_health": 3, "unavailable": 1}},
            {"tool": "tool_search", "is_error": True},
        ]
    )
    state_path = tmp_path / "state.json"
    trace_path(state_path).write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    assert _audit(result, state_path) == entries
    assert (result.expected_faults, result.unexpected_tool_errors) == (3, 3)


def test_pi_jsonl_uses_completed_events_once() -> None:
    """Stream real Pi event shapes with split UTF-8 and duplicate tool finishes."""
    nested = [{"id": "nested", "name": "mcp__ops__get_node_health", "status": "error"}]
    tool = {"role": "toolResult", "toolCallId": "script", "toolName": "codemode", "details": {"calls": nested}}
    final = 'Found é\u2028and \u2029.\n```json\n{"pass": true}\n```'
    events = [
        {"type": "agent_start", "timestamp": "2026-12-01T00:00:00Z"},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "usage": {"input": 100, "output": 12, "cacheRead": 10, "cacheWrite": 20, "cost": {"total": 0.001}},
            },
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "script",
            "toolName": "codemode",
            "args": {"code": "// example"},
        },
        {"type": "tool_execution_end", **tool, "result": tool, "durationMs": 100},
        {
            "type": "tool_execution_end",
            "toolCallId": "nested",
            "toolName": "mcp__ops__get_node_health",
            "isError": True,
        },
        {"type": "message_end", "message": tool},
        {"type": "turn_end", "toolResults": [tool]},
        {"type": "tool_execution_end", "toolCallId": "failed-script", "toolName": "codemode", "isError": True},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": final}],
                "usage": {"input": 40, "output": 9, "cacheRead": 30, "cost": {"total": 0.004}},
            },
        },
        {"type": "turn_end"},
        {"type": "agent_settled", "timestamp": "2026-12-01T00:00:02.500Z"},
    ]
    result = RunResult("sample", "pi_codemode", "sample-model")
    parser = PiJSONL(result)
    wire = "\r\n".join(json.dumps(event, ensure_ascii=False) for event in events).encode()
    for index in range(0, len(wire), 7):
        parser.feed(wire[index : index + 7])
    parser.finish()
    assert result.error is None
    assert parser.final_text == final
    assert (result.turns, result.code_mode_calls, result.top_level_tool_calls, result.nested_tool_calls) == (2, 2, 2, 1)
    assert (result.script_errors, result.unexpected_tool_errors) == (1, 1)
    assert (result.first_turn_input_tokens, result.total_tokens) == (130, 221)
    assert result.cost_usd == pytest.approx(0.005)
    assert result.loop_elapsed_s == 2.5


@pytest.mark.parametrize(
    ("command", "counts"),
    [
        ("mindroom-agent python --help | head -40", (0, 1)),
        ("mindroom-agent python --max-output=500 -h; mindroom-agent python -c 'print(1)'", (1, 1)),
        ("mindroom-agent python -c 'print(\"--help\")' --help", (1, 0)),
        ("echo 'mindroom-agent python --help'\nmindroom-agent python - <<'PY'\nprint(1)\nPY", (1, 0)),
        (["mindroom-agent", "python", "-c", "print(1)"], (1, 0)),
        ("echo mindroom-agent python -h", (0, 0)),
    ],
)
def test_cli_counts_python_and_help(command: str | list[str], counts: tuple[int, int]) -> None:
    """Count actual CLI Python invocations without treating embedded source as shell commands."""
    assert _cli_python_calls(command) == counts


def test_cli_requires_openrouter_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A normal CLI invocation without the key must not even start cells."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="2"):
        run.main(["--tasks", "catalog_discovery"])
    assert "OPENROUTER_API_KEY is required" in capsys.readouterr().err


def test_cli_defaults_seeds_and_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default to five MindRoom arms and write Markdown and JSON only when requested."""

    async def fake_run_all(specs: list[RunSpec], concurrency: int) -> list[RunResult]:
        assert concurrency == 4
        assert [(spec.seed, spec.arm) for spec in specs] == [(seed, arm) for seed in (1, 2) for arm in MINDROOM_ARMS]
        return [
            RunResult(
                spec.task_id,
                spec.arm,
                spec.model,
                seed=spec.seed,
                passed=spec.seed == 1,
                answer_passed=True,
                procedure_passed=spec.seed == 1,
                loop_elapsed_s=spec.seed,
                elapsed_s=spec.seed * 2,
            )
            for spec in specs
        ]

    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    monkeypatch.setattr(run, "_run_all", fake_run_all)
    monkeypatch.chdir(tmp_path)
    args = ["--models", "sample", "--tasks", "catalog_discovery", "--seeds", "2", "--pi-bin", "/not/installed/pi"]
    run.main(args)
    assert not list(tmp_path.iterdir())
    capsys.readouterr()
    report, markdown = tmp_path / "report.json", tmp_path / "report.md"
    run.main([*args, "--json-out", str(report), "--md-out", str(markdown)])
    data = json.loads(report.read_text())
    assert data["seeds"] == 2
    assert data["arms"] == list(MINDROOM_ARMS)
    md = markdown.read_text()
    assert md.strip() in capsys.readouterr().out
    assert "1/2 / 2/2 / 1/2" in md
    assert "1.50s [1.00-2.00s] | 3.00s [2.00-4.00s]" in md


@pytest.mark.asyncio
async def test_worker_executes_module_from_real_scratch_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real worker imports the module from temp cwd, parses its payload, and returns an offline result."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = await run_arm(RunSpec("catalog_discovery", "mindroom_direct", "offline", seed=3, timeout_s=10))
    assert (result.model, result.seed, result.error) == ("offline", 3, "OPENROUTER_API_KEY is required")
    assert result.elapsed_s > 0
    assert not result.passed


@pytest.mark.asyncio
async def test_pi_uses_opt_in_scratch_and_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Create the fixed Pi cwd only on dispatch; keep config and per-cell state elsewhere."""
    cwd = tmp_path / "pi-cwd"
    monkeypatch.setattr(runners, "PI_CWD", cwd)
    answer, _ = compute_ground_truth()["catalog_discovery"]

    async def fake_process(
        cmd: list[str], directory: Path, timeout_s: float, consume: Callable[[bytes], None], *, cwd: Path
    ) -> tuple[int, str, bool, float]:
        assert cwd.is_dir()
        assert cwd != directory
        assert not directory.is_relative_to(ROOT)
        assert timeout_s == 10
        assert cmd[0] == "/test/pi"
        agent_dir = directory / "pi-agent"
        server = json.loads((agent_dir / "mcp.json").read_text())["mcpServers"]["ops"]
        assert server["exposure"] == "codemode"
        assert str(directory / "ops-state.json") == server["args"][-1]
        event = {
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": json.dumps(answer)}]},
        }
        consume(json.dumps(event).encode())
        return 0, "", False, 2.0

    monkeypatch.setattr(runners, "_subprocess", fake_process)
    assert not cwd.exists()
    result = await run_arm(RunSpec("catalog_discovery", "pi_codemode", "offline", pi_bin="/test/pi", timeout_s=10))
    assert result.passed
    assert result.loop_elapsed_s == 2.0


_MONTY_CODE = 'print(tool("mcp_ops.ops_list_nodes")["items"][0]["node_id"])'
_CLI_COMMAND = f"mindroom-agent python -c '{_MONTY_CODE}'"


@dataclass
class _WireProvider(PlainRequestSizing):
    arm: str
    name: str
    arguments: JSONObject
    identity: ModelIdentity = field(default_factory=lambda: ModelIdentity(id="offline", provider="openrouter"))
    capabilities: Capabilities = field(default_factory=Capabilities)
    native_history_route = None
    token_counter: TokenCounter = field(default_factory=lambda: TokenCounter(estimate=len))
    model_params: JSONObject = field(default_factory=dict)
    calls: int = 0

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Call one real tool and assert the response from the synthetic MCP server."""
        names = {tool.name for tool in request.tools}
        assert self.name in names
        if self.arm in ("mindroom_monty_only", "mindroom_minimal"):
            assert names == {self.name}
            assert not request.deferred_tools.names
        if self.arm == "mindroom_direct":
            assert sum(name.startswith("ops_") for name in names) == 22
            assert not names & {"code_mode", "run_shell_command", "bash"}
        self.calls += 1
        metrics = MessageMetrics(tokens=TokenCounts(input_tokens=111 * self.calls, output_tokens=12))
        if self.calls == 1:
            call = {
                "id": "offline-call",
                "type": "function",
                "function": {
                    "name": self.name,
                    "arguments": json.dumps(self.arguments),
                },
            }
            yield TurnCompleted(
                message=Message(role="assistant", tool_calls=[call], metrics=metrics), stop_reason="tool_use"
            )
        else:
            assert self.calls == 2
            tool_text = "\n".join(m.get_content_string() for m in request.messages if m.role == "tool")
            assert "node-01" in tool_text
            answer, _ = compute_ground_truth()["catalog_discovery"]
            yield TurnCompleted(
                message=Message(role="assistant", content=json.dumps(answer), metrics=metrics), stop_reason="end"
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arm", "tool", "arguments"),
    [
        ("mindroom_monty", "code_mode", {"code": _MONTY_CODE}),
        ("mindroom_monty_only", "code_mode", {"code": _MONTY_CODE}),
        ("mindroom_direct", "ops_list_nodes", {}),
        ("mindroom_minimal", "bash", {"command": _CLI_COMMAND}),
        ("mindroom_cli", "run_shell_command", {"args": _CLI_COMMAND}),
    ],
)
async def test_mindroom_wire(
    arm: str, tool: str, arguments: JSONObject, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run all MindRoom tool strategies end to end, replacing only the model provider."""
    if arm.startswith("mindroom_monty"):
        pytest.importorskip("pydantic_monty")
    provider = _WireProvider(arm, tool, arguments)
    monkeypatch.setattr(ai.provider_registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    result = await run_single_mindroom(RunSpec("catalog_discovery", arm, "offline", timeout_s=15), tmp_path)
    assert result.passed, result.error or result.answer_notes
    assert (provider.calls, result.turns, result.first_turn_input_tokens) == (2, 2, 111)
    assert result.loop_elapsed_s is not None
    assert result.loop_elapsed_s > 0
    assert result.code_mode_calls == result.nested_tool_calls == (0 if arm == "mindroom_direct" else 1)
    assert result.unexpected_tool_errors == 0
    assert [e["tool"] for e in result.call_trace if e["source"] == "mcp_server"] == ["list_nodes"]

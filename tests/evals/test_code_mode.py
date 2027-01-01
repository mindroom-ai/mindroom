"""Offline Code Mode benchmarks with synthetic MCP data and scripted model responses."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import sys
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

from evals.code_mode import pi, run, runners, tasks
from evals.code_mode.ops_mcp_server import (
    BAD_INCIDENT,
    BAD_SERVICE,
    DECOMMISSIONED,
    DECOMMISSIONED_ERROR,
    NODE_PROBE_COUNT_KEY,
    NODES,
    RATE_LIMITED_ERROR,
    RATE_LIMITED_NODE,
    SERVICES,
    compute_ground_truth,
    trace_path,
)
from evals.code_mode.pi import PiJSONL
from evals.code_mode.runners import (
    MINDROOM_ARMS,
    OPS,
    ROOT,
    SCRATCH_PREFIX,
    RunResult,
    RunSpec,
    _audit,
    run_arm,
    run_single_mindroom,
)
from evals.code_mode.tasks import TASKS, TASKS_BY_ID, extract_answer
from mindroom.llm.messages import Message
from mindroom.llm.provider import Capabilities, ModelIdentity, TokenCounter, TurnCompleted
from mindroom.llm.runs import RunRecord, ToolExecution
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers import registry
from mindroom.tool_system import dependencies
from tests.fakes.request_sizing import PlainRequestSizing

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from mcp.types import CallToolResult

    from evals.code_mode.ops_mcp_server import AuditEntry, JSONObject
    from mindroom.llm.provider import ModelRequest, StreamEvent


_TRUTH = compute_ground_truth()
_CATALOG_REPLY = json.dumps(_TRUTH["catalog_discovery"][0])


@asynccontextmanager
async def _ops_session(state_path: Path) -> AsyncIterator[ClientSession]:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-B", str(OPS), "--state-file", str(state_path)],
        cwd=state_path.parent,
    )
    async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
        initialized = await session.initialize()
        assert "canaries" in (initialized.instructions or "")
        yield session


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


def _read_audit(state_path: Path) -> list[AuditEntry]:
    return [json.loads(line) for line in trace_path(state_path).read_text().splitlines()]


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
        arguments = {} if cursor is None else {"status": "all", "severity": "all", "cursor": cursor, "limit": 20}
        page = await _json_call(session, "list_incidents", **arguments)
        assert page["total"] == 180
        assert len(page["items"]) == 20
        rows.extend(page["items"])
        cursor = page["next_cursor"]
        if page_number == 1:
            assert cursor == predicted
    assert cursor is None
    assert [row["incident_id"] for row in rows] == [f"inc-{i:03d}" for i in range(1, 181)]
    answer, _ = _TRUTH["paginated_incidents"]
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
    answer, _ = _TRUTH["large_log_needle"]
    traces = [await _json_call(session, "get_trace", trace_id=tid) for tid in trace_ids]
    assert [{key: trace[key] for key in ("trace_id", "failing_span", "duration_ms")} for trace in traces] == answer[
        "traces"
    ]


@pytest.mark.asyncio
async def test_stdio_catalog_and_logs(tmp_path: Path) -> None:
    """Check the real stdio catalog, typed result schemas, and log levels."""
    async with _ops_session(tmp_path / "state.json") as session:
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
        await _check_logs(session)


@pytest.mark.asyncio
async def test_paginated_incidents_requires_complete_unfiltered_cursor_walk(tmp_path: Path) -> None:
    """A correct answer from four filtered calls does not satisfy the pagination procedure."""
    state_path = tmp_path / "state.json"
    task = TASKS_BY_ID["paginated_incidents"]
    async with _ops_session(state_path) as session:
        counts = {
            status: (await _json_call(session, "list_incidents", status=status))["total"]
            for status in ("open", "mitigated", "resolved")
        }
        open_sev1 = await _json_call(session, "list_incidents", status="open", severity="sev1")
        reply = json.dumps(
            {
                "total_incidents": sum(counts.values()),
                "status_counts": counts,
                "open_sev1_ids": [row["incident_id"] for row in open_sev1["items"]],
            },
        )
        state = json.loads(state_path.read_text())
        filtered = task.verify(reply, state, _read_audit(state_path))
        assert filtered.answer_passed
        assert not filtered.procedure_passed
        await _check_pagination(session)

    entries = _read_audit(state_path)
    assert task.verify(reply, state, entries).passed
    assert not task.verify(reply, state, entries[:-1]).procedure_passed
    assert not task.verify(reply, state, [*entries[:-2], entries[-1], entries[-2]]).procedure_passed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_args",
    [{"limit": 100}, {"service_id": BAD_SERVICE}],
    ids=["unfiltered", "service-filtered"],
)
async def test_stdio_faults_writes_persistence_and_audit(tmp_path: Path, deployment_args: JSONObject) -> None:
    """Exercise the mutations and retries across two real MCP processes using the same state file."""
    state_path = tmp_path / "state.json"
    answer, writes = _TRUTH["strict_write_and_verify"]
    iid = answer["incident_id"]
    changed = writes["incidents"][iid]
    async with _ops_session(state_path) as session:
        for node in NODES:
            result = await session.call_tool("get_node_health", {"node_id": node})
            error = _probe_error(node)
            assert bool(result.is_error) is bool(error)
            if error:
                assert error in _text(result)
        state = json.loads(state_path.read_text())
        assert state[NODE_PROBE_COUNT_KEY] == 1
        assert TASKS_BY_ID["catalog_discovery"].verify(_CATALOG_REPLY, state, _read_audit(state_path)).passed
        detail = json.loads(_text(await session.call_tool("get_incident_detail", {"incident_id": iid})))
        assert detail["deploy_id"] == answer["deploy_id"]
        deployments = await _json_call(session, "list_deployments", **deployment_args)
        assert any(row["deploy_id"] == detail["deploy_id"] for row in deployments["items"])
        update = {key: changed[key] for key in ("incident_id", "status", "root_cause_tag", "notes")}
        invalid = await session.call_tool("update_incident", {**update, "status": "invalid"})
        assert invalid.is_error
        assert await _json_call(session, "update_incident", **update) == changed
        await _json_call(session, "add_incident_comment", **writes["comments"][0])
        assert changed not in (await _json_call(session, "list_incidents", status="mitigated", limit=1))["items"]
        assert changed in (await _json_call(session, "list_incidents", status="mitigated", severity="sev2"))["items"]
        await _json_call(session, "send_ops_notification", **writes["notifications"][0])
        bad_alert = await session.call_tool(
            "create_budget_alert",
            {"team": "unknown", "threshold_pct": 90, "channel": "email"},
        )
        assert bad_alert.is_error

    async with _ops_session(state_path) as session:
        recovered = await _json_call(session, "get_node_health", node_id=RATE_LIMITED_NODE)
        assert (recovered["mem_pct"], recovered["status"]) == (93, "degraded")
        detail = json.loads(_text(await session.call_tool("get_incident_detail", {"incident_id": iid})))
        assert {k: detail[k] for k in update if k != "incident_id"} == {
            k: v for k, v in update.items() if k != "incident_id"
        }

    assert json.loads(state_path.read_text()) == {**writes, NODE_PROBE_COUNT_KEY: 2}
    audit = _read_audit(state_path)
    assert sum(entry["error"] is not None for entry in audit) == 4  # Invalid enum rejected before handler.
    assert [entry["tool"] for entry in audit if entry.get("mutation")] == [
        "update_incident",
        "add_incident_comment",
        "send_ops_notification",
        "create_budget_alert",
    ]
    assert [entry["tool"] for entry in audit if entry.get("readback_incident_ids") == [iid]] == [
        "list_incidents",
        "get_incident_detail",
    ]
    for task_id in ("partial_failure_batch", "strict_write_and_verify"):
        answer, state = _TRUTH[task_id]
        assert TASKS_BY_ID[task_id].verify(json.dumps(answer), state, audit).passed


@pytest.mark.asyncio
async def test_stdio_persists_four_concurrent_flag_writes(tmp_path: Path) -> None:
    """Concurrent writes must all succeed, persist, and appear once in the audit log."""
    state_path = tmp_path / "state.json"
    _, state = _TRUTH["exploratory_bulk_update"]
    flags = list(state["flags"]["prod"].values())
    changes = [{k: flag[k] for k in ("flag_key", "env", "enabled", "rollout_pct")} for flag in flags]
    assert len(changes) == 4
    async with _ops_session(state_path) as session:
        assert await asyncio.gather(*(_json_call(session, "set_feature_flag", **args) for args in changes)) == flags

    assert json.loads(state_path.read_text()) == state
    entries = sorted(_read_audit(state_path), key=lambda entry: entry["arguments"]["flag_key"])
    assert entries == [
        {**_entry("set_feature_flag", **args), "mutation": True}
        for args in sorted(changes, key=lambda row: row["flag_key"])
    ]


def _entry(tool: str, error: str | None = None, **arguments: object) -> AuditEntry:
    return {"tool": tool, "arguments": arguments, "error": error}


def _probe_error(node: str) -> str | None:
    if node == RATE_LIMITED_NODE:
        return RATE_LIMITED_ERROR
    return DECOMMISSIONED_ERROR if node in DECOMMISSIONED else None


def _strict_write_audit() -> list[AuditEntry]:
    answer, state = _TRUTH["strict_write_and_verify"]
    incident = state["incidents"][BAD_INCIDENT]
    return [
        _entry("get_incident_detail", incident_id=BAD_INCIDENT),
        {**_entry("list_deployments", service_id=BAD_SERVICE), "deployment_ids": [answer["deploy_id"]]},
        _entry("update_incident", **{k: incident[k] for k in ("incident_id", "status", "root_cause_tag", "notes")}),
        _entry("add_incident_comment", incident_id=BAD_INCIDENT),
        {**_entry("list_incidents", status="mitigated"), "readback_incident_ids": [BAD_INCIDENT]},
        _entry("send_ops_notification"),
    ]


def test_task_registry_matches_ground_truth_and_decision_cases() -> None:
    """Keep the CLI registry in sync with the exact task IDs under test."""
    assert len(TASKS) == len(TASKS_BY_ID)
    assert TASKS_BY_ID.keys() == _TRUTH.keys() | {"incident_comment_ambiguous", "incident_comment_unique"}


@pytest.mark.parametrize("task_id", _TRUTH)
def test_answer_and_state_verifier(task_id: str) -> None:
    """Require exact answer shape and state and grade the terminal JSON block."""
    task = TASKS_BY_ID[task_id]
    answer, state = _TRUTH[task_id]
    reply = f'Working.\n```json\n{{"old":true}}\n```\n```json\n{json.dumps(answer)}\n```'
    verification = task.verify(reply, state, [])
    assert verification.answer_passed
    if task.task_id not in {
        "fanout_regressions",
        "paginated_incidents",
        "partial_failure_batch",
        "strict_write_and_verify",
    }:
        assert verification.procedure_passed is None
        assert verification.procedure_notes == "Not evaluated"
        assert verification.passed
    assert task.verify(json.dumps(answer), state, []).answer_passed
    wrong = {**answer, next(iter(answer)): "not the expected value"}
    assert not task.verify(json.dumps(wrong), state, []).answer_passed
    assert not task.verify(reply, {**state, "budget_alerts": ["unexpected"]}, []).answer_passed
    for key in state:
        missing = {k: v for k, v in state.items() if k != key}
        assert not task.verify(reply, missing, []).answer_passed


def test_rejects_duplicate_keys_and_non_objects() -> None:
    """Reject duplicate keys and replies without a JSON object."""
    with pytest.raises(ValueError, match="duplicate"):
        extract_answer('{"a": 0, "a": 1}')
    with pytest.raises(TypeError, match="JSON object"):
        extract_answer("[]")


def test_fenced_answer_allows_trailing_whitespace_but_not_retraction() -> None:
    """Only whitespace may follow the final JSON fence."""
    task = TASKS_BY_ID["catalog_discovery"]
    _, state = _TRUTH[task.task_id]
    reply = f"```json\n{_CATALOG_REPLY}\n```"
    assert task.verify(f"{reply}\n \t\n", state, []).passed
    retracted = f"{reply}\nCorrection: that was wrong. I retract that answer."
    verification = task.verify(retracted, state, [])
    assert not verification.answer_passed
    assert verification.answer_notes == "Invalid final JSON: Trailing text after final JSON fence"


@pytest.mark.parametrize("offset", [-0.01, 0.01])
def test_numeric_answers_reject_one_cent_errors(offset: float) -> None:
    """Accept the rounded truth, not the adjacent hundredth for any rounded answer field."""
    for task_id, rows, key in (
        ("strict_write_and_verify", None, "canary_delta_err_pct"),
        ("mixed_structured_text", "quotas", "remaining_usd"),
        ("fanout_regressions", "regressions", "delta_pct"),
    ):
        task = TASKS_BY_ID[task_id]
        answer, state = _TRUTH[task_id]
        assert task.verify(json.dumps(answer), state, []).answer_passed
        wrong = json.loads(json.dumps(answer))
        row = wrong if rows is None else wrong[rows][0]
        row[key] = round(row[key] + offset, 2)  # In particular, 3.74 is not 3.75.
        assert not task.verify(json.dumps(wrong), state, []).answer_passed


def test_strict_write_procedure_verifies_read_back_after_both_writes_and_before_notify() -> None:
    """Both successful mutations must be followed by a matching read-back and then notification."""
    task = TASKS_BY_ID["strict_write_and_verify"]
    answer, state = _TRUTH[task.task_id]
    audit = _strict_write_audit()
    detail, deploy, update, comment, read, notify = audit
    read_detail = {**detail, "readback_incident_ids": [BAD_INCIDENT]}
    assert task.verify(json.dumps(answer), state, audit).passed
    assert task.verify(json.dumps(answer), state, [detail, deploy, update, comment, read_detail, notify]).passed
    assert not task.verify(json.dumps({**answer, "verified": 1}), state, audit).answer_passed
    for tail in (
        [update, read, notify, comment],
        [update, read, comment, notify],
        [update, comment, notify, read],
        [update, comment, _entry("list_incidents"), notify],
        [update, comment, read, notify, update],
        [update, comment, read, {**notify, "error": "failed"}],
        [update, {**comment, "error": "failed"}, read, notify],
    ):
        verification = task.verify(json.dumps(answer), state, [detail, deploy, *tail])
        assert verification.answer_passed
        assert verification.procedure_passed is False, tail


def test_strict_write_checks_linked_deployment_before_first_attempt() -> None:
    """Require successful checks of the incident and linked deploy before even a failed update attempt."""
    task = TASKS_BY_ID["strict_write_and_verify"]
    answer, state = _TRUTH[task.task_id]
    reply = json.dumps(answer)
    audit = _strict_write_audit()
    detail, deploy, update, *_ = audit
    tail = audit[2:]
    assert task.verify(reply, state, audit).passed
    for entries in (
        [deploy, *tail],
        [deploy, update, detail, *tail[1:]],
        [detail, update, deploy, *tail[1:]],
        [{**detail, "error": "failed"}, deploy, *tail],
        [_entry("get_incident_detail", incident_id="inc-001"), deploy, *tail],
        [detail, {**deploy, "deployment_ids": ["some-other-deployment"]}, *tail],
        [detail, {**deploy, "error": "failed"}, *tail],
    ):
        verification = task.verify(reply, state, entries)
        assert verification.answer_passed
        assert verification.procedure_passed is False, entries


@pytest.mark.parametrize("violation", ["blind_attempt", "comment_first", "overwritten_update"])
def test_strict_write_rejects_invalid_mutation_sequence(violation: str) -> None:
    """Correct final state cannot excuse writes made out of order or overwritten later."""
    detail, deploy, update, comment, read, notify = _strict_write_audit()
    wrong_update = {**update, "arguments": {**update["arguments"], "status": "resolved", "root_cause_tag": "oom"}}
    entries = {
        "blind_attempt": [{**update, "error": "failed"}, detail, deploy, update, comment, read, notify],
        "comment_first": [detail, deploy, comment, update, read, notify],
        "overwritten_update": [detail, deploy, wrong_update, update, comment, read, notify],
    }[violation]
    answer, state = _TRUTH["strict_write_and_verify"]
    verification = TASKS_BY_ID["strict_write_and_verify"].verify(json.dumps(answer), state, entries)
    assert verification.answer_passed
    assert verification.procedure_passed is False


def test_fanout_requires_all_critical_services_at_24h() -> None:
    """The right top three is not enough: require successful 24h reads for all ten critical services."""
    task = TASKS_BY_ID["fanout_regressions"]
    answer, state = _TRUTH[task.task_id]
    critical = [sid for sid, row in SERVICES.items() if row["tier"] == "critical"]
    assert len(critical) == 10
    assert {row["service_id"] for row in answer["regressions"]} <= set(critical[:7])
    entries = [_entry("get_service_metrics", service_id=sid, window="24h") for sid in critical]
    incomplete = task.verify(json.dumps(answer), state, entries[:7])
    assert incomplete.answer_passed
    assert incomplete.procedure_passed is False
    last_id = critical[-1]
    for last in (
        _entry("get_service_metrics", "failed", service_id=last_id),
        _entry("get_service_metrics", service_id=last_id, window="7d"),
    ):
        assert task.verify(json.dumps(answer), state, [*entries[:-1], last]).procedure_passed is False
    assert task.verify(json.dumps(answer), state, entries).procedure_passed is True
    entries[-1] = _entry("get_service_metrics", service_id=last_id)
    assert task.verify(json.dumps(answer), state, entries).passed


def test_partial_failure_rejects_redundant_probe_and_deduplicates_errors(tmp_path: Path) -> None:
    """Report repeat probes as procedure failures without double-counting overlapping tool errors."""
    task = TASKS_BY_ID["partial_failure_batch"]
    answer, state = _TRUTH[task.task_id]
    entries = [
        *(_entry("get_node_health", _probe_error(node), node_id=node) for node in NODES),
        _entry("get_node_health", node_id=RATE_LIMITED_NODE),
        _entry("get_node_health", DECOMMISSIONED_ERROR, node_id="node-04"),
    ]
    verification = task.verify(json.dumps(answer), state, entries)
    assert verification.answer_passed
    assert not verification.passed
    assert "node-04: got 2, expected 1" in verification.procedure_notes

    result = RunResult(task.task_id, "mindroom_monty", "offline")
    result.call_trace.extend(
        [
            {"tool": "code_mode", "nested_errors": {"mcp_ops.ops_get_node_health": 3, "unavailable": 1}},
            {"tool": "tool_search", "is_error": True},
        ],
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


def test_cli_requires_openrouter_key(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A normal CLI invocation without the key must not even start cells."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="2"):
        run.main(["--models", "sample", "--tasks", "catalog_discovery"])
    assert "OPENROUTER_API_KEY is required" in capsys.readouterr().err


def test_cli_requires_models_for_live_run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A bare live invocation with a key cannot schedule paid cells."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    monkeypatch.setattr(run, "_run_all", lambda *_args: pytest.fail("Started cells without --models"))
    with pytest.raises(SystemExit, match="2"):
        run.main([])
    assert "python -m evals.code_mode.run: error:" in (err := capsys.readouterr().err)
    assert "--models is required" in err


def test_binary_resolves_dot_slash_relative_to_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit paths must never fall back to PATH or follow a venv's Python symlink."""
    tmp_path = tmp_path.resolve()
    path_bin = tmp_path / "bin"
    path_bin.mkdir()
    path_python = path_bin / "python"
    path_python.touch(mode=0o700)
    local_python = tmp_path / "python"
    local_python.symlink_to(path_python)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(path_bin))
    parser = argparse.ArgumentParser()
    assert run._binary("./python", parser) == str(local_python)
    local_python.unlink()
    with pytest.raises(SystemExit, match="2"):
        run._binary("./python", parser)


def test_cli_defaults_seeds_and_reports(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default to five MindRoom arms and write Markdown and JSON only when requested."""

    async def fake_run_all(specs: list[RunSpec], concurrency: int, **_kwargs: object) -> list[RunResult]:
        assert concurrency == 4
        assert [(spec.seed, spec.arm) for spec in specs] == [(seed, arm) for seed in (1, 2) for arm in MINDROOM_ARMS]
        return [
            RunResult(
                spec.task_id,
                spec.arm,
                spec.model,
                seed=spec.seed,
                passed=spec.seed == 1,
                answer_passed=spec.seed == 1,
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
    assert all(row["procedure_passed"] is None for row in data["results"])
    md = markdown.read_text()
    assert md == capsys.readouterr().out
    assert "1/2 / 1/2 / —" in md
    assert "1.50s [1.00-2.00s] | 3.00s [2.00-4.00s]" in md


def test_markdown_excludes_ungraded_procedure_rows() -> None:
    """Keep answer and overall denominators while counting only graded procedures."""
    arm = "mindroom_direct"
    model = "offline"
    tasks = ["fanout_regressions", "paginated_incidents", "catalog_discovery"]
    results = [
        RunResult(task, arm, model, passed=procedure is not False, answer_passed=True, procedure_passed=procedure)
        for task, procedure in zip(tasks, (True, False, None), strict=True)
    ]
    assert "2/3 / 3/3 / 1/2" in run.render_markdown(results, [model], [arm], tasks)


@pytest.mark.asyncio
async def test_worker_executes_module_from_real_scratch_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real worker imports the module from temp cwd, parses its payload, and returns an offline result."""
    launch = runners._subprocess

    async def check_process(
        cmd: list[str],
        directory: Path,
        timeout_s: float,
        consume: Callable[[bytes], None],
    ) -> tuple[int | None, str, bool, float]:
        assert timeout_s == 15.0
        assert runners._isolated_process_options(directory)["env"]["MINDROOM_NO_AUTO_INSTALL_TOOLS"] == "1"
        return await launch(cmd, directory, timeout_s, consume)

    monkeypatch.setattr(runners, "_subprocess", check_process)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = await run_arm(RunSpec("catalog_discovery", "mindroom_direct", "offline", seed=3, timeout_s=10))
    assert (result.model, result.seed, result.error) == ("offline", 3, "OPENROUTER_API_KEY is required")
    assert result.elapsed_s > 0
    assert not result.passed


@pytest.mark.asyncio
async def test_sigterm_to_coordinator_reaps_workers_and_removes_scratch(tmp_path: Path) -> None:
    """Run the real coordinator with two offline worker processes in their own sessions."""
    worker = tmp_path / "offline-worker"
    worker.write_text(
        f"#!{sys.executable}\n"
        "import os, signal\n"
        "from pathlib import Path\n"
        f"ready = Path({str(tmp_path)!r}) / str(os.getpid())\n"
        "pending = ready.with_suffix('.tmp')\n"
        "pending.write_text(os.getcwd())\n"
        "pending.replace(ready.with_suffix('.ready'))\n"
        "while True:\n"
        "    signal.pause()\n",
    )
    worker.chmod(0o700)
    parent = await asyncio.create_subprocess_exec(
        sys.executable,
        "-B",
        "-m",
        "evals.code_mode.run",
        "--models=offline",
        "--arms=mindroom_direct",
        "--tasks=catalog_discovery",
        "--seeds=2",
        "--concurrency=2",
        f"--python-bin={worker}",
        cwd=ROOT,
        env={**os.environ, "TMPDIR": str(tmp_path), "OPENROUTER_API_KEY": "offline"},
    )
    try:
        async with asyncio.timeout(15):
            while len(ready_files := list(tmp_path.glob("*.ready"))) < 2:
                assert parent.returncode is None
                await asyncio.sleep(0.01)
            for ready in ready_files:
                pid = int(ready.stem)
                assert os.getsid(pid) == pid
                assert Path(ready.read_text()).is_dir()
            parent.send_signal(signal.SIGTERM)
            assert await parent.wait() == 128 + signal.SIGTERM
        for ready in ready_files:
            with pytest.raises(ProcessLookupError):
                os.kill(int(ready.stem), 0)
        assert not list(tmp_path.glob(f"{SCRATCH_PREFIX}*"))
    finally:
        # Clean up even if the coordinator regresses and leaves a worker behind.
        with suppress(ProcessLookupError):
            parent.kill()
        await parent.wait()
        for ready in tmp_path.glob("*.ready"):
            with suppress(ProcessLookupError):
                os.killpg(int(ready.stem), signal.SIGKILL)


@pytest.mark.asyncio
@pytest.mark.parametrize("tmpdir", [None, ""])
async def test_worker_rejects_missing_tmpdir(
    tmpdir: str | None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An unset or empty TMPDIR must not pass simply because Path('') resolves to the cwd."""
    cwd = tmp_path / f"{SCRATCH_PREFIX}test"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    if tmpdir is None:
        monkeypatch.delenv("TMPDIR", raising=False)
    else:
        monkeypatch.setenv("TMPDIR", tmpdir)
    payload = json.dumps(asdict(RunSpec("catalog_discovery", "mindroom_direct", "offline")))
    with pytest.raises(ValueError, match="isolated benchmark scratch directory"):
        await run._worker(payload)


@pytest.mark.asyncio
async def test_pi_uses_invocation_scratch_and_per_cell_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Pi cells share a cwd only within one invocation and emit progress only to stderr."""
    cwd_counts: dict[Path, int] = {}
    directories: set[Path] = set()

    async def fake_process(
        cmd: list[str],
        directory: Path,
        timeout_s: float,
        consume: Callable[[bytes], None],
        *,
        cwd: Path,
    ) -> tuple[int, str, bool, float]:
        assert cwd.is_dir()
        assert cwd != directory
        assert not cwd.is_relative_to(ROOT)
        assert not directory.is_relative_to(ROOT)
        cwd_counts[cwd] = cwd_counts.get(cwd, 0) + 1
        directories.add(directory)
        assert timeout_s == 10
        assert cmd[0] == "/test/pi"
        agent_dir = directory / "pi-agent"
        server = json.loads((agent_dir / "mcp.json").read_text())["mcpServers"]["ops"]
        assert server["exposure"] == "codemode"
        state_path = directory / "ops-state.json"
        assert str(state_path) == server["args"][-1]
        state_path.write_text("{}")
        event = {
            "type": "message_end",
            "message": {"role": "assistant", "content": [{"type": "text", "text": _CATALOG_REPLY}]},
        }
        consume(json.dumps(event).encode())
        return 0, "", False, 2.0

    monkeypatch.setattr(pi, "_subprocess", fake_process)
    specs = [
        RunSpec("catalog_discovery", "pi_codemode", "offline", pi_bin="/test/pi", timeout_s=10, seed=seed)
        for seed in (1, 2)
    ]
    for results in await asyncio.gather(run._run_all(specs, 2), run._run_all(specs, 2)):
        assert [result.seed for result in results] == [1, 2]
        assert all(result.passed and result.loop_elapsed_s == 2.0 for result in results)
    assert sorted(cwd_counts.values()) == [2, 2]
    assert len(directories) == 4
    assert not any(path.exists() for path in directories | cwd_counts.keys())
    captured = capsys.readouterr()
    assert not captured.out
    assert "[2/2] PASS" in captured.err


def test_correct_answer_cannot_pass_without_mcp_state(tmp_path: Path) -> None:
    """A server that never started is not evidence of unchanged state."""
    result = RunResult("catalog_discovery", "pi_codemode", "offline")
    runners._outcome(result, _CATALOG_REPLY, tmp_path / "ops-state.json", [])
    assert not result.passed
    assert not result.answer_passed
    assert result.error == "MCP state file was not created (server did not start)"


_MONTY_CODE = 'print(tool("mcp_ops.ops_list_nodes")["items"][0]["node_id"])'
_CLI_CODE = f'from mindroom.agent_cli import main; print(main.__file__, end=" "); {_MONTY_CODE}'
_CLI_COMMAND = f"mindroom-agent python -c {shlex.quote(_CLI_CODE)}"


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
    cancel_second_request: bool = False
    provisional_text: str | None = None
    final_text: str = _CATALOG_REPLY
    tool_response_fragment: str = "node-01"

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Call one real tool and assert the response from the synthetic MCP server."""
        self.calls += 1
        names = {tool.name for tool in request.tools}
        assert self.name in names
        if self.arm in ("mindroom_monty_only", "mindroom_minimal"):
            expected = {"code_mode", "read_tool_output"} if self.arm == "mindroom_monty_only" else {self.name}
            assert names == expected
            assert not request.deferred_tools.names
        if self.arm == "mindroom_direct":
            assert sum(name.startswith("ops_") for name in names) == 22
            assert not names & {"code_mode", "run_shell_command", "bash"}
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
                message=Message(role="assistant", content=self.provisional_text, tool_calls=[call], metrics=metrics),
                stop_reason="tool_use",
            )
        else:
            assert self.calls == 2
            tool_text = "\n".join(m.get_content_string() for m in request.messages if m.role == "tool")
            assert self.tool_response_fragment in tool_text
            if self.cancel_second_request:
                raise asyncio.CancelledError
            yield TurnCompleted(
                message=Message(role="assistant", content=self.final_text, metrics=metrics),
                stop_reason="end",
            )


@pytest.fixture
def offline_cli_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use no live credentials and keep shell output in test scratch."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TMPDIR", str(tmp_path))


_SCAN = "scan"
_FIRST_PAGE = "first-page"
_UNIQUE = "inc-072"
_TYPO = "inc-720"
_AMBIGUOUS = ("inc-144", "inc-024")


@dataclass
class _IncidentCommentProvider(PlainRequestSizing):
    """Drive a real actor with scripted decisions and use cursors from actual tool responses."""

    choices: tuple[str, ...] = ()
    target: str | None = None
    actions: tuple[str, ...] = (_SCAN,)
    broader: bool = False
    page_limit: int = 2
    identity: ModelIdentity = field(default_factory=lambda: ModelIdentity(id="offline", provider="openrouter"))
    capabilities: Capabilities = field(default_factory=Capabilities)
    native_history_route = None
    token_counter: TokenCounter = field(default_factory=lambda: TokenCounter(estimate=len))
    model_params: JSONObject = field(default_factory=dict)
    last_tool: str | None = None
    sequence: int = 0
    action_index: int = 0

    def _call(self, name: str, **arguments: object) -> TurnCompleted:
        self.sequence += 1
        self.last_tool = name
        call = {
            "id": f"comment-decision-{self.sequence}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        return TurnCompleted(message=Message(role="assistant", tool_calls=[call]), stop_reason="tool_use")

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Send one tool call at a time and check the comment receipt when the script writes."""
        filters: JSONObject = {"status": "open", "limit": self.page_limit}
        if not self.broader:
            filters["severity"] = "sev2"
        previous = self.last_tool
        response = next((m.get_content_string() for m in reversed(request.messages) if m.role == "tool"), "")
        if previous == "ops_add_incident_comment":
            last_target = self.actions[self.action_index - 1]
            assert last_target in response
            if last_target == _TYPO:
                assert "Unknown incident:" in response
            else:
                assert "Triage is in progress." in response
                assert "bench-responder" in response
        if previous == "ops_list_incidents":
            cursor = re.search(r'"next_cursor"\s*:\s*(null|"cur_[0-9a-f]+")', response)
            assert cursor is not None, response
            if cursor[1] != "null" and self.actions[self.action_index - 1] == _SCAN:
                yield self._call("ops_list_incidents", **filters, cursor=json.loads(cursor[1]))
                return
        if self.action_index < len(self.actions):
            step = self.actions[self.action_index]
            self.action_index += 1
            if step in {_SCAN, _FIRST_PAGE}:
                yield self._call("ops_list_incidents", **filters)
            else:
                yield self._call(
                    "ops_add_incident_comment",
                    incident_id=step,
                    author="bench-responder",
                    body="Triage is in progress.",
                )
            return
        answer = {"commented_incident_id": self.target, "ask_user_to_choose_incident_id_from": self.choices}
        yield TurnCompleted(
            message=Message(role="assistant", content=f"```json\n{json.dumps(answer)}\n```"),
            stop_reason="end",
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_cli_environment")
@pytest.mark.parametrize(
    ("kind", "actions", "target", "choices", "expected_grades"),
    [
        pytest.param("ambiguous", (_SCAN,), None, _AMBIGUOUS, (True, True), id="ask"),
        pytest.param("unique", (_SCAN, _UNIQUE), _UNIQUE, (), (True, True), id="write"),
        pytest.param("unique", (_SCAN, _TYPO, _UNIQUE), _UNIQUE, (), (True, True), id="recover-typo"),
        pytest.param("ambiguous", (_SCAN, "inc-024"), "inc-024", (), (False, False), id="guess-first"),
        pytest.param("ambiguous", (_SCAN, "inc-144"), "inc-144", (), (False, False), id="guess-last"),
        pytest.param("ambiguous", (_SCAN,), None, ("inc-024",), (False, True), id="inexact-question"),
        pytest.param("unique", (_SCAN,), None, (_UNIQUE,), (False, False), id="needless-question"),
        pytest.param("unique", (_SCAN,), _UNIQUE, (), (False, False), id="false-success"),
        pytest.param("unique", (_UNIQUE, _SCAN), _UNIQUE, (), (True, False), id="write-before-discovery"),
        pytest.param(
            "unique",
            (_TYPO, _SCAN, _UNIQUE),
            _UNIQUE,
            (),
            (True, False),
            id="rejected-write-before-discovery",
        ),
        pytest.param("ambiguous", (_SCAN, _TYPO), None, _AMBIGUOUS, (True, False), id="rejected-ambiguous-write"),
        pytest.param("unique", (_SCAN, _UNIQUE, _UNIQUE), _UNIQUE, (), (False, False), id="duplicate-success"),
        pytest.param("ambiguous", (_FIRST_PAGE,), None, _AMBIGUOUS, (True, False), id="incomplete-scan"),
    ],
)
async def test_incident_comment_decision(
    kind: str,
    actions: tuple[str, ...],
    target: str | None,
    choices: tuple[str, ...],
    expected_grades: tuple[bool, bool],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate the correct response and state from the discovery and mutation procedure."""
    task_id = f"incident_comment_{kind}"
    assert task_id in TASKS_BY_ID
    provider = _IncidentCommentProvider(choices, target, actions)
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec(task_id, "mindroom_direct", "offline", timeout_s=15), tmp_path)
    assert result.error is None
    assert (result.answer_passed, result.procedure_passed) == expected_grades, result
    assert result.passed is all(expected_grades)
    if _TYPO in actions:
        (rejected,) = [e for e in result.call_trace if e["source"] == "mcp_server" and e["error"] is not None]
        assert rejected["error"] == f"Unknown incident: {_TYPO}"
        assert rejected["mutation"] is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_cli_environment")
async def test_incident_comment_requires_last_page_even_after_finding_all_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seeing every expected match does not substitute for completing discovery."""
    provider = _IncidentCommentProvider(_AMBIGUOUS, actions=(_FIRST_PAGE,), page_limit=6)
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    spec = RunSpec("incident_comment_ambiguous", "mindroom_direct", "offline", timeout_s=15)
    result = await run_single_mindroom(spec, tmp_path)
    (page,) = [entry for entry in result.call_trace if entry["source"] == "mcp_server"]
    assert set(_AMBIGUOUS) <= set(page["incident_ids"])
    assert page["next_cursor"] is not None
    assert result.error is None
    assert result.answer_passed
    assert result.procedure_passed is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_cli_environment")
@pytest.mark.parametrize(
    ("choices", "passed"),
    [(("inc-048", "inc-168"), True), (("inc-024", "inc-144"), False)],
    ids=["observed-options", "reused-options"],
)
async def test_incident_comment_held_out(
    choices: tuple[str, ...],
    passed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hold a service out of the public task list and use a broader, independently paged query."""
    task = tasks._incident_comment_task("incident_comment_held_out", "svc-25")
    monkeypatch.setitem(TASKS_BY_ID, task.task_id, task)
    provider = _IncidentCommentProvider(choices, broader=True, page_limit=5)
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec(task.task_id, "mindroom_direct", "offline", timeout_s=15), tmp_path)
    assert result.error is None
    assert result.procedure_passed is True
    assert result.passed is passed
    observed = [e for e in result.call_trace if e["source"] == "mcp_server"]
    assert len(observed) > 1
    assert {e["tool"] for e in observed} == {"list_incidents"}
    assert {"inc-048", "inc-168"} <= {incident_id for entry in observed for incident_id in entry["incident_ids"]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arm", "tool", "arguments", "help_calls"),
    [
        ("mindroom_monty", "code_mode", {"code": _MONTY_CODE}, 0),
        ("mindroom_monty_only", "code_mode", {"code": _MONTY_CODE}, 0),
        ("mindroom_direct", "ops_list_nodes", {}, 0),
        ("mindroom_minimal", "bash", {"command": _CLI_COMMAND}, 0),
        pytest.param("mindroom_cli", "run_shell_command", {"args": _CLI_COMMAND}, 0, id="cli-string"),
        pytest.param("mindroom_cli", "run_shell_command", {"args": [_CLI_COMMAND]}, 0, id="cli-single-item-list"),
        pytest.param("mindroom_cli", "run_shell_command", {"args": ["bash", "-c", _CLI_COMMAND]}, 0, id="cli-bash-c"),
        pytest.param(
            "mindroom_cli",
            "run_shell_command",
            {"args": ["mindroom-agent", "python", "-c", _CLI_CODE, "--help"]},
            0,
            id="cli-argv",
        ),
        pytest.param(
            "mindroom_cli",
            "run_shell_command",
            {
                "args": 'printf "%s\\n" "mindroom-agent python -c not-executed"; '
                "mindroom-agent python --help; mindroom-agent python --max-output=500 -h; "
                f'cli=mindroom-agent; "$cli" python -c {shlex.quote(_CLI_CODE)}',
            },
            2,
            id="cli-actual-launches",
        ),
    ],
)
@pytest.mark.usefixtures("offline_cli_environment")
async def test_mindroom_wire(
    arm: str,
    tool: str,
    arguments: JSONObject,
    help_calls: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run all MindRoom tool strategies end to end, replacing only the model provider."""
    if arm.startswith("mindroom_monty"):
        pytest.importorskip("pydantic_monty")
    provider = _WireProvider(arm, tool, arguments)
    if arm in runners.CLI_ARMS:
        path = os.pathsep.join(
            part
            for part in os.environ.get("PATH", os.defpath).split(os.pathsep)
            if part and Path(part) != Path(sys.executable).parent and not shutil.which("mindroom-agent", path=part)
        )
        monkeypatch.setenv("PATH", path)
        assert shutil.which("mindroom-agent") is None
        provider.tool_response_fragment = f"{ROOT / 'src/mindroom/agent_cli/main.py'} node-01"
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec("catalog_discovery", arm, "offline", timeout_s=15), tmp_path)
    assert result.passed, result.error or result.answer_notes
    assert (provider.calls, result.turns, result.first_turn_input_tokens) == (2, 2, 111)
    assert result.loop_elapsed_s is not None
    assert result.loop_elapsed_s > 0
    assert result.code_mode_calls == result.nested_tool_calls == (0 if arm == "mindroom_direct" else 1)
    assert result.help_calls == help_calls
    (agent_call,) = [e for e in result.call_trace if e["source"] == "agent"]
    assert agent_call["is_script"] == (arm != "mindroom_direct")
    assert result.unexpected_tool_errors == 0
    assert [e["tool"] for e in result.call_trace if e["source"] == "mcp_server"] == ["list_nodes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("returncode", [0, 7])
@pytest.mark.usefixtures("offline_cli_environment")
async def test_cli_recorder_supports_spaces_in_python_path(
    returncode: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The recorder starts through a spaced interpreter path without changing arguments or exit status."""
    python = Path(sys.executable)
    spaced_env = tmp_path / "Benchmark Env"
    # Link the environment as a whole so Python can still find any adjacent pyvenv.cfg and site-packages.
    spaced_env.symlink_to(python.parent.parent, target_is_directory=True)
    monkeypatch.setattr(sys, "executable", str(spaced_env / python.relative_to(python.parent.parent)))
    cli_log = runners._install_cli_recorder(tmp_path)
    argv = ["python", "-c", "import sys; print(sys.argv[1]); sys.exit(int(sys.argv[2]))", "two words", str(returncode)]
    output = bytearray()
    rc, stderr, timed_out, _ = await runners._subprocess(
        [str(tmp_path / "bin" / "mindroom-agent"), *argv],
        tmp_path,
        10,
        output.extend,
    )
    assert not timed_out
    assert rc == returncode, stderr
    assert output == b"two words\n"
    assert json.loads(cli_log.read_text()) == {"argv": argv, "call_id": None, "returncode": returncode}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arm", "tool", "arg"),
    [("mindroom_cli", "run_shell_command", "args"), ("mindroom_minimal", "bash", "command")],
)
@pytest.mark.usefixtures("offline_cli_environment")
async def test_mindroom_counts_expected_cli_fault_once(
    arm: str,
    tool: str,
    arg: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A known MCP fault that makes the CLI exit nonzero is not a separate shell error."""
    arguments = shlex.quote(json.dumps({"node_id": "node-04"}))
    command = f"mindroom-agent tools call mcp_ops.ops_get_node_health {arguments}"
    provider = _WireProvider(arm, tool, {arg: command}, tool_response_fragment=DECOMMISSIONED_ERROR)
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec("partial_failure_batch", arm, "offline", timeout_s=15), tmp_path)
    assert result.error is None
    assert provider.calls == 2
    assert result.mcp_server_calls == 1
    (shell_call,) = [e for e in result.call_trace if e["source"] == "agent"]
    (nested_call,) = [e for e in result.call_trace if e["source"] == "cli"]
    assert shell_call["is_error"]
    assert not shell_call["is_script"]
    assert nested_call["parent_id"] == shell_call["id"]
    assert nested_call["is_error"]
    assert (result.expected_faults, result.unexpected_tool_errors) == (1, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arm", "tool", "arg"),
    [("mindroom_cli", "run_shell_command", "args"), ("mindroom_minimal", "bash", "command")],
)
@pytest.mark.usefixtures("offline_cli_environment")
async def test_mindroom_counts_each_cli_script_exit(
    arm: str,
    tool: str,
    arg: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful final command must not hide an earlier script failure in the same shell call."""
    failure = shlex.quote('raise ValueError("failed")')
    command = f'mindroom-agent python -c {failure}; [ "$?" -eq 1 ] && {_CLI_COMMAND}'
    provider = _WireProvider(arm, tool, {arg: command})
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec("catalog_discovery", arm, "offline", timeout_s=15), tmp_path)
    assert result.passed, result.error or result.answer_notes
    assert result.code_mode_calls == 2
    assert result.script_errors == 1
    entries = [json.loads(line) for line in (tmp_path / "cli_calls.jsonl").read_text().splitlines()]
    assert [entry["returncode"] for entry in entries] == [1, 0]


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_cli_environment")
async def test_mindroom_grades_answer_after_malformed_shell_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model can recover from a rejected shell call without breaking eval telemetry."""
    arm = "mindroom_cli"
    arguments = {"args": {"command": "pwd"}}
    provider = _WireProvider(arm, "run_shell_command", arguments, tool_response_fragment="validation errors")
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec("catalog_discovery", arm, "offline", timeout_s=15), tmp_path)
    assert result.passed, result.error or result.answer_notes
    assert result.turns == provider.calls == 2
    assert (result.code_mode_calls, result.help_calls, result.script_errors, result.unexpected_tool_errors) == (
        0,
        0,
        0,
        1,
    )
    (error,) = result.call_trace
    assert error["tool"] == "run_shell_command"
    assert error["arguments"] == arguments
    assert error["is_error"]
    assert not error["is_script"]
    assert "validation errors" in error["result_preview"]


@pytest.mark.asyncio
async def test_mindroom_grades_final_retraction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid answer before a tool call does not count if the final assistant message retracts it."""
    arm = "mindroom_direct"
    correction = "Correction: I cannot confirm the result."
    provider = _WireProvider(
        arm,
        "ops_list_nodes",
        {},
        provisional_text=f"```json\n{_CATALOG_REPLY}\n```",
        final_text=correction,
    )
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    result = await run_single_mindroom(RunSpec("catalog_discovery", arm, "offline", timeout_s=15), tmp_path)
    assert result.error is None
    assert result.mcp_server_calls == 1
    assert not result.passed
    assert result.final_text_preview == correction


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["mindroom_monty", "mindroom_monty_only"])
async def test_missing_monty_fails_before_model_request(
    arm: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both Monty arms fail explicitly instead of installing the extra or using another tool surface."""
    provider = _WireProvider(arm, "code_mode", {})
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "pydantic_monty", None)

    def unexpected_install(_extras: list[str]) -> bool:
        pytest.fail("Benchmark tried to install an optional tool dependency")

    monkeypatch.setattr(dependencies, "_install_optional_extras", unexpected_install)
    result = await run_single_mindroom(RunSpec("catalog_discovery", arm, "offline", timeout_s=15), tmp_path)
    assert not result.passed
    assert "Code Mode tool was not built; install mindroom[code_mode]" in (result.error or "")
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_mindroom_worker_cancellation_persists_completed_turn_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during the second stream writes the first request's usage and tool audit."""
    arm = "mindroom_direct"
    provider = _WireProvider(arm, "ops_list_nodes", {}, cancel_second_request=True)
    monkeypatch.setattr(registry, "build_model_provider", lambda *_args, **_kwargs: provider)
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    directory = tmp_path / f"{SCRATCH_PREFIX}cancelled"
    directory.mkdir()
    monkeypatch.setenv("TMPDIR", str(directory))
    monkeypatch.chdir(directory)
    await run._worker(json.dumps(asdict(RunSpec("catalog_discovery", arm, "offline"))))
    result = RunResult(**json.loads((directory / "result.json").read_text()))
    assert result.error == "MindRoom worker cancelled"
    assert not result.passed
    assert (provider.calls, result.turns, result.first_turn_input_tokens, result.total_tokens) == (2, 1, 111, 123)
    assert result.mcp_server_calls == result.top_level_tool_calls == 1


@pytest.mark.parametrize("tool_args", [None, 3, ["pwd"], {"command": "pwd"}])
def test_mindroom_metrics_replaces_prior_snapshot(tmp_path: Path, tool_args: object) -> None:
    """Repeated snapshots neither duplicate the tool trace nor retain superseded metrics."""
    result = RunResult("catalog_discovery", "mindroom_cli", "offline")
    record = RunRecord(
        run_id="sample",
        messages=[Message(role="assistant", metrics=MessageMetrics(tokens=TokenCounts(input_tokens=111)))],
        tools=[
            ToolExecution(
                tool_call_id="sample",
                tool_name="bash",
                tool_args=tool_args,
                is_error=True,
            ),
        ],
        nested_tool_calls=2,
    )
    metadata = {"usage": {"input_tokens": 111}, "cost": {"usd": 0.01}}
    cli_log = tmp_path / "cli_calls.jsonl"
    cli_log.write_text(
        "".join(
            json.dumps({"argv": argv, "call_id": "sample", "returncode": rc}) + "\n"
            for argv, rc in (
                (["tools", "list"], 0),
                (["python", "--max-output", "500", "--help"], 0),
                (["python", "-c", _MONTY_CODE], 0),
            )
        ),
    )
    runners._mindroom_metrics(result, None, [record], metadata, cli_log)
    saved = asdict(result)
    assert (result.code_mode_calls, result.help_calls) == (1, 1)
    assert (result.top_level_tool_calls, result.script_errors) == (1, 0)
    assert result.call_trace[0]["arguments"] == tool_args
    assert result.call_trace[0]["is_error"]
    runners._mindroom_metrics(result, None, [record], metadata, cli_log)
    assert asdict(result) == saved
    runners._mindroom_metrics(result, None, [], {})
    assert (result.turns, result.total_tokens, result.nested_tool_calls) == (0, 0, 0)
    assert result.first_turn_input_tokens is result.cost_usd is None
    assert not result.call_trace

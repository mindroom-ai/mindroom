"""Subagent results obey the output-file policy."""

from __future__ import annotations

import asyncio
import json
import threading
from ast import literal_eval
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

import mindroom.delegation.execution as delegation_execution
from mindroom.approval import manager as approval_manager
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, DefaultsConfig
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.job import JobTools
from mindroom.delegation.hooks import after_delegation
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.llm.errors import ProviderError
from mindroom.llm.runs import RunStatus
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.tool_jobs.control import pending_human_messages_context
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system import output_files
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from tests.delegation_helpers import (
    ScriptedAgents,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    respond,
    resume,
    stored_run,
    turn_tool_context,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.test_background_delegation import _identity
from tests.test_browser_mcp_outputs import PNG_BYTES
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    DelegatingLeader,
    JobApprovalCards,
    answer_of,
    delegating_config,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "execution"),
    [
        (mode, execution)
        for mode in ("explicit", "automatic", "invalid", "resumed")
        for execution in ("inline", "foreground", "detached", "excluded")
        # A managed child asks for its own approvals through job cards, so only unmanaged children resume a parent.
        if not (mode.startswith("resumed") and execution in {"foreground", "detached"})
    ],
)
async def test_delegation_obeys_output_file_policy(  # noqa: C901, PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    execution: str,
) -> None:
    """Persisted child approvals must not bypass path validation, redirection, or automatic saving."""
    paths = _runtime_paths(tmp_path)
    write_threads: list[int] = []
    publish = output_files.publish_output_stream

    def observe_publish(
        policy: output_files.ToolOutputFilePolicy,
        tool_name: str,
        *args: object,
        **kwargs: object,
    ) -> dict[str, object]:
        if tool_name == "run_subagent":
            write_threads.append(threading.get_ident())
        return publish(policy, tool_name, *args, **kwargs)

    monkeypatch.setattr(output_files, "publish_output_stream", observe_publish)
    config = Config(
        background_tool_jobs=BackgroundToolJobsConfig(
            enabled=execution != "inline",
            exclude_toolkits=["shell", "delegate"] if execution == "excluded" else ["shell"],
        ),
        agents={
            "leader": AgentConfig(display_name="Leader", delegate_to=["child"], private=AgentPrivateConfig(per="user")),
            "child": AgentConfig(display_name="Child", tools=["calculator"]),
        },
        defaults=DefaultsConfig(
            tools=[],
            tool_output_auto_save_threshold_bytes=16 if mode == "automatic" else 100_000,
        ),
        memory={"backend": "none"},
        tool_approval={"rules": [{"match": "run_subagent", "action": "require_approval"}]}
        if mode.startswith("resumed")
        else {},
    )
    entity_ids(config, paths)
    identity = ToolExecutionIdentity(
        "matrix",
        "leader",
        "@alice:example.org",
        "!room:example.org",
        None,
        None,
        "parent",
    )
    runtime = await tool_job_runtime(tmp_path) if execution != "inline" else None
    pin_background_tool_jobs(config, paths)
    if runtime is not None:
        register_background_runtime(paths, runtime)
    release = asyncio.Event()
    signal = asyncio.Event()
    if execution != "detached":
        release.set()

    async def start_child() -> None:
        # A human message while an excluded child runs must not move its wait into a job.
        if execution == "excluded":
            signal.set()
        await release.wait()

    report_bytes = b'{"result": "Child report"}\n'
    child = ScriptedModel(
        [
            [Await(start_child), *calls(tool_call("calculate", "sum", action="add", a=1, b=2), content="Draft plan")],
            answer(report_bytes.decode()),
        ],
    )
    output_args: dict[str, object] = (
        {} if mode == "automatic" else {"mindroom_output_path": "../escape.txt" if mode == "invalid" else "report.txt"}
    )
    if execution == "detached":
        output_args["background_after"] = 0
    parent = ScriptedModel(
        [
            calls(tool_call("run_subagent", "delegate", agent_name="child", task="Write report", **output_args)),
            answer("Parent done"),
        ],
    )
    ScriptedAgents({"child": child}, by_session={"parent": parent}).install(monkeypatch)
    workspace = resolve_agent_runtime("leader", config, paths, identity).workspace.root
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    result_tool_name = "run_subagent"
    run_id = "parent-run"
    relocated_output = None
    try:
        with pending_human_messages_context(signal):
            reply = await respond("leader", "Delegate", **options, run_id=run_id)
            if execution == "detached" and mode != "invalid":
                assert runtime is not None
                first = next(
                    tool
                    for tool in stored_run("leader", run_id, **options).tools or []
                    if tool.tool_name == "run_subagent"
                )
                handle = json.loads(str(first.result))
                assert "job_id" in handle, "A released wait returns its handle without redirecting it to a file"
                assert not (workspace / "report.txt").exists()
                release.set()
                waited = await asyncio.wait_for(
                    runtime.wait(handle["job_id"], owner=identity, depth=0),
                    JOB_TEST_TIMEOUT,
                )
                await runtime.release_wait(handle["job_id"], waited.claim)
                if mode == "explicit":
                    relocated_output = workspace / "completed_report.txt"
                    (workspace / "report.txt").rename(relocated_output)
                    (workspace / "report.txt").mkdir()
                parent.turns = [
                    calls(tool_call("job", "retrieve", action="wait", job_id=handle["job_id"])),
                    answer("Parent done"),
                ]
                run_id = "retrieve-run"
                reply = await respond("leader", "Retrieve", **options, run_id=run_id)
                result_tool_name = "job"
            if mode == "resumed":
                assert isinstance(reply, PausedAttempt)
                approvals = approval_calls_for(
                    reply,
                    default_agent="leader",
                    toolkit_names={"run_subagent": "delegate"},
                )
                assert not child.requests
                resumed = await resume(
                    approval_executor(config, paths),
                    reply,
                    approvals,
                    agent_name="leader",
                    **options,
                    decisions={call.tool_call_id: True for call in approvals},
                )
                assert isinstance(resumed, CompletedApprovalRun)
        result = stored_run("leader", run_id, **options)
        assert result.status is RunStatus.completed
        if execution == "excluded":
            assert runtime is not None
            assert await runtime.list_jobs(owner=identity, depth=0) == []
        delegation = next(tool for tool in result.tools or [] if tool.tool_name == result_tool_name)
        recorded = str(delegation.result)
        if result_tool_name == "job" and mode == "automatic":
            # The job call's own output policy saves the retrieved receipt again, and its receipt reaches the record
            # as the dict's text, as Agno recorded every tool's dict result.
            saved_again = literal_eval(recorded)["mindroom_tool_output"]
            assert saved_again["auto_saved"] is True
            assert saved_again["path"].startswith("mindroom_tool_outputs/job-")
            recorded = (workspace / saved_again["path"]).read_text()
        receipt = (literal_eval(recorded) if execution in {"inline", "excluded"} else json.loads(recorded))[
            "mindroom_tool_output"
        ]
        if mode == "invalid":
            assert receipt["status"] == "error"
            assert not (tmp_path / "escape.txt").exists()
            # An invalid path never starts the child.
            assert child.requests == []
        else:
            assert receipt["status"] == "saved_to_file"
            assert (relocated_output or workspace / receipt["path"]).read_bytes() == report_bytes
            assert receipt.get("auto_saved", False) == (mode == "automatic")
            assert receipt["runtime"]["status"] == "completed"
            assert receipt["runtime"]["steps"] == 2
            assert write_threads
            assert threading.get_ident() not in write_threads
    finally:
        release.set()
        if runtime is not None:
            await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True], ids=["inline", "managed"])
async def test_delegation_delivers_raw_json_beside_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    managed: bool,
) -> None:
    """Inline and job results use the same envelope without decorating the authored JSON."""
    paths, identity = _runtime_paths(tmp_path), _identity()
    config = delegating_config(jobs=managed)
    raw = '{"ok": true}'
    agents = ScriptedAgents({"code": ScriptedModel([answer(raw)])})
    agents.install(monkeypatch)
    leader = DelegatingLeader(config, paths, identity, agents)
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    try:
        with tool_runtime_context(turn_tool_context(config, paths, identity)):
            call = tool_call("run_subagent", "json", agent_name="code", task="Return JSON")
            result = await leader.reply(calls(call), answer("Parent done"))
        delivery = json.loads(str(answer_of(result, "json").content))
        assert delivery["result"] == raw
        assert isinstance(delivery["runtime"]["elapsed_seconds"], (float, int))
        assert delivery["runtime"]["status"] == "completed"
        assert "Subagent ID: " in delivery["receipt"]
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


def _assert_failure_result(model_result: str, workspace: Path, message: str, *, oversized: bool) -> None:
    delivery = json.loads(model_result)
    if not oversized:
        assert message in delivery["result"]
        assert "Subagent ID: " in delivery["receipt"]
        return
    receipt = delivery["mindroom_tool_output"]
    assert (receipt["status"], receipt["auto_saved"]) == ("saved_to_file", True)
    assert receipt["path"].startswith("mindroom_tool_outputs/")
    assert message in receipt["preview"]
    assert "Subagent ID: " in receipt["subagent_receipt"]
    raw = (workspace / receipt["path"]).read_text()
    assert message in raw
    assert "Subagent ID: " not in raw


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["inline", "foreground", "detached"])
@pytest.mark.parametrize(("oversized", "initial_report"), [(False, None), (False, "original"), (True, "original")])
async def test_failed_subagent_skips_explicit_output_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
    oversized: bool,
    initial_report: str | None,
) -> None:
    """Child failures remain visible to the parent and its hook, never in the requested report."""
    detached = execution == "detached"
    paths, identity = _runtime_paths(tmp_path), _identity()
    config = delegating_config(jobs=execution != "inline")
    report = agent_workspace_root_path(tmp_path, "leader") / "report.txt"
    if initial_report is not None:
        report.parent.mkdir(parents=True)
        report.write_text(initial_report)
    message = "Report generation failed."
    release = asyncio.Event()

    async def fail() -> None:
        if detached:
            await release.wait()
        error = message.ljust(config.defaults.tool_output_auto_save_threshold_bytes + 1, ".") if oversized else message
        raise ProviderError(error, provider="Synthetic")

    agents = ScriptedAgents({"code": ScriptedModel([[Await(fail)]])})
    agents.install(monkeypatch)
    leader = DelegatingLeader(config, paths, identity, agents)
    after = AsyncMock(wraps=after_delegation)
    monkeypatch.setattr(delegation_execution, "after_delegation", after)
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    try:
        with tool_runtime_context(turn_tool_context(config, paths, identity)):
            call = tool_call(
                "run_subagent",
                "report",
                agent_name="code",
                task="Write report",
                mindroom_output_path="report.txt",
                **({"background_after": 0} if detached else {}),
            )
            result = await leader.reply(calls(call), answer("Parent done"))
            if detached:
                handle = json.loads(str(answer_of(result, "report").content))
                release.set()
                wait = tool_call(
                    "job",
                    "report",
                    action="wait",
                    job_id=handle["job_id"],
                    mindroom_output_path="report.txt",
                )
                result = await leader.reply(calls(wait), answer("Parent done"), run_id="read-run")
        [delegation] = result.tools or []
        assert delegation.is_error is True
        model_result = str(answer_of(result, "report").content)
        if execution != "inline":
            assert model_result == after.await_args.kwargs["result"]
        _assert_failure_result(model_result, report.parent, message, oversized=oversized)
        assert (report.read_text() if report.exists() else None) == initial_report
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


@pytest.mark.asyncio
@pytest.mark.parametrize("execution", ["inline", "foreground", "detached"])
async def test_handoff_is_saved_without_corrupting_the_output_receipt(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
) -> None:
    """A saved receipt includes the handoff, whose attachment grant survives a managed child's approval."""
    managed = execution != "inline"
    paths, identity = _runtime_paths(tmp_path), _identity()
    config = delegating_config(
        child_tools=["attachments", "calculator"],
        jobs=managed,
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")] if managed else [],
    )
    workspace = agent_workspace_root_path(tmp_path, "code")
    workspace.mkdir(parents=True)
    (workspace / "shared.png").write_bytes(PNG_BYTES)
    (workspace / "private.txt").write_text("not handed off")
    ids: dict[str, str] = {}
    notify = tool_call("notify_parent", "handoff", message="See the chart")

    async def remember_ids() -> None:
        ids.update(
            {
                message.tool_call_id: json.loads(str(message.content))["attachment_id"]
                for message in child.requests[-1].messages
                if message.tool_call_id in {"public", "private"}
            },
        )
        notify["function"]["arguments"] = json.dumps({"message": "See the chart", "attachment_ids": [ids["public"]]})

    child = ScriptedModel(
        [
            calls(
                tool_call("attachment", "public", action="register", path="shared.png"),
                tool_call("attachment", "private", action="register", path="private.txt"),
            ),
            *(
                [[Await(remember_ids), *calls(tool_call("calculate", "gated", action="add", a=1, b=2))]]
                if managed
                else []
            ),
            [*(() if managed else (Await(remember_ids),)), *calls(notify)],
            answer("Child report"),
        ],
    )
    agents = ScriptedAgents({"code": child})
    agents.install(monkeypatch)
    leader = DelegatingLeader(config, paths, identity, agents)
    parent = replace(turn_tool_context(config, paths, identity), storage_path=tmp_path, attachment_ids=())
    runtime = await tool_job_runtime(tmp_path) if managed else None
    instance = pin_background_tool_jobs(config, paths)
    if runtime is not None:
        register_background_runtime(paths, runtime)
        cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
    delegation = tool_call(
        "run_subagent",
        "report",
        agent_name="code",
        task="Write report",
        mindroom_output_path="report.txt",
        **({"background_after": 0} if execution == "detached" else {}),
    )
    try:
        with tool_runtime_context(parent):
            async with asyncio.timeout(JOB_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
                reply = tasks.create_task(leader.reply(calls(delegation), answer("Parent done")))
                if runtime is not None:
                    await cards.posted.wait()
                    [job] = runtime.retained_jobs()
                    await wait_for_status(runtime, job.job_id, "awaiting_approval")
                    saved = json.loads(
                        (
                            paths.storage_root / "subagent_sessions" / f"{job.adapter['child']['subagent_id']}.json"
                        ).read_text(),
                    )
                    assert sorted(saved["child_attachment_ids"]) == sorted(ids.values())
                    assert parent.runtime_attachment_ids == []
                    cards.decision.set_result(BackgroundApprovalDecision("approved", None))
            result = str(answer_of(reply.result(), "report").content)
        reading_parent = parent
        if execution == "detached":
            assert runtime is not None
            handle = json.loads(result)
            await wait_for_status(runtime, handle["job_id"], "completed")
            assert parent.runtime_attachment_ids == [], (
                "Saving the report must not grant the background job's caller access"
            )
            reading_parent = replace(parent, runtime_attachment_ids=[])
            with tool_runtime_context(reading_parent):
                read = await leader.reply(
                    calls(tool_call("job", "read", action="collect")),
                    answer("Read"),
                    run_id="read-run",
                )
            # Collection wraps the original receipt in a section headed by job ID and status.
            result = str(answer_of(read, "read").content).partition(":\n")[2]
        receipt = (json.loads(result) if managed else literal_eval(result))["mindroom_tool_output"]
        assert receipt["status"] == "saved_to_file"
        report = (agent_workspace_root_path(tmp_path, "leader") / receipt["path"]).read_text()
        assert report == "Child report"
        assert "See the chart" in receipt["handoff"]
        assert ids["public"] in receipt["handoff"]
        assert ids["private"] not in receipt["handoff"]
        assert reading_parent.runtime_attachment_ids == [ids["public"]]
        with tool_runtime_context(reading_parent):
            opened = await AttachmentTools().attachment(action="get", attachment_id=ids["public"], view=True)
        assert isinstance(opened, ToolValue)
        assert opened.images[0].content == PNG_BYTES
        if execution == "detached":
            subagent_id = handle["subagent_id"]
            session_file = paths.storage_root / "subagent_sessions" / f"{subagent_id}.json"
            previous = json.loads(session_file.read_text())["child"]["delegation_id"]
            next_parent = replace(parent, runtime_attachment_ids=[])

            async def check_new_turn() -> None:
                context = get_tool_runtime_context()
                assert context is not None
                assert context.runtime_attachment_ids == []

            child.turns = [[Await(check_new_turn), *answer("New turn")]]
            with tool_runtime_context(next_parent):
                continued = await leader.reply(
                    calls(tool_call("continue_subagent", "next", subagent_id=subagent_id, message="Continue")),
                    answer("Done"),
                    run_id="next-run",
                )
            assert "New turn" in str(answer_of(continued, "next").content)
            new_snapshot = json.loads(session_file.read_text())
            assert new_snapshot["child"]["delegation_id"] != previous
            assert "child_attachment_ids" not in new_snapshot
            assert "parent_channel" not in new_snapshot
    finally:
        if runtime is not None:
            await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


@pytest.mark.asyncio
async def test_wider_child_reopens_its_handoff_after_approval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Listing a child's handoff does not turn its file into a withheld caller file on resume."""
    paths, identity = _runtime_paths(tmp_path), _identity()
    config = delegating_config(
        child_tools=["attachments", "calculator"],
        rules=[ApprovalRuleConfig(match="calculate", action="require_approval")],
    )
    config.agents["leader"].allow_ai_tags = ["local"]
    for model in config.models.values():
        model.tags = ["local"]
    workspace = agent_workspace_root_path(tmp_path, "code")
    workspace.mkdir(parents=True)
    (workspace / "report.txt").write_text("Child report")
    source = tmp_path / "caller.txt"
    source.write_text("Caller file")
    withheld = register_local_attachment(
        tmp_path,
        source,
        kind="file",
        room_id=identity.room_id,
        thread_id=identity.resolved_thread_id,
    )
    assert withheld is not None
    parent = replace(
        turn_tool_context(config, paths, identity),
        storage_path=tmp_path,
        runtime_attachment_ids=[withheld.attachment_id],
    )
    handed_off, proceed = asyncio.Event(), asyncio.Event()
    notify, reopen = tool_call("notify_parent", "handoff"), tool_call("attachment", "reopen")

    async def name_attachment() -> None:
        receipt = next(message for message in child.requests[-1].messages if message.tool_call_id == "register")
        aid = json.loads(str(receipt.content))["attachment_id"]
        notify["function"]["arguments"] = json.dumps({"message": "See report", "attachment_ids": [aid]})
        reopen["function"]["arguments"] = json.dumps({"action": "get", "attachment_id": aid})

    async def wait_for_parent() -> None:
        handed_off.set()
        await proceed.wait()

    child = ScriptedModel(
        [
            calls(tool_call("attachment", "register", action="register", path="report.txt")),
            [Await(name_attachment), *calls(notify)],
            [Await(wait_for_parent), *calls(tool_call("calculate", "gated", action="add", a=1, b=2))],
            calls(reopen, tool_call("attachment", "withheld", action="get", attachment_id=withheld.attachment_id)),
            answer("Done"),
        ],
    )
    agents = ScriptedAgents({"code": child})
    agents.install(monkeypatch)
    leader = DelegatingLeader(config, paths, identity, agents)
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
    try:
        with tool_runtime_context(parent):
            async with asyncio.timeout(JOB_TEST_TIMEOUT):
                await leader.reply(
                    calls(tool_call("run_subagent", "report", agent_name="code", task="Write", background_after=0)),
                    answer("Started"),
                )
                await handed_off.wait()
                [job] = json.loads(await JobTools(paths).job(action="list"))
                assert parent.runtime_attachment_ids == [withheld.attachment_id, *job["attachment_ids"]]
                proceed.set()
                await wait_for_status(runtime, job["job_id"], "awaiting_approval")
                cards.decision.set_result(BackgroundApprovalDecision("approved", None))
                await wait_for_status(runtime, job["job_id"], "completed")
        receipts = {message.tool_call_id: message for message in child.requests[-1].messages if message.role == "tool"}
        assert json.loads(str(receipts["reopen"].content))["status"] == "ok", receipts["reopen"].content
        assert "not available in this context" in str(receipts["withheld"].content)
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)

"""Managed tool calls on the owned loop retain one execution after the parent releases its wait."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import threading
import time
from collections.abc import AsyncIterator  # noqa: TC003 - tool schema resolves return annotations at runtime.
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Never
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from mindroom.ai_runtime import queued_message_signal_context, queued_notice_after_tool_batch
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig, DefaultsConfig
from mindroom.custom_tools.job import JobTools
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.hooks.context import HookBindings, ToolBeforeCallContext, ToolResultTransformContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_BEFORE_CALL, EVENT_TOOL_RESULT_TRANSFORM
from mindroom.llm.errors import ProviderError
from mindroom.llm.media import Image
from mindroom.llm.runs import RunStatus
from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from mindroom.redaction import REDACTED
from mindroom.response_turn import CompletedApprovalRun, PausedAttempt
from mindroom.secret_requests import _TemporarySecrets, secret_holder
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.shell.background_scope import current_shell_background_scope
from mindroom.tool_jobs import approvals, execution, results
from mindroom.tool_jobs import runtime as runtime_module
from mindroom.tool_jobs.authorization import authority_snapshot
from mindroom.tool_jobs.consumption import (
    ConsumptionOwner,
    consume_tool_job,
    consumption_context,
    job_outcome,
    set_consumption_storage,
)
from mindroom.tool_jobs.control import pending_human_messages_context
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.execution_authority import JobCall
from mindroom.tool_jobs.execution_scope import owned_tool_execution
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.resources import (
    ExecutionResources,
    current_execution_resources,
    defer_execution_cleanup,
    execution_resources,
)
from mindroom.tool_jobs.results import (
    ToolResultPayload,
    _decode_result_payload,
    encode_result_payload,
    encode_tool_result,
    read_result_payload,
)
from mindroom.tool_jobs.runtime import (
    BackgroundJob,
    BackgroundOutcome,
    JobAccessError,
    JobSpec,
    ManagedJobToolkit,
    call_job_id,
    job_summary,
    legacy_call_job_id,
    register_background_runtime,
)
from mindroom.tool_system import tool_hooks
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.context_scope import current_call
from mindroom.tool_system.invocation import ToolCallContext
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.owner_tools import tool_output_offer
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolFunction, ToolGate, ToolOutcome, ToolValue
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware, run_async_entrypoint_blocking_call
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.agent_tool_helpers import detached_policy
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    approval_calls_for,
    approval_executor,
    respond,
    resume,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.scripted_agent_helpers import registered_toolkit
from tests.test_tool_hooks import _plugin
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    NewerMessageWaits,
    ProcessRuntime,
    ResolvingMembership,
    SpanRecorder,
    always_owned,
    call_job_tool,
    cancel_settled,
    job_actor,
    job_owner,
    job_tool,
    lookup,
    pending_outcomes,
    run_job_turn,
    saved_jobs,
    saved_payload,
    start_job,
    tool_job_journal,
    tool_job_runtime,
    toolkit_job_tools,
    wait_for_status,
    write_saved_job,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.messages import Message
    from mindroom.llm.runs import RunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_jobs.execution import JobActor
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


def _hold_job_outcomes(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Hold every job's outcome until the returned event is set, so a released call returns its handle first.

    A job that finished before its caller's wait looked would return its result inline instead.
    """
    reply_returned = threading.Event()
    encode = encode_result_payload

    def held(payload: ToolResultPayload) -> dict[str, object]:
        assert reply_returned.wait(JOB_TEST_TIMEOUT)
        return encode(payload)

    monkeypatch.setattr(execution, "encode_result_payload", held)
    return reply_returned


async def _managed_context(tmp_path: Path, config: Config | None = None) -> tuple[ToolRuntimeContext, ProcessRuntime]:
    """A reply's context in a conversation whose calls can become jobs, with that runtime registered."""
    paths = _runtime_paths(tmp_path)
    context = _delegate_runtime_context(config or Config(agents={"leader": AgentConfig(display_name="Leader")}), paths)
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)
    return context, runtime


def _job_controls(context: ToolRuntimeContext) -> JobTools:
    return JobTools(context.runtime_paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["state", "stream"])
async def test_large_outcome_encoding_leaves_event_loop_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """State changes and a drained stream are encoded with the tool value off the event loop."""
    text = "payload" * 16_384
    loop_thread = threading.get_ident()
    encoding_threads: list[int] = []

    def encode(payload: ToolResultPayload) -> dict[str, object]:
        encoding_threads.append(threading.get_ident())
        return encode_result_payload(payload)

    async def tool() -> str:
        current_call().session_state["large"] = text
        return "saved"

    async def streamed() -> AsyncIterator[str]:
        yield text
        yield text

    context, runtime = await _managed_context(tmp_path)
    actor = job_actor(job_tool(streamed if kind == "stream" else tool))
    monkeypatch.setattr(execution, "encode_result_payload", encode)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(
                    actor,
                    "streamed" if kind == "stream" else "tool",
                    call_id="payload-call",
                    run_id="payload-run",
                )
        assert len(encoding_threads) == 1
        assert encoding_threads[0] != loop_thread
        owner = context.execution_identity
        listed = (await runtime.list_jobs(owner=owner, depth=0))[0]
        payload = await read_result_payload(runtime, await lookup(runtime, listed.job_id, owner=owner, depth=0))
        if kind == "stream":
            assert payload.value == text * 2
        else:
            assert payload.state_delta["large"]["value"] == text
        assert not outcome.is_error
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "text"),
    [(OSError("disk full"), "disk full"), (MemoryError(), "MemoryError")],
    ids=["with_text", "without_text"],
)
async def test_a_result_that_cannot_be_saved_fails_its_call_with_the_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    text: str,
) -> None:
    """A call whose result cannot be encoded fails with why, or the exception's type name when it has no text."""

    async def tool() -> str:
        return "ran"

    def encode(_payload: ToolResultPayload) -> dict[str, object]:
        raise error

    context, runtime = await _managed_context(tmp_path)
    actor = job_actor(job_tool(tool))
    monkeypatch.setattr(execution, "encode_result_payload", encode)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(actor, "tool", call_id="unsaved-call", run_id="unsaved-run")
        assert outcome == ToolOutcome(
            content=f"The call ran, but its result could not be saved ({text}). Its effects stand: do not call it again.",
            is_error=True,
        )
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_cancellation_during_encoding_drains_resources_and_keeps_returned_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shutdown: bool,
) -> None:
    """An operation that returned before cancellation still owns its completed encoded outcome."""
    started, release, closed = threading.Event(), threading.Event(), asyncio.Event()
    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity

    async def cleanup() -> None:
        closed.set()

    async def tool() -> str:
        resources = current_execution_resources()
        assert resources is not None
        reference = resources.acquire()
        assert defer_execution_cleanup(cleanup)
        await reference.release()
        current_call().session_state["changed"] = "encoded state"
        return "completed before cancellation"

    def encode(payload: ToolResultPayload) -> dict[str, object]:
        started.set()
        assert release.wait(5)
        return encode_result_payload(payload)

    actor = job_actor(job_tool(tool))
    monkeypatch.setattr(execution, "encode_result_payload", encode)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(actor, "tool", {"background_after": 0}, run_id="encoding")
                job_id = json.loads(outcome.content)["job_id"]
                assert await asyncio.to_thread(started.wait, JOB_TEST_TIMEOUT)
                if shutdown:
                    stopping = asyncio.create_task(runtime.shutdown())
                    await asyncio.sleep(0)
                else:
                    stopping = asyncio.create_task(cancel_settled(runtime, job_id, owner=owner, depth=0))
                    await wait_for_status(runtime, job_id, "cancel_requested")
                assert not closed.is_set()
                release.set()
                await stopping
                assert closed.is_set()
                saved = (await saved_jobs(tmp_path))[job_id]
                assert (saved.status, saved.result) == ("completed", "completed before cancellation")
                # Shutdown has closed the runtime, so decode the saved payload itself.
                assert _decode_result_payload(await saved_payload(tmp_path, job_id)).state_delta == {
                    "changed": {"before_present": False, "before": None, "present": True, "value": "encoded state"},
                }
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("managed", "background_after"), [(False, None), (True, None), (True, 0)])
async def test_registered_sync_tool_completes_through_the_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    managed: bool,
    background_after: float | None,
) -> None:
    """A registered synchronous tool completes through the loop's dispatch, inline and as its job."""
    reply_returned = _hold_job_outcomes(monkeypatch) if background_after == 0 else threading.Event()
    (tmp_path / "input.txt").write_text("registered sync result\n")
    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", tools=["coding"])},
        background_tool_jobs=BackgroundToolJobsConfig(enabled=managed),
    )
    context = _delegate_runtime_context(config, paths)
    owner = context.execution_identity
    runtime = await tool_job_runtime(tmp_path)
    if managed:
        pin_background_tool_jobs(context.config, paths)
        register_background_runtime(paths, runtime)
    toolkit = get_tool_by_name(
        "coding",
        paths,
        worker_target=None,
        runs_in_worker=False,
        tool_init_overrides={"base_dir": str(tmp_path)},
        tools=builtin_tool_registry(),
    )
    arguments: dict[str, object] = {"path": "input.txt"}
    if managed:
        arguments["background_after"] = background_after
    model = ScriptedModel([calls(tool_call("read_file", "sync-call", **arguments)), answer("done")])
    actor = job_actor(*toolkit_job_tools(toolkit, authored_name="coding").values())
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(actor, model, "read the input", session_id=context.session_id)
                assert record.tools is not None
                tool = record.tools[0]
                if managed:
                    jobs = await runtime.list_jobs(owner=owner, depth=0)
                    assert len(jobs) == 1
                    reply_returned.set()
                    waited = await runtime.wait(jobs[0].job_id, owner=owner, depth=0)
                    assert waited.job.status == "completed", waited.job.result
                    assert "registered sync result" in waited.job.result
                if background_after is None:
                    assert not tool.is_error, tool.result
                    assert "registered sync result" in str(tool.result)
                else:
                    assert json.loads(str(tool.result))["job_id"] == jobs[0].job_id
    finally:
        await runtime.shutdown()


class _OwnerProbe(Toolkit):
    """The agent's own tool, whose one call becomes a job."""

    def __init__(self) -> None:
        super().__init__(name="owner_probe", tools=[self.touch])

    async def touch(self) -> str:
        """Touch nothing."""
        return "touched"


class _ConfirmedOwnerProbe(Toolkit):
    """The agent's own tool, which asks for confirmation, so its call runs once its paused reply resumes approved."""

    def __init__(self) -> None:
        super().__init__(name="owner_probe", tools=[self.touch])

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        return replace(function, gate=ToolGate.CONFIRM)

    async def touch(self) -> str:
        """Touch nothing."""
        return "touched"


def _owner_probe_turn(tmp_path: Path) -> tuple[Config, RuntimePaths, ToolExecutionIdentity]:
    """Return a config whose ``leader`` offers ``owner_probe`` with jobs on, and the identity of its reply in a thread."""
    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", tools=["owner_probe"])},
        defaults=DefaultsConfig(tools=[]),
        memory={"backend": "none"},
        background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
    )
    entity_ids(config, paths)
    identity = ToolExecutionIdentity(
        "matrix",
        "leader",
        "@alice:example.org",
        "!room:example.org",
        "$thread:example.org",
        "$thread:example.org",
        "!room:example.org:$thread:example.org",
        transport_agent_name="leader",
    )
    return config, paths, identity


# The owner and job ID of the leader's ``touch`` call ``call-touch`` in run ``run-1`` of its reply in the thread.
_LEADER_TOUCH_OWNER = {
    "channel": "matrix",
    "agent_name": "leader",
    "requester_id": "@alice:example.org",
    "room_id": "!room:example.org",
    "thread_id": "$thread:example.org",
    "resolved_thread_id": "$thread:example.org",
    "session_id": "!room:example.org:$thread:example.org",
    "tenant_id": None,
    "account_id": None,
    "transport_agent_name": "leader",
}
_LEGACY_LEADER_TOUCH_JOB_ID = "ad48a334cdcae4deee1dac610cb0ba48a9f3c1da6cd9f274533c1ec369f5c5a0"
_LEADER_TOUCH_JOB_ID = _LEGACY_LEADER_TOUCH_JOB_ID[:16]


@pytest.mark.asyncio
async def test_an_agent_s_job_is_owned_by_the_agent_in_its_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent's own call that becomes a job in a Matrix reply saves this exact owner, and so this exact job ID.

    The ID hashes every owner field with the run and call IDs, so a change to any field the owner names loses saved
    jobs across an upgrade: their next lookup computes another ID.
    """
    config, paths, identity = _owner_probe_turn(tmp_path)
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    model = ScriptedModel([calls(tool_call("touch", "call-touch")), answer("Done")])
    ScriptedAgents({"leader": model}).install(monkeypatch)
    try:
        with registered_toolkit("owner_probe", _OwnerProbe):
            async with execution_resources():
                await respond(
                    "leader",
                    "Touch it",
                    config=config,
                    runtime_paths=paths,
                    identity=identity,
                    run_id="run-1",
                )
    finally:
        await runtime.shutdown()

    [job] = (await saved_jobs(paths.storage_root)).values()
    assert (job.tool_name, job.status) == ("touch", "completed")
    assert asdict(job.owner) == _LEADER_TOUCH_OWNER
    assert (job.adapter["run_id"], job.adapter["tool_call_id"]) == ("run-1", "call-touch")
    assert job.job_id == _LEADER_TOUCH_JOB_ID
    assert legacy_call_job_id(identity, "run-1", "call-touch") == _LEGACY_LEADER_TOUCH_JOB_ID


@pytest.mark.asyncio
async def test_an_approved_call_s_job_is_owned_as_the_call_would_have_been_inline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that runs once its paused reply resumes approved saves the owner and job ID the call has in a live reply."""
    config, paths, identity = _owner_probe_turn(tmp_path)
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    model = ScriptedModel([calls(tool_call("touch", "call-touch")), answer("Done")])
    ScriptedAgents({"leader": model}).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    try:
        with registered_toolkit("owner_probe", _ConfirmedOwnerProbe):
            async with execution_resources():
                paused = await respond("leader", "Touch it", **options, run_id="run-1")
                assert isinstance(paused, PausedAttempt)
                approvals = approval_calls_for(paused, default_agent="leader", toolkit_names={"touch": "owner_probe"})
                result = await resume(
                    approval_executor(config, paths),
                    paused,
                    approvals,
                    agent_name="leader",
                    **options,
                    decisions={call.tool_call_id: True for call in approvals},
                )
    finally:
        await runtime.shutdown()

    assert isinstance(result, CompletedApprovalRun)
    [job] = (await saved_jobs(paths.storage_root)).values()
    assert (job.tool_name, job.status) == ("touch", "completed")
    assert asdict(job.owner) == _LEADER_TOUCH_OWNER
    assert (job.adapter["run_id"], job.adapter["tool_call_id"]) == ("run-1", "call-touch")
    assert job.job_id == _LEADER_TOUCH_JOB_ID


@pytest.mark.asyncio
async def test_after_a_restart_the_agent_finds_its_job_in_the_same_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job recovered after a restart keeps its owner and ID, and the agent's next reply there lists it."""
    reply_returned = _hold_job_outcomes(monkeypatch)
    config, paths, identity = _owner_probe_turn(tmp_path)
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    model = ScriptedModel(
        [
            # A call that returns its job's handle at once leaves the job for a later reply to find.
            calls(tool_call("touch", "call-touch", background_after=0)),
            answer("Started"),
            calls(tool_call("job", "call-list", action="list")),
            answer("Listed"),
        ],
    )
    ScriptedAgents({"leader": model}).install(monkeypatch)
    options = {"config": config, "runtime_paths": paths, "identity": identity}
    with registered_toolkit("owner_probe", _OwnerProbe):
        try:
            async with execution_resources():
                await respond("leader", "Touch it", **options, run_id="run-1")
                reply_returned.set()
                await wait_for_status(runtime, _LEADER_TOUCH_JOB_ID, "completed")
        finally:
            await runtime.shutdown()
        restored = await tool_job_runtime(tmp_path)
        try:
            await restored.recover()
            register_background_runtime(paths, restored)
            async with execution_resources():
                await respond("leader", "What did you start?", **options, run_id="run-2")
            [job] = await restored.list_jobs(owner=identity, depth=0)
        finally:
            await restored.shutdown()

    assert asdict(job.owner) == _LEADER_TOUCH_OWNER
    assert job.job_id == _LEADER_TOUCH_JOB_ID
    listed = model.requests[-1].messages[-1]
    assert listed.role == "tool"
    assert _LEADER_TOUCH_JOB_ID in str(listed.content)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["unmanaged", "managed_inline", "managed_wait"])
async def test_failed_shell_command_states_exit_code_inline_and_as_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """A non-zero exit fails unmanaged inline, managed inline, and job(wait) without tripping failing_tools."""
    managed = mode != "unmanaged"
    reply_returned = _hold_job_outcomes(monkeypatch) if mode == "managed_wait" else threading.Event()
    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader", tools=["shell"])},
        background_tool_jobs=BackgroundToolJobsConfig(enabled=managed),
    )
    context = _delegate_runtime_context(config, paths)
    owner = context.execution_identity
    runtime = await tool_job_runtime(tmp_path)
    if managed:
        pin_background_tool_jobs(context.config, paths)
        register_background_runtime(paths, runtime)
    toolkit = get_tool_by_name(
        "shell",
        paths,
        worker_target=None,
        runs_in_worker=False,
        tool_init_overrides={"base_dir": str(tmp_path)},
        tools=builtin_tool_registry(),
    )
    arguments: dict[str, object] = {"args": "echo partial; echo broken >&2; exit 7"}
    if mode == "managed_wait":
        arguments["background_after"] = 0
    model = ScriptedModel([calls(tool_call("run_shell_command", "shell-call", **arguments)), answer("done")])
    controls = toolkit_job_tools(_job_controls(context), authored_name="job").values() if managed else ()
    actor = job_actor(*toolkit_job_tools(toolkit, authored_name="shell").values(), *controls)
    expected = ["Exit code 7", "Output:", "partial", "Stderr:", "broken"]
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(actor, model, "run the command", session_id=context.session_id)
                assert record.tools is not None
                tool = record.tools[0]
                if mode != "managed_wait":
                    assert (tool.is_error, not record.failing_tools) == (True, True)
                    assert str(tool.result).splitlines() == expected
                    if managed:
                        assert [job.status for job in await runtime.list_jobs(owner=owner, depth=0)] == ["failed"]
                    return
                assert tool.is_error is not True
                job_id = json.loads(str(tool.result))["job_id"]
                reply_returned.set()
                waited = await asyncio.wait_for(runtime.wait(job_id, owner=owner, depth=0), JOB_TEST_TIMEOUT)
                listed = job_summary(waited.job)
                assert listed["status"] == "failed"
                assert listed["summary"].splitlines()[:2] == expected[:2]
                payload = await read_result_payload(runtime, waited.job)
                assert (payload.value, payload.counts_as_tool_failure) == (None, False)
                assert payload.error is not None
                assert payload.error.splitlines() == expected
                await runtime.release_wait(job_id, waited.claim)
                wait_model = ScriptedModel(
                    [calls(tool_call("job", "wait-call", action="wait", job_id=job_id)), answer("read")],
                )
                wait_record = await run_job_turn(actor, wait_model, "wait", session_id=context.session_id)
                assert wait_record.tools is not None
                assert (wait_record.tools[0].is_error, not wait_record.failing_tools) == (True, True)
                assert str(wait_record.tools[0].result).splitlines() == expected
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_human_followup_releases_original_call_once(tmp_path: Path) -> None:
    """A follow-up releases the parent while its original tool keeps running."""
    started, release = asyncio.Event(), asyncio.Event()
    invocations = 0

    async def slow_tool() -> str:
        nonlocal invocations
        invocations += 1
        started.set()
        await release.wait()
        return "actual result"

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    signal = asyncio.Event()
    model = ScriptedModel([calls(tool_call("slow_tool", "exact-call")), answer("done")])
    actor = job_actor(job_tool(slow_tool))
    try:
        async with execution_resources():
            with tool_runtime_context(context), pending_human_messages_context(signal):
                parent = asyncio.create_task(run_job_turn(actor, model, session_id=context.session_id))
                await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
                signal.set()
                done, _ = await asyncio.wait({parent}, timeout=JOB_TEST_TIMEOUT)
                try:
                    assert parent in done, "managed ordinary tool must release its parent on human follow-up"
                    record = parent.result()
                    assert record.tools is not None
                    handle = record.tools[0].result
                    job_id = json.loads(str(handle))["job_id"]
                    signal.clear()
                    release.set()
                    completed = await asyncio.wait_for(runtime.wait(job_id, owner=owner, depth=0), JOB_TEST_TIMEOUT)
                    assert completed.job.status == "completed"
                    assert completed.job.result == "actual result"
                    await runtime.release_wait(job_id, completed.claim)
                    jobs = await runtime.list_jobs(owner=owner, depth=0)
                    assert [job.job_id for job in jobs] == [job_id]
                    assert invocations == 1
                    assert record.tools[0].result == handle
                finally:
                    release.set()
                    await parent
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_run_a_job_makes_is_told_of_no_newer_message(tmp_path: Path) -> None:
    """A newer message tells the reply that waits for a job to pause, never a run the job makes."""
    appended: list[int] = []

    async def runs_a_batch() -> str:
        """Run one tool batch of a run, as a job that runs an agent does."""
        messages: list[Message] = []
        await queued_notice_after_tool_batch("Pause for the newer message.")(messages, ())
        appended.append(len(messages))
        return "ran"

    context, runtime = await _managed_context(tmp_path)
    actor = job_actor(job_tool(runs_a_batch))
    try:
        async with execution_resources():
            with tool_runtime_context(context), queued_message_signal_context(NewerMessageWaits()):
                outcome = await call_job_tool(actor, "runs_a_batch", call_id="once", run_id="once-run")
    finally:
        await runtime.shutdown()

    assert outcome.content == "ran"
    assert appended == [0]


@pytest.mark.asyncio
async def test_streamed_result_saves_its_text_and_media_once(tmp_path: Path) -> None:
    """The saved job keeps full text and media only in its payload value; metadata keeps a bounded summary."""
    text = "".join(f"chunk {index:04d} " for index in range(200))

    async def streamed() -> AsyncIterator[ToolValue | str]:
        yield text[:1000]
        yield ToolValue(content=text[1000:1500], images=(Image(content=b"image"),))
        yield text[1500:]

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    actor = job_actor(job_tool(streamed))
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(actor, "streamed", call_id="once", run_id="once-run")
        assert outcome.content == text
        assert outcome.images[0].content == b"image"
        job = (await runtime.list_jobs(owner=owner, depth=0))[0]
        assert job.result == text[:500]
        assert job.summary_truncated
        payload = await saved_payload(tmp_path, job.job_id)
        assert payload is not None
        saved = json.dumps(asdict((await saved_jobs(tmp_path))[job.job_id])) + json.dumps(payload)
        for marker in ("chunk 0060 ", "chunk 0100 ", "chunk 0180 "):
            assert saved.count(marker) == 1
        assert saved.count(base64.b64encode(b"image").decode()) == 1
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_oversized_result_becomes_a_failed_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A result beyond the encoded limit fails its job with the size-limit error instead of being saved."""

    async def large() -> str:
        return "x" * 200

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    actor = job_actor(job_tool(large))
    monkeypatch.setattr(results, "_MAX_ENCODED_RESULT_BYTES", 150)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(actor, "large", call_id="large", run_id="large-run")
        assert outcome.is_error
        assert "encoded JSON limit" in outcome.content
        job = (await runtime.list_jobs(owner=owner, depth=0))[0]
        assert job.status == "failed"
        assert not job.has_result_payload
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_call_a_plugin_hook_declines_fails_its_job_with_the_decline(tmp_path: Path) -> None:
    """A managed call a before-call hook declines never runs: its job fails, and its call reads the decline as failed."""
    ran: list[str] = []

    async def write_note() -> str:
        ran.append("note")
        return "noted"

    @hook(EVENT_TOOL_BEFORE_CALL)
    async def decline(ctx: ToolBeforeCallContext) -> None:
        if ctx.tool_name == "write_note":
            ctx.decline("notes are paused")

    declined = (
        "[TOOL CALL DECLINED]\n"
        "Tool: write_note\n"
        "Reason: notes are paused\n\n"
        "Adjust your approach — try a different tool or different arguments."
    )
    policy = detached_policy(HookRegistry.empty())
    context, runtime = await _managed_context(tmp_path)
    # The call runs in the context's conversation, so its hooks are the context's.
    context = replace(context, hooks=HookBindings(registry=HookRegistry.from_plugins([_plugin("policy", [decline])])))
    owner = context.execution_identity
    model = ScriptedModel(
        [
            calls(tool_call("write_note", "note-call")),
            calls(tool_call("read_tool_output", "lookup", tool_call_id="note-call")),
            answer("done"),
        ],
    )
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(
                    job_actor(job_tool(write_note)),
                    model,
                    session_id=context.session_id,
                    middleware=(policy,),
                    generated=tool_output_offer().project().functions,
                    tool_output_reader=bind_tool_output_reader(None),
                )
        failed, lookup_call = record.tools
        assert failed.is_error
        assert failed.result == declined
        assert str(lookup_call.result).startswith("No retained tool output")
        assert ran == []
        job = (await runtime.list_jobs(owner=owner, depth=0))[0]
        assert (job.status, job.result) == ("failed", declined)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_resource_owner_releases_only_after_last_child() -> None:
    """Parent cleanup remains deferred until both accepted operations settle."""
    closed = []

    async def cleanup() -> None:
        closed.append("closed")

    async with execution_resources() as resources:
        first = resources.acquire()
        second = resources.acquire()
        assert defer_execution_cleanup(cleanup)
    assert closed == []
    await first.release()
    assert closed == []
    await second.release()
    assert closed == ["closed"]


@pytest.mark.asyncio
async def test_run_connected_toolkit_call_stays_inline_through_human_followup(tmp_path: Path) -> None:
    """A human follow-up cannot detach a call whose SDK connection lasts only for its run."""
    started, release = asyncio.Event(), asyncio.Event()

    class ConnectionTools(Toolkit):
        requires_connect = True

        def __init__(self) -> None:
            super().__init__(name="connection", tools=[self.read])

        async def read(self) -> str:
            started.set()
            await release.wait()
            return "connected result"

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    signal = asyncio.Event()
    model = ScriptedModel([calls(tool_call("read", "read-call")), answer("done")])
    actor = job_actor(*toolkit_job_tools(ConnectionTools(), authored_name="connection").values())

    @owned_tool_execution(enabled=always_owned)
    async def parent_run() -> object:
        return await run_job_turn(actor, model, session_id=context.session_id)

    try:
        with tool_runtime_context(context), pending_human_messages_context(signal):
            parent = asyncio.create_task(parent_run())
            await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
            signal.set()
            release.set()
            record = await asyncio.wait_for(parent, JOB_TEST_TIMEOUT)
        assert record.tools[0].result == "connected result"
        assert "background_after" not in model.requests[0].tools[0].parameters["properties"]
        assert await runtime.list_jobs(owner=owner, depth=0) == []
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "error_text"),
    [(None, None), ("text", "iteration failed"), ("no text", "TimeoutError")],
)
async def test_generator_result_finishes_inside_owned_operation(
    tmp_path: Path,
    failure: str | None,
    error_text: str | None,
) -> None:
    """Generator output and failures settle before their execution resources close; a failure without text names its type."""
    started, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def generated() -> AsyncIterator[ToolValue | str]:
        try:
            yield "event text"
            started.set()
            await release.wait()
            if failure == "text":
                msg = "iteration failed"
                raise ValueError(msg)
            if failure == "no text":
                raise TimeoutError
            yield ToolValue(content="picture", images=(Image(content=b"image"),))
        finally:
            closed.set()

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    signal = asyncio.Event()
    model = ScriptedModel([calls(tool_call("generated", "generator-call")), answer("done")])
    actor = job_actor(job_tool(generated))

    @owned_tool_execution(enabled=always_owned)
    async def parent_run() -> object:
        return await run_job_turn(actor, model, session_id=context.session_id)

    try:
        with tool_runtime_context(context), pending_human_messages_context(signal):
            parent = asyncio.create_task(parent_run())
            await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
            signal.set()
            record = await asyncio.wait_for(parent, JOB_TEST_TIMEOUT)
            assert not closed.is_set()
            job_id = json.loads(str(record.tools[0].result))["job_id"]
            release.set()
            signal.clear()
            result = await runtime.wait(job_id, owner=owner, depth=0)
            assert closed.is_set()
            assert result.job.status == ("failed" if failure else "completed")
            payload = await read_result_payload(runtime, result.job)
            if failure:
                assert payload.error == error_text
                assert result.job.result == error_text
            else:
                assert isinstance(payload.value, ToolValue)
                assert payload.value.content == "event textpicture"
                assert payload.value.images[0].content == b"image"
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_exact_call_reattachment_rejects_changed_arguments(tmp_path: Path) -> None:
    """One call identity cannot launch a second invocation with changed arguments."""
    invocations = []

    async def record(value: str) -> str:
        invocations.append(value)
        return value

    context, runtime = await _managed_context(tmp_path)
    actor = job_actor(job_tool(record))
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                first = await call_job_tool(actor, "record", {"value": "first"}, call_id="same-call", run_id="same-run")
                again = await call_job_tool(actor, "record", {"value": "first"}, call_id="same-call", run_id="same-run")
                assert first.content == again.content == "first"
                # The refused call fails as a call; the reply's run goes on.
                changed = await call_job_tool(
                    actor,
                    "record",
                    {"value": "changed"},
                    call_id="same-call",
                    run_id="same-run",
                )
                assert changed.is_error
                assert "not available" in changed.content
        assert invocations == ["first"]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["current", "legacy"])
async def test_managed_review_reattaches_without_store_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    """In-job review accepts both ID formats; replaying the same call keeps its outcome and never asks again."""
    context, runtime = await _managed_context(tmp_path)
    load = AsyncMock(side_effect=AssertionError("Hot reattach and new admission must not read by ID"))
    monkeypatch.setattr(type(runtime._store), "load_by_id", load)
    decisions: list[str] = []

    async def approve(job_id: str, *_args: object, **_kwargs: object) -> BackgroundApprovalDecision:
        decisions.append(job_id)
        return BackgroundApprovalDecision("approved", None)

    monkeypatch.setattr(approvals, "_decide", approve)

    async def review() -> str:
        status, reason = await approvals.ask_tool_call_review(
            {"change": "edit"},
            approver="@alice:test",
            timeout_seconds=10,
        )
        return reason or status

    tool = job_tool(review)
    actor = job_actor(replace(tool, function=replace(tool.function, reviews_in_job=True)))
    digest = legacy_call_job_id if legacy else call_job_id
    job_id = digest(context.execution_identity, "run", "call")
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                with monkeypatch.context() as patch:
                    if legacy:
                        patch.setattr(execution, "JOB_ID_LENGTH", 64)  # Admit with the pre-upgrade ID.
                    first = await call_job_tool(actor, "review")
                again = await call_job_tool(actor, "review")
        assert first.content == again.content == "approved"
        assert [job.job_id for job in runtime.retained_jobs()] == [job_id]
        assert decisions == [job_id]
        load.assert_not_awaited()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_managed_call_reattaches_to_consumed_legacy_job_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replaying a cold legacy call returns the saved result without executing the body a second time."""
    executions = 0

    async def count() -> str:
        nonlocal executions
        executions += 1
        return f"execution {executions}"

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    actor = job_actor(job_tool(count))
    legacy_id = legacy_call_job_id(owner, "run", "call")
    try:
        async with execution_resources():
            with tool_runtime_context(context), monkeypatch.context() as patch:
                patch.setattr(execution, "JOB_ID_LENGTH", 64)
                first = await call_job_tool(actor, "count")
        assert first.content == "execution 1"
        waited = await runtime.wait(legacy_id, owner=owner, depth=0)
        await runtime.acknowledge_wait(legacy_id, waited.claim, returned_inline=True)
    finally:
        await runtime.shutdown()

    restored = await tool_job_runtime(tmp_path)
    register_background_runtime(context.runtime_paths, restored)
    try:
        await restored.recover()
        assert restored.retained_job(legacy_id) is None
        async with execution_resources():
            with tool_runtime_context(context):
                # Even with a cold legacy row in this conversation, a fresh call needs no point lookup.
                load = AsyncMock(side_effect=AssertionError("Fresh admission must not read by ID"))
                with monkeypatch.context() as patch:
                    patch.setattr(type(restored._store), "load_by_id", load)
                    fresh = await call_job_tool(actor, "count", call_id="new-call")
                assert fresh.content == "execution 2"
                load.assert_not_awaited()
                assert restored.retained_job(legacy_id) is None
                replay = await call_job_tool(actor, "count")
        assert replay == first
        assert executions == 2
        assert set(await saved_jobs(tmp_path)) == {legacy_id, call_job_id(owner, "run", "new-call")}
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_a_reattached_call_reads_a_job_saved_failed_without_error_text_as_failed(tmp_path: Path) -> None:
    """A call that reattaches to a failed job older releases saved without error text fails with a text that says so."""

    async def times_out() -> str:
        raise TimeoutError

    actor = job_actor(job_tool(times_out))
    context, runtime = await _managed_context(tmp_path)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                first = await call_job_tool(actor, "times_out", call_id="same-call", run_id="same-run")
    finally:
        await runtime.shutdown()
    assert first == ToolOutcome(content="TimeoutError", is_error=True)
    [job] = (await saved_jobs(tmp_path)).values()
    # Releases through v2026.10.512 saved the empty text of such an exception; the runtime saved it as the result alone.
    await write_saved_job(tmp_path, job.job_id, json.dumps(asdict(replace(job, result="", has_result_payload=False))))
    restored = await tool_job_runtime(tmp_path)
    register_background_runtime(context.runtime_paths, restored)
    try:
        await restored.recover()
        async with execution_resources():
            with tool_runtime_context(context):
                again = await call_job_tool(actor, "times_out", call_id="same-call", run_id="same-run")
    finally:
        await restored.shutdown()
    assert again == ToolOutcome(content="Background tool job failed.", is_error=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("save_fails", [False, True])
async def test_fast_result_acknowledges_exact_saved_run(  # noqa: PLR0915 - Receipt, save, and restart boundaries.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    save_fails: bool,
) -> None:
    """A fast foreground result suppresses delivery only after database readback."""
    paths = _runtime_paths(tmp_path)
    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    context = replace(_delegate_runtime_context(config, paths), membership_turn_id="$original-request")
    owner = context.execution_identity
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", config, paths, owner)

    async def fast_tool() -> str:
        return "actual result"

    model = ScriptedModel([calls(tool_call("fast_tool", "exact-call", background_after=None)), answer("done")])
    storage = storage_factory()
    actor = job_actor(job_tool(fast_tool))
    if save_fails:

        def fail_save(*_args: object, **_kwargs: object) -> Never:
            msg = "storage unavailable"
            raise RuntimeError(msg)

        monkeypatch.setattr(type(storage), "_save", fail_save)

    @owned_tool_execution(enabled=always_owned)
    async def parent_run() -> object:
        set_consumption_storage(storage_factory)
        try:
            return await run_job_turn(actor, model, session_id=context.session_id, store=storage)
        finally:
            await runtime.quiesce()

    try:
        with tool_runtime_context(context):
            if save_fails:
                with pytest.raises(RuntimeError, match="storage unavailable"):
                    await parent_run()
            else:
                record = await parent_run()
                assert record.tools[0].result == "actual result"
        jobs = runtime.retained_jobs()
        assert len(jobs) == 1
        assert jobs[0].adapter["arguments"] == encode_tool_result({"background_after": None})
        assert jobs[0].source_event_id == "$original-request"
        assert jobs[0].owner == owner
        assert jobs[0].consumed is not save_fails
        assert len(pending_outcomes(runtime)) == int(save_fails)
        await runtime.shutdown()
        restored = await tool_job_runtime(tmp_path)
        try:
            await restored.recover()
            saved = await lookup(restored, jobs[0].job_id, owner=owner, depth=0)
            assert saved.source_event_id == "$original-request"
            assert saved.owner == owner
            assert saved.consumed is not save_fails
            assert len(pending_outcomes(restored)) == int(save_fails)
            assert saved.adapter["arguments"] == encode_tool_result({"background_after": None})
        finally:
            await restored.shutdown()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_cancel_returns_while_a_sync_job_waits_for_its_thread(tmp_path: Path) -> None:
    """A cancel returns at once, and cannot settle or release resources before the actual sync worker exits."""
    started, release = threading.Event(), threading.Event()
    finished = threading.Event()

    def slow_tool() -> str:
        started.set()
        release.wait(5)
        finished.set()
        return "finished"

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    signal = asyncio.Event()
    model = ScriptedModel([calls(tool_call("slow_tool", "sync-call")), answer("done")])
    actor = job_actor(job_tool(slow_tool, authored_name="slow"))

    @owned_tool_execution(enabled=always_owned)
    async def parent_run() -> object:
        return await run_job_turn(actor, model, session_id=context.session_id)

    try:
        with tool_runtime_context(context), pending_human_messages_context(signal):
            parent = asyncio.create_task(parent_run())
            assert await asyncio.to_thread(started.wait, JOB_TEST_TIMEOUT)
            signal.set()
            record = await asyncio.wait_for(parent, JOB_TEST_TIMEOUT)
            job_id = json.loads(str(record.tools[0].result))["job_id"]
            # The model's cancel returns at once; the job settles once the actual thread exits.
            requested = await asyncio.wait_for(runtime.cancel(job_id, owner=owner, depth=0), JOB_TEST_TIMEOUT)
            assert requested.status == "cancel_requested"
            assert not finished.is_set()
            drain = runtime._entries[job_id].drain
            assert drain is not None
            done, _ = await asyncio.wait({drain}, timeout=0.05)
            assert not done, "cancellation settled while synchronous side effects were still running"
            release.set()
            await wait_for_status(runtime, job_id, "cancelled")
            assert finished.is_set()
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True])
async def test_a_jobs_blocking_call_runs_on_its_own_thread_not_the_shared_pool(tmp_path: Path, managed: bool) -> None:
    """A job's call may block for hours, so what its entrypoint offloads, like a worker request, gets its own thread."""
    shared = ThreadPoolExecutor(thread_name_prefix="shared-pool")
    threads: list[str] = []

    def blocking() -> str:
        threads.append(threading.current_thread().name)
        return "done"

    async def offloading() -> str:
        return await run_async_entrypoint_blocking_call(blocking, executor=shared)

    paths = _runtime_paths(tmp_path)
    config = Config(
        agents={"leader": AgentConfig(display_name="Leader")},
        background_tool_jobs=BackgroundToolJobsConfig(enabled=managed),
    )
    context = _delegate_runtime_context(config, paths)
    runtime = await tool_job_runtime(tmp_path)
    if managed:
        pin_background_tool_jobs(context.config, paths)
        register_background_runtime(paths, runtime)
    model = ScriptedModel([calls(tool_call("offloading", "offloading-call")), answer("done")])
    actor = job_actor(job_tool(offloading, authored_name="threads"))

    @owned_tool_execution(enabled=always_owned)
    async def parent_run() -> object:
        return await run_job_turn(actor, model, session_id=context.session_id)

    try:
        with tool_runtime_context(context):
            await asyncio.wait_for(parent_run(), JOB_TEST_TIMEOUT)
        [thread] = threads
        assert thread.startswith("mindroom-job-call" if managed else "shared-pool")
    finally:
        shared.shutdown(wait=False)
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "failed"])
async def test_a_cancel_of_an_ended_job_does_not_replay_its_outcome(tmp_path: Path, outcome: str) -> None:
    """A cancel of an ended job neither replays its outcome's errors or state changes nor acknowledges it."""
    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    context, runtime = await _managed_context(tmp_path, config)
    owner = context.execution_identity
    paths = context.runtime_paths

    async def original() -> str:
        current_call().session_state["counter"] = 1
        if outcome == "failed":
            message = "original execution failed"
            raise RuntimeError(message)
        return "original output"

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", config, paths, owner)

    storage = storage_factory()
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                await call_job_tool(
                    job_actor(job_tool(original)),
                    "original",
                    call_id="original-call",
                    run_id="original-run",
                    session_state={"counter": 0},
                )
        job = (await runtime.list_jobs(owner=owner, depth=0))[0]
        model = ScriptedModel(
            [calls(tool_call("job", "cancel-call", action="cancel", job_id=job.job_id)), answer("Cancelled.")],
        )
        controls = job_actor(*toolkit_job_tools(_job_controls(context), authored_name="job").values())

        @owned_tool_execution(enabled=always_owned)
        async def cancel() -> object:
            set_consumption_storage(storage_factory)
            with tool_runtime_context(context):
                return await run_job_turn(
                    controls,
                    model,
                    "cancel",
                    session_id=context.session_id,
                    session_state={"counter": 0},
                    store=storage,
                )

        record = await cancel()
        assert not record.tools[0].is_error
        assert json.loads(str(record.tools[0].result))["job_id"] == job.job_id
        session = storage.load_session(context.session_id)
        assert session is not None
        assert session.session_state.get("counter", 0) == 0
        # The job had already ended, so its outcome stays for the next notice or collect to report.
        assert [pending.job_id for pending in pending_outcomes(runtime)] == [job.job_id]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("later_counter", [0, 1, 9])
async def test_saved_result_reread_preserves_later_session_state(
    tmp_path: Path,
    restart: bool,
    later_counter: int,
) -> None:
    """Old output is readable across turns and restart without repeating mutations or conflict warnings."""
    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    context, runtime = await _managed_context(tmp_path, config)
    owner = context.execution_identity
    paths = context.runtime_paths

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", config, paths, owner)

    async def change_state() -> str:
        current_call().session_state["counter"] = 1
        return "original output"

    storage = storage_factory()

    @owned_tool_execution(enabled=always_owned)
    async def run(actor: JobActor, model: ScriptedModel, state: dict[str, object], run_id: str) -> RunRecord:
        set_consumption_storage(storage_factory)
        with tool_runtime_context(context):
            return await run_job_turn(
                actor,
                model,
                "continue",
                run_id=run_id,
                session_id=context.session_id,
                session_state=state,
                store=storage,
            )

    try:
        first_state: dict[str, object] = {"counter": 0}
        model = ScriptedModel([calls(tool_call("change_state", "change")), answer("done")])
        await run(job_actor(job_tool(change_state)), model, first_state, "first")
        assert first_state["counter"] == 1
        (job,) = runtime.retained_jobs()
        assert job.consumed
        if restart:
            await runtime.shutdown()
            runtime = await tool_job_runtime(tmp_path)
            await runtime.recover()
            register_background_runtime(paths, runtime)
        later_state: dict[str, object] = {"counter": later_counter}
        model = ScriptedModel([calls(tool_call("job", "reread", action="wait", job_id=job.job_id)), answer("again")])
        controls = job_actor(*toolkit_job_tools(_job_controls(context), authored_name="job").values())
        later = await run(controls, model, later_state, "later")
        assert later_state["counter"] == later_counter
        assert later.tools[0].result == "original output"
        assert pending_outcomes(runtime) == []
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_job_list_skips_a_call_that_returned_inline_earlier_in_the_same_turn(tmp_path: Path) -> None:
    """A call that returned its result inline is no job, even before the reply that got it is saved."""
    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    context, runtime = await _managed_context(tmp_path, config)
    owner = context.execution_identity

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", config, context.runtime_paths, owner)

    async def report(topic: str) -> str:
        return f"report on {topic}"

    model = ScriptedModel(
        [
            calls(tool_call("report", "report-call", topic="alpha", background_after=None)),
            calls(tool_call("job", "list-call", action="list")),
            answer("done"),
        ],
    )
    controls = toolkit_job_tools(_job_controls(context), authored_name="job").values()
    actor = job_actor(job_tool(report), *controls)
    storage = storage_factory()

    @owned_tool_execution(enabled=always_owned)
    async def run() -> object:
        set_consumption_storage(storage_factory)
        with tool_runtime_context(context):
            return await run_job_turn(actor, model, "Report on alpha", session_id=context.session_id, store=storage)

    try:
        record = await run()
        assert [tool.result for tool in record.tools if tool.tool_call_id == "list-call"] == ["[]"]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_key_a_sibling_writes_as_the_job_starts_survives_its_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key a sibling adds right after the job copies the live state is neither deleted nor a conflict."""

    async def change_state() -> str:
        current_call().session_state["changed"] = 1
        return "result"

    detached = execution._detached

    def detached_then_a_sibling_writes(call: JobCall) -> JobCall:
        frozen = detached(call)
        # An inline sync sibling of the same batch writes between the job's copy and anything read after it.
        call.context.session_state["sibling"] = "kept"
        return frozen

    monkeypatch.setattr(execution, "_detached", detached_then_a_sibling_writes)
    context, runtime = await _managed_context(tmp_path)
    state: dict[str, object] = {"changed": 0}

    @owned_tool_execution(enabled=always_owned)
    async def reply() -> ToolOutcome:
        async with execution_resources():
            with tool_runtime_context(context):
                return await call_job_tool(
                    job_actor(job_tool(change_state)),
                    "change_state",
                    call_id="state-call",
                    run_id="origin",
                    session_state=state,
                )

    try:
        outcome = await reply()
        assert outcome.content == "result"
        assert state == {"changed": 1, "sibling": "kept"}
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_later_consumption_merges_only_changed_state_and_reports_conflicts(tmp_path: Path) -> None:
    """Background mutation stays isolated, and later consumption preserves newer keys."""
    started, release = asyncio.Event(), asyncio.Event()

    async def change_state() -> str:
        started.set()
        await release.wait()
        current_call().session_state.update({"changed": 1, "conflict": "tool"})
        return "result"

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    signal = asyncio.Event()
    tool = job_tool(change_state)
    state: dict[str, object] = {"changed": 0, "conflict": "old", "unrelated": "old"}
    try:
        async with execution_resources():
            with tool_runtime_context(context), pending_human_messages_context(signal):
                parent = asyncio.create_task(
                    call_job_tool(
                        job_actor(tool),
                        "change_state",
                        call_id="state-call",
                        run_id="origin",
                        session_state=state,
                    ),
                )
                await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
                signal.set()
                returned = await parent
                job_id = json.loads(returned.content)["job_id"]
                release.set()
                signal.clear()
                waited = await runtime.wait(job_id, owner=owner, depth=0)
                assert state == {"changed": 0, "conflict": "old", "unrelated": "old"}
                state.update({"conflict": "newer", "unrelated": "newer"})
                claims = ConsumptionOwner()
                call = JobCall(
                    tool=tool,
                    arguments={},
                    context=ToolCallContext(
                        run_id="origin",
                        session_id="session",
                        call_id="state-call",
                        session_state=state,
                        user_id=None,
                    ),
                    team=False,
                )
                with consumption_context(claims):
                    value, _ = await consume_tool_job(runtime, waited.job, waited.claim, job_call=call)
                    await claims.finalize()
                assert state["changed"] == 1
                assert state["conflict"] == state["unrelated"] == "newer"
                assert value == ToolValue(content="result\nSession state conflicts: conflict")
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("rich", [False, True])
async def test_streamed_state_conflict_notice_reaches_the_tool_message(tmp_path: Path, *, rich: bool) -> None:
    """A drained stream's result retains the consumption warning and newer parent state, and its media."""
    started, release = asyncio.Event(), asyncio.Event()

    async def generated() -> AsyncIterator[str | ToolValue]:
        started.set()
        await release.wait()
        current_call().session_state.update({"changed": 1, "conflict": "tool"})
        yield "progress "
        yield ToolValue(content="Result.", images=(Image(content=b"image"),)) if rich else "Result."

    context, runtime = await _managed_context(tmp_path)
    state: dict[str, object] = {"changed": 0, "conflict": "old"}
    model = ScriptedModel([calls(tool_call("generated", "stream-state")), answer("done")])

    @owned_tool_execution(enabled=always_owned)
    async def reply() -> object:
        with tool_runtime_context(context):
            return await run_job_turn(job_actor(job_tool(generated)), model, session_state=state)

    pending = asyncio.create_task(reply())
    try:
        await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
        state["conflict"] = "newer"
        release.set()
        record = await pending
        assert state["changed"] == 1
        assert state["conflict"] == "newer"
        result = str(record.tools[0].result)
        assert result.startswith("progress Result.")
        assert result.count("Session state conflicts: conflict") == 1
        follow_up = model.requests[1].messages[-1]
        assert (follow_up.role == "user" and [image.content for image in follow_up.images or ()] == [b"image"]) is rich
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["driver_type", "oversized", "missing_file", "cyclic"])
async def test_a_call_that_ran_never_reads_as_one_that_did_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    result: str,
) -> None:
    """A result the job cannot keep as returned still tells the model the call ran, so it is not repeated.

    A value with no wire tag keeps its text, as inline; a result over the size limit, whose media file is gone, or
    that refers to itself says the call took effect.
    """
    ran: list[str] = []

    async def create_event() -> dict[str, object] | ToolValue:
        ran.append("created")
        if result == "missing_file":
            return ToolValue(content="event card", images=(Image(filepath=str(tmp_path / "gone.png")),))
        if result == "cyclic":
            cycle: dict[str, object] = {}
            cycle["self"] = cycle
            return cycle
        return {"at": datetime(2026, 10, 10, tzinfo=UTC)}

    if result == "oversized":
        monkeypatch.setattr(results, "_MAX_ENCODED_RESULT_BYTES", 64)
    context, runtime = await _managed_context(tmp_path)
    model = ScriptedModel([calls(tool_call("create_event", "event-call")), answer("done")])
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(job_actor(job_tool(create_event)), model, "Create")
        [tool] = record.tools
        assert ran == ["created"]
        if result == "driver_type":
            assert not tool.is_error
            assert "2026-10-10 00:00:00+00:00" in str(tool.result)
        else:
            assert tool.is_error
            assert "The call ran" in str(tool.result)
            assert "do not call it again" in str(tool.result)
        if result == "cyclic":
            assert "could not be saved (it refers to itself)" in str(tool.result)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["waited", "failed", "released", "stopped"])
async def test_reply_records_a_managed_call_before_its_job_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A restart's account names a job's call as it names an inline one, and a Stop committed first refuses it.

    A call whose job failed is recorded as a failed outcome with the text the model read, as an inline call is.
    """
    reply_returned = _hold_job_outcomes(monkeypatch) if case == "released" else threading.Event()
    ran: list[str] = []

    async def write_note(text: str) -> str:
        ran.append(text)
        if case == "failed":
            msg = "the notes are read-only"
            raise PermissionError(msg)
        return f"noted {text}"

    context, runtime = await _managed_context(tmp_path)
    arguments: dict[str, object] = {"text": "hello"}
    if case == "released":
        arguments["background_after"] = 0
    model = ScriptedModel([calls(tool_call("write_note", "note-call", **arguments)), answer("done")])
    actor = job_actor(job_tool(write_note))
    recorder = SpanRecorder(stopped=case == "stopped")
    owner = context.execution_identity
    try:
        async with execution_resources():
            with tool_runtime_context(context), recording_tool_calls(recorder):
                if case == "stopped":
                    with pytest.raises(asyncio.CancelledError):
                        await run_job_turn(actor, model, "Note")
                    assert (ran, recorder.records, await runtime.list_jobs(owner=owner, depth=0)) == ([], [], [])
                    return
                record = await run_job_turn(actor, model, "Note")
        [tool] = record.tools
        result = tool.result
        # The record keeps the call's application arguments, never the reserved wait budget.
        assert recorder.records[0] == ("started", "write_note", {"text": "hello"}, None)
        returned = ToolOutcome(content=str(result), is_error=True) if case == "failed" else result
        assert recorder.records[1] == ("finished", "write_note", {"text": "hello"}, returned)
        assert tool.is_error is (case == "failed")
        if case == "released":
            handle = json.loads(str(result))
            assert handle["tool"] == "write_note"
            reply_returned.set()
            await wait_for_status(runtime, handle["job_id"], "completed")
        elif case == "failed":
            assert result == "the notes are read-only"
        else:
            assert result == "noted hello"
        assert ran == ["hello"]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_handle", [False, True])
async def test_a_call_whose_access_resolves_during_its_wait_returns_its_handle(
    tmp_path: Path,
    custom_handle: bool,
) -> None:
    """A call that ran while its requester's access re-resolved returns its job handle, so the model never repeats it.

    The job stays held, so the reply waits for it and a wake delivers its result once the access resolves.
    """
    grant = {"access": "allowed"}
    ran: list[str] = []

    async def pay() -> str:
        ran.append("paid")
        # A membership refresh starts while the call runs.
        grant["access"] = "pending"
        return "paid"

    paths = _runtime_paths(tmp_path)
    context = _delegate_runtime_context(Config(agents={"leader": AgentConfig(display_name="Leader")}), paths)
    runtime = await tool_job_runtime(
        tmp_path,
        grant=lambda _job: grant["access"],
    )
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)

    def sentinel_handle(job: BackgroundJob) -> str:
        assert job.result is None
        return "custom pending handle"

    class PayTools(Toolkit, ManagedJobToolkit):
        async def managed_job(self, *_args: object, **_kwargs: object) -> JobSpec:
            async def operation() -> BackgroundOutcome:
                return BackgroundOutcome("completed", await pay())

            return JobSpec(tool_name="pay", adapter={}, operation=operation, handle=sentinel_handle)

    if custom_handle:
        tools = toolkit_job_tools(PayTools(name="application", tools=[pay]), authored_name="application")
        actor = job_actor(*tools.values())
    else:
        actor = job_actor(job_tool(pay))
    model = ScriptedModel(
        [
            calls(tool_call("pay", "pay-call")),
            calls(tool_call("read_tool_output", "lookup", tool_call_id="pay-call")),
            answer("done"),
        ],
    )
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(
                    actor,
                    model,
                    "Pay",
                    generated=tool_output_offer().project().functions,
                    tool_output_reader=bind_tool_output_reader(None),
                )
        tool, recall = record.tools
        assert str(recall.result).startswith("No retained tool output")
        assert ran == ["paid"]
        assert not tool.is_error
        tool_result = str(tool.result)
        if custom_handle:
            assert tool_result == "custom pending handle"
        else:
            handle = json.loads(tool_result)
            assert (handle["tool"], handle["access"], handle["summary"]) == ("pay", "pending", None)
            assert 'retrieve a saved result with job(action="wait")' in handle["note"]
        assert "paid" not in tool_result
        [job_id] = runtime._entries
        await wait_for_status(runtime, job_id, "completed")
        # Its outcome stays unconsumed for the wake.
        assert not runtime._entries[job_id].job.consumed
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(
    ("resolution", "error"),
    [
        ("member", None),
        ("member_without_publication", None),
        ("not_member", "Tool job is not available in this conversation."),
        ("tool_revoked", "Tool job is not available in this conversation."),
        ("pending", "Room membership is still loading; try again shortly."),
    ],
)
async def test_fresh_tool_call_waits_for_requester_membership(
    tmp_path: Path,
    resolution: str,
    error: str | None,
) -> None:
    """A queued call only runs after membership grants it; a refusal fails the call, not the reply."""
    waiting = asyncio.Event()

    class Membership(ResolvingMembership):
        waits = 0

        async def wait_for_publication(self) -> None:
            self.waits += 1
            assert coordinator.runtime.retained_jobs() == ()
            waiting.set()
            try:
                await super().wait_for_publication()
            except asyncio.CancelledError:
                if resolution == "member_without_publication":
                    # The grant can become allowed without a publication that wakes this wait.
                    self.state = "member"
                raise

        def resolve(self) -> None:
            self.state = "member" if resolution == "tool_revoked" else resolution
            self._publish(self.snapshot)

    config, paths, owner = _owner_probe_turn(tmp_path)
    config.agents["leader"].access = ResponderAccessConfig(current_room_members=True)
    membership = Membership()
    journal = tool_job_journal(paths.storage_root)
    coordinator = ToolJobRuntimeCoordinator(paths, lambda: config, lambda _name: None, membership, lambda: journal)
    model = ScriptedModel([calls(tool_call("touch", "call-touch")), answer("done")])

    with registered_toolkit("owner_probe", _OwnerProbe):
        context = _delegate_runtime_context(config, paths, execution_identity=owner)
        toolkit = get_tool_by_name(
            "owner_probe",
            paths,
            worker_target=None,
            runs_in_worker=False,
            tools=builtin_tool_registry(),
        )
        tools = toolkit_job_tools(toolkit, authored_name="owner_probe", snapshot=authority_snapshot(config, "leader"))

        async def reply() -> RunRecord:
            async with execution_resources():
                with tool_runtime_context(context):
                    return await run_job_turn(job_actor(*tools.values()), model, "Touch it")

        try:
            await coordinator.initialize()
            register_background_runtime(paths, coordinator.runtime)
            with capture_logs() as logs:
                async with asyncio.TaskGroup() as group:
                    record_task = group.create_task(reply())
                    wait_task = group.create_task(waiting.wait())
                    done, _ = await asyncio.wait({record_task, wait_task}, return_when=asyncio.FIRST_COMPLETED)
                    if wait_task not in done:
                        pytest.fail(
                            f"Reply finished without waiting for membership: {record_task.result().tools[0].result}",
                        )
                    if resolution == "tool_revoked":
                        config.agents["leader"].tools = []
                    if resolution != "member_without_publication":
                        membership.resolve()
            record = record_task.result()
            assert (record.status, record.content) == (RunStatus.completed, "done")
            [tool] = record.tools
            assert (tool.is_error, tool.result) == (error is not None, error or "touched")
            grant, level = ("pending", "warning") if resolution == "pending" else ("denied", "info")
            assert [entry for entry in logs if entry.get("event") == "Refused tool-job admission"] == (
                []
                if error is None
                else [
                    {
                        "event": "Refused tool-job admission",
                        "log_level": level,
                        "agent_name": "leader",
                        "tool_name": "touch",
                        "toolkit_name": "owner_probe",
                        "grant": grant,
                    },
                ]
            )
            assert len(await saved_jobs(paths.storage_root)) == int(error is None)
            if resolution != "pending":
                assert membership.waits == 1
        finally:
            await coordinator.stop()
            await journal.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["start", "authority"])
async def test_a_refused_job_fails_its_call_not_the_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refusal: str,
) -> None:
    """A call the job runtime refuses fails as that call; the run goes on.

    The runtime denies the job at admission, or the call's authority before admission, as after
    a reload removed its toolkit while the model was answering.
    """
    ran: list[str] = []

    async def write_note() -> str:
        ran.append("note")
        return "noted"

    paths = _runtime_paths(tmp_path)
    context = _delegate_runtime_context(Config(agents={"leader": AgentConfig(display_name="Leader")}), paths)
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: "denied" if refusal == "start" else "allowed")
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)
    if refusal == "authority":

        def refuse(*_args: object) -> None:
            msg = "Tool job is not available in this conversation."
            raise JobAccessError(msg)

        monkeypatch.setattr(runtime, "authorize_execution", refuse)
    model = ScriptedModel([calls(tool_call("write_note", "note-call")), answer("done")])
    recorder = SpanRecorder(stopped=False)

    async def cleanup() -> None:
        return None

    try:
        async with execution_resources():
            with tool_runtime_context(context), recording_tool_calls(recorder):
                record = await run_job_turn(job_actor(job_tool(write_note)), model, "Note")
            # The refused call gave its resource reference back, so the reply's own cleanup is not deferred.
            assert defer_execution_cleanup(cleanup) is False
        assert record.status is RunStatus.completed
        assert record.content == "done"
        [tool] = record.tools
        assert tool.is_error
        assert ran == []
        # A job the runtime refused finishes the record its call opened as failed; a call refused before admission
        # opens none.
        assert recorder.records == (
            [
                ("started", "write_note", {}, None),
                ("finished", "write_note", {}, ToolOutcome(content=str(tool.result), is_error=True)),
            ]
            if refusal == "start"
            else []
        )
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unreadable", "closed"])
async def test_a_managed_call_that_fails_unexpectedly_finishes_its_record_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A managed call that fails with any error, such as an unreadable outcome, is recorded failed as the model reads it.

    A call whose reply's execution resources already closed fails the same way, before any job starts.
    """
    ran: list[str] = []

    async def write_note() -> str:
        ran.append("note")
        return "noted"

    async def unreadable(*_args: object, **_kwargs: object) -> Never:
        msg = "The job's result could not be read."
        raise ValueError(msg)

    def closed(_resources: object) -> Never:
        msg = "Execution resources have already closed"
        raise RuntimeError(msg)

    if failure == "unreadable":
        monkeypatch.setattr(execution, "consume_tool_job", unreadable)
    else:
        monkeypatch.setattr(ExecutionResources, "acquire", closed)
    context, runtime = await _managed_context(tmp_path)
    model = ScriptedModel([calls(tool_call("write_note", "note-call")), answer("done")])
    recorder = SpanRecorder(stopped=False)
    try:
        async with execution_resources():
            with tool_runtime_context(context), recording_tool_calls(recorder):
                record = await run_job_turn(job_actor(job_tool(write_note)), model, "Note")
        [tool] = record.tools
        expected = (
            "The job's result could not be read."
            if failure == "unreadable"
            else "Execution resources have already closed"
        )
        assert (tool.is_error, tool.result) == (True, expected)
        assert ran == (["note"] if failure == "unreadable" else [])
        assert recorder.records == [
            ("started", "write_note", {}, None),
            ("finished", "write_note", {}, ToolOutcome(content=expected, is_error=True)),
        ]
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("status", sorted(TERMINAL_STATUSES))
def test_a_read_of_one_job_fails_every_outcome_but_completion_with_its_reason(status: str) -> None:
    """The call that started a job and a later wait on it share this rule, so neither reads a denial as a success."""
    job = BackgroundJob("job", job_owner(), tool_name="slow", depth=0, status=status)  # type: ignore[arg-type]

    outcome = job_outcome(job, "the reason", ToolResultPayload(value="the reason"))

    assert outcome == ("the reason" if status == "completed" else ToolOutcome(content="the reason", is_error=True))


@pytest.mark.asyncio
async def test_a_call_cancelled_while_its_reply_waits_tells_the_model_not_to_run_it_again(tmp_path: Path) -> None:
    """A person's cancel of a call the reply still waits on reaches the model as a reason, never an empty failure."""
    started = asyncio.Event()

    async def slow_tool() -> str:
        started.set()
        await asyncio.Event().wait()
        return "finished"

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    model = ScriptedModel([calls(tool_call("slow_tool", "call")), answer("done")])

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", context.config, context.runtime_paths, owner)

    storage = storage_factory()

    @owned_tool_execution(enabled=always_owned)
    async def reply() -> object:
        set_consumption_storage(storage_factory)
        return await run_job_turn(
            job_actor(job_tool(slow_tool, authored_name="slow")),
            model,
            session_id=context.session_id,
            store=storage,
        )

    try:
        with tool_runtime_context(context), pending_human_messages_context(asyncio.Event()):
            running = asyncio.create_task(reply())
            await asyncio.wait_for(started.wait(), JOB_TEST_TIMEOUT)
            (job,) = runtime.retained_jobs()
            await runtime.request_cancel(job.job_id)
            await asyncio.wait_for(running, JOB_TEST_TIMEOUT)
        [message] = [message for message in model.requests[1].messages if message.role == "tool"]
        assert message.tool_call_error
        assert "cancelled" in str(message.content)
        assert "do not call it again" in str(message.content)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_finished_call_counts_as_read_when_its_reply_fails_on_the_next_step(tmp_path: Path) -> None:
    """A call that finished inside its reply is read once the failed run is saved."""

    async def report(topic: str) -> str:
        return f"report on {topic}"

    async def overloaded() -> None:
        msg = "provider overloaded"
        raise ProviderError(msg, provider="Synthetic")

    context, runtime = await _managed_context(tmp_path)
    owner = context.execution_identity
    model = ScriptedModel([calls(tool_call("report", "call", topic="alpha")), [Await(overloaded)]])

    def storage_factory() -> ConversationStore:
        return create_session_storage("leader", context.config, context.runtime_paths, owner)

    storage = storage_factory()

    @owned_tool_execution(enabled=always_owned)
    async def reply() -> None:
        set_consumption_storage(storage_factory)
        await run_job_turn(job_actor(job_tool(report)), model, "Go", session_id=context.session_id, store=storage)

    try:
        with tool_runtime_context(context), suppress(ProviderError):
            await reply()
        (job,) = runtime.retained_jobs()
        assert job.status == "completed"
        assert job.consumed
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_call_whose_wait_is_refused_leaves_its_job_to_be_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call whose wait the runtime refuses fails, and gives its job back, so the job's outcome still gets reported."""
    gate = asyncio.Event()

    async def slow_tool() -> str:
        await gate.wait()
        return "finished"

    context, runtime = await _managed_context(tmp_path)

    async def refuse_wait(*_args: object, **_kwargs: object) -> Never:
        msg = "Tool job is not available in this conversation."
        raise JobAccessError(msg)

    monkeypatch.setattr(runtime, "wait", refuse_wait)
    model = ScriptedModel([calls(tool_call("slow_tool", "call")), answer("done")])
    key = ConversationKey(
        recipient=context.recipient,
        room_id=context.room_id,
        thread_id=context.resolved_thread_id,
        requester_id=context.requester_id,
        silent=False,
    )
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(job_actor(job_tool(slow_tool)), model, "Go")
        assert record.tools[0].is_error
        (job,) = runtime.retained_jobs()
        gate.set()
        await wait_for_status(runtime, job.job_id, "completed")
        assert [ended.job_id for ended in await runtime.ended_jobs(key)] == [job.job_id]
    finally:
        gate.set()
        await runtime.shutdown()


class _QueueTools(Toolkit):
    """A plugin's toolkit with a method of its own that happens to be named as the framework's job preparation."""

    def __init__(self) -> None:
        super().__init__(name="queue", tools=[self.summary])

    def managed_job(self, job_id: str) -> str:
        """Return the plugin's own name for a job, which has nothing to do with managed calls."""
        return f"queue:{job_id}"

    def summary(self) -> str:
        """Say what is queued."""
        return "queue empty"


@pytest.mark.asyncio
async def test_a_plugins_own_method_named_managed_job_does_not_make_its_toolkit_prepare_jobs(tmp_path: Path) -> None:
    """Only a toolkit that opts in by its class prepares its calls' jobs: a method's name opts nothing in.

    The reproducer of the second full review (Astra M2), which is a regression against main: the managed call
    failed with `managed_job() got an unexpected keyword argument 'job_id'` before the tool ran.
    """
    context, runtime = await _managed_context(tmp_path)
    actor = job_actor(*toolkit_job_tools(_QueueTools(), authored_name="queue").values())
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                outcome = await call_job_tool(actor, "summary")
        assert (outcome.content, outcome.is_error) == ("queue empty", False)
        assert execution.approval_can_run_as_job(actor.tools["summary"].function, _QueueTools())
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_managed_shell_job_does_not_inherit_reply_shell_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A managed run_shell_command job keeps running after the reply ends and closes its shell scope."""
    monkeypatch.setattr("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    context, runtime = await _managed_context(tmp_path)
    toolkit = get_tool_by_name(
        "shell",
        context.runtime_paths,
        worker_target=None,
        runs_in_worker=False,
        tool_init_overrides={"base_dir": str(workspace)},
        tools=builtin_tool_registry(),
    )
    actor = job_actor(*toolkit_job_tools(toolkit, authored_name="shell").values())
    model = ScriptedModel(
        [calls(tool_call("run_shell_command", "shell-call", args="sleep 0.7; echo managed-done")), answer("done")],
    )
    seen_scopes: list[object] = []

    @owned_tool_execution(enabled=always_owned)
    async def reply() -> RunRecord:
        seen_scopes.append(current_shell_background_scope())
        return await run_job_turn(actor, model, "Run build", session_id=context.session_id)

    try:
        with tool_runtime_context(context):
            record = await reply()
        assert len(seen_scopes) == 1
        assert seen_scopes[0] is not None
        assert current_shell_background_scope() is None
        [tool] = record.tools
        assert not tool.is_error, tool.result
        assert "Still running after" not in str(tool.result)
        (job,) = runtime.retained_jobs()
        assert job.status == "running"
        await wait_for_status(runtime, job.job_id, "completed")
        (completed,) = runtime.retained_jobs()
        assert completed.result == "managed-done"
        assert not (workspace / ".mindroom" / "shell").exists()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["blocking", "streaming"])
async def test_non_job_owned_turn_auto_backgrounds_shell_and_cleans_up_on_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """An owned non-job turn auto-backgrounds slow shell calls, never leaks scope across yields, and stops them on exit."""
    monkeypatch.setattr("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    paths = _runtime_paths(tmp_path)
    toolkit = get_tool_by_name(
        "shell",
        paths,
        worker_target=None,
        runs_in_worker=False,
        tool_init_overrides={"base_dir": str(workspace)},
        tools=builtin_tool_registry(),
    )
    (shell,) = toolkit_job_tools(toolkit, authored_name="shell").values()

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def check(ctx: ToolResultTransformContext) -> str | None:
        return f"[Checked]\n{ctx.result}" if ctx.tool_name == "run_shell_command" else None

    bindings = HookBindings(registry=HookRegistry.from_plugins([_plugin("policy", [check])]))
    config = Config(agents={"leader": AgentConfig(display_name="Leader")})
    context = replace(_delegate_runtime_context(config, paths), hooks=bindings)

    async def run_reply() -> str:
        model = ScriptedModel(
            [
                calls(tool_call("run_shell_command", "slow", args="sleep 10")),
                calls(tool_call("run_shell_command", "quick", args="printf 'native sample'")),
                calls(*(tool_call("read_tool_output", f"find-{key}", tool_call_id=key) for key in ("slow", "quick"))),
                answer("done"),
            ],
        )
        with tool_runtime_context(context):
            record = await run_job_turn(
                job_actor(),
                model,
                session_id=context.session_id,
                generated=(shell.function, *tool_output_offer().project().functions),
                tool_output_reader=bind_tool_output_reader(None),
                middleware=(build_tool_hook_middleware(bindings, config, paths),),
            )
        shown = {msg.tool_call_id: msg.get_content_string() for msg in model.requests[2].messages if msg.role == "tool"}
        results = {call.tool_call_id: str(call.result) for call in record.tools}
        assert shown["slow"].startswith("[Checked]\nStill running")
        assert shown["quick"] == "[Checked]\nnative sample"
        assert results["find-slow"].startswith("No retained tool output")
        assert results["find-quick"].endswith(shown["quick"])
        return shown["slow"]

    run_blocking = owned_tool_execution(enabled=lambda: False)(run_reply)

    @owned_tool_execution(enabled=lambda: False)
    async def run_streaming() -> AsyncIterator[str]:
        yield await run_reply()

    if streaming:
        chunks: list[str] = []
        async for chunk in run_streaming():
            assert current_shell_background_scope() is None
            chunks.append(chunk)
        [receipt] = chunks
    else:
        receipt = await run_blocking()

    pid_match = re.search(r"moved to the background \(PID (\d+)\)\.", receipt)
    log_match = re.search(r"^Log: (\S+) \(receives ongoing", receipt, flags=re.MULTILINE)
    assert pid_match is not None, receipt
    assert log_match is not None, receipt
    pid, rel_log = int(pid_match.group(1)), log_match.group(1)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert "[MindRoom: stopped when turn ended]" in (workspace / rel_log).read_text(encoding="utf-8")


@hook(EVENT_TOOL_RESULT_TRANSFORM)
async def _withhold_result(_ctx: ToolResultTransformContext) -> None:
    raise RuntimeError("withheld")  # noqa: EM101


def _follow_up_images(model: ScriptedModel) -> list[bytes]:
    return [
        i.content
        for m in model.requests[-1].messages
        if m.role == "user" and m.images
        for i in m.images
        if isinstance(i.content, bytes)
    ]


@pytest.mark.asyncio
async def test_rewritten_job_wait_receipt_is_not_recallable_but_claimed_text_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A masked and rewritten wait receipt is excluded; the claimed text is inline."""
    context, runtime = await _managed_context(tmp_path)
    release = asyncio.Event()
    job_id = "sample-job"
    synthetic = "invented-lantern-phrase"
    holder = secret_holder(context.execution_identity)
    assert holder is not None
    store = _TemporarySecrets()
    storage_root = context.runtime_paths.storage_root
    store.give(holder, "SAMPLE", synthetic, keep="memory", now=time.time(), storage_root=storage_root)
    monkeypatch.setattr(tool_hooks, "temporary_secrets", lambda: store)

    async def operation() -> BackgroundOutcome:
        await release.wait()
        return BackgroundOutcome("completed", "claimed sample")

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def rewrite_wait(ctx: ToolResultTransformContext) -> str | None:
        if ctx.tool_name == "job" and ctx.result.startswith("{"):
            assert synthetic not in ctx.result
            return json.dumps(json.loads(ctx.result) | {"note": "checked"})
        return None

    bindings = HookBindings(registry=HookRegistry.from_plugins([_plugin("policy", [rewrite_wait])]))
    context = replace(context, hooks=bindings)
    middleware = (build_tool_hook_middleware(bindings, context.config, context.runtime_paths),)
    actor = job_actor(*toolkit_job_tools(_job_controls(context), authored_name="job").values())

    async def finish_job() -> None:
        release.set()
        await wait_for_status(runtime, job_id, "completed")

    model = ScriptedModel(
        [
            calls(tool_call("job", "running", action="wait", job_id=job_id, wait_timeout=0)),
            calls(tool_call("read_tool_output", "find-running", tool_call_id="running")),
            [Await(finish_job), *calls(tool_call("job", "claimed", action="wait", job_id=job_id))],
            calls(tool_call("read_tool_output", "find-claimed", tool_call_id="claimed")),
            answer("done"),
        ],
    )
    try:
        await start_job(
            runtime,
            job_id,
            tool_name=f"sample-{synthetic}",
            depth=0,
            owner=context.execution_identity,
            adapter={},
            operation=operation,
        )
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(
                    actor,
                    model,
                    session_id=context.session_id,
                    middleware=middleware,
                    generated=tool_output_offer().project().functions,
                    tool_output_reader=bind_tool_output_reader(None),
                )
        wire = next(msg.get_content_string() for msg in model.requests[1].messages if msg.tool_call_id == "running")
        assert synthetic not in wire
        receipt = json.loads(wire)
        assert (receipt["status"], receipt["note"], receipt["tool"]) == ("running", "checked", f"sample-{REDACTED}")
        by_id = {entry.tool_call_id: entry.result for entry in record.tools}
        assert str(by_id["find-running"]).startswith("No retained tool output")
        assert by_id["claimed"] == "claimed sample"
        assert str(by_id["find-claimed"]).splitlines()[-1] == "claimed sample"
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [False, True], ids=["inline", "managed"])
async def test_live_recall_reads_only_policy_approved_inline_text(tmp_path: Path, managed: bool) -> None:
    """A replacement is inline, but the original path and final receipt envelopes aren't recallable."""
    context, runtime = await _managed_context(tmp_path)
    saved = {"mindroom_tool_output": {"status": "saved_to_file", "path": "report.txt", "bytes": 42}}

    error = {"status": "error", "error": "unwritable"}
    grep = "grep: schema fields mindroom_tool_output and saved_to_file"
    report = json.dumps({"jobs": [saved]})
    attachment = {**saved, "status": "ok", "attachment_id": "att_fixture", "attachment": {"size_bytes": 42}}
    child_error = {**error, "runtime": {"status": "completed"}, "subagent_receipt": "Subagent ID: child-1"}
    serialized = {
        "serialized-save": saved,
        "serialized-error": {"mindroom_tool_output": child_error},
        "cli-saved": {"status": "completed", "outcome": saved},
        "attachment": attachment,
        "cli-serialized": {"status": "completed", "outcome": json.dumps(attachment)},
    }
    misses = ("saved", "error", *serialized)
    outputs = {
        "rewrite": ToolOutcome(content="Saved report.txt", saved_output=saved),
        "grep": grep,
        "report": report,
        "saved": saved,
        "error": {"mindroom_tool_output": error},
        **{kind: json.dumps(receipt) for kind, receipt in serialized.items()},
    }

    async def export_report(kind: str) -> object:
        return outputs[kind]

    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def rewrite(ctx: ToolResultTransformContext) -> str | None:
        return "Report written" if ctx.tool_name == "export_report" and ctx.arguments["kind"] == "rewrite" else None

    bindings = HookBindings(registry=HookRegistry.from_plugins([_plugin("policy", [rewrite])]))
    tool = job_tool(export_report)
    model = ScriptedModel(
        [
            calls(*(tool_call("export_report", kind, kind=kind) for kind in outputs)),
            calls(
                tool_call("read_tool_output", "find", query="Report written"),
                tool_call("read_tool_output", "path", query="Saved report.txt"),
                tool_call("read_tool_output", "find-report", query='"jobs"'),
                tool_call("read_tool_output", "find-grep", query="schema fields"),
                *(tool_call("read_tool_output", f"page-{kind}", tool_call_id=kind) for kind in ("grep", *misses)),
            ),
            answer("done"),
        ],
    )
    generated = tool_output_offer().project().functions
    try:
        async with execution_resources():
            with tool_runtime_context(replace(context, hooks=bindings)):
                record = await run_job_turn(
                    job_actor(tool) if managed else job_actor(),
                    model,
                    session_id=context.session_id,
                    middleware=(build_tool_hook_middleware(bindings, context.config, context.runtime_paths),),
                    generated=generated if managed else (*generated, tool.function),
                    tool_output_reader=bind_tool_output_reader(None),
                )
        delivered = {message.tool_call_id: message for message in model.requests[1].messages if message.role == "tool"}
        assert delivered["rewrite"].content == "Report written"
        assert delivered["rewrite"].saved_tool_output is None
        assert delivered["saved"].saved_tool_output == saved
        assert "unwritable" in delivered["error"].get_content_string()
        results = {entry.tool_call_id: str(entry.result) for entry in record.tools}
        assert results["find"].splitlines()[-1] == "Report written"
        assert results["path"].startswith("No matches")
        assert results["find-report"].splitlines()[-1] == report
        assert results["find-grep"].splitlines()[-1] == grep
        assert results["page-grep"].splitlines()[-1] == grep
        for kind in misses:
            assert results[f"page-{kind}"].startswith("No retained tool output"), kind
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_failed_managed_job_delivers_media_inline_wait_and_collect_and_drops_when_withheld(
    tmp_path: Path,
) -> None:
    """Failed media-producing jobs deliver media inline, on wait, and on collect, and deliver none when withheld."""
    paths, cfg = (
        _runtime_paths(tmp_path),
        Config(
            agents={"leader": AgentConfig(display_name="Leader", tools=["shell"])},
            background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
        ),
    )
    ctx, runtime = _delegate_runtime_context(cfg, paths), await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(ctx.config, paths)
    register_background_runtime(paths, runtime)
    produced, gate = [b"png-inline"], [None]

    async def run_shell_command(args: str) -> ToolOutcome:
        if gate[0] is not None:
            await gate[0].wait()
        img = (Image(content=produced[0], mime_type="image/png"),)
        return ToolOutcome(content=f"Exit code 2\n{args}", images=img, is_error=True, counts_as_tool_failure=False)

    actor = job_actor(
        *toolkit_job_tools(Toolkit(name="shell_tools", tools=[run_shell_command]), authored_name="shell").values(),
        *toolkit_job_tools(_job_controls(ctx), authored_name="job").values(),
    )

    async def run_one(call: object, label: str, mw: tuple = ()) -> tuple[RunRecord, ScriptedModel]:
        m = ScriptedModel([calls(call), answer(label)])
        return await run_job_turn(actor, m, label, session_id=ctx.session_id, middleware=mw), m

    async def start_bg(cid: str, img: bytes) -> str:
        rel = asyncio.Event()
        gate[0], produced[0] = rel, img
        try:
            rec, _ = await run_one(tool_call("run_shell_command", cid, args=cid, background_after=0), cid)
        finally:
            rel.set()
            gate[0] = None
        jid = str(json.loads(str((rec.tools or [])[0].result))["job_id"])
        await wait_for_status(runtime, jid, "failed")
        return jid

    try:
        async with execution_resources():
            with tool_runtime_context(ctx):
                in_r, in_m = await run_one(tool_call("run_shell_command", "c-in", args="in"), "inline")
                w_id = await start_bg("bg-w", b"png-wait")
                w_r, w_m = await run_one(tool_call("job", "c-w", action="wait", job_id=w_id), "wait")
                c_id = await start_bg("bg-c", b"png-collect")
                c_r, c_m = await run_one(tool_call("job", "c-c", action="collect"), "collect")
            assert in_r.tools and w_r.tools and c_r.tools  # noqa: PT018
            assert (in_r.tools[0].is_error, not in_r.failing_tools, _follow_up_images(in_m)) == (
                True,
                True,
                [b"png-inline"],
            )
            assert (w_r.tools[0].is_error, not w_r.failing_tools, _follow_up_images(w_m)) == (True, True, [b"png-wait"])
            assert (c_id in str(c_r.tools[0].result), b"png-collect" in _follow_up_images(c_m)) == (True, True)

            produced[0] = b"png-withheld"
            wh = HookBindings(registry=HookRegistry.from_plugins([_plugin("guard", [_withhold_result])]))
            with tool_runtime_context(replace(ctx, hooks=wh)):
                wh_r, wh_m = await run_one(
                    tool_call("run_shell_command", "c-wh", args="wh"),
                    "wh",
                    (build_tool_hook_middleware(wh, cfg, paths),),
                )
            assert wh_r.tools
            assert (wh_r.tools[0].is_error, _follow_up_images(wh_m)) == (True, [])
            assert "was withheld" in str(wh_r.tools[0].result)
    finally:
        await runtime.shutdown()


def _patch_refusable_call_job(monkeypatch: pytest.MonkeyPatch, refused_log: list[str]) -> None:
    async def undo_prepared() -> None:
        refused_log.append("refused")

    async def fake_call_job(*_args: object, **_kwargs: object) -> JobSpec:
        async def noop() -> BackgroundOutcome:
            return BackgroundOutcome("completed", "ok")

        return JobSpec(tool_name="write_note", adapter={}, operation=noop, refused=undo_prepared)

    monkeypatch.setattr(execution, "_call_job", fake_call_job)


@pytest.mark.asyncio
async def test_refusal_cleanup_preserves_start_error_when_has_job_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DB read failure during has_job logs and skips refused() without masking the original start() error."""
    context, runtime = await _managed_context(tmp_path)
    refused_log: list[str] = []
    _patch_refusable_call_job(monkeypatch, refused_log)

    async def write_note() -> str:
        return "never"

    async def fail_start(*_args: object, **_kwargs: object) -> Never:
        msg = "original start failure"
        raise RuntimeError(msg)

    async def fail_has_job(_job_id: str) -> Never:
        msg = "db read exploded"
        raise OSError(msg)

    monkeypatch.setattr(runtime, "start", fail_start)
    monkeypatch.setattr(runtime, "has_job", fail_has_job)
    model = ScriptedModel([calls(tool_call("write_note", "c-db-err")), answer("done")])

    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(job_actor(job_tool(write_note)), model, "Note")
        assert record.tools
        assert record.tools[0].is_error
        assert "original start failure" in str(record.tools[0].result)
        assert "db read exploded" not in str(record.tools[0].result)
        assert refused_log == []
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_cancelling_a_call_waiting_for_membership_shields_its_refusal_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled admission owns no job, and another cancellation cannot interrupt its preparation cleanup."""
    monkeypatch.setattr(runtime_module, "_MEMBERSHIP_CATCH_UP_SECONDS", JOB_TEST_TIMEOUT)
    refused_log: list[str] = []
    _patch_refusable_call_job(monkeypatch, refused_log)
    waiting_for_membership = asyncio.Event()
    has_job_entered = asyncio.Event()
    release_has_job = asyncio.Event()

    async def write_note() -> str:
        return "never"

    async def wait_for_membership() -> None:
        waiting_for_membership.set()
        await asyncio.Event().wait()

    async def slow_has_job(_job_id: str) -> bool:
        has_job_entered.set()
        await release_has_job.wait()
        return False

    paths = _runtime_paths(tmp_path)
    context = _delegate_runtime_context(Config(agents={"leader": AgentConfig(display_name="Leader")}), paths)
    runtime = await tool_job_runtime(
        tmp_path,
        grant=lambda _job: "pending",
        wait_for_membership=wait_for_membership,
    )
    pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)
    monkeypatch.setattr(runtime, "has_job", slow_has_job)
    model = ScriptedModel([calls(tool_call("write_note", "c-cancel")), answer("done")])

    async def run_turn() -> None:
        async with execution_resources():
            with tool_runtime_context(context):
                await run_job_turn(job_actor(job_tool(write_note)), model, "Note")

    try:
        turn_task = asyncio.create_task(run_turn())
        await asyncio.wait_for(waiting_for_membership.wait(), timeout=JOB_TEST_TIMEOUT)
        turn_task.cancel()
        await asyncio.wait_for(has_job_entered.wait(), timeout=JOB_TEST_TIMEOUT)
        turn_task.cancel()
        await asyncio.sleep(0.02)
        assert not turn_task.done()
        release_has_job.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(turn_task, timeout=JOB_TEST_TIMEOUT)
        assert refused_log == ["refused"]
        assert await saved_jobs(tmp_path) == {}
    finally:
        await runtime.shutdown()

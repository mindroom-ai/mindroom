"""Generic job ownership, scoped discovery, admission, and durable consumption."""

from __future__ import annotations

import asyncio
import gc
import json
import re
import sqlite3
from contextlib import asynccontextmanager, closing, nullcontext
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import BackgroundToolJobsConfig
from mindroom.constants import ToolTracePreviewLimits
from mindroom.custom_tools.job import JobTools
from mindroom.delegation.background import _job_acknowledgers, carried_job_cost
from mindroom.delegation.cost import receipts_metadata
from mindroom.event_journal import tool_jobs as event_journal_tool_jobs
from mindroom.event_journal.schema import SQLITE_DIALECT, schema_statements
from mindroom.event_journal.store import ToolJobStore
from mindroom.event_journal.tool_jobs import TERMINAL_STATUSES
from mindroom.llm.events import ReportedCall
from mindroom.llm.runs import RunRecord, RunStatus, ToolExecution
from mindroom.mid_turn import MidTurnGate, MidTurnMode
from mindroom.response_lifecycle import _Conversation
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_jobs import runtime as runtime_module
from mindroom.tool_jobs.consumption import ConsumptionOwner
from mindroom.tool_jobs.control import job_checkpoint, job_stopped_by_shutdown, pending_human_messages_context
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.notices import _job_notice_text
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload, read_result_payload
from mindroom.tool_jobs.runtime import (
    DETACHED_WORKFLOW_ADMISSION,
    BackgroundJob,
    BackgroundOutcome,
    JobAccessError,
    ToolJobRuntime,
    call_job_id,
    describe_job,
    format_job_handle,
    job_summary,
    legacy_call_job_id,
    register_background_runtime,
)
from mindroom.tool_system.events import format_tool_completed_event, serialize_tool_trace_entry
from mindroom.tool_system.progress import report_tool_progress
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workflow_constants import JOB_ACKNOWLEDGED_BY_KEY
from tests.agent_tool_helpers import toolkit_offers
from tests.delegation_helpers import _delegate_runtime_context, _runtime_paths
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    backdate_job,
    cancel_settled,
    intercept_job_saves,
    job_child,
    job_owner,
    lookup,
    pending_outcome,
    pending_outcomes,
    rewrite_saved_job,
    saved_jobs,
    saved_payload,
    start_job,
    tool_job_journal,
    tool_job_runtime,
    wait_for_status,
    write_saved_job,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@pytest.mark.asyncio
async def test_wait_rejects_unrepresentable_timeout_before_lookup(tmp_path: Path) -> None:
    """Both entry points reject budgets that cannot be represented on the event-loop clock."""
    runtime = await tool_job_runtime(tmp_path)
    try:
        with pytest.raises(ValueError, match="finite"):
            await runtime.wait("unknown", owner=job_owner(), depth=0, timeout=10**400)
    finally:
        await runtime.shutdown()


@pytest.mark.parametrize("service", [False, True], ids=["work", "service"])
def test_access_pending_handle_only_promises_reports_for_work(service: bool) -> None:
    """Both jobs support retrieval after access is confirmed, but only work jobs report back automatically."""
    job = BackgroundJob(
        job_id="job-1",
        owner=job_owner(),
        tool_name="run_shell_command",
        depth=0,
        adapter={"service": True} if service else {},
    )
    handle = json.loads(format_job_handle(job, access_pending=True, wait_guidance=True))
    assert handle["access"] == "pending"
    assert 'you can retrieve a saved result with job(action="wait")' in handle["note"]
    assert ("uncollected results are reported here or " in handle["note"]) is not service


def test_saved_tool_trace_does_not_strip_a_tool_authored_wait_note() -> None:
    """A note that quotes the exact generated advice but adds tool detail gets ordinary truncation."""
    job = BackgroundJob("0123456789abcdef", job_owner(), "build", depth=0)
    handle = json.loads(format_job_handle(job, wait_guidance=True))
    handle["note"] += " The build is verifying checksums before it returns."
    result = json.dumps(handle)
    limit = len(result) - 10
    call = ReportedCall("call", job.tool_name, {}, result=result)
    trace = format_tool_completed_event(call, preview_limits=ToolTracePreviewLimits(max_result_chars=limit))

    saved = serialize_tool_trace_entry(trace)
    assert saved["result_preview"] == f"{result[: limit - 1]}…"
    assert saved["truncated"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "wake_reason"),
    [
        ("service", None),
        ("detached", None),
        ("revision-timeout", "timeout"),
        ("revision-progress", "progress"),
        ("headless-timeout", "timeout"),
        ("headless-release", "released"),
    ],
)
async def test_running_wait_handle_without_matrix_guidance(tmp_path: Path, mode: str, wake_reason: str | None) -> None:
    """Services have their own note; turn-bounded jobs and wake reasons do not promise Matrix follow-ups."""
    runtime, owner = await tool_job_runtime(tmp_path), job_owner()

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        return BackgroundOutcome("completed", "done")

    adapter: dict[str, object] = {"service": True} if mode == "service" else {}
    if mode == "detached":
        adapter = {DETACHED_WORKFLOW_ADMISSION: "fingerprint"}
    release = asyncio.Event() if mode.startswith("headless-") else None
    if release is not None and mode == "headless-release":
        release.set()
    try:
        job = await start_job(
            runtime,
            "running",
            tool_name="tool",
            depth=0,
            adapter=adapter,
            owner=owner,
            kind="tool" if mode == "service" else "workflow",
            progress_revision=1 if mode == "revision-progress" else None,
            operation=operation,
        )
        waited = await runtime.wait(
            job.job_id,
            owner=owner,
            depth=0,
            timeout=0,
            after_revision=0 if mode.startswith("revision-") else None,
            release=release,
        )
        handle = json.loads(waited.handle())
        assert handle["status"] == "running"
        assert handle.get("wake_reason") == wake_reason
        if mode == "service":
            assert "Running service" in handle["note"]
            assert "will not automatically report back" in handle["note"]
        else:
            assert "note" not in handle
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["pending", "denied"])
async def test_a_wait_whose_access_is_still_resolving_is_released_not_refused(
    tmp_path: Path,
    access: Literal["pending", "denied"],
) -> None:
    """While a grant only resolves, the job stays held, so its wait returns its handle; a proven denial refuses it."""
    grant = {"access": "allowed"}
    runtime = await tool_job_runtime(
        tmp_path,
        grant=lambda _job: grant["access"],
    )
    owner = job_owner()
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome("completed", "paid")

    try:
        _, claim = await runtime.start("job-1", tool_name="pay", depth=0, adapter={}, owner=owner, operation=operation)
        waiting = asyncio.create_task(runtime.wait("job-1", owner=owner, depth=0, claim=claim))
        await asyncio.sleep(0)
        grant["access"] = access
        finish.set()
        await wait_for_status(runtime, "job-1", "completed")
        if access == "denied":
            with pytest.raises(JobAccessError):
                await waiting
            return
        waited = await waiting
        assert waited.claim is None
        assert waited.job.status == "completed"
        assert not waited.job.consumed
        assert waited.access_pending is True
        assert (waited.job.result, waited.job.summary_truncated, waited.job.progress) == (None, False, None)
        # Once the grant resolves, the outcome is still there to retrieve.
        grant["access"] = "allowed"
        retrieved = await runtime.wait("job-1", owner=owner, depth=0)
        assert retrieved.claim is not None
        assert not retrieved.access_pending
        assert retrieved.job.result == "paid"
        await runtime.release_wait("job-1", retrieved.claim)
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_final_pending_admission_refusal_warns_without_arguments(tmp_path: Path) -> None:
    """An unresolved grant without a wait path refuses the start and logs only the tool identity and decision."""
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: "pending")
    operation = AsyncMock(return_value=BackgroundOutcome("completed", "paid"))
    owner = job_owner()
    try:
        with capture_logs() as logs, pytest.raises(JobAccessError, match="not available"):
            await runtime.start(
                "job-1",
                tool_name="pay",
                toolkit_name="billing",
                depth=0,
                adapter={"arguments": {"note": "synthetic payload"}},
                owner=owner,
                operation=operation,
            )
        assert [entry for entry in logs if entry.get("event") == "Refused tool-job admission"] == [
            {
                "event": "Refused tool-job admission",
                "log_level": "warning",
                "agent_name": owner.agent_name,
                "tool_name": "pay",
                "toolkit_name": "billing",
                "grant": "pending",
            },
        ]
        operation.assert_not_awaited()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_reattach_with_pending_access_withholds_the_saved_result(tmp_path: Path) -> None:
    """Reattaching neither waits for membership nor reads the saved output while its grant is unresolved."""
    grant: runtime_module.JobGrant = "allowed"
    wait = AsyncMock(side_effect=AssertionError("Reattaching must not wait for membership"))
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: grant, wait_for_membership=wait)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "paid " * 200)

    options = {"tool_name": "pay", "depth": 0, "adapter": {}, "owner": job_owner(), "operation": operation}
    try:
        await start_job(runtime, "job-1", **options)
        await wait_for_status(runtime, "job-1", "completed")
        grant = "pending"

        with capture_logs() as logs:
            job, claim = await runtime.start("job-1", reattach=True, **options)
        assert (job.status, claim, job.result, job.summary_truncated) == ("completed", None, None, False)
        assert not any(entry.get("event") == "Refused tool-job admission" for entry in logs)
        wait.assert_not_awaited()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["reattach", "shutdown"])
async def test_pending_start_does_not_reserve_the_runtime_or_own_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Other starts can proceed while a fresh call waits, and a late grant cannot start a second or stopped job."""
    monkeypatch.setattr(runtime_module, "_MEMBERSHIP_CATCH_UP_SECONDS", JOB_TEST_TIMEOUT)
    waiting, publication = asyncio.Event(), asyncio.Event()
    grant: runtime_module.JobGrant = "pending"

    async def wait_for_membership() -> None:
        waiting.set()
        await publication.wait()

    runtime = await tool_job_runtime(
        tmp_path,
        grant=lambda job: "allowed" if job.job_id == "other" else grant,
        wait_for_membership=wait_for_membership,
    )
    operation = AsyncMock(return_value=BackgroundOutcome("completed", "paid"))
    options = {"tool_name": "pay", "depth": 0, "adapter": {}, "owner": job_owner(), "operation": operation}
    attempt = asyncio.create_task(start_job(runtime, "job-1", reattach=True, **options))
    try:
        await asyncio.wait_for(waiting.wait(), JOB_TEST_TIMEOUT)
        await start_job(runtime, "other", **(options | {"operation": _completed}))
        operation.assert_not_awaited()
        grant = "allowed"
        if change == "reattach":
            # A direct start can win the ID while the first call is still waiting for publication.
            await start_job(runtime, "job-1", **options)
            await wait_for_status(runtime, "job-1", "completed")
            publication.set()
            assert (await attempt).result == "paid"
            operation.assert_awaited_once()
        else:
            runtime.begin_shutdown()
            publication.set()
            with pytest.raises(JobAccessError, match="shutting down"):
                await attempt
            assert set(await saved_jobs(tmp_path)) == {"other"}
            operation.assert_not_awaited()
    finally:
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("reattach", [False, True])
@pytest.mark.parametrize("kind", ["tool", "delegation"])
async def test_start_rechecks_membership_that_resolved_during_cold_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reattach: bool,
    kind: str,
) -> None:
    """A cold lookup can unblock a reply call but cannot turn a refused workflow start into an admission."""
    grant: runtime_module.JobGrant = "pending"
    load_by_id = ToolJobStore.load_by_id

    async def resolve_during_lookup(store: ToolJobStore, job_id: str, *, cold_only: bool = False) -> object:
        nonlocal grant
        saved = await load_by_id(store, job_id, cold_only=cold_only)
        grant = "allowed"
        return saved

    monkeypatch.setattr(ToolJobStore, "load_by_id", resolve_during_lookup)
    wait = AsyncMock(side_effect=AssertionError("Membership already resolved during the journal read"))
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: grant, wait_for_membership=wait)
    workflow_node = kind == "delegation"
    adapter = {"child": asdict(replace(job_child(), workflow_run_id="wf-run-1"))} if workflow_node else {}
    refusal = pytest.raises(JobAccessError, match="not available") if workflow_node else nullcontext()
    try:
        with refusal:
            await start_job(
                runtime,
                "job-1",
                tool_name="pay",
                depth=0,
                kind=kind,
                adapter=adapter,
                owner=job_owner(),
                operation=_completed,
                reattach=reattach,
            )
        if workflow_node:
            assert grant == ("allowed" if reattach else "pending")
            assert runtime.retained_jobs() == ()
        else:
            await wait_for_status(runtime, "job-1", "completed")
        wait.assert_not_awaited()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_wait_that_starts_while_access_resolves_gives_back_its_claim(tmp_path: Path) -> None:
    """A wait that cannot read its job yet returns the handle and releases the claim it was handed, so the outcome stays retrievable."""
    grant = {"access": "allowed"}
    runtime = await tool_job_runtime(
        tmp_path,
        grant=lambda _job: grant["access"],
    )
    owner = job_owner()
    working, finish = asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        report_tool_progress("processing payment")
        # The runtime schedules the progress update on this loop, before this event wakes the test.
        asyncio.get_running_loop().call_soon(working.set)
        await finish.wait()
        return BackgroundOutcome("completed", "paid")

    try:
        _, claim = await runtime.start("job-1", tool_name="pay", depth=0, adapter={}, owner=owner, operation=operation)
        await asyncio.wait_for(working.wait(), JOB_TEST_TIMEOUT)
        other = await runtime.wait("job-1", owner=owner, depth=0, timeout=0)
        assert other.claim is None
        assert not other.access_pending
        assert other.job.progress == "processing payment"
        assert "note" not in json.loads(other.handle())

        grant["access"] = "pending"
        waited = await runtime.wait("job-1", owner=owner, depth=0, claim=claim)
        assert waited.claim is None
        assert waited.access_pending is True
        assert (waited.job.result, waited.job.summary_truncated, waited.job.progress) == (None, False, None)
        finish.set()
        await wait_for_status(runtime, "job-1", "completed")
        grant["access"] = "allowed"
        retrieved = await runtime.wait("job-1", owner=owner, depth=0, timeout=0)
        assert retrieved.claim is not None
        assert retrieved.job.result == "paid"
        await runtime.release_wait("job-1", retrieved.claim)
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_final_shutdown_waits_for_receipt_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A replacement owner must never recover before the old owner's last receipt lands."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved answer")

    await start_job(runtime, "receipt", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
    waited = await runtime.wait("receipt", owner=job_owner(), depth=0)
    await runtime.quiesce()
    writing, closing, release_writer = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def blocked_save(_job: dict[str, object], _payload: object) -> None:
        writing.set()
        await release_writer.wait()

    async def close() -> None:
        closing.set()
        await runtime.shutdown()

    intercept_job_saves(monkeypatch, before=blocked_save)
    acknowledging = asyncio.create_task(runtime.acknowledge_wait("receipt", waited.claim))
    await asyncio.wait_for(writing.wait(), 30)
    shutdown = asyncio.create_task(close())
    try:
        await closing.wait()
        await asyncio.sleep(0)
        assert not shutdown.done()
    finally:
        release_writer.set()
        await asyncio.gather(acknowledging, shutdown)
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert pending_outcomes(restored) == []
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_quiescence_fences_control_but_retains_receipts_and_storage(tmp_path: Path) -> None:
    """No new execution or cleanup races a shutdown drain; finalizers may still acknowledge."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "done")

    try:
        job = await start_job(
            runtime,
            "quiesced",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait(job.job_id, owner=job_owner(), depth=0)
        await runtime.quiesce()
        with pytest.raises(runtime_module.JobAccessError, match="shutting down"):
            await start_job(
                runtime,
                "new",
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=operation,
            )
        with pytest.raises(runtime_module.JobAccessError, match="shutting down"):
            await cancel_settled(runtime, "quiesced", owner=job_owner(), depth=0)
        await runtime.acknowledge_wait(job.job_id, waited.claim)
        assert (await lookup(runtime, job.job_id, owner=job_owner(), depth=0)).consumed
    finally:
        await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert pending_outcomes(restored) == []
        assert (await lookup(restored, job.job_id, owner=job_owner(), depth=0)).status == "completed"
    finally:
        await restored.shutdown()


@asynccontextmanager
async def _pause_cancel_write(
    runtime: ToolJobRuntime,
    job_id: str,
    writing: asyncio.Event,
    release_write: asyncio.Event,
    *,
    fails: bool,
) -> AsyncIterator[None]:
    cancelling = asyncio.create_task(runtime.request_cancel(job_id))
    try:
        await asyncio.wait_for(writing.wait(), JOB_TEST_TIMEOUT)
        yield
    finally:
        release_write.set()
        with pytest.raises(OSError, match="cancel request save failed") if fails else nullcontext():
            await cancelling


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_write", ["none", "succeeds", "fails"])
async def test_quiescence_joins_job_cancellation_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel_write: Literal["none", "succeeds", "fails"],
) -> None:
    """Shutdown joins cleanup once, letting a pending cancel write decide why it begins."""
    runtime = await tool_job_runtime(tmp_path)
    started: asyncio.Future[asyncio.Task[None]] = asyncio.get_running_loop().create_future()
    cleanup_started: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
    release_cleanup, cleaned_up = asyncio.Event(), asyncio.Event()
    writing, release_write = asyncio.Event(), asyncio.Event()

    async def blocked_save(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancel_requested":
            writing.set()
            await release_write.wait()
            if cancel_write == "fails":
                msg = "cancel request save failed"
                raise OSError(msg)

    async def operation() -> BackgroundOutcome:
        task = asyncio.current_task()
        assert task is not None
        started.set_result(task)
        try:
            return await asyncio.Future()
        finally:
            cleanup_started.set_result(job_stopped_by_shutdown())
            await release_cleanup.wait()
            cleaned_up.set()

    intercept_job_saves(monkeypatch, before=blocked_save)
    try:
        job = await start_job(
            runtime,
            "cleanup",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        execution = await asyncio.wait_for(started, JOB_TEST_TIMEOUT)
        if cancel_write == "none":
            runtime.begin_shutdown()
        else:
            async with _pause_cancel_write(runtime, job.job_id, writing, release_write, fails=cancel_write == "fails"):
                runtime.begin_shutdown()
                assert execution.cancelling() == 0

        runtime.changed.clear()
        quiesce = asyncio.create_task(runtime.quiesce())
        try:
            await asyncio.wait_for(runtime.changed.wait(), JOB_TEST_TIMEOUT)
            assert await asyncio.wait_for(asyncio.shield(cleanup_started), JOB_TEST_TIMEOUT) is (
                cancel_write != "succeeds"
            )
            # Quiesce signalled the fence; let its scheduled shutdown task reach the join.
            await asyncio.sleep(0)
            assert not quiesce.done()
        finally:
            release_cleanup.set()
            await quiesce

        assert (execution.cancelling(), cleaned_up.is_set()) == (1, True)
        assert (await saved_jobs(tmp_path))[job.job_id].status == (
            "cancelled" if cancel_write == "succeeds" else "interrupted"
        )
    finally:
        release_cleanup.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [True, False], ids=["shutdown", "cancel"])
async def test_job_cancellation_survives_expiring_timeout(tmp_path: Path, shutdown: bool) -> None:
    """A timeout's cancellation must not stand in for the runtime's own request."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    timeout_cleanup: asyncio.Future[asyncio.Task[None]] = asyncio.get_running_loop().create_future()
    release_timeout, release_if_swallowed = asyncio.Event(), asyncio.Event()
    stop_reasons: list[bool] = []

    async def operation() -> BackgroundOutcome:
        try:
            async with asyncio.timeout(0):
                try:
                    await asyncio.Future()
                finally:
                    task = asyncio.current_task()
                    assert task is not None
                    timeout_cleanup.set_result(task)
                    await release_timeout.wait()
        except TimeoutError:
            await release_if_swallowed.wait()
            raise
        finally:
            await asyncio.sleep(0)  # A second runtime cancel could interrupt this cleanup checkpoint.
            stop_reasons.append(job_stopped_by_shutdown())

    try:
        job = await start_job(
            runtime,
            "cleanup",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=owner,
            operation=operation,
        )
        execution = await asyncio.wait_for(timeout_cleanup, JOB_TEST_TIMEOUT)
        assert execution.cancelling() == 1  # The timeout has fired, but has not yet uncancelled the task.
        if shutdown:
            runtime.begin_shutdown()
            settling = asyncio.create_task(runtime.quiesce())
        else:
            await runtime.request_cancel(job.job_id)
            settling = asyncio.create_task(runtime.cancel(job.job_id, owner=owner, depth=0, drain=True))
        release_timeout.set()
        try:
            done, _ = await asyncio.wait({settling}, timeout=JOB_TEST_TIMEOUT)
            assert settling in done, "Job did not settle after cancellation"
        finally:
            release_if_swallowed.set()
            await settling

        assert execution.cancelling() == 1
        assert stop_reasons == [shutdown]
        assert (await saved_jobs(tmp_path))[job.job_id].status == ("interrupted" if shutdown else "cancelled")
    finally:
        release_timeout.set()
        release_if_swallowed.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_shutdown_fences_an_admission_publishing_its_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An accepted job whose admission resumes during shutdown is interrupted without running its operation."""
    runtime = await tool_job_runtime(tmp_path)
    publishing, finish_save = asyncio.Event(), asyncio.Event()
    ran = False

    async def blocked_save(_job: dict[str, object], _payload: object) -> None:
        publishing.set()
        await finish_save.wait()

    async def operation() -> BackgroundOutcome:
        nonlocal ran
        ran = True
        return BackgroundOutcome("completed", "done")

    intercept_job_saves(monkeypatch, after=blocked_save)
    admission = asyncio.create_task(
        start_job(runtime, "racing", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation),
    )
    try:
        await asyncio.wait_for(publishing.wait(), JOB_TEST_TIMEOUT)
        runtime.begin_shutdown()
        finish_save.set()
        job = await admission
        assert not ran
        await runtime.quiesce()
        assert (await lookup(runtime, job.job_id, owner=job_owner(), depth=0)).status == "interrupted"
    finally:
        finish_save.set()
        await asyncio.gather(admission, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_saved_outcome_keeps_its_payload_only_in_the_journal(tmp_path: Path) -> None:
    """Job metadata stays in memory, while the payload lives in the journal beside it and is read on demand."""
    runtime = await tool_job_runtime(tmp_path)
    value = "summary " * 100 + "payload tail"
    payload = encode_result_payload(ToolResultPayload(value))

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", value, result_payload=payload)

    try:
        await start_job(runtime, "disk", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
        waited = await runtime.wait("disk", owner=job_owner(), depth=0)
        assert await saved_payload(tmp_path, "disk") == payload
        assert (await saved_jobs(tmp_path))["disk"].result is not None
        assert "payload tail" not in (await saved_jobs(tmp_path))["disk"].result
        assert "payload tail" not in repr(runtime._entries["disk"])
        assert (await read_result_payload(runtime, waited.job)).value == value
        await runtime.acknowledge_wait("disk", waited.claim)
        assert "payload tail" not in repr(runtime._entries["disk"])
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["acknowledge", "cancel"])
async def test_settled_payload_is_written_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    """Acknowledgement, Stop, cancelling settled work, and restart recovery rewrite only job metadata."""
    runtime = await tool_job_runtime(tmp_path)
    payload = encode_result_payload(ToolResultPayload("saved"))
    payload_saves: list[object] = []

    def count_payload(_job: dict[str, object], saved: object) -> None:
        if saved is not None:
            payload_saves.append(saved)

    intercept_job_saves(monkeypatch, before=count_payload)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved", result_payload=payload)

    try:
        await start_job(runtime, "once", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
        waited = await runtime.wait("once", owner=job_owner(), depth=0)
        if action == "acknowledge":
            await runtime.acknowledge_wait("once", waited.claim)
        else:
            await runtime.release_wait("once", waited.claim)
            await cancel_settled(runtime, "once", owner=job_owner(), depth=0)
    finally:
        await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        job = await lookup(restored, "once", owner=job_owner(), depth=0)
        assert job.consumed is (action == "acknowledge")
        assert (await read_result_payload(restored, job)).value == "saved"
    finally:
        await restored.shutdown()
    assert payload_saves == [payload]


@pytest.mark.asyncio
async def test_crash_before_the_outcome_save_recovers_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outcome and its payload save together, so a crash before that save leaves the job running for recovery."""
    runtime = await tool_job_runtime(tmp_path)
    executions = 0

    def die_before_outcome(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "completed":
            msg = "process died"
            raise OSError(msg)

    async def operation() -> BackgroundOutcome:
        nonlocal executions
        executions += 1
        return BackgroundOutcome("completed", "lost", result_payload=encode_result_payload(ToolResultPayload("lost")))

    with monkeypatch.context() as patch:
        intercept_job_saves(patch, before=die_before_outcome)
        await start_job(runtime, "crash", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
        await wait_for_status(runtime, "crash", "completed")
    assert (await saved_jobs(tmp_path))["crash"].status == "running"
    assert await saved_payload(tmp_path, "crash") is None
    # The process dies without an orderly shutdown; the next one takes the jobs over.
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        recovered = await lookup(restored, "crash", owner=job_owner(), depth=0)
        assert recovered.status == "interrupted"
        assert await saved_payload(tmp_path, "crash") is None
        assert executions == 1
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [False, True])
async def test_restart_reattaches_a_saved_result_without_rewrites_or_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    acknowledged: bool,
) -> None:
    """Recovery rewrites no saved job, and reattaching the same call returns its result instead of running it."""
    runtime = await tool_job_runtime(tmp_path)
    value = "large result" * 10_000
    payload = encode_result_payload(ToolResultPayload(value))
    calls = 0

    async def operation() -> BackgroundOutcome:
        nonlocal calls
        calls += 1
        return BackgroundOutcome("completed", value, result_payload=payload)

    await start_job(runtime, "consumed", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
    waited = await runtime.wait("consumed", owner=job_owner(), depth=0)
    if acknowledged:
        await runtime.acknowledge_wait("consumed", waited.claim)
    else:
        await runtime.release_wait("consumed", waited.claim)
    await runtime.shutdown()
    saved = await saved_jobs(tmp_path)
    rewrites: list[object] = []
    intercept_job_saves(monkeypatch, before=lambda job, _payload: rewrites.append(job))
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert rewrites == []
        assert await saved_jobs(tmp_path) == saved
        assert bool(pending_outcomes(restored)) is not acknowledged
        _, claim = await restored.start(
            "consumed",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
            reattach=True,
        )
        reread = await restored.wait("consumed", owner=job_owner(), depth=0, claim=claim)
        assert reread.claim == claim
        assert (reread.job.result, reread.job.summary_truncated) == (
            value[: runtime_module._JOB_SUMMARY_MAX_CHARS],
            True,
        )
        assert (await read_result_payload(restored, reread.job)).value == value
        assert calls == 1
        await restored.acknowledge_wait("consumed", reread.claim)
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_shutdown_drains_a_terminal_cancellation_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shutdown must wait until an accepted terminal retry has finished writing."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    def fail_terminal(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancelled":
            message = "terminal save failed"
            raise OSError(message)

    await start_job(runtime, "retry", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
    with monkeypatch.context() as patch:
        intercept_job_saves(patch, before=fail_terminal)
        with pytest.raises(OSError, match="terminal save failed"):
            await cancel_settled(runtime, "retry", owner=job_owner(), depth=0)

    retry_started, release_retry = asyncio.Event(), asyncio.Event()
    original_publish = runtime._publish

    async def publish(
        entry: runtime_module._Entry,
        job: runtime_module.BackgroundJob,
        payload: runtime_module.EncodedResultPayload | None = None,
    ) -> None:
        if not retry_started.is_set():
            retry_started.set()
            await release_retry.wait()
        await original_publish(entry, job, payload)

    monkeypatch.setattr(runtime, "_publish", publish)
    retrying = asyncio.create_task(cancel_settled(runtime, "retry", owner=job_owner(), depth=0))
    await retry_started.wait()
    stopping = asyncio.create_task(runtime.shutdown())
    try:
        done, _pending = await asyncio.wait({stopping}, timeout=0.2)
        assert not done, "shutdown finished while a terminal cancellation retry was still running"
    finally:
        release_retry.set()
        await asyncio.gather(retrying, stopping)
    saved = (await saved_jobs(tmp_path))["retry"]
    assert saved.status == "cancelled"


@pytest.mark.asyncio
async def test_failed_cancellation_save_wakes_an_existing_waiter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal outcome must wake its claim owner even when the durable write fails."""
    runtime = await tool_job_runtime(tmp_path)
    cleaning, release = asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(_job: runtime_module.BackgroundJob) -> None:
        cleaning.set()
        await release.wait()

    def fail_terminal(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancelled":
            message = "terminal save failed"
            raise OSError(message)

    await start_job(
        runtime,
        "wake",
        tool_name="tool",
        depth=0,
        adapter={},
        owner=job_owner(),
        operation=operation,
        cancel=cleanup,
    )
    waiter = asyncio.create_task(runtime.wait("wake", owner=job_owner(), depth=0))
    try:
        with monkeypatch.context() as patch:
            intercept_job_saves(patch, before=fail_terminal)
            cancelling = asyncio.create_task(cancel_settled(runtime, "wake", owner=job_owner(), depth=0))
            await cleaning.wait()
            await asyncio.sleep(0)
            assert not waiter.done()
            release.set()
            with pytest.raises(OSError, match="terminal save failed"):
                await cancelling
            done, _pending = await asyncio.wait({waiter}, timeout=0.2)
            assert waiter in done, "terminal write failure left the existing waiter asleep"
            waited = waiter.result()
            assert waited.job.status == "cancelled"
        await runtime.acknowledge_wait("wake", waited.claim)
        saved = (await saved_jobs(tmp_path))["wake"]
        assert saved.consumed
        assert saved.status == "cancelled"
    finally:
        release.set()
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_consumption_repairs_failed_cancellation_save_before_reread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acknowledgement can repair a terminal save without leaving a stale cancellation retry."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    def fail_terminal(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancelled":
            message = "terminal save failed"
            raise OSError(message)

    try:
        await start_job(
            runtime,
            "cancel-retry",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        with monkeypatch.context() as patch:
            intercept_job_saves(patch, before=fail_terminal)
            with pytest.raises(OSError, match="terminal save failed"):
                await cancel_settled(runtime, "cancel-retry", owner=job_owner(), depth=0)
        waited = await runtime.wait("cancel-retry", owner=job_owner(), depth=0)
        await runtime.acknowledge_wait("cancel-retry", waited.claim)
        result = await cancel_settled(runtime, "cancel-retry", owner=job_owner(), depth=0)
        assert result.status == "cancelled"
        assert result.consumed
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_finalize_acknowledges_only_claims_whose_call_the_parent_run_saved(tmp_path: Path) -> None:
    """A claim is consumed once the parent run's stored row holds its finished call; one the run never saved is released."""
    runtime = await tool_job_runtime(tmp_path)
    store = create_agent_state_storage("parent", tmp_path)
    parent = RunRecord(
        run_id="parent-run",
        session_id="parent-session",
        agent_id="parent",
        status=RunStatus.completed,
        tools=[ToolExecution(tool_call_id="saved-call", tool_name="tool", result="done")],
    )
    store.save_run(
        ConversationSession(session_id="parent-session", kind="agent", owner_id="parent"),
        parent,
        record_usage=False,
    )
    owner = ConsumptionOwner(storage_factory=lambda: store)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    try:
        for job_id, call_id in (("saved", "saved-call"), ("unsaved", "other-call")):
            await start_job(
                runtime,
                job_id,
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=operation,
            )
            waited = await runtime.wait(job_id, owner=job_owner(), depth=0)
            owner.register(
                runtime,
                waited.job,
                waited.claim,
                run_id="parent-run",
                team=False,
                call_id=call_id,
                returned_inline=False,
            )

        await owner.finalize()

        saved = await lookup(runtime, "saved", owner=job_owner(), depth=0)
        unsaved = await lookup(runtime, "unsaved", owner=job_owner(), depth=0)
        assert (saved.consumed, unsaved.consumed) == (True, False)
        # A tool's job keeps the adapter it was admitted with, which a call that reattaches to it must match.
        assert saved.adapter == {}
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_subagent_job_keeps_the_run_that_first_acknowledged_its_outcome(tmp_path: Path) -> None:
    """The run whose saved result first acknowledged a subagent job stays its acknowledger, over a restart and a reread.

    A tool's job keeps the adapter it was admitted with, which a call that reattaches to it must match.
    """
    runtime = await tool_job_runtime(tmp_path)
    child = {"child": asdict(job_child())}

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    for job_id, kind, adapter in (("subagent", "delegation", child), ("tool", "tool", {"own": 1})):
        await start_job(
            runtime,
            job_id,
            tool_name="worker",
            depth=0,
            kind=kind,
            adapter=adapter,
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait(job_id, owner=job_owner(), depth=0)
        assert not any(_job_acknowledgers([waited.job]).values())
        acknowledged = {JOB_ACKNOWLEDGED_BY_KEY: "first-run"} if kind == "delegation" else None
        await runtime.acknowledge_wait(job_id, waited.claim, adapter=acknowledged)
    await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        reread = await restored.wait("subagent", owner=job_owner(), depth=0)
        await restored.acknowledge_wait("subagent", reread.claim, adapter={JOB_ACKNOWLEDGED_BY_KEY: "a-later-reader"})
        jobs = {job.job_id: job for job in restored.retained_jobs()}
        assert jobs["subagent"].consumed
        assert _job_acknowledgers(jobs.values()) == {child["child"]["delegation_id"]: "first-run"}
        assert jobs["subagent"].adapter["child"] == child["child"]
        assert "tool" not in jobs
        tool_job = await lookup(restored, "tool", owner=job_owner(), depth=0)
        assert (tool_job.consumed, tool_job.adapter) == (True, {"own": 1})
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_an_instance_that_runs_no_jobs_reads_the_saved_ones_that_parse_and_owns_none(tmp_path: Path) -> None:
    """Reading the saved jobs takes none of them over, and a snapshot that does not parse costs the others nothing."""
    runtime = await tool_job_runtime(tmp_path)
    journal = tool_job_journal(tmp_path)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    try:
        await start_job(
            runtime,
            "kept",
            tool_name="worker",
            depth=0,
            kind="delegation",
            adapter={"child": asdict(job_child())},
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait("kept", owner=job_owner(), depth=0)
        await runtime._store.accept("unparsable", "{}")
        assert [(job.job_id, job.consumed) for job in await runtime_module.saved_jobs(journal)] == [("kept", False)]
        # The runtime still owns the jobs, so its acknowledgement lands, and the next read finds it.
        await runtime.acknowledge_wait("kept", waited.claim, adapter={JOB_ACKNOWLEDGED_BY_KEY: "first-run"})
        assert list(_job_acknowledgers(await runtime_module.saved_jobs(journal)).values()) == ["first-run"]
    finally:
        await journal.close()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_expiry_rechecks_a_read_completed_during_source_lookup(tmp_path: Path) -> None:
    """A concurrent reader renews retention before a previously eligible candidate is deleted."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    async def source_finished(job: runtime_module.BackgroundJob) -> bool:
        waited = await runtime.wait(job.job_id, owner=job_owner(), depth=0)
        await runtime.acknowledge_wait(job.job_id, waited.claim)
        return True

    try:
        await start_job(
            runtime,
            "reread",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait("reread", owner=job_owner(), depth=0)
        await runtime.acknowledge_wait("reread", waited.claim)
        now = datetime.now(UTC)
        backdate_job(runtime, "reread", now - timedelta(days=30, seconds=1))
        await runtime.expire_ended(now=now, source_finished=source_finished)
        assert (await lookup(runtime, "reread", owner=job_owner(), depth=0)).result == "saved"
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_result_expiry_deletes_only_old_ended_jobs_with_finished_sources(tmp_path: Path) -> None:
    """Expiry deletes an old ended job's files and entry, read or not; approval-owned, recent, and claimed work stays."""
    runtime = await tool_job_runtime(tmp_path)
    payload = encode_result_payload(ToolResultPayload("saved"))

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved", result_payload=payload)

    async def source_finished(job: runtime_module.BackgroundJob) -> bool:
        return job.job_id != "approval"

    now = datetime.now(UTC)
    kept = ("approval", "recent", "claimed")
    expired = ("expire", "unread")
    claimed = None
    try:
        for name in (*expired, *kept):
            await start_job(
                runtime,
                name,
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=completed,
            )
            waited = await runtime.wait(name, owner=job_owner(), depth=0)
            if name != "unread":
                await runtime.acknowledge_wait(name, waited.claim)
            else:
                await runtime.release_wait(name, waited.claim)
            if name != "recent":
                backdate_job(runtime, name, now - timedelta(days=30, seconds=1))
        claimed = await runtime.wait("claimed", owner=job_owner(), depth=0)
        await runtime.expire_ended(now=now, source_finished=source_finished)
        for name in expired:
            assert name not in runtime._entries
            assert name not in await saved_jobs(tmp_path)
            assert await saved_payload(tmp_path, name) is None
            with pytest.raises(runtime_module.JobAccessError, match="not available"):
                await lookup(runtime, name, owner=job_owner(), depth=0)
        for name in kept:
            assert await runtime.read_payload(await lookup(runtime, name, owner=job_owner(), depth=0)) == payload
        assert pending_outcomes(runtime) == []
    finally:
        if claimed is not None:
            await runtime.release_wait("claimed", claimed.claim)
        await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert restored._entries == {}
        assert set(await saved_jobs(tmp_path)) == set(kept)
        assert {job.job_id for job in await restored.list_jobs(owner=job_owner(), depth=0)} == set(kept)
        assert [await saved_payload(tmp_path, name) for name in kept] == [payload] * len(kept)
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_a_result_its_own_call_returned_inline_expires_after_a_day(tmp_path: Path) -> None:
    """A result the call that started its job returned inline is kept a day; one read later or never read, 30 days.

    Jobs saved before a restart expire by the same rule.
    """
    payload = encode_result_payload(ToolResultPayload("saved"))

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved", result_payload=payload)

    async def source_finished(_job: runtime_module.BackgroundJob) -> bool:
        return True

    runtime = await tool_job_runtime(tmp_path)
    try:
        for name in ("inline", "recent inline", "read", "unread"):
            await start_job(
                runtime,
                name,
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=completed,
            )
            waited = await runtime.wait(name, owner=job_owner(), depth=0)
            if name == "unread":
                await runtime.release_wait(name, waited.claim)
            else:
                await runtime.acknowledge_wait(name, waited.claim, returned_inline=name != "read")
    finally:
        await runtime.shutdown()
    now = datetime.now(UTC)
    for name in ("inline", "read", "unread"):
        await rewrite_saved_job(tmp_path, name, updated_at=(now - timedelta(days=2)).isoformat())
    await rewrite_saved_job(tmp_path, "recent inline", updated_at=(now - timedelta(hours=23)).isoformat())
    restored = await tool_job_runtime(tmp_path)
    kept = {"recent inline", "read", "unread"}
    try:
        await restored.recover()
        assert set(restored._entries) == {"unread"}
        assert [job.job_id for job in await restored.expire_ended(now=now, source_finished=source_finished)] == [
            "inline",
        ]
        assert set(restored._entries) == {"unread"}
        assert set(await saved_jobs(tmp_path)) == kept
        assert await saved_payload(tmp_path, "inline") is None
        for name in kept:
            assert await restored.read_payload(await lookup(restored, name, owner=job_owner(), depth=0)) == payload
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_conversation_lookup_follows_admission_recovery_and_expiry(tmp_path: Path) -> None:
    """The ended-jobs lookup finds exactly one conversation's unconsumed jobs in order, and forgets expired ones."""
    owner = job_owner()
    jobs = {
        "a": (owner, "$turn"),
        "b": (owner, "$turn"),
        "c": (owner, "$later-turn"),
        "d": (replace(owner, requester_id="@bob:test"), "$turn"),
        "unsourced": (owner, None),
    }
    source = {"transport_agent_name": "parent", "room_id": "!room:test", "thread_id": "$root"}

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    async def lookups(runtime: ToolJobRuntime) -> list[str]:
        ended = await runtime.ended_jobs(
            ConversationKey(
                recipient=source["transport_agent_name"],
                room_id=source["room_id"],
                thread_id=source["thread_id"],
                requester_id="@alice:test",
                silent=False,
            ),
        )
        return [job.job_id for job in ended]

    runtime = await tool_job_runtime(tmp_path)
    try:
        for job_id, (source_owner, source_event_id) in jobs.items():
            await start_job(
                runtime,
                job_id,
                tool_name="tool",
                depth=0,
                source_event_id=source_event_id,
                adapter={},
                owner=source_owner,
                operation=completed,
            )
            waited = await runtime.wait(job_id, owner=source_owner, depth=0)
            await runtime.release_wait(job_id, waited.claim)
        assert await lookups(runtime) == ["a", "b", "c", "unsourced"]
        waited = await runtime.wait("a", owner=owner, depth=0)
        await runtime.acknowledge_wait("a", waited.claim)
        backdate_job(runtime, "a", datetime.now(UTC) - timedelta(days=31))
        # The conversation lookup skips consumed jobs, so only the index itself shows that expiry removed one.
        conversation = ("parent", "!room:test", "$root", "@alice:test")
        assert [entry.job.job_id for entry in runtime._by_conversation.get(conversation, {}).values()] == [
            "a",
            "b",
            "c",
            "unsourced",
        ]

        async def source_finished(_job: runtime_module.BackgroundJob) -> bool:
            return True

        await runtime.expire_ended(now=datetime.now(UTC), source_finished=source_finished)
        assert await lookups(runtime) == ["b", "c", "unsourced"]
        assert [entry.job.job_id for entry in runtime._by_conversation.get(conversation, {}).values()] == [
            "b",
            "c",
            "unsourced",
        ]
    finally:
        await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert await lookups(restored) == ["b", "c", "unsourced"]
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_listing_skips_calls_that_returned_their_outcome_to_their_own_call(tmp_path: Path) -> None:
    """A call whose own tool result saved its outcome never became a job; a collected job stays discoverable."""
    runtime = await tool_job_runtime(tmp_path)

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    for job_id, returned_inline in (("inline", True), ("collected", False)):
        await start_job(
            runtime,
            job_id,
            tool_name="search",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=completed,
        )
        waiting = await runtime.wait(job_id, owner=job_owner(), depth=0)
        await runtime.acknowledge_wait(job_id, waiting.claim, returned_inline=returned_inline)
    assert [job.job_id for job in await runtime.list_jobs(owner=job_owner(), depth=0)] == ["collected"]
    # Reading the inline call's result again through job(action="wait") does not turn it into a job.
    rereading = await runtime.wait("inline", owner=job_owner(), depth=0)
    await runtime.acknowledge_wait("inline", rereading.claim)
    assert [job.job_id for job in await runtime.list_jobs(owner=job_owner(), depth=0)] == ["collected"]
    await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert [job.job_id for job in await restored.list_jobs(owner=job_owner(), depth=0)] == ["collected"]
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_listing_hides_an_inline_outcome_only_while_its_reply_holds_it(tmp_path: Path) -> None:
    """An inline call is hidden while its reply holds the outcome, and listed again when that reply is not saved."""
    runtime = await tool_job_runtime(tmp_path)

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    try:
        await start_job(
            runtime,
            "inline",
            tool_name="search",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=completed,
        )
        held = await runtime.wait("inline", owner=job_owner(), depth=0)
        runtime.hold_inline("inline", held.claim)
        assert await runtime.list_jobs(owner=job_owner(), depth=0) == []
        await runtime.release_wait("inline", held.claim)
        assert [job.job_id for job in await runtime.list_jobs(owner=job_owner(), depth=0)] == ["inline"]
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_scoped_listing_keeps_consumed_outcomes_across_turns_and_restart(tmp_path: Path) -> None:
    """Discovery survives forgotten handles without exposing another caller or consuming results."""
    runtime = await tool_job_runtime(tmp_path)

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    async def running() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    first = await start_job(
        runtime,
        "first",
        tool_name="search",
        depth=0,
        toolkit_name="web",
        adapter={"run_id": "old"},
        owner=job_owner(),
        operation=completed,
    )
    waiting = await runtime.wait(first.job_id, owner=job_owner(), depth=0)
    await runtime.acknowledge_wait(first.job_id, waiting.claim)
    await start_job(
        runtime,
        "second",
        tool_name="fetch",
        depth=0,
        adapter={"run_id": "new"},
        owner=job_owner(),
        operation=running,
    )
    assert [job.job_id for job in await runtime.list_jobs(owner=job_owner(), depth=0)] == ["second", "first"]
    assert [job.job_id for job in await runtime.list_jobs(owner=job_owner(), depth=0, limit=1, offset=1)] == ["first"]
    for other in (
        replace(job_owner(), requester_id="@other:test"),
        replace(job_owner(), transport_agent_name="other"),
        replace(job_owner(), resolved_thread_id="$other"),
    ):
        assert await runtime.list_jobs(owner=other, depth=0) == []
    assert await runtime.list_jobs(owner=job_owner(), depth=1) == []
    await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        jobs = await restored.list_jobs(owner=job_owner(), depth=0)
        assert {job.job_id for job in jobs} == {"first", "second"}
        assert next(job for job in jobs if job.job_id == "first").result == "saved"
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_recent_outcome_order_and_timestamps_survive_restart(tmp_path: Path) -> None:
    """Flushing unchanged outcomes must not make filename order look like completion order."""
    runtime = await tool_job_runtime(tmp_path)

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    for job_id in ("zolder", "anewer"):
        await start_job(runtime, job_id, tool_name="read", depth=0, adapter={}, owner=job_owner(), operation=completed)
        waited = await runtime.wait(job_id, owner=job_owner(), depth=0)
        await runtime.acknowledge_wait(job_id, waited.claim)
    before = await runtime.list_jobs(owner=job_owner(), depth=0)
    assert [job.job_id for job in before] == ["anewer", "zolder"]
    await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        after = await restored.list_jobs(owner=job_owner(), depth=0)
        assert [(job.job_id, job.updated_at) for job in after] == [(job.job_id, job.updated_at) for job in before]
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_failed_admission_leaves_no_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that never publishes a record must leave a safely retryable exact job ID."""
    runtime = await tool_job_runtime(tmp_path)
    try:
        calls = 0

        def failed_write(_job: dict[str, object], _payload: object) -> None:
            msg = "disk unavailable"
            raise OSError(msg)

        async def operation() -> BackgroundOutcome:
            nonlocal calls
            calls += 1
            return BackgroundOutcome("completed", "once")

        intercept_job_saves(monkeypatch, before=failed_write)
        with pytest.raises(OSError, match="disk unavailable"):
            await start_job(
                runtime,
                "retry",
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=operation,
            )
        assert await runtime.list_jobs(owner=job_owner(), depth=0) == []
        assert calls == 0
        intercept_job_saves(monkeypatch)
        job = await start_job(
            runtime,
            "retry",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        assert (await runtime.wait(job.job_id, owner=job_owner(), depth=0)).job.result == "once"
        assert calls == 1
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_human_followup_releases_wait_without_pausing_next_tool(tmp_path: Path) -> None:
    """A human follow-up releases only the waiter while one execution crosses later checkpoints."""
    runtime = await tool_job_runtime(tmp_path)
    signal = asyncio.Event()
    running, proceed, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def operation() -> BackgroundOutcome:
        nonlocal calls
        calls += 1
        running.set()
        await proceed.wait()
        job_checkpoint()
        finished.set()
        return BackgroundOutcome("completed", "done")

    try:
        job = await start_job(
            runtime,
            "work",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        await running.wait()
        with pending_human_messages_context(signal):
            waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0))
        await asyncio.sleep(0)
        # The newer message stays pending until its turn starts, after the reply it waits for.
        signal.set()
        result = await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)
        signal.clear()
        assert result.job.status == "running"
        assert result.claim is None
        assert "note" not in json.loads(result.handle())
        proceed.set()
        await asyncio.wait_for(finished.wait(), JOB_TEST_TIMEOUT)
        assert (await runtime.wait(job.job_id, owner=job_owner(), depth=0)).job.result == "done"
        assert calls == 1
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("then", ["correction", "completion"])
async def test_message_the_mid_turn_judge_lets_wait_keeps_the_wait(
    tmp_path: Path,
    then: Literal["correction", "completion"],
) -> None:
    """A message the judge lets wait is acknowledged and keeps the reply waiting; one it must answer releases it."""
    runtime = await tool_job_runtime(tmp_path)
    state = _Conversation()
    proceed, acknowledgement = asyncio.Event(), asyncio.Event()
    judged: list[tuple[str | None, ...]] = []
    acknowledged: list[str] = []

    async def evaluate(_request: JudgmentRequest) -> bool:
        texts = tuple(message.text for message in state.pending_message_snapshot())
        judged.append(texts)
        return "Stop" not in texts

    async def acknowledge(event_id: str) -> None:
        acknowledged.append(event_id)
        acknowledgement.set()

    async def queue_deferred(event_id: str, text: str) -> None:
        """Queue a message the judge lets wait, and return once it is acknowledged or the wait ends."""
        acknowledgement.clear()
        state.add_waiting_human_message(event_id, text=text)
        acknowledging = asyncio.create_task(acknowledgement.wait())
        await asyncio.wait({waiter, acknowledging}, timeout=JOB_TEST_TIMEOUT, return_when=asyncio.FIRST_COMPLETED)
        acknowledging.cancel()

    async def operation() -> BackgroundOutcome:
        await proceed.wait()
        return BackgroundOutcome("completed", "done")

    state.mid_turn_gate = MidTurnGate(active_text="Do the task", evaluate=evaluate, on_defer=acknowledge)
    try:
        job = await start_job(
            runtime,
            "work",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        with pending_human_messages_context(state):
            waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0))
        # Each newly queued message is judged with those before it, and a queue the judge defers keeps the wait.
        await queue_deferred("$thanks", "Thanks")
        await queue_deferred("$norush", "No rush")
        assert acknowledged == ["$thanks", "$norush"]
        assert not waiter.done()
        if then == "correction":
            state.add_waiting_human_message("$stop", text="Stop")
            result = await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)
            assert (result.job.status, result.claim) == ("running", None)
            # A later wait of the same reply detaches at once on the decision already made.
            with pending_human_messages_context(state):
                later = await asyncio.wait_for(
                    runtime.wait(job.job_id, owner=job_owner(), depth=0),
                    JOB_TEST_TIMEOUT,
                )
            assert later.job.status == "running"
            assert judged == [("Thanks",), ("Thanks", "No rush"), ("Thanks", "No rush", "Stop")]
        else:
            proceed.set()
            result = await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)
            assert result.job.result == "done"
            assert result.claim is not None
            # A finished wait judges no later message.
            state.add_waiting_human_message("$later", text="Later")
            for _ in range(100):
                await asyncio.sleep(0)
            assert judged == [("Thanks",), ("Thanks", "No rush")]
    finally:
        proceed.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_cancelling_one_human_wait_does_not_leave_its_job_waiting(tmp_path: Path) -> None:
    """An inner call can be cancelled without stopping the job that ran it."""
    runtime = await tool_job_runtime(tmp_path)
    entered, cancel_call, unwound, finish = (asyncio.Event() for _ in range(4))

    async def wait_for_secret() -> None:
        async with runtime.human_decision_wait("work", kind="secret"):
            entered.set()
            await asyncio.Event().wait()

    async def operation() -> BackgroundOutcome:
        async with asyncio.TaskGroup() as calls:
            call = calls.create_task(wait_for_secret())
            await cancel_call.wait()
            call.cancel()
        unwound.set()
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    owner = job_owner()
    try:
        await start_job(runtime, "work", tool_name="tool", depth=0, adapter={}, owner=owner, operation=operation)
        await asyncio.wait_for(entered.wait(), JOB_TEST_TIMEOUT)
        assert runtime.waiting_on_by_job() == {"work": "secret"}
        cancel_call.set()
        await asyncio.wait_for(unwound.wait(), JOB_TEST_TIMEOUT)
        assert (await lookup(runtime, "work", owner=owner, depth=0)).status == "running"
        assert runtime.waiting_on_by_job() == {}
        finish.set()
        await wait_for_status(runtime, "work", "completed")
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_job_change_keeps_the_mid_turn_judgment_its_wait_awaits(tmp_path: Path) -> None:
    """A job that changes while the judge decides keeps that one judgment, whose answer still releases the wait."""
    runtime = await tool_job_runtime(tmp_path)
    state = _Conversation()
    proceed, judging, answer = asyncio.Event(), asyncio.Event(), asyncio.Event()
    judgments = 0

    async def evaluate(_request: JudgmentRequest) -> bool:
        nonlocal judgments
        judgments += 1
        judging.set()
        await answer.wait()
        return False

    async def operation() -> BackgroundOutcome:
        await proceed.wait()
        return BackgroundOutcome("completed", "done")

    state.mid_turn_gate = MidTurnGate(active_text="Do the task", evaluate=evaluate)
    try:
        job = await start_job(
            runtime,
            "work",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        with pending_human_messages_context(state):
            waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0))
        state.add_waiting_human_message("$stop", text="Stop")
        await asyncio.wait_for(judging.wait(), JOB_TEST_TIMEOUT)
        await runtime.set_awaiting_approval(job.job_id, awaiting=True)
        # Give a restarted judgment every chance to start before the first one answers.
        for _ in range(100):
            await asyncio.sleep(0)
        answer.set()
        result = await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)
        assert result.job.status == "awaiting_approval"
        assert judgments == 1
    finally:
        proceed.set()
        answer.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_message_waiter_whose_judgment_absorbed_its_cancellation_ends_instead_of_waiting_again(
    tmp_path: Path,
) -> None:
    """A cancelled message waiter ends once its judgment returns, so it is never left pending for the GC to destroy."""
    runtime = await tool_job_runtime(tmp_path)
    state = _Conversation()
    proceed, judging, absorbed, answer = asyncio.Event(), asyncio.Event(), asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    reported: list[str] = []
    loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))

    async def evaluate(_request: JudgmentRequest) -> bool:
        judging.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # An HTTP client whose own timeout fires with the cancellation takes it for that timeout (anyio does),
            # and the judgment then answers that the message can wait.
            absorbed.set()
            await answer.wait()
        return True

    async def operation() -> BackgroundOutcome:
        await proceed.wait()
        return BackgroundOutcome("completed", "done")

    def message_waiters() -> list[asyncio.Task[object]]:
        return [task for task in asyncio.all_tasks() if task.get_coro().__qualname__ == "_Conversation.wait"]

    state.mid_turn_gate = MidTurnGate(active_text="Do the task", evaluate=evaluate)
    try:
        job = await start_job(
            runtime,
            "work",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        with pending_human_messages_context(state):
            waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0))
        state.add_waiting_human_message("$thanks", text="Thanks")
        await asyncio.wait_for(judging.wait(), JOB_TEST_TIMEOUT)
        proceed.set()
        assert (await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)).job.result == "done"
        await asyncio.wait_for(absorbed.wait(), JOB_TEST_TIMEOUT)
        left = message_waiters()
        answer.set()

        await asyncio.wait_for(asyncio.gather(*left, return_exceptions=True), JOB_TEST_TIMEOUT)
        assert message_waiters() == []
        # The conversation's queue state goes once it is idle, as the coordinator evicts it.
        del waiter, state
        gc.collect()
        assert reported == []
    finally:
        loop.set_exception_handler(None)
        proceed.set()
        answer.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_queue_does_not_release_wait_and_requester_steer_detaches_without_cancelling_job(tmp_path: Path) -> None:
    """Queue messages leave a job wait blocked; the requester's Steer detaches it unjudged while the job runs on."""
    runtime = await tool_job_runtime(tmp_path)
    requester = "@alice:localhost"
    state = _Conversation()
    state.bind_active_requester(requester)
    proceed = asyncio.Event()
    attempted = {event_id: asyncio.Event() for event_id in ("$queued", "$later")}
    judgments = 0
    runs = 0

    async def evaluate(_request: JudgmentRequest) -> bool:
        nonlocal judgments
        judgments += 1
        return False

    async def acknowledge(event_id: str) -> None:
        attempted[event_id].set()

    async def operation() -> BackgroundOutcome:
        nonlocal runs
        runs += 1
        await proceed.wait()
        return BackgroundOutcome("completed", "done")

    state.mid_turn_gate = MidTurnGate(
        active_text="Do the task",
        evaluate=evaluate,
        requester_id=requester,
        on_defer=acknowledge,
    )
    try:
        job = await start_job(
            runtime,
            "work",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        with pending_human_messages_context(state, calls=state.calls):
            waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0))
        state.add_waiting_human_message("$queued", text="Also do X", requester_id=requester, mode=MidTurnMode.QUEUE)
        await asyncio.wait_for(attempted["$queued"].wait(), JOB_TEST_TIMEOUT)
        # The wait acknowledges a message on its next look at the queue, so this one shows the last look kept it.
        state.add_waiting_human_message("$later", text="And Y", requester_id=requester, mode=MidTurnMode.QUEUE)
        await asyncio.wait_for(attempted["$later"].wait(), JOB_TEST_TIMEOUT)
        assert not waiter.done()
        state.add_waiting_human_message(
            "$steer",
            text="Use the other file",
            requester_id=requester,
            mode=MidTurnMode.STEER,
        )
        detached = await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)
        assert (detached.job.status, detached.claim) == ("running", None)
        assert judgments == 0
        assert [listed.job_id for listed in await runtime.list_jobs(owner=job_owner(), depth=0)] == [job.job_id]
        # Every message still waits for its own turn through the ordinary gate.
        assert [message.event_id for message in state.pending_message_snapshot()] == ["$queued", "$later", "$steer"]
        proceed.set()
        finished = await asyncio.wait_for(runtime.wait(job.job_id, owner=job_owner(), depth=0), JOB_TEST_TIMEOUT)
        assert (finished.job.status, finished.job.result) == ("completed", "done")
        assert finished.claim is not None
        assert runs == 1
    finally:
        proceed.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_ambiguous_admission_never_launches_or_accepts_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that lands but reports failure never launches, and restart reports the saved identity interrupted."""
    runtime = await tool_job_runtime(tmp_path)
    calls = 0

    def published_then_failed(_job: dict[str, object], _payload: object) -> None:
        msg = "durability uncertain"
        raise OSError(msg)

    async def operation() -> BackgroundOutcome:
        nonlocal calls
        calls += 1
        return BackgroundOutcome("completed")

    intercept_job_saves(monkeypatch, after=published_then_failed)
    with pytest.raises(OSError, match="uncertain"):
        await start_job(
            runtime,
            "ambiguous",
            tool_name="write",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
    intercept_job_saves(monkeypatch)
    with pytest.raises(ValueError, match="already exists"):
        await start_job(
            runtime,
            "ambiguous",
            tool_name="write",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
    with pytest.raises(runtime_module.JobAccessError):
        await lookup(runtime, "ambiguous", owner=job_owner(), depth=0)
    await runtime.shutdown()
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        assert (await lookup(restored, "ambiguous", owner=job_owner(), depth=0)).status == "interrupted"
        assert calls == 0
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_cancel_requested_remains_owned_until_operation_finally_finishes(tmp_path: Path) -> None:
    """A durable cancellation request cannot publish completion before real work drains."""
    runtime = await tool_job_runtime(tmp_path)
    started, cleaning, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await finished.wait()
        raise AssertionError

    job = await start_job(
        runtime,
        "cancel",
        tool_name="blocking",
        depth=0,
        adapter={},
        owner=job_owner(),
        operation=operation,
    )
    await started.wait()
    cancelling = asyncio.create_task(cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0))
    await cleaning.wait()
    assert (await lookup(runtime, job.job_id, owner=job_owner(), depth=0)).status == "cancel_requested"
    assert pending_outcomes(runtime) == []
    assert not cancelling.done()
    finished.set()
    settled = await cancelling
    assert settled.status == "cancelled"
    await runtime.shutdown()


@pytest.mark.asyncio
async def test_repeated_cancel_joins_the_in_flight_drain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second cancellation awaits the same drain and reports the settled job, not the request."""
    runtime = await tool_job_runtime(tmp_path)
    cleaning, release, joined = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleanups = 0
    request_cancel = runtime._request_cancel
    drains: list[asyncio.Task[runtime_module.BackgroundJob]] = []

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(_job: runtime_module.BackgroundJob) -> None:
        nonlocal cleanups
        cleanups += 1
        cleaning.set()
        await release.wait()

    async def recorded_request(
        entry: runtime_module._Entry,
        *,
        adapter_patch: Mapping[str, object] | None = None,
    ) -> asyncio.Task[runtime_module.BackgroundJob]:
        drain = await request_cancel(entry, adapter_patch=adapter_patch)
        drains.append(drain)
        if len(drains) == 2:
            joined.set()
        return drain

    monkeypatch.setattr(runtime, "_request_cancel", recorded_request)
    try:
        await start_job(
            runtime,
            "twice",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
            cancel=cleanup,
        )
        first = asyncio.create_task(cancel_settled(runtime, "twice", owner=job_owner(), depth=0))
        await cleaning.wait()
        second = asyncio.create_task(cancel_settled(runtime, "twice", owner=job_owner(), depth=0))
        await joined.wait()
        assert drains[1] is drains[0]
        assert not drains[0].done()
        release.set()
        settled = await asyncio.gather(first, second)
        assert [job.status for job in settled] == ["cancelled", "cancelled"]
        assert cleanups == 1
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_stopped_caller_does_not_wait_for_work_that_ignores_cancellation(tmp_path: Path) -> None:
    """A Stop of the reply waiting on a cancel returns at once, while the runtime keeps draining the work."""
    runtime = await tool_job_runtime(tmp_path)
    started, cancel_seen, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        # Like a tool thread, it runs on whatever cancellation asks.
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancel_seen.set()
        return BackgroundOutcome("completed", "late")

    try:
        await start_job(
            runtime,
            "stubborn",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        await started.wait()
        cancelling = asyncio.create_task(cancel_settled(runtime, "stubborn", owner=job_owner(), depth=0))
        await cancel_seen.wait()
        # The request is saved and the caller now waits for the drain.
        for _ in range(3):
            await asyncio.sleep(0)
        assert not cancelling.done()
        cancelling.cancel()
        done, _pending = await asyncio.wait({cancelling}, timeout=JOB_TEST_TIMEOUT)
        assert done == {cancelling}
        assert cancelling.cancelled()
        assert runtime._entries["stubborn"].job.status == "cancel_requested"
        release.set()
        drain = runtime._entries["stubborn"].drain
        assert drain is not None
        assert (await asyncio.wait_for(drain, JOB_TEST_TIMEOUT)).status in TERMINAL_STATUSES
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_cancelled_caller_still_settles_its_cancellation_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller cancelled while its request is being saved still stops execution and settles the job."""
    runtime = await tool_job_runtime(tmp_path)
    started, writing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    async def blocked_request(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancel_requested":
            writing.set()
            await release.wait()

    try:
        await start_job(
            runtime,
            "caller",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        await started.wait()
        intercept_job_saves(monkeypatch, before=blocked_request)
        cancelling = asyncio.create_task(cancel_settled(runtime, "caller", owner=job_owner(), depth=0))
        await writing.wait()
        cancelling.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await cancelling
        await asyncio.wait_for(wait_for_status(runtime, "caller", "cancelled"), 30)
        assert (await saved_jobs(tmp_path))["caller"].status == "cancelled"
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_write", [1, 2], ids=["admission", "terminal"])
async def test_failed_cancellation_persistence_can_be_retried(
    tmp_path: Path,
    failed_write: int,
) -> None:
    """A failed cancellation write cannot poison retry or publish an undurable terminal result."""
    runtime = await tool_job_runtime(tmp_path)
    started = asyncio.Event()
    cleanup_calls = 0

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(_job: runtime_module.BackgroundJob) -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    job = await start_job(
        runtime,
        "retry-cancel",
        tool_name="tool",
        depth=0,
        adapter={},
        owner=job_owner(),
        operation=operation,
        cancel=cleanup,
    )
    await started.wait()
    original_publish = runtime._publish
    writes = 0

    async def publish(
        entry: runtime_module._Entry,
        job: runtime_module.BackgroundJob,
        payload: runtime_module.EncodedResultPayload | None = None,
        *,
        adapter_patch: Mapping[str, object] | None = None,
    ) -> None:
        nonlocal writes
        writes += 1
        if writes == failed_write:
            msg = "injected durable write failure"
            raise OSError(msg)
        await original_publish(entry, job, payload, adapter_patch=adapter_patch)

    runtime._publish = publish
    try:
        with pytest.raises(OSError, match="injected durable write failure"):
            await cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0)
        settled = await cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0)
        saved = (await saved_jobs(tmp_path))["retry-cancel"]
        assert settled.status == "cancelled"
        assert saved.status == "cancelled"
        assert cleanup_calls == 1
    finally:
        runtime._publish = original_publish
        task = runtime._entries[job.job_id].task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "delegation"])
async def test_failed_receipt_save_preserves_the_previous_saved_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """A receipt save that fails changes nothing saved or current, and the claim can still acknowledge."""
    runtime = await tool_job_runtime(tmp_path)
    adapter = {"child": asdict(job_child())} if kind == "delegation" else {}
    acknowledged = {JOB_ACKNOWLEDGED_BY_KEY: "a-run"} if kind == "delegation" else None

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    def fail_receipt(job: dict[str, object], _payload: object) -> None:
        if job["consumed"]:
            message = "receipt save failed"
            raise OSError(message)

    try:
        await start_job(
            runtime,
            "atomic",
            tool_name="tool",
            depth=0,
            kind=kind,
            adapter=dict(adapter),
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait("atomic", owner=job_owner(), depth=0)
        before = await saved_jobs(tmp_path)
        with monkeypatch.context() as patch:
            intercept_job_saves(patch, before=fail_receipt)
            with pytest.raises(OSError, match="receipt save failed"):
                await runtime.acknowledge_wait("atomic", waited.claim, adapter=acknowledged)
            assert await saved_jobs(tmp_path) == before
            assert [job.adapter for job in runtime.retained_jobs()] == [adapter]
        await runtime.acknowledge_wait("atomic", waited.claim, adapter=acknowledged)
        assert (await saved_jobs(tmp_path))["atomic"].consumed
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_cancellation_retry_propagates_failed_terminal_persistence(tmp_path: Path) -> None:
    """A cancellation retry reports its own failed terminal persistence instead of success."""
    runtime = await tool_job_runtime(tmp_path)
    started = asyncio.Event()
    retry_write_started = asyncio.Event()
    release_retry_write = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    job = await start_job(
        runtime,
        "retry-terminal",
        tool_name="tool",
        depth=0,
        adapter={},
        owner=job_owner(),
        operation=operation,
    )
    await started.wait()
    original_publish = runtime._publish
    writes = 0

    async def publish(
        entry: runtime_module._Entry,
        job: runtime_module.BackgroundJob,
        payload: runtime_module.EncodedResultPayload | None = None,
        *,
        adapter_patch: Mapping[str, object] | None = None,
    ) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            msg = "initial terminal write failed"
            raise OSError(msg)
        if writes == 3:
            retry_write_started.set()
            await release_retry_write.wait()
            msg = "retry terminal write failed"
            raise OSError(msg)
        await original_publish(entry, job, payload, adapter_patch=adapter_patch)

    runtime._publish = publish
    retry: asyncio.Task[runtime_module.BackgroundJob] | None = None
    try:
        with pytest.raises(OSError, match="initial terminal write failed"):
            await cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0)
        retry = asyncio.create_task(cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0))
        await asyncio.wait_for(retry_write_started.wait(), JOB_TEST_TIMEOUT)
        for _ in range(3):
            await asyncio.sleep(0)
        release_retry_write.set()
        with pytest.raises(OSError, match="retry terminal write failed"):
            await retry
        saved = (await saved_jobs(tmp_path))["retry-terminal"]
        assert saved.status == "cancel_requested"
    finally:
        release_retry_write.set()
        if retry is not None:
            await asyncio.gather(retry, return_exceptions=True)
        drain = runtime._entries[job.job_id].drain
        if drain is not None:
            await asyncio.gather(drain, return_exceptions=True)
        runtime._publish = original_publish
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_shutdown_cancels_operation_after_failed_cancellation_admission(tmp_path: Path) -> None:
    """A failed cancellation request cannot leave its operation blocking shutdown."""
    runtime = await tool_job_runtime(tmp_path)
    started = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    job = await start_job(
        runtime,
        "failed-cancel",
        tool_name="tool",
        depth=0,
        adapter={},
        owner=job_owner(),
        operation=operation,
    )
    await started.wait()
    original_publish = runtime._publish

    async def fail_publish(
        _entry: runtime_module._Entry,
        _job: runtime_module.BackgroundJob,
        _payload: runtime_module.EncodedResultPayload | None = None,
        **_kwargs: object,
    ) -> None:
        msg = "injected durable write failure"
        raise OSError(msg)

    runtime._publish = fail_publish
    with pytest.raises(OSError, match="injected durable write failure"):
        await cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0)
    runtime._publish = original_publish
    shutdown = asyncio.create_task(runtime.shutdown())
    done, _ = await asyncio.wait({shutdown}, timeout=0.2)
    completed_without_rescue = shutdown in done
    if not completed_without_rescue:
        task = runtime._entries[job.job_id].task
        assert task is not None
        task.cancel()
    await shutdown
    assert completed_without_rescue


@pytest.mark.asyncio
async def test_reads_are_copies_and_consumption_hides_pending_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read snapshots cannot mutate stored results, and only acknowledgement consumes them."""
    runtime = await tool_job_runtime(tmp_path)
    try:

        async def operation() -> BackgroundOutcome:
            return BackgroundOutcome("completed", "answer", result_payload={"exact": [1]})

        job = await start_job(
            runtime,
            "read",
            tool_name="tool",
            depth=0,
            adapter={"context": [1]},
            owner=job_owner(),
            operation=operation,
        )
        result = await runtime.wait(job.job_id, owner=job_owner(), depth=0)
        await runtime.release_wait(job.job_id, result.claim)

        def forbid_write(_job: dict[str, object], _payload: object) -> None:
            msg = "read attempted durable mutation"
            raise AssertionError(msg)

        intercept_job_saves(monkeypatch, before=forbid_write)
        snapshot = await lookup(runtime, job.job_id, owner=job_owner(), depth=0)
        snapshot.adapter["context"].append(2)
        (await runtime.read_payload(snapshot))["exact"].append(2)
        listed = await runtime.list_jobs(owner=job_owner(), depth=0)
        assert listed[0].adapter == {"context": [1]}
        intercept_job_saves(monkeypatch)
        waited = await runtime.wait(job.job_id, owner=job_owner(), depth=0)
        await runtime.acknowledge_wait(job.job_id, waited.claim)
        assert pending_outcome(runtime, job.job_id) is None
        assert pending_outcomes(runtime) == []
        assert await runtime.read_payload(await lookup(runtime, job.job_id, owner=job_owner(), depth=0)) == {
            "exact": [1],
        }
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_status", [None, "cancelled", "completed"])
async def test_terminal_operation_stays_pending_until_cancellation_cleanup_settles(
    tmp_path: Path,
    cleanup_status: str | None,
) -> None:
    """A cancellation-catching operation cannot make its result deliverable before cleanup."""
    runtime = await tool_job_runtime(tmp_path)
    started, cleaning, finish_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return BackgroundOutcome("completed", "operation answer", result_payload={"source": "operation"})

    async def cleanup(_job: runtime_module.BackgroundJob) -> BackgroundOutcome | None:
        cleaning.set()
        await finish_cleanup.wait()
        if cleanup_status == "completed":
            return BackgroundOutcome("completed", "reconciled answer", result_payload={"source": "cleanup"})
        if cleanup_status == "cancelled":
            return BackgroundOutcome("cancelled")
        return None

    job = await start_job(
        runtime,
        "cleanup",
        tool_name="tool",
        depth=0,
        adapter={},
        owner=job_owner(),
        operation=operation,
        cancel=cleanup,
    )
    await started.wait()
    cancelling = asyncio.create_task(cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0))
    try:
        await cleaning.wait()
        assert (await lookup(runtime, job.job_id, owner=job_owner(), depth=0)).status == "cancel_requested"
        waiting = await runtime.wait(job.job_id, owner=job_owner(), depth=0, timeout=0)
        assert waiting.claim is None
        assert waiting.job.status == "cancel_requested"
        assert "note" not in json.loads(waiting.handle())
        assert pending_outcomes(runtime) == []
        assert not cancelling.done()
    finally:
        finish_cleanup.set()
        settled = await cancelling
        await runtime.shutdown()
    assert settled.status == "completed"
    expected_source = "cleanup" if cleanup_status == "completed" else "operation"
    expected_answer = "reconciled answer" if cleanup_status == "completed" else "operation answer"
    assert settled.result == expected_answer
    assert await saved_payload(tmp_path, "cleanup") == {"source": expected_source}


@pytest.mark.asyncio
@pytest.mark.parametrize("published", [False, True])
async def test_cancelled_parent_and_failed_admission_reconcile_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published: bool,
) -> None:
    """Parent cancellation must not hide writer failure or leave a failed admission half-published in memory."""
    runtime = await tool_job_runtime(tmp_path)
    writing, release_writer = asyncio.Event(), asyncio.Event()
    calls = 0

    async def operation() -> BackgroundOutcome:
        nonlocal calls
        calls += 1
        return BackgroundOutcome("completed", "once")

    async def failed_writer(_job: dict[str, object], _payload: object) -> None:
        writing.set()
        await release_writer.wait()
        msg = "admission write failed"
        raise OSError(msg)

    if published:
        intercept_job_saves(monkeypatch, after=failed_writer)
    else:
        intercept_job_saves(monkeypatch, before=failed_writer)
    accepting = asyncio.create_task(
        runtime.start("failed", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation),
    )
    try:
        await writing.wait()
        accepting.cancel()
        release_writer.set()
        with pytest.raises(asyncio.CancelledError):
            await accepting
        intercept_job_saves(monkeypatch)
        jobs = await runtime.list_jobs(owner=job_owner(), depth=0)
        assert calls == 0
        assert jobs == []
        if published:
            # The landed record keeps its identity from running; recovery reports it interrupted.
            with pytest.raises(ValueError, match="already exists"):
                await start_job(
                    runtime,
                    "failed",
                    tool_name="tool",
                    depth=0,
                    adapter={},
                    owner=job_owner(),
                    operation=operation,
                )
        else:
            await start_job(
                runtime,
                "failed",
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=operation,
            )
        if not published:
            assert (await runtime.wait("failed", owner=job_owner(), depth=0)).job.result == "once"
            assert calls == 1
    finally:
        release_writer.set()
        intercept_job_saves(monkeypatch)
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [None, 0, 0.01])
async def test_wait_budget_never_cancels_owned_execution(tmp_path: Path, budget: float | None) -> None:
    """Unlimited waits stay pending; finite waits detach and every mode preserves one operation."""
    runtime = await tool_job_runtime(tmp_path)
    started, finish = asyncio.Event(), asyncio.Event()
    calls = 0

    async def operation() -> BackgroundOutcome:
        nonlocal calls
        calls += 1
        started.set()
        await finish.wait()
        return BackgroundOutcome("completed", "once")

    waiter = None
    try:
        job = await start_job(
            runtime,
            "budget",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        await started.wait()
        assert "note" not in json.loads(format_job_handle(job))
        waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0, timeout=budget))
        if budget is None:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiter), 0.02)
            finish.set()
            result = await asyncio.wait_for(waiter, 1)
        else:
            detached = await asyncio.wait_for(waiter, JOB_TEST_TIMEOUT)
            assert detached.job.status == "running"
            assert detached.claim is None
            finish.set()
            result = await runtime.wait(job.job_id, owner=job_owner(), depth=0)
        assert result.job.result == "once"
        assert "note" not in json.loads(result.handle())
        assert calls == 1
    finally:
        if waiter is not None:
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_approval_wait_handles_omit_running_guidance(tmp_path: Path) -> None:
    """A job waiting on approval does not tell the parent to keep waiting instead of answering."""
    runtime, owner = await tool_job_runtime(tmp_path), job_owner()

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        return BackgroundOutcome("completed", "done")

    try:
        await start_job(runtime, "approval", tool_name="tool", depth=0, adapter={}, owner=owner, operation=operation)
        await runtime.set_awaiting_approval("approval", awaiting=True)
        async with asyncio.timeout(JOB_TEST_TIMEOUT):
            timed_out = await runtime.wait("approval", owner=owner, depth=0, approval_timeout=0)
            mismatched = await runtime.wait("approval", owner=owner, depth=0, while_waiting_on="user")
        for waited in (timed_out, mismatched):
            handle = json.loads(waited.handle())
            assert handle["status"] == "awaiting_approval"
            assert "note" not in handle
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [-1, float("inf"), float("-inf"), float("nan"), True, "1"])
async def test_invalid_wait_budget_cannot_claim_result(tmp_path: Path, budget: object) -> None:
    """Malformed budgets fail before acquiring the job's result lease."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    try:
        job = await start_job(
            runtime,
            "invalid",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        with pytest.raises(ValueError, match="timeout"):
            await runtime.wait(job.job_id, owner=job_owner(), depth=0, timeout=budget)  # type: ignore[arg-type]
        assert (await runtime.wait(job.job_id, owner=job_owner(), depth=0)).job.result == "saved"
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_repeated_human_followups_release_each_wait_until_their_reply_starts(tmp_path: Path) -> None:
    """A prior follow-up cannot permanently detach later turns from the same job."""
    runtime = await tool_job_runtime(tmp_path)
    signal = asyncio.Event()
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome("completed", "saved")

    try:
        job = await start_job(
            runtime,
            "repeat",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        for _ in range(2):
            with pending_human_messages_context(signal):
                waiter = asyncio.create_task(runtime.wait(job.job_id, owner=job_owner(), depth=0))
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiter), 0.02)
            signal.set()
            assert (await asyncio.wait_for(waiter, 1)).job.status == "running"
            signal.clear()
        finish.set()
        assert (await runtime.wait(job.job_id, owner=job_owner(), depth=0)).job.result == "saved"
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "text"),
    [(RuntimeError("remote cleanup unavailable"), "remote cleanup unavailable"), (TimeoutError(), "TimeoutError")],
    ids=["with_text", "without_text"],
)
async def test_failed_cancellation_cleanup_settles_without_claiming_side_effects_stopped(
    tmp_path: Path,
    error: Exception,
    text: str,
) -> None:
    """Cleanup failure must release ownership and retain an honest durable failure outcome that names the failure."""
    runtime = await tool_job_runtime(tmp_path)
    started = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(_job: runtime_module.BackgroundJob) -> None:
        raise error

    try:
        job = await start_job(
            runtime,
            "cleanup",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
            cancel=cleanup,
        )
        await started.wait()
        result = await cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0)
        assert (result.status, result.result) == (
            "failed",
            f"Job cleanup failed; external side effects may still be active: {text}",
        )
        assert (await lookup(runtime, job.job_id, owner=job_owner(), depth=0)).status == "failed"
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", [False, True])
async def test_shutdown_cleanup_failure_does_not_strand_other_jobs(tmp_path: Path, *, recovery: bool) -> None:
    """One failing cleanup cannot prevent later executions from settling and releasing the lease."""
    runtime = await tool_job_runtime(tmp_path)
    cleaned: list[str] = []

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(job: runtime_module.BackgroundJob) -> None:
        cleaned.append(job.job_id)
        if job.job_id == "first":
            msg = "cleanup failed"
            raise RuntimeError(msg)

    for name in ("first", "second"):
        await start_job(
            runtime,
            name,
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
            cancel=cleanup,
        )
    snapshots = await saved_jobs(tmp_path)
    await runtime.shutdown()
    assert cleaned == ["first", "second"]
    if recovery:
        # The process died before shutdown saved anything, leaving the running snapshots for recovery.
        for job_id, snapshot in snapshots.items():
            await write_saved_job(tmp_path, job_id, json.dumps(asdict(snapshot)))
        cleaned.clear()
    restored = await tool_job_runtime(tmp_path, cancel=cleanup)
    try:
        await restored.recover()
        assert (await lookup(restored, "first", owner=job_owner(), depth=0)).status == "failed"
        assert (await lookup(restored, "second", owner=job_owner(), depth=0)).status == "interrupted"
        assert cleaned == ["first", "second"]
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_invalid_saved_snapshot_fails_enabled_recovery(tmp_path: Path) -> None:
    """Enabled recovery reports a snapshot it cannot read loudly instead of adopting or rewriting it."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved answer")

    await start_job(runtime, "retired", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
    await runtime.shutdown()
    retired = json.dumps({**asdict((await saved_jobs(tmp_path))["retired"]), "retired_field": 1})
    await write_saved_job(tmp_path, "retired", retired)
    restored = await tool_job_runtime(tmp_path)
    try:
        with pytest.raises(ValueError, match="Invalid tool job snapshot"):
            await restored.recover()
        journal = tool_job_journal(tmp_path)
        try:
            assert [saved.job_json for saved in await journal.tool_jobs("reader").load_all()] == [retired]
        finally:
            await journal.close()
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "text"),
    [(RuntimeError("approval unavailable"), "approval unavailable"), (TimeoutError(), "TimeoutError")],
    ids=["with_text", "without_text"],
)
async def test_an_operation_that_raises_fails_its_job_with_the_exception_text(
    tmp_path: Path,
    error: Exception,
    text: str,
) -> None:
    """A job whose operation raises fails with the exception's text, or its type name when it has none."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        raise error

    try:
        await start_job(
            runtime,
            "raising",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait("raising", owner=job_owner(), depth=0)
        assert (waited.job.status, waited.job.result) == ("failed", text)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_failure_while_draining_cancellation_is_not_reported_cancelled(tmp_path: Path) -> None:
    """An operation's failing finalizer remains visible after its cancellation request."""
    runtime = await tool_job_runtime(tmp_path)
    started = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            msg = "operation cleanup failed"
            raise RuntimeError(msg)

    try:
        job = await start_job(
            runtime,
            "draining",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        await started.wait()
        result = await cancel_settled(runtime, job.job_id, owner=job_owner(), depth=0)
        assert result.status == "failed"
        assert result.result == "operation cleanup failed"
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_external_task_cancel_recovers_as_interrupted(tmp_path: Path) -> None:
    """Event-loop teardown is not a user cancellation; recovery reports the execution as interrupted."""
    runtime = await tool_job_runtime(tmp_path)
    started = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    await start_job(runtime, "teardown", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
    await started.wait()
    task = runtime._entries["teardown"].task
    assert task is not None
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert (await saved_jobs(tmp_path))["teardown"].status == "running"
    # The process dies with its loop, without an orderly shutdown; the next process takes over its jobs.
    restored = await tool_job_runtime(tmp_path)
    try:
        await restored.recover()
        recovered = await lookup(restored, "teardown", owner=job_owner(), depth=0)
        assert recovered.status == "interrupted"
        assert "runtime restart" in (recovered.result or "")
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_operation_raising_cancellation_itself_settles_cancelled(tmp_path: Path) -> None:
    """A CancelledError the operation raises without a task cancellation request still settles and wakes waiters."""
    runtime = await tool_job_runtime(tmp_path)

    async def operation() -> BackgroundOutcome:
        cancelled = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        await cancelled
        raise AssertionError

    try:
        await start_job(
            runtime,
            "self-cancelled",
            tool_name="tool",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
        )
        waited = await runtime.wait("self-cancelled", owner=job_owner(), depth=0)
        assert waited.job.status == "cancelled"
        await runtime.acknowledge_wait("self-cancelled", waited.claim)
        saved = (await saved_jobs(tmp_path))["self-cancelled"]
        assert saved.status == "cancelled"
    finally:
        await runtime.shutdown()


class _ContendedLock(asyncio.Lock):
    """Report when another task waits for this lock while it is held."""

    def __init__(self) -> None:
        super().__init__()
        self.contended = asyncio.Event()

    async def acquire(self) -> Literal[True]:
        if self.locked():
            self.contended.set()
        return await super().acquire()


@pytest.mark.asyncio
async def test_repeated_waiter_cancellation_still_releases_its_claim(tmp_path: Path) -> None:
    """A second cancellation while the claim release waits for the runtime lock cannot leak the claim."""
    runtime = await tool_job_runtime(tmp_path)
    lock = _ContendedLock()
    runtime._lock = lock
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome("completed", "saved")

    await start_job(runtime, "claimed", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
    entry = runtime._entries["claimed"]
    waiter = asyncio.create_task(runtime.wait("claimed", owner=job_owner(), depth=0))
    try:
        while entry.claim is None:  # noqa: ASYNC110 - the claim publishes no event to await
            await asyncio.sleep(0)
        await lock.acquire()
        lock.contended.clear()
        waiter.cancel()
        await asyncio.wait_for(lock.contended.wait(), 30)
        waiter.cancel()
        lock.release()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert entry.claim is None
        finish.set()
        assert entry.task is not None
        await entry.task
        assert pending_outcome(runtime, "claimed") is not None
    finally:
        if lock.locked():
            lock.release()
        finish.set()
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_one_failed_cancellation_request_does_not_block_the_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revocation still reaches later jobs when one job's save fails, and reports which job failed."""
    revoked = False
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: "denied" if revoked else "allowed")
    failing = False

    def failing_writer(job: dict[str, object], _payload: object) -> None:
        if failing and job["job_id"] == "first":
            msg = "injected durable write failure"
            raise OSError(msg)

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    intercept_job_saves(monkeypatch, before=failing_writer)
    try:
        for job_id in ("first", "second"):
            await start_job(
                runtime,
                job_id,
                tool_name="tool",
                depth=0,
                adapter={},
                owner=job_owner(),
                operation=operation,
            )
        failing = revoked = True
        with capture_logs() as logs:
            # Revocation only logs; its next pass retries the failed job.
            await runtime.cancel_revoked()
        failing = revoked = False
        assert [entry["job_id"] for entry in logs if entry["log_level"] == "error"] == ["first"]
        settled = await runtime.wait("second", owner=job_owner(), depth=0)
        await runtime.release_wait("second", settled.claim)
        assert settled.job.status == "cancelled"
        assert (await lookup(runtime, "first", owner=job_owner(), depth=0)).status == "running"
    finally:
        failing = revoked = False
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_failed_detached_drain_reports_its_job(tmp_path: Path) -> None:
    """A drain a cancel leaves running reports its failure with the job it could not settle, which stays requested."""
    release = asyncio.Event()
    blocked = True

    async def cleanup(_job: runtime_module.BackgroundJob) -> None:
        await release.wait()
        if blocked:
            msg = "child still running"
            raise runtime_module.JobRecoveryBlockedError(msg)

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    runtime = await tool_job_runtime(tmp_path, cancel=cleanup)
    try:
        await start_job(runtime, "held", tool_name="tool", depth=0, adapter={}, owner=job_owner(), operation=operation)
        await runtime.request_cancel("held")
        drain = runtime._entries["held"].drain
        assert drain is not None
        with capture_logs() as logs:
            release.set()
            await asyncio.gather(drain, return_exceptions=True)
        assert [(entry["event"], entry["job_id"]) for entry in logs if entry["log_level"] == "error"] == [
            ("Tool job cancellation drain failed", "held"),
        ]
        assert (await lookup(runtime, "held", owner=job_owner(), depth=0)).status == "cancel_requested"
    finally:
        release.set()
        blocked = False
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_job_whose_access_still_resolves_is_neither_started_nor_shown(tmp_path: Path) -> None:
    """A resolving grant refuses a new job and keeps an existing one out of lookup, listing, and the ended jobs."""
    grant = {"access": "pending"}
    runtime = await tool_job_runtime(tmp_path, grant=lambda _job: grant["access"])
    owner = job_owner()
    key = ConversationKey(
        recipient="parent",
        room_id="!room:test",
        thread_id="$root",
        requester_id="@alice:test",
        silent=False,
    )

    async def completed() -> BackgroundOutcome:
        return BackgroundOutcome("completed", "saved")

    try:
        with pytest.raises(JobAccessError):
            await runtime.start("refused", tool_name="tool", depth=0, adapter={}, owner=owner, operation=completed)
        grant["access"] = "allowed"
        await start_job(runtime, "job-1", tool_name="tool", depth=0, adapter={}, owner=owner, operation=completed)
        await wait_for_status(runtime, "job-1", "completed")
        assert [job.job_id for job in await runtime.ended_jobs(key)] == ["job-1"]

        grant["access"] = "pending"

        with pytest.raises(JobAccessError):
            await lookup(runtime, "job-1", owner=owner, depth=0)
        assert await runtime.list_jobs(owner=owner, depth=0) == []
        assert await runtime.ended_jobs(key) == ()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_an_adapter_save_keeps_the_jobs_status_and_leaves_an_ended_job_alone(tmp_path: Path) -> None:
    """A running job saves its adapter as the job stands, so a saved cancel request stays one; an ended job keeps its own.

    Recovery reads the saved status, so a save that wrote an earlier ``running`` over a cancel request would interrupt
    a job its requester cancelled.
    """
    runtime = await tool_job_runtime(tmp_path)
    cleaning, release = asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    async def cleanup(_job: object) -> BackgroundOutcome | None:
        cleaning.set()
        await release.wait()
        return None

    adapter: dict[str, object] = {"step": "admitted"}
    await start_job(
        runtime,
        "saved",
        tool_name="tool",
        depth=0,
        adapter=adapter,
        owner=job_owner(),
        operation=operation,
        cancel=cleanup,
    )
    try:
        await runtime.request_cancel("saved")
        await asyncio.wait_for(cleaning.wait(), JOB_TEST_TIMEOUT)
        await runtime.save_adapter("saved", step="started")
        saved = (await saved_jobs(tmp_path))["saved"]
        assert (saved.status, saved.adapter) == ("cancel_requested", {"step": "started"})
        release.set()
        await wait_for_status(runtime, "saved", "cancelled")
        await runtime.save_adapter("saved", step="after the end")
        saved = (await saved_jobs(tmp_path))["saved"]
        assert (saved.status, saved.adapter) == ("cancelled", {"step": "started"})
    finally:
        release.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_failed_adapter_save_does_not_publish_its_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a successful save updates the exact mapping owned by the running operation."""
    runtime = await tool_job_runtime(tmp_path)
    adapter = {"step": "admitted"}

    async def operation() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    def fail(_job: dict[str, object], _payload: object) -> None:
        msg = "save failed"
        raise OSError(msg)

    try:
        await start_job(
            runtime,
            "saved",
            tool_name="tool",
            depth=0,
            adapter=adapter,
            owner=job_owner(),
            operation=operation,
        )
        with monkeypatch.context() as patches:
            intercept_job_saves(patches, before=fail)
            with pytest.raises(OSError, match="save failed"):
                await runtime.save_adapter("saved", step="started")
        assert runtime.owns_execution("saved", adapter)
        assert runtime._entries["saved"].job.adapter is adapter
        assert adapter == {"step": "admitted"}

        await runtime.save_adapter("saved", other="kept")
        assert runtime._entries["saved"].job.adapter is adapter
        assert adapter == (await saved_jobs(tmp_path))["saved"].adapter == {"step": "admitted", "other": "kept"}
    finally:
        await runtime.shutdown()


async def _start_done(
    runtime: ToolJobRuntime,
    job_id: str,
    owner: ToolExecutionIdentity,
    value: str = "ok",
) -> None:
    async def done() -> BackgroundOutcome:
        return BackgroundOutcome(
            "completed",
            value,
            result_payload=encode_result_payload(ToolResultPayload(value=value)),
        )

    await start_job(runtime, job_id, tool_name="tool", depth=0, adapter={}, owner=owner, operation=done)
    await wait_for_status(runtime, job_id, "completed")


@asynccontextmanager
async def _job_tools_harness(
    tmp_path: Path,
    *,
    grant: Callable[[runtime_module.BackgroundJob], runtime_module.JobGrant] = lambda _job: "allowed",
) -> AsyncIterator[tuple[ToolJobRuntime, ToolExecutionIdentity, JobTools]]:
    runtime, paths = await tool_job_runtime(tmp_path, grant=grant), _runtime_paths(tmp_path)
    config = Config(
        background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
        agents={"leader": AgentConfig(display_name="Leader")},
    )
    context = _delegate_runtime_context(config, paths)
    assert context.execution_identity is not None
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    try:
        with tool_runtime_context(context):
            yield runtime, context.execution_identity, JobTools(paths)
    finally:
        release_background_tool_jobs(paths, instance)
        await runtime.shutdown()


def test_job_wait_instructions(tmp_path: Path) -> None:
    """Matrix callers are told how to wait without polling, while headless callers must finish in this send."""
    paths = _runtime_paths(tmp_path)
    tools = JobTools(paths)
    assert tools.instructions is not None
    assert 'job(action="wait", job_id=...)' in tools.instructions
    assert "without `wait_timeout` instead of polling" in tools.instructions
    assert JobTools(paths, detached=True).instructions == (
        "Headless workflow jobs run only inside this send; wait or collect before answering."
    )
    description = toolkit_offers(tools, "job").parameters["properties"]["wait_timeout"]["description"]
    assert "newer user message" in description
    assert "unread blocker" in description
    assert "even one sent before the wait" in description


@pytest.mark.asyncio
async def test_job_wait_marks_pending_access_without_output(tmp_path: Path) -> None:
    """The management tool does not disclose an ended job's output until its grant resolves."""
    access: runtime_module.JobGrant = "allowed"
    async with _job_tools_harness(tmp_path, grant=lambda _job: access) as (runtime, owner, tools):
        job_id = "a" * 64
        await _start_done(runtime, job_id, owner, "paid" * 200)
        access = "pending"

        result = await tools.job(action="wait", job_id=job_id)
        assert isinstance(result, str)
        handle = json.loads(result)
        assert (handle["status"], handle["access"], handle["summary"], handle["summary_truncated"]) == (
            "completed",
            "pending",
            None,
            False,
        )
        assert "paid" not in result


@pytest.mark.asyncio
async def test_job_wait_and_cancel_accept_unique_owned_hex_prefix(tmp_path: Path) -> None:
    """Job wait/cancel resolve unique 8+ hex prefixes within this caller's jobs and refuse ambiguity/invalid prefixes."""
    prefix, running_prefix, release = "c6256cac", "f0e1d2c3", asyncio.Event()
    own_first, own_second, foreign_id = (f"{prefix}{d * 56}" for d in ("1", "2", "9"))
    running_id = f"{running_prefix}{'0' * 56}"

    async def slow_op() -> BackgroundOutcome:
        await release.wait()
        return BackgroundOutcome("cancelled")

    async with _job_tools_harness(tmp_path) as (runtime, owner, tools):
        try:
            await _start_done(runtime, own_first, owner)
            await _start_done(runtime, foreign_id, replace(owner, requester_id="@other:example.org"))
            await start_job(runtime, running_id, tool_name="tool", depth=0, adapter={}, owner=owner, operation=slow_op)

            assert await tools.job("wait", job_id=prefix, wait_timeout=0) == "ok"
            assert running_id in str(await tools.job("cancel", job_id=running_prefix))
            for invalid in (prefix[:7], prefix.upper(), "zzzzzzzz"):
                assert "No job with this ID is available" in str(
                    await tools.job("wait", job_id=invalid, wait_timeout=0),
                )

            await _start_done(runtime, own_second, owner)
            ambiguous = str(await tools.job("wait", job_id=prefix, wait_timeout=0))
            assert f'Job ID prefix "{prefix}" matches several jobs in this conversation:' in ambiguous
            assert {own_first in ambiguous, own_second in ambiguous, foreign_id not in ambiguous} == {True}
        finally:
            release.set()


@pytest.mark.asyncio
async def test_prefix_wait_timeout_releases_claim_for_followup_and_collect(tmp_path: Path) -> None:
    """A timed-out prefix wait on a running job releases its claim under the full ID so completion still delivers."""
    prefix, full_id, release = "1234abcd", f"1234abcd{'0' * 56}", asyncio.Event()

    async def running_op() -> BackgroundOutcome:
        await release.wait()
        return BackgroundOutcome(
            "completed",
            "finished",
            result_payload=encode_result_payload(ToolResultPayload(value="finished")),
        )

    async with _job_tools_harness(tmp_path) as (runtime, owner, tools):
        try:
            await start_job(runtime, full_id, tool_name="tool", depth=0, adapter={}, owner=owner, operation=running_op)
            handle = json.loads(await tools.job("wait", job_id=prefix, wait_timeout=0.01))
            assert (handle["job_id"], handle["status"]) == (full_id, "running")
            assert f'job(action="wait", job_id="{full_id}")' in handle["note"]
            assert "omit wait_timeout" in handle["note"]
            assert "follow up here" in handle["note"]
            assert runtime.awaited_job_ids() == frozenset()

            release.set()
            await wait_for_status(runtime, full_id, "completed")
            key = ConversationKey(
                owner.recipient,
                owner.room_id or "",
                owner.resolved_thread_id,
                owner.requester_id or "",
                False,
            )
            assert [job.job_id for job in await runtime.ended_jobs(key)] == [full_id]
            assert await tools.job("wait", job_id=prefix, wait_timeout=0) == "finished"
        finally:
            release.set()


@pytest.mark.asyncio
async def test_job_prefix_resolution_ignores_pending_grant_jobs(tmp_path: Path) -> None:
    """Prefix lookup resolves only allowed-grant jobs; exact-ID wait on pending jobs keeps main's release behavior."""
    pending_ids: set[str] = set()
    runtime = await tool_job_runtime(tmp_path, grant=lambda job: "pending" if job.job_id in pending_ids else "allowed")
    owner, prefix = job_owner(), "feedface"
    allowed_id, pending_id, only_pending_id = f"{prefix}{'1' * 56}", f"{prefix}{'2' * 56}", f"0badf00d{'3' * 56}"
    try:
        for jid in (allowed_id, pending_id, only_pending_id):
            await _start_done(runtime, jid, owner)
        pending_ids.update({pending_id, only_pending_id})

        waited = await runtime.wait(prefix, owner=owner, depth=0, timeout=0)
        assert waited.job.job_id == allowed_id
        assert waited.claim is not None
        await runtime.release_wait(waited.job.job_id, waited.claim)
        with pytest.raises(JobAccessError):
            await runtime.wait("0badf00d", owner=owner, depth=0, timeout=0)
        exact_pending = await runtime.wait(only_pending_id, owner=owner, depth=0, timeout=0)
        assert (exact_pending.job.job_id, exact_pending.claim) == (only_pending_id, None)
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_load_all_scans_without_index_and_returns_jobs_in_id_order(tmp_path: Path) -> None:
    """load_all avoids random secondary-index seeks in SQLite while preserving ID-sorted output."""
    with closing(sqlite3.connect(":memory:")) as database:
        for statement in schema_statements(SQLITE_DIALECT):
            database.execute(statement)
        plan = " | ".join(
            row[-1] for row in database.execute("EXPLAIN QUERY PLAN " + event_journal_tool_jobs._LOAD_ALL_SQL)
        )
    assert "SCAN tool_jobs" in plan, plan
    assert "USING INDEX" not in plan, plan
    assert "USE TEMP B-TREE" not in plan, plan

    runtime = await tool_job_runtime(tmp_path)
    try:
        owner = job_owner()
        for job_id in ("job-c", "job-a", "job-b"):
            await _start_done(runtime, job_id, owner)
    finally:
        await runtime.shutdown()

    journal = tool_job_journal(tmp_path)
    try:
        loaded = await journal.tool_jobs("reader").load_all()
        assert [saved.job_id for saved in loaded] == ["job-a", "job-b", "job-c"]
    finally:
        await journal.close()


@pytest.mark.asyncio
async def test_recover_parses_pending_jobs_in_one_thread_offload_and_surfaces_invalid_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recover() validates all pending saved jobs in a single thread offload while preserving invalid-snapshot errors."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    try:
        for job_id in ("job-1", "job-2", "job-3"):
            await _start_done(runtime, job_id, owner)
    finally:
        await runtime.shutdown()

    parse_offloads: list[int] = []
    real_to_thread = asyncio.to_thread

    async def counting_to_thread(func: object, /, *args: object, **kwargs: object) -> object:
        if func is runtime_module._parse_saved_jobs:
            parse_offloads.append(len(args[0]))
        return await real_to_thread(func, *args, **kwargs)  # type: ignore[arg-type]

    restored = await tool_job_runtime(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "to_thread", counting_to_thread)
            await restored.recover()
        assert parse_offloads == [3]
        for job_id in ("job-1", "job-2", "job-3"):
            assert (await lookup(restored, job_id, owner=owner, depth=0)).status == "completed"
    finally:
        await restored.shutdown()

    corrupted = json.dumps({**asdict((await saved_jobs(tmp_path))["job-2"]), "unexpected_field": 1})
    await write_saved_job(tmp_path, "job-2", corrupted)
    failing = await tool_job_runtime(tmp_path)
    try:
        with pytest.raises(ValueError, match="Invalid tool job snapshot"):
            await failing.recover()
    finally:
        await failing.shutdown()


@pytest.mark.asyncio
async def test_shutdown_skips_saved_terminal_entries_while_retrying_unsaved_terminal_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_shutdown skips already-saved terminal entries without skipping unsaved terminal retries."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    await _start_done(runtime, "saved-done", owner)

    async def waiting() -> BackgroundOutcome:
        await asyncio.Event().wait()
        raise AssertionError

    def fail_cancelled_save(job: dict[str, object], _payload: object) -> None:
        if job["status"] == "cancelled":
            msg = "save failed"
            raise OSError(msg)

    await start_job(runtime, "unsaved-terminal", tool_name="tool", depth=0, adapter={}, owner=owner, operation=waiting)
    with monkeypatch.context() as patch:
        intercept_job_saves(patch, before=fail_cancelled_save)
        with pytest.raises(OSError, match="save failed"):
            await cancel_settled(runtime, "unsaved-terminal", owner=owner, depth=0)

    settled_ids: list[str] = []
    original_settle = runtime._settle

    async def recording_settle(entry: runtime_module._Entry, default: BackgroundOutcome) -> None:
        settled_ids.append(entry.job.job_id)
        await original_settle(entry, default)

    monkeypatch.setattr(runtime, "_settle", recording_settle)
    await runtime.shutdown()

    assert settled_ids == ["unsaved-terminal"]
    assert (await saved_jobs(tmp_path))["unsaved-terminal"].status == "cancelled"


async def _completed() -> BackgroundOutcome:
    return BackgroundOutcome("completed", "ok")


@asynccontextmanager
async def _open_runtime(tmp_path: Path, *, recover: bool = False) -> AsyncIterator[ToolJobRuntime]:
    runtime = await tool_job_runtime(tmp_path)
    try:
        if recover:
            await runtime.recover()
        yield runtime
    finally:
        await runtime.shutdown()


async def _finish_and_ack(
    runtime: ToolJobRuntime,
    job_id: str,
    *,
    owner: ToolExecutionIdentity,
    kind: str = "tool",
    tool_name: str = "tool",
    adapter: dict[str, object] | None = None,
    returned_inline: bool = False,
    ack_adapter: dict[str, object] | None = None,
) -> None:
    await start_job(
        runtime,
        job_id,
        tool_name=tool_name,
        depth=0,
        kind=kind,
        adapter={} if adapter is None else adapter,
        owner=owner,
        operation=_completed,
    )
    waited = await runtime.wait(job_id, owner=owner, depth=0)
    await runtime.acknowledge_wait(job_id, waited.claim, returned_inline=returned_inline, adapter=ack_adapter)


@pytest.mark.asyncio
async def test_current_and_legacy_job_ids_survive_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """New handles use 16 hex characters while both stored formats support lookup and access checks."""
    owner = job_owner()
    current = call_job_id(owner, "run", "new-call")
    legacy = legacy_call_job_id(owner, "run", "old-call")
    assert re.fullmatch(r"[a-f0-9]{16}", current)
    assert current == legacy_call_job_id(owner, "run", "new-call")[:16]
    assert re.fullmatch(r"[a-f0-9]{64}", legacy)

    async with _open_runtime(tmp_path) as runtime:
        await _finish_and_ack(runtime, current, owner=owner)
        await _start_done(runtime, legacy, owner)
    assert set(await saved_jobs(tmp_path)) == {current, legacy}

    monkeypatch.setattr(ToolJobStore, "load_all", AsyncMock(side_effect=AssertionError("Startup read cold snapshots")))
    grant: runtime_module.JobGrant = "allowed"
    restored = await tool_job_runtime(tmp_path, grant=lambda _job: grant)
    try:
        await restored.recover()
        assert restored.retained_job(current) is None  # A consumed job is cold after restart.
        assert restored.retained_job(legacy) is not None
        for job_id in (current, legacy):
            job = await lookup(restored, job_id, owner=owner, depth=0)
            assert job.job_id == json.loads(format_job_handle(job))["job_id"] == job_summary(job)["job_id"] == job_id
            assert describe_job(job, short=True) == f"`{job_id[:8]}` (tool)"
            assert f"`{job_id}` (tool) completed" in _job_notice_text([job], "Collect it.")
            for length in range(8, len(job_id)):
                assert (await lookup(restored, job_id[:length], owner=owner, depth=0)).job_id == job_id

        grant = "pending"
        for job_id in (current, legacy):
            waited = await restored.wait(job_id, owner=owner, depth=0, timeout=0)
            assert (waited.job.job_id, waited.job.result, waited.claim, waited.access_pending) == (
                job_id,
                None,
                None,
                True,
            )
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_recover_skips_cold_jobs_with_lookup_and_reattach_parity(tmp_path: Path) -> None:
    """recover() keeps cold consumed non-workflow jobs out of memory while preserving lookup, prefix, and reattach parity."""
    owner = job_owner()
    cold_list_id, hot_unconsumed_id = "abcdef01" + "0" * 56, "abcdef01" + "1" * 56
    cold_unique_id, workflow_id = "cafebabe" + "4" * 56, "11111111" + "6" * 56
    workflow_node_id, active_id = "22222222" + "7" * 56, "33333333" + "8" * 56
    wf_node_child = asdict(replace(job_child(job_id="wf-deleg-1"), workflow_run_id="wf-run-1"))

    async with _open_runtime(tmp_path) as runtime:
        await _finish_and_ack(runtime, cold_list_id, owner=owner, adapter={"k": 1})
        await _finish_and_ack(runtime, cold_unique_id, owner=owner)
        await start_job(
            runtime,
            hot_unconsumed_id,
            tool_name="tool",
            depth=0,
            adapter={},
            owner=owner,
            operation=_completed,
        )
        await _finish_and_ack(runtime, workflow_id, owner=owner, kind="workflow", tool_name="workflow")
        await _finish_and_ack(
            runtime,
            workflow_node_id,
            owner=owner,
            kind="delegation",
            tool_name="worker",
            adapter={"child": wf_node_child},
        )
        await start_job(runtime, active_id, tool_name="tool", depth=0, adapter={}, owner=owner, operation=_completed)

    await rewrite_saved_job(tmp_path, active_id, status="running", consumed=False)

    async with _open_runtime(tmp_path, recover=True) as restored:
        assert set(restored._entries) == {active_id, hot_unconsumed_id, workflow_id, workflow_node_id}
        assert (restored._job_standing(workflow_id), restored._job_standing(workflow_node_id)) == ("ended", "ended")
        with pytest.raises(ValueError, match=f"{cold_list_id}, {hot_unconsumed_id}"):
            await restored.wait("abcdef01", owner=owner, depth=0, timeout=0)
        assert (await restored.cancel("cafebabe", owner=owner, depth=0)).job_id == cold_unique_id
        assert (await restored.has_job(cold_list_id), await restored.has_job("no-such-job")) == (True, False)
        reattach_kw = {"tool_name": "tool", "depth": 0, "owner": owner, "operation": _completed, "reattach": True}
        with pytest.raises(runtime_module.JobAccessError):
            await restored.start(cold_list_id, adapter={"k": 9}, **reattach_kw)  # type: ignore[arg-type]
        reattached, claim = await restored.start(cold_list_id, adapter={"k": 1}, **reattach_kw)  # type: ignore[arg-type]
        assert (reattached.job_id, claim is not None) == (cold_list_id, True)
        await restored.release_wait(cold_list_id, claim)
        with pytest.raises(ValueError, match="no longer belongs"):
            await restored.acknowledge_wait(cold_unique_id, runtime_module.JobClaim("stale-nonce"))


@pytest.mark.asyncio
async def test_cold_jobs_list_team_visibility_and_carried_receipts_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """list_jobs merges hot + cold with tie-break parity; carried_job_cost and delegation_jobs handle cold promotion."""
    owner = job_owner()
    team_member = replace(owner, agent_name="member", transport_agent_name="team", room_id="!team:test")
    team_caller = replace(owner, agent_name="team", transport_agent_name=None, room_id="!team:test")
    cold_tool_id, hot_unconsumed_id = "abcdef01" + "0" * 56, "abcdef01" + "1" * 56
    cold_team_id, cold_deleg_id, workflow_node_id = "cafebabe" + "4" * 56, "deadbeef" + "5" * 56, "22222222" + "7" * 56
    deleg_adapter = {"child": asdict(job_child(job_id="cold-deleg-1"))}
    wf_node_child = asdict(replace(job_child(job_id="wf-deleg-1"), workflow_run_id="wf-run-1"))

    async with _open_runtime(tmp_path) as runtime:
        await _finish_and_ack(runtime, cold_tool_id, owner=owner)
        await _finish_and_ack(runtime, cold_team_id, owner=team_member)
        await _finish_and_ack(runtime, "other-session", owner=replace(team_member, session_id="other-session"))
        await _finish_and_ack(
            runtime,
            cold_deleg_id,
            owner=owner,
            kind="delegation",
            tool_name="worker",
            adapter=deleg_adapter,
            ack_adapter={JOB_ACKNOWLEDGED_BY_KEY: "run-1"},
        )
        await _finish_and_ack(
            runtime,
            workflow_node_id,
            owner=owner,
            kind="delegation",
            tool_name="worker",
            adapter={"child": wf_node_child},
        )
        await start_job(
            runtime,
            hot_unconsumed_id,
            tool_name="tool",
            depth=0,
            adapter={},
            owner=owner,
            operation=_completed,
        )

    for jid, timestamp in (
        (cold_tool_id, "2026-11-27T12:00:00+00:00"),
        (hot_unconsumed_id, "2026-11-27T07:00:00-05:00"),
        (cold_deleg_id, "2026-11-27T12:00:00.000000Z"),
    ):
        await rewrite_saved_job(tmp_path, jid, updated_at=timestamp)

    async with _open_runtime(tmp_path, recover=True) as restored:
        assert set(restored._entries) == {hot_unconsumed_id, workflow_node_id}
        assert ("team", "!team:test") in restored.ended_rooms()
        expected_order = [cold_tool_id, hot_unconsumed_id, cold_deleg_id]
        assert [j.job_id for j in await restored.list_jobs(owner=owner, depth=0, limit=10)] == expected_order
        assert [j.job_id for j in await restored.list_jobs(owner=owner, depth=0, limit=2, offset=1)] == expected_order[
            1:3
        ]
        assert [j.job_id for j in await restored.list_jobs(owner=team_caller, depth=0)] == [cold_team_id]

        fail_load = AsyncMock(side_effect=AssertionError)
        assert (await carried_job_cost({"empty": {}}, fail_load)).receipts == {}
        fail_load.assert_not_called()
        ran = {"run-1": receipts_metadata({"cold-deleg-1": 0.42})}
        assert (await carried_job_cost(ran, restored.delegation_jobs)).receipts == {"cold-deleg-1": 0.42}

        store_cls = type(restored._store)
        original_load = store_cls.load_by_delegation_ids

        async def promote_mid_await(store: ToolJobStore, ids: object) -> object:
            rows = await original_load(store, ids)  # type: ignore[arg-type]
            _, claim = await restored.start(
                cold_deleg_id,
                tool_name="worker",
                depth=0,
                kind="delegation",
                adapter={**deleg_adapter, JOB_ACKNOWLEDGED_BY_KEY: "run-1"},
                owner=owner,
                operation=_completed,
                reattach=True,
            )
            await restored.release_wait(cold_deleg_id, claim)
            return rows

        with monkeypatch.context() as patch:
            patch.setattr(store_cls, "load_by_delegation_ids", promote_mid_await)
            assert [j.job_id for j in await restored.delegation_jobs(("cold-deleg-1",))] == [cold_deleg_id]
        assert cold_deleg_id in restored._entries


@pytest.mark.asyncio
async def test_listing_pages_past_hidden_cold_rows_without_holding_runtime_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entirely hidden page advances by its raw last row; an in-flight read does not block runtime work."""
    owner = job_owner()
    reading, resume = asyncio.Event(), asyncio.Event()
    async with _open_runtime(tmp_path) as runtime:
        shadow = runtime_module.BackgroundJob(
            "a-shadow",
            runtime._canonical_owner(owner),
            "tool",
            0,
            status="completed",
            consumed=True,
            updated_at="2026-11-27T12:00:00+00:00",
        )
        await runtime._store.accept(shadow.job_id, json.dumps(asdict(shadow)))
        waited = await runtime.wait(shadow.job_id, owner=owner, depth=0)
        assert waited.claim is not None
        runtime.hold_inline(shadow.job_id, waited.claim)
        for n in range(19):
            hidden = asdict(replace(shadow, job_id=f"b-hidden-{n:02}", depth=1))
            if n == 18:
                del hidden["tool_name"]
            await runtime._store.accept(hidden["job_id"], json.dumps(hidden))
        for n in range(22):
            job = replace(shadow, job_id=f"c-visible-{n:02}")
            await runtime._store.accept(job.job_id, json.dumps(asdict(job)))

        load = AsyncMock(wraps=runtime._store.load_listable)

        async def gated_load(_store: ToolJobStore, **kwargs: str | int | None) -> object:
            if not reading.is_set():
                reading.set()
                await resume.wait()
            return await load(**kwargs)

        monkeypatch.setattr(ToolJobStore, "load_listable", gated_load)
        listing = asyncio.create_task(runtime.list_jobs(owner=owner, depth=0, limit=2, offset=1))
        try:
            await asyncio.wait_for(reading.wait(), JOB_TEST_TIMEOUT)
            assert not runtime._lock.locked()
            await start_job(
                runtime,
                "added-during-list",
                tool_name="tool",
                depth=0,
                adapter={},
                owner=owner,
                operation=_completed,
            )
        finally:
            resume.set()
            result = await listing

        assert [job.job_id for job in result] == ["c-visible-01", "c-visible-02"]
        assert load.await_count == 2
        assert load.await_args_list[1].kwargs["after_job_id"] == "b-hidden-18"


@pytest.mark.asyncio
async def test_listing_stops_at_hot_terminal_cutoff(
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retained acknowledged jobs also match the DB query, but must not cause a full scan."""
    owner = job_owner()
    store = journal_store.tool_jobs("runtime")
    await store.take_ownership()
    runtime = ToolJobRuntime(store, grant=lambda _: "allowed", authorize_execution=lambda *_: None, cancel=AsyncMock())
    template = runtime_module.BackgroundJob(
        "hot-017-tied",
        runtime._canonical_owner(owner),
        "tool",
        0,
        status="completed",
        consumed=True,
        updated_at="2026-11-27T12:00:00+00:00",
    )
    hot_ids = [f"hot-{n:03}" for n in range(200)]
    for job_id in hot_ids:
        await store.accept(job_id, json.dumps(asdict(replace(template, job_id=job_id))))
        waited = await runtime.wait(job_id, owner=owner, depth=0)
        await runtime.release_wait(job_id, waited.claim)
    newer = replace(template, job_id="cold-newer", updated_at="2026-11-27T12:00:01+00:00")
    for job in (template, newer, replace(newer, job_id="cold-hidden", depth=1)):
        await store.accept(job.job_id, json.dumps(asdict(job)))

    assert {job.job_id for job in runtime.retained_jobs()} == set(hot_ids)
    load = AsyncMock(wraps=store.load_listable)
    monkeypatch.setattr(ToolJobStore, "load_listable", load)

    page = await runtime.list_jobs(owner=owner, depth=0, limit=20)
    assert [job.job_id for job in page] == ["cold-newer", *hot_ids[:18], "hot-017-tied"]
    assert load.await_count <= 2


@pytest.mark.asyncio
async def test_listing_stops_when_hot_and_cold_outcomes_fill_page(
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mixed full page need not scan the rest of a session for the same requester."""
    owner = job_owner()
    store = journal_store.tool_jobs("runtime")
    await store.take_ownership()
    runtime = ToolJobRuntime(store, grant=lambda _: "allowed", authorize_execution=lambda *_: None, cancel=AsyncMock())
    cold = runtime_module.BackgroundJob(
        "visible-cold",
        runtime._canonical_owner(owner),
        "tool",
        0,
        status="completed",
        consumed=True,
        updated_at="2026-11-27T12:00:00+00:00",
    )
    hot_ids = [f"hot-{n:02}" for n in range(19)]
    for job_id in hot_ids:
        await store.accept(job_id, json.dumps(asdict(replace(cold, job_id=job_id))))
        waited = await runtime.wait(job_id, owner=owner, depth=0)
        await runtime.release_wait(job_id, waited.claim)
    await store.accept(cold.job_id, json.dumps(asdict(cold)))
    hidden = replace(cold, owner=replace(cold.owner, requester_id="@other:test"), updated_at="2026-11-27T11:59:59Z")
    for n in range(200):
        job = replace(hidden, job_id=f"hidden-{n:03}")
        await store.accept(job.job_id, json.dumps(asdict(job)))

    assert {job.job_id for job in runtime.retained_jobs()} == set(hot_ids)
    load = AsyncMock(wraps=store.load_listable)
    monkeypatch.setattr(ToolJobStore, "load_listable", load)

    page = await runtime.list_jobs(owner=owner, depth=0, limit=20)
    assert [job.job_id for job in page] == [*hot_ids, cold.job_id]
    assert load.await_count <= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("read_before_shutdown", [False, True])
async def test_listing_reports_runtime_closed_when_shutdown_overlaps_cold_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read_before_shutdown: bool,
) -> None:
    """An in-flight listing reports closure consistently, whether the journal read lands or not."""
    reading, resume = asyncio.Event(), asyncio.Event()
    async with _open_runtime(tmp_path) as runtime:
        load = AsyncMock(wraps=runtime._store.load_listable)

        async def gated_load(_store: ToolJobStore, **kwargs: str | int | None) -> object:
            rows = await load(**kwargs) if read_before_shutdown else None
            reading.set()
            await resume.wait()
            return rows if rows is not None else await load(**kwargs)

        monkeypatch.setattr(ToolJobStore, "load_listable", gated_load)
        listing = asyncio.create_task(runtime.list_jobs(owner=job_owner(), depth=0))
        try:
            await asyncio.wait_for(reading.wait(), JOB_TEST_TIMEOUT)
            await runtime.shutdown()
        finally:
            resume.set()
            with pytest.raises(JobAccessError, match="Tool job runtime is closed"):
                await listing


@pytest.mark.asyncio
async def test_listing_skips_db_when_active_jobs_fill_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The active-only fast path honors offset, ID ties, and the empty-session guard without reading SQLite."""
    owner = job_owner()
    finish = asyncio.Event()

    async def running() -> BackgroundOutcome:
        await finish.wait()
        return await _completed()

    async with _open_runtime(tmp_path) as runtime:
        for jid in ("b", "a"):
            await start_job(runtime, jid, tool_name="tool", depth=0, adapter={}, owner=owner, operation=running)
            backdate_job(runtime, jid, datetime(2026, 11, 27, tzinfo=UTC))
        load = AsyncMock(side_effect=AssertionError("active page must not read SQLite"))
        monkeypatch.setattr(ToolJobStore, "load_listable", load)
        assert [job.job_id for job in await runtime.list_jobs(owner=owner, depth=0, limit=1, offset=1)] == ["b"]
        assert await runtime.list_jobs(owner=replace(owner, session_id=None), depth=0) == []
        load.assert_not_awaited()


@pytest.mark.asyncio
async def test_cold_job_expiry_and_ended_rooms_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cold inline/ended jobs honor retention cutoffs and refresh ended_rooms even when deletion is cancelled."""
    cold_owner, cancel_owner = replace(job_owner(), room_id="!cold:test"), replace(job_owner(), room_id="!cancel:test")
    cold_unique_id, cold_inline_id, cold_cancel_id = "beefcafe" + "2" * 56, "feedface" + "3" * 56, "deadc0de" + "4" * 56

    async with _open_runtime(tmp_path) as runtime:
        await _finish_and_ack(runtime, cold_unique_id, owner=cold_owner)
        await _finish_and_ack(runtime, cold_inline_id, owner=cold_owner, returned_inline=True)
        await _finish_and_ack(runtime, cold_cancel_id, owner=cancel_owner)

    now = datetime.now(UTC)
    for jid in (cold_inline_id, cold_unique_id, cold_cancel_id):
        await rewrite_saved_job(tmp_path, jid, updated_at=(now - timedelta(days=2)).isoformat())

    async with _open_runtime(tmp_path, recover=True) as restored:
        assert restored._entries == {}
        assert {("parent", "!cold:test"), ("parent", "!cancel:test")} <= restored.ended_rooms()
        assert [j.job_id for j in await restored.list_jobs(owner=cold_owner, depth=0)] == [cold_unique_id]
        with pytest.raises(runtime_module.JobUnavailableError):
            await restored.cancel("feedface", owner=cold_owner, depth=0)

        always_finished = AsyncMock(return_value=True)
        expired = await restored.expire_ended(now=now, source_finished=always_finished)
        assert [j.job_id for j in expired] == [cold_inline_id]
        assert ("parent", "!cold:test") in restored.ended_rooms()

        store_cls = type(restored._store)
        original_delete = store_cls.delete
        expire_task: asyncio.Task[list[runtime_module.BackgroundJob]] | None = None

        async def cancelling_delete(store: ToolJobStore, job_id: str) -> None:
            if job_id == cold_cancel_id and expire_task is not None:
                expire_task.cancel()
            await original_delete(store, job_id)

        with monkeypatch.context() as patch:
            patch.setattr(store_cls, "delete", cancelling_delete)
            expire_task = asyncio.create_task(
                restored.expire_ended(now=now + timedelta(days=29), source_finished=always_finished),
            )
            with pytest.raises(asyncio.CancelledError):
                await expire_task
        assert cold_cancel_id not in await saved_jobs(tmp_path)
        assert ("parent", "!cancel:test") not in restored.ended_rooms()

        await restored.expire_ended(now=now + timedelta(days=29), source_finished=always_finished)
        assert ("parent", "!cold:test") not in restored.ended_rooms()


@pytest.mark.asyncio
async def test_start_avoids_redundant_load_by_id_reads_on_new_admissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Brand-new admissions skip load_by_id for both reattach modes, reading only on cold reattach."""
    owner = job_owner()
    cold_id = "aaaa1111" + "0" * 56

    async with _open_runtime(tmp_path) as runtime:
        await _finish_and_ack(runtime, cold_id, owner=owner, adapter={"k": 1})

    async with _open_runtime(tmp_path, recover=True) as restored:
        assert restored._entries == {}
        reads: list[str] = []
        store_cls = type(restored._store)
        original_load_by_id = store_cls.load_by_id

        async def tracked_load_by_id(store: ToolJobStore, job_id: str, *, cold_only: bool = False) -> object:
            reads.append(job_id)
            return await original_load_by_id(store, job_id, cold_only=cold_only)

        monkeypatch.setattr(store_cls, "load_by_id", tracked_load_by_id)
        start_kw = {"tool_name": "tool", "depth": 0, "owner": owner, "operation": _completed}

        _, claim_new = await restored.start("brand-new-1", adapter={}, **start_kw)  # type: ignore[arg-type]
        assert reads == []
        await restored.release_wait("brand-new-1", claim_new)

        with pytest.raises(ValueError, match="already exists"):
            await restored.start(cold_id, adapter={"k": 1}, **start_kw)  # type: ignore[arg-type]
        assert reads == []

        _, claim_reattach_new = await restored.start(
            "brand-new-2",
            adapter={},
            reattach=True,
            **start_kw,  # type: ignore[arg-type]
        )
        assert reads == []
        await restored.release_wait("brand-new-2", claim_reattach_new)

        reattached, claim_cold = await restored.start(
            cold_id,
            adapter={"k": 1},
            reattach=True,
            **start_kw,  # type: ignore[arg-type]
        )
        assert (reattached.job_id, claim_cold is not None, reads) == (cold_id, True, [cold_id])
        await restored.release_wait(cold_id, claim_cold)


@pytest.mark.asyncio
async def test_cold_reattach_handles_pending_grant_wrong_owner_and_operation_mismatch(tmp_path: Path) -> None:
    """Cold reattach returns claim=None on pending grant and rejects foreign owners, denied grants, or mismatched ops."""
    owner = job_owner()
    other_owner = replace(owner, requester_id="@other:test")
    cold_id = "bbbb2222" + "0" * 56

    async with _open_runtime(tmp_path) as runtime:
        await _finish_and_ack(runtime, cold_id, owner=owner, adapter={"k": 1})

    grant: dict[str, runtime_module.JobGrant] = {"access": "allowed"}
    wait = AsyncMock(side_effect=AssertionError("An accepted job must not wait for membership"))
    restored = await tool_job_runtime(tmp_path, grant=lambda _job: grant["access"], wait_for_membership=wait)
    try:
        await restored.recover()
        assert restored._entries == {}
        base_kw = {"tool_name": "tool", "depth": 0, "operation": _completed, "reattach": True}

        with pytest.raises(runtime_module.JobUnavailableError):
            await restored.start(cold_id, adapter={"k": 1}, owner=other_owner, **base_kw)  # type: ignore[arg-type]
        with pytest.raises(JobAccessError):
            await restored.start(cold_id, adapter={"k": 2}, owner=owner, **base_kw)  # type: ignore[arg-type]

        grant["access"] = "pending"
        with capture_logs() as logs:
            reattached, claim = await restored.start(cold_id, adapter={"k": 1}, owner=owner, **base_kw)  # type: ignore[arg-type]
        assert (reattached.job_id, claim, reattached.result, cold_id in restored._entries) == (
            cold_id,
            None,
            None,
            False,
        )
        assert not any(entry.get("event") == "Refused tool-job admission" for entry in logs)
        with pytest.raises(JobAccessError, match="not available"):
            await restored.start(
                cold_id,
                tool_name="tool",
                depth=0,
                operation=_completed,
                adapter={"k": 1},
                owner=owner,
            )
        wait.assert_not_awaited()

        grant["access"] = "denied"
        with pytest.raises(runtime_module.JobUnavailableError):
            await restored.start(cold_id, adapter={"k": 1}, owner=owner, **base_kw)  # type: ignore[arg-type]
        assert restored._entries == {}
    finally:
        await restored.shutdown()

"""Live progress that a running job's tool reports, read by the agent through the job's summary."""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest

from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS, ToolTracePreviewLimits
from mindroom.egress_broker.tokens import TokenSigner, WorkerClaims
from mindroom.llm.events import ReportedCall
from mindroom.redaction import REDACTED, REDACTION_FAILED, redact_sensitive_text
from mindroom.tool_jobs.runtime import BackgroundJob, BackgroundOutcome, format_job_handle, job_summary
from mindroom.tool_system import progress as progress_module
from mindroom.tool_system.events import (
    _format_tool_result_preview,
    format_tool_completed_event,
    serialize_tool_trace_entry,
)
from mindroom.tool_system.progress import report_tool_progress, tool_progress_reporter
from tests.tool_job_helpers import job_owner, tool_job_runtime, wait_for_status

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


async def _until_progress(runtime: ToolJobRuntime, owner: ToolExecutionIdentity, expected: str) -> dict[str, object]:
    for _ in range(200):
        jobs = await runtime.list_jobs(owner=owner, depth=0)
        summary = job_summary(jobs[0])
        if summary.get("progress") == expected:
            return summary
        await asyncio.sleep(0.01)
    raise AssertionError(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("save_outcome", [True, False], ids=["saved", "unsaved"])
async def test_a_running_job_shows_the_latest_progress_its_tool_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    save_outcome: bool,
) -> None:
    """Progress from the loop or a thread replaces the last report, and settlement discards it even if not saved."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        report_tool_progress("compiling 1/2")
        await asyncio.to_thread(report_tool_progress, "compiling 2/2")
        await finish.wait()
        return BackgroundOutcome("completed", "built")

    try:
        await runtime.start("job-1", tool_name="make", depth=0, adapter={}, owner=owner, operation=operation)
        summary = await _until_progress(runtime, owner, "compiling 2/2")
        assert summary["status"] == "running"

        with monkeypatch.context() as patch:
            if not save_outcome:
                patch.setattr(type(runtime._store), "save", AsyncMock(side_effect=OSError("cannot save outcome")))
            finish.set()
            await asyncio.wait_for(wait_for_status(runtime, "job-1", "completed"), timeout=5)
        assert runtime._entries["job-1"].saved is save_outcome
        assert runtime._entries["job-1"].progress is None
        ended = job_summary((await runtime.list_jobs(owner=owner, depth=0))[0])
        assert "progress" not in ended
        assert ended["summary"] == "built"
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_a_job_also_reports_its_progress_to_the_call_that_started_it(tmp_path: Path) -> None:
    """While a call waits for its job, the progress the job's tool reports reaches the call's listener too."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    finish = asyncio.Event()
    reported = asyncio.Event()
    seen: list[str] = []

    async def operation() -> BackgroundOutcome:
        report_tool_progress("compiling 1/2")
        await asyncio.to_thread(report_tool_progress, "compiling 2/2")
        reported.set()
        await finish.wait()
        return BackgroundOutcome("completed", "built")

    try:
        with tool_progress_reporter(seen.append):
            await runtime.start("job-1", tool_name="make", depth=0, adapter={}, owner=owner, operation=operation)
        await asyncio.wait_for(reported.wait(), timeout=5)
        assert seen == ["compiling 1/2", "compiling 2/2"]
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_flooded_job_progress_is_only_redacted_for_listed_jobs_or_a_wait_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ingestion does no redaction; the returned page and timed-out wait mask the latest reports off the loop."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    start = asyncio.Event()
    finish = asyncio.Event()
    reported = asyncio.Event()
    ready: set[str] = set()
    scans: list[tuple[str, int]] = []
    prefix = "password=" + "x" * 10_000 + "\n"

    def record_scan(text: str) -> str:
        scans.append((text, threading.get_ident()))
        return redact_sensitive_text(text)

    async def operation(job_id: str) -> BackgroundOutcome:
        await start.wait()
        loop = asyncio.get_running_loop()
        with patch.object(loop, "call_soon_threadsafe", wraps=loop.call_soon_threadsafe) as schedule:
            for index in range(100):
                report_tool_progress(f"{prefix}{job_id}: step {index}")
        schedule.assert_not_called()
        ready.add(job_id)
        if len(ready) == 2:
            reported.set()
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        monkeypatch.setattr(progress_module, "redact_sensitive_text", record_scan)
        for job_id in ("job-1", "job-2"):
            await runtime.start(
                job_id,
                tool_name="make",
                depth=0,
                adapter={},
                owner=owner,
                operation=partial(operation, job_id),
            )
        start.set()
        await asyncio.wait_for(reported.wait(), timeout=5)
        assert ready == {"job-1", "job-2"}
        assert not scans

        [job] = await runtime.list_jobs(owner=owner, depth=0, limit=1)
        expected = f"password={REDACTED}\n{job.job_id}: step 99"
        assert job.progress == expected
        assert len(scans) == 1
        waited = await runtime.wait(job.job_id, owner=owner, depth=0, timeout=0)
        assert waited.claim is None
        assert waited.job.progress == expected
        assert [raw for raw, _ in scans] == [f"{prefix}{job.job_id}: step 99"] * 2
        assert all(thread != threading.get_ident() for _, thread in scans)
    finally:
        start.set()
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("x" * 2000 + "tail", "x" * 1996 + "tail", id="job-tail"),
        pytest.param("x" * (REDACTION_MAX_TEXT_INPUT_CHARS + 1), REDACTION_FAILED, id="above-redaction-limit"),
    ],
)
async def test_running_job_keeps_only_a_safe_progress_tail(tmp_path: Path, text: str, expected: str) -> None:
    """A running job must not display uninspectable text or a credential detached from its label."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    finish = asyncio.Event()
    reported = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        report_tool_progress(text)
        reported.set()
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        await runtime.start("job-1", tool_name="make", depth=0, adapter={}, owner=owner, operation=operation)
        await asyncio.wait_for(reported.wait(), timeout=5)
        [job] = await runtime.list_jobs(owner=owner, depth=0)
        assert job.progress == job_summary(job)["progress"] == expected
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_running_job_masks_a_broker_proxy_url_before_capping_progress(tmp_path: Path) -> None:
    """Neither the job handle nor its Matrix preview keeps a credential that crossed the progress cut."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    finish = asyncio.Event()
    reported = asyncio.Event()
    claims = WorkerClaims(
        worker_key="worker-alice",
        worker_scope="user",
        routing_agent_name="parent",
        tenant_id=None,
        account_id=None,
        channel="matrix",
        agent_name="parent",
        requester_id="@alice:test",
    )
    token = TokenSigner(b"k" * 32).mint(claims, now=1000)
    tail = "\n" + "building... " * 150 + "waiting"
    text = f"Proxy: http://{token}:mindroom@127.0.0.1:8080{tail}"
    token_start = text.index(token)
    assert token_start + len("mrb1.") < len(text) - 2000 < token_start + token.rindex(".")
    expected = f"Proxy: http://***@127.0.0.1:8080{tail}"

    async def operation() -> BackgroundOutcome:
        report_tool_progress(text)
        reported.set()
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        await runtime.start("job-1", tool_name="shell", depth=0, adapter={}, owner=owner, operation=operation)
        await asyncio.wait_for(reported.wait(), timeout=5)
        [job] = await runtime.list_jobs(owner=owner, depth=0)
        assert job.progress == job_summary(job)["progress"] == expected
        handle = format_job_handle(job)
        assert json.loads(handle)["progress"] == expected
        preview, truncated = _format_tool_result_preview(handle)
        assert not truncated
        assert json.loads(preview)["progress"] == expected
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.parametrize(
    ("progress_size", "preview_limits", "note_fits"),
    [
        (1800, ToolTracePreviewLimits(), False),
        (0, ToolTracePreviewLimits(max_result_chars=200), False),
        (0, ToolTracePreviewLimits(), True),
    ],
    ids=["long-progress", "small-cap", "full-handle-fits"],
)
def test_saved_trace_keeps_a_parseable_wait_handle(
    progress_size: int,
    preview_limits: ToolTracePreviewLimits,
    note_fits: bool,
) -> None:
    """Drop the wait note from the trace only when it would crowd out an otherwise fitting handle."""
    job = BackgroundJob(
        "0123456789abcdef",
        job_owner(),
        "shell",
        depth=0,
        progress="x" * progress_size if progress_size else None,
    )
    handle = format_job_handle(job, wait_guidance=True)
    assert f'job(action="wait", job_id="{job.job_id}")' in json.loads(handle)["note"]
    call = ReportedCall("call", "shell", {}, result=handle)
    trace = format_tool_completed_event(call, preview_limits=preview_limits)
    saved = serialize_tool_trace_entry(trace)

    preview = saved["result_preview"]
    assert isinstance(preview, str)
    assert len(preview) <= preview_limits.max_result_chars
    assert json.loads(preview) == json.loads(format_job_handle(job, wait_guidance=note_fits))
    assert saved.get("truncated", False) is not note_fits


def test_oversized_result_with_an_unrelated_note_uses_ordinary_preview_truncation() -> None:
    """Only the wait guidance can be dropped to fit an oversized result."""
    result = json.dumps(
        {
            "job_id": "0123456789abcdef",
            "tool": "build",
            "status": "running",
            "note": "The build is running tests. " * 12,
        },
    )
    limits = ToolTracePreviewLimits(max_result_chars=200)
    expected = f"{result[: limits.max_result_chars - 1]}…"
    assert _format_tool_result_preview(result, preview_limits=limits) == (expected, True)


def test_progress_outside_a_job_is_ignored() -> None:
    """A tool that reports progress while nothing listens keeps running."""
    report_tool_progress("nobody listens")


@pytest.mark.asyncio
async def test_a_report_after_the_tool_returned_does_not_change_the_job(tmp_path: Path) -> None:
    """A thread that outlives its tool call cannot attach progress to the settled job or reorder it."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    tool_context: list[contextvars.Context] = []

    async def operation() -> BackgroundOutcome:
        tool_context.append(contextvars.copy_context())
        return BackgroundOutcome("completed", "done")

    try:
        await runtime.start("job-1", tool_name="make", depth=0, adapter={}, owner=owner, operation=operation)
        await wait_for_status(runtime, "job-1", "completed")
        settled = (await runtime.list_jobs(owner=owner, depth=0))[0]

        await asyncio.to_thread(tool_context[0].run, report_tool_progress, "late")
        await asyncio.sleep(0)

        job = (await runtime.list_jobs(owner=owner, depth=0))[0]
        assert job == settled
        assert job.progress is None
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_progress_is_never_saved_with_the_job(tmp_path: Path) -> None:
    """Progress is live state: a saved snapshot of a running job carries none."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        report_tool_progress("step 1")
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        await runtime.start("job-1", tool_name="make", depth=0, adapter={}, owner=owner, operation=operation)
        await _until_progress(runtime, owner, "step 1")
        await runtime.set_awaiting_approval("job-1", awaiting=True)

        [saved] = await runtime._store.load_all()
        assert json.loads(saved.job_json)["status"] == "awaiting_approval"
        assert json.loads(saved.job_json).get("progress") is None
        assert job_summary((await runtime.list_jobs(owner=owner, depth=0))[0])["progress"] == "step 1"
    finally:
        finish.set()
        await runtime.shutdown()

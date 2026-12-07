"""Live progress that a running job's tool reports, read by the agent through the job's summary."""

from __future__ import annotations

import asyncio
import contextvars
import json
from typing import TYPE_CHECKING

import pytest

from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.egress_broker.tokens import TokenSigner, WorkerClaims
from mindroom.redaction import REDACTED, REDACTION_FAILED
from mindroom.tool_jobs.runtime import BackgroundOutcome, format_job_handle, job_summary
from mindroom.tool_system.events import _format_tool_result_preview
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
async def test_a_running_job_shows_the_latest_progress_its_tool_reported(tmp_path: Path) -> None:
    """Progress reported on the loop or from a worker thread replaces the last one while the job runs."""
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

        finish.set()
        await wait_for_status(runtime, "job-1", "completed")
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
async def test_a_wait_that_times_out_returns_the_running_jobs_progress(tmp_path: Path) -> None:
    """The handle a timed-out wait returns carries the latest progress, so the agent can check on the job."""
    runtime = await tool_job_runtime(tmp_path)
    owner = job_owner()
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        report_tool_progress("step 3 of 9")
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        await runtime.start("job-1", tool_name="make", depth=0, adapter={}, owner=owner, operation=operation)
        await _until_progress(runtime, owner, "step 3 of 9")
        waited = await runtime.wait("job-1", owner=owner, depth=0, timeout=0.01)

        assert waited.claim is None
        assert job_summary(waited.job)["progress"] == "step 3 of 9"
    finally:
        finish.set()
        await runtime.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("x" * 2000 + "tail", "x" * 1996 + "tail", id="job-tail"),
        pytest.param("password=" + "x" * 10_000 + "\nready", f"password={REDACTED}\nready", id="credential"),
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
        asyncio.get_running_loop().call_soon(reported.set)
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
        asyncio.get_running_loop().call_soon(reported.set)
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

"""One conversation-scoped management function for all managed tool jobs."""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, Any, Literal

from pydantic import StrictInt  # noqa: TC002 - Runtime tool argument validation.

from mindroom.active_runs import pause_current_active_run
from mindroom.delegation.lifecycle import running_child_job_turn, running_child_run
from mindroom.delegation.state import child_execution_identity
from mindroom.tool_jobs.consumption import (
    StagedConsumptions,
    job_failure_text,
    job_outcome,
)
from mindroom.tool_jobs.control import waiting_on_jobs
from mindroom.tool_jobs.conversation import current_approval_wait_timeout, current_ended_jobs
from mindroom.tool_jobs.detached import DetachedJobTurn, current_detached_job_turn
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.notices import has_unnoticed_endings, unnoticed_ended_jobs
from mindroom.tool_jobs.runtime import (
    JobAccessError,
    JobUnavailableError,
    describe_job,
    format_job_handle,
    job_summary,
    validate_job_list_bounds,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.output_files import (
    ToolOutputFileHandled,
    active_tool_output_file_request,
    finalize_tool_output_file,
    output_delivery_succeeded,
)
from mindroom.tool_system.runtime_context import current_execution_identity
from mindroom.tool_system.tool_function import ToolReceiptText, ToolValue
from mindroom.tool_system.toolkits import configure_toolkit_functions

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.tool_jobs.consumption import PreparedConsumption
    from mindroom.tool_jobs.runtime import BackgroundJob, JobClaim, ToolJobRuntime
    from mindroom.tool_system.output_files import ToolOutputFilePolicy
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["JobTools", "is_job_function"]

_NO_ENDINGS = "No ended background jobs."

# One answer for every reason, so a caller never learns whether a job of another conversation or caller exists.
_UNAVAILABLE = (
    "No job with this ID is available to you in this conversation. The ID may be wrong or incomplete, the job may "
    "have been deleted after its retention period, it may belong to another conversation or caller, or your access "
    'to it may have changed. Call job(action="list") to see the jobs you can access.'
)


def is_job_function(function: ToolFunction) -> bool:
    """Recognize the reserved implementation through its validation and output wrappers, never a same-named plugin."""
    entrypoint = inspect.unwrap(function.entrypoint)
    return (
        inspect.ismethod(entrypoint)
        and isinstance(entrypoint.__self__, JobTools)
        and entrypoint.__func__ is JobTools.job
    )


def _finalized_output(result: object) -> tuple[object, bool]:
    """Apply the active output-file policy and report whether delivery succeeded."""
    if (request := active_tool_output_file_request()) is None:
        return result, True
    finalized = finalize_tool_output_file(request, result)
    return ToolOutputFileHandled(finalized), output_delivery_succeeded(result, finalized)


async def _finish_staged_result(staging: StagedConsumptions, result: object) -> object:
    finalized, delivered = _finalized_output(result)
    await (staging.commit() if delivered else staging.release())
    return finalized


def _render_collected(
    entries: Sequence[tuple[BackgroundJob, int | None]],
    prepared: Sequence[PreparedConsumption],
) -> str | ToolValue:
    sections: list[str] = []
    collected: list[ToolValue] = []
    for job, index in entries:
        if index is None:
            sections.append(f"{describe_job(job)} {job.status}: its result could not be read now")
            continue
        item = prepared[index]
        value = item.value
        if isinstance(value, ToolValue):
            collected.append(value)
            value = value.content
        detail = value or "" if job.status == "completed" else job_failure_text(value, item.payload)
        sections.append(f"{describe_job(job)} {job.status}:\n{detail}".rstrip())
    content = "\n\n".join(sections)
    images = tuple(item for result in collected for item in result.images)
    audios = tuple(item for result in collected for item in result.audios)
    videos = tuple(item for result in collected for item in result.videos)
    files = tuple(item for result in collected for item in result.files)
    if images or audios or videos or files:
        return ToolValue(content=content, images=images, audios=audios, videos=videos, files=files)
    return content


async def _claimed_result(runtime: ToolJobRuntime, job: BackgroundJob, claim: JobClaim) -> Any:  # noqa: ANN401 - Tool value.
    """Return a completed job's outcome as this call's own result; every other outcome returns a failed ToolOutcome.

    The call that started the job fails the same way (``job_outcome``).
    """
    staging = StagedConsumptions()
    try:
        await staging.stage(runtime, job, claim)
        (prepared,) = staging.prepare_values()
        return await _finish_staged_result(staging, job_outcome(job, prepared.value, prepared.payload))
    except BaseException:
        await staging.release()
        raise


async def _collect(runtime: ToolJobRuntime, owner: ToolExecutionIdentity, depth: int) -> Any:  # noqa: ANN401 - Tool value.
    """Return every ended, unacknowledged job of this caller with its result, acknowledging each once this call saves."""
    entries: list[tuple[BackgroundJob, int | None]] = []
    staging = StagedConsumptions()
    try:
        for job in await current_ended_jobs():
            try:
                waited = await runtime.wait(job.job_id, owner=owner, depth=depth, timeout=0)
            except JobAccessError:
                # A team member collects only its own jobs; the team collects them all.
                continue
            if waited.claim is None:
                # Another caller is reading this outcome now.
                continue
            try:
                index = await staging.stage(runtime, waited.job, waited.claim)
            except ValueError:
                # Unavailable or undecodable; its claim is released, so a later collect reads it, and the others arrive now.
                entries.append((job, None))
                continue
            entries.append((job, index))
        if not entries:
            return _NO_ENDINGS
        # All awaits are finished; merge live session state synchronously before finalizing output and committing.
        result = _render_collected(entries, staging.prepare_values())
        return await _finish_staged_result(staging, result)
    except BaseException:
        await staging.release()
        raise


def _job_runtime(
    paths: RuntimePaths,
    owner: ToolExecutionIdentity | None,
    *,
    depth: int = 0,
) -> DetachedJobTurn | ToolJobRuntime | None:
    if (turn := current_detached_job_turn(paths, owner, depth=depth)) is not None:
        return turn
    if depth:
        lead = running_child_job_turn()
        return lead.runtime if lead is not None and lead.child.depth == depth else None
    return get_background_runtime(paths) if owner is not None and owner.channel == "matrix" else None


async def _wait(
    runtime: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    turn: DetachedJobTurn | None,
    depth: int,
    job_id: str,
    wait_timeout: float | None,
    after_revision: int | None,
) -> object:
    observation = running_child_run() if depth else None
    steering = None if observation is None else observation.steering
    with waiting_on_jobs():
        waited = await runtime.wait(
            job_id,
            owner=owner,
            depth=depth,
            timeout=wait_timeout,
            after_revision=after_revision,
            approval_timeout=current_approval_wait_timeout(),
            pause_on_human_wait=pause_current_active_run,
            release=turn.released if turn is not None else None if steering is None else steering.released,
            has_unnoticed_endings=turn.session.has_unnoticed
            if turn is not None
            else has_unnoticed_endings
            if depth
            else None,
            room_endings=unnoticed_ended_jobs
            if not depth and turn is None and owner.agent_name == owner.recipient
            else None,
        )
    if waited.claim is not None:
        return await _claimed_result(runtime, waited.job, waited.claim)
    return ToolReceiptText(waited.handle())


async def _cancel(
    runtime: ToolJobRuntime,
    owner: ToolExecutionIdentity,
    turn: DetachedJobTurn | None,
    depth: int,
    job_id: str,
) -> object:
    session = None if turn is None else turn.session
    reserved: tuple[BackgroundJob, ...] = ()
    delivered = False

    async def reserve_cancel(job: BackgroundJob) -> None:
        nonlocal reserved
        assert session is not None
        reserved = session.reserve_notices((job,))

    try:
        result = format_job_handle(
            await runtime.cancel(
                job_id,
                owner=owner,
                depth=depth,
                drain=session is not None,
                before_cancel=None if session is None else reserve_cancel,
            ),
        )
        receipt = ToolReceiptText(result)
        if reserved:
            finalized, delivered = _finalized_output(receipt)
            return finalized
        return receipt
    finally:
        if session is not None:
            session.finish_notices(reserved, delivered=delivered)


def _validate_progress_cursor(action: str, revision: int | None) -> None:
    if revision is None:
        return
    if action != "wait":
        msg = 'after_revision is only valid for action="wait".'
        raise ValueError(msg)
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        msg = "after_revision must be a nonnegative integer."
        raise ValueError(msg)


class JobTools(Toolkit):
    """Discover and manage jobs belonging to the exact caller and conversation."""

    def __init__(self, runtime_paths: RuntimePaths, *, detached: bool = False, depth: int = 0) -> None:
        self._runtime_paths = runtime_paths
        self._depth = depth
        super().__init__(
            name="job",
            tools=[self.job],
            instructions=(
                "Headless workflow jobs run only inside this send; wait or collect before answering."
                if detached
                else "Tools with `background_after` accept an optional wait time in seconds before continuing as background "
                "jobs without cancelling: omit/null waits until completion or a newer message you answer (or the "
                "tool's default cap), 0 backgrounds immediately and returns a job handle. Manage jobs with `job`. "
                'If you need a result before answering, call `job(action="wait", job_id=...)` without `wait_timeout` '
                "instead of polling." + (" Your subagents run only while your turn is active." if depth else "")
            ),
        )

    @staticmethod
    def build(
        offered: Collection[str],
        runtime_paths: RuntimePaths,
        owner: ToolExecutionIdentity | None,
        *,
        depth: int,
        enabled: bool,
        output_file_policy: ToolOutputFilePolicy | None = None,
    ) -> Toolkit | None:
        """Build job controls for an authorized Matrix caller or headless lead.

        ``offered`` names the functions the caller's other toolkits offer, none of which may be ``job``.
        """
        available = _job_runtime(runtime_paths, owner, depth=depth)
        if not enabled or available is None:
            return None
        if "job" in offered:
            msg = "Tool function name job is reserved for managed job controls"
            raise ValueError(msg)
        return configure_toolkit_functions(
            JobTools(runtime_paths, detached=isinstance(available, DetachedJobTurn), depth=depth),
            output_files=output_file_policy,
        )

    async def job(  # noqa: PLR0911 - Each public action returns its own result.
        self,
        action: Literal["list", "wait", "cancel", "collect"],
        job_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
        wait_timeout: float | None = None,
        after_revision: StrictInt | None = None,
    ) -> Any:  # noqa: ANN401 - Preserve the original tool result type.
        """Discover, wait for, or cancel this caller's managed background jobs (and member jobs when answering as a team).

        Args:
            action: Operation; list reports status, saved summaries, and the latest progress of running work; wait
                retrieves the stored result or, when it times out, the job's progress; cancel requests an asynchronous
                stop (the next notice reports how a work job ended); collect returns and acknowledges ended work job
                results, not service jobs. Check a service by ID with wait and wait_timeout=0.
            job_id: Job ID (or a unique prefix of at least 8 hex characters), required for wait and cancel.
            limit: Maximum number of jobs to list, from 1 to 100; active jobs first.
            offset: Number of accessible jobs to skip, at least zero.
            wait_timeout: Seconds to wait; omit `wait_timeout` (null) to wait until completion instead of polling.
                A newer user message, an unread blocker from that job (even one sent before the wait), or an
                unreported job ending can wake you.
                A subagent also wakes when steered or when any of its children sends a blocker.
                Use 0 to check immediately.
            after_revision: Workflow wait only. Wake when a node settles after this nonnegative progress revision,
                or return the result if the job ends. Use the last progress_revision from a job handle or list.

        Returns:
            Scoped job summaries, the original result, or an error message.

        """
        # The jobs the running call's caller started in its conversation, as its identity names them.
        depth = self._depth
        lead = running_child_job_turn() if depth else None
        owner = child_execution_identity(lead.child) if lead is not None else current_execution_identity()
        available = _job_runtime(self._runtime_paths, owner, depth=depth)
        if owner is None or available is None:
            return "Job controls require a managed conversation."
        if isinstance(available, DetachedJobTurn):
            turn, runtime = available, available.session.runtime
        else:
            turn, runtime = None, available
        try:
            _validate_progress_cursor(action, after_revision)
            if action == "list":
                if runtime is None:
                    validate_job_list_bounds(limit, offset)
                    return "[]"
                jobs = await runtime.list_jobs(owner=owner, depth=depth, limit=limit, offset=offset)
                return json.dumps([job_summary(job) for job in jobs])
            if action == "collect":
                return _NO_ENDINGS if runtime is None else await _collect(runtime, owner, depth)
            if job_id is None or runtime is None:
                return "job_id is required for this action." if job_id is None else _UNAVAILABLE
            if action == "wait":
                return await _wait(runtime, owner, turn, depth, job_id, wait_timeout, after_revision)
            return await _cancel(runtime, owner, turn, depth, job_id)
        except JobUnavailableError:
            return _UNAVAILABLE
        except ValueError as error:
            # Invalid limits, offsets, or wait budgets are the model's to correct.
            return str(error)

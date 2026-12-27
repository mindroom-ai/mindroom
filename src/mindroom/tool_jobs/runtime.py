"""Durable execution ownership, interruptible waits, and result consumption for application tool jobs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack, asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict
from uuid import uuid4
from weakref import WeakValueDictionary

from mindroom.active_runs import without_active_run
from mindroom.agent_cli.shell_contract import is_shell_command
from mindroom.ai_runtime import queued_message_signal_context
from mindroom.approval.receipt_readers import without_approval_receipt
from mindroom.background_tasks import (
    run_blocking_until_complete,
    run_coroutine_until_complete,
    wait_for_future_until_complete,
)
from mindroom.delegation.parent_updates import (
    PARENT_CHANNEL_KEY,
    can_wake_for_blocker,
    grant_parent_attachments,
    has_unseen_blocker,
    mark_blocker_woke,
    mark_delivered,
    parse_parent_channel,
    record_parent_update,
    serialize_parent_channel,
    undelivered_updates,
)
from mindroom.delegation.state import PARENT_DELEGATION_ID_KEY
from mindroom.delegation.steering import find_steering_channel
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.approval_calls import JOB_ENDED_REASON, REPLY_STOPPED_REASON
from mindroom.event_journal.models import FOLLOW_UP_ID_PREFIX, WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX
from mindroom.event_journal.tool_jobs import (
    TERMINAL_STATUSES,
    ToolJobExistsError,
    ToolJobSnapshotUpdate,
    is_workflow_node_payload,
    job_delegation_id_from_payload,
    tool_job_updated_at_us,
)
from mindroom.failure_text import failure_text
from mindroom.logging_config import get_logger
from mindroom.redaction import redact_document_text, truncate_review_text
from mindroom.session_ids import create_session_id
from mindroom.shell.background_scope import bind_shell_background_scope
from mindroom.tool_jobs.background_after import validate_wait_seconds
from mindroom.tool_jobs.control import (
    JobControl,
    current_job_control,
    current_pending_human_messages,
    job_control_context,
    pending_human_messages_context,
)
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.instances import get_background_runtime, tool_job_instance
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.results import SHELL_PREVIEW_HEADER
from mindroom.tool_jobs.wait_note import work_job_wait_note
from mindroom.tool_system.call_record import recording_tool_calls
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.progress import LatestProgress, shown_progress, tool_progress_reporter
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, parse_tool_execution_identity_payload
from mindroom.turn_restrictions import TurnRestrictions, from_legacy_hook_source, parse_turn_restrictions
from mindroom.workflow_constants import (
    JOB_ACKNOWLEDGED_BY_KEY,
    WORKFLOW_RECEIPT_PREFIX,
    WORKFLOW_SCOPE_RECEIPT_PREFIX,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.parent_updates import ParentChannelState, ParentUpdate
    from mindroom.delegation.steering import SteeringChannel
    from mindroom.event_journal.store import EventJournalStore, ToolJobStore
    from mindroom.event_journal.tool_jobs import SavedToolJob
    from mindroom.tool_jobs.execution_authority import JobTool

__all__ = [
    "CLOSED_DETACHED_ADMISSION",
    "DESKTOP_PAIRING_REF_KEY",
    "DETACHED_WORKFLOW_ADMISSION",
    "JOB_ID_LENGTH",
    "JOB_TURN_RESTRICTIONS_KEY",
    "PRE_EXECUTION_APPROVAL_KEY",
    "SOURCE_TURN_FIELDS",
    "SOURCE_TURN_KEY",
    "AcknowledgeWait",
    "BackgroundJob",
    "BackgroundJobInspection",
    "BackgroundOutcome",
    "EncodedResultPayload",
    "JobAccessError",
    "JobClaim",
    "JobGrant",
    "JobRecoveryBlockedError",
    "JobSpec",
    "JobUnavailableError",
    "JobWaitingOn",
    "ManagedJobToolkit",
    "ToolJobRuntime",
    "call_job_id",
    "describe_job",
    "format_job_handle",
    "is_workflow_node_job",
    "job_summary",
    "job_turn_restrictions",
    "job_visible_to_current_follow_up",
    "legacy_call_job_id",
    "no_retained_cleanup",
    "parent_channel",
    "register_background_runtime",
    "saved_jobs",
    "undelivered_workflow_jobs",
    "validate_job_list_bounds",
    "validate_source_turn",
    "waited_for_approval",
    "waited_for_user",
    "workflow_job_admission",
    "workflow_job_standing",
]

# Detached workflow binding and progress are published only after admission.
DETACHED_WORKFLOW_ADMISSION = "detached_workflow_admission"
CLOSED_DETACHED_ADMISSION = "This headless send no longer accepts background jobs."


type _HumanWaitKind = Literal["secret", "desktop", "user"]
type JobWaitingOn = Literal["approval", "secret", "desktop", "user"]
type _OutcomeStatus = Literal["completed", "failed", "cancelled", "denied", "interrupted"]
# A running job that waits for a human decision is `awaiting_approval`.
type _BackgroundStatus = Literal["running", "awaiting_approval", "cancel_requested"] | _OutcomeStatus


class BackgroundJobInspection(TypedDict):
    """The requester-visible status and optional bounded summary of an owning shell job."""

    job_id: str
    tool: Literal["shell"]
    status: _BackgroundStatus
    truncated: bool
    result_preview: NotRequired[str]


JOB_ID_LENGTH = 16


def call_job_id(owner: ToolExecutionIdentity, run_id: str, call_id: str) -> str:
    """Return the deterministic job ID for one tool call of *owner* in *run_id*."""
    return legacy_call_job_id(owner, run_id, call_id)[:JOB_ID_LENGTH]


# LEGACY_COMPAT: Full-digest tool call IDs.
# Legacy format: tool calls used SHA-256 hex digests as job IDs.
# Last legacy release: v2026.12.351; this branch uses the first 16 hex characters for new jobs.
# Handling: keep the full digest for reattachment, in-job review, and stable inline workflow origins.
# Coverage: tests/test_tool_job_execution.py and tests/test_workflow_tool.py.
def legacy_call_job_id(owner: ToolExecutionIdentity, run_id: str, call_id: str) -> str:
    """Return the full digest historically used for a tool call's job ID."""
    identity = {"owner": asdict(owner), "run_id": run_id, "tool_call_id": call_id}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


# Few, because a swarm whose subagents all start at once slows down everyone's replies; more than one, so that a slow
# start doesn't hold up all others. The exact number matters little: 1 to 8 all did far better than no limit.
_SUBAGENT_START_SLOTS = 4

_RUNNING_STATUSES = frozenset({"running", "awaiting_approval"})
_UNAVAILABLE = "Tool job is not available in this conversation."
_JOB_PREFIX_PATTERN = re.compile(r"[a-f0-9]{8,63}")
_FULL_JOB_ID = re.compile(rf"[a-f0-9]{{{JOB_ID_LENGTH}}}(?:[a-f0-9]{{{64 - JOB_ID_LENGTH}}})?")
_JOB_SUMMARY_MAX_CHARS = 500
PRE_EXECUTION_APPROVAL_KEY = "pre_execution_approval"
DESKTOP_PAIRING_REF_KEY = "desktop_pairing_ref"
SOURCE_TURN_KEY = "source_turn"
# A distinct key makes the hook_source in a normalized source_turn provenance only.
JOB_TURN_RESTRICTIONS_KEY = "job_turn_restrictions"
_LEGACY_WATCH_HOOK_SOURCE_KEY = "watch_hook_source"
_JOB_POLICY_KEYS = {JOB_TURN_RESTRICTIONS_KEY, _LEGACY_WATCH_HOOK_SOURCE_KEY}
_SOURCE_TURN_TEXT = ("automation_origin", "hook_source", "correlation_id", "turn_id")
SOURCE_TURN_FIELDS = (*_SOURCE_TURN_TEXT, "message_received_depth")
# Ended jobs, read or not, are deleted this long after their last change, once their originating turn has finished.
_ENDED_JOB_RETENTION = timedelta(days=30)
# A job whose own call returned its result inline is never listed or reported once it ended, so after its turn only a
# reread by its exact ID reads it; it is deleted after this shorter margin instead.
_INLINE_JOB_RETENTION = timedelta(days=1)
logger = get_logger(__name__)
# A ToolResultPayload encoded by `tool_jobs.results`; the runtime stores it without reading it.
type EncodedResultPayload = dict[str, Any]
# An accepted job's execution, and the adapter cleanup that settles it after cancellation or interruption.
type _Operation = Callable[[], Awaitable[BackgroundOutcome]]
type _Cleanup = Callable[[BackgroundJob], Awaitable[BackgroundOutcome | None]]
# Whether a job a restart stops while it runs is kept for the runtime's creator to continue, instead of ending.
type _Continues = Callable[[BackgroundJob], bool]
# A job's current access: proven allowed, proven denied, or still resolving, such as while room membership loads.
type JobGrant = Literal["allowed", "denied", "pending"]


def validate_source_turn(payload: object, *, allow_missing: bool = False) -> dict[str, Any]:
    """Validate a saved or legacy source-turn provenance payload."""
    if not isinstance(payload, Mapping):
        msg = "Saved source turn must be an object"
        raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
    if not allow_missing:
        missing = [name for name in SOURCE_TURN_FIELDS if name not in payload]
        if missing:
            msg = f"Saved source turn is missing {', '.join(missing)}"
            raise ValueError(msg)

    fields: dict[str, Any] = {}
    for name in _SOURCE_TURN_TEXT:
        value = payload.get(name) if allow_missing else payload[name]
        if not isinstance(value, str | None):
            msg = f"Saved source turn {name} must be a string or null"
            raise ValueError(msg)  # noqa: TRY004 - malformed saved fields share one error contract.
        fields[name] = value

    depth = payload.get("message_received_depth", 0) if allow_missing else payload["message_received_depth"]
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        msg = "Saved source turn message_received_depth must be a non-negative integer"
        raise ValueError(msg)
    fields["message_received_depth"] = depth
    return fields


class JobAccessError(ValueError):
    """The requested job is unavailable to this caller or runtime."""


class JobUnavailableError(JobAccessError):
    """No job with the requested ID is available to this caller, whether unknown, deleted, foreign, or revoked."""


class JobRecoveryBlockedError(RuntimeError):
    """Another executor still owns work that this runtime cannot safely settle."""


@dataclass
class BackgroundOutcome:
    """Serializable terminal outcome of one operation."""

    status: _OutcomeStatus
    result: str | None = None
    # The adapter's full result, saved beside the job; the job keeps only a summary of `result`.
    result_payload: EncodedResultPayload | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class JobSpec:
    """What one accepted job runs and how it is known.

    ``tool_name`` and ``kind`` are what people and models see: a tool's job is named by its function, a subagent's
    (``kind="delegation"``) by the agent it runs. ``adapter`` is the exact mapping the runtime admits, saves, and hands
    to cleanup. ``cancel`` settles the job's own work after a cancellation or shutdown in this process, before the
    runtime's cleanup for its kind. ``refused`` undoes what preparing the job wrote when the runtime refuses the job
    and holds none with its ID, and ``handle`` words what a call that stops waiting for the job returns, the job's
    summary when None. ``pre_execution_approval`` identifies an operation that checks approval before doing work.
    ``progress_revision`` is the workflow cursor at admission, before the job starts.
    """

    tool_name: str
    kind: str = "tool"
    toolkit_name: str | None = None
    adapter: dict[str, Any]
    operation: _Operation
    cancel: _Cleanup | None = None
    refused: Callable[[], Awaitable[object]] | None = None
    handle: Callable[[BackgroundJob], str] | None = None
    pre_execution_approval: bool = False
    progress_revision: int | None = None


class ManagedJobToolkit:
    """A toolkit that prepares the job a managed call of one of its functions runs as.

    A toolkit opts in by this class, which only the framework's own toolkits have: a method that a plugin happens
    to name `managed_job` opts nothing in.
    """

    async def has_job_reservation(self, function_name: str, arguments: Mapping[str, Any], *, job_id: str) -> bool:  # noqa: ARG002 - Most toolkits do not reserve work before admission.
        """Whether the toolkit has a durable reservation or claim for this call under *job_id*."""
        return False

    async def managed_job(
        self,
        function_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str,
        runtime: ToolJobRuntime,
    ) -> JobSpec | str | None:
        """Return the job, the sentence that refuses the call, or None for a function that runs as any tool does."""
        raise NotImplementedError


@dataclass(frozen=True)
class BackgroundJob:
    """Durable execution and result, scoped to one conversation and requester."""

    job_id: str
    owner: ToolExecutionIdentity
    tool_name: str
    depth: int
    kind: str = "tool"
    toolkit_name: str | None = None
    # The admitted turn whose run started this job, and that turn's ingress source kind; None outside a turn.
    source_event_id: str | None = None
    source_kind: str | None = None
    silent: bool = False
    adapter: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    status: _BackgroundStatus = "running"
    # At most _JOB_SUMMARY_MAX_CHARS of the outcome text; an adapter's payload keeps its full result.
    result: str | None = None
    summary_truncated: bool = False
    # Whether the outcome saved a payload; an outcome the runtime authored has only its summary.
    has_result_payload: bool = False
    # Whether a parent run saved the outcome as its tool result.
    consumed: bool = False
    # Whether the call that started it saved the outcome as its own result, so it never became a job to list.
    returned_inline: bool = False
    # The reply whose call started it, whose Stop refuses the job every later approval, and the Stop that reply had
    # recorded by then (its receipt order), so a later one is told apart; None outside a reply.
    reply_id: str | None = None
    reply_stop_order: int | None = None
    # The latest progress its running tool reported, as of this snapshot; live state that is never saved.
    progress: str | None = None
    # Workflow settlement cursor; persisted so recovery continues from the last issued revision.
    progress_revision: int | None = None

    @property
    def is_terminal(self) -> bool:
        """Whether the job has reached an ended state."""
        return self.status in TERMINAL_STATUSES

    # LEGACY_COMPAT: Silent schedule jobs encoded quiet delivery in the source kind.
    # Legacy format: `source_kind="silent_scheduled"` without `silent` (Last legacy release: v2026.12.166).
    # Handling: Treat the legacy source kind as silent even without the unreleased explicit `silent` flag.
    # Coverage: tests/test_tool_job_silent_schedules.py::test_quiet_and_visible_results_stay_with_their_own_replies[True].
    def __post_init__(self) -> None:
        """Legacy jobs have no silent flag; their schedule source still identifies the quiet bucket."""
        if self.source_kind == SILENT_SCHEDULE_SOURCE_KIND:
            object.__setattr__(self, "silent", True)

    @property
    def is_service(self) -> bool:
        """Whether the running process, not its eventual result, was the deliverable."""
        return self.adapter.get("service") is True


def job_turn_restrictions(job: BackgroundJob) -> TurnRestrictions:
    """Read the denials a job passes on to its continuations."""
    adapter = job.adapter
    if JOB_TURN_RESTRICTIONS_KEY in adapter:
        return parse_turn_restrictions(adapter[JOB_TURN_RESTRICTIONS_KEY], allow_none=True).derived()

    # LEGACY_COMPAT: Jobs through v2026.12.83 record watch provenance in `watch_hook_source`
    # or `source_turn.hook_source`; union their denials only when the canonical policy is absent.
    # Coverage: tests/test_tool_job_source_turn.py::test_job_restrictions_restore_from_each_adapter_format.
    denied = from_legacy_hook_source(adapter.get(_LEGACY_WATCH_HOOK_SOURCE_KEY)).denied
    if isinstance(source := adapter.get(SOURCE_TURN_KEY), Mapping):
        denied |= from_legacy_hook_source(source.get("hook_source")).denied
    return TurnRestrictions(denied)


def _canonical_job_adapter(
    job: BackgroundJob,
    source: object,
    inherited: TurnRestrictions | None,
) -> dict[str, Any] | None:
    """Prepare the one durable policy field without mutating the live adapter before its save."""
    adapter = job.adapter
    restrictions = TurnRestrictions.combine((job_turn_restrictions(job), inherited)).derived()
    if source is None and not restrictions.is_restricted and _JOB_POLICY_KEYS.isdisjoint(adapter):
        return None
    normalized = {key: value for key, value in adapter.items() if key not in _JOB_POLICY_KEYS}
    if source is not None:
        normalized[SOURCE_TURN_KEY] = source
    if source is not None or restrictions.is_restricted:
        normalized[JOB_TURN_RESTRICTIONS_KEY] = restrictions.to_dict()
    return normalized


def job_visible_to_current_follow_up(job: BackgroundJob) -> bool:
    """Leave jobs owed to other turns, or with stricter restrictions, unread."""
    context = get_tool_runtime_context()
    if context is None or (source := context.membership_turn_id) is None:
        return True
    # A control report is not the ordinary job wake and must not consume its results or child updates.
    if source.startswith(WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX) and job.source_event_id != source:
        return False
    return not source.startswith(FOLLOW_UP_ID_PREFIX) or job_turn_restrictions(job).is_subsumed_by(
        context.turn_restrictions,
    )


def _admitted_operation(job: BackgroundJob) -> tuple[object, ...]:
    """A reattaching call matches the operation, not metadata added by the running job."""
    ignored = _JOB_POLICY_KEYS | {SOURCE_TURN_KEY}
    if job.kind == "tool":
        ignored.update((PRE_EXECUTION_APPROVAL_KEY, DESKTOP_PAIRING_REF_KEY))
    elif job.kind == "workflow":
        ignored.add(JOB_ACKNOWLEDGED_BY_KEY)
        if DETACHED_WORKFLOW_ADMISSION in job.adapter:
            ignored.update(("workflow", "workflow_owner", "title"))
    adapter = {key: value for key, value in job.adapter.items() if key not in ignored}
    return (job.tool_name, job.toolkit_name, job.kind, job.source_event_id, job.source_kind, adapter)


@dataclass(frozen=True)
class JobClaim:
    """One waiter's exclusive right to consume a job's outcome until it acknowledges or releases it."""

    nonce: str


def is_workflow_node_job(job: BackgroundJob) -> bool:
    """Return whether the job is one call of a workflow run, which the run reports.

    Such a job is no job of its own to anyone: it is in no list, no room state, no follow-up turn and no notice,
    also when it ended while MindRoom was down.
    """
    return is_workflow_node_payload(job.kind, job.adapter)


def waited_for_approval(job: BackgroundJob) -> bool:
    """Return whether the job is a workflow run's call whose agent asked for approvals and still waits for some.

    Its adapter says so (`wait`), from before the cards are posted until every one is decided, so no other wait for a
    person is taken for it. Only such a job goes on from that wait after a restart: its paused turn is resumed.
    """
    return is_workflow_node_job(job) and job.adapter.get("wait") == "approval"


def waited_for_user(job: BackgroundJob) -> bool:
    """Return whether the job is a workflow run's call waiting on its own `ask_user` question."""
    return is_workflow_node_job(job) and job.adapter.get("wait") == "user"


def _stopped_while_working(job: BackgroundJob) -> bool:
    """Return whether a job that a restart stopped was at work, or waited on a workflow approval or user question."""
    return job.status == "running" or (
        job.status == "awaiting_approval" and (waited_for_approval(job) or waited_for_user(job))
    )


@dataclass(frozen=True, slots=True)
class _ConversationWorkingState:
    """One conversation's live approval, active-job, and unconsumed ended-job state."""

    awaiting_approval: bool = False
    has_active: bool = False
    ended_jobs: tuple[BackgroundJob, ...] = ()


@dataclass(frozen=True, slots=True)
class AcknowledgeWait:
    """One claimed outcome to mark consumed in a batched acknowledgement."""

    job_id: str
    claim: JobClaim | None
    returned_inline: bool = False
    adapter: Mapping[str, Any] | None = None


def _updated(job: BackgroundJob, **changes: object) -> BackgroundJob:
    """Return the next state of a job, stamped with its transition time."""
    return replace(job, **changes, updated_at=datetime.now(UTC).isoformat())


def _redacted_job(job: BackgroundJob) -> BackgroundJob:
    """Hide the result and live updates of a job whose access is still pending."""
    adapter = job.adapter.copy()
    adapter.pop(PARENT_CHANNEL_KEY, None)
    adapter.pop("workflow", None)
    return replace(job, adapter=adapter, result=None, summary_truncated=False, progress=None, progress_revision=None)


def _parse_saved_job(saved: SavedToolJob) -> BackgroundJob:
    """Validate one saved snapshot without claiming or changing its execution."""
    msg = f"Invalid tool job snapshot {saved.job_id!r}."
    try:
        payload = json.loads(saved.job_json)
        payload["owner"] = parse_tool_execution_identity_payload(payload["owner"])
        job = BackgroundJob(**payload)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(msg) from error
    sources = (job.source_event_id, job.source_kind)
    if (
        job.job_id != saved.job_id
        or "adapter" not in payload
        or not isinstance(job.adapter, dict)
        or not all(isinstance(value, str | None) for value in sources)
        or not isinstance(payload.get("silent", False), bool)
        or (job.progress_revision is not None and (type(job.progress_revision) is not int or job.progress_revision < 0))
    ):
        raise ValueError(msg)
    if SOURCE_TURN_KEY in job.adapter:
        try:
            validate_source_turn(job.adapter[SOURCE_TURN_KEY])
        except ValueError as error:
            raise ValueError(msg) from error
    return job


def _parse_saved_jobs(saved_jobs: Sequence[SavedToolJob], *, skip_invalid: bool = False) -> tuple[BackgroundJob, ...]:
    """Validate saved snapshots in order, optionally skipping malformed rows."""
    if not skip_invalid:
        return tuple(_parse_saved_job(saved) for saved in saved_jobs)
    parsed: list[BackgroundJob] = []
    for saved in saved_jobs:
        with suppress(ValueError):
            parsed.append(_parse_saved_job(saved))
    return tuple(parsed)


def _encoded(job: BackgroundJob, payload: EncodedResultPayload | None) -> tuple[str, str | None]:
    fields = asdict(job)
    if job.progress_revision is None:
        fields.pop("progress_revision")
    return json.dumps(fields), None if payload is None else json.dumps(payload)


@dataclass(frozen=True, slots=True)
class _PendingUpdate:
    entry: _Entry
    job: BackgroundJob
    payload: EncodedResultPayload | None
    approval_end_reason: str | None


def _encode_updates(items: Sequence[_PendingUpdate]) -> tuple[ToolJobSnapshotUpdate, ...]:
    return tuple(
        ToolJobSnapshotUpdate(item.job.job_id, *_encoded(item.job, item.payload), item.approval_end_reason)
        for item in items
    )


def _acknowledged_job(
    job: BackgroundJob,
    *,
    returned_inline: bool,
    adapter: Mapping[str, Any] | None,
) -> BackgroundJob:
    # A later reread of an inline call's result does not make it a job.
    updated = _updated(job, consumed=True, returned_inline=job.returned_inline or returned_inline)
    if adapter and not job.consumed:
        # A copy: a save that fails leaves the job as it was, and a job given nothing keeps its admitted adapter.
        updated = replace(updated, adapter={**updated.adapter, **adapter})
    return updated


def _approval_end_reason(entry: _Entry, job: BackgroundJob) -> str | None:
    # A cancel request ends the job's approvals as its end does, so its save denies the pending cards.
    if job.status in TERMINAL_STATUSES or job.status == "cancel_requested":
        return REPLY_STOPPED_REASON if entry.control.reply_stopped else JOB_ENDED_REASON
    return None


# People see a job by the start of its ID; `!cancel_job` accepts any prefix that names one job.
_SHORT_JOB_ID_LENGTH = 8


def describe_job(job: BackgroundJob, *, short: bool = False) -> str:
    """Name a job in text by its ID, shortened for people, and its tool or the agent a subagent job runs."""
    tool = f"{job.tool_name} subagent" if job.kind == "delegation" else job.tool_name
    return f"`{job.job_id[:_SHORT_JOB_ID_LENGTH] if short else job.job_id}` ({tool})"


def parent_channel(job: BackgroundJob) -> ParentChannelState:
    """Read a subagent job's private handoff, empty for any job without one."""
    return parse_parent_channel(job.adapter.get(PARENT_CHANNEL_KEY))


async def no_retained_cleanup(_job: BackgroundJob) -> None:
    """Leave cleanup to the live job specs of a runtime with no continuation of saved work."""


def validate_job_list_bounds(limit: int, offset: int) -> None:
    """Reject an invalid page even when there are no jobs yet."""
    if not 1 <= limit <= 100 or offset < 0:
        msg = "Job listing requires a limit from 1 to 100 and a non-negative offset."
        raise ValueError(msg)


def _inspection_view(job: BackgroundJob, safe_text: str | None) -> BackgroundJobInspection:
    """Project only terminal text whose provenance and complete redaction input are known."""
    view = BackgroundJobInspection(
        job_id=job.job_id,
        tool="shell",
        status=job.status,
        truncated=job.is_terminal and job.summary_truncated,
    )
    if safe_text:
        preview, unsafe = redact_document_text(safe_text, max_input_chars=_JOB_SUMMARY_MAX_CHARS)
        if not unsafe:
            view["truncated"] = len(preview) > _JOB_SUMMARY_MAX_CHARS
            view["result_preview"] = truncate_review_text(preview, _JOB_SUMMARY_MAX_CHARS)
    return view


def job_summary(job: BackgroundJob) -> dict[str, Any]:
    """Describe a job for the caller, including unread notes and any artifact IDs it can open."""
    summary: dict[str, Any] = {
        "job_id": job.job_id,
        "tool": job.tool_name,
        "status": job.status,
        "summary": job.result,
        "summary_truncated": job.summary_truncated,
    }
    if job.is_service:
        summary["service"] = True
    if job.kind == "delegation":
        summary["subagent_id"] = job.adapter["child"]["subagent_id"]
        state = parent_channel(job)
        if updates := undelivered_updates(state):
            summary["parent_updates"] = [
                {"seq": note.seq, "kind": note.kind, "message": note.message} for note in updates
            ]
        if ids := grant_parent_attachments(state.attachment_ids):
            summary["attachment_ids"] = list(ids)
    if job.kind == "workflow":
        if job.progress_revision is not None:
            summary["progress_revision"] = job.progress_revision
        if (run_id := job.adapter.get("workflow")) is not None:
            summary["run_id"] = run_id
    if job.progress is not None and job.status not in TERMINAL_STATUSES:
        summary["progress"] = job.progress
    return summary


# A cancelled call's text, so the model does not take an empty failure as a reason to run it again.
_CANCELLED_REASON = (
    "This call was cancelled before it returned a result. Its effects so far stand: do not call it again unless "
    "the user asks."
)
# What a job ends with that a restart stopped and would have continued, had its user not stopped the reply that
# started it. The interruption's own reason invites a follow-up, which would run the work the user stopped.
_REPLY_STOPPED_REASON = (
    "The user stopped the reply that started this job, so it was not continued after a restart interrupted it. "
    "Do not continue it or repeat its work unless the user asks."
)


def _stopped_outcome(*, cancelled: bool, cause: Literal["restart", "shutdown"]) -> BackgroundOutcome:
    """Settle a job a restart or shutdown stopped: cancelled if cancelling it already began, otherwise interrupted.

    The interrupted reason tells the model what the call may have done, so it repeats only a read-only one.
    """
    if cancelled:
        return BackgroundOutcome("cancelled", _CANCELLED_REASON)
    return BackgroundOutcome(
        "interrupted",
        f"A runtime {cause} interrupted this call before it returned a result. If it has side effects, they may "
        "already have happened, so do not run it again; a read-only call can run again to get its result.",
    )


_ACCESS_PENDING_NOTE = (
    "Access is still being verified. Do not repeat the underlying call or poll; once access is confirmed, "
    'uncollected results are reported here or you can retrieve a saved result with job(action="wait").'
)
_SERVICE_ACCESS_PENDING_NOTE = (
    "Access is still being verified. Do not repeat the underlying call or poll; once access is confirmed, "
    'you can retrieve a saved result with job(action="wait").'
)


def _work_job_wait_note(job: BackgroundJob) -> str | None:
    """Give timed-out running work jobs guidance without promising follow-up for turn-bounded jobs."""
    if job.status != "running" or job.is_service or DETACHED_WORKFLOW_ADMISSION in job.adapter:
        return None
    return work_job_wait_note(job.job_id, turn_bounded=job.depth > 0)


def format_job_handle(
    job: BackgroundJob,
    *,
    access_pending: bool = False,
    wake_reason: str | None = None,
    wait_guidance: bool = False,
) -> str:
    """Return the job's summary as the machine-readable handle a detached or queued call returns."""
    summary = job_summary(job)
    if wake_reason is not None:
        summary["wake_reason"] = wake_reason
    elif access_pending:
        summary.update(access="pending", note=_SERVICE_ACCESS_PENDING_NOTE if job.is_service else _ACCESS_PENDING_NOTE)
    elif job.is_service and job.status == "running":
        summary["note"] = (
            "Running service: the job was accepted, but readiness is not yet verified. "
            "It will not automatically report back on exit. "
            f'Check with job(action="wait", job_id="{job.job_id}", wait_timeout=0) '
            f'or stop with job(action="cancel", job_id="{job.job_id}").'
        )
    elif wait_guidance and (note := _work_job_wait_note(job)) is not None:
        summary["note"] = note
    return json.dumps(summary)


@dataclass(frozen=True)
class _JobWait:
    """A waited job, with the claim on its ready outcome that only the parent's saved tool result acknowledges."""

    job: BackgroundJob
    claim: JobClaim | None = None
    access_pending: bool = False
    wake_reason: str | None = None
    wait_guidance: bool = False

    def handle(self, custom: Callable[[BackgroundJob], str] | None = None) -> str:
        """Render the waited snapshot using the job's custom handle or the default summary."""
        if custom is not None:
            return custom(self.job)
        return format_job_handle(
            self.job,
            access_pending=self.access_pending,
            wake_reason=self.wake_reason,
            wait_guidance=self.wait_guidance,
        )


@dataclass
class _Entry:
    job: BackgroundJob
    # Only an allowed revocation check stamps an entry; pending and denied checks always retry.
    revocation_epoch: object | None = None
    control: JobControl = field(init=False)
    task: asyncio.Task[None] | None = None
    task_cancelled: bool = False
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    claim: JobClaim | None = None
    # The claim of the call that started the job and returned its outcome inline, until its reply is saved.
    inline_claim: JobClaim | None = None
    cancel: _Cleanup | None = None
    cancel_in_flight: bool = False
    # False only while memory retains an outcome of work that already ran but could not be saved.
    saved: bool = True
    # That unsaved outcome's payload, kept only until a retried save lands it.
    unsaved_payload: EncodedResultPayload | None = None
    stopped_outcome: BackgroundOutcome | None = None
    # The one in-flight cancellation drain; a cancel and revocation do not await it, so a done callback logs its failure.
    drain: asyncio.Task[BackgroundJob] | None = None
    # The running tool's latest bounded raw report; snapshots redact it and terminal outcomes discard it.
    progress: LatestProgress | None = None
    provisional_handle: bool = False
    # The caller opted in to waiting for the operation's initial approval gate. This is not a saved job status.
    pre_execution_approval_pending: bool = False
    # Whether the job's approval cards wait for decisions (`set_awaiting_approval`), and how many other human decisions
    # its calls wait for at once (`human_decision_wait`); the job is `awaiting_approval` while either is set.
    approval_cards_open: bool = False
    human_waits: Counter[_HumanWaitKind] = field(default_factory=Counter)
    # How the restart that stopped the job would have ended it, set once this process kept the job running instead;
    # without a task the job waits to be continued, or to end this way.
    interruption: BackgroundOutcome | None = None

    def __post_init__(self) -> None:
        """Give the job's control its ID, which a call running in the job reads (`current_job_id`)."""
        self.control = JobControl(job_id=self.job.job_id)

    def cancel_task(self) -> None:
        """Cancel execution once, regardless of cancellation from a timeout inside the job."""
        if not self.task_cancelled and (task := self.task) is not None and not task.done():
            task.cancel()
            self.task_cancelled = True

    @property
    def progress_revision(self) -> int:
        """Use zero before the first settlement or when a saved row has no cursor."""
        return self.job.progress_revision or 0

    def notify_changed(self) -> None:
        """Wake existing state waiters while keeping the next wait fresh."""
        self.changed.set()
        self.changed = asyncio.Event()

    def finish_pre_execution_approval(self) -> None:
        """Wake work-budget waiters once the initial gate has passed or the operation has ended."""
        if self.pre_execution_approval_pending:
            self.pre_execution_approval_pending = False
            self.notify_changed()


def _copy_display_job(job: BackgroundJob, raw_progress: str | None) -> BackgroundJob:
    """Deep-copy the captured job with a redacted tail, never carrying progress onto a terminal job."""
    progress = (
        shown_progress(raw_progress, limit=2_000)
        if job.status not in TERMINAL_STATUSES and raw_progress is not None
        else None
    )
    return deepcopy(replace(job, progress=progress))


def _entry_waiting_on(entry: _Entry) -> JobWaitingOn | None:
    """Choose the highest-priority reason to show when multiple waits overlap."""
    if entry.approval_cards_open:
        return "approval"
    if entry.human_waits.get("secret", 0) > 0:
        return "secret"
    if entry.human_waits.get("desktop", 0) > 0:
        return "desktop"
    if entry.human_waits.get("user", 0) > 0:
        return "user"
    return None


def _returned_inline(entry: _Entry) -> bool:
    """Whether the call that started a job got its outcome as its own result, so it never became a job."""
    return entry.job.returned_inline or (entry.claim is not None and entry.claim == entry.inline_claim)


def _conversation_key(owner: ToolExecutionIdentity) -> tuple[str, str | None, str | None, str | None]:
    """A job's recipient, room, resolved thread, and requester."""
    return (owner.recipient, owner.room_id, owner.resolved_thread_id, owner.requester_id)


def _ended_room_key(job: BackgroundJob | None) -> tuple[str, str] | None:
    if job is None or job.status not in TERMINAL_STATUSES or job.owner.room_id is None:
        return None
    return (job.owner.recipient, job.owner.room_id)


def _follow_up_candidate_key(job: BackgroundJob | None) -> ConversationKey | None:
    if (
        job is None
        or job.status not in TERMINAL_STATUSES
        or job.depth != 0
        or job.consumed
        or job.is_service
        or is_workflow_node_job(job)
    ):
        return None
    return _follow_up_key(job)


def _active_parent_entries(
    entries: Iterable[_Entry],
    include: Callable[[ParentChannelState], bool],
) -> Iterator[_Entry]:
    """Filter to running subagent jobs that can deliver the requested notes without competing with a waiter."""
    return (
        entry
        for entry in entries
        if entry.claim is None
        and entry.job.status in _RUNNING_STATUSES
        and PARENT_CHANNEL_KEY in entry.job.adapter
        and include(parent_channel(entry.job))
    )


def _follow_up_key(job: BackgroundJob) -> ConversationKey | None:
    owner = job.owner
    if owner.room_id is None or owner.requester_id is None:
        return None
    return ConversationKey(owner.recipient, owner.room_id, owner.resolved_thread_id, owner.requester_id, job.silent)


def _owner_bucket(key: ConversationKey) -> tuple[str, str, str | None, str]:
    return (key.recipient, key.room_id, key.thread_id, key.requester_id)


def _report_failed_drain(job_id: str, drain: asyncio.Task[BackgroundJob]) -> None:
    """Log a failed cancellation drain with its job, which stays for a later canceller, recovery, or shutdown."""
    if not drain.cancelled() and (error := drain.exception()) is not None:
        logger.error("Tool job cancellation drain failed", job_id=job_id, exc_info=error)


def _partition_receipt_ids(ids: Sequence[str]) -> tuple[list[str], list[str]]:
    delegations, workflows = [], []
    for receipt in dict.fromkeys(ids):
        if receipt.startswith(WORKFLOW_RECEIPT_PREFIX):
            workflows.append(receipt.removeprefix(WORKFLOW_RECEIPT_PREFIX))
        elif not receipt.startswith(WORKFLOW_SCOPE_RECEIPT_PREFIX):
            delegations.append(receipt)
    return delegations, workflows


async def saved_jobs(
    journal: EventJournalStore,
    *,
    receipt_ids: Sequence[str] | None = None,
) -> list[BackgroundJob]:
    """Read the saved jobs that parse, owning none; only a receipt lookup resolves workflow IDs."""
    store = journal.tool_jobs("reader")
    if receipt_ids is None:
        return list(_parse_saved_jobs(await store.load_all(), skip_invalid=True))
    delegations, workflows = _partition_receipt_ids(receipt_ids)
    jobs = list(_parse_saved_jobs(await store.load_by_delegation_ids(delegations), skip_invalid=True))
    workflow_rows = [row for job_id in workflows if (row := await store.load_by_id(job_id)) is not None]
    jobs.extend(job for job in _parse_saved_jobs(workflow_rows, skip_invalid=True) if job.kind == "workflow")
    return jobs


def workflow_job_standing(runtime_paths: RuntimePaths, job_id: str) -> str:
    """Return what the job runtime knows of *job_id*, or `unknown` while no runtime exists."""
    runtime = get_background_runtime(runtime_paths)
    return "unknown" if runtime is None else runtime._job_standing(job_id)


def workflow_job_admission(runtime_paths: RuntimePaths, job_id: str) -> asyncio.Lock:
    """Return the lock a delivery of *job_id* holds while its job is admitted."""
    runtime = get_background_runtime(runtime_paths)
    assert runtime is not None
    return runtime.admission(job_id)


def undelivered_workflow_jobs(runtime_paths: RuntimePaths) -> frozenset[str] | None:
    """Return job IDs whose terminal outcome is unsaved, or None while no runtime exists."""
    runtime = get_background_runtime(runtime_paths)
    return None if runtime is None else runtime._undelivered_jobs()


def register_background_runtime(runtime_paths: RuntimePaths, runtime: ToolJobRuntime) -> None:
    """Publish the recovered runtime of the instance pinned for its storage root; releasing the instance withdraws it."""
    instance = tool_job_instance(runtime_paths)
    if instance is None:
        msg = "Pin background tool jobs for this storage root before publishing its runtime."
        raise RuntimeError(msg)
    instance.runtime = runtime


def _approval_deadline(
    job: BackgroundJob,
    approval_timeout: float | None,
    current: float | None,
    now: float,
) -> float | None:
    """Return when a wait stops waiting for the job's approval: the whole allowance from each ask it sees."""
    if job.status != "awaiting_approval" or approval_timeout is None:
        return None
    return now + approval_timeout if current is None else current


@dataclass
class _WorkAllowance:
    """The remaining work time and the separate time limit for evaluating initial approval policy."""

    left: float
    since: float
    evaluation_deadline: float | None
    paused: bool = False

    def deadline(self, entry: _Entry, now: float) -> float | None:
        """Spend time outside human waits and any opted-in initial approval check."""
        if not self.paused:
            self.left -= now - self.since
        awaiting = entry.job.status == "awaiting_approval"
        checking = entry.pre_execution_approval_pending and entry.job.status == "running"
        self.since, self.paused = now, awaiting or checking
        if awaiting:
            self.evaluation_deadline = None  # The policy has resolved; never apply its deadline after this card.
            return None
        return self.evaluation_deadline if checking else now + self.left


class _HumanWaitPause:
    """Enter a caller-supplied pause context while an awaited job is ``awaiting_approval``."""

    def __init__(self, factory: Callable[[], AbstractContextManager[None]] | None) -> None:
        self._factory = factory
        self._active: AbstractContextManager[None] | None = None

    def update(self, *, awaiting: bool) -> None:
        if awaiting and self._active is None and self._factory is not None:
            cm = self._factory()
            cm.__enter__()
            self._active = cm
        elif not awaiting and self._active is not None:
            self.close()

    def close(self) -> None:
        if self._active is not None:
            active, self._active = self._active, None
            active.__exit__(None, None, None)


async def _changed_or_released(
    changed: asyncio.Event,
    message: asyncio.Future[None] | None,
    *,
    timeout: float | None,  # noqa: ASYNC109
    endings: asyncio.Event | None = None,
    release: asyncio.Event | None = None,
) -> bool:
    """Wait for a change, an early release, a message, or timeout; report whether the message arrived."""
    changes = [asyncio.create_task(event.wait()) for event in (changed, endings, release) if event is not None]
    try:
        await asyncio.wait(
            changes if message is None else [*changes, message],
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        return message is not None and message.done()
    finally:
        for change in changes:
            change.cancel()
        await asyncio.gather(*changes, return_exceptions=True)


class ToolJobRuntime:
    """Keep tool execution alive while individual foreground waiters come and go."""

    def __init__(
        self,
        store: ToolJobStore,
        *,
        grant: Callable[[BackgroundJob], JobGrant],
        authorize_execution: Callable[[ToolExecutionIdentity, JobTool, Mapping[str, Any]], None],
        cancel: _Cleanup,
        continues: _Continues = lambda _job: False,
        source_turn: Callable[[], dict[str, Any] | None] = lambda: None,
        reply_stopped: Callable[[BackgroundJob], Awaitable[bool]] | None = None,
        workflow_cost: Callable[[BackgroundJob], Awaitable[tuple[float | None, bool] | None]] | None = None,
        inspection_grant: Callable[[BackgroundJob, Config], JobGrant] | None = None,
    ) -> None:
        # Saves land only while this runtime's generation owns the jobs, which its creator takes before recovery.
        self._store = store
        self._grant = grant
        self._inspection_grant = inspection_grant
        # Rechecks a retained function's current authority immediately before application entry; raises if revoked.
        self.authorize_execution = authorize_execution
        self._cancel = cancel
        self._continues = continues
        self._source_turn = source_turn
        # Reads whether a job's reply recorded a Stop since the job began; the reply's record is a Stop's authority.
        self._reply_stopped = reply_stopped
        self._workflow_cost = workflow_cost
        self._entries: dict[str, _Entry] = {}
        # Conversation lookups read this instead of scanning every entry; `_add_entry` and `_remove_entry` keep it.
        # Jobs are keyed by their recipient, room, thread, and requester.
        self._by_conversation: dict[tuple[str, str | None, str | None, str | None], dict[str, _Entry]] = {}
        self._live: dict[str, _Entry] = {}
        self._revocation_snapshot: tuple[object, ...] = ()
        self._revocation_epoch = object()
        self._claimed: set[str] = set()
        self._follow_up_candidates: dict[ConversationKey, dict[str, _Entry]] = {}
        self._follow_up_revisions: dict[ConversationKey, int] = {}
        self._candidate_revision = 0
        self._ended_room_counts: dict[tuple[str, str], int] = {}
        # Refreshed after deletions; expire_ended is the sole delete path for cold rows.
        self._cold_ended_rooms: frozenset[tuple[str, str]] = frozenset()
        self._cold_legacy_ids: set[str] = set()
        self._child_start_slots = asyncio.Semaphore(_SUBAGENT_START_SLOTS)
        self._lock = asyncio.Lock()
        self._admissions: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._closed = False
        self._shutting_down = False
        self._shutdown_task: asyncio.Task[None] | None = None
        self.changed = asyncio.Event()
        self._endings = asyncio.Event()

    @asynccontextmanager
    async def child_start_slot(self) -> AsyncIterator[Callable[[], None]]:
        """Limit concurrent child setup until released or the attempt exits."""
        with ExitStack() as slot:
            await self._child_start_slots.acquire()
            slot.callback(self._child_start_slots.release)
            yield slot.close

    def signal_endings(self) -> None:
        """Pulse waiters when a terminal record may have become available to announce."""
        self._endings.set()
        self._endings = asyncio.Event()

    @staticmethod
    def _canonical_owner(owner: ToolExecutionIdentity) -> ToolExecutionIdentity:
        return replace(owner, thread_id=owner.resolved_thread_id)

    def _ensure_open(self, *, accepting: bool = False) -> None:
        """Refuse calls once closed, and calls that start or cancel execution (`accepting`) once shutdown began."""
        if self._closed or (accepting and self._shutting_down):
            msg = "Tool job runtime is closed." if self._closed else "Tool job runtime is shutting down."
            raise JobAccessError(msg)

    async def workflow_job_cost(self, job: BackgroundJob) -> tuple[float | None, bool] | None:
        """Read priced spend and completeness for a claimed workflow result, without owning its ledger."""
        return await self._workflow_cost(job) if self._workflow_cost is not None else None

    def retained_jobs(self) -> tuple[BackgroundJob, ...]:
        """Return every job this runtime retains, unfiltered by access, for the coordinator's own passes."""
        return tuple(entry.job for entry in self._entries.values())

    def retained_job(self, job_id: str) -> BackgroundJob | None:
        """Return the retained job with *job_id*, or None if not retained."""
        entry = self._entries.get(job_id)
        return None if entry is None else entry.job

    def _outcome_saved(self, job_id: str) -> bool:
        """Return whether the journal holds the job as it is here; false while an outcome that failed to save waits."""
        return self._entries[job_id].saved

    def live_jobs(self) -> tuple[BackgroundJob, ...]:
        """Return every non-terminal job this runtime retains, unfiltered by access."""
        return tuple(entry.job for entry in self._live.values())

    def ended_rooms(self) -> frozenset[tuple[str, str]]:
        """Return every ``(recipient, room_id)`` pair that currently retains at least one terminal job."""
        return frozenset(self._ended_room_counts) | self._cold_ended_rooms

    async def has_job(self, job_id: str) -> bool:
        """Return whether this runtime or its journal holds a job with *job_id*."""
        return job_id in self._entries or await self._store.load_by_id(job_id) is not None

    async def delegation_jobs(self, delegation_ids: Sequence[str]) -> tuple[BackgroundJob, ...]:
        """Return hot and cold delegation jobs matching *delegation_ids*, without hydrating cold rows."""
        wanted = frozenset(delegation_ids)
        if not wanted:
            return ()
        results: dict[str, BackgroundJob] = {}
        found: set[str] = set()
        for entry in tuple(self._entries.values()):
            if (did := job_delegation_id_from_payload(entry.job.kind, entry.job.adapter)) is not None and did in wanted:
                results[entry.job.job_id] = entry.job
                found.add(did)
        if missing := tuple(did for did in dict.fromkeys(delegation_ids) if did not in found):
            rows = await self._store.load_by_delegation_ids(missing)
            for job in await self._parse_cold_rows(rows):
                results[job.job_id] = job
            # Include or prefer any job promoted into memory while the DB read or parse awaited.
            for saved in rows:
                if (entry := self._entries.get(saved.job_id)) is not None:
                    results[saved.job_id] = entry.job
        return tuple(results.values())

    async def receipt_jobs(self, receipt_ids: Sequence[str]) -> tuple[BackgroundJob, ...]:
        """Return jobs named by a reply's delegation or workflow receipts without hydrating cold rows."""
        delegations, workflows = _partition_receipt_ids(receipt_ids)
        jobs = list(await self.delegation_jobs(delegations))
        for job_id in workflows:
            job = self.retained_job(job_id)
            if job is None and (row := await self._store.load_by_id(job_id)) is not None:
                parsed = await self._parse_cold_rows((row,))
                job = self.retained_job(job_id) or next(iter(parsed), None)
            if job is not None and job.kind == "workflow":
                jobs.append(job)
        return tuple(jobs)

    def follow_up_candidate_revisions(self) -> dict[ConversationKey, int]:
        """Return the current revision for every conversation with unconsumed depth-0 terminal candidates."""
        return dict(self._follow_up_revisions)

    def follow_up_candidate_jobs(self, key: ConversationKey) -> tuple[BackgroundJob, ...]:
        """Return one conversation's unconsumed depth-0 terminal candidates."""
        return tuple(entry.job for entry in self._follow_up_candidates.get(key, {}).values())

    def is_follow_up_candidate(self, job_id: str) -> bool:
        """Return whether *job_id* is still retained as an unconsumed depth-0 terminal candidate."""
        return (entry := self._entries.get(job_id)) is not None and _follow_up_candidate_key(entry.job) is not None

    def awaited_job_ids(self) -> frozenset[str]:
        """Return the jobs whose outcome a call holds the claim on, as the call that started one does until released."""
        return frozenset(self._claimed)

    def waiting_on(self, job_id: str) -> JobWaitingOn | None:
        """Return a job's live wait reason, if known; an entry restored from disk has no live waits yet."""
        entry = self._live.get(job_id)
        return _entry_waiting_on(entry) if entry is not None and entry.job.status == "awaiting_approval" else None

    def waiting_on_by_job(self) -> dict[str, JobWaitingOn]:
        """Return the known human wait reasons for live jobs."""
        return {
            job_id: reason
            for job_id, entry in self._live.items()
            if entry.job.status == "awaiting_approval" and (reason := _entry_waiting_on(entry)) is not None
        }

    def _bump_candidate_revision(self, key: ConversationKey) -> None:
        self._candidate_revision += 1
        self._follow_up_revisions[key] = self._candidate_revision

    def _sync_follow_up_candidate(self, entry: _Entry, prev: BackgroundJob | None, job: BackgroundJob | None) -> None:
        old, new = _follow_up_candidate_key(prev), _follow_up_candidate_key(job)
        if old == new:
            if new and prev and job and (prev.status != job.status or prev.source_event_id != job.source_event_id):
                self._bump_candidate_revision(new)
            return
        if old and (bucket := self._follow_up_candidates.get(old)) and bucket.pop(entry.job.job_id, None):
            if bucket:
                self._bump_candidate_revision(old)
            else:
                del self._follow_up_candidates[old], self._follow_up_revisions[old]
        if new:
            self._follow_up_candidates.setdefault(new, {})[entry.job.job_id] = entry
            self._bump_candidate_revision(new)

    def _sync_indexes(self, entry: _Entry, previous: BackgroundJob | None = None, *, removed: bool = False) -> None:
        job, job_id = (None if removed else entry.job), entry.job.job_id
        if job is None or job.status in TERMINAL_STATUSES:
            self._live.pop(job_id, None)
        else:
            self._live[job_id] = entry
        old_room, new_room = _ended_room_key(previous), _ended_room_key(job)
        if old_room != new_room:
            if old_room is not None:
                if (remaining := self._ended_room_counts.get(old_room, 0) - 1) > 0:
                    self._ended_room_counts[old_room] = remaining
                else:
                    self._ended_room_counts.pop(old_room, None)
            if new_room is not None:
                self._ended_room_counts[new_room] = self._ended_room_counts.get(new_room, 0) + 1
        self._sync_follow_up_candidate(entry, previous, job)

    def _apply_published(
        self,
        entry: _Entry,
        job: BackgroundJob,
        *,
        saved: bool = True,
        payload: EncodedResultPayload | None = None,
    ) -> None:
        previous = entry.job
        entry.job, entry.saved, entry.unsaved_payload = job, saved, payload
        if job.status in TERMINAL_STATUSES:
            self.signal_endings()
            if (slot := entry.progress) is not None:
                slot.seal()
                slot.take()
                entry.progress = None
            if saved:
                # A durable terminal outcome ends execution; drop what only running work needed.
                entry.cancel, entry.task = None, None
        if job.job_id in self._entries:
            self._sync_indexes(entry, previous)
        entry.notify_changed()

    def _claim_for(self, entry: _Entry, claim: JobClaim | None) -> JobClaim | None:
        """Keep a waiter's claim or claim an unclaimed outcome; return None if another waiter holds it."""
        if entry.claim is None:
            claim = entry.claim = JobClaim(uuid4().hex)
        if self._entries.get(entry.job.job_id) is entry:
            self._claimed.add(entry.job.job_id)
        return claim if entry.claim == claim else None

    def _clear_claim(self, entry: _Entry) -> None:
        entry.claim = None
        self._claimed.discard(entry.job.job_id)
        if entry.job.status in TERMINAL_STATUSES:
            self.signal_endings()

    def _claim_waited_entry(self, entry: _Entry, *, readable: bool, claim: JobClaim | None) -> JobClaim | None:
        """Hydrate and claim a readable entry, or release any previously held claim when unreadable."""
        if readable:
            if entry.job.job_id not in self._entries:
                self._add_entry(entry)
            return self._claim_for(entry, claim)
        if claim is not None and entry.claim == claim:
            # A wait that cannot read its job returns no claim, so it gives back the one it was handed.
            self._clear_claim(entry)
            self.changed.set()
        return None

    def _add_entry(self, entry: _Entry) -> None:
        """Make an accepted job current and findable by its conversation, which never changes."""
        job = entry.job
        self._entries[job.job_id] = entry
        self._by_conversation.setdefault(_conversation_key(job.owner), {})[job.job_id] = entry
        self._sync_indexes(entry)
        if entry.claim is not None:
            self._claimed.add(job.job_id)

    def _remove_entry(self, job_id: str) -> None:
        entry = self._entries.pop(job_id)
        key = _conversation_key(entry.job.owner)
        group = self._by_conversation[key]
        del group[job_id]
        if not group:
            del self._by_conversation[key]
        self._claimed.discard(job_id)
        self._sync_indexes(entry, entry.job, removed=True)

    def _owns(self, job: BackgroundJob, owner: ToolExecutionIdentity, depth: int) -> bool:
        """Whether a caller owns a job: it made the call, or it is the agent or team that answers in its conversation.

        A team owns the jobs its members start for its replies, so the team that answers collects their outcomes.
        """
        caller = self._canonical_owner(owner)
        if not owner.session_id or job.depth != depth:
            return False
        answers = (
            caller.agent_name == caller.recipient
            and _conversation_key(job.owner) == _conversation_key(caller)
            and job.owner.session_id == caller.session_id
        )
        return job.owner == caller or answers

    def _visible(self, entry: _Entry, owner: ToolExecutionIdentity, depth: int) -> bool:
        """Whether a caller owns a job it may still access."""
        return (
            self._owns(entry.job, owner, depth)
            and self._grant(entry.job) == "allowed"
            and job_visible_to_current_follow_up(entry.job)
        )

    async def _parse_cold_rows(self, saved: Sequence[SavedToolJob]) -> tuple[BackgroundJob, ...]:
        """Parse saved rows absent from memory so hot entries always shadow DB snapshots."""
        cold_raw = [item for item in saved if item.job_id not in self._entries]
        return await asyncio.to_thread(_parse_saved_jobs, cold_raw, skip_invalid=True) if cold_raw else ()

    async def _find_exact_entry(self, job_id: str) -> _Entry | None:
        if (entry := self._entries.get(job_id)) is not None:
            return entry
        saved = await self._store.load_by_id(job_id, cold_only=True)
        return None if saved is None else _Entry(_parse_saved_job(saved))

    async def inspect_shell_job(
        self,
        job_id: str,
        *,
        room_id: str,
        thread_id: str | None,
        access_config: Callable[[ToolExecutionIdentity], Config | None],
    ) -> BackgroundJobInspection | None:
        """Read one visible shell job in place, checking current authority after any cold storage wait."""
        inspection_grant = self._inspection_grant
        if inspection_grant is None or _FULL_JOB_ID.fullmatch(job_id) is None:
            return None

        def can_inspect(job: BackgroundJob) -> bool:
            config = access_config(job.owner)
            return (
                config is not None
                and self._grant(job) == "allowed"
                and inspection_grant(job, config) == "allowed"
                and job_visible_to_current_follow_up(job)
            )

        async with self._lock:
            if self._shutting_down or self._closed:
                return None
            entry = None
            with suppress(ValueError):  # Invalid saved snapshot.
                entry = await self._find_exact_entry(job_id)
            if entry is None or _returned_inline(entry):
                return None
            job = entry.job
            owner = job.owner
            # The job stores the authored entry (possibly a preset); its construction names the real toolkit.
            authority = job.adapter.get("authority")
            construction = authority.get("construction") if isinstance(authority, dict) else None
            toolkit = construction.get("name") if isinstance(construction, dict) else None
            if (
                owner.channel != "matrix"
                or owner.room_id != room_id
                or owner.resolved_thread_id != thread_id
                or owner.session_id != create_session_id(room_id, thread_id)
                or job.kind != "tool"
                or job.depth != 0
                or job.silent
                or not is_shell_command(toolkit, job.tool_name)
                or not can_inspect(job)
            ):
                return None
            # A stored prefix can end partway through a credential, before enough context to mask it.
            if not (
                job.is_terminal
                and job.has_result_payload
                and not job.summary_truncated
                and isinstance(job.result, str)
                and job.result
            ):
                return _inspection_view(job, None)
            preview_safe = await self._store.payload_starts_with(job_id, SHELL_PREVIEW_HEADER)
            # The backing store read can cross a reload, even for a retained job.
            return _inspection_view(job, job.result if preview_safe else None) if can_inspect(job) else None

    async def _conversation_candidates(
        self,
        owner: ToolExecutionIdentity,
        depth: int,
        cold_rows: Sequence[SavedToolJob],
        *,
        prefix: str,
    ) -> list[_Entry]:
        """Return visible non-inline hot and cold entries for *(owner, depth)*."""
        group = self._by_conversation.get(_conversation_key(self._canonical_owner(owner)), {})
        entries = [
            item
            for cid, item in group.items()
            if cid.startswith(prefix) and not _returned_inline(item) and self._visible(item, owner, depth)
        ]
        cold = (_Entry(job) for job in await self._parse_cold_rows(cold_rows))
        return [*entries, *(item for item in cold if self._visible(item, owner, depth))]

    async def _resolve_entry(self, job_id: str, owner: ToolExecutionIdentity, depth: int) -> _Entry | None:
        if (entry := await self._find_exact_entry(job_id)) is not None or not _JOB_PREFIX_PATTERN.fullmatch(job_id):
            return entry
        matches = await self._conversation_candidates(
            owner,
            depth,
            await self._store.load_by_prefix(job_id),
            prefix=job_id,
        )
        if len(matches) > 1:
            ids = ", ".join(sorted(item.job.job_id for item in matches))
            msg = f'Job ID prefix "{job_id}" matches several jobs in this conversation: {ids}. Pass the full ID.'
            raise ValueError(msg)
        return matches[0] if matches else None

    async def _entry(self, job_id: str, owner: ToolExecutionIdentity, depth: int) -> _Entry:
        self._ensure_open()
        entry = await self._resolve_entry(job_id, owner, depth)
        if entry is None or not self._visible(entry, owner, depth):
            raise JobUnavailableError(_UNAVAILABLE)
        return entry

    def _check_waited_entry(
        self,
        entry: _Entry | None,
        owner: ToolExecutionIdentity,
        depth: int,
    ) -> tuple[_Entry, bool]:
        if entry is None or not self._owns(entry.job, owner, depth) or not job_visible_to_current_follow_up(entry.job):
            raise JobUnavailableError(_UNAVAILABLE)
        grant = self._grant(entry.job)
        if grant == "denied":
            raise JobUnavailableError(_UNAVAILABLE)
        return entry, grant == "allowed"

    async def _waited_entry(self, job_id: str, owner: ToolExecutionIdentity, depth: int) -> tuple[_Entry, bool]:
        """Return a job its caller may wait on, and whether its outcome is readable now.

        Only an unknown or foreign job, or a proven denial, refuses the wait; while the caller's access still
        resolves, as after a membership refresh, the job stays held, so the wait is released instead of failing a
        call that may have run.
        """
        self._ensure_open()
        return self._check_waited_entry(await self._resolve_entry(job_id, owner, depth), owner, depth)

    async def _publish(
        self,
        entry: _Entry,
        job: BackgroundJob,
        payload: EncodedResultPayload | None = None,
        *,
        accepted: bool = False,
        parent_channel: ParentChannelState | None = None,
        adapter_patch: Mapping[str, object] | None = None,
        adapter: dict[str, Any] | None = None,
    ) -> None:
        """Durably save the job, with its new or still unsaved payload, then make it current.

        `accepted` saves a newly accepted job, which the journal refuses while a job with its ID is still saved.
        A failed write leaves memory unchanged.
        """
        if payload is None and job.has_result_payload:
            payload = entry.unsaved_payload

        async def publish() -> None:
            patch = adapter_patch or {}
            if parent_channel is not None:
                patch = {**patch, PARENT_CHANNEL_KEY: serialize_parent_channel(parent_channel)}
            base = job.adapter if adapter is None else adapter
            snapshot = replace(job, adapter={**base, **patch} if patch else base)
            job_json, payload_json = await asyncio.to_thread(_encoded, snapshot, payload)
            if accepted:
                await self._store.accept(job.job_id, job_json)
            else:
                await self._store.save(
                    job.job_id,
                    job_json,
                    payload_json,
                    approval_end_reason=_approval_end_reason(entry, job),
                )
            # Preserve the exact adapter mapping the live operation owns, but only after the save lands.
            if adapter is not None:
                job.adapter.clear()
                job.adapter.update(snapshot.adapter)
            elif patch:
                job.adapter.update(patch)
            if adapter is not None or adapter_patch:
                entry.revocation_epoch = None
            self._apply_published(entry, job)
            self.changed.set()

        # A cancelled caller cannot separate a landed write from its in-memory publication.
        await run_coroutine_until_complete(publish())

    async def _publish_outcome(self, entry: _Entry, outcome: BackgroundOutcome) -> None:
        """Publish work that already ran with a bounded summary; a failed save keeps it for a later publish to retry.

        An interruption of a job that restarts continue, whose reply was stopped, says the user stopped it: every
        path that ends such a job instead of continuing it publishes here.
        """
        if outcome.status == "interrupted" and entry.control.reply_stopped and self._continues(entry.job):
            outcome = BackgroundOutcome("interrupted", _REPLY_STOPPED_REASON)
        text = outcome.result
        job = _updated(
            entry.job,
            status=outcome.status,
            result=text[:_JOB_SUMMARY_MAX_CHARS] if text is not None else None,
            summary_truncated=text is not None and len(text) > _JOB_SUMMARY_MAX_CHARS,
            has_result_payload=outcome.result_payload is not None,
        )
        try:
            await self._publish(entry, job, outcome.result_payload)
        except Exception:
            self._apply_published(entry, job, saved=False, payload=outcome.result_payload)
            self.changed.set()
            raise

    async def read_payload(self, job: BackgroundJob) -> EncodedResultPayload:
        """Read a snapshot's payload outside the lock; one expiry deleted since is unavailable."""
        self._ensure_open()
        entry = self._entries.get(job.job_id)
        unsaved = entry.unsaved_payload if entry is not None else None
        if unsaved is not None:
            return await asyncio.to_thread(lambda: deepcopy(unsaved))
        payload_json = await self._store.load_payload(job.job_id)
        if payload_json is None:
            raise JobUnavailableError(_UNAVAILABLE)
        return await asyncio.to_thread(json.loads, payload_json)

    async def recover(self) -> None:
        """Restore the jobs this runtime took over, never replaying execution.

        An unfinished job ends as the restart left it, except one kept for `continue_stopped` (`_keeps`). A runtime
        that a newer one replaced refuses, rather than adopting that runtime's jobs.
        """
        async with self._lock:
            self._ensure_open()
            await self._store.require_ownership()
            self._cold_ended_rooms = await self._store.load_ended_rooms()
            pending = [saved for saved in await self._store.load_startup() if saved.job_id not in self._entries]
            # LEGACY_COMPAT: Cold full-digest job rows.
            # Legacy format: retained cold jobs have 64-hex IDs.
            # Last legacy release: v2026.12.351; this branch uses 16-hex IDs for new tool calls.
            # Handling: read only legacy IDs during recovery so replays use the saved key without point
            # lookups on fresh admissions.
            # Coverage: tests/test_tool_job_execution.py::test_managed_call_reattaches_to_consumed_legacy_job_after_restart.
            self._cold_legacy_ids = await self._store.load_cold_ids(length=64)
            if not pending:
                return
            for job in await asyncio.to_thread(_parse_saved_jobs, pending):
                entry = _Entry(job)
                if entry.job.status not in TERMINAL_STATUSES:
                    await self._settle_stopped(entry)
                self._add_entry(entry)

    def _keeps(self, entry: _Entry, settled: BackgroundOutcome) -> bool:
        """Whether a job a restart stopped stays running, to be continued, instead of ending as ``settled``.

        Only an interruption is undecided: an outcome the job's own work or its cleanup reached stands. Only a job
        that worked, of a kind the runtime's creator continues, stays: one with a cancel request or waiting for a
        person's decision ends, as does one whose reply was stopped. The call of a workflow run that waited for an
        approval stays too (`_stopped_while_working`).
        """
        job = entry.job
        return (
            settled.status == "interrupted"
            and not (job.kind == "workflow" and settled.result_payload is not None)
            and _stopped_while_working(job)
            and not entry.control.reply_stopped
            and self._continues(job)
        )

    async def _settle_stopped(self, entry: _Entry) -> None:
        """Clean up what a restart stopped and end the job, or keep it for `continue_stopped`; the caller holds the lock.

        Only work the restart cut short is interrupted by it; a cancellation saved before it is not. A Stop the
        process that recorded it did not live to apply to the job is read from the reply's record, so the job ends as
        one whose reply was stopped (`_publish_outcome`).
        """
        cancelled = entry.job.status == "cancel_requested"
        entry.control.cancel(shutdown=not cancelled)
        if self._reply_stopped is not None and self._continues(entry.job):
            try:
                entry.control.reply_stopped = await self._reply_stopped(entry.job)
            except Exception:
                # A record that cannot be read ends its job as stopped, and the other jobs still recover.
                logger.warning("Reply of a stopped job is unreadable", job_id=entry.job.job_id, exc_info=True)
                entry.control.reply_stopped = True
        outcome = await self._cleanup(entry)
        settled = self._settled(entry, outcome, _stopped_outcome(cancelled=cancelled, cause="restart"))
        if self._keeps(entry, settled):
            # Its next cause of stopping, a cancel or another restart, is told apart from this one.
            entry.control, entry.interruption = JobControl(job_id=entry.job.job_id), settled
        else:
            await self._publish_outcome(entry, settled)

    @staticmethod
    def _awaits_continuation(entry: _Entry) -> bool:
        return entry.interruption is not None and entry.task is None and _stopped_while_working(entry.job)

    def awaiting_continuation(self) -> tuple[BackgroundJob, ...]:
        """Return the jobs a restart stopped that wait for `continue_stopped`, which continues or settles each."""
        return tuple(entry.job for entry in self._live.values() if self._awaits_continuation(entry))

    def stopped_by_restart(self, key: ConversationKey) -> tuple[BackgroundJob, ...]:
        """Return one conversation's jobs that a restart stopped and that go on: they were continued, or wait to be.

        A job being cancelled is left out, and so is one whose requester's access is unresolved or gone.
        """
        entries = self._by_conversation.get(_owner_bucket(key), {})
        return tuple(
            entry.job
            for entry in entries.values()
            if entry.interruption is not None
            and entry.job.status in _RUNNING_STATUSES
            and not is_workflow_node_job(entry.job)
            and self._grant(entry.job) == "allowed"
        )

    async def continue_stopped(self, job_id: str, spec: JobSpec | BackgroundOutcome | None) -> None:
        """Run a job a restart stopped on as ``spec``, settle a decided outcome, or end it interrupted when None.

        A job that was continued, cancelled, or settled since it was listed is left alone. A Stop of its reply that
        marked it while it waited ends it, and it stays as it is while its requester's access is no longer allowed:
        revocation cancels it, or a later pass continues it.
        """
        async with self._lock:
            self._ensure_open(accepting=True)
            entry = self._entries.get(job_id)
            if entry is None or entry.interruption is None or not self._awaits_continuation(entry):
                return
            if isinstance(spec, BackgroundOutcome):
                await self._publish_outcome(entry, spec)
            elif spec is None or entry.control.reply_stopped:
                await self._publish_outcome(entry, entry.interruption)
            elif self._grant(entry.job) == "allowed":
                await run_coroutine_until_complete(self._relaunch(entry, spec))

    async def _relaunch(self, entry: _Entry, spec: JobSpec) -> None:
        """Save a stopped job with the adapter it continues on, then launch it; callers finish this first.

        The save comes first, so a later restart finds what the job ran. The requester's access is checked again
        after it, with no await before the task's creation. A Stop of the job's reply that lands from here on has the
        effect a Stop has on a working job (`cancel_stopped_reply`): the job is refused its next approval.
        """
        job = _updated(entry.job, adapter=spec.adapter)
        source = spec.adapter.get(SOURCE_TURN_KEY, entry.job.adapter.get(SOURCE_TURN_KEY))
        # A job that goes on with the turn that waited for approvals still waits; any other works.
        await self._publish(
            entry,
            job if waited_for_approval(job) else replace(job, status="running"),
            adapter=_canonical_job_adapter(job, source, job_turn_restrictions(entry.job)),
        )
        if self._shutting_down:
            entry.control.cancel(shutdown=True)
        elif self._grant(entry.job) == "allowed":
            entry.cancel = spec.cancel
            entry.task_cancelled = False
            entry.task = asyncio.create_task(self._run(entry, spec.operation), name=f"tool-job:{entry.job.job_id}")

    def _job_delivered(self, job: BackgroundJob) -> bool:
        return job.status in TERMINAL_STATUSES and self._outcome_saved(job.job_id)

    def _job_standing(self, job_id: str) -> str:
        """Return what this runtime knows of *job_id*: `absent`, `stopped`, `ended`, or `held`."""
        job = self.retained_job(job_id)
        if job is None:
            return "absent"
        if self._job_delivered(job):
            return "stopped" if job.status in ("cancelled", "denied") else "ended"
        return "held"

    def _undelivered_jobs(self) -> frozenset[str]:
        """Return the job IDs whose terminal outcome has not been saved yet."""
        return frozenset(job.job_id for job in self.retained_jobs() if not self._job_delivered(job))

    async def start_spec(
        self,
        job_id: str,
        spec: JobSpec,
        *,
        owner: ToolExecutionIdentity,
        depth: int,
        source_kind: str | None = None,
        silent: bool = False,
    ) -> tuple[BackgroundJob, JobClaim | None]:
        """Start a prepared *spec* as *job_id* for *owner* at *depth*, passing the live adapter reference."""
        return await self.start(
            job_id,
            tool_name=spec.tool_name,
            depth=depth,
            kind=spec.kind,
            toolkit_name=spec.toolkit_name,
            source_kind=source_kind,
            silent=silent,
            adapter=spec.adapter,
            owner=owner,
            operation=spec.operation,
            cancel=spec.cancel,
            pre_execution_approval=spec.pre_execution_approval,
            progress_revision=spec.progress_revision,
        )

    def _reattach_entry(
        self,
        existing: _Entry,
        job: BackgroundJob,
        owner: ToolExecutionIdentity,
        depth: int,
    ) -> tuple[_Entry, bool]:
        entry, readable = self._check_waited_entry(existing, owner, depth)
        if _admitted_operation(entry.job) != _admitted_operation(job):
            raise JobAccessError(_UNAVAILABLE)
        return entry, readable

    async def start(
        self,
        job_id: str,
        *,
        tool_name: str,
        depth: int,
        kind: str = "tool",
        toolkit_name: str | None = None,
        source_event_id: str | None = None,
        source_kind: str | None = None,
        silent: bool = False,
        adapter: dict[str, Any],
        owner: ToolExecutionIdentity,
        operation: _Operation,
        cancel: _Cleanup | None = None,
        reattach: bool = False,
        reply_id: str | None = None,
        reply_stop_order: int | None = None,
        span_stopped: Callable[[], bool] | None = None,
        pre_execution_approval: bool = False,
        progress_revision: int | None = None,
    ) -> tuple[BackgroundJob, JobClaim | None]:
        """Durably accept exact operation ownership before spawning execution, claiming its outcome for the caller.

        A job whose reply span ``span_stopped`` says a Stop reached is cancelled before it runs.
        The claim is taken after the last await, so a cancelled start leaves no claim its caller never received.
        """
        async with self._lock:
            self._ensure_open(accepting=True)
            job = BackgroundJob(
                job_id=job_id,
                owner=self._canonical_owner(owner),
                tool_name=tool_name,
                depth=depth,
                kind=kind,
                toolkit_name=toolkit_name,
                source_event_id=source_event_id,
                source_kind=source_kind,
                silent=silent,
                # A subagent job updates this exact mapping; owns_execution verifies its identity.
                adapter=adapter,
                reply_id=reply_id,
                reply_stop_order=reply_stop_order,
                progress_revision=progress_revision,
            )
            readable = True
            existing = self._entries.get(job_id)
            if existing is not None:
                if not reattach:
                    msg = "Tool job already exists."
                    raise ToolJobExistsError(msg)
                entry, readable = self._reattach_entry(existing, job, owner, depth)
            elif not owner.session_id or depth < 0 or self._grant(job) != "allowed":
                if not reattach or (cold := await self._find_exact_entry(job_id)) is None:
                    raise JobAccessError(_UNAVAILABLE)
                entry, readable = self._reattach_entry(cold, job, owner, depth)
            else:
                entry = _Entry(job, cancel=cancel)
                try:
                    await run_coroutine_until_complete(
                        self._admit(entry, operation, span_stopped, pre_execution_approval=pre_execution_approval),
                    )
                except ToolJobExistsError:
                    if not reattach or (cold := await self._find_exact_entry(job_id)) is None:
                        raise
                    entry, readable = self._reattach_entry(cold, job, owner, depth)
            snapshot = await self._snapshot(entry)
            if not readable:
                snapshot = _redacted_job(snapshot)
            return snapshot, self._claim_waited_entry(entry, readable=readable, claim=None)

    async def _admit(
        self,
        entry: _Entry,
        operation: _Operation,
        span_stopped: Callable[[], bool] | None,
        *,
        pre_execution_approval: bool,
    ) -> None:
        """Publish accepted ownership, then launch it unless its reply span was stopped; callers finish this first."""
        if span_stopped is not None and span_stopped() and DETACHED_WORKFLOW_ADMISSION in entry.job.adapter:
            raise JobAccessError(CLOSED_DETACHED_ADMISSION)
        job = entry.job
        inherited = None if (context := get_tool_runtime_context()) is None else context.turn_restrictions
        source = self._source_turn() if self._continues(job) else None
        source = job.adapter.get(SOURCE_TURN_KEY) if source is None else source
        adapter = _canonical_job_adapter(job, source, inherited)
        await self._publish(entry, job, accepted=True, adapter=adapter)
        self._add_entry(entry)
        if job.depth and job.reply_id is not None and (parent := current_job_control()) is not None:
            entry.control.reply_stopped |= parent.reply_stopped
        if self._shutting_down:
            entry.control.cancel(shutdown=True)
            return
        if span_stopped is not None and span_stopped():
            await self._request_cancel(entry)
            return
        entry.pre_execution_approval_pending = pre_execution_approval
        entry.task_cancelled = False
        entry.task = asyncio.create_task(self._run(entry, operation), name=f"tool-job:{entry.job.job_id}")
        if pre_execution_approval:
            # Also wake the waiter if the task is cancelled before its operation can signal.
            entry.task.add_done_callback(lambda _task: entry.finish_pre_execution_approval())

    def admission_job_id(self, job_id: str, *, legacy_id: str) -> str:
        """Keep an accepted legacy ID on replay, including one whose consumed snapshot stayed cold."""
        if job_id not in self._entries and (legacy_id in self._entries or legacy_id in self._cold_legacy_ids):
            return legacy_id
        return job_id

    def admission(self, job_id: str) -> asyncio.Lock:
        """Return the lock one delivery of a call holds from preparing its job until the runtime answered its start.

        Deliveries of the same call take turns, so what a refused one takes back was prepared by no other.
        """
        return self._admissions.setdefault(job_id, asyncio.Lock())

    def owns_execution(self, job_id: str, adapter: dict[str, Any]) -> bool:
        """Recognize exact accepted adapter ownership even if its former waiter was cancelled."""
        entry = self._entries.get(job_id)
        return entry is not None and entry.job.adapter is adapter and entry.task is not None

    def finish_pre_execution_approval(self, job_id: str) -> None:
        """Tell the foreground wait that the admitted operation passed its initial approval gate."""
        self._entries[job_id].finish_pre_execution_approval()

    async def record_parent_update(
        self,
        job_id: str,
        *,
        delegation_id: str,
        message: str,
        attachment_ids: Sequence[str],
        kind: Literal["update", "blocker"],
    ) -> ParentUpdate | None:
        """Persist a notification only on the active job of this exact child turn."""
        async with self._lock:
            entry = self._live.get(job_id)
            if (
                entry is None
                or entry.job.status not in _RUNNING_STATUSES
                or job_delegation_id_from_payload(entry.job.kind, entry.job.adapter) != delegation_id
            ):
                return None
            state, update = record_parent_update(
                parent_channel(entry.job),
                message=message,
                attachment_ids=attachment_ids,
                kind=kind,
                created_at=datetime.now(UTC).isoformat(),
            )
            await self._publish(entry, entry.job, parent_channel=state)
            if entry.job.depth and kind == "blocker":
                self.signal_endings()
            return update

    async def acknowledge_parent_updates(self, job_id: str, up_to_seq: int) -> None:
        """Mark a private notice delivered without consuming the job outcome."""
        async with self._lock:
            if (entry := self._entries.get(job_id)) is not None:
                state = parent_channel(entry.job)
                if up_to_seq > state.delivered_seq:
                    await self._publish(entry, entry.job, parent_channel=mark_delivered(state, up_to_seq))

    async def mark_blocker_woke(self, job_id: str, up_to_seq: int) -> None:
        """Count a journaled wake even if its turn has already read the blocker."""
        async with self._lock:
            if (entry := self._entries.get(job_id)) is not None:
                state = parent_channel(entry.job)
                if up_to_seq > state.woke_seq:
                    await self._publish(
                        entry,
                        entry.job,
                        parent_channel=mark_blocker_woke(state, up_to_seq),
                    )

    async def _active_parent_jobs(
        self,
        key: ConversationKey,
        include: Callable[[ParentChannelState], bool],
    ) -> tuple[BackgroundJob, ...]:
        async with self._lock:
            entries = self._by_conversation.get(_owner_bucket(key), {})
            return tuple(
                [
                    await self._snapshot(entry)
                    for entry in _active_parent_entries(entries.values(), include)
                    if entry.job.depth == 0 and entry.job.silent == key.silent and self._grant(entry.job) == "allowed"
                ],
            )

    async def active_parent_update_jobs(self, key: ConversationKey) -> tuple[BackgroundJob, ...]:
        """Return readable running subagent jobs with unacknowledged updates, excluding active waits."""
        return await self._active_parent_jobs(key, lambda state: state.next_seq - 1 > state.delivered_seq)

    async def owned_parent_update_jobs(self, owner: ToolExecutionIdentity, depth: int) -> tuple[BackgroundJob, ...]:
        """Read updates for a managed subagent, without exposing them to the room's reply."""
        async with self._lock:
            entries = self._by_conversation.get(_conversation_key(owner), {})
            return tuple(
                [
                    await self._snapshot(entry)
                    for entry in _active_parent_entries(
                        entries.values(),
                        lambda state: state.next_seq - 1 > state.delivered_seq,
                    )
                    if self._visible(entry, owner, depth)
                ],
            )

    async def active_blocker_jobs(self, key: ConversationKey) -> tuple[BackgroundJob, ...]:
        """Return unread blockers, including those already admitted for a wake."""
        return await self._active_parent_jobs(key, has_unseen_blocker)

    async def wakeable_blocker_jobs(self, key: ConversationKey) -> tuple[BackgroundJob, ...]:
        """Return jobs still eligible to wake their idle caller."""
        return await self._active_parent_jobs(key, can_wake_for_blocker)

    def blocker_follow_up_candidate_keys(self) -> set[ConversationKey]:
        """Return conversations that may have an idle blocker to admit."""
        return {
            key
            for entry in _active_parent_entries(self._live.values(), can_wake_for_blocker)
            if entry.job.depth == 0 and (key := _follow_up_key(entry.job)) is not None
        }

    async def set_awaiting_approval(
        self,
        job_id: str,
        *,
        awaiting: bool,
        pre_execution_approval: bool | None = None,
    ) -> None:
        """Publish the job's approval wait, optionally setting or clearing its pre-execution marker in the same save.

        ``pre_execution_approval=True`` sets the marker, ``False`` clears it, and ``None`` leaves it untouched.
        """
        async with self._lock:
            entry = self._entries[job_id]
            prev_waiting_on = _entry_waiting_on(entry)
            entry.approval_cards_open = awaiting
            marker = pre_execution_approval or None
            patch = None
            if pre_execution_approval is not None and entry.job.adapter.get(PRE_EXECUTION_APPROVAL_KEY) is not marker:
                patch = {PRE_EXECUTION_APPROVAL_KEY: marker}
            await self._publish_awaiting(entry, prev_waiting_on, adapter_patch=patch)

    @asynccontextmanager
    async def human_decision_wait(self, job_id: str, *, kind: _HumanWaitKind) -> AsyncIterator[None]:
        """Keep a running job `awaiting_approval` while one of its calls waits for a person, as approval cards do.

        Concurrent waits are counted, so the job is `running` again only when its last wait and its approval cards
        are done, and a Stop of its reply cancels it while any wait remains. If the whole job is being stopped,
        keep its saved wait status so a restart does not take a job that waited for a person for one that worked.
        """
        entry = None
        cancelled = False
        try:
            async with self._lock:
                entry = self._entries[job_id]
                prev_waiting_on = _entry_waiting_on(entry)
                entry.human_waits[kind] += 1
                await self._publish_awaiting(entry, prev_waiting_on)
            yield
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            if entry is not None:
                await run_coroutine_until_complete(self._end_human_wait(entry, kind=kind, cancelled=cancelled))

    async def _end_human_wait(self, entry: _Entry, *, kind: _HumanWaitKind, cancelled: bool) -> None:
        async with self._lock:
            prev_waiting_on = _entry_waiting_on(entry)
            entry.human_waits[kind] -= 1
            if entry.human_waits[kind] <= 0:
                del entry.human_waits[kind]
            # Event-loop teardown also cancels the job task directly, without going through JobControl.
            if cancelled and (
                entry.control.cancelled
                or self._shutting_down
                or (entry.task is not None and entry.task.cancelling() > 0)
            ):
                return
            await self._publish_awaiting(entry, prev_waiting_on)

    async def _publish_awaiting(
        self,
        entry: _Entry,
        prev_waiting_on: JobWaitingOn | None,
        *,
        adapter_patch: Mapping[str, object] | None = None,
    ) -> None:
        """Publish the status and reason for a running job's human wait; the caller holds the lock."""
        waiting_on = _entry_waiting_on(entry)
        running = entry.job.status in _RUNNING_STATUSES
        entry.control.set_human_waiting(waiting_on is not None and running)
        if not running:
            return
        status = "awaiting_approval" if waiting_on is not None else "running"
        if entry.job.status != status or adapter_patch:
            await self._publish(entry, _updated(entry.job, status=status), adapter_patch=adapter_patch)
        elif prev_waiting_on != waiting_on:
            entry.notify_changed()
            self.changed.set()

    async def save_adapter(self, job_id: str, **changes: object) -> None:
        """Save a running job with ``changes`` to its adapter, as the job stands now; an ended job keeps its own."""
        async with self._lock:
            entry = self._entries[job_id]
            if entry.job.status not in TERMINAL_STATUSES:
                await self._publish(entry, _updated(entry.job), adapter_patch=changes)

    async def bind_workflow_run(
        self,
        job_id: str,
        run_id: str,
        owner: str | None,
        title: str | None,
        *,
        progress_revision: int = 0,
    ) -> None:
        """Publish the run binding and its starting cursor in one snapshot."""
        async with self._lock:
            entry = self._entries[job_id]
            if not entry.job.is_terminal:
                await self._publish(
                    entry,
                    _updated(entry.job, progress_revision=max(entry.progress_revision, progress_revision)),
                    adapter_patch={"workflow": run_id, "workflow_owner": owner, "title": title},
                )

    def workflow_progress_revision(self, job_id: str) -> int:
        """Read the starting cursor for an owned workflow operation, including after recovery."""
        return self._entries[job_id].progress_revision

    async def publish_progress_revision(self, job_id: str, revision: int) -> None:
        """Persist a workflow settlement cursor so it remains monotonic across room runtime restarts."""
        async with self._lock:
            entry = self._entries[job_id]
            if not entry.job.is_terminal and revision > entry.progress_revision:
                await self._publish(entry, replace(entry.job, progress_revision=revision))

    async def wait_for_workflow_binding(
        self,
        job_id: str,
        *,
        deadline: float | None,
        release: asyncio.Event | None = None,
    ) -> BackgroundJob:
        """Rendezvous with a binding or terminal outcome, or make the job available provisionally."""
        clock = asyncio.get_running_loop().time
        while True:
            async with self._lock:
                entry = self._entries[job_id]
                if entry.job.adapter.get("workflow") is not None or entry.job.is_terminal:
                    return await self._snapshot(entry)
                remaining = None if deadline is None else deadline - clock()
                if (release is not None and release.is_set()) or (remaining is not None and remaining <= 0):
                    entry.provisional_handle = True
                    return await self._snapshot(entry)
                changed = entry.changed
            await _changed_or_released(changed, None, timeout=remaining, release=release)

    async def _run(self, entry: _Entry, operation: _Operation) -> None:
        slot = entry.progress = LatestProgress()
        outcome = None
        try:
            try:
                with (
                    # A newer human message releases replies, never the background work they wait for.
                    pending_human_messages_context(None),
                    without_active_run(),
                    # The job is not part of an approval continuation that starts it: a run the job resumes with
                    # approvals of its own never reads that continuation's receipt.
                    without_approval_receipt(),
                    # The reply span that started the job may end first; the job owns its calls' outcome.
                    recording_tool_calls(None),
                    job_control_context(entry.control),
                    # Managed jobs outlive the reply that started them, so they never inherit its shell scope.
                    bind_shell_background_scope(None),
                    # A run the job makes is told of no newer message: the reply that waits for the job is.
                    queued_message_signal_context(None),
                    tool_progress_reporter(slot.report, forward=True),
                ):
                    async with execution_resources():
                        outcome = await operation()
            except Exception as error:
                outcome = BackgroundOutcome("failed", failure_text(error))
            except asyncio.CancelledError:
                if (task := asyncio.current_task()) is not None and task.cancelling():
                    raise  # Requested cancellation: runtime-owned, or external teardown.
                if entry.control.reply_stopped:
                    await self.request_cancel(entry.job.job_id)
                    raise
                # The operation raised cancellation itself; settle it so waiters and delivery see an outcome.
                outcome = BackgroundOutcome("cancelled", _CANCELLED_REASON)
            finally:
                slot.seal()
            async with self._lock:
                if not entry.control.cancelled and entry.job.status not in TERMINAL_STATUSES:
                    try:
                        await self._publish_outcome(entry, outcome)
                    except Exception:
                        logger.exception(
                            "Tool job outcome save failed; retaining it in memory",
                            job_id=entry.job.job_id,
                        )
        finally:
            if outcome is None and entry.progress is slot:
                slot.take()
                entry.progress = None
            # Runtime-owned cancellation and shutdown settle with this outcome; external teardown leaves it to recovery.
            if entry.control.cancelled:
                entry.stopped_outcome = outcome

    @staticmethod
    def _snapshot_fields(entry: _Entry) -> BackgroundJob:
        job = entry.job
        # Adapter patches replace top-level keys. Deep-copy only the snapshot the caller will see.
        return replace(
            job,
            adapter=job.adapter.copy(),
            progress_revision=entry.progress_revision if job.kind == "workflow" else None,
        )

    async def _snapshot(self, entry: _Entry) -> BackgroundJob:
        """Copy a job's metadata, with its latest redacted progress while it runs."""
        raw_progress = None if entry.progress is None else entry.progress.read()
        return await run_blocking_until_complete(_copy_display_job, self._snapshot_fields(entry), raw_progress)

    async def _unclaimed_wait(
        self,
        entry: _Entry,
        *,
        readable: bool,
        on_release: Callable[[], None] | None,
    ) -> _JobWait:
        if on_release is not None and not entry.job.is_terminal:
            on_release()
        job = await self._snapshot(entry)
        if readable:
            return _JobWait(job)
        return _JobWait(_redacted_job(job), access_pending=True)

    async def _list_cold_jobs(
        self,
        owner: ToolExecutionIdentity,
        depth: int,
        hot_ids: set[str],
        needed: int,
        *,
        hot_terminal: Sequence[tuple[int, BackgroundJob]],
    ) -> list[tuple[int, BackgroundJob]]:
        """Read cold rows until the terminal window is full or remaining rows cannot improve it."""
        assert owner.session_id
        batch_size = min(max(needed, 20), 100)
        after_updated_at_us: int | None = None
        after_job_id: str | None = None
        cold: dict[str, tuple[int, BackgroundJob]] = {}
        while len(cold) < needed:
            self._ensure_open()
            rows = await self._store.load_listable(
                recipient=owner.recipient,
                room_id=owner.room_id,
                session_id=owner.session_id,
                limit=batch_size,
                after_updated_at_us=after_updated_at_us,
                after_job_id=after_job_id,
            )
            candidates = {row.job_id: row for row in rows if row.job_id not in hot_ids}
            for job in await self._parse_cold_rows(tuple(candidates.values())):
                # A row promoted during parsing must not bypass its hot entry's visibility.
                if job.job_id not in self._entries and self._visible(_Entry(job), owner, depth):
                    cold[job.job_id] = candidates[job.job_id].updated_at_us, job
                    if len(cold) == needed:
                        break
            if len(rows) < batch_size:
                break
            after_updated_at_us, after_job_id = rows[-1].updated_at_us, rows[-1].job_id
            remaining = needed - len(cold)
            if 0 < remaining <= len(hot_terminal):
                cutoff_us, cutoff_job = hot_terminal[remaining - 1]
                # All visible cold rows seen so far sort at or before this cursor.
                # If enough hot rows do too, no unread row can enter the window.
                if (-after_updated_at_us, after_job_id) >= (-cutoff_us, cutoff_job.job_id):
                    break
        return list(cold.values())

    def peer_channels(self, job_id: str, storage_root: Path, prefix: str) -> Iterator[SteeringChannel]:
        """Yield allowed, live peers in the same conversation, newest first."""
        sender = self.retained_job(job_id)
        if sender is None or sender.status not in _RUNNING_STATUSES or self._grant(sender) != "allowed":
            return
        root = storage_root.resolve()
        group = self._by_conversation.get(_conversation_key(sender.owner), {})
        for entry in reversed(group.values()):
            job = entry.job
            if job.job_id == job_id or job.kind != "delegation" or job.silent != sender.silent:
                continue
            if job.status not in _RUNNING_STATUSES or entry.cancel_in_flight or is_workflow_node_job(job):
                continue
            child = job.adapter["child"]
            subagent_id = child["subagent_id"]
            if not subagent_id.startswith(prefix) or child.get("worker_sandbox") is not None:
                continue
            channel = find_steering_channel(root, subagent_id)
            if (
                channel is not None
                and channel.job_id == job.job_id
                and not channel.closed
                and self._grant(job) == "allowed"
            ):
                yield channel

    async def list_jobs(
        self,
        *,
        owner: ToolExecutionIdentity,
        depth: int,
        limit: int = 20,
        offset: int = 0,
    ) -> list[BackgroundJob]:
        """Discover authorized jobs, active first then recent outcomes, without consuming them."""
        validate_job_list_bounds(limit, offset)
        hot_active: list[tuple[BackgroundJob, str | None]] = []
        hot_terminal: list[BackgroundJob] = []
        async with self._lock:
            self._ensure_open()
            if not owner.session_id:
                return []
            group = self._by_conversation.get(_conversation_key(owner), {})
            hot_ids = set(group)  # Even invisible hot jobs shadow their saved rows.
            for entry in group.values():
                if _returned_inline(entry) or is_workflow_node_job(entry.job) or not self._visible(entry, owner, depth):
                    continue
                job = entry.job
                snapshot = self._snapshot_fields(entry)
                if job.status in TERMINAL_STATUSES:
                    hot_terminal.append(snapshot)
                else:
                    hot_active.append((snapshot, None if entry.progress is None else entry.progress.read()))
        end = offset + limit
        hot_active.sort(key=lambda item: (-tool_job_updated_at_us(item[0].updated_at), item[0].job_id))
        ordered = hot_active
        if len(hot_active) < end:
            needed = end - len(hot_active)
            terminal = [(tool_job_updated_at_us(job.updated_at), job) for job in hot_terminal]
            terminal.sort(key=lambda item: (-item[0], item[1].job_id))
            try:
                terminal.extend(await self._list_cold_jobs(owner, depth, hot_ids, needed, hot_terminal=terminal))
            except RuntimeError:
                self._ensure_open()  # Shutdown can close the journal while an unlocked read waits.
                raise
            self._ensure_open()
            terminal.sort(key=lambda item: (-item[0], item[1].job_id))
            ordered = [*hot_active, *((job, None) for _, job in terminal)]
        page = ordered[offset:end]
        return await asyncio.to_thread(lambda: [_copy_display_job(job, raw) for job, raw in page])

    async def wait(  # noqa: C901, PLR0911, PLR0912, PLR0915 - Wake priorities are ordered under one lock.
        self,
        job_id: str,
        *,
        owner: ToolExecutionIdentity,
        depth: int,
        timeout: float | None = None,  # noqa: ASYNC109
        claim: JobClaim | None = None,
        approval_timeout: float | None = None,
        work_timeout: float | None = None,
        while_waiting_on: str | None = None,
        pause_on_human_wait: Callable[[], AbstractContextManager[None]] | None = None,
        after_revision: int | None = None,
        release: asyncio.Event | None = None,
        on_release: Callable[[], None] | None = None,
        has_unnoticed_endings: Callable[[tuple[BackgroundJob, ...]], bool] | None = None,
        room_endings: Callable[[], Awaitable[tuple[BackgroundJob, ...]]] | None = None,
    ) -> _JobWait:
        """Wait without cancelling execution, keeping or taking the outcome's claim unless another waiter has.

        An unread blocker releases the wait even if it predates the wait or already triggered an idle follow-up.
        ``approval_timeout`` bounds how long the wait lasts once the job awaits approval, from when this wait sees it
        ask, however long the job ran before; ``work_timeout`` bounds the time the job spends not awaiting approval
        during this wait. A default service wait also gives the initial approval check its own ``approval_timeout``
        so the zero work budget cannot detach the caller before policy is evaluated. ``timeout`` bounds it all.
        ``while_waiting_on`` returns early if the live reason for an ongoing human wait does not match.
        A shell's ``on_release`` closes its foreground observation synchronously when its wait yields live work.
        """
        timeout = validate_wait_seconds(timeout, argument="wait_timeout")
        started = asyncio.get_running_loop().time()
        deadline = None if timeout is None else started + timeout
        approval_deadline: float | None = None
        work = (
            None
            if work_timeout is None
            else _WorkAllowance(work_timeout, started, None if approval_timeout is None else started + approval_timeout)
        )
        retained = False
        async with self._lock:
            entry, readable = await self._waited_entry(job_id, owner, depth)
            job_id = entry.job.job_id
            if readable and after_revision is not None:
                if entry.job.kind != "workflow":
                    msg = "after_revision is only supported for workflow jobs."
                    raise ValueError(msg)
                if not entry.job.is_terminal and after_revision > entry.progress_revision:
                    msg = (
                        f"after_revision is ahead of the workflow job's current progress_revision ({entry.progress_revision}). "
                        "Retry with the current revision."
                    )
                    raise ValueError(msg)
            claim = self._claim_waited_entry(entry, readable=readable, claim=claim)
            if claim is None:
                return await self._unclaimed_wait(entry, readable=readable, on_release=on_release)
        # A newer human message in the waiting reply's own conversation releases the wait unless the mid-turn judge
        # lets it wait; the job runs on.
        human = current_pending_human_messages()
        # One message waiter spans the loop, so a job change never cancels the judgment it may be awaiting.
        message: asyncio.Future[None] | None = None
        released = False
        human_wait_pause = _HumanWaitPause(pause_on_human_wait)
        try:
            while True:
                # Listen before reading so an ending during the read still triggers another check.
                endings = self._endings if room_endings is not None else None
                unnoticed = () if room_endings is None else await room_endings()
                async with self._lock:
                    _, readable = await self._waited_entry(job_id, owner, depth)
                    if not readable:
                        return await self._unclaimed_wait(entry, readable=False, on_release=on_release)
                    if entry.job.status in TERMINAL_STATUSES:
                        # A released claim can be taken again unless another waiter has claimed the outcome since.
                        claim = self._claim_for(entry, claim)
                        snapshot = await self._snapshot(entry)
                        retained = claim is not None
                        return _JobWait(snapshot, claim)
                    state = parent_channel(entry.job)
                    if has_unseen_blocker(state):
                        snapshot = await self._snapshot(entry)
                        await self._publish(entry, entry.job, parent_channel=mark_delivered(state, state.next_seq - 1))
                        return _JobWait(snapshot, wake_reason="blocker" if after_revision is not None else None)
                    if (
                        depth
                        and has_unnoticed_endings is not None
                        and any(
                            self._visible(other, owner, depth)
                            for other in _active_parent_entries(
                                self._by_conversation.get(_conversation_key(owner), {}).values(),
                                has_unseen_blocker,
                            )
                        )
                    ):
                        return _JobWait(await self._snapshot(entry), wake_reason="blocker")
                    if after_revision is not None and entry.progress_revision > after_revision:
                        return _JobWait(await self._snapshot(entry), wake_reason="progress")
                    if (
                        has_unnoticed_endings is not None
                        and has_unnoticed_endings(self._ended_for_owner(owner, depth, exclude=job_id))
                    ) or any(
                        (other := self._entries.get(job.job_id)) is not None
                        and other.claim is None
                        and _follow_up_candidate_key(other.job) is not None
                        and self._visible(other, owner, depth)
                        for job in unnoticed
                    ):
                        # The next model request delivers the notice independently of this tool result.
                        return _JobWait(await self._snapshot(entry), wake_reason="jobs_ended")
                    now = asyncio.get_running_loop().time()
                    approval_deadline = _approval_deadline(entry.job, approval_timeout, approval_deadline, now)
                    work_deadline = None if work is None else work.deadline(entry, now)
                    ends = [end for end in (deadline, approval_deadline, work_deadline) if end is not None]
                    remaining = min(ends) - now if ends else None
                    awaiting = entry.job.status == "awaiting_approval"
                    early = (
                        released
                        or (release is not None and release.is_set())
                        or (while_waiting_on is not None and awaiting and _entry_waiting_on(entry) != while_waiting_on)
                    )
                    if early or (remaining is not None and remaining <= 0):
                        if on_release is not None:
                            on_release()
                        reason = (
                            ("released" if early else "timeout")
                            if after_revision is not None or (release is not None and (early or not depth))
                            else None
                        )
                        return _JobWait(
                            await self._snapshot(entry),
                            wake_reason=reason,
                            wait_guidance=not early and reason is None,
                        )
                    changed = entry.changed
                    if has_unnoticed_endings is not None:
                        endings = self._endings
                human_wait_pause.update(awaiting=awaiting)
                if message is None and human is not None:
                    message = asyncio.ensure_future(human.wait())
                released = await _changed_or_released(
                    changed,
                    message,
                    timeout=remaining,
                    endings=endings,
                    release=release,
                )
        finally:
            human_wait_pause.close()
            if message is not None:
                message.cancel()
            if not retained:
                await self.release_wait(job_id, claim)

    def hold_inline(self, job_id: str, claim: JobClaim) -> None:
        """Treat a claimed outcome as the result of the call that started the job while that call's reply runs."""
        entry = self._entries.get(job_id)
        if entry is not None and entry.claim == claim:
            entry.inline_claim = claim

    async def release_wait(self, job_id: str, claim: JobClaim | None) -> None:
        """Release an unpersisted claim so completion can still be delivered, even if the caller is cancelled again."""
        await self.release_waits(((job_id, claim),))

    async def release_waits(self, waits: Sequence[tuple[str, JobClaim | None]]) -> None:
        """Release every matching unpersisted claim in one lock acquisition, even if the caller is cancelled."""
        if not waits:
            return

        async def release() -> None:
            async with self._lock:
                released = False
                for job_id, claim in waits:
                    entry = self._entries.get(job_id)
                    if entry is not None and claim is not None and entry.claim == claim:
                        self._clear_claim(entry)
                        released = True
                if released:
                    self.changed.set()

        await run_coroutine_until_complete(release())

    async def acknowledge_wait(
        self,
        job_id: str,
        claim: JobClaim | None,
        *,
        returned_inline: bool = False,
        adapter: Mapping[str, Any] | None = None,
    ) -> None:
        """Mark the claimed outcome consumed, only after the exact parent tool result has been durably saved.

        ``returned_inline`` says that tool result belongs to the call that started the job, and ``adapter`` holds
        what the job's kind keeps of its first acknowledgement, which is added to the job's adapter.
        """
        errors = await self.acknowledge_waits(
            (AcknowledgeWait(job_id, claim, returned_inline=returned_inline, adapter=adapter),),
        )
        if errors:
            raise errors[0][1]

    async def acknowledge_waits(self, waits: Sequence[AcknowledgeWait]) -> tuple[tuple[str, Exception], ...]:
        """Mark every valid claimed outcome consumed in one journal write; return per-claim validation errors."""
        if not waits:
            return ()
        async with self._lock:
            self._ensure_open()
            errors: list[tuple[str, Exception]] = []
            batch: list[_PendingUpdate] = []
            seen: set[str] = set()
            for wait in waits:
                entry = await self._find_exact_entry(wait.job_id)
                if entry is None:
                    errors.append((wait.job_id, KeyError(wait.job_id)))
                    continue
                if wait.job_id in seen or wait.claim is None or entry.claim != wait.claim:
                    errors.append((wait.job_id, ValueError("Tool job wait claim no longer belongs to this waiter.")))
                    continue
                seen.add(wait.job_id)
                job = _acknowledged_job(entry.job, returned_inline=wait.returned_inline, adapter=wait.adapter)
                payload = entry.unsaved_payload if job.has_result_payload else None
                batch.append(_PendingUpdate(entry, job, payload, _approval_end_reason(entry, job)))
            if batch:

                async def publish_batch() -> None:
                    updates = await asyncio.to_thread(_encode_updates, batch)
                    await self._store.save_many(updates)
                    for item in batch:
                        self._apply_published(item.entry, item.job)
                        self._clear_claim(item.entry)
                    self.changed.set()

                # A cancelled caller cannot separate a landed write from its in-memory publication.
                await run_coroutine_until_complete(publish_batch())
            return tuple(errors)

    async def request_cancel(self, job_id: str, *, adapter_patch: Mapping[str, Any] | None = None) -> None:
        """Ask a live job to stop without waiting for it to settle, for a cancel its caller already authorized.

        Save the adapter patch only with a new cancellation request, never over one already made.
        """
        async with self._lock:
            self._ensure_open()
            entry = self._entries.get(job_id)
            if entry is not None and entry.job.status not in TERMINAL_STATUSES:
                await self._request_cancel(entry, adapter_patch=adapter_patch)

    async def cancel(
        self,
        job_id: str,
        *,
        owner: ToolExecutionIdentity,
        depth: int,
        drain: bool = False,
        before_cancel: Callable[[BackgroundJob], Awaitable[None]] | None = None,
        adapter_patch: Mapping[str, Any] | None = None,
    ) -> BackgroundJob:
        """Request cancellation; optionally join its drain before returning the settled job."""
        async with self._lock:
            self._ensure_open(accepting=True)
            entry = await self._entry(job_id, owner, depth)
            if before_cancel is not None:
                await before_cancel(entry.job)
                self._ensure_open(accepting=True)
            pending = entry.drain
            # A durably terminal job no longer has execution to cancel.
            if entry.job.status not in TERMINAL_STATUSES or not entry.saved:
                pending = await self._request_cancel(entry, adapter_patch=adapter_patch)
            if not drain or pending is None:
                return await self._snapshot(entry)
        return await wait_for_future_until_complete(pending)

    async def cancel_and_drain_owned(
        self,
        *,
        owner: ToolExecutionIdentity,
        depth: int = 0,
    ) -> tuple[BackgroundJob, ...]:
        """Stop and join this exact owner's jobs and return their rows for settlement, regardless of grant."""
        owner = self._canonical_owner(owner)

        async def drain_owned() -> tuple[BackgroundJob, ...]:
            drains, failures = [], []
            async with self._lock:
                if self._shutting_down or self._closed:
                    return ()  # Shutdown owns these stops and preserves their restart reason.
                entries = [
                    entry
                    for entry in self._by_conversation.get(_conversation_key(owner), {}).values()
                    if entry.job.owner == owner and entry.job.depth == depth and not is_workflow_node_job(entry.job)
                ]
                for entry in entries:
                    if self._shutting_down:
                        break
                    if entry.job.is_terminal and entry.saved and entry.drain is None:
                        continue
                    try:
                        drains.append(await self._request_cancel(entry))
                    except Exception as error:
                        # Stop execution even if the journal refused the cancellation request.
                        failures.append(error)
                        self._cancel_execution(entry)
                        drains.append(self._cancel_drain(entry))
            outcomes = await asyncio.gather(*drains, return_exceptions=True)
            if errors := [*failures, *(outcome for outcome in outcomes if isinstance(outcome, BaseException))]:
                msg = "Could not drain all owned tool jobs"
                raise BaseExceptionGroup(msg, errors)
            return tuple(entry.job for entry in entries)

        return await run_coroutine_until_complete(drain_owned())

    async def cancel_revoked(
        self,
        *,
        grant_snapshot: Callable[[], tuple[object, ...]] | None = None,
        cache_allowed: Callable[[BackgroundJob], bool] = lambda _job: True,
    ) -> None:
        """Withdraw execution whose grant is proven revoked, retaining owned cleanup; a failed job retries next pass."""
        async with self._lock:
            self._ensure_open(accepting=True)
            if not self._live:
                return
            # Read the live authority after acquiring the lock, not before waiting for a concurrent job save.
            snapshot = grant_snapshot() if grant_snapshot is not None else ()
            if len(snapshot) != len(self._revocation_snapshot) or any(
                a is not b for a, b in zip(snapshot, self._revocation_snapshot, strict=True)
            ):
                self._revocation_snapshot = snapshot
                self._revocation_epoch = object()
            epoch = self._revocation_epoch if snapshot else None
            revoked = []
            for entry in self._live.values():
                if epoch is not None and entry.revocation_epoch is epoch:
                    continue
                grant = self._grant(entry.job)
                if grant == "denied":
                    revoked.append(entry)
                elif grant == "allowed" and epoch is not None and cache_allowed(entry.job):
                    entry.revocation_epoch = epoch
            for entry in revoked:
                # One failed job must not block the rest; it retries on the next pass.
                try:
                    await self._request_cancel(entry)
                except Exception:
                    logger.exception("Tool job revocation failed", job_id=entry.job.job_id)

    async def cancel_stopped_reply(self, reply_id: str) -> None:
        """Refuse a stopped reply's jobs every later approval, and cancel those waiting on cards, which denies them.

        A job whose approved call already runs keeps running; any other is cancelled when it next asks or is answered.
        A job a restart continued is such a job again. One that still waits to be continued ends when its turn to
        continue comes (`continue_stopped`), and no later restart continues a stopped reply's job (`_keeps`).
        """
        stopped = [entry for entry in self._entries.values() if entry.job.reply_id == reply_id]
        # Marked before the lock, so a decision already waiting for the lock is refused too.
        for entry in stopped:
            entry.control.reply_stopped = True
        async with self._lock:
            for entry in stopped:
                if entry.job.status == "awaiting_approval" and not self._shutting_down:
                    await self._request_cancel(entry)

    async def _request_cancel(
        self,
        entry: _Entry,
        *,
        adapter_patch: Mapping[str, Any] | None = None,
    ) -> asyncio.Task[BackgroundJob]:
        """Durably request cancellation and return its one drain; the caller holds the runtime lock."""

        async def request() -> asyncio.Task[BackgroundJob]:
            if entry.job.status in _RUNNING_STATUSES:
                entry.cancel_in_flight = True
                try:
                    await self._publish(
                        entry,
                        _updated(entry.job, status="cancel_requested"),
                        adapter_patch=adapter_patch,
                    )
                finally:
                    entry.cancel_in_flight = False
                self._cancel_execution(entry)
            return self._cancel_drain(entry)

        # A cancelled caller cannot separate a durable request from stopping execution and starting its drain.
        return await run_coroutine_until_complete(request())

    @staticmethod
    def _cancel_execution(entry: _Entry) -> None:
        entry.control.cancel()
        entry.cancel_task()

    def _cancel_drain(self, entry: _Entry) -> asyncio.Task[BackgroundJob]:
        if entry.drain is None:
            entry.drain = asyncio.create_task(self._drain_cancel(entry), name=f"tool-job-cancel:{entry.job.job_id}")
            entry.drain.add_done_callback(partial(_report_failed_drain, entry.job.job_id))
        return entry.drain

    async def _drain_cancel(self, entry: _Entry) -> BackgroundJob:
        """Await requested execution, settle it, and return the settled job."""
        try:
            if entry.task is not None:
                await asyncio.gather(entry.task, return_exceptions=True)
            await self._settle(entry, BackgroundOutcome("cancelled", _CANCELLED_REASON))
            async with self._lock:
                return await self._snapshot(entry)
        finally:
            # A failed drain leaves the job for the next canceller, recovery, or shutdown to settle.
            entry.drain = None

    async def _settle(self, entry: _Entry, default: BackgroundOutcome) -> None:
        """Clean up stopped execution and publish its terminal outcome, or retry saving one that already settled.

        A job a shutdown stopped that the next start may continue (`_keeps`) stays as it is saved.
        """
        settling = entry.job.status not in TERMINAL_STATUSES
        outcome = await self._cleanup(entry) if settling else None
        async with self._lock:
            if settling:
                settled = self._settled(entry, outcome, default)
                if not self._keeps(entry, settled):
                    await self._publish_outcome(entry, settled)
            elif not entry.saved:
                await self._publish(entry, entry.job)

    async def _cleanup(self, entry: _Entry) -> BackgroundOutcome | None:
        try:
            # Cleanup runs under the job's control, so its adapter can tell a shutdown or restart from a cancellation.
            with job_control_context(entry.control):
                outcome = await entry.cancel(entry.job) if entry.cancel is not None else None
                if outcome is None:
                    outcome = await self._cancel(entry.job)
        except JobRecoveryBlockedError:
            raise
        except Exception as error:
            return BackgroundOutcome(
                "failed",
                f"Job cleanup failed; external side effects may still be active: {failure_text(error)}",
            )
        return outcome

    @staticmethod
    def _settled(entry: _Entry, outcome: BackgroundOutcome | None, default: BackgroundOutcome) -> BackgroundOutcome:
        """Choose the terminal outcome, consuming the stopped one, after owned execution and cleanup settle."""
        stopped, entry.stopped_outcome = entry.stopped_outcome, None
        # A cleanup that completed, failed, or was denied outranks the terminal outcome execution stopped with.
        decided = outcome is not None and outcome.status in {"completed", "failed", "denied"}
        if not decided and stopped is not None and stopped.status in TERMINAL_STATUSES:
            outcome = stopped
        return outcome if outcome is not None and outcome.status in TERMINAL_STATUSES else default

    def _ended_for_owner(
        self,
        owner: ToolExecutionIdentity,
        depth: int,
        *,
        exclude: str | None = None,
    ) -> tuple[BackgroundJob, ...]:
        owner = self._canonical_owner(owner)
        ended = (
            self._snapshot_fields(entry)
            for entry in self._by_conversation.get(_conversation_key(owner), {}).values()
            if (job := entry.job).job_id != exclude
            and job.owner == owner
            and job.depth == depth
            and job.status in TERMINAL_STATUSES
            and not job.consumed
            and not job.returned_inline
            and entry.claim is None
            and not job.is_service
            and not is_workflow_node_job(job)
            and self._grant(job) == "allowed"
            and job_visible_to_current_follow_up(job)
            and (
                DETACHED_WORKFLOW_ADMISSION not in job.adapter or "workflow" in job.adapter or entry.provisional_handle
            )
        )
        return tuple(sorted(ended, key=lambda job: (job.created_at, job.job_id)))

    async def ended_for_owner(self, owner: ToolExecutionIdentity, depth: int = 0) -> tuple[BackgroundJob, ...]:
        """Read the exact owner's unclaimed endings without relying on a Matrix conversation key."""
        async with self._lock:
            return () if self._closed else self._ended_for_owner(owner, depth)

    def owned_job_counts(self, owner: ToolExecutionIdentity, depth: int, delegation_id: str) -> tuple[int, int]:
        """Count the jobs this lead turn still has running or unread."""
        running = sum(
            entry.job.adapter.get(PARENT_DELEGATION_ID_KEY) == delegation_id
            and entry.job.status in _RUNNING_STATUSES
            and self._visible(entry, owner, depth)
            for entry in self._by_conversation.get(_conversation_key(owner), {}).values()
        )
        unread = sum(
            job.adapter.get(PARENT_DELEGATION_ID_KEY) == delegation_id and job.status != "cancelled"
            for job in self._ended_for_owner(owner, depth)
        )
        return running, unread

    async def ended_jobs(self, key: ConversationKey, *, include_cancelled: bool = True) -> tuple[BackgroundJob, ...]:
        """Return one conversation's ended top-level jobs that nobody acknowledged or reads now, oldest first.

        A job stays out while a waiter claims it, while its requester's access is unresolved or gone, and once its
        outcome was acknowledged; a silent schedule's jobs and visible ones are listed apart.
        """
        async with self._lock:
            if self._closed:
                return ()
            ended = [
                await self._snapshot(entry)
                for entry in list(self._follow_up_candidates.get(key, {}).values())
                if entry.job.status in TERMINAL_STATUSES
                and not entry.job.consumed
                and entry.claim is None
                and (include_cancelled or entry.job.status != "cancelled")
                and self._grant(entry.job) == "allowed"
            ]
        return tuple(sorted(ended, key=lambda job: (job.created_at, job.job_id)))

    async def conversation_working_state(self, key: ConversationKey) -> _ConversationWorkingState:
        """Inspect one conversation's approval, active-job, and unconsumed ended-job state.

        Any matching job waiting on approval (including a workflow-node child) marks
        ``awaiting_approval=True`` immediately so the conversation surfaces in Needs You.
        Only non-service, non-workflow-node depth-0 jobs count toward active work or follow-ups.
        """
        async with self._lock:
            if self._closed:
                return _ConversationWorkingState()
            has_active = False
            ended: list[BackgroundJob] = []
            for entry in self._by_conversation.get(_owner_bucket(key), {}).values():
                if entry.job.silent != key.silent:
                    continue
                status = entry.job.status
                if status == "awaiting_approval":
                    return _ConversationWorkingState(awaiting_approval=True)
                if entry.job.depth != 0 or entry.job.is_service or is_workflow_node_job(entry.job):
                    continue
                if status not in TERMINAL_STATUSES:
                    has_active = True
                elif not entry.job.consumed and entry.claim is None and self._grant(entry.job) == "allowed":
                    ended.append(entry.job)
            return _ConversationWorkingState(has_active=has_active, ended_jobs=tuple(ended))

    async def active_job_count(self, key: ConversationKey) -> int:
        """Count this conversation's visible, non-terminal top-level background work without claiming it."""
        async with self._lock:
            return sum(
                entry.job.silent == key.silent
                and entry.job.status not in TERMINAL_STATUSES
                and entry.job.depth == 0
                and not entry.job.is_service
                and not _returned_inline(entry)
                and not is_workflow_node_job(entry.job)
                and self._grant(entry.job) == "allowed"
                and job_visible_to_current_follow_up(entry.job)
                for entry in self._by_conversation.get(_owner_bucket(key), {}).values()
            )

    async def expire_ended(
        self,
        *,
        now: datetime,
        source_finished: Callable[[BackgroundJob], Awaitable[bool]],
    ) -> list[BackgroundJob]:
        """Delete old ended jobs, read or not, whose originating turn has finished, which never lets their call run again.

        A finished turn saved the call's outcome or the job's handle as its result, only a paused run resumes and then
        runs just the calls it waits for, and `source_finished` refuses while the job's session has an open approval
        continuation. An unread result this old is not worth reporting any more.
        Returns the deleted jobs.
        """
        deleted: list[BackgroundJob] = []
        async with self._lock:
            if self._shutting_down:
                return deleted
            candidates = [
                await self._snapshot(entry) for entry in self._entries.values() if self._expirable(entry, now)
            ]
            cold_jobs = await self._parse_cold_rows(
                await self._store.load_expirable(
                    inline_before=now - _INLINE_JOB_RETENTION,
                    ended_before=now - _ENDED_JOB_RETENTION,
                ),
            )
            candidates.extend(job for job in cold_jobs if self._job_expirable(job, now))
        attempted_delete = False
        try:
            for job in candidates:
                if not await source_finished(job):
                    continue
                async with self._lock:
                    if self._shutting_down:
                        return deleted
                    if not await self._is_still_expirable(job, now):
                        continue
                    attempted_delete = True

                    async def delete_job(job_id: str = job.job_id) -> None:
                        await self._store.delete(job_id)
                        self._cold_legacy_ids.discard(job_id)
                        if job_id in self._entries:
                            self._remove_entry(job_id)

                    # A cancelled caller cannot separate the landed deletion from forgetting the job.
                    await run_coroutine_until_complete(delete_job())
                    deleted.append(job)
        finally:
            if attempted_delete:
                await run_coroutine_until_complete(self._refresh_cold_ended_rooms())
        return deleted

    async def _is_still_expirable(self, job: BackgroundJob, now: datetime) -> bool:
        """Return whether *job* still matches its timestamp and retention under the runtime lock."""
        if (entry := self._entries.get(job.job_id)) is not None:
            current = entry.job if entry.claim is None and entry.saved else None
        else:
            saved = await self._store.load_by_id(job.job_id, cold_only=True)
            current = next(iter(_parse_saved_jobs((saved,), skip_invalid=True)), None) if saved is not None else None
        return current is not None and current.updated_at == job.updated_at and self._job_expirable(current, now)

    async def _refresh_cold_ended_rooms(self) -> None:
        """Refresh the cached cold ended-room index without masking an active exception or expiry result."""
        try:
            async with self._lock:
                if not self._shutting_down:
                    self._cold_ended_rooms = await self._store.load_ended_rooms()
        except Exception:
            logger.warning("Failed to refresh cold ended rooms after expiry", exc_info=True)

    @staticmethod
    def _job_expirable(job: BackgroundJob, now: datetime) -> bool:
        retention = _INLINE_JOB_RETENTION if job.returned_inline else _ENDED_JOB_RETENTION
        return job.status in TERMINAL_STATUSES and datetime.fromisoformat(job.updated_at) < now - retention

    def _expirable(self, entry: _Entry, now: datetime) -> bool:
        return entry.claim is None and entry.saved and self._job_expirable(entry.job, now)

    def begin_shutdown(self) -> None:
        """Fence admission and mark active jobs interrupted before unblocking their worker calls."""
        self._shutting_down = True
        self.changed.set()
        self._cancel_active_entries()

    async def quiesce(self) -> None:
        """Drain owned execution while response finalizers can still acknowledge consumed results."""
        if self._shutdown_task is None:
            self._shutting_down = True
            self.changed.set()
            self._shutdown_task = asyncio.create_task(self._shutdown())
        await wait_for_future_until_complete(self._shutdown_task)

    async def shutdown(self) -> None:
        """Refuse further calls once execution and all remaining response owners have drained."""
        try:
            await self.quiesce()
        finally:
            await run_coroutine_until_complete(self._close())

    async def _close(self) -> None:
        """Refuse further calls once every admitted write finished."""
        async with self._lock:
            self._closed = True
            self.changed.set()

    def _cancel_active_entries(self) -> list[asyncio.Task[Any]]:
        tasks: list[asyncio.Task[Any]] = []
        for entry in self._entries.values():
            if entry.cancel_in_flight:
                # Let the explicit request decide the stop reason; locked quiescence handles failed writes.
                continue
            if entry.job.status not in TERMINAL_STATUSES:
                # A cancellation requested before shutdown remains a cancellation.
                entry.control.cancel(shutdown=entry.job.status != "cancel_requested")
            if entry.drain is not None:
                # The cancellation request already cancelled execution; its drain settles it.
                tasks.append(entry.drain)
            elif entry.task is not None and not entry.task.done():
                entry.cancel_task()
                tasks.append(entry.task)
        return tasks

    async def _shutdown(self) -> None:
        """Drain execution and retry unsaved outcomes before the runtime closes."""
        failures = []
        async with self._lock:
            tasks = self._cancel_active_entries()
        await asyncio.gather(*tasks, return_exceptions=True)
        for entry in tuple(self._entries.values()):
            if entry.saved and entry.job.status in TERMINAL_STATUSES:
                continue
            # A job cancelled before the shutdown ends cancelled, as its cleanup was told.
            stopped = entry.control.cancelled and not entry.control.shutdown
            try:
                # Work the shutdown itself cut short may stay running in the saved job, as after a crash.
                await self._settle(entry, _stopped_outcome(cancelled=stopped, cause="shutdown"))
            except Exception as error:
                # A blocked native child stays unsettled for the next recovery; other jobs still settle.
                failures.append(error)
        if failures:
            msg = "Tool job shutdown failed"
            raise ExceptionGroup(msg, failures)

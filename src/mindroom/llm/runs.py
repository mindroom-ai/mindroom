# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Run records and tool executions, with their stored dict shapes, and the pause requirements read from them.

The conversation store splits a record's dict across its run, message, and tool rows (``session_storage/codec.py``).
Keys and ``RunStatus`` strings are also those delegation state holds and those of the Agno-layout run rows, which only
the storage v2 conversion still reads; keys the records do not model are ignored on read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from enum import StrEnum
from time import time
from typing import TYPE_CHECKING, Any, Literal
from uuid import NAMESPACE_URL, uuid5

from mindroom.llm.events import ReportedCall
from mindroom.llm.legacy_run_content import legacy_failure_text
from mindroom.llm.messages import Message, is_own_model_message
from mindroom.llm.usage import Decoded, ProviderCall, RunMetrics
from mindroom.redaction import redact_sensitive_text

if TYPE_CHECKING:
    from collections.abc import Sequence

CHILD_BUDGET_STOP = "mindroom_child_budget_stop"
CHILD_CONTEXT_PEAK = "mindroom_child_context_peak"
PROVIDER_CALLS_INCOMPLETE = "mindroom_provider_calls_incomplete"

type ProviderCalls = tuple[ProviderCall, ...]
EMPTY_PROVIDER_CALLS: Decoded[ProviderCalls] = Decoded(())
RUN_LOOP_STOP_REASON = "mindroom_loop_stop_reason"
RUN_LOOP_STOP_DETAIL = "mindroom_loop_stop_detail"
_PARTIAL_HANDOFF_SEPARATOR = "\n\nPartial text (not a final answer):\n"


def _stored_call_id(stored: Mapping[str, Any]) -> str:
    """Return the call id of an entry stored without one, derived from what it stores so every read agrees."""
    return str(uuid5(NAMESPACE_URL, json.dumps(["mindroom-stored-tool-call", dict(stored)], sort_keys=True)))


def _now() -> int:
    return int(time())


def labeled_partial(cause: str, text: str) -> str:
    """Append a redacted draft without presenting it as a final answer."""
    return f"{cause}{_PARTIAL_HANDOFF_SEPARATOR}{redact_sensitive_text(text)}" if text.strip() else cause


def relabel_partial(text: str, cause: str) -> str | None:
    """Replace an unfinished handoff's cause while preserving any already-rendered partial text."""
    _, marker, partial = text.partition(_PARTIAL_HANDOFF_SEPARATOR)
    return f"{cause}{marker}{partial}" if partial else None


class RunStatus(StrEnum):
    """Lifecycle state of a run; the values are the stored ``status`` strings.

    The members have lower-case names because ``.name`` is persisted too (``mindroom_original_status`` in run metadata
    holds ``"cancelled"``, not ``"CANCELLED"``).
    """

    running = "RUNNING"
    completed = "COMPLETED"
    paused = "PAUSED"
    cancelled = "CANCELLED"
    error = "ERROR"


# LEGACY_COMPAT: Run rows stored with Agno's PENDING or REGENERATED status.
# Legacy format: a stored run ``status`` of ``PENDING``, which Agno 3.0.9's ``Agent`` and ``Team`` gave a run started
# with ``arun(background=True)`` or continued with ``acontinue_run(background=True)`` until it ran, or
# ``REGENERATED``, which their ``continue_run(regenerate=True)`` gave the run a regenerated one replaced, and which
# Agno's history skipped.
# Last legacy release: none; no MindRoom release wrote either, since MindRoom never started or continued an Agno run
# in the background or continued one with ``regenerate=True``, and v2026.10.499 through v2026.10.627 modeled both only
# to read such a row. A stored one is unversioned external input.
# Handling: either status reads as ``ERROR``, a run that did not finish, which never replays as history and settles a
# delegation as failed; every other status reads as stored.
# Coverage: tests/llm/test_codecs.py::test_run_record_reads_every_status_agno_could_store,
#   tests/session_storage/test_codec_rows.py::test_a_row_stored_with_an_agno_only_status_decodes_as_a_run_that_did_not_finish
_UNFINISHED_AGNO_STATUSES = frozenset({"PENDING", "REGENERATED"})


def _stored_status(value: str) -> RunStatus:
    return RunStatus.error if value in _UNFINISHED_AGNO_STATUSES else RunStatus(value)


# The stored keys of the tool-execution fields whose names differ from them.
_STORED_TOOL_KEYS = {"is_error": "tool_call_error", "stop_after_call": "stop_after_tool_call"}


@dataclass(kw_only=True)
class ToolExecution:
    """A tool call with its outcome or the confirmation state a resume uses to answer it."""

    tool_call_id: str
    tool_name: str
    tool_args: dict[str, Any] | None = None
    # Only a finished call observed without output writes earns durable replay proof.
    read_only: bool = False
    # Positive evidence that the call was cancelled before dispatch.
    never_started: bool = False
    is_error: bool | None = None
    result: str | None = None
    child_run_id: str | None = None
    stop_after_call: bool = False
    requires_confirmation: bool | None = None
    confirmed: bool | None = None
    confirmation_note: str | None = None
    approval_type: str | None = None
    # Internal proof that this native dispatch was bound to an owner-run completion tool.
    owner_run_option: str | None = None
    # A confirmation gets a pause ID when the call is planned, so a child job can distinguish approval cards even
    # if a provider reuses a call ID. Older pauses may lack this field.
    pause_id: str | None = None
    # Whether an errored call counts toward the consecutive-tool-failure circuit breaker; transient (not persisted).
    counts_as_tool_failure: bool = field(default=True, compare=False, repr=False)
    # Internal projection of omitted named-worker options, not part of the authored call.
    worker_approval_options: dict[str, object] | None = field(default=None, repr=False)
    # Only the trusted approval decision on this dispatch sets this, never a stored run record.
    human_approved: bool = field(default=False, compare=False, repr=False)
    approved_worker_digest: str | None = field(default=None, compare=False, repr=False)

    @property
    def is_paused(self) -> bool:
        """Whether the run must wait before this call runs or resumes."""
        return bool(self.requires_confirmation)

    @property
    def answer(self) -> str | None:
        """Return the recorded result, or the requester's reason if the call was denied."""
        if self.result is None and self.confirmed is False:
            return self.confirmation_note
        return self.result

    @property
    def call(self) -> ReportedCall:
        """The call as a tool event reports it now: id, name, arguments, and any answer."""
        return ReportedCall(self.tool_call_id, self.tool_name, self.tool_args, self.answer, self.is_error)

    def to_dict(self) -> dict[str, Any]:
        """Return the stored dict: each field not at its default under its stored key, as ``from_dict`` reads it."""
        return {
            _STORED_TOOL_KEYS.get(name, name): value
            for name, value in asdict(self).items()
            if name in _TOOL_DEFAULTS and value != _TOOL_DEFAULTS[name]
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolExecution:
        """Rebuild from a stored dict, ignoring keys this type does not model; an absent key keeps its default.

        A call stored without an id reads with one derived from what it stores, the same on every read.
        """
        # LEGACY_COMPAT: Tool executions and run requirements carry Agno's per-call timing and timestamps.
        # Legacy format: stored tool executions hold ``metrics`` (``start_time``, ``end_time``, ``duration``) and
        # ``created_at``, and stored requirements hold an ISO 8601 ``created_at``, in run rows, summary-row segments,
        # delegation state, and CLI approval payloads; no MindRoom code read them.
        # Last legacy release: v2026.10.542, which wrote them as every earlier release did; replacement: v2026.10.543,
        # whose tool executions and requirements store neither.
        # Handling: the keys are ignored on read and never written again, so a rewritten row drops them.
        # Coverage: tests/llm/test_codecs.py::test_tool_execution_round_trips_agno_dict_minus_dropped_keys,
        #   tests/llm/test_codecs.py::test_stored_fixture_dicts_round_trip_minus_dropped_keys
        # LEGACY_COMPAT: Tool executions from the native delegation driver.
        # Legacy format: `external_execution_required` or `external_execution_silent` on tool execution rows.
        # Last legacy release: v2026.12.646 at removal (`external_execution_silent` last shipped in v2026.10.750).
        # Handling: ignore both keys; completed tool results still load, but external waits are not resumed.
        # Coverage: tests/llm/test_codecs.py::test_completed_delegation_drops_retired_fields
        values = {_TOOL_FIELDS[key]: value for key, value in data.items() if key in _TOOL_FIELDS}
        # LEGACY_COMPAT: Tool executions stored without a call id.
        # Legacy format: a stored tool execution whose ``tool_call_id`` is null, empty, or absent. Agno 2.4.7 stored
        # Ollama's calls so, since Ollama sends no call ids.
        # Last legacy release: v2026.4.35, the last release on Agno 2.4.7; v2026.4.36 moved to Agno 2.5.13, which
        # gives an id-less call a uuid4 id.
        # Handling: the execution reads with an id derived from its stored keys and values, so every read of its
        # row gives the same id and its readers need no missing-id case; two entries storing exactly the same keys
        # and values share it. A row written back stores that id, and every other key reads as stored.
        # Coverage: tests/llm/test_codecs.py::test_a_tool_execution_stored_without_a_call_id_reads_with_the_same_id,
        #   tests/llm/test_codecs.py::test_a_run_whose_tool_executions_have_no_call_ids_still_loads
        if not values.get("tool_call_id"):
            values["tool_call_id"] = _stored_call_id(data)
        # LEGACY_COMPAT: Tool executions stored before replay proof have no `read_only` key.
        # Legacy format: an omitted key (also omitted when false in the current format).
        # Last legacy release: v2026.11.739; its successor stores the key on proven read-only calls.
        # Handling: only a JSON true is proof; absent or invalid values keep the conservative default.
        # Coverage: tests/test_tool_read_only.py::test_tool_execution_persists_only_positive_read_only_proof
        if values.get("read_only") is not True:
            values.pop("read_only", None)
        if values.get("never_started") is not True:
            values.pop("never_started", None)
        return cls(**values)


_STORED_TOOL_FIELDS = tuple(
    item
    for item in fields(ToolExecution)
    if item.name not in {"counts_as_tool_failure", "human_approved", "approved_worker_digest"}
)
# Each tool-execution field by its stored key.
_TOOL_FIELDS = {_STORED_TOOL_KEYS.get(item.name, item.name): item.name for item in _STORED_TOOL_FIELDS}
# Each tool-execution field's default, ``MISSING`` for the call's id and name, which every stored dict holds.
_TOOL_DEFAULTS = {item.name: item.default for item in _STORED_TOOL_FIELDS}


@dataclass(frozen=True, slots=True)
class SettledTool:
    """An immutable tool row owned by a checkpointed loop, never by a dispatcher or a session reader.

    A large result lives outside its row JSON, so the row can share the string held by the result message.
    The digest describes the value, not whether it was written or which run owns its row.
    """

    row: str
    digest: bytes
    external_result: bool
    tool_call_id: str
    result: str | None
    is_error: bool | None
    stop_after_call: bool
    owner_run_option: str | None
    counts_as_tool_failure: bool
    human_approved: bool
    approved_worker_digest: str | None
    # Only the first checkpoint snapshot carries a full encoding when PostgreSQL needs one for the digest.
    checkpoint_row: str | None = field(default=None, repr=False, compare=False)

    @property
    def is_paused(self) -> Literal[False]:
        """Pending approvals never become settled values."""
        return False

    def to_dict(self) -> dict[str, Any]:
        """Decode an independent projection, reusing only the immutable payload."""
        data = json.loads(self.row)
        if self.external_result:
            data["result"] = self.result
        return data

    def editable(self) -> ToolExecution:
        """Return a working execution, including the live fields its durable row omits."""
        return replace(
            ToolExecution.from_dict(self.to_dict()),
            tool_call_id=self.tool_call_id,
            result=self.result,
            counts_as_tool_failure=self.counts_as_tool_failure,
            human_approved=self.human_approved,
            approved_worker_digest=self.approved_worker_digest,
        )


_DENIED_WITHOUT_REASON = "Not approved by requester"


def denial_note_for(reason: str | None) -> str:
    """Return the note the model is told for a denied call: the requester's reason, or that it was not approved."""
    return reason or _DENIED_WITHOUT_REASON


@dataclass(frozen=True)
class RunRequirement:
    """One confirmation a paused run waits on, read from its tool entry.

    A requirement is never stored: an agent run's are its paused tool entries, and a team run's add its paused member
    runs', naming the member (``requirements``). Its decision is recorded on the entry itself, which is what the run
    stores and a resume runs from.
    """

    tool_execution: ToolExecution
    member_agent_id: str | None = None
    member_display_name: str | None = None
    member_run_id: str | None = None

    @property
    def needs_confirmation(self) -> bool:
        """Whether a confirmation decision is still outstanding."""
        return bool(self.tool_execution.requires_confirmation) and self.tool_execution.confirmed is None

    @property
    def confirmation(self) -> bool | None:
        """The decision on a confirmation: True approved, False denied, None undecided."""
        return self.tool_execution.confirmed

    @property
    def denial_note(self) -> str:
        """The note a denied call answers the model with, which ``reject`` always records."""
        execution = self.tool_execution
        if execution.confirmed is not False or execution.confirmation_note is None:
            msg = "This requirement is not a recorded denial"
            raise ValueError(msg)
        return execution.confirmation_note

    def confirm(self, *, human_approved: bool = False, approved_worker_digest: str | None = None) -> None:
        """Approve the call, distinguishing a person's grant from policy alone."""
        if not self.needs_confirmation:
            msg = "This requirement does not require confirmation"
            raise ValueError(msg)
        self.tool_execution.confirmed = True
        self.tool_execution.human_approved = human_approved
        self.tool_execution.approved_worker_digest = approved_worker_digest

    def reject(self, note: str | None) -> None:
        """Deny the call; the model is told ``note``, or that the requester did not approve when it gave none."""
        if not self.needs_confirmation:
            msg = "This requirement does not require confirmation"
            raise ValueError(msg)
        self.tool_execution.confirmed = False
        self.tool_execution.is_error = True
        self.tool_execution.confirmation_note = denial_note_for(note)


@dataclass(kw_only=True)
class FailingTool:
    """A tool whose calls that ran kept failing in one run, which the agent loop stops running past a limit.

    ``failures`` counts the tool's batches since its last success in which a call of it ran and failed, and
    ``last_error`` is the latest such call's error text; ``refusals`` counts the batches since in which the loop refused
    the tool instead of running it.
    """

    failures: int = 0
    last_error: str | None = None
    refusals: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return the stored dict, each field not at its default."""
        return {name: value for name, value in asdict(self).items() if value not in (0, None)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FailingTool:
        """Rebuild from a stored dict; an absent key keeps its default."""
        return cls(
            failures=data.get("failures", 0),
            last_error=data.get("last_error"),
            refusals=data.get("refusals", 0),
        )


@dataclass(kw_only=True)
class _RunRecordCommon:
    """Fields shared by agent and team run records."""

    run_id: str
    session_id: str | None = None
    parent_run_id: str | None = None
    user_id: str | None = None
    status: RunStatus = RunStatus.running
    # What the run's model wrote, before a pause and after each resume, its requests' texts a blank line apart
    # (``joined_texts``), then the line saying why when the loop ends the run for a tool that keeps failing.
    # A pause is in its paused ``tools`` and a failure in ``error``, never here.
    content: str | None = None
    # Why the run failed or was stopped, credentials redacted, set by whatever ended it so: the loop for an ``ERROR``
    # run, and delegation recovery for a child run it fails or cancels. A run its own cancellation stopped has none.
    error: str | None = None
    model: str | None = None
    model_provider: str | None = None
    model_name: str | None = None
    messages: list[Message] = field(default_factory=list)
    tools: list[ToolExecution | SettledTool] | None = None
    # How many of ``tools`` do not count toward the run's tool-call limit: e.g. calls naming no offered function,
    # calls from a cut-off response, or calls skipped because an earlier stage paused. A resume counts the rest.
    uncounted_tool_calls: int = 0
    # Nested calls count against the turn budget but have no individual tool message.
    nested_tool_calls: int = 0
    # The tools whose calls that ran have been failing since their last success, by name; stored so a resume, which a
    # delegation's result can start without anyone deciding, keeps counting them.
    failing_tools: dict[str, FailingTool] = field(default_factory=dict)
    metrics: RunMetrics | None = None
    # Observational detail owned by this run, independent of which messages it keeps for replay.
    provider_calls: list[ProviderCall] = field(default_factory=list)
    # Logical requests started by this turn's lead (or by this member), including earlier attempts of the same turn.
    model_calls: int | None = None
    metadata: dict[str, Any] | None = None
    created_at: int = field(default_factory=_now)
    # The content a resumed run carried from its pause, set by the resume (``resumed_record``); the loop joins what the
    # model writes since to it. Never stored, so a loaded record has none.
    carried_content: str | None = field(default=None, compare=False, repr=False)
    # Transient evidence from earlier attempts of this turn, separate from the current run's stored integrity.
    prior_provider_calls: Decoded[ProviderCalls] = field(default=EMPTY_PROVIDER_CALLS, compare=False, repr=False)

    @property
    def loop_stop_reason(self) -> str | None:
        """Return the runtime stop that prevented a normal model completion, if recorded."""
        reason = (self.metadata or {}).get(RUN_LOOP_STOP_REASON)
        return reason if isinstance(reason, str) else None

    @property
    def model_calls_before_resume(self) -> int:
        """Recover the exact count, or conservatively account for calls from a legacy paused record."""
        if self.model_calls is not None:
            return self.model_calls
        # LEGACY_COMPAT: Paused run without an exact request count.
        # Legacy format: Run records omit model_calls, even when they have already sent requests.
        # Last legacy release: v2026.12.151 (stable base); the unreleased writer stores the logical count.
        # Handling: Conservatively recover spent requests from provider calls and the run's own answers.
        # Coverage: tests/agent_loop/test_run.py::test_an_approved_call_resumes_into_a_completed_run_with_its_result.
        return max(len(self.provider_calls), sum(is_own_model_message(message) for message in self.messages))

    @property
    def counted_tool_calls(self) -> int:
        """Return the tool calls charged to the turn, including nested calls."""
        return len(self.tools or ()) - self.uncounted_tool_calls + self.nested_tool_calls

    @property
    def requirements(self) -> list[RunRequirement]:
        """Return what the run waits on: a requirement for each of its paused tool entries, in call order."""
        return [RunRequirement(tool) for tool in self.tools or () if isinstance(tool, ToolExecution) and tool.is_paused]

    def editable_tools(self) -> list[ToolExecution]:
        """Project any settled entries; active entries keep their dispatcher identity."""
        return [tool.editable() if isinstance(tool, SettledTool) else tool for tool in self.tools or ()]

    def terminal_answer(self, *, folded_answer: str | None = None) -> str | None:
        """Project the final own assistant message, never skipping a tool call or cut-off to find older text."""
        if self.status is not RunStatus.completed or self.error is not None or self.loop_stop_reason is not None:
            return None
        latest = next((message for message in reversed(self.messages) if is_own_model_message(message)), None)
        if latest is None:
            return folded_answer
        if not latest.tool_calls and latest.meta.cut_off_text is None and (text := latest.authored_text()).strip():
            return text
        # A peer continuation can deliberately end with a successful stop-after-call tool.
        if folded_answer is not None and any(
            tool.stop_after_call and tool.is_error is False for tool in self.tools or ()
        ):
            return folded_answer
        return None

    @property
    def handover_content(self) -> str | None:
        """Return what the run shows whoever reads it after it ends: why it failed or was stopped, else its content.

        Chat delivery and a team's document of its members read this. Child handoffs project the terminal answer.
        """
        if self.error is not None:
            return self.error
        return legacy_failure_text(self.content) if self.status is RunStatus.error else self.content

    @property
    def new_handover_content(self) -> str | None:
        """Return what the run hands over (``handover_content``) beyond the text it carried from its pause.

        The reply a resume continues already shows that text, so it adds only this: what the model wrote since the
        resume, or why the run failed or was stopped. A run that was not resumed hands over all of it.
        """
        return self.handover_after(self.carried_content)

    def handover_after(self, baseline: str | None) -> str | None:
        """Return the handover beyond the text the caller has already accounted for."""
        handover = self.handover_content
        carried = (baseline or "").strip()
        if self.error is not None or not carried or handover is None:
            return handover
        if handover == baseline:
            return None
        return handover.removeprefix(carried + _TEXT_SEPARATOR)

    def _scalars_dict(self, identity: Mapping[str, str | None]) -> dict[str, Any]:
        """Return the scalar keys in stored order: the run, its agent or team, then the rest."""
        values: dict[str, Any] = {
            "run_id": self.run_id,
            **identity,
            "session_id": self.session_id,
            "parent_run_id": self.parent_run_id,
            "user_id": self.user_id,
            "content": self.content,
            "error": self.error,
            "model": self.model,
            "model_provider": self.model_provider,
            "model_name": self.model_name,
        }
        result = {key: value for key, value in values.items() if value is not None}
        result["created_at"] = self.created_at
        return result

    # ``tools`` and ``metrics`` are written exactly when set, ``[]`` and ``{}`` included, so a stored row writes back
    # as it reads: older rows hold ``tools = []`` on runs without tool calls, and interrupted-turn records carry no
    # ``metrics`` at all.
    def _metrics_dict(self) -> dict[str, Any]:
        usage: dict[str, Any] = {} if self.metrics is None else {"metrics": self.metrics.to_dict()}
        if self.model_calls is not None:
            usage["model_calls"] = self.model_calls
        if self.provider_calls:
            usage["provider_calls"] = [call.to_dict() for call in self.provider_calls]
        return usage

    def _history_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"messages": [message.to_dict() for message in self.messages]}
        if self.metadata is not None:
            result["metadata"] = self.metadata
        return result

    def _tools_dict(self) -> dict[str, Any]:
        tools = {} if self.tools is None else {"tools": [tool.to_dict() for tool in self.tools]}
        # Written only when some call does not count, so a run whose every call counts stores no key; the same for
        # ``failing_tools``, written only while some tool is failing.
        uncounted = {"uncounted_tool_calls": self.uncounted_tool_calls} if self.uncounted_tool_calls else {}
        nested = {"nested_tool_calls": self.nested_tool_calls} if self.nested_tool_calls else {}
        failing = {name: tool.to_dict() for name, tool in self.failing_tools.items()}
        return tools | uncounted | nested | ({"failing_tools": failing} if failing else {})


_TEXT_SEPARATOR = "\n\n"


def joined_texts(parts: Sequence[str]) -> str:
    """Return a run's texts as its content: one text as it is, several stripped and a blank line apart.

    A resumed run's content joins its carried text and the texts written since, so the text before and after
    a tool call or an approval reads as two paragraphs.
    """
    texts = [part for part in parts if part.strip()]
    if len(texts) <= 1:
        return texts[0] if texts else "".join(parts)
    return _TEXT_SEPARATOR.join(text.strip() for text in texts)


def _common_from_dict(data: Mapping[str, Any], calls: ProviderCalls | None) -> dict[str, Any]:
    tools = data.get("tools")
    metrics = data.get("metrics")
    messages = [Message.from_dict(message) for message in data.get("messages") or []]
    metadata = data.get("metadata")
    # LEGACY_COMPAT: Run rows could carry the native delegation driver's snapshot under `mindroom_delegation`.
    # Last legacy release: v2026.12.646 at removal; the replacement writes no driver state.
    # Handling: discard only that key; preserve other metadata and refuse approvals that no longer match.
    # Coverage: tests/llm/test_codecs.py::test_completed_delegation_drops_retired_fields
    if isinstance(metadata, dict) and "mindroom_delegation" in metadata:
        metadata = {key: value for key, value in metadata.items() if key != "mindroom_delegation"}
    values: dict[str, Any] = {
        "run_id": data["run_id"],
        "session_id": data.get("session_id"),
        "parent_run_id": data.get("parent_run_id"),
        "user_id": data.get("user_id"),
        "status": _stored_status(data.get("status", RunStatus.running.value)),
        "content": data.get("content"),
        "error": data.get("error"),
        "model": data.get("model"),
        "model_provider": data.get("model_provider"),
        "model_name": data.get("model_name"),
        "messages": messages,
        "tools": None if tools is None else [ToolExecution.from_dict(tool) for tool in tools],
        "uncounted_tool_calls": data.get("uncounted_tool_calls", 0),
        "nested_tool_calls": data.get("nested_tool_calls", 0),
        "failing_tools": {
            name: FailingTool.from_dict(tool) for name, tool in (data.get("failing_tools") or {}).items()
        },
        "metrics": None if metrics is None else RunMetrics.from_dict(metrics),
        "provider_calls": list(decode_provider_calls(data).value if calls is None else calls),
        "model_calls": data.get("model_calls"),
        "metadata": metadata,
    }
    if "created_at" in data:
        values["created_at"] = data["created_at"]
    return values


def decode_provider_calls(data: Mapping[str, Any]) -> Decoded[ProviderCalls]:
    """Read attempts from either stored shape; an absent or null list is valid, a malformed one is not."""
    calls = data.get("provider_calls")
    if calls is not None and not isinstance(calls, list):
        return Decoded((), False)
    metadata = data.get("metadata")
    complete = not (isinstance(metadata, Mapping) and metadata.get(PROVIDER_CALLS_INCOMPLETE) is True)
    attempts = []
    for raw in calls or ():
        decoded = ProviderCall.decode(raw)
        complete &= decoded.complete
        if decoded.value is not None:
            attempts.append(decoded.value)
    return Decoded(tuple(attempts), complete)


def provider_calls_from_dicts(value: object) -> ProviderCalls | None:
    """Project only usable attempts for telemetry."""
    return decode_provider_calls({"provider_calls": value}).value or None


@dataclass(kw_only=True)
class RunRecord(_RunRecordCommon):
    """A persisted agent run; a team member run carries the team run as ``parent_run_id``."""

    agent_id: str | None = None
    agent_display_name: str | None = None
    # Compare on resume only; never use a saved key to route calls.
    thread_worker_key: str | None = field(default=None, repr=False)

    def check_thread_worker_key(self, current_key: str | None) -> None:
        """Refuse to continue a run on, off, or between automatic thread workers."""
        if self.thread_worker_key != current_key:
            msg = "The thread worker placement changed while this run was paused; retry the request."
            raise ValueError(msg)

    @property
    def child_budget_stop(self) -> Literal["wrap_up", "stop"] | None:
        """Read the decision saved before a delegated request was restricted or withheld."""
        stop = (self.metadata or {}).get(CHILD_BUDGET_STOP)
        decision = stop.get("decision") if isinstance(stop, dict) else None
        if decision == "wrap_up":
            return "wrap_up"
        return "stop" if decision == "stop" else None

    @property
    def child_workflow_budget_stop(self) -> bool:
        """Whether this stop exhausted shared workflow headroom, not just the node cap."""
        stop = (self.metadata or {}).get(CHILD_BUDGET_STOP)
        return isinstance(stop, dict) and stop.get("workflow_scope") is True

    @property
    def loop_stop_detail(self) -> str | None:
        """Return the diagnostic the runtime appended to the transcript, if recorded."""
        detail = (self.metadata or {}).get(RUN_LOOP_STOP_DETAIL)
        return detail if isinstance(detail, str) else None

    def unfinished_handoff(self, cause: str | None = None) -> str:
        """Describe an unsuccessful handoff, distinguishing any visible partial text from the cause."""
        if (
            self.status in (RunStatus.error, RunStatus.cancelled)
            and self.error is None
            and not any(map(is_own_model_message, self.messages))
            and (legacy := legacy_failure_text(self.content))
        ):
            return cause or legacy
        detail = self.loop_stop_detail
        cause = cause or self.error or detail
        if not cause and (stop := self.loop_stop_reason) is not None:
            cause = f"Run stopped: {stop}."
        if not cause:
            cause = (
                "Agent returned no terminal answer."
                if self.status is RunStatus.completed
                else f"Run ended with status {self.status.name}."
            )
        cut_off = next(
            (message.meta.cut_off_text for message in reversed(self.messages) if is_own_model_message(message)),
            None,
        )
        partial = self.content or ""
        if detail:
            stripped = detail.strip()
            partial = "" if partial in (detail, stripped) else partial.removesuffix(f"{_TEXT_SEPARATOR}{stripped}")
        return labeled_partial(cause, joined_texts([partial, cut_off or ""]))

    def to_dict(self) -> dict[str, Any]:
        """Return the stored dict, keys in stored order, which the store splits across its run, message, and tool rows."""
        return {
            **self._scalars_dict({"agent_id": self.agent_id, "agent_name": self.agent_display_name}),
            "status": self.status.value,
            **self._metrics_dict(),
            **self._history_dict(),
            **self._tools_dict(),
            # CLI approval recovery also reads interrupted run records.
            **({"thread_worker_key": self.thread_worker_key} if self.thread_worker_key is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, calls: ProviderCalls | None = None) -> RunRecord:
        """Rebuild from a stored dict, or an Agno-layout ``run_data`` the conversion reads, ignoring unmodeled keys."""
        return cls(
            agent_id=data.get("agent_id"),
            agent_display_name=data.get("agent_name"),
            thread_worker_key=data.get("thread_worker_key"),
            **_common_from_dict(data, calls),
        )


@dataclass(kw_only=True)
class TeamRunRecord(_RunRecordCommon):
    """A persisted team run; paused member runs ride along in ``member_responses``, which the team row does not store.

    ``ended_member_runs`` holds the terminal record of every member run that ended while the run ran, in the order
    they first ended: a member run stopped with its team run comes last. A mid-turn fold flags their rows as folded,
    and the turn's reply and usage read them. It is never stored, so a loaded record starts without it, while a resume
    of the live record carries it on.
    """

    team_id: str | None
    member_responses: list[RunRecord] = field(default_factory=list)
    ended_member_runs: list[RunRecord] = field(default_factory=list, compare=False, repr=False)
    # Runtime-only snapshots override an ended (e.g. paused) view of the same member run.
    active_member_runs: dict[str, RunRecord] = field(default_factory=dict, compare=False, repr=False)

    @property
    def requirements(self) -> list[RunRequirement]:
        """Return what the team run waits on: the leader's paused calls, then each paused member run's, naming it."""
        return [
            *super().requirements,
            *(
                RunRequirement(
                    requirement.tool_execution,
                    member_agent_id=member.agent_id,
                    member_display_name=member.agent_display_name,
                    member_run_id=member.run_id,
                )
                for member in self.member_responses
                for requirement in member.requirements
            ),
        ]

    def to_dict(self) -> dict[str, Any]:
        """Return the stored dict, keys in stored order, split as a run's is; ``member_responses`` is always present."""
        return {
            **self._scalars_dict({"team_id": self.team_id}),
            **self._metrics_dict(),
            "status": self.status.value,
            **self._history_dict(),
            "member_responses": [member.to_dict() for member in self.member_responses],
            **self._tools_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, calls: ProviderCalls | None = None) -> TeamRunRecord:
        """Rebuild from a stored dict, or an Agno-layout ``run_data`` the conversion reads, ignoring unmodeled keys."""
        # LEGACY_COMPAT: Team run dicts carry the ``team_name`` label of their members.
        # Legacy format: team ``run_data`` rows hold ``team_name``, ``Team-`` followed by the requested member names
        # joined by ``-``; no MindRoom code read it.
        # Last legacy release: v2026.10.506, which wrote it as every earlier release did; replacement: v2026.10.507,
        # whose team runs store no ``team_name``.
        # Handling: the key is ignored on read and never written again, so a rewritten row drops it.
        # Coverage: tests/llm/test_codecs.py::test_team_run_record_round_trips_agno_dict_minus_dropped_keys,
        #   tests/llm/test_codecs.py::test_stored_fixture_dicts_round_trip_minus_dropped_keys
        return cls(
            team_id=data.get("team_id"),
            member_responses=[RunRecord.from_dict(member) for member in data.get("member_responses") or []],
            **_common_from_dict(data, calls),
        )


type AnyRunRecord = RunRecord | TeamRunRecord


def run_tool_executions(record: AnyRunRecord) -> list[ToolExecution]:
    """Return the run's tool executions, then those of every member run a team run ended.

    A run that stopped after one of these calls, or whose member run did, stores no turn context, because such a stop is
    normally a model switch, whose continuation attempt sends it again (``stopped_calls``). Any member's completed
    model-switch call surfaces here and drives a whole-fan continuation, even when the team already produced visible
    output, as it does for an agent: gating on visible output would disable continuation in coordinate mode, where the
    leader almost always synthesizes text around a member's truncated call.
    """
    members = record.ended_member_runs if isinstance(record, TeamRunRecord) else ()
    return [*record.editable_tools(), *(tool for member in members for tool in member.editable_tools())]


__all__ = [
    "CHILD_BUDGET_STOP",
    "CHILD_CONTEXT_PEAK",
    "EMPTY_PROVIDER_CALLS",
    "PROVIDER_CALLS_INCOMPLETE",
    "RUN_LOOP_STOP_DETAIL",
    "RUN_LOOP_STOP_REASON",
    "AnyRunRecord",
    "FailingTool",
    "ProviderCalls",
    "RunRecord",
    "RunRequirement",
    "RunStatus",
    "SettledTool",
    "TeamRunRecord",
    "ToolExecution",
    "decode_provider_calls",
    "denial_note_for",
    "joined_texts",
    "labeled_partial",
    "provider_calls_from_dicts",
    "relabel_partial",
    "run_tool_executions",
]

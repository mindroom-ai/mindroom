"""History compaction types and session metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, cast

from mindroom.history.tool_pruning import PRUNED_TOOL_OUTPUT_VERSION
from mindroom.run_metadata_keys import MINDROOM_HISTORY_METADATA_KEY

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from datetime import datetime

    from mindroom.config.models import CompactionConfig
    from mindroom.llm.provider import NativeCompactionReplay
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "COMPACTION_SUMMARY_MIN_INPUT_TOKENS",
    "COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS",
    "MID_TURN_COMPACTION_QUEUED_TEXT",
    "NO_STORED_HISTORY",
    "CompactionAvailabilityReason",
    "CompactionDecision",
    "CompactionFallbackCandidate",
    "CompactionLifecycle",
    "CompactionLifecycleFailure",
    "CompactionLifecycleProgress",
    "CompactionLifecycleStart",
    "CompactionLifecycleStatus",
    "CompactionMode",
    "CompactionOutcome",
    "CompactionReplyOutcome",
    "HistoricalCheckpointBlockedError",
    "HistoryPolicy",
    "HistoryPreparationInputs",
    "HistoryScope",
    "HistoryScopeState",
    "MidTurnCompactionRequest",
    "NativeCompactionAnchor",
    "NativeHistory",
    "PendingIdleCompaction",
    "PreparedHistoryState",
    "ResolvedHistoryExecutionPlan",
    "ResolvedHistorySettings",
    "ResolvedReplayPlan",
    "ScopeSummary",
    "history_scope_state_from_metadata",
    "owner_scope",
    "replayed_summary_text",
    "with_force_compaction",
    "with_force_compaction_flag",
    "with_pending_idle_compaction",
    "with_pruned_tool_outputs",
]

COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS = 1_000
COMPACTION_SUMMARY_MIN_INPUT_TOKENS = 2 * COMPACTION_SUMMARY_RETRY_FLOOR_TOKENS + 1
MID_TURN_COMPACTION_QUEUED_TEXT = "Compaction will run now before the next model request in this scope."

# Fields of the owner's history state, left out of the stored value at their defaults.
_FORCE_COMPACTION = "force_compact_before_next_run"
_COMPACTION_FOCUS = "compaction_focus"
_COMPACTION_INTENT_ID = "compaction_intent_id"
_PRUNED_OUTPUTS = "pruned_tool_outputs"
_PENDING_IDLE_COMPACTION = "pending_idle_compaction"

_ScopeKind = Literal["agent", "team"]
_HistoryMode = Literal["all", "runs", "messages"]
CompactionMode = Literal["auto", "manual"]
_CompactionDecisionMode = Literal["none", "required"]
CompactionReplyOutcome = Literal["none", "success", "failed", "timeout"]
CompactionLifecycleStatus = Literal["failed", "timeout"]
CompactionAvailabilityReason = Literal[
    "active_connection_changed",
    "no_context_window",
    "non_positive_summary_input_budget",
    "summary_input_budget_without_retry_headroom",
]
_ReplayPlanMode = Literal["configured", "limited", "disabled"]


class HistoricalCheckpointBlockedError(RuntimeError):
    """A pause or reload blocks the historical checkpoint without invalidating the final fold."""


class _HistoryScopeMetadata(TypedDict):
    """JSON-safe persisted history-scope identity."""

    kind: _ScopeKind
    scope_id: str


@dataclass(frozen=True)
class HistoryScope:
    """One logical persisted-history scope inside a stored session."""

    kind: _ScopeKind
    scope_id: str

    def __post_init__(self) -> None:
        """Validate the persisted-history scope identity."""
        if self.kind not in {"agent", "team"}:
            message = f"Invalid history scope kind: {self.kind!r}"
            raise ValueError(message)
        if not self.scope_id:
            message = "History scope requires a non-empty scope_id"
            raise ValueError(message)

    @property
    def key(self) -> str:
        """Return the stable serialized storage key for this scope."""
        return f"{self.kind}:{self.scope_id}"

    def to_metadata(self) -> _HistoryScopeMetadata:
        """Return JSON-safe history-scope metadata."""
        return {
            "kind": self.kind,
            "scope_id": self.scope_id,
        }

    @classmethod
    def from_metadata(cls, raw_metadata: object) -> HistoryScope | None:
        """Return normalized history-scope metadata."""
        if not isinstance(raw_metadata, Mapping):
            return None
        metadata = cast("Mapping[str, object]", raw_metadata)
        kind = metadata.get("kind")
        scope_id = metadata.get("scope_id")
        if kind not in {"agent", "team"} or not isinstance(scope_id, str) or not scope_id:
            return None
        return cls(kind=cast("_ScopeKind", kind), scope_id=scope_id)


def owner_scope(session: ConversationSession) -> HistoryScope:
    """Return the history scope that owns ``session``: its kind and owner, which a load takes from its database's."""
    return HistoryScope(kind=session.kind, scope_id=session.owner_id)


@dataclass(frozen=True)
class HistoryPolicy:
    """Authored raw-history selection policy for one run."""

    mode: _HistoryMode
    limit: int | None = None

    @property
    def num_history_runs(self) -> int | None:
        """Return the run-replay limit for this policy."""
        return self.limit if self.mode == "runs" else None

    @property
    def num_history_messages(self) -> int | None:
        """Return the message-replay limit for this policy."""
        return self.limit if self.mode == "messages" else None


@dataclass(frozen=True)
class ResolvedHistorySettings:
    """Resolved history selection policy, tool-call limits, and text compaction config for one run.

    ``has_authored_compaction_config`` tells whether the operator configured text compaction for the entity or its
    defaults, rather than only inheriting the built-in config.
    """

    policy: HistoryPolicy
    max_tool_calls_from_history: int | None
    compaction_config: CompactionConfig
    has_authored_compaction_config: bool

    @property
    def automatic_compaction(self) -> bool:
        """Return whether compaction runs on its own before and during a reply; a manual request compacts regardless."""
        return self.has_authored_compaction_config and self.compaction_config.enabled

    @property
    def idle_compaction_enabled(self) -> bool:
        """Return whether background idle compaction is enabled for this scope."""
        idle = self.compaction_config.idle
        return self.automatic_compaction and idle is not None and idle.enabled

    @property
    def replays_whole_history(self) -> bool:
        """Return whether no authored run, message, or tool-call limit drops older history from replay."""
        return self.policy.mode == "all" and self.max_tool_calls_from_history is None


@dataclass(frozen=True)
class ScopeSummary:
    """A scope's latest compaction summary, which replays ahead of the scope's remaining runs."""

    text: str
    updated_at: datetime
    row_id: int | None = None


def replayed_summary_text(text: str | None) -> str | None:
    """Return a stored summary as replay reads it: stripped, or None when it is missing or blank."""
    return (text or "").strip() or None


@dataclass(frozen=True)
class PendingIdleCompaction:
    """Completed idle compaction waiting to be shown on a reply."""

    id: str
    started_at: int
    duration_ms: int
    summary_model: str
    before_tokens: int
    after_tokens: int
    runs_before: int
    compacted_run_count: int
    summary_row_id: int | None
    history_budget_tokens: int | None = None
    checkpoint_message_id: str | None = None
    checkpoint_route: str | None = None

    @classmethod
    def from_metadata(cls, raw: object) -> PendingIdleCompaction | None:
        """Read a pending entry, ignoring malformed or incomplete metadata."""
        match raw:
            case {
                "id": str(entry_id),
                "started_at": int(started_at),
                "duration_ms": int(duration_ms),
                "summary_model": str(model),
                "before_tokens": int(before),
                "after_tokens": int(after),
                "runs_before": int(runs),
                "compacted_run_count": int(compacted),
                "summary_row_id": row_id,
                **optional,
            }:
                counts = (started_at, duration_ms, before, after, runs, compacted)
                if not entry_id or not model or any(type(n) is not int or n < 0 for n in counts):
                    return None
                budget = optional.get("history_budget_tokens")
                if budget is not None and (type(budget) is not int or budget < 0):
                    return None
                if row_id is not None and (type(row_id) is not int or row_id <= 0):
                    return None
                # LEGACY_COMPAT: Text idle entries precede checkpoint fields.
                # Legacy format: a positive summary_row_id without checkpoint fields.
                # Last legacy release: untagged #4611.
                # Handling: absent checkpoint fields still identify the stored text summary.
                # Coverage: tests/test_history_scope_state.py::test_pending_idle_compaction_metadata_round_trip
                checkpoint_id, route = optional.get("checkpoint_message_id"), optional.get("checkpoint_route")
                if not (
                    (checkpoint_id is None and route is None and row_id is not None)
                    or (
                        isinstance(checkpoint_id, str)
                        and checkpoint_id.strip()
                        and isinstance(route, str)
                        and route.strip()
                    )
                ):
                    return None
                return cls(
                    entry_id,
                    started_at,
                    duration_ms,
                    model,
                    before,
                    after,
                    runs,
                    compacted,
                    row_id,
                    budget,
                    checkpoint_id,
                    route,
                )
        return None


@dataclass(frozen=True)
class HistoryScopeState:
    """Persisted compaction control state stored in session metadata.

    Compaction history itself lives in the summary rows beside the runs table,
    owned by ``session_storage/summary_rows.py``.
    """

    force_compact_before_next_run: bool = False
    compaction_focus: str | None = None
    compaction_intent_id: str | None = None
    pruned_tool_outputs: tuple[tuple[str, int], ...] = ()
    pending_idle_compaction: PendingIdleCompaction | None = None

    def pruned_tool_output_map(self) -> dict[str, int]:
        """Return the replay-only tool result marks and the renderer version each chose."""
        return dict(self.pruned_tool_outputs)

    @property
    def compaction_mode(self) -> CompactionMode:
        """Return how a compaction of this scope is reported: manual when requested, else automatic."""
        return "manual" if self.force_compact_before_next_run else "auto"


def history_scope_state_from_metadata(metadata: dict[str, Any] | None) -> HistoryScopeState:
    """Return the owner scope's compaction state from session metadata."""
    state = _history_state(metadata)
    raw = state.get(_PRUNED_OUTPUTS)
    pruned = (
        tuple(
            (key, version)
            for key, version in raw.items()
            if isinstance(key, str) and key and type(version) is int and version > 0
        )
        if isinstance(raw, dict)
        else ()
    )
    forced = state.get(_FORCE_COMPACTION) is True
    focus = state.get(_COMPACTION_FOCUS)
    intent_id = state.get(_COMPACTION_INTENT_ID)
    return HistoryScopeState(
        force_compact_before_next_run=forced,
        compaction_focus=focus if forced and isinstance(focus, str) else None,
        compaction_intent_id=intent_id if forced and isinstance(intent_id, str) and intent_id else None,
        pruned_tool_outputs=pruned,
        pending_idle_compaction=PendingIdleCompaction.from_metadata(state.get(_PENDING_IDLE_COMPACTION)),
    )


def _history_state(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return the owner's stored history state from session ``metadata``, or an empty one."""
    raw_value = metadata.get(MINDROOM_HISTORY_METADATA_KEY) if isinstance(metadata, dict) else None
    return raw_value if isinstance(raw_value, dict) else {}


# LEGACY_COMPAT: Seen ids earlier releases copied into the owner's history state.
# Legacy format: ``seen_event_ids`` in a session row's ``MINDROOM_HISTORY_METADATA_KEY`` value, which layout version 7
# fills from the older per-scope entry (``session_storage/legacy_scope_metadata.py``): the destructive compactor merged
# compacted runs' ids into it, and team turns merged the ids each one consumed, which its stored run also holds.
# Last legacy release: v2026.10.760; replacement: v2026.10.761, where each team turn's stored run is the only record of
# the events it consumed.
# Handling: Nothing reads the ids; seen ids come only from the replayable runs and the summary rows. The force flag's
# writer keeps the field beside the flag, so a row holds it as inert data.
# Coverage: tests/test_history_scope_state.py::test_seen_event_ids_match_model_history_visibility,
# tests/test_history_scope_state.py::test_an_edit_cut_returns_the_messages_only_the_removed_run_read, and
# tests/test_history_scope_state.py::test_the_force_flag_is_set_and_cleared_beside_the_seen_ids.
def with_force_compaction_flag(
    metadata: dict[str, Any] | None,
    *,
    forced: bool,
    focus: str | None = None,
    intent_id: str | None = None,
) -> dict[str, Any]:
    """Copy session metadata with the manual compaction flag, focus, and intent id set or cleared together."""
    updated = _with_history_state(metadata, _FORCE_COMPACTION, forced)
    updated = _with_history_state(updated, _COMPACTION_FOCUS, focus if forced else None)
    return _with_history_state(updated, _COMPACTION_INTENT_ID, intent_id if forced else None)


def with_pruned_tool_outputs(metadata: dict[str, Any] | None, pruned: Mapping[str, int]) -> dict[str, Any]:
    """Copy the session metadata with the replay marks, leaving out an empty map."""
    return _with_history_state(metadata, _PRUNED_OUTPUTS, dict(pruned))


def with_pending_idle_compaction(
    metadata: dict[str, Any] | None,
    pending: PendingIdleCompaction | None,
) -> dict[str, Any]:
    """Copy the session metadata with the pending entry set or removed."""
    return _with_history_state(metadata, _PENDING_IDLE_COMPACTION, None if pending is None else asdict(pending))


def _with_history_state(metadata: dict[str, Any] | None, key: str, value: object) -> dict[str, Any]:
    state = dict(_history_state(metadata))
    if value:
        state[key] = value
    else:
        state.pop(key, None)
    session_metadata = dict(metadata or {})
    if state:
        session_metadata[MINDROOM_HISTORY_METADATA_KEY] = state
    else:
        session_metadata.pop(MINDROOM_HISTORY_METADATA_KEY, None)
    return session_metadata


def with_force_compaction(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return session ``metadata`` asking its owner to compact before its next run; ``metadata`` itself is left alone."""
    return with_force_compaction_flag(metadata, forced=True)


@dataclass
class MidTurnCompactionRequest:
    """A scope's explicit fold and the tool results that asked for it, pending until settlement."""

    focus: str | None = None
    tool_call_ids: tuple[str, ...] = ()
    results_sent: bool = False  # A warm summary fork dispatched with the current batch.


@dataclass(frozen=True)
class CompactionFallbackCandidate:
    """A configured model alias and its usable summary input budget."""

    model_name: str
    input_budget_tokens: int
    use_bound_active_route: bool = False


@dataclass(frozen=True)
class ResolvedHistoryExecutionPlan:
    """Single source of truth for history-budget policy in one run scope."""

    automatic_compaction: bool
    text_compaction_available: bool
    explicit_compaction_model: bool
    compaction_model_name: str
    replay_window_tokens: int | None
    trigger_threshold_tokens: int | None
    reserve_tokens: int
    # The whole-request sizes compaction acts at: the trigger, and the limit no request may exceed (the replay window
    # minus the reserve); None without a replay window.
    trigger_tokens: int | None
    limit_tokens: int | None
    summary_input_budget_tokens: int | None
    compaction_timeout_seconds: float
    unavailable_reason: CompactionAvailabilityReason | None = None
    compaction_fallbacks: tuple[CompactionFallbackCandidate, ...] = ()
    compaction_context_window: int | None = None
    active_model_name: str = ""
    fit_limit_tokens: int | None = None
    # The active model's window before any replay cap or reserve, including an explicit turn override.
    active_context_window: int | None = None
    # A warm or implicit summary may reuse the active provider only within the same Codex connection.
    can_summarize_on_active_connection: bool = True


@dataclass(frozen=True)
class HistoryPreparationInputs:
    """The resolved history settings and execution plan of one history preparation."""

    history_settings: ResolvedHistorySettings
    execution_plan: ResolvedHistoryExecutionPlan


@dataclass(frozen=True)
class ResolvedReplayPlan:
    """Concrete persisted-replay plan for one live model call."""

    mode: _ReplayPlanMode
    estimated_tokens: int
    add_history_to_context: bool
    num_history_runs: int | None = None
    num_history_messages: int | None = None
    # A schedule can also use mode="limited", but that history must not be widened.
    cut_to_fit: bool = False

    @property
    def replays_whole_history(self) -> bool:
        """Return whether this plan replays stored history without a run or message cap."""
        return self.add_history_to_context and self.num_history_runs is None and self.num_history_messages is None

    def to_metadata(self) -> dict[str, int | bool | None]:
        """Store the replay bound, not the request's estimates or a snapshot of its history."""
        return {
            "replay": self.add_history_to_context,
            "runs": self.num_history_runs,
            "messages": self.num_history_messages,
            "cut_to_fit": self.cut_to_fit,
        }

    def with_bound_from_metadata(self, bound: object) -> ResolvedReplayPlan:
        """Intersect with the saved bound, ignoring unreadable metadata."""
        if not self.add_history_to_context or not isinstance(bound, dict):
            return self
        replay, cut_to_fit = bound.get("replay"), bound.get("cut_to_fit")
        runs, messages = bound.get("runs"), bound.get("messages")
        if not isinstance(replay, bool) or not isinstance(cut_to_fit, bool):
            return self
        if any(limit is not None and (type(limit) is not int or limit < 0) for limit in (runs, messages)):
            return self
        if not replay:
            return NO_STORED_HISTORY
        if runs is None and messages is None:
            return self
        runs = min((n for n in (runs, self.num_history_runs) if n is not None), default=None)
        messages = min((n for n in (messages, self.num_history_messages) if n is not None), default=None)
        return replace(
            self,
            mode="disabled" if 0 in (runs, messages) else "limited",
            num_history_runs=runs,
            num_history_messages=messages,
            cut_to_fit=cut_to_fit,
        )


NO_STORED_HISTORY = ResolvedReplayPlan(mode="disabled", estimated_tokens=0, add_history_to_context=False)


@dataclass(frozen=True)
class CompactionDecision:
    """Resolved compaction lifecycle decision for one history preparation."""

    mode: _CompactionDecisionMode
    reason: str
    # The size of the reply's first request and the plan's trigger, limit, and numeric compaction target.
    request_tokens: int | None = None
    trigger_tokens: int | None = None
    limit_tokens: int | None = None
    target_tokens: int | None = None


@dataclass(frozen=True)
class CompactionLifecycleStart:
    """Lifecycle payload reported before foreground compaction."""

    mode: CompactionMode
    session_id: str
    scope: str
    summary_model: str
    before_tokens: int
    history_budget_tokens: int | None
    runs_before: int
    threshold_tokens: int | None = None


@dataclass(frozen=True)
class CompactionLifecycleProgress:
    """Lifecycle progress payload reported after persisted compaction chunks."""

    mode: CompactionMode
    session_id: str
    scope: str
    summary_model: str
    before_tokens: int
    after_tokens: int
    history_budget_tokens: int | None
    runs_before: int
    compacted_run_count: int
    runs_remaining: int
    threshold_tokens: int | None = None
    duration_ms: int | None = None
    # The handle ``CompactionLifecycle.start`` returned: a notice's event id, or a reply-compaction entry id.
    notice_event_id: str | None = None

    def to_notice_metadata(self) -> dict[str, object]:
        """Return serialized progress metadata for Matrix compaction messages."""
        meta: dict[str, object] = {
            "version": 3,
            "status": "running",
            "mode": self.mode,
            "session_id": self.session_id,
            "scope": self.scope,
            "summary_model": self.summary_model,
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "runs_before": self.runs_before,
            "compacted_run_count": self.compacted_run_count,
            "runs_remaining": self.runs_remaining,
        }
        if self.history_budget_tokens is not None:
            meta["history_budget_tokens"] = self.history_budget_tokens
        if self.threshold_tokens is not None:
            meta["threshold_tokens"] = self.threshold_tokens
        if self.duration_ms is not None:
            meta["duration_ms"] = self.duration_ms
        return meta

    def format_notice(self) -> str:
        """Format a human-readable in-progress compaction notice."""
        body = (
            f"Compacting history... saved {self.compacted_run_count}/{self.runs_before} runs: "
            f"{self.before_tokens:,} -> {self.after_tokens:,}"
        )
        if self.history_budget_tokens is not None:
            body += f" / {self.history_budget_tokens:,} history budget"
        if self.runs_remaining:
            body += f"\n   {self.runs_remaining} runs remaining"
        return body


@dataclass(frozen=True)
class CompactionLifecycleFailure:
    """Lifecycle payload reported after failed foreground compaction."""

    # The handle ``CompactionLifecycle.start`` returned: a notice's event id, or a reply-compaction entry id.
    notice_event_id: str | None
    mode: CompactionMode
    session_id: str
    scope: str
    summary_model: str
    status: CompactionLifecycleStatus
    duration_ms: int
    failure_reason: str
    history_budget_tokens: int | None


class CompactionLifecycle(Protocol):
    """Report compaction as a notice or on the reply."""

    def record_idle(self, pending: PendingIdleCompaction, on_delivered: Callable[[], Awaitable[None]]) -> bool:
        """Record onto the reply and invoke ``on_delivered`` when Matrix or the outbox accepts its write."""

    async def start(self, event: CompactionLifecycleStart) -> str | None:
        """Report a compaction's start and return a handle its later events carry back, or ``None`` to get none."""

    async def complete_success(self, outcome: CompactionOutcome) -> None:
        """Report a successful compaction."""

    async def progress(self, event: CompactionLifecycleProgress) -> None:
        """Report persisted compaction progress."""

    async def complete_failure(self, event: CompactionLifecycleFailure) -> None:
        """Report a failed compaction."""


@dataclass(frozen=True)
class NativeCompactionAnchor:
    """Store identity of a committed after-answer checkpoint and the summary it built on."""

    message_id: str
    route: str
    summary_row_id: int | None


@dataclass(frozen=True)
class CompactionOutcome:
    """Completed compaction result used for lifecycle notices and tests.

    Scope text compactions report history-only token counts for ``before_tokens``, ``after_tokens``, and
    ``history_budget_tokens``; native and mid-turn compactions report whole-request token counts.
    """

    mode: CompactionMode
    session_id: str
    scope: str
    summary: str
    summary_model: str
    before_tokens: int
    after_tokens: int
    window_tokens: int
    threshold_tokens: int
    runs_before: int
    runs_after: int
    compacted_run_count: int
    compacted_at: str
    history_budget_tokens: int | None = None
    # The handle ``CompactionLifecycle.start`` returned: a notice's event id, or a reply-compaction entry id.
    lifecycle_notice_event_id: str | None = None
    duration_ms: int | None = None
    native_checkpoint_anchor: NativeCompactionAnchor | None = None

    def to_notice_metadata(self) -> dict[str, object]:
        """Return serialized notice metadata for Matrix compaction messages."""
        meta: dict[str, object] = {
            "version": 3,
            "status": "success",
            "mode": self.mode,
            "session_id": self.session_id,
            "scope": self.scope,
            "summary_model": self.summary_model,
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "window_tokens": self.window_tokens,
            "runs_before": self.runs_before,
            "runs_after": self.runs_after,
            "compacted_run_count": self.compacted_run_count,
            "compacted_at": self.compacted_at,
        }
        if self.history_budget_tokens is not None:
            meta["history_budget_tokens"] = self.history_budget_tokens
        if self.threshold_tokens:
            meta["threshold_tokens"] = self.threshold_tokens
        if self.lifecycle_notice_event_id is not None:
            meta["lifecycle_notice_event_id"] = self.lifecycle_notice_event_id
        if self.duration_ms is not None:
            meta["duration_ms"] = self.duration_ms
        return meta

    def format_notice(self) -> str:
        """Format a human-readable compaction notice."""
        line1 = (
            f"\U0001f4e6 Compacted {self.compacted_run_count} runs: {self.before_tokens:,} \u2192 {self.after_tokens:,}"
        )
        if self.history_budget_tokens is not None:
            line1 += f" / {self.history_budget_tokens:,} history budget"
        return line1


@dataclass(frozen=True)
class NativeHistory:
    """What a run's requests carry for provider-managed history: the native compaction replay and portable replay.

    ``native_compaction`` is None when the provider compacts nothing for this run; ``portable_replay`` says the
    request replays its history explicitly instead of continuing provider-stored state.
    """

    native_compaction: NativeCompactionReplay | None
    portable_replay: bool

    def without_native_compaction(self) -> NativeHistory:
        """Return these settings with the provider's compaction turned off, keeping the replay policy."""
        return NativeHistory(native_compaction=None, portable_replay=self.portable_replay)


@dataclass(frozen=True, kw_only=True)
class PreparedHistoryState:
    """Prepared persisted-history state for one run.

    ``native_history`` has no default, so a preparer states it: None when the provider route manages no history of
    its own.
    """

    replay_plan: ResolvedReplayPlan | None = None
    replays_persisted_history: bool = False
    # None means no compaction was planned, as when restoring a paused request.
    compaction_decision: CompactionDecision | None = None
    compaction_reply_outcome: CompactionReplyOutcome = "none"
    # The size of the run's first request as preparation found it.
    prepared_context_tokens: int | None = None
    native_history: NativeHistory | None
    resolved_inputs: HistoryPreparationInputs | None = None
    # A scheduled replay budget does not grant permission to mark scope history for future turns.
    allow_tool_output_pruning: bool = True
    # Renderer for new marks only; existing marks retain their stored versions.
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION

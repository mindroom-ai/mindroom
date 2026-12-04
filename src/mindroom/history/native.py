"""Configure native provider replay under the existing history policy."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.history.replay import current_summary_text, scope_visible_runs
from mindroom.history.summary_message import compaction_summary_message
from mindroom.history.tool_pruning import SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS, is_prunable_tool_output
from mindroom.history.types import NativeHistory, history_scope_state_from_metadata
from mindroom.native_compaction import (
    native_replay,
    recorded_native_settings,
    request_replay_basis,
    resumed_replay_basis,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.history.types import (
        HistoryPreparationInputs,
        ResolvedHistoryExecutionPlan,
        ResolvedHistorySettings,
        ResolvedReplayPlan,
    )
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest, NativeCompactionReplay
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession


def configure_native_history(
    provider: ModelProvider,
    *,
    plan: ResolvedHistoryExecutionPlan,
    history_settings: ResolvedHistorySettings,
    session: ConversationSession | None,
    allowed: bool,
    runs: Sequence[AnyRunRecord],
    static_tokens: int,
) -> NativeHistory | None:
    """Return the native settings of a run's requests, with compaction only when it keeps the scope's authored semantics.

    None means the provider route manages no history of its own, so the requests carry no native settings. ``runs``
    are the scope's visible runs, which these requests replay after the summary; ``static_tokens`` is the size of
    the requests without their history, which the provider's trigger must exceed to leave history any room.
    """
    history_route = provider.native_history_route
    if history_route is None:
        return None
    threshold = plan.trigger_threshold_tokens
    limit = plan.limit_tokens
    enabled = (
        allowed
        and plan.automatic_compaction
        and not plan.explicit_compaction_model
        and history_settings.replays_whole_history
        and threshold is not None
        and limit is not None
        and static_tokens < threshold < limit
        and not _has_projected_tool_outputs(session, runs)
    )
    native = history_route.native_compaction_settings(
        threshold=threshold if enabled else None,
        history_generation=_history_generation(session),
        allow_authored=enabled,
    )
    if native is not None:
        summary = current_summary_text(session) if session is not None else None
        basis = request_replay_basis(summary, runs, native.route)
        # Never replay from a route whose checkpoint is known to skip intervening runs.
        native = replace(native, basis=basis) if basis else None
    return NativeHistory(native_compaction=native, portable_replay=limit is not None)


def _has_projected_tool_outputs(session: ConversationSession | None, runs: Sequence[AnyRunRecord]) -> bool:
    """Return whether replay substitutes a placeholder for any covered tool result."""
    if session is None:
        return False
    pruned = history_scope_state_from_metadata(session.metadata).pruned_tool_output_map()
    return bool(pruned) and any(
        pruned.get(message.id) in SUPPORTED_PRUNED_TOOL_OUTPUT_VERSIONS and is_prunable_tool_output(message)
        for run in runs
        for message in run.messages
    )


def _resumed_native_compaction(
    provider: ModelProvider,
    candidate: NativeCompactionReplay | None,
    *,
    persisted_run: AnyRunRecord,
    session: ConversationSession | None,
    replay_plan: ResolvedReplayPlan | None = None,
    history_settings: ResolvedHistorySettings | None = None,
    stamp_basis: bool = True,
) -> NativeCompactionReplay | None:
    """Derive the native replay basis for the actual prefix a resume sends, or disable native replay if unsafe."""
    if (candidate is not None and candidate.basis == "") or (history_route := provider.native_history_route) is None:
        return None
    current = history_route.native_compaction_settings(
        threshold=candidate.threshold if candidate is not None else None,
        history_generation=_history_generation(session),
        allow_authored=stamp_basis and candidate is not None and candidate.threshold is None,
    )
    if current is None or (candidate is not None and current.route != candidate.route):
        return None
    if session is None:
        if native_replay(persisted_run.messages, current.route).route is None:
            return None
        return replace(current, basis=candidate.basis) if stamp_basis and candidate is not None else current
    narrowed = (
        replay_plan is not None
        and (
            not replay_plan.add_history_to_context
            or replay_plan.num_history_runs is not None
            or replay_plan.num_history_messages is not None
        )
    ) or (history_settings is not None and not history_settings.replays_whole_history)
    runs = [run for run in scope_visible_runs(session) if run.run_id != persisted_run.run_id]
    if narrowed or _has_projected_tool_outputs(session, runs):
        return None
    basis = resumed_replay_basis(current_summary_text(session), runs, persisted_run, current.route)
    return (replace(current, basis=basis) if stamp_basis else current) if basis else None


def restore_native_history(
    provider: ModelProvider,
    *,
    persisted_run: AnyRunRecord,
    session: ConversationSession | None,
    replay_plan: ResolvedReplayPlan | None = None,
    history_settings: ResolvedHistorySettings | None = None,
) -> NativeHistory | None:
    """Return the native settings a resume of ``persisted_run`` sends: the paused request's policy when its route holds."""
    if provider.native_history_route is None:
        return None
    latest = next((message for message in reversed(persisted_run.messages) if message.role == "assistant"), None)
    saved = recorded_native_settings(latest) if latest is not None else None
    native = _resumed_native_compaction(
        provider,
        saved,
        persisted_run=persisted_run,
        session=session,
        replay_plan=replay_plan,
        history_settings=history_settings,
        stamp_basis=saved is not None,
    )
    return NativeHistory(native_compaction=native, portable_replay=_restored_portable_replay(latest))


def rebase_resumed_native_history(
    provider: ModelProvider,
    template: ModelRequest,
    *,
    persisted_run: AnyRunRecord,
    session: ConversationSession | None,
    replay_plan: ResolvedReplayPlan | None = None,
    history_settings: ResolvedHistorySettings | None = None,
) -> ModelRequest:
    """Re-derive ``template.native_compaction`` from the stored prefix the resume will actually send."""
    candidate = template.native_compaction
    if candidate is None:
        return template
    rebased = (
        None
        if session is not None and replay_plan is None
        else _resumed_native_compaction(
            provider,
            candidate,
            persisted_run=persisted_run,
            session=session,
            replay_plan=replay_plan,
            history_settings=history_settings,
            stamp_basis=candidate.basis is not None or candidate.threshold is not None,
        )
    )
    return replace(template, native_compaction=rebased)


def with_native_history(template: ModelRequest, native: NativeHistory | None) -> ModelRequest:
    """Return ``template`` carrying ``native``'s settings for provider-managed history; None carries none."""
    return replace(
        template,
        native_compaction=native.native_compaction if native is not None else None,
        portable_replay=native.portable_replay if native is not None else False,
    )


def _restored_portable_replay(message: Message | None) -> bool:
    """Return the replay policy the paused request ran with, from the provenance its last response recorded."""
    if message is not None and message.meta.portable_replay is not None:
        return message.meta.portable_replay
    # LEGACY_COMPAT: Responses replies stored without their replay policy.
    # Legacy format: an assistant message whose ``provider_data`` has no boolean ``mindroom_portable_replay``; a reply
    # that did not complete is still stored that way.
    # Last legacy release: v2026.9.134; replacement: v2026.9.135 records the policy on every completed reply.
    # Handling: the original budget cannot always be recovered, so the resume replays portably only when the
    # provider did not store the response (``mindroom_response_stored`` is false), the reply recorded native-compaction
    # settings, or it holds encrypted reasoning among its ordered output items, and otherwise continues the stored
    # response.
    # Coverage: tests/test_native_compaction_history.py::test_restore_portable_policy_requires_latest_provenance
    data = (message.provider_data or {}) if message is not None else {}
    items = data.get("mindroom_response_output")
    has_ordered_reasoning = (
        isinstance(items, list)
        and all(isinstance(item, dict) for item in items)
        and any(
            item.get("type") == "reasoning"
            and isinstance(encrypted := item.get("encrypted_content"), str)
            and bool(encrypted.strip())
            for item in items
        )
    )
    return (
        data.get("mindroom_response_stored") is False
        or (message is not None and recorded_native_settings(message) is not None)
        or has_ordered_reasoning
    )


def _history_generation(session: ConversationSession | None) -> str:
    """Bind checkpoints to the exact summary message their requests carried."""
    summary = current_summary_text(session) if session is not None else None
    return str(compaction_summary_message(summary, run_local=False).content) if summary is not None else ""


def native_history_route(native: NativeHistory | None) -> str | None:
    """Return the active projection identity, or canonical history when disabled."""
    return native.native_compaction.route if native is not None and native.native_compaction is not None else None


def latest_native_settings(runs: Sequence[AnyRunRecord]) -> NativeCompactionReplay | None:
    """Read the newest replayed assistant answer's native policy, if it had one."""
    for run in reversed(runs):
        for message in reversed(run.messages):
            if message.role == "assistant" and not message.from_history:
                return recorded_native_settings(message)
    return None


def warm_native_basis(
    model: ModelProvider,
    frame: ModelRequest,
    system_messages: Sequence[Message],
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
) -> str | None:
    """Prove the warm frame still matches the current plan and replayed answer's managed native policy."""
    native = frame.native_compaction
    recorded = latest_native_settings(runs)
    if native is None or native.threshold is None or recorded is None:
        return None
    current = configure_native_history(
        model,
        plan=inputs.execution_plan,
        history_settings=inputs.history_settings,
        session=session,
        allowed=True,
        runs=runs,
        static_tokens=model.request_tokens(replace(frame, messages=tuple(system_messages))),
    )
    expected = replace(native, basis=None)
    if (
        current is None
        or current.native_compaction is None
        or replace(current.native_compaction, basis=None) != expected
    ):
        return None
    if replace(recorded, basis=None) != expected:
        return None
    return request_replay_basis(current_summary_text(session), runs, native.route, require_known_basis=True) or None


__all__ = [
    "configure_native_history",
    "latest_native_settings",
    "native_history_route",
    "rebase_resumed_native_history",
    "restore_native_history",
    "warm_native_basis",
    "with_native_history",
]

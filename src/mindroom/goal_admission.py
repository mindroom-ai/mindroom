"""Revalidate the conversation slot under the reply lock, after source and restriction refresh."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.commands.parsing import command_input, parse_goal_text
from mindroom.final_delivery import Completed, Failed, FailureCause, Owed, Suppressed, Suppression
from mindroom.goal_rules import objective_error
from mindroom.llm.runs import RUN_LOOP_STOP_REASON
from mindroom.matrix_content_keys import is_standalone_no_reply
from mindroom.owner_run_options import OwnerRun
from mindroom.reply_lifecycle import SettleGoal
from mindroom.turn_origin import SenderKind, TurnIntent, TurnTrust
from mindroom.turn_record import FixedReply, SourceDisposition

if TYPE_CHECKING:
    from mindroom.event_journal.goals import Goal, GoalStore
    from mindroom.final_delivery import TurnEnding
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.participation.gate import ParticipationGate
    from mindroom.reply_turn.request import ResponseRequest

__all__ = ["admit_goal", "finish_goal_turn", "goal_eligible", "goal_start_refusal", "pause_interrupted_question"]

_CONFLICT = FixedReply("Goal not started. Check the existing goal with /goal.")
_STALE = FixedReply("Goal no longer active for this reply. Check /goal.")


async def goal_start_refusal(
    store: GoalStore,
    request: ResponseRequest,
    *,
    reply_id: str,
    ad_hoc_team: bool,
) -> FixedReply | None:
    """Refuse before team judgment. The bound reply may be recovering its own start."""
    goal = await store.get(request.room_id, request.thread_id)
    if goal and goal.status != "completed" and goal.bound_reply_id != reply_id:
        return _CONFLICT
    if ad_hoc_team:
        return FixedReply("Goals need a single agent or a configured team. Mention one to start a goal.")
    return None


def goal_eligible(request: ResponseRequest) -> bool:
    """Only trusted threaded automation may spend a human's wake allowance."""
    origin = request.response_envelope.origin
    budget = request.scheduled_history_budget
    if (
        origin.requester_kind is not SenderKind.USER
        or origin.restrictions.no_tools
        or origin.restrictions.denies_all
        or origin.acts_for_requester
    ):
        return False
    if origin.may_answer_interactive_prompt:
        return True
    if not request.thread_id or origin.automation_origin in {"thread_summary", "trigger_health"}:
        return False
    return origin.trust is TurnTrust.TRUSTED_INTERNAL and (
        origin.intent in {TurnIntent.JOB_FOLLOW_UP, TurnIntent.EXTERNAL_TRIGGER}
        or (origin.intent is TurnIntent.SCHEDULED_FIRE and (budget is None or budget.limit != 0))
    )


def _requester_reply_sources(request: ResponseRequest) -> tuple[str, ...]:
    origin = request.response_envelope.origin
    if (
        origin.automation_origin is not None
        or request.disposition is not None
        or request.edit_regeneration
        or request.rerun_of_event_id is not None
    ):
        return ()
    if request.routed_requester_reply:
        return request.prompt_source_event_ids
    # A selection answers through its human source, regardless of whether its acknowledgement span survives.
    return request.sources.logical_source_event_ids if origin._human_authored else ()


async def pause_interrupted_question(
    store: GoalStore,
    goal: Goal | None,
    request: ResponseRequest,
    *,
    entity: str,
    kind: Literal["agent", "team"],
    reply_id: str,
) -> FixedReply | None:
    """Fail closed if an eligible turn still owns its unanswered question."""
    origin = request.response_envelope.origin
    if (
        goal is not None
        and goal.waiting_for_requester
        and goal.bound_reply_id == reply_id
        and (goal.owner_entity, goal.owner_entity_kind, goal.requester_id) == (entity, kind, origin.requester_id)
    ):
        if await store.change(goal, "pause", "turn_error", reply_id=reply_id) is not None:
            return FixedReply("Goal paused after an interruption before its question. Use /goal resume.")
        return _STALE
    return None


def _bind_after_participation(
    store: GoalStore,
    goal: Goal,
    reply_id: str,
    participation: ParticipationGate,
) -> None:
    """Publish any pending input, then bind the exact wait before allowing a reply or its tools."""
    publish = participation.on_approved

    async def bind() -> None:
        if publish is not None:
            await publish()
        if participation.decision is None and await store.change(goal, "bind", reply_id=reply_id) is None:
            participation.decline("goal_changed")

    participation.on_approved = bind


async def admit_goal(  # noqa: C901, PLR0911, PLR0912 - start, replay, resume and implicit wake share one ownership check
    store: GoalStore,
    request: ResponseRequest,
    *,
    entity: str,
    kind: Literal["agent", "team"],
    reply_id: str,
    max_wakes: int,
    participation: ParticipationGate | None = None,
) -> tuple[ResponseRequest, FixedReply | None]:
    """Return an authorized projection or a zero-model refusal; never trust a checkpoint by itself."""
    origin = request.response_envelope.origin
    room, thread = request.room_id, request.thread_id
    invocation = request.owner_run_invocation
    recovered = request.owner_run
    owner = (entity, kind, origin.requester_id)
    goal = await store.get(room, thread)
    start = request.disposition is SourceDisposition.GOAL
    resume = request.disposition is SourceDisposition.GOAL_RESUME
    request = replace(request, recovered_owner_run=None, goal_open=goal is not None and goal.status != "completed")
    if not goal_eligible(request):
        return request, FixedReply("Goal mode is unavailable on this turn.") if start or resume else None
    # Pre-persistence runs stay reply-local. A native receipt leaves only the final answer to replay.
    if recovered is not None and (
        recovered.goal_id is None or (recovered.fulfilled and (goal is None or goal.goal_id == recovered.goal_id))
    ):
        return replace(request, recovered_owner_run=recovered), None
    # A reused reply ID is not enough to identify an interrupted start; edits change its invocation.
    if (
        goal is not None
        and (recovered is None or recovered.goal_id == goal.goal_id)
        and (not start or invocation == goal.origin_invocation)
        and (
            notice := await pause_interrupted_question(
                store,
                goal,
                request,
                entity=entity,
                kind=kind,
                reply_id=reply_id,
            )
        )
    ):
        return request, notice
    if recovered is not None:
        if not goal or goal.goal_id != recovered.goal_id:
            return request, _STALE
        # A cancelled participation turn may checkpoint its projection without ever acquiring the goal.
        if not (goal.status == "active" and goal.bound_reply_id == reply_id) and not (
            goal.waiting_for_requester and participation is not None and goal.bound_reply_id != reply_id
        ):
            return request, _STALE
    elif start:
        # LEGACY_COMPAT: v2026.12.404 reply presentations lacked the original mention names.
        # For an already classified rerun only, the durable owner still identifies its canonical mention.
        # Coverage: tests/test_goal_wakes.py::test_rerun_without_captured_mentions
        names = request.mention_names or ((entity,) if request.rerun_of_event_id else ())
        parsed = parse_goal_text(command_input(request.prompt, names))
        objective = parsed[1] if parsed and parsed[0] == "start" else ""
        if error := objective_error(objective):
            return request, FixedReply(error)
        goal = await store.start(
            room,
            thread,
            owner_entity=entity,
            owner_entity_kind=kind,
            requester_id=origin.requester_id,
            objective=objective,
            invocation=invocation,
            reply_id=reply_id,
            sources=request.sources,
            run_metadata=request.matrix_run_metadata,
        )
        if not goal:
            return request, _CONFLICT
    if not goal or (goal.owner_entity, goal.owner_entity_kind, goal.requester_id) != owner:
        return request, FixedReply("Only the requester can resume their goal here.") if resume else None
    if resume and not (goal.status == "active" and goal.bound_reply_id == reply_id):
        goal = await store.change(goal, "resume", reply_id=reply_id)
        if not goal:
            return request, FixedReply("No paused or waiting goal to resume.")
    if goal.status not in {"active", "waiting"}:
        return request, None
    if goal.waiting_for_requester and not await store.has_requester_reply_after_wait(
        goal,
        _requester_reply_sources(request),
    ):
        return request, None
    if goal.bound_reply_id != reply_id:
        action = "bind" if origin.may_answer_interactive_prompt else "wake"
        if action == "bind" and goal.waiting_for_requester and participation is not None and not participation.approved:
            _bind_after_participation(store, goal, reply_id, participation)
            return replace(request, recovered_owner_run=OwnerRun.project(invocation, goal)), None
        goal = await store.change(goal, action, reply_id=reply_id, max_wakes=max_wakes)
        if not goal:
            return request, FixedReply("Goal changed. Check /goal.")
        if goal.status == "paused":
            return request, FixedReply("Goal paused: automatic wake limit reached. Use /goal resume to continue.")
    elif goal.status != "active":
        return request, FixedReply("Goal already waiting. Check /goal.")
    return replace(request, recovered_owner_run=OwnerRun.project(invocation, goal)), None


def finish_goal_turn(
    request: ResponseRequest,
    recorder: TurnRecorder,
    ending: TurnEnding,
    *,
    follow_up_sources: tuple[tuple[str | None, str], ...] | None = None,
) -> SettleGoal | None:
    """Snapshot the model outcome for the reply transaction."""
    if not isinstance(ending, Completed | Failed | Owed | Suppressed):
        return None
    reason = (recorder.run_metadata or {}).get(RUN_LOOP_STOP_REASON)
    budget_reached = recorder.model_call_limit_reached or reason in {"max_model_calls", "output_limit"}
    if budget_reached or reason in {"max_tool_calls", "failing_tool"}:
        return SettleGoal("pause", "budget_limit" if budget_reached else "step_limit")
    has_answer = (
        isinstance(ending, Completed | Owed)
        and bool(recorder.assistant_text.strip())
        and not is_standalone_no_reply(recorder.assistant_text)
    )
    if follow_up_sources is not None:
        return (
            SettleGoal("progress", has_answer=has_answer, follow_up_sources=follow_up_sources)
            if isinstance(ending, Completed)
            else None
        )
    # A visible wake's audit replaces delivery of an explicit answer, not an empty model reply.
    silent_no_report = ending == Suppressed(Suppression.SILENT_NO_REPORT) and request.response_envelope.origin.silent
    empty_answer = (
        isinstance(ending, Completed | Owed) and not recorder.assistant_text.strip() and not recorder.completed_tools
    )
    if ending == Failed(FailureCause.NOTHING_TO_SHOW) or silent_no_report or empty_answer:
        human = request.response_envelope.origin.may_answer_interactive_prompt
        return SettleGoal("empty") if human else SettleGoal("pause", "empty_replies")
    if isinstance(ending, Failed) or ending == Suppressed(Suppression.PARTICIPATION_FAILED):
        return SettleGoal("pause", "turn_error")
    return SettleGoal("progress", has_answer=has_answer)

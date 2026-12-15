"""One attempt of a team run, a turn's or a resumed run's: the reply document its events build and what it produced.

An attempt records its document's text without tool markers, however it ends, and shows that document when it pauses;
the records the run hands over give its run metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom.ai_run_metadata import build_ai_run_metadata_content
from mindroom.constants import TEAM_MEMBERS_CONTENT_KEY
from mindroom.history.interrupted_replay import stored_turn_input
from mindroom.llm.events import ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunStatus, TeamRunRecord
from mindroom.matrix_content_keys import is_no_reply_prefix, is_standalone_no_reply
from mindroom.providers.login_notices import FallbackLoginCapture
from mindroom.response_turn import TurnPartialSnapshot
from mindroom.run_storage import TerminalRecord
from mindroom.teams.presentation import apply_team_event
from mindroom.teams.runtime import MemberEvent
from mindroom.timing import emit_timing_event
from mindroom.tool_system.events import StructuredStreamChunk, append_stream_text

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.config.main import Config
    from mindroom.history.types import PreparedHistoryState
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.teams.members import ResolvedExactTeamMembers
    from mindroom.teams.presentation import TeamStreamPresentation
    from mindroom.teams.runtime import TeamRunEvent
    from mindroom.teams.spec import TeamSpec


@dataclass
class TeamAttempt:
    """One attempt of a team turn or resumed run: its members, its document, and what the run produced so far.

    ``team`` is the team the attempt runs, whose built members own the calls a pause waits on (``TeamSpec.tool_owners``).
    """

    run_id: str
    members: ResolvedExactTeamMembers
    team: TeamSpec
    presentation: TeamStreamPresentation
    team_name: str
    configured_team_name: str | None
    runtime_model_name: str
    # The history preparation of a new run; a resume prepares none.
    prepared_history: PreparedHistoryState | None
    records: TerminalRecord[TeamRunRecord] = field(default_factory=partial(TerminalRecord, TeamRunRecord))
    hold_no_reply: bool = False
    _streamed_runs: set[str] = field(default_factory=set, init=False, repr=False)
    # Only a possible marker is buffered. None means the run already wrote unambiguous prose.
    _held_text: dict[str, str | None] = field(default_factory=dict, init=False, repr=False)

    login_fallback: FallbackLoginCapture = field(default_factory=FallbackLoginCapture, init=False)

    def terminal_record(self) -> TeamRunRecord:
        """Return the team run's terminal record, which the run hands over before its events end."""
        return self.records.terminal(self.team_name)

    def partial_snapshot(self) -> TurnPartialSnapshot:
        """Return the live partial-output view of this attempt: what a stopped or failed turn records."""
        tracker = self.presentation.tool_tracker
        record = self.records.record
        return TurnPartialSnapshot(
            assistant_text=self._interrupted_text(),
            completed_tools=tuple(tracker.completed_tools),
            interrupted_tools=tuple(pending.trace_entry for pending in tracker.pending_tools),
            attempt_run_id=self.run_id,
            turn_input=stored_turn_input(record.messages) if record is not None else None,
        )

    def _interrupted_text(self) -> str:
        """Return the text the turn records when this attempt is stopped or fails: its document without tool markers.

        A stopped leader that wrote nothing contributes nothing; a failed one contributes the reason its run recorded,
        credentials redacted. The text ends with the no-consensus note only once the team run completed, so it matches
        the message a stopped reply shows.
        """
        record = self.records.record
        return self.presentation.text_without_tool_markers(
            finished=record is not None and record.status is RunStatus.completed,
        )

    def seed_paused_prefixes(self, paused: TeamRunRecord) -> None:
        """Retain only the projection decision from the raw legs an approval continues."""
        if self.hold_no_reply:
            for run in (paused, *paused.member_responses):
                if text := (run.content or "").strip():
                    self._held_text[run.run_id] = f"{text}\n\n" if is_no_reply_prefix(text) else None

    def _project_delta(self, run_id: str, delta: TextDelta) -> TextDelta | None:
        if self.hold_no_reply and (held := self._held_text.get(run_id, "")) is not None:
            text = append_stream_text(held, delta.text, separate=delta.separate)
            if is_no_reply_prefix(text):
                self._held_text[run_id] = text
                return None
            self._held_text[run_id] = None
            delta = replace(delta, text=text)
        if delta.text:
            self._streamed_runs.add(run_id)
        return delta

    def apply(self, event: TeamRunEvent) -> bool:
        """Project each run's text before it joins the document; pass through tool events immediately."""
        if self.records.collect(event):
            return False
        member = event if isinstance(event, MemberEvent) else None
        inner = member.event if member is not None else event
        run_id = member.run_id if member is not None else self.run_id
        if isinstance(inner, TextDelta):
            delta = self._project_delta(run_id, inner)
            if delta is None:
                return False
            event = delta if member is None else replace(member, event=delta)
        elif isinstance(inner, ToolStarted | ToolCompleted):
            # In-turn delegation can resume this same run after its tool without a new prose-separation event.
            if isinstance(inner, ToolStarted) and (held := self._held_text.get(run_id)):
                self._held_text[run_id] = f"{held.rstrip()}\n\n"
            emit_timing_event(
                "Dispatch tool-call timing",
                phase="tool_call_started" if isinstance(inner, ToolStarted) else "tool_call_completed",
                team_name=self.team_name,
                tool_scope="member" if member is not None else "team",
                agent_name=member.member_name if member is not None else None,
                tool_name=inner.call.tool_name,
                tool_call_id=inner.call.tool_call_id,
                show_tool_calls=self.presentation.show_tool_calls,
            )
        else:
            return False
        apply_team_event(self.presentation, event)
        return True

    def _unshown_handover(self, run: AnyRunRecord) -> str | None:
        """Use raw handovers for failures, completion-only text, or a held prefix that ended as prose."""
        if run.status is RunStatus.paused or (run.run_id in self._streamed_runs and run.status is not RunStatus.error):
            return None
        if self.hold_no_reply and run.status is RunStatus.completed:
            if is_standalone_no_reply(run.handover_content or ""):
                return None
            if self._held_text.get(run.run_id):
                # A saved pause may have withheld part of this run too, so use the full handover, not its new tail.
                return run.handover_content
        return run.new_handover_content

    def reconcile_handovers(
        self,
        record: TeamRunRecord,
        *,
        failures_only: bool = False,
        skip_run_ids: frozenset[str] = frozenset(),
    ) -> None:
        """Add terminal handovers the document did not stream, including recorded failure reasons.

        A resume skips members whose handovers were already reconciled before the pause.
        """
        for run in (record, *record.ended_member_runs):
            if run.run_id in skip_run_ids or (failures_only and run.status is not RunStatus.error):
                continue
            if not (handover := self._unshown_handover(run)):
                continue
            if isinstance(run, TeamRunRecord):
                self.presentation.append_consensus(handover, separate=True)
            else:
                member_id = self.presentation.resolve_member_id(run.agent_id, run.agent_display_name)
                self.presentation.append_member(member_id, handover, separate=True)

    def chunk(self, *, finished: bool) -> StructuredStreamChunk:
        """Snapshot the document for progress, keeping tool-only activity provisional in visible checks."""
        return StructuredStreamChunk(
            content=self.presentation.render_body(finished=finished, provisional_tools=self.hold_no_reply),
            tool_trace=self.presentation.tool_trace.copy(),
            presentation_state=self.presentation.to_state(),
        )

    def metadata_content(
        self,
        config: Config,
        *,
        session_id: str,
        status: RunStatus,
        error_info: Mapping[str, Any] | None = None,
        ended_for_follow_up: bool = False,
    ) -> dict[str, Any]:
        """Return the stored run's metadata payload: the leader's identity, the team's usage, and the prepared history.

        The context covers the leader's last request, not the members'.
        """
        record = self.terminal_record()
        content = build_ai_run_metadata_content(
            config,
            record,
            session_id=session_id,
            status=status,
            model_name=self.runtime_model_name,
            prepared_history=self.prepared_history,
            error_info=error_info,
            ended_for_follow_up=ended_for_follow_up,
        )
        if self.configured_team_name is None:
            content[TEAM_MEMBERS_CONTENT_KEY] = list(self.members.requested_agent_names)
        return content


__all__ = ["TeamAttempt"]

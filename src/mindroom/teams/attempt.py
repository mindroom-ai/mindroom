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
from mindroom.llm.events import RunFinished, ToolCompleted, ToolStarted
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunStatus, TeamRunRecord
from mindroom.matrix_content_keys import (
    is_no_reply_prefix,
    is_standalone_no_reply,
    without_no_report_lines,
    without_no_report_tail,
)
from mindroom.providers.login_notices import FallbackLoginCapture
from mindroom.response_turn import TurnPartialSnapshot
from mindroom.run_storage import TerminalRecord
from mindroom.teams.presentation import DeferredTeamText, apply_team_event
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
    allow_standalone_no_report: bool = False
    quiet: bool = False
    # A run's reserved prefix, or whether its prose streamed here (True) or was restored (False).
    _run_text: dict[str, DeferredTeamText | bool] = field(default_factory=dict, init=False, repr=False)

    login_fallback: FallbackLoginCapture = field(default_factory=FallbackLoginCapture, init=False)

    @property
    def hold_no_reply(self) -> bool:
        """Visible checks hold a whole standalone prefix; quiet checks hold a trailing line."""
        return self.allow_standalone_no_report and not self.quiet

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
        credentials redacted. Include decided handovers even if they did not stream, but never held text.
        Only a completed team run gets the no-consensus note.
        """
        record = self.records.record
        shown = self.presentation.document(progress=False)
        return shown.text_without_tool_markers(finished=record is not None and record.status is RunStatus.completed)

    def pause_document(
        self,
        paused: TeamRunRecord,
        *,
        baseline: tuple[AnyRunRecord, ...] = (),
    ) -> TeamStreamPresentation:
        """Keep received tool markers in place and settle paused text before adding missing approval markers."""
        if self.hold_no_reply or self.quiet:
            self._finish_run(None, paused, baseline)
            for member in paused.member_responses:
                slot = self.presentation.resolve_member_id(member.agent_id, member.agent_display_name)
                self._finish_run(slot, member, baseline)
        self.presentation = self.presentation.document(progress=False)
        return self.presentation

    def restore_paused_text(self, paused: TeamRunRecord) -> None:
        """Resume from the shown slots without replacing restored tool and paragraph state."""
        if self.quiet:
            presentation = self.presentation
            shown = presentation.without_no_report_tails()
            presentation.consensus, presentation.per_member = shown.consensus, shown.per_member
            presentation.separate_next_slots.difference_update(
                slot for slot, text in shown.per_member.items() if not text
            )
            if not shown.consensus:
                presentation.separate_next_slots.discard(None)
            return
        if not self.hold_no_reply:
            return
        self.presentation.normalize_restored_markers()
        for run in (paused, *paused.member_responses):
            if without_no_report_lines(run.content or "").strip():
                self._run_text[run.run_id] = False

    def _project_delta(self, slot: str | None, run_id: str, delta: TextDelta) -> TextDelta | None:
        state = self._run_text.get(run_id)
        if (self.hold_no_reply and not isinstance(state, bool)) or isinstance(state, DeferredTeamText):
            text = delta.text if state is None else append_stream_text(state.text, delta.text, separate=delta.separate)
            if is_no_reply_prefix(text):
                state = state or self.presentation.reserve_text(slot)
                state.text = text
                self._run_text[run_id] = state
                return None
            if state is not None:
                if self.presentation.resolve_prefix(slot, state):
                    delta = replace(delta, text=text, separate=delta.separate and not self.quiet)
                elif self.quiet:
                    # Intervening tools keep their position; rejoin the held line to its original prose.
                    state.before += state.text
                    state.text = ""
        if delta.text.strip():
            if self.hold_no_reply and state is not True:
                self.presentation.show_decided_text(slot)
            self._run_text[run_id] = True
        return delta

    def _finish_run(self, slot: str | None, run: AnyRunRecord, baseline: tuple[AnyRunRecord, ...]) -> None:
        state = self._run_text.pop(run.run_id, None)
        failed = run.status is RunStatus.error
        if self.quiet and isinstance(state, DeferredTeamText):
            # Resolve before another run can write to this slot. A pause still freezes its original prose.
            if run.status is RunStatus.paused or not is_standalone_no_reply(state.text):
                state.before += state.text
            self.presentation.resolve_prefix(slot, state, discard=True)
            state = True
        if not failed and (state is True or (not self.hold_no_reply and self.prepared_history is not None)):
            return
        part = state if isinstance(state, DeferredTeamText) else None
        if run.status is RunStatus.paused or (part is not None and run.status is RunStatus.completed):
            carried = next((row.content for row in baseline if row.run_id == run.run_id), None)
            handover = run.handover_after(carried)
        else:
            handover = run.new_handover_content
        if self.quiet and run.status is RunStatus.completed and handover:
            handover = without_no_report_tail(handover, prose=None)
        marker = self.hold_no_reply and state is not False and not failed and is_standalone_no_reply(handover or "")
        if part is not None and (failed or marker or not handover or not part.text.strip()):
            self.presentation.resolve_prefix(slot, part, discard=True)
            part = None
        if not handover or marker:
            return
        if part is not None and part.text.endswith("\n\n"):
            # joined_texts strips both paragraphs when a completion-only answer follows a tool.
            prefix = f"{part.text.strip()}\n\n"
            if handover.startswith(prefix):
                part.visibility = "decided"
                handover = handover.removeprefix(prefix)
                part = None
        part = part or self.presentation.reserve_text(slot)
        part.text, part.visibility = handover, "decided"

    def apply(self, event: TeamRunEvent, *, baseline: tuple[AnyRunRecord, ...] = ()) -> bool:
        """Reduce events in order; ``baseline`` is the durable approval's runs, not later automatic pauses."""
        member = event if isinstance(event, MemberEvent) else None
        inner = member.event if member is not None else event
        run_id = member.run_id if member is not None else self.run_id
        slot = self.presentation.resolve_member_id(member.member_id, member.member_name) if member is not None else None
        if isinstance(inner, RunFinished):
            self.records.collect(event)
            if inner.record.status is not RunStatus.paused:
                self._finish_run(slot, inner.record, baseline)
            return False
        if isinstance(inner, TextDelta):
            delta = self._project_delta(slot, run_id, inner)
            if delta is None:
                return False
            event = delta if member is None else replace(member, event=delta)
        elif isinstance(inner, ToolStarted | ToolCompleted):
            if isinstance(inner, ToolStarted) and isinstance(state := self._run_text.get(run_id), DeferredTeamText):
                state.text = f"{state.text.rstrip()}\n\n"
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
        if self.quiet and isinstance(inner, TextDelta) and (part := self.presentation.hold_no_report_tail(slot)):
            self._run_text[run_id] = part
        return True

    def chunk(self, *, finished: bool) -> StructuredStreamChunk:
        """Snapshot the document for progress, keeping tool-only activity provisional in visible checks."""
        shown = self.presentation.document(progress=not finished)
        if self.quiet:
            shown = shown.without_no_report_tails(partial=not finished)
        return StructuredStreamChunk(
            content=shown.render_body(finished=finished, provisional_tools=self.hold_no_reply),
            tool_trace=shown.tool_trace.copy(),
            presentation_state=shown.to_state(),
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

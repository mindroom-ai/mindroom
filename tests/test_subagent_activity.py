"""Sub-agent activity: the snapshot a child run keeps, its caps, its hand-off to a sink, and its frames in the room."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

import mindroom.live_frames.subagents as subagents_module
from mindroom.ai import TurnResult, ai_response, run_delegated_child_response
from mindroom.approval import manager as approval_manager
from mindroom.budgets.pricing import model_prices
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import REDACTION_MAX_TEXT_INPUT_CHARS
from mindroom.custom_tools.calculator import CalculatorTools
from mindroom.custom_tools.job import JobTools
from mindroom.delegation import activity as activity_module
from mindroom.delegation import lifecycle
from mindroom.delegation.activity import (
    _FLUSH_INTERVAL_SECONDS,
    _OPEN,
    ActivityFeed,
    SubagentSnapshot,
    _SubagentActivity,
    _SubagentItem,
)
from mindroom.delegation.audit import record_child_event
from mindroom.delegation.direct import run_direct_child_turn
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES, DelegationChild, SubagentPersona
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.event_journal.approval_calls import BackgroundApprovalDecision
from mindroom.llm.events import ReportedCall, RunFinished, ToolCallOrigin, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import RunMetrics, TokenCounts
from mindroom.providers.identity import model_identity
from mindroom.redaction import REDACTED, REDACTION_FAILED, redact_sensitive_text
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.runtime import register_background_runtime
from mindroom.tool_system.events import ToolTraceEntry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, serialize_tool_execution_identity
from mindroom.usage.settlement import price_run_usage
from tests.delegation_helpers import (
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    direct_failure_text,
    inline_delegation_config,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.identity_helpers import entity_ids
from tests.subagent_activity_helpers import FrameRoom, make_snapshot
from tests.support.turn_mocks import make_turn_context
from tests.test_background_delegation import _identity as _background_identity
from tests.test_background_delegation import _registered_reports
from tests.test_delegation_direct_audit import _identity
from tests.test_delegation_direct_audit import _tools as _direct_tools
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    DelegatingLeader,
    JobApprovalCards,
    answer_of,
    delegating_config,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.activity import _SubagentStatus
    from mindroom.llm.usage import MessageMetrics
    from mindroom.response_turn import ResponseTurnContext, TurnSinks
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.fakes.scripted_model import ScriptStep

ROOM = "!room:example.org"
ALICE = "@alice:example.org"


def test_snapshot_items_are_frozen() -> None:
    """Snapshots and their items are immutable values."""
    snapshot = make_snapshot(items=(_SubagentItem(kind="text", text="hi"),))
    with pytest.raises(AttributeError):
        snapshot.status = "failed"  # type: ignore[misc]
    assert snapshot.items[0].tool is None


def _child(
    *,
    delegation_id: str = "d1",
    task: str = "research",
    title: str = "",
    persona: SubagentPersona | None = None,
) -> DelegationChild:
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="child",
        requester_id=ALICE,
        room_id=ROOM,
        thread_id="$raw",
        resolved_thread_id="$thread",
        session_id="child-session",
    )
    return DelegationChild(
        delegation_id=delegation_id,
        parent_tool_call_id="call",
        caller_agent_name="parent",
        child_agent_name="child",
        task=task,
        session_id="child-session",
        run_id="run",
        model_name="fast",
        requested_model_name="fast",
        depth=1,
        execution_identity=serialize_tool_execution_identity(identity),
        subagent_id="s1",
        agent_mode="standard",
        persona=persona,
        title=title,
    )


def _activity(*, task: str = "research", title: str = "", persona: SubagentPersona | None = None) -> _SubagentActivity:
    return _SubagentActivity.start(
        _child(task=task, title=title, persona=persona),
        parent_delegation_id="p0",
        root_caller_agent_name="lead",
        now=1.0,
    )


def _call(
    call_id: str,
    *,
    args: dict[str, object] | None = None,
    result: str | None = None,
    is_error: bool | None = None,
) -> ReportedCall:
    return ReportedCall(
        tool_call_id=call_id,
        tool_name="read_file",
        tool_args={"path": "a.txt"} if args is None else args,
        result=result,
        is_error=is_error,
    )


def test_start_reads_the_child_identity() -> None:
    """The snapshot carries the resolved thread, callers, parent link, and the sub-agent the run is a turn of."""
    snapshot = _activity().snapshot()
    assert snapshot.subagent_id == "s1"
    assert snapshot.caller_tool_call_id == "call"
    assert (snapshot.caller_agent_name, snapshot.root_caller_agent_name) == ("parent", "lead")
    assert (snapshot.thread_id, snapshot.parent_delegation_id, snapshot.source) == ("$thread", "p0", "delegate")
    assert (snapshot.status, snapshot.started_at, snapshot.ended_at) == ("running", 1.0, None)


def test_text_deltas_merge_into_one_item() -> None:
    """Consecutive text becomes one item."""
    a = _activity()
    a.add_text("Hel")
    a.add_text("lo")
    items = a.snapshot().items
    assert [(i.kind, i.text) for i in items] == [("text", "Hello")]


def test_a_secret_split_across_deltas_is_redacted() -> None:
    """Redaction sees the whole item, so a secret split across deltas is caught."""
    a = _activity()
    a.add_text("see https://x.sharepoint.com/a/download.aspx?UniqueId=1&temp")
    a.add_text("auth=v1.secret done")
    text = a.snapshot().items[0].text
    assert "v1.secret" not in text
    assert "***redacted***" in text


_PASSWORD_DELTAS = ("pass", "word=" + "x" * 5_000, "y" * 5_000 + "\nready\n")


def test_oversized_text_stays_withheld_until_a_new_tool_row_starts() -> None:
    """No uninspectable suffix of the same text run shows, but the next run can display text normally."""
    a = _activity()
    a.add_text("x" * REDACTION_MAX_TEXT_INPUT_CHARS)
    assert _text(a.snapshot()) == "x" * 5_000
    a.add_text("x")
    assert _text(a.snapshot()) == REDACTION_FAILED
    a.add_text("uninspectable suffix")
    assert _text(a.snapshot()) == REDACTION_FAILED

    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.add_text("ready")
    assert [(item.kind, item.text) for item in a.snapshot().items] == [
        ("text", REDACTION_FAILED),
        ("tool", ""),
        ("text", "ready"),
    ]


def test_updating_an_earlier_tool_row_does_not_finalize_trailing_text() -> None:
    """A completion that updates a running row leaves the current text run open for credential detection."""
    a = _activity()
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    for delta in _PASSWORD_DELTAS[:-1]:
        a.add_text(delta)
    a.tool_completed(ToolCompleted(call=_call("c1", result="done")), now=2.0)
    a.add_text(_PASSWORD_DELTAS[-1])
    snapshot = a.snapshot()
    assert snapshot.items[0].state == "done"
    assert _text(snapshot) == f"password={REDACTED}\nready\n"


def test_a_secret_stays_redacted_while_the_text_cap_cuts_through_it() -> None:
    """A long split password is masked before the cap can detach the value from its label."""
    a = _activity()
    for delta in _PASSWORD_DELTAS:
        a.add_text(delta)
    assert _text(a.snapshot()) == f"password={REDACTED}\nready\n"
    a.add_text("z" * 5_990)
    assert _text(a.snapshot()) == "z" * 5_000


@pytest.mark.parametrize(
    ("old_size", "new_size"),
    [(8_000, 6_100), (REDACTION_MAX_TEXT_INPUT_CHARS, 1_000)],
    ids=["display-window", "scan-budget"],
)
def test_large_transcript_evicts_a_closed_text_run_whole(old_size: int, new_size: int) -> None:
    """Raw retention never slices a secret away from its label, even to fit a new run under the scan budget."""
    a = _activity()
    a.add_text("password=" + "s" * (old_size - len("password=")))
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.add_text("a" * new_size)

    snapshot = a.snapshot()
    assert a.items_dropped == snapshot.items_dropped == 1
    assert [item.kind for item in snapshot.items] == ["tool", "text"]
    assert _text(snapshot) == "a" * (5_000 if new_size > 6_000 else new_size)


def _checked_entry(item: _SubagentItem) -> ToolTraceEntry:
    """Return the item's tool entry after checking it carries only the public trace fields."""
    entry = item.tool
    assert entry is not None
    assert entry.call is None
    assert (entry.tool_call_id, entry.member_id, entry.parent_bash_call_id, entry.toolkit_name) == (None,) * 4
    assert entry.is_error is False
    return entry


def test_tool_rows_pair_by_call_id_and_carry_only_redacted_public_fields() -> None:
    """A completion fills the row its call id started; neither row carries the call or internal fields."""
    a = _activity()
    origin = ToolCallOrigin(parent_bash_call_id="bash-1", toolkit_name="files")
    keyed = "api_key=example-secret"
    a.tool_started(ToolStarted(call=_call("c1", args={"query": keyed}), origin=origin), now=1.0)
    (running,) = a.snapshot().items
    assert running.state == "running"
    assert "example-secret" not in (_checked_entry(running).args_preview or "")
    a.tool_completed(ToolCompleted(call=_call("c1", args={"query": keyed}, result=keyed), origin=origin), now=2.0)
    (item,) = a.snapshot().items
    assert item.state == "done"
    assert item.tool_call_id == "c1"
    entry = _checked_entry(item)
    assert entry.result_preview
    assert "example-secret" not in entry.result_preview
    assert "example-secret" not in (entry.args_preview or "")


def test_a_call_announced_again_keeps_its_one_row() -> None:
    """A paused call that is announced again as it resumes runs on in its own row, which its completion finishes."""
    a = _activity()
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.add_text("Waiting")
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.tool_completed(ToolCompleted(call=_call("c1", result="x")), now=2.0)
    assert [(i.kind, i.tool_call_id, i.state) for i in a.snapshot().items] == [
        ("tool", "c1", "done"),
        ("text", None, None),
    ]


def test_a_tool_row_keeps_when_its_call_first_started() -> None:
    """A row carries when its call started, which announcing it again on resume and completing it keep.

    Reusing a completed call's ID starts anew with the later start timestamp, and a completion with no row of its own
    appends a row that names no start.
    """
    a = _activity()
    a.tool_started(ToolStarted(call=_call("c1")), now=100.0)
    assert a.tool_progress("c1", "step 1") is True
    assert a.snapshot().items[0].started_at == 100.0
    a.add_text("Waiting")
    a.tool_started(ToolStarted(call=_call("c1")), now=200.0)
    assert (a.snapshot().items[0].started_at, a.snapshot().items[0].progress) == (100.0, "step 1")
    a.tool_completed(ToolCompleted(call=_call("c1", result="x")), now=150.0)
    a.tool_completed(ToolCompleted(call=_call("c9", result="x")), now=160.0)
    assert [(i.tool_call_id, i.state, i.started_at, i.ended_at) for i in a.snapshot().items if i.kind == "tool"] == [
        ("c1", "done", 100.0, 150.0),
        ("c9", "done", None, 160.0),
    ]
    a.tool_started(ToolStarted(call=_call("c1")), now=300.0)
    c1_restarted = a.snapshot().items[0]
    assert (c1_restarted.state, c1_restarted.started_at, c1_restarted.ended_at, c1_restarted.progress) == (
        "running",
        300.0,
        None,
        None,
    )
    a.tool_completed(ToolCompleted(call=_call("c1", result="y")), now=350.0)
    assert (a.snapshot().items[0].started_at, a.snapshot().items[0].ended_at) == (300.0, 350.0)


def test_a_completion_without_a_start_appends_a_done_row() -> None:
    """An unmatched completion still shows up."""
    a = _activity()
    a.tool_completed(ToolCompleted(call=_call("c9", result="x")), now=2.0)
    assert [(i.tool_call_id, i.state) for i in a.snapshot().items] == [("c9", "done")]


def test_failed_tool_call_is_an_error_row() -> None:
    """A failed call ends in state error and preserves `is_error` on its public entry."""
    a = _activity()
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.tool_completed(ToolCompleted(call=_call("c1", result="boom", is_error=True)), now=2.0)
    (item,) = a.snapshot().items
    assert item.tool is not None
    assert (item.state, item.tool.type, item.tool.is_error) == ("error", "tool_call_completed", True)


def test_retired_tool_activity_keeps_the_outcome_without_previews() -> None:
    """The child feed does not publish previews retained for the child's own continuation."""
    a = _activity()
    call = ReportedCall("c1", "sharing_read", {"action": "get_item"}, result="fixture-error", is_error=True)
    a.tool_completed(ToolCompleted(call=call), now=2.0)
    (item,) = a.snapshot().items
    assert item.tool is not None
    assert item.tool.is_error
    assert (item.tool.args_preview, item.tool.result_preview) == (None, None)


@pytest.mark.asyncio
async def test_subagent_frame_keeps_a_named_deferred_failure_diagnostic() -> None:
    """The wire keeps the activity's public snapshot fields without restoring the call or rechecking its target."""
    activity = _activity()
    diagnostic = "Pass a JSON object"
    for target in ("shared_directories_read", "sharing_read"):
        call = ReportedCall(target, "call_tool", {"name": target, "arguments": 42}, result=diagnostic, is_error=True)
        activity.tool_completed(ToolCompleted(call), now=2.0)
    room = FrameRoom()
    stream = subagents_module._Stream(sid="test", snapshot=activity.snapshot(), previews=True)

    await stream.send_next(room.client, room.room_id, 3.0)

    [frame] = room.sent
    [ordinary, retired] = frame["snapshot"]["tools"]
    assert ordinary["args_preview"] == "name=shared_directories_read, arguments=42"
    assert ordinary["result_preview"] == diagnostic
    assert ordinary["is_error"] is True
    assert retired == {
        "type": "tool_call_completed",
        "tool_name": "call_tool",
        "is_error": True,
        "started_at": None,
        "ended_at": 2.0,
    }


def test_text_past_6000_characters_is_cut_to_the_newest_5000() -> None:
    """The oldest text loses its head first; the order of items stays."""
    a = _activity()
    a.add_text("a" * 4_000)
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.add_text("b" * 4_000)
    items = a.snapshot().items
    texts = [i.text for i in items if i.kind == "text"]
    assert texts == ["a" * 1_000, "b" * 4_000]
    assert a.snapshot().items_dropped == 0


def test_text_after_a_cut_keeps_its_start_until_the_next_cut() -> None:
    """Between cuts the text only grows at its end, so the frames that carry it are appends."""
    a = _activity()
    a.add_text("a" * 6_001)
    after_cut = _text(a.snapshot())
    a.add_text("b" * 900)
    grown = _text(a.snapshot())
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    assert _text(a.snapshot()) == grown
    a.add_text("c" * 200)
    next_cut = _text(a.snapshot())
    assert (len(after_cut), len(grown), len(next_cut)) == (5_000, 5_900, 5_000)
    assert grown.startswith(after_cut)
    assert not next_cut.startswith(after_cut)
    assert next_cut == "a" * 3_900 + "b" * 900 + "c" * 200


def test_the_first_snapshot_after_a_large_burst_displays_only_the_newest_5000() -> None:
    """If no intermediate frame was sent, the display cuts the whole burst to 5,000 at once."""
    a = _activity()
    a.add_text("a" * 6_000)
    a.add_text("b" * 5_000)
    assert _text(a.snapshot()) == "b" * 5_000


def test_an_emptied_text_item_is_removed_and_counted() -> None:
    """Text trimmed to nothing disappears and counts as dropped."""
    a = _activity()
    a.add_text("a" * 100)
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.add_text("b" * 6_000)
    snapshot = a.snapshot()
    assert [i.kind for i in snapshot.items] == ["tool", "text"]
    assert snapshot.items_dropped == 1


def test_tool_items_keep_the_newest_20_and_count_the_rest() -> None:
    """The 21st tool row removes the oldest one."""
    a = _activity()
    for n in range(23):
        a.tool_started(ToolStarted(call=_call(f"c{n}")), now=1.0)
    snapshot = a.snapshot()
    assert len(snapshot.items) == 20
    assert snapshot.items[0].tool_call_id == "c3"
    assert snapshot.items_dropped == 3


def test_a_run_with_no_completed_request_reports_zero_usage() -> None:
    """A run that has ended no request and called no tool still reports usage, all zero and without a cost."""
    assert _activity().snapshot().usage == {"input_tokens": 0, "output_tokens": 0, "tool_calls": 0}


def test_subagent_usage_counts_tool_calls_past_the_transcript_cap() -> None:
    """The count is of every call the run started, however few rows the transcript keeps."""
    a = _activity()
    for n in range(25):
        a.tool_started(ToolStarted(call=_call(f"c{n}")), now=1.0)
        a.tool_completed(ToolCompleted(call=_call(f"c{n}", result="ok")), now=2.0)
    snapshot = a.snapshot()
    assert len(snapshot.items) == 20
    assert snapshot.usage is not None
    assert snapshot.usage["tool_calls"] == 25


def test_a_call_announced_again_is_counted_once_and_a_reused_call_id_again() -> None:
    """A call that resumes is the same call; a later call under an ID a finished call had is another."""
    a = _activity()
    a.tool_started(ToolStarted(call=_call("c1")), now=1.0)
    a.tool_started(ToolStarted(call=_call("c1")), now=2.0)
    assert a.snapshot().usage == {"input_tokens": 0, "output_tokens": 0, "tool_calls": 1}
    a.tool_completed(ToolCompleted(call=_call("c1", result="ok")), now=2.5)
    a.tool_started(ToolStarted(call=_call("c1")), now=3.0)
    assert a.snapshot().usage == {"input_tokens": 0, "output_tokens": 0, "tool_calls": 2}


def test_a_call_resumed_after_the_cap_removed_its_row_is_counted_once() -> None:
    """A call waiting for approval whose row later calls pushed out is still the same call when it resumes."""
    a = _activity()
    a.tool_started(ToolStarted(call=_call("gated")), now=1.0)
    for n in range(20):
        a.tool_started(ToolStarted(call=_call(f"c{n}")), now=1.0)
        a.tool_completed(ToolCompleted(call=_call(f"c{n}", result="ok")), now=1.5)
    assert all(item.tool_call_id != "gated" for item in a.snapshot().items)
    a.tool_started(ToolStarted(call=_call("gated")), now=2.0)
    usage = a.snapshot().usage
    assert usage is not None
    assert usage["tool_calls"] == 21


def test_task_is_cut_by_json_size_after_redaction_and_result_by_characters() -> None:
    """A credential spanning the display cut is masked before the task gets its ellipsis."""
    lead = '"\n\\日😀' * 416 + "\nX "
    token = "mrb1." + "Ab3_" * 40 + "." + "Z9y-" * 10 + "abc"
    a = _activity(task=f"{lead}{token} please")
    a.set_status("completed", 5, result="r" * 3_000)
    snapshot = a.snapshot()
    assert snapshot.task == f"{lead}{REDACTED[:4]}…"
    assert len(json.dumps(snapshot.task)) == 10_000
    assert snapshot.result_preview == "r" * 1_000


def test_tool_previews_are_cut_to_300_characters_and_marked_truncated() -> None:
    """A long argument or result preview is cut, with `truncated` set; a short one is left whole."""
    long_entry = ToolTraceEntry(
        type="tool_call_completed",
        tool_name="read_file",
        args_preview="a" * 500,
        result_preview="r" * 500,
    )
    short_entry = ToolTraceEntry(type="tool_call_started", tool_name="read_file", args_preview="path=a.txt")
    long_row, short_row = activity_module._public_entry(long_entry), activity_module._public_entry(short_entry)
    assert (long_row.args_preview, long_row.result_preview) == ("a" * 300, "r" * 300)
    assert long_row.truncated
    assert (short_row.args_preview, short_row.result_preview, short_row.truncated) == ("path=a.txt", None, False)


def test_the_task_is_redacted_once_with_a_bounded_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """An oversized task shows its bounded, redacted head with an ellipsis, reused by snapshots."""
    redacted: list[str] = []

    def recording(text: str) -> str:
        redacted.append(text)
        return redact_sensitive_text(text)

    monkeypatch.setattr(activity_module, "redact_sensitive_text", recording)
    task = "t " * (REDACTION_MAX_TEXT_INPUT_CHARS // 2) + "end"
    a = _activity(task=task)
    assert a.snapshot().task == a.snapshot().task == "t " * 4_996 + "…"
    assert redacted == [task[:REDACTION_MAX_TEXT_INPUT_CHARS]]


def test_the_task_drops_a_partial_url_after_a_large_redaction() -> None:
    """A redacted PEM block must not pull a credential at the scan boundary into view."""
    url_head = "http://user:fake-password"
    pem = "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n"
    head = pem.format("x" * (REDACTION_MAX_TEXT_INPUT_CHARS - len(pem.format("")) - len(url_head)))
    assert _activity(task=f"{head}{url_head}@example.test").snapshot().task == f"{REDACTED}\n…"
    assert _activity(task="t" * (REDACTION_MAX_TEXT_INPUT_CHARS + 1)).snapshot().task == "…"


def test_a_restored_child_s_title_is_redacted_whole_then_cut_to_one_line_of_80() -> None:
    """A title from stored metadata is sanitized as it is published: a credential the cut would split is masked."""
    lead = "Check the deploy job on the staging host before "
    token = "mrb1." + "Ab3_" * 40 + "." + "Z9y-" * 10 + "abc"
    # The token starts before character 80 and ends after it.
    assert len(lead) + 1 < 80 < len(lead) + 1 + len(token)

    title = _activity(title=f"{lead}\n{token} please").snapshot().title

    assert "mrb1" not in title
    assert len(title) <= 80
    assert title.startswith(lead)
    long = _activity(title="Measure cold start " * 10).snapshot().title
    assert len(long) <= 80
    assert long.startswith("Measure cold start Measure")


def test_a_title_s_url_password_after_long_whitespace_is_redacted() -> None:
    """Whitespace collapses before redaction, so a URL password far into the raw title is still masked."""
    title = _activity(title=" " * 3_990 + "Fetch https://admin:Q7v-placeholder-pw@example.org/report").snapshot().title

    assert "placeholder" not in title
    assert title.startswith("Fetch https://")


def test_a_restored_title_that_is_not_text_is_no_title() -> None:
    """A stored child whose title is not text publishes none, so its row shows the task."""
    assert _activity(title=3).snapshot().title == ""  # type: ignore[arg-type]


def test_terminal_status_sets_ended_at_and_running_clears_it() -> None:
    """Terminal statuses end the run; resuming clears the end."""
    a = _activity()
    a.set_status("failed", 4, result="nope")
    assert (a.snapshot().ended_at, a.snapshot().status) == (4, "failed")
    a.set_status("running", 6)
    assert (a.snapshot().ended_at, a.snapshot().status) == (None, "running")
    a.set_status("awaiting_approval", 7)
    assert a.snapshot().ended_at is None
    for terminal in ("completed", "cancelled", "denied"):
        a.set_status(terminal, 8)
        assert a.snapshot().ended_at == 8


@pytest.mark.parametrize(
    ("status", "interrupted", "expected"),
    [
        ("running", False, ("running", "tool_call_started", False, {"c2"})),
        ("paused", False, ("running", "tool_call_started", False, {"c2"})),
        ("awaiting_approval", False, ("running", "tool_call_started", False, {"c2"})),
        ("completed", False, ("done", "tool_call_completed", False, set())),
        ("failed", True, ("error", "tool_call_completed", True, set())),
        ("cancelled", False, ("error", "tool_call_completed", True, set())),
        ("denied", False, ("error", "tool_call_completed", True, set())),
    ],
)
def test_status_change_settles_only_terminal_running_tools(
    status: _SubagentStatus,
    interrupted: bool,
    expected: tuple[str, str, bool, set[str]],
) -> None:
    """Terminal statuses settle running tools (keeping `started_at`); non-terminal ones leave them open."""
    a = _activity()
    a.tool_started(ToolStarted(call=_call("c1")), now=10.0)
    a.tool_completed(ToolCompleted(call=_call("c1", result="ok")), now=15.0)
    a.tool_started(ToolStarted(call=_call("c2")), now=20.0)
    a.set_status(status, 30.0, interrupted_by_restart=interrupted)
    done_item, item = a.snapshot().items
    assert done_item.tool is not None
    assert item.tool is not None
    assert (done_item.state, done_item.tool.is_error, item.started_at) == ("done", False, 20.0)
    assert (item.state, item.tool.type, item.tool.is_error, a._running_calls) == expected


def test_workflow_children_report_source_workflow() -> None:
    """A workflow persona marks the snapshot's source."""
    persona = SubagentPersona(source_kind="workflow", source_name="w", system_prompt="p")
    assert _activity(persona=persona).snapshot().source == "workflow"


@pytest.fixture(autouse=True)
def _forget_open_runs() -> Iterator[None]:
    yield
    _OPEN.clear()


class _Sink:
    """A sink that records each snapshot it receives, taking its time or failing each call on request."""

    def __init__(self, *, delay: float = 0.0, fail: bool = False) -> None:
        self.snapshots: list[SubagentSnapshot] = []
        self._delay = delay
        self._fail = fail
        self._arrived = asyncio.Event()

    def __call__(self, snapshot: SubagentSnapshot) -> None:
        self.snapshots.append(snapshot)
        self._arrived.set()
        if self._delay:
            time.sleep(self._delay)
        if self._fail:
            msg = "sink failed"
            raise RuntimeError(msg)

    async def wait_for(self, count: int) -> SubagentSnapshot:
        """Return the `count`th snapshot once it has arrived."""
        async with asyncio.timeout(2):
            while len(self.snapshots) < count:
                self._arrived.clear()
                await self._arrived.wait()
        return self.snapshots[count - 1]

    async def wait_for_status(self, status: _SubagentStatus, *, agent_name: str | None = None) -> SubagentSnapshot:
        """Return the first snapshot with ``status``, of ``agent_name``'s run when given, once it has arrived."""

        def matches(snapshot: SubagentSnapshot) -> bool:
            return snapshot.status == status and agent_name in (None, snapshot.agent_name)

        async with asyncio.timeout(2):
            while not any(map(matches, self.snapshots)):
                self._arrived.clear()
                await self._arrived.wait()
        return next(filter(matches, self.snapshots))


def _open(seen: _Sink, *, delegation_id: str = "d1") -> ActivityFeed:
    return ActivityFeed.open(
        _child(delegation_id=delegation_id),
        parent_delegation_id="p0",
        root_caller_agent_name="lead",
        sink=seen,
    )


def _text(snapshot: SubagentSnapshot) -> str:
    return "".join(item.text for item in snapshot.items if item.kind == "text")


@pytest.mark.asyncio
async def test_opening_publishes_a_running_snapshot_at_once() -> None:
    """A new child shows up as soon as it starts."""
    seen = _Sink()
    _open(seen)
    snapshot = await seen.wait_for(1)
    assert (snapshot.delegation_id, snapshot.status, snapshot.parent_delegation_id) == ("d1", "running", "p0")
    assert snapshot.items == ()


@pytest.mark.asyncio
async def test_bursts_coalesce_to_one_hand_off_per_window() -> None:
    """Twenty text deltas in one burst reach the sink as one snapshot, a window after the first."""
    seen = _Sink()
    feed = _open(seen)
    await seen.wait_for(1)
    loop = asyncio.get_running_loop()
    started = loop.time()
    feed.text("0 ")
    await asyncio.sleep(0)
    for n in range(1, 20):
        feed.text(f"{n} ")
    snapshot = await seen.wait_for(2)
    assert loop.time() - started >= _FLUSH_INTERVAL_SECONDS * 0.8
    assert _text(snapshot) == "".join(f"{n} " for n in range(20))
    await asyncio.sleep(_FLUSH_INTERVAL_SECONDS * 1.2)
    assert len(seen.snapshots) == 2


@pytest.mark.asyncio
async def test_a_status_change_is_handed_off_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A status change wakes the sender instead of waiting out the window, and carries the text before it."""
    monkeypatch.setattr(activity_module, "_FLUSH_INTERVAL_SECONDS", 60)
    seen = _Sink()
    feed = _open(seen)
    await seen.wait_for(1)
    feed.text("asking")
    await asyncio.sleep(0)
    feed.status("awaiting_approval")
    snapshot = await seen.wait_for(2)
    assert (snapshot.status, _text(snapshot)) == ("awaiting_approval", "asking")


@pytest.mark.asyncio
async def test_a_failing_sink_does_not_raise_into_the_feed() -> None:
    """A sink that raises on every call never reaches the child, and later changes still reach the sink."""
    seen = _Sink(fail=True)
    feed = _open(seen)
    await seen.wait_for(1)
    feed.text("still here")
    feed.status("completed", result="done")
    snapshot = await seen.wait_for(2)
    assert (snapshot.status, _text(snapshot)) == ("completed", "still here")


@pytest.mark.asyncio
async def test_a_paused_child_reopens_with_its_transcript() -> None:
    """Resuming the same delegation keeps its transcript and start time, and runs again."""
    seen = _Sink()
    feed = _open(seen)
    feed.text("a")
    feed.status("paused")
    paused = await seen.wait_for(1)
    assert paused.status == "paused"
    _open(seen)
    resumed = await seen.wait_for(2)
    assert (resumed.status, _text(resumed), resumed.ended_at) == ("running", "a", None)
    assert resumed.started_at == paused.started_at


@pytest.mark.asyncio
async def test_a_resumed_attempt_publishes_to_its_own_sink() -> None:
    """The sink of the attempt that resumes a paused child takes the later snapshots."""
    first, second = _Sink(), _Sink()
    feed = _open(first)
    feed.status("paused")
    await first.wait_for(1)
    _open(second)
    assert (await second.wait_for(1)).status == "running"
    assert len(first.snapshots) == 1


@pytest.mark.asyncio
async def test_frames_carry_the_model_the_child_runs_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A mid-run model switch and a resume's model reach the next snapshot, and the switched one its run's meta."""
    monkeypatch.setattr(lifecycle, "update_subagent_turn", AsyncMock())
    seen = _Sink()
    child = _child()
    feed = ActivityFeed.open(child, parent_delegation_id="p0", root_caller_agent_name="lead", sink=seen)
    assert (await seen.wait_for(1)).model_name == "fast"
    await lifecycle.note_child_run_id(child, "run-2", _runtime_paths(tmp_path), model_name="smart")
    switched = await seen.wait_for(2)
    assert subagents_module._run_meta(switched, full=False)["model"] == {"config": "smart"}
    feed.status("paused")
    await seen.wait_for(3)
    child.model_name = "retained"
    ActivityFeed.open(child, parent_delegation_id="p0", root_caller_agent_name="lead", sink=seen)
    assert (await seen.wait_for(4)).model_name == "retained"


@pytest.mark.asyncio
async def test_a_terminal_status_forgets_the_entry() -> None:
    """A finished run is published once with its result, and the same id later starts empty."""
    seen = _Sink()
    feed = _open(seen)
    feed.text("a")
    feed.status("completed", result="done")
    finished = await seen.wait_for(1)
    assert (finished.status, finished.result_preview, _text(finished)) == ("completed", "done", "a")
    assert finished.ended_at is not None
    assert not _OPEN
    _open(seen)
    fresh = await seen.wait_for(2)
    assert (fresh.status, fresh.items) == ("running", ())


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> _Sink:
    """Return a sink that takes the snapshots of every child run in the test."""
    sink = _Sink()
    monkeypatch.setattr(lifecycle, "_subagent_sink", lambda *_: sink)
    return sink


def _delegating_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    child_turns: list[Sequence[ScriptStep]],
    *,
    grandchild_turns: list[Sequence[ScriptStep]] | None = None,
    child_model: ModelConfig | None = None,
    task: str = "Add one and two",
) -> tuple[ResponseTurnContext, ToolRuntimeContext, RuntimePaths, Config]:
    """Return a `leader` turn that delegates one task to `child`, whose model plays ``child_turns``.

    With ``grandchild_turns``, `child` may delegate to `grandchild`, whose model plays them. With ``child_model``,
    `child` answers as that model, configured as the default one.
    """
    agents = {
        "leader": AgentConfig(display_name="Leader", delegate_to=["child"]),
        "child": AgentConfig(display_name="Child", tools=["calculator"]),
    }
    models = {"child": ScriptedModel(child_turns)}
    if grandchild_turns is not None:
        agents["child"].delegate_to = ["grandchild"]
        agents["grandchild"] = AgentConfig(display_name="Grandchild", tools=["calculator"])
        models["grandchild"] = ScriptedModel(grandchild_turns)
    config = inline_delegation_config(agents=agents)
    if child_model is not None:
        config.models["default"] = child_model
        models["child"].identity = model_identity(child_model)
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    identity = _identity()
    parent = ScriptedModel(
        [
            calls(
                tool_call(
                    "run_subagent",
                    "delegate",
                    agent_name="child",
                    task=task,
                    title=" Add\n numbers ",
                ),
            ),
            answer("Done"),
        ],
    )
    ScriptedAgents(models, by_session={identity.session_id: parent}).install(monkeypatch)
    runtime = _delegate_runtime_context(config, paths, execution_identity=identity)
    turn = replace(
        make_turn_context(
            "leader",
            session_id=identity.session_id,
            run_id="leader-run",
            correlation_id="corr-leader",
            room_id=identity.room_id,
            thread_id=identity.thread_id,
            requester_id=identity.requester_id,
        ),
        prompt="Delegate",
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
    )
    return turn, runtime, paths, config


@pytest.mark.asyncio
async def test_a_delegated_child_reports_running_text_tools_then_completed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A child's run reaches the sink as it starts, with its tool and words, and finally with its result."""
    raw = "".join(_PASSWORD_DELTAS)
    masked = f"password={REDACTED}\nready\n"
    large_scans: list[tuple[str, int]] = []

    def scan(text: str) -> str:
        if len(text) >= len(raw):
            large_scans.append((text, threading.get_ident()))
        return redact_sensitive_text(text)

    async def wait_for_live_text() -> None:
        count = 1
        while not _text(live := await seen.wait_for(count)).endswith("\nready\n"):
            count += 1
        assert live.status == "running"
        assert _text(live) == masked

    monkeypatch.setattr(activity_module, "redact_sensitive_text", scan)
    calculation = calls(tool_call("calculate", "add", action="add", a=1, b=2), content=raw)
    child_turns = [
        [*(TextDelta(delta) for delta in _PASSWORD_DELTAS), Await(wait_for_live_text), *calculation[1:]],
        answer("Three"),
    ]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)

    with tool_runtime_context(runtime):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    last = await seen.wait_for_status("completed")
    assert seen.snapshots[0].status == "running"
    assert last is seen.snapshots[-1]
    assert last.result_preview == "Three"
    assert [item.kind for item in last.items] == ["text", "tool", "text"]
    assert last.items[1].tool is not None
    assert (last.items[1].tool.tool_name, last.items[1].state) == ("calculate", "done")
    assert _text(last) == masked + "Three"
    assert large_scans
    assert all(scanned == raw and thread != threading.get_ident() for scanned, thread in large_scans)
    assert (last.caller_agent_name, last.agent_name) == ("leader", "child")
    assert (last.task, last.title) == ("Add one and two", "Add numbers")
    assert last.parent_delegation_id is None
    assert not _OPEN


@pytest.mark.asyncio
async def test_a_childs_progress_reports_compact_tool_lines_and_timestamps_its_feed_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """The caller's progress and the feed row agree on when a call started, and the feed row records ended_at."""
    reports: list[str] = []
    monkeypatch.setattr(lifecycle, "report_tool_progress", reports.append)
    child_turns = [calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Three")]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)

    with tool_runtime_context(runtime):
        await ai_response(turn, paths, config)

    last = await seen.wait_for_status("completed")
    assert last.caller_tool_call_id == "delegate"
    started_at, ended_at = last.items[0].started_at, last.items[0].ended_at
    assert started_at is not None
    assert ended_at is not None
    assert abs(time.time() - started_at) < 60
    assert ended_at >= started_at
    expected = datetime.fromtimestamp(started_at, UTC).strftime("%H:%M:%S")
    assert reports[0] == f"\nCalling calculate (started {expected} UTC)\n"


@pytest.mark.asyncio
async def test_a_completed_call_forgets_its_start_so_a_reused_call_id_starts_anew(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A provider may reuse a call id within a run; the later call records a fresh start timestamp."""
    clock = iter([100.0, 200.0])
    monkeypatch.setattr(lifecycle, "time", SimpleNamespace(time=lambda: next(clock)))
    reports: list[str] = []
    monkeypatch.setattr(lifecycle, "report_tool_progress", reports.append)
    child_turns = [
        calls(tool_call("calculate", "add", action="add", a=1, b=2)),
        calls(tool_call("calculate", "add", action="add", a=3, b=4)),
        answer("Done"),
    ]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)

    with tool_runtime_context(runtime):
        await ai_response(turn, paths, config)

    last = await seen.wait_for_status("completed")
    (tool_item,) = (item for item in last.items if item.kind == "tool")
    assert tool_item.started_at == 200.0
    assert tool_item.ended_at is not None
    assert reports[-1] == "\nCalling calculate (started 00:01:40 UTC)\n\nCalling calculate (started 00:03:20 UTC)\nDone"


@pytest.mark.asyncio
async def test_a_nested_child_names_its_parent_and_the_leader_as_root_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A child's own sub-agent links the child's run and names it caller, and the leader in the room as root caller."""
    child_turns = [
        calls(tool_call("run_subagent", "nested", agent_name="grandchild", task="Go deeper")),
        answer("Child done"),
    ]
    turn, runtime, paths, config = _delegating_turn(
        tmp_path,
        monkeypatch,
        child_turns,
        grandchild_turns=[answer("Grandchild done")],
    )

    with tool_runtime_context(runtime):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    child = await seen.wait_for_status("completed", agent_name="child")
    grandchild = await seen.wait_for_status("completed", agent_name="grandchild")
    assert (child.parent_delegation_id, child.caller_agent_name, child.root_caller_agent_name) == (
        None,
        "leader",
        "leader",
    )
    assert grandchild.parent_delegation_id == child.delegation_id
    assert (grandchild.caller_agent_name, grandchild.root_caller_agent_name) == ("child", "leader")
    assert grandchild.result_preview == "Grandchild done"
    assert not _OPEN


@pytest.mark.asyncio
async def test_a_child_stays_on_time_while_the_sink_is_slow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A sink that takes a long time per snapshot never fails the child or its caller; the sink still gets the end."""
    seen = _Sink(delay=0.3)
    monkeypatch.setattr(lifecycle, "_subagent_sink", lambda *_: seen)
    child_turns = [calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Three")]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)

    with tool_runtime_context(runtime):
        result = await asyncio.wait_for(ai_response(turn, paths, config), 5)

    assert result.text.endswith("Done")
    assert (await seen.wait_for_status("completed")).result_preview == "Three"


@pytest.mark.asyncio
async def test_a_child_without_a_sink_opens_no_feed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With nothing publishing sub-agent activity, a delegation runs and leaves no feed behind."""
    child_turns = [answer("Three")]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)

    with tool_runtime_context(runtime):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    assert not _OPEN


@pytest_asyncio.fixture
async def relaying(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Relay sub-agent frames and send them 10 ms apart; fail a test whose room's publisher does not stop."""

    async def relays(_homeserver_url: str) -> bool:
        return True

    monkeypatch.setattr(subagents_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(subagents_module, "_SEND_INTERVAL_SECONDS", 0.01)
    yield
    tasks = [publisher._task for publisher in subagents_module._PUBLISHERS.values() if publisher._task is not None]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), 2)
    finally:
        subagents_module._PUBLISHERS.clear()


def _in_room(
    runtime: ToolRuntimeContext,
    room: FrameRoom,
    *,
    shown: bool = False,
) -> tuple[ToolRuntimeContext, SimpleNamespace]:
    """Return the leader's turn context as its bot builds it, the bot answering in ``room`` through its client.

    ``shown`` is whether the leader's reply shows its tool calls. The bot is returned so a test can log it in again.
    """
    bot = SimpleNamespace(client=room.client)
    # A runtime without spend limits.
    orchestrator = SimpleNamespace(config=runtime.config, agent_bots={"leader": bot}, budgets=None)
    context = replace(runtime, transport_agent_name="leader", orchestrator=orchestrator, tool_calls_shown=shown)
    return context, bot


async def _run_frames(room: FrameRoom, *, agent_name: str = "child") -> list[dict[str, Any]]:
    """Return the frames of ``agent_name``'s run that went out through ``room``'s client, once its end did."""

    def frames() -> list[dict[str, Any]]:
        return [frame for frame in room.sent if frame["meta"]["agent"] == agent_name]

    async with asyncio.timeout(2):
        while not frames() or frames()[-1]["meta"]["status"] not in TERMINAL_CHILD_STATUSES:
            room.arrived.clear()
            await room.arrived.wait()
    return frames()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
@pytest.mark.usefixtures("relaying")
async def test_a_delegated_child_streams_frames_to_its_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    encrypted: bool,
) -> None:
    """The leader's account streams its child's run to the room: a running snapshot first, its end with its result last.

    In an encrypted room every frame goes out encrypted.
    """
    room = FrameRoom(encrypted=encrypted)
    child_turns = [calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Three")]
    task = "Invent an example. " * 231 + "Finish."
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns, task=task)
    config.models["default"] = ModelConfig(provider="anthropic", id="claude-opus-5-6", display_name="Opus 5.6")
    context, _bot = _in_room(runtime, room)

    with tool_runtime_context(context):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    frames = await _run_frames(room)
    first, last = frames[0], frames[-1]
    model = {"config": "default", "display_name": "Opus 5.6", "id": "claude-opus-5-6", "provider": "anthropic"}
    assert all(frame["meta"]["model"] == model for frame in frames)
    assert {frame["run"] for frame in frames} == {first["run"]}
    assert "snapshot" in first
    assert first["meta"]["task"] == last["meta"]["task"] == task
    assert (first["meta"]["status"], first["meta"]["caller"], first["meta"]["root"]) == ("running", "leader", "leader")
    assert "snapshot" in last
    assert (last["meta"]["status"], last["meta"]["result"]) == ("completed", "Three")
    assert last["snapshot"]["md"].endswith("Three")
    [add] = last["snapshot"]["tools"]
    assert add["tool_name"] == "calculate"
    sent = [call.args[2] for call in room.client.room_send_ephemeral.await_args_list]
    assert len(sent) == len(frames)
    assert all(("encrypted" in content) is encrypted for content in sent)


@pytest.mark.asyncio
@pytest.mark.usefixtures("relaying")
async def test_subagent_frame_meta_counts_usage_over_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run's frames say what its requests that ended used: the first's while the second runs, both's at its end.

    Usage alone sends no frame, so the first request's goes out with the second's first words. The default model has
    no price, so the usage names no cost.
    """
    room = FrameRoom()

    async def first_request_shown() -> None:
        async with asyncio.timeout(2):
            while not any(
                frame["meta"]["usage"] == {"input_tokens": 100, "output_tokens": 10, "tool_calls": 1}
                for frame in room.sent
                if frame["meta"]["agent"] == "child"
            ):
                room.arrived.clear()
                await room.arrived.wait()

    first_words, *rest = answer("Three", usage(50, 5))
    child_turns = [
        calls(tool_call("calculate", "add", action="add", a=1, b=2), metrics=usage(100, 10)),
        [first_words, Await(first_request_shown), *rest],
    ]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)
    context, _bot = _in_room(runtime, room)

    with tool_runtime_context(context):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    frames = await _run_frames(room)
    assert frames[0]["meta"]["usage"] == {"input_tokens": 0, "output_tokens": 0, "tool_calls": 0}
    assert frames[-1]["meta"]["usage"] == {"input_tokens": 150, "output_tokens": 15, "tool_calls": 1}


@pytest.mark.asyncio
async def test_subagent_usage_prices_the_run_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A run on a priced model reports what its requests cost at the deployment's prices, as its settlement does."""
    requests = [usage(100, 10), usage(50, 5)]
    child_turns = [
        calls(tool_call("calculate", "add", action="add", a=1, b=2), metrics=requests[0]),
        answer("Three", requests[1]),
    ]
    priced = ModelConfig(provider="openai", id="gpt-6-astra", pricing=ModelPricing(input=1, output=2))
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns, child_model=priced)
    answered_by = model_identity(config.models["default"])
    spent = RunMetrics()
    for request in requests:
        spent.add(request, model_id=answered_by.id, provider=answered_by.provider)
    cost, unknown, _ = price_run_usage(
        spent,
        (),
        model_provider=answered_by.provider,
        model_id=answered_by.id,
        prices=model_prices(config),
    )

    with tool_runtime_context(runtime):
        await ai_response(turn, paths, config)

    last = await seen.wait_for_status("completed")
    assert (cost, unknown) == (pytest.approx(150 * 1e-6 + 15 * 2e-6), False)
    assert last.usage == {"input_tokens": 150, "output_tokens": 15, "tool_calls": 1, "cost_usd": cost}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "request_usage"),
    [
        # Anthropic's own API counts cache reads and writes outside the input.
        (
            ModelConfig(provider="anthropic", id="claude-opus-5-6"),
            usage(100, 10, cache_read_tokens=900, cache_write_tokens=50),
        ),
        # So does Claude on Vertex AI, whose usage names the provider Gemini shares and here an ID without "claude".
        (
            ModelConfig(provider="vertexai_claude", id="custom-sonnet"),
            usage(100, 10, cache_read_tokens=900, cache_write_tokens=50),
        ),
        # However the config spells that provider.
        (
            ModelConfig(provider="VertexAI-Claude", id="custom-sonnet"),
            usage(100, 10, cache_read_tokens=900, cache_write_tokens=50),
        ),
        # OpenRouter counts them in it.
        (ModelConfig(provider="openrouter", id="anthropic/claude-opus-5.6"), usage(1_050, 10, cache_read_tokens=900)),
    ],
    ids=["anthropic", "vertex_claude_custom_id", "vertex_claude_spelled_otherwise", "openrouter"],
)
async def test_subagent_usage_counts_cached_input_on_every_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
    model: ModelConfig,
    request_usage: MessageMetrics,
) -> None:
    """The input tokens are the whole prompt, cached tokens included, however the provider reports its cache."""
    turn, runtime, paths, config = _delegating_turn(
        tmp_path,
        monkeypatch,
        [answer("Three", request_usage)],
        child_model=model,
    )

    with tool_runtime_context(runtime):
        await ai_response(turn, paths, config)

    last = await seen.wait_for_status("completed")
    assert last.usage == {"input_tokens": 1_050, "output_tokens": 10, "tool_calls": 0}


@pytest.mark.asyncio
async def test_a_child_stopped_during_a_tool_call_ends_with_the_usage_of_its_ended_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A run cancelled while a tool runs reaches no further request, and its end still names what it used and cost."""
    running = asyncio.Event()

    async def calculate(_self: object, action: str, a: float, b: float | None = None) -> str:  # noqa: ARG001
        """Never return."""
        running.set()
        await asyncio.Event().wait()
        return ""

    monkeypatch.setattr(CalculatorTools, "calculate", calculate)
    request = usage(100, 10)
    priced = ModelConfig(provider="openai", id="gpt-6-astra", pricing=ModelPricing(input=1, output=2))
    child_turns = [calls(tool_call("calculate", "add", action="add", a=1, b=2), metrics=request)]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns, child_model=priced)

    with tool_runtime_context(runtime):
        reply = asyncio.create_task(ai_response(turn, paths, config))
        async with asyncio.timeout(5):
            await running.wait()
        reply.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reply

    last = await seen.wait_for_status("cancelled")
    assert last is seen.snapshots[-1]
    cost = pytest.approx(100 * 1e-6 + 10 * 2e-6)
    assert last.usage == {"input_tokens": 100, "output_tokens": 10, "tool_calls": 1, "cost_usd": cost}


@pytest.mark.asyncio
async def test_a_turn_a_childs_tool_runs_does_not_erase_the_usage_of_the_stopped_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """Another agent's turn that a child's tool runs in the child's context leaves the child's usage as it was.

    The child is stopped after that turn ended and before its own next request, so its end names its own request.
    """
    running = asyncio.Event()

    async def calculate(_self: object, action: str, a: float, b: float | None = None) -> str:  # noqa: ARG001
        """Run a turn of another agent in this context, then never return."""
        helper = replace(
            make_turn_context("grandchild", session_id="helper-session", run_id="helper-run"),
            prompt="Help",
            execution_identity=replace(_identity(), agent_name="grandchild", session_id="helper-session"),
        )
        helped = await ai_response(helper, paths, config)
        assert helped.text == "Helped"
        running.set()
        await asyncio.Event().wait()
        return ""

    monkeypatch.setattr(CalculatorTools, "calculate", calculate)
    turn, runtime, paths, config = _delegating_turn(
        tmp_path,
        monkeypatch,
        [calls(tool_call("calculate", "add", action="add", a=1, b=2), metrics=usage(100, 10))],
        grandchild_turns=[answer("Helped", usage(7, 3))],
    )

    with tool_runtime_context(runtime):
        reply = asyncio.create_task(ai_response(turn, paths, config))
        async with asyncio.timeout(5):
            await running.wait()
        reply.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reply

    last = await seen.wait_for_status("cancelled")
    assert last is seen.snapshots[-1]
    assert last.usage == {"input_tokens": 100, "output_tokens": 10, "tool_calls": 1}


@pytest.mark.asyncio
async def test_a_run_the_child_does_not_own_reports_no_usage(seen: _Sink) -> None:
    """Only the child's own run counts as its usage, not another run whose loop runs in the child's context."""
    child = _child()
    _open(seen, delegation_id=child.delegation_id)
    config = inline_delegation_config(agents={"child": AgentConfig(display_name="Child")})
    before_request = lifecycle.child_usage_hook(config)
    used = RunMetrics(tokens=TokenCounts(input_tokens=7, output_tokens=3))

    def state(run_id: str) -> SimpleNamespace:
        return SimpleNamespace(record=RunRecord(run_id=run_id, session_id=child.session_id, metrics=used), messages=[])

    # The hook reads no audit.
    token = lifecycle._CHILD_RUN.set(lifecycle.ChildRunObservation(child, None))  # type: ignore[arg-type]
    try:
        await before_request(state("another-run"))  # type: ignore[arg-type]
        # Longer than the window a change goes out in.
        await asyncio.sleep(2 * activity_module._FLUSH_INTERVAL_SECONDS)
        shown = len(seen.snapshots)
        assert seen.snapshots[-1].usage == {"input_tokens": 0, "output_tokens": 0, "tool_calls": 0}
        await before_request(state(child.run_id))  # type: ignore[arg-type]
    finally:
        lifecycle._CHILD_RUN.reset(token)
    assert (await seen.wait_for(shown + 1)).usage == {"input_tokens": 7, "output_tokens": 3, "tool_calls": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", [True, False], ids=["root_shows_tools", "root_hides_tools"])
@pytest.mark.usefixtures("relaying")
async def test_nested_child_previews_follow_the_root_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shown: bool,
) -> None:
    """A child's own turn hides its calls, so its sub-agent's tool rows carry previews only as the turn in the room does."""
    room = FrameRoom()
    child_turns = [
        calls(tool_call("run_subagent", "nested", agent_name="grandchild", task="Add one and two")),
        answer("Child done"),
    ]
    grandchild_turns = [calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Three")]
    turn, runtime, paths, config = _delegating_turn(
        tmp_path,
        monkeypatch,
        child_turns,
        grandchild_turns=grandchild_turns,
    )
    context, _bot = _in_room(runtime, room, shown=shown)

    with tool_runtime_context(context):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    grandchild = await _run_frames(room, agent_name="grandchild")
    child = await _run_frames(room, agent_name="child")
    assert (grandchild[-1]["meta"]["parent"], grandchild[-1]["meta"]["root"]) == (child[-1]["run"], "leader")
    [delegated] = child[-1]["snapshot"]["tools"]
    [add] = grandchild[-1]["snapshot"]["tools"]
    assert (delegated["tool_name"], add["tool_name"]) == ("run_subagent", "calculate")
    assert ("args_preview" in delegated, "args_preview" in add, "result_preview" in add) == (shown, shown, shown)
    assert ("_preview" in json.dumps(grandchild)) is shown


@pytest.mark.asyncio
@pytest.mark.usefixtures("relaying")
async def test_root_turn_hiding_tools_hides_child_previews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn in the room that hides its tool calls streams its child's tool rows by name only."""
    room = FrameRoom()
    child_turns = [calls(tool_call("calculate", "add", action="add", a=1, b=2)), answer("Three")]
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, child_turns)
    context, _bot = _in_room(runtime, room, shown=False)

    with tool_runtime_context(context):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    frames = await _run_frames(room)
    assert [tool["tool_name"] for tool in frames[-1]["snapshot"]["tools"]] == ["calculate"]
    assert "_preview" not in json.dumps(frames)


@pytest.mark.asyncio
@pytest.mark.usefixtures("relaying")
async def test_frames_follow_a_relogged_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A bot that logs in again while its child runs sends the run's later frames through its new client."""
    first, second = FrameRoom(), FrameRoom()
    sent_before: list[int] = []

    async def log_in_again() -> None:
        async with asyncio.timeout(2):
            await first.arrived.wait()
        sent_before.append(len(first.sent))
        bot.client = second.client

    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, [[Await(log_in_again), *answer("Three")]])
    context, bot = _in_room(runtime, first)

    with tool_runtime_context(context):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    later = await _run_frames(second)
    assert [len(first.sent)] == sent_before
    assert first.sent[0]["meta"]["status"] == "running"
    assert later[-1]["meta"]["result"] == "Three"


@pytest.mark.asyncio
@pytest.mark.usefixtures("relaying")
async def test_no_frames_when_live_frames_are_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An operator who switched live frames off gets no sub-agent frames, though the turn's own config had them on."""
    room = FrameRoom()
    turn, runtime, paths, config = _delegating_turn(tmp_path, monkeypatch, [answer("Three")])
    current = config.model_copy(deep=True)
    current.defaults.streaming.live_frames = False
    context, _bot = _in_room(runtime, room)

    with tool_runtime_context(replace(context, config_provider=lambda: current)):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    assert config.defaults.streaming.live_frames
    assert room.sent == []
    assert subagents_module._PUBLISHERS == {}
    assert not _OPEN


@pytest.mark.asyncio
@pytest.mark.usefixtures("relaying")
async def test_a_silent_scheduled_check_streams_no_sub_agent_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent schedule shows nothing in the room while it runs, so neither its child nor that child's own send frames."""
    room = FrameRoom()
    turn, runtime, paths, config = _delegating_turn(
        tmp_path,
        monkeypatch,
        [calls(tool_call("run_subagent", "nested", agent_name="grandchild", task="Go deeper")), answer("Child done")],
        grandchild_turns=[answer("Grandchild done")],
    )
    context, _bot = _in_room(runtime, room)

    with tool_runtime_context(replace(context, source_kind=SILENT_SCHEDULE_SOURCE_KIND, silent=True)):
        result = await ai_response(turn, paths, config)

    assert result.text.endswith("Done")
    assert room.sent == []
    assert subagents_module._PUBLISHERS == {}
    assert not _OPEN


@pytest.mark.asyncio
async def test_a_cancelled_child_ends_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seen: _Sink) -> None:
    """A child whose stream is cancelled is published as cancelled, with what it wrote before."""

    async def cancel() -> None:
        raise asyncio.CancelledError

    turn, runtime, paths, config = _delegating_turn(
        tmp_path,
        monkeypatch,
        [[TextDelta("Working"), Await(cancel)]],
    )

    with tool_runtime_context(runtime), pytest.raises(asyncio.CancelledError):
        await ai_response(turn, paths, config)

    last = await seen.wait_for_status("cancelled")
    assert last is seen.snapshots[-1]
    assert _text(last) == "Working"
    assert last.ended_at is not None
    assert last.result_preview == "Delegation cancelled."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("child_response", "reason"),
    [
        (
            AsyncMock(side_effect=RuntimeError("child exploded: api_key=example-secret")),
            redact_sensitive_text("child exploded: api_key=example-secret"),
        ),
        (
            AsyncMock(return_value=TurnResult("child answer")),
            "Delegated run ended without a retained terminal outcome.",
        ),
    ],
    ids=["raises", "retains_no_outcome"],
)
async def test_a_direct_child_that_settles_no_outcome_ends_failed_with_why(
    tmp_path: Path,
    child_response: AsyncMock,
    reason: str,
    seen: _Sink,
) -> None:
    """A direct child whose run raises, or ends without its outcome, is published failed with what its caller is told."""
    tools, config, paths = _direct_tools(tmp_path)

    with (
        tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=_identity())),
        patch("mindroom.ai.ai_response", child_response),
    ):
        result = await tools.run_subagent(agent_name="child", task="Do the work")

    assert "example-secret" not in direct_failure_text(result)
    last = await seen.wait_for_status("failed")
    assert last is seen.snapshots[-1]
    assert (last.source, last.agent_name, last.result_preview) == ("delegate", "child", reason)
    assert last.ended_at is not None
    assert not _OPEN


@pytest.mark.asyncio
async def test_a_workflow_participant_reports_source_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A workflow child run on the direct path ends completed with source='workflow'."""
    paths = _runtime_paths(tmp_path)
    config = inline_delegation_config({"leader": AgentConfig(display_name="Leader", tools=["workflow"])})
    entity_ids(config, paths)
    identity = _identity()
    ScriptedAgents({"leader": ScriptedModel([answer("Answer 0.")])}).install(monkeypatch)
    child = replace(
        lifecycle.prepare_child_turn(
            "leader",
            "leader",
            "Critique the draft.",
            owner=identity,
            config=config,
            runtime_paths=paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode="standard",
            previous=None,
            persona=None,
        ),
        workflow_run_id="wf-" + "a" * 32,
        workflow_node_key="critic",
    )
    # Also verify legacy stored workflow persona snapshots still report source='workflow'.
    legacy_child = replace(
        child,
        workflow_run_id=None,
        workflow_node_key=None,
        persona=SubagentPersona(source_kind="workflow", source_name="critic", system_prompt="Critic prompt"),
    )
    assert (
        _SubagentActivity.start(
            legacy_child,
            parent_delegation_id=None,
            root_caller_agent_name="leader",
            now=0.0,
        ).source
        == "workflow"
    )

    with tool_runtime_context(_delegate_runtime_context(config, paths, execution_identity=identity)):
        outcome = await run_direct_child_turn(
            child,
            run_child=run_delegated_child_response,
            owner=identity,
            parent_run_id="root",
            config=config,
            runtime_paths=paths,
            refresh_scheduler=None,
        )

    assert outcome.completed
    last = await seen.wait_for_status("completed")
    assert last is seen.snapshots[-1]
    assert (last.source, last.caller_agent_name, last.root_caller_agent_name, last.agent_name) == (
        "workflow",
        "leader",
        "leader",
        "leader",
    )
    assert last.result_preview == "Answer 0."
    assert not _OPEN


async def _background_delegation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DelegatingLeader, ToolJobRuntime, JobApprovalCards, ToolRuntimeContext]:
    """Return a leader whose subagent calls run as jobs, delegating to `code`, whose `write_report` needs approval."""
    paths = _runtime_paths(tmp_path)
    config = delegating_config(
        child_tools=["reports"],
        rules=[ApprovalRuleConfig(match="write_report", action="require_approval")],
    )
    config.background_tool_jobs.approval_wait_timeout = 30
    identity = _background_identity("p")
    runtime = await tool_job_runtime(tmp_path)
    pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    cards = JobApprovalCards(asyncio.get_running_loop().create_future(), runtime.journal)
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: cards)
    agents = ScriptedAgents({"code": ScriptedModel([calls(tool_call("write_report", "w")), answer("Child done")])})
    agents.install(monkeypatch)
    context = _delegate_runtime_context(config, paths, execution_identity=identity)
    return DelegatingLeader(config, paths, identity, agents), runtime, cards, context


async def _delegate_in_background(
    leader: DelegatingLeader,
    runtime: ToolJobRuntime,
    context: ToolRuntimeContext,
    while_waiting: Callable[[], Awaitable[None]],
) -> RunRecord:
    """Run the leader's one subagent call as a job, with ``while_waiting`` running beside it, then stop the runtime."""
    with _registered_reports():
        try:
            with tool_runtime_context(context):
                beside = asyncio.create_task(while_waiting())
                result = await asyncio.wait_for(
                    leader.reply(
                        calls(tool_call("run_subagent", "first", task="Report", agent_name="code")),
                        answer("Parent done"),
                    ),
                    JOB_TEST_TIMEOUT,
                )
                await beside
        finally:
            await runtime.shutdown()
    return result


@pytest.mark.asyncio
async def test_a_background_childs_approval_wait_reports_awaiting_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A child its job asks approvals for shows as awaiting them, runs again once decided, then completes."""
    leader, runtime, cards, context = await _background_delegation(tmp_path, monkeypatch)

    async def approve() -> None:
        await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
        waiting = await seen.wait_for_status("awaiting_approval")
        assert waiting.items[0].tool_call_id == "w"
        cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    result = await _delegate_in_background(leader, runtime, context, approve)

    assert "Child done" in str(answer_of(result, "first").content)
    last = await seen.wait_for_status("completed")
    statuses = [snapshot.status for snapshot in seen.snapshots]
    assert statuses[0] == "running"
    assert "running" in statuses[statuses.index("awaiting_approval") :]
    assert last is seen.snapshots[-1]
    assert last.result_preview == "Child done"


@pytest.mark.asyncio
async def test_a_background_child_cancelled_while_awaiting_approval_ends_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A job cancelled while its child waits for an approval publishes the child as cancelled, not still waiting."""
    leader, runtime, cards, context = await _background_delegation(tmp_path, monkeypatch)

    async def cancel() -> None:
        await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
        await seen.wait_for_status("awaiting_approval")
        [job] = runtime.retained_jobs()
        await JobTools(leader.paths).job("cancel", job.job_id)
        await wait_for_status(runtime, job.job_id, "cancelled")

    await _delegate_in_background(leader, runtime, context, cancel)

    last = await seen.wait_for_status("cancelled")
    assert last is seen.snapshots[-1]
    assert last.ended_at is not None
    assert not _OPEN


@pytest.mark.asyncio
async def test_a_child_resumed_where_nothing_publishes_it_ends_on_its_open_feed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """A child resumed after its approvals with no sink, as once live frames are off, still ends on its open feed."""
    leader, runtime, cards, context = await _background_delegation(tmp_path, monkeypatch)

    async def approve_once_nothing_publishes() -> None:
        await asyncio.wait_for(cards.posted.wait(), JOB_TEST_TIMEOUT)
        await seen.wait_for_status("awaiting_approval")
        monkeypatch.setattr(lifecycle, "_subagent_sink", lambda *_: None)
        cards.decision.set_result(BackgroundApprovalDecision("approved", None))

    result = await _delegate_in_background(leader, runtime, context, approve_once_nothing_publishes)

    assert "Child done" in str(answer_of(result, "first").content)
    last = await seen.wait_for_status("completed")
    assert last is seen.snapshots[-1]
    assert last.result_preview == "Child done"
    assert not _OPEN


def test_tool_ended_at_and_progress_lifecycle_with_redaction() -> None:
    """Running tools store redacted bounded progress, clear it on completion/settlement, and record `ended_at`."""
    activity = _activity()
    activity.tool_started(ToolStarted(call=_call("c1")), now=10.0)
    activity.tool_started(ToolStarted(call=_call("c2")), now=11.0)
    assert activity.tool_progress("c1", "z" * 1_200 + "\nAuthorization: Bearer super-secret-token") is True
    assert activity.tool_progress("c2", "working on c2") is True
    assert activity.tool_progress("c2", "working on c2") is False
    assert activity.tool_progress("missing", "ignored") is False

    snap = activity.snapshot()
    c1, c2 = snap.items
    assert c1.ended_at is None
    assert c2.ended_at is None
    assert c1.progress is not None
    assert c1.progress.endswith("\nAuthorization: Bearer ***redacted***")
    assert "super-secret-token" not in c1.progress
    assert len(c1.progress) == 1_000
    assert c2.progress == "working on c2"

    activity.tool_completed(ToolCompleted(call=_call("c1", result="ok")), now=15.5)
    assert activity.tool_progress("c1", "late progress ignored") is False
    c1_done, c2_running = activity.snapshot().items
    assert (c1_done.started_at, c1_done.ended_at, c1_done.progress) == (10.0, 15.5, None)
    assert (c2_running.started_at, c2_running.ended_at, c2_running.progress) == (11.0, None, "working on c2")

    activity.set_status("failed", 20.0, result="stopped")
    c1_final, c2_settled = activity.snapshot().items
    assert (c1_final.ended_at, c1_final.progress) == (15.5, None)
    assert (c2_settled.state, c2_settled.started_at, c2_settled.ended_at, c2_settled.progress) == (
        "error",
        11.0,
        20.0,
        None,
    )


@pytest.mark.asyncio
async def test_observe_child_event_forwards_tool_progress_without_auditing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seen: _Sink,
) -> None:
    """`ToolProgress` updates the child's activity feed without writing transient events to the child audit."""
    audit_events: list[object] = []
    orig_record = record_child_event

    async def spy_record(audit: Any, event: Any) -> None:  # noqa: ANN401
        audit_events.append(event)
        await orig_record(audit, event)

    monkeypatch.setattr(lifecycle, "record_child_event", spy_record)

    async def child_with_progress(
        ctx: ResponseTurnContext,
        *_args: object,
        sinks: TurnSinks,
        **_kwargs: object,
    ) -> TurnResult:
        assert sinks.on_attempt_start is not None
        await sinks.on_attempt_start("child-run", ctx.active_model_name)
        call = ReportedCall("call-bash", "bash", {"command": "echo hi"})
        await lifecycle.observe_child_event(ToolStarted(call=call))
        await lifecycle.observe_child_event(ToolProgress("call-bash", "line 1\nline 2"))
        await asyncio.sleep(_FLUSH_INTERVAL_SECONDS + 0.05)
        await lifecycle.observe_child_event(ToolCompleted(call=replace(call, result="hi")))
        done_record = RunRecord(
            run_id="child-run",
            session_id=ctx.session_id,
            status=RunStatus.completed,
            content="done",
            messages=[Message(role="assistant", content="done", meta=MessageMeta(model=ModelProvenance("m", "p")))],
        )
        await lifecycle.observe_child_event(RunFinished(done_record))
        return TurnResult("done")

    tools, config, runtime_paths = _direct_tools(tmp_path)
    context = _delegate_runtime_context(config, runtime_paths, execution_identity=_identity())
    with (
        tool_runtime_context(context),
        patch("mindroom.ai.ai_response", side_effect=child_with_progress),
    ):
        await tools.run_subagent(agent_name="child", task="Run bash")

    last = await seen.wait_for_status("completed")
    progress_seen = [
        item.progress
        for snap in seen.snapshots
        for item in snap.items
        if item.kind == "tool" and item.progress is not None
    ]
    assert "line 1\nline 2" in progress_seen
    assert last.items[0].progress is None
    assert last.items[0].ended_at is not None
    assert not any(isinstance(ev, ToolProgress) for ev in audit_events)


@pytest.mark.asyncio
async def test_caller_tool_call_id_is_capped_on_start_and_resume() -> None:
    """Empty, non-string, and oversized stored `parent_tool_call_id` values are normalized on start and resume."""
    for raw in ("", 3):
        activity = _SubagentActivity.start(
            replace(_child(), parent_tool_call_id=raw),  # type: ignore[arg-type]
            parent_delegation_id=None,
            root_caller_agent_name="lead",
            now=1.0,
        )
        assert activity.snapshot().caller_tool_call_id is None

    seen = _Sink()
    child = replace(_child(), parent_tool_call_id="a" * 500)
    feed = ActivityFeed.open(child, parent_delegation_id=None, root_caller_agent_name="lead", sink=seen)
    first = await seen.wait_for(1)
    assert first.caller_tool_call_id == "a" * 256

    feed.status("paused")
    await seen.wait_for(2)
    ActivityFeed.open(
        replace(child, parent_tool_call_id="b" * 500),
        parent_delegation_id=None,
        root_caller_agent_name="lead",
        sink=seen,
    )
    resumed = await seen.wait_for(3)
    assert resumed.caller_tool_call_id == "b" * 256
    feed.status("completed")
    await seen.wait_for_status("completed")

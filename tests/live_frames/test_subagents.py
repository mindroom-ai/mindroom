"""Sub-agent runs as `io.mindroom.subagents` frames: their documents, the pinned fixture, and the per-room publisher."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import nio
import pytest
import pytest_asyncio

import mindroom.live_frames.subagents as subagents_module
from mindroom.delegation.activity import SubagentSnapshot, _SubagentActivity, _SubagentItem
from mindroom.delegation.state import RESTART_INTERRUPTION_REASON
from mindroom.live_frames.frames import LiveDocs
from mindroom.live_frames.subagents import _run_docs
from mindroom.llm.events import ReportedCall, ToolCompleted, ToolStarted
from mindroom.tool_system.events import ToolTraceEntry, tool_markers_match_trace
from mindroom.tool_system.invocation import MISSING_TOOL_ERROR_TEXT
from tests.subagent_activity_helpers import FRAME_ACCOUNT, FRAME_ROOM_ID, FrameRoom, make_snapshot

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

_FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "subagent-frames-v1.json").read_text(encoding="utf-8"))
# The real spacing between sends; every other test sends faster.
_SEND_INTERVAL = subagents_module._SEND_INTERVAL_SECONDS
_MAX_FRAME_BYTES = 60_000


def _refusal(errcode: str) -> nio.RoomSendEphemeralError:
    return nio.RoomSendEphemeralError(message="refused", status_code=errcode, room_id=FRAME_ROOM_ID)


@pytest_asyncio.fixture(autouse=True)
async def relaying(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """Relay frames, send them 10 ms apart, retry after 10 ms, and end any publisher a test left running."""

    async def relays(_homeserver_url: str) -> bool:
        return True

    monkeypatch.setattr(subagents_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(subagents_module, "_SEND_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(subagents_module, "RETRY_BACKOFF_SECONDS", 0.01)
    yield
    tasks = [publisher._task for publisher in subagents_module._PUBLISHERS.values() if publisher._task is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    # A stopped publisher forgets itself; one still registered would hold its runs forever.
    leaked = dict(subagents_module._PUBLISHERS)
    subagents_module._PUBLISHERS.clear()
    assert leaked == {}


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(2):
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.001)


def _forgotten() -> bool:
    return subagents_module._PUBLISHERS == {}


def _text(text: str) -> _SubagentItem:
    return _SubagentItem(kind="text", text=text)


def _tool(
    entry: ToolTraceEntry,
    state: Literal["running", "done", "error"],
    call_id: str = "call-1",
    started_at: float | None = None,
) -> _SubagentItem:
    return _SubagentItem(kind="tool", tool=entry, tool_call_id=call_id, state=state, started_at=started_at)


def _activity(*, task: str = "Write it all down.") -> _SubagentActivity:
    return _SubagentActivity(
        delegation_id="del-1",
        subagent_id="del-1",
        parent_delegation_id=None,
        caller_agent_name="lead",
        root_caller_agent_name="lead",
        agent_name="researcher",
        model_name="default",
        source="delegate",
        task=task,
        thread_id=None,
        started_at=1000.0,
    )


def _scripted_runs() -> list[SubagentSnapshot]:
    """Two runs as their feeds hand them over.

    The first writes, writes more, calls a tool, waits for an approval, and ends; the second, nested in it, is cancelled
    before it wrote anything.
    """
    listing = ToolTraceEntry(type="tool_call_started", tool_name="run_shell_command", args_preview="command=git tag")
    listed = replace(listing, type="tool_call_completed", result_preview="v1.0\nv2.0")
    running = make_snapshot(
        delegation_id="del-1",
        subagent_id="del-1",
        caller_agent_name="lead",
        root_caller_agent_name="lead",
        agent_name="researcher",
        model_name="opus",
        model={
            "config": "opus",
            "display_name": "Opus 5.5",
            "id": "anthropic/claude-opus-5.5",
            "provider": "openrouter",
        },
        task="Find when version 2 shipped.",
        thread_id="$thread:example.org",
        started_at=1762790000.1,
    )
    checking = (_text("Looking it up. Checking the tags."), _tool(listing, "running", started_at=1762790001.2))
    return [
        replace(running, items=(_text("Looking it up."),)),
        replace(running, items=(_text("Looking it up. Checking the tags."),)),
        replace(running, items=checking),
        replace(running, status="awaiting_approval", items=checking),
        replace(
            running,
            status="completed",
            ended_at=1762790012.5,
            items=(checking[0], _tool(listed, "done", started_at=1762790001.2), _text("Version 2 is tagged.")),
            result_preview="Version 2 shipped as tag v2.0.",
        ),
        make_snapshot(
            delegation_id="del-2",
            subagent_id="del-2",
            parent_delegation_id="del-1",
            caller_agent_name="researcher",
            root_caller_agent_name="lead",
            agent_name="reviewer",
            model_name="fast",
            model={"config": "fast", "display_name": "Haiku 5.5", "id": "claude-haiku-5-5", "provider": "anthropic"},
            task="Check the release notes.",
            thread_id="$thread:example.org",
            status="cancelled",
            started_at=1762790003.4,
            ended_at=1762790004.0,
        ),
    ]


def _docs(data: dict[str, Any]) -> LiveDocs:
    return LiveDocs(
        md=data["md"],
        reasoning=data["reasoning"],
        tools=tuple(data["tools"]),
        status=data["status"],
        activity=data["activity"],
    )


def _frame_tools(frame: dict[str, Any]) -> list[dict[str, Any]]:
    if "snapshot" in frame:
        return frame["snapshot"]["tools"]
    return [entry for _, entry in frame["delta"].get("tools", {}).get("set", [])]


def _with_sids(frames: list[dict[str, Any]], sids: list[str]) -> list[dict[str, Any]]:
    """Return the frames with each stream id replaced, in order of first appearance, by the next of ``sids``."""
    names = dict(zip(dict.fromkeys(frame["sid"] for frame in frames), sids, strict=True))
    return [{**frame, "sid": names[frame["sid"]]} for frame in frames]


@pytest.mark.asyncio
async def test_frames_match_the_pinned_fixture() -> None:
    """Two runs' snapshots go out as exactly the frames MindRoom Chat's parser is tested against."""
    room = FrameRoom()
    cases = _FIXTURE["cases"]
    snapshots = _scripted_runs()
    for count, snapshot in enumerate(snapshots, start=1):
        room.publish(snapshot)
        await _until(lambda count=count: len(room.sent) == count)
    await _until(_forgotten)

    fixture_sids = list(dict.fromkeys(case["frame"]["sid"] for case in cases))
    assert _with_sids(room.sent, fixture_sids) == [case["frame"] for case in cases]
    assert [_run_docs(snapshot, previews=True) for snapshot in snapshots] == [_docs(case["after"]) for case in cases]
    first_of_run = [
        index == 0 or case["frame"]["run"] != cases[index - 1]["frame"]["run"] for index, case in enumerate(cases)
    ]
    expected_before = [None if first else cases[index - 1]["after"] for index, first in enumerate(first_of_run)]
    assert [case["before"] for case in cases] == expected_before


def test_markers_and_tools_line_up() -> None:
    """Each tool call is a reply's marker line in the transcript, numbered by its entry in the tools list."""
    search = ToolTraceEntry(
        type="tool_call_completed",
        tool_name="web_search",
        args_preview="query=a",
        result_preview="1",
    )
    read = ToolTraceEntry(type="tool_call_started", tool_name="read_file", args_preview="path=b")
    snapshot = make_snapshot(
        items=(
            _text("Intro"),
            _tool(search, "done", started_at=1000.0),
            _text("Middle"),
            _tool(read, "running", "call-2", started_at=1001.5),
        ),
    )

    docs = _run_docs(snapshot, previews=True)

    assert docs.md == "Intro\n\n🔧 `web_search` [1]\n\nMiddle\n\n🔧 `read_file` [2] ⏳"
    assert tool_markers_match_trace(docs.md, [search, read])
    assert docs.tools == (
        {
            "type": "tool_call_completed",
            "tool_name": "web_search",
            "args_preview": "query=a",
            "result_preview": "1",
            "started_at": 1000.0,
        },
        {"type": "tool_call_started", "tool_name": "read_file", "args_preview": "path=b", "started_at": 1001.5},
    )
    assert docs.status == "streaming"


def test_text_left_adjacent_by_a_dropped_tool_row_stays_two_paragraphs() -> None:
    """When the tool row cap drops the call between two stretches of text, they do not run together."""
    assert _run_docs(make_snapshot(items=(_text("Before."), _text("After."))), previews=True).md == "Before.\n\nAfter."


def test_a_text_cut_drops_the_oldest_text_and_keeps_every_tool_call() -> None:
    """Cutting text to fit a frame keeps each marker and its tools entry, so they still line up."""
    entry = ToolTraceEntry(type="tool_call_completed", tool_name="read_file")
    snapshot = make_snapshot(items=(_text("abcdef"), _tool(entry, "done"), _text("ghi")))

    docs = _run_docs(snapshot, previews=True, text_cut=8)

    assert docs.md == "🔧 `read_file` [1]\n\ni"
    assert tool_markers_match_trace(docs.md, [entry])


@pytest.mark.parametrize(
    ("status", "docs_status"),
    [
        ("running", "streaming"),
        ("awaiting_approval", "streaming"),
        ("paused", "pending"),
        ("completed", "pending"),
        ("failed", "pending"),
        ("cancelled", "pending"),
        ("denied", "pending"),
    ],
)
def test_docs_stream_only_while_the_run_works(status: str, docs_status: str) -> None:
    """The reply renderer's stream status follows the run: streaming while it runs or waits for approval."""
    assert _run_docs(make_snapshot(status=status), previews=True).status == docs_status


@pytest.mark.asyncio
async def test_no_previews_when_hidden() -> None:
    """When the room's turn hides tool calls, every frame's tool rows carry only their type and tool name."""
    room = FrameRoom()
    first = ToolTraceEntry(type="tool_call_started", tool_name="run_shell_command", args_preview="command=ls")
    done = replace(first, type="tool_call_completed", result_preview="a.txt", truncated=True)
    second = ToolTraceEntry(type="tool_call_started", tool_name="read_file", args_preview="path=a.txt")
    room.publish(make_snapshot(items=(_tool(first, "running"),)), previews=False)
    await _until(lambda: len(room.sent) == 1)
    room.publish(make_snapshot(items=(_tool(done, "done"), _tool(second, "running", "call-2"))), previews=False)
    await _until(lambda: len(room.sent) == 2)

    assert ["snapshot" in frame for frame in room.sent] == [True, False]
    tools = [entry for frame in room.sent for entry in _frame_tools(frame)]
    assert len(tools) == 3
    assert all(set(entry) == {"type", "tool_name", "started_at"} for entry in tools)


@pytest.mark.parametrize("previews", [True, False], ids=["previews", "hidden"])
@pytest.mark.parametrize(
    ("status", "interrupted", "expected_error"),
    [("failed", True, True), ("cancelled", False, True), ("denied", False, True), ("completed", False, None)],
)
def test_terminal_settled_tools_render_without_spinner(
    previews: bool,
    status: Literal["completed", "failed", "cancelled", "denied"],
    interrupted: bool,
    expected_error: bool | None,
) -> None:
    """Ended runs render settled tools without `⏳`, preserving `started_at` and `is_error` with or without previews."""
    activity = _activity()
    activity.tool_started(ToolStarted(call=ReportedCall("c1", "read_file", {"path": "a.txt"})), now=1001.5)
    activity.set_status(status, 1002.0, interrupted_by_restart=interrupted)
    docs = _run_docs(activity.snapshot(), previews=previews)

    assert "⏳" not in docs.md
    (tool,) = docs.tools
    assert (tool["type"], tool["tool_name"], tool["started_at"], tool.get("ended_at"), tool.get("is_error")) == (
        "tool_call_completed",
        "read_file",
        1001.5,
        1002.0,
        expected_error,
    )
    assert ("args_preview" in tool) is previews
    if not previews:
        assert set(tool) == {"type", "tool_name", "started_at", "ended_at", *({"is_error"} if expected_error else ())}


@pytest.mark.parametrize("previews", [True, False], ids=["previews", "hidden"])
def test_errored_tool_completion_keeps_is_error_in_run_docs(previews: bool) -> None:
    """A completed tool call with `is_error=True` keeps `is_error` in `_run_docs` even when previews are hidden."""
    activity = _activity()
    call = ReportedCall("c1", "read_file", {"path": "a.txt"}, result="boom", is_error=True)
    activity.tool_started(ToolStarted(call=call), now=1001.5)
    activity.tool_completed(ToolCompleted(call=call), now=1002.0)
    docs = _run_docs(activity.snapshot(), previews=previews)

    assert "⏳" not in docs.md
    (tool,) = docs.tools
    assert (tool["type"], tool["is_error"], "result_preview" in tool) == ("tool_call_completed", True, previews)


@pytest.mark.asyncio
@pytest.mark.parametrize("previews", [True, False], ids=["previews", "hidden"])
async def test_a_tool_row_says_when_its_call_started(previews: bool) -> None:
    """Each frame's tool row carries `started_at`, in snapshots and deltas, and a call resumed after a pause keeps it."""
    room = FrameRoom()
    activity = _activity()
    sleeping = ReportedCall("call-1", "run_shell_command", {"command": "sleep 9"})
    activity.tool_started(ToolStarted(call=sleeping), now=1000.5)
    room.publish(activity.snapshot(), previews=previews)
    await _until(lambda: len(room.sent) == 1)
    activity.add_text("Still waiting.")
    activity.tool_started(ToolStarted(call=sleeping), now=2000.0)
    activity.tool_started(ToolStarted(call=ReportedCall("call-2", "read_file", {"path": "a.txt"})), now=2000.25)
    room.publish(activity.snapshot(), previews=previews)
    await _until(lambda: len(room.sent) == 2)
    activity.set_status("completed", 2001.0, result="done")
    room.publish(activity.snapshot(), previews=previews)
    await _until(_forgotten)

    assert ["snapshot" in frame for frame in room.sent] == [True, False, True]
    assert room.sent[1]["delta"]["tools"] == {"len": 2, "set": [[1, _frame_tools(room.sent[1])[0]]]}
    assert [[entry["started_at"] for entry in _frame_tools(frame)] for frame in room.sent] == [
        [1000.5],
        [2000.25],
        [1000.5, 2000.25],
    ]


@pytest.mark.asyncio
async def test_an_unchanged_snapshot_sends_nothing_and_a_status_change_sends_a_snapshot() -> None:
    """No frame carries an empty delta: nothing new sends nothing, and a change of meta alone is a snapshot."""
    room = FrameRoom()
    snapshot = make_snapshot(items=(_text("Working"),))
    room.publish(snapshot)
    await _until(lambda: len(room.sent) == 1)
    room.publish(snapshot)
    await asyncio.sleep(0.05)
    assert len(room.sent) == 1
    room.publish(replace(snapshot, status="awaiting_approval"))
    await _until(lambda: len(room.sent) == 2)

    assert (room.sent[1]["seq"], room.sent[1]["meta"]["status"]) == (1, "awaiting_approval")
    assert room.sent[1]["snapshot"] == _run_docs(snapshot, previews=True).to_json()


@pytest.mark.asyncio
async def test_usage_rides_on_the_transcript_s_frames_and_alone_sends_none() -> None:
    """Every frame's meta says what the run has used, but new usage alone sends no frame until the transcript does.

    A tool call changes the count with each row it adds, so usage that made a frame a snapshot would make every
    call's frame one.
    """
    room = FrameRoom()
    used = {"input_tokens": 100, "output_tokens": 10, "tool_calls": 1}
    snapshot = make_snapshot(items=(_text("Working"),), usage=used)
    room.publish(snapshot)
    await _until(lambda: len(room.sent) == 1)
    more = {**used, "input_tokens": 150, "cost_usd": 0.25}
    room.publish(replace(snapshot, usage=more))
    await asyncio.sleep(0.05)
    assert len(room.sent) == 1
    room.publish(replace(snapshot, items=(_text("Working on it"),), usage=more))
    await _until(lambda: len(room.sent) == 2)

    assert room.sent[0]["meta"]["usage"] == used
    assert "delta" in room.sent[1]
    assert room.sent[1]["meta"]["usage"] == more


@pytest.mark.asyncio
async def test_usage_costs_a_snapshot_at_the_cap_a_little_text_not_its_previews() -> None:
    """A snapshot that just fits with its previews keeps them when it also names the run's usage.

    The usage takes the place of that much of the oldest text.
    """
    room = FrameRoom()
    entry = ToolTraceEntry(type="tool_call_started", tool_name="run_shell_command", args_preview="command=git tag")
    used = {"input_tokens": 1_900_000, "output_tokens": 80_000, "tool_calls": 31, "cost_usd": 12.345678}

    def run(run_id: str, text_length: int, **fields: Any) -> SubagentSnapshot:  # noqa: ANN401
        items = (_text("a" * text_length), _tool(entry, "running"))
        return make_snapshot(delegation_id=run_id, subagent_id=run_id, items=items, **fields)

    room.publish(run("d1", 1_000))
    await _until(lambda: len(room.sent) == 1)
    at_the_cap = 1_000 + _MAX_FRAME_BYTES - room.sent_bytes[0]
    room.publish(run("d2", at_the_cap))
    room.publish(run("d3", at_the_cap, usage=used))
    await _until(lambda: len(room.sent) == 3)

    plain, with_usage = sorted(room.sent[1:], key=lambda frame: frame["run"])
    assert room.sent_bytes[1:] == [_MAX_FRAME_BYTES, _MAX_FRAME_BYTES]
    assert _frame_tools(plain)[0]["args_preview"] == "command=git tag"
    assert _frame_tools(with_usage)[0]["args_preview"] == "command=git tag"
    assert with_usage["meta"]["usage"] == used
    cut = len(plain["snapshot"]["md"]) - len(with_usage["snapshot"]["md"])
    assert cut == len(json.dumps({"usage": used}, separators=(",", ":"))) - 1


@pytest.mark.asyncio
async def test_a_snapshot_without_usage_sends_frames_without_it() -> None:
    """A run whose usage is unknown says nothing about it, which a client shows as no stats."""
    room = FrameRoom()
    room.publish(make_snapshot(items=(_text("Working"),)))
    await _until(lambda: len(room.sent) == 1)

    assert "usage" not in room.sent[0]["meta"]


@pytest.mark.asyncio
@pytest.mark.parametrize("leading_tool", [False, True], ids=["text", "tool_first"])
@pytest.mark.parametrize("encrypted", [False, True], ids=["plaintext", "encrypted"])
@pytest.mark.parametrize("previews", [True, False], ids=["previews", "hidden"])
async def test_long_text_stays_under_the_cap(
    monkeypatch: pytest.MonkeyPatch,
    leading_tool: bool,
    encrypted: bool,
    previews: bool,
) -> None:
    """A run writing 50,000 characters sends only appends between cuts, a snapshot after each cut, all under 60,000 bytes.

    Hidden previews stay hidden in every frame, deltas and the snapshots after cuts alike.
    """
    monkeypatch.setattr(subagents_module, "_SEND_INTERVAL_SECONDS", 0)
    room = FrameRoom(encrypted=encrypted)
    activity = _activity()
    if leading_tool:
        activity.tool_started(ToolStarted(call=ReportedCall("call-1", "read_file", {"path": "a.txt"})), now=1000.0)
    texts = []
    for index in range(500):
        activity.add_text(f"{index:03d} Größe 日本語 {'text ' * 20}"[:100])
        snapshot = activity.snapshot()
        texts.append("".join(item.text for item in snapshot.items if item.kind == "text"))
        room.publish(snapshot, previews=previews)
        # The publisher sends without a pause here, so it answers within a few turns of the event loop.
        while len(room.sent) <= index:  # noqa: ASYNC110
            await asyncio.sleep(0)
    room.publish(replace(snapshot, status="completed", ended_at=1001.0), previews=previews)
    await _until(_forgotten)

    cut = [False, *(not later.startswith(earlier) for earlier, later in pairwise(texts))]
    # The 61st delta first exceeds 6,000 characters; after trimming to 5,000, every 11th delta does so again.
    assert [index for index, did_cut in enumerate(cut) if did_cut] == list(range(60, 500, 11))
    assert ["snapshot" in frame for frame in room.sent] == [True, *cut[1:], True]
    assert all(frame["delta"]["md"]["del"] == 0 for frame in room.sent if "delta" in frame)
    assert max(room.sent_bytes) <= _MAX_FRAME_BYTES
    assert room.encrypted == []
    assert ("_preview" in json.dumps(room.sent)) is (previews and leading_tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("character", "encrypted"),
    [("ж", True), ("日", True), ("😀", True), ("ж", False), ("😀", False)],
    ids=["encrypted-cyrillic", "encrypted-cjk", "encrypted-emoji", "plaintext-cyrillic", "plaintext-emoji"],
)
async def test_frames_at_the_caps_fit_the_room(character: str, encrypted: bool) -> None:
    """With the text, tool rows, task, and result at their caps, every frame is at most 60,000 bytes."""
    room = FrameRoom(encrypted=encrypted)
    task = "Task: " + "😀" * 832 + "!!…"
    activity = _activity(task=task)
    for index in range(20):
        call = ReportedCall(f"call-{index}", "f" * 64, {"command": character * 400}, character * 400, is_error=True)
        activity.tool_started(ToolStarted(call=call), now=1762790001.2345678)
        activity.tool_completed(ToolCompleted(call=call), now=1762790002.2345678)
    for index in range(12):
        activity.add_text(character * 500)
        room.publish(activity.snapshot())
        await _until(lambda index=index: len(room.sent) > index)
    activity.set_status("completed", 1001.0, result=character * 1_000)
    model = dict.fromkeys(("config", "id", "display_name", "provider"), "😀" * 200)
    usage = {"input_tokens": 10**18, "output_tokens": 10**18, "tool_calls": 10**18, "cost_usd": 123456789.12345678}
    room.publish(
        replace(activity.snapshot(), model=model, usage=usage, title="😀" * 80, caller_tool_call_id="😀" * 256),
    )
    await _until(_forgotten)

    assert max(room.sent_bytes) <= _MAX_FRAME_BYTES
    # Every frame encrypted went out: none was refused for its size after encrypting.
    assert room.encrypted == []
    assert (room.sent[-1]["meta"]["status"], room.sent[-1]["meta"]["result"]) == ("completed", character * 1_000)
    assert room.sent[-1]["meta"]["task"] == task
    assert len(nio.Api.to_json(task)) == 10_000
    assert len(_frame_tools(room.sent[-1])) == 20
    snapshots = [frame["snapshot"] for frame in room.sent if "snapshot" in frame]
    assert all("args_preview" not in entry for snapshot in snapshots for entry in snapshot["tools"])


@pytest.mark.asyncio
async def test_long_refused_tool_names_leave_room_for_the_task_and_next_delta() -> None:
    """Bound the names in an encrypted snapshot without shortening its task or losing the next text."""
    room = FrameRoom(encrypted=True)
    task = "Task: " + "😀" * 832 + "!!…"
    activity = _activity(task=task)
    name = '@`😀"\\' * 2_000
    for index in range(20):
        call = ReportedCall(f"call-{index}", f"{name}{index}", None, MISSING_TOOL_ERROR_TEXT, is_error=True)
        activity.tool_started(ToolStarted(call=call), now=1000.0)
        activity.tool_completed(ToolCompleted(call=call), now=1000.5)
    try:
        room.publish(activity.snapshot())
        await _until(lambda: len(room.sent) == 1)
        activity.add_text("Hello")
        room.publish(activity.snapshot())
        await _until(lambda: len(room.sent) == 2)
    finally:
        subagents_module.stop_stream(FRAME_ACCOUNT, room.room_id, activity.delegation_id)
        await _until(_forgotten)

    first, second = room.sent
    assert first["meta"]["task"] == task
    assert len(nio.Api.to_json(task)) == 10_000
    # The first 12 characters render as 62 JSON bytes in the marker; the next emoji would add 12.
    displayed_name = name[:12]
    assert [row["tool_name"] for row in _frame_tools(first)] == [displayed_name] * 20
    marker_name = displayed_name.replace("@", "@\u200b").replace("`", r"\`")
    assert first["snapshot"]["md"].split("\n\n")[0] == f"🔧 `{marker_name}` [1]"
    assert second["delta"]["md"]["del"] == 0
    assert second["delta"]["md"]["ins"] == "\n\nHello"
    assert max(room.sent_bytes) <= _MAX_FRAME_BYTES


@pytest.mark.asyncio
async def test_a_huge_model_name_still_fits_the_room() -> None:
    """A model's display name past any sensible length is cut, so the frame of a run without text still fits."""
    room = FrameRoom(encrypted=True)
    snapshot = replace(_activity().snapshot(), model={"config": "default", "display_name": "😀" * 5_000})
    room.publish(snapshot)
    await _until(lambda: len(room.sent) == 1)
    room.publish(replace(snapshot, status="completed", ended_at=1001.0))
    await _until(_forgotten)

    assert max(room.sent_bytes) <= _MAX_FRAME_BYTES
    assert room.encrypted == []
    assert [frame["meta"]["model"]["display_name"] for frame in room.sent] == ["😀" * 200] * 2


@pytest.mark.asyncio
async def test_budget_round_robin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs that always have something new share one account's budget in turn, at least 125 ms apart."""
    monkeypatch.setattr(subagents_module, "_SEND_INTERVAL_SECONDS", _SEND_INTERVAL)
    room = FrameRoom()
    for count in range(6):
        for run in ("a", "b", "c"):
            room.publish(make_snapshot(delegation_id=run, items=(_text("x" * (count + 1)),)))
        await _until(lambda count=count: len(room.sent) > count)

    assert _SEND_INTERVAL == 0.125
    assert [frame["run"] for frame in room.sent] == ["a", "b", "c", "a", "b", "c"]
    assert all(later - earlier >= 0.125 for earlier, later in pairwise(room.sent_at))


@pytest.mark.asyncio
async def test_snapshot_every_10_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A working run's frames are deltas between snapshots 10 s apart."""
    clock = [1000.0]
    monkeypatch.setattr(subagents_module, "monotonic", lambda: clock[0])
    room = FrameRoom()
    for text, now in (("a", 1000.0), ("ab", 1009.9), ("ab", 1010.0), ("abc", 1015.0)):
        clock[0] = now
        sent = len(room.sent)
        room.publish(make_snapshot(items=(_text(text),)))
        await _until(lambda sent=sent: len(room.sent) > sent)
    room.publish(make_snapshot(status="completed", ended_at=1016.0))
    await _until(_forgotten)

    assert ["snapshot" in frame for frame in room.sent] == [True, False, True, False, True]
    assert room.sent[2]["snapshot"]["md"] == "ab"


@pytest.mark.asyncio
async def test_a_working_run_keeps_alive_and_a_paused_one_goes_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    """A quiet running run still sends snapshots, so clients keep it; a paused run sends its snapshot, then nothing."""
    monkeypatch.setattr(subagents_module, "_SNAPSHOT_INTERVAL_SECONDS", 0.05)
    room = FrameRoom()
    snapshot = make_snapshot(items=(_text("Working"),))
    room.publish(snapshot)
    await _until(lambda: len(room.sent) == 3)
    room.publish(replace(snapshot, status="paused"))
    await _until(lambda: len(room.sent) == 4)
    await asyncio.sleep(0.2)
    assert len(room.sent) == 4
    room.publish(snapshot)
    await _until(lambda: len(room.sent) == 5)

    assert all("snapshot" in frame for frame in room.sent[:5])
    assert [frame["meta"]["status"] for frame in room.sent[:5]] == ["running"] * 3 + ["paused", "running"]


@pytest.mark.asyncio
async def test_terminal_frame_is_a_snapshot_and_ends_the_stream() -> None:
    """A run's last frame is a snapshot with its result; the idle publisher is then forgotten, and a new run starts one."""
    room = FrameRoom()
    room.publish(make_snapshot(items=(_text("Working"),)))
    await _until(lambda: len(room.sent) == 1)
    room.publish(make_snapshot(status="failed", ended_at=1002.0, items=(_text("Working"),), result_preview="It broke."))
    await _until(_forgotten)
    room.publish(make_snapshot(delegation_id="d2", items=(_text("Next"),)))
    await _until(lambda: len(room.sent) == 3)

    first, last, next_run = room.sent
    assert "result" not in first["meta"]
    assert (last["snapshot"]["status"], last["meta"]["status"], last["meta"]["ended_at"]) == (
        "pending",
        "failed",
        1002.0,
    )
    assert (last["meta"]["task"], last["meta"]["result"]) == ("Find the answer", "It broke.")
    assert (next_run["run"], next_run["seq"], "snapshot" in next_run) == ("d2", 0, True)


@pytest.mark.asyncio
async def test_a_turn_a_restart_cut_short_says_so_on_its_frames() -> None:
    """A turn a restart's settlement ended is marked; a failure whose text only says the same is not."""
    room = FrameRoom()
    ended = {"status": "failed", "ended_at": 1002.0, "result_preview": RESTART_INTERRUPTION_REASON}
    room.publish(make_snapshot(**ended, interrupted_by_restart=True))
    room.publish(make_snapshot(**ended, delegation_id="d2"))
    await _until(lambda: len(room.sent) == 2)

    assert [frame["meta"].get("interrupted_by_restart") for frame in room.sent] == [True, None]


@pytest.mark.asyncio
async def test_a_titled_run_s_snapshots_carry_its_title() -> None:
    """A run its call named carries the title next to its task; an untitled one carries none, so clients show the task."""
    room = FrameRoom()
    room.publish(make_snapshot(title="Measure cold start"))
    room.publish(make_snapshot(delegation_id="d2"))
    await _until(lambda: len(room.sent) == 2)

    assert [frame["meta"].get("title") for frame in room.sent] == ["Measure cold start", None]


@pytest.mark.asyncio
async def test_retry_resends_a_snapshot() -> None:
    """A frame the homeserver failed to take is followed by a snapshot, so clients never apply a delta to a gap."""
    room = FrameRoom(nio.RoomSendEphemeralResponse(FRAME_ROOM_ID), _refusal("M_UNKNOWN_TOKEN"))
    room.publish(make_snapshot(items=(_text("a"),)))
    await _until(lambda: len(room.sent) == 1)
    latest = make_snapshot(items=(_text("ab"),))
    room.publish(latest)
    await _until(lambda: len(room.sent) == 3)

    assert [frame["seq"] for frame in room.sent] == [0, 1, 2]
    assert "delta" in room.sent[1]
    assert room.sent[2]["snapshot"] == _run_docs(latest, previews=True).to_json()
    assert room.sent[2]["meta"]["task"] == latest.task


@pytest.mark.asyncio
async def test_a_refused_run_stays_quiet_until_it_ends() -> None:
    """A refused frame ends that run's stream while the others go on; the run sends nothing more but its end."""
    ok = nio.RoomSendEphemeralResponse(FRAME_ROOM_ID)
    room = FrameRoom(ok, ok, _refusal("M_FORBIDDEN"))
    room.publish(make_snapshot(delegation_id="a", items=(_text("a"),)))
    room.publish(make_snapshot(delegation_id="b", items=(_text("b"),)))
    await _until(lambda: len(room.sent) == 2)
    room.publish(make_snapshot(delegation_id="a", items=(_text("a2"),)))
    await _until(lambda: len(room.sent) == 3)
    room.publish(make_snapshot(delegation_id="a", items=(_text("a3"),)))
    room.publish(make_snapshot(delegation_id="b", items=(_text("b2"),)))
    await _until(lambda: len(room.sent) == 4)
    await asyncio.sleep(0.05)
    assert len(room.sent) == 4
    room.publish(make_snapshot(delegation_id="a", status="completed", ended_at=1001.0, items=(_text("a4"),)))
    await _until(lambda: len(room.sent) == 5)

    first_a, _, refused, b_delta, end_a = room.sent
    assert (refused["run"], "delta" in refused) == ("a", True)
    assert (b_delta["run"], "delta" in b_delta) == ("b", True)
    assert (end_a["run"], end_a["seq"], end_a["meta"]["status"], end_a["snapshot"]["md"]) == ("a", 0, "completed", "a4")
    assert end_a["sid"] != first_a["sid"]


@pytest.mark.asyncio
async def test_a_run_that_ends_while_its_refused_frame_is_in_flight_still_sends_its_end() -> None:
    """The end that arrives during a frame the room then refuses gets its one attempt, and the publisher is forgotten."""
    room = FrameRoom(nio.RoomSendEphemeralResponse(FRAME_ROOM_ID), _refusal("M_FORBIDDEN"))
    record = room.client.room_send_ephemeral.side_effect
    release = asyncio.Event()

    async def held(*args: object, **kwargs: object) -> nio.RoomSendEphemeralResponse | nio.RoomSendEphemeralError:
        response = await record(*args, **kwargs)
        if len(room.sent) == 2:
            await release.wait()
        return response

    room.client.room_send_ephemeral.side_effect = held
    room.publish(make_snapshot(items=(_text("a"),)))
    await _until(lambda: len(room.sent) == 1)
    room.publish(make_snapshot(items=(_text("ab"),)))
    await _until(lambda: len(room.sent) == 2)
    room.publish(make_snapshot(status="completed", ended_at=1001.0, items=(_text("abc"),), result_preview="Done."))
    release.set()
    await _until(_forgotten)

    assert [frame["meta"]["status"] for frame in room.sent] == ["running", "running", "completed"]
    assert (room.sent[2]["snapshot"]["md"], room.sent[2]["meta"]["result"]) == ("abc", "Done.")


@pytest.mark.asyncio
async def test_a_refused_run_starts_a_new_stream_when_it_resumes() -> None:
    """A resumed attempt of a refused run is a new stream, starting with a snapshot."""
    room = FrameRoom(nio.RoomSendEphemeralResponse(FRAME_ROOM_ID), _refusal("M_FORBIDDEN"))
    room.publish(make_snapshot(items=(_text("a"),)))
    await _until(lambda: len(room.sent) == 1)
    room.publish(make_snapshot(items=(_text("ab"),)))
    await _until(lambda: len(room.sent) == 2)
    room.publish(make_snapshot(items=(_text("ab2"),)))
    room.publish(make_snapshot(status="paused", items=(_text("ab2"),)))
    await asyncio.sleep(0.05)
    assert len(room.sent) == 2
    room.publish(make_snapshot(items=(_text("abc"),)))
    await _until(lambda: len(room.sent) == 3)

    assert (room.sent[2]["seq"], room.sent[2]["snapshot"]["md"]) == (0, "abc")
    assert room.sent[2]["sid"] != room.sent[0]["sid"]


@pytest.mark.asyncio
async def test_unrelayed_homeserver_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a homeserver that relays frames, the publisher drops its runs and is forgotten without sending."""

    async def relays(_homeserver_url: str) -> bool:
        return False

    monkeypatch.setattr(subagents_module, "homeserver_relays_live_frames", relays)
    room = FrameRoom()
    room.publish(make_snapshot(items=(_text("a"),)))
    await _until(_forgotten)

    room.client.room_send_ephemeral.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_homeserver_that_does_not_relay_is_asked_again_only_after_a_minute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a check that failed or said no, updates for the next minute send nothing and ask the homeserver nothing."""
    checks: list[str] = []
    clock = [1000.0]

    async def relays(homeserver_url: str) -> bool:
        checks.append(homeserver_url)
        return False

    monkeypatch.setattr(subagents_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(subagents_module, "monotonic", lambda: clock[0])
    room = FrameRoom()
    for count in range(1, 21):
        room.publish(make_snapshot(items=(_text("x" * count),)))
        await _until(_forgotten)
    assert len(checks) == 1
    clock[0] += 60.0
    room.publish(make_snapshot(items=(_text("later"),)))
    await _until(_forgotten)

    assert len(checks) == 2
    room.client.room_send_ephemeral.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_relay_check_leaves_a_sending_publisher_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """A check that fails for another account's new publisher stops no publisher already sending: its run's end goes out."""
    answers = iter([True, False])

    async def relays(_homeserver_url: str) -> bool:
        return next(answers)

    monkeypatch.setattr(subagents_module, "homeserver_relays_live_frames", relays)
    room, other = FrameRoom(), FrameRoom()
    room.publish(make_snapshot(items=(_text("a"),)))
    await _until(lambda: len(room.sent) == 1)
    other.publish(make_snapshot(delegation_id="d2"), account="@mindroom_other:example.org")
    await _until(lambda: len(subagents_module._PUBLISHERS) == 1)
    room.publish(make_snapshot(status="completed", ended_at=1001.0, items=(_text("a"),), result_preview="Done."))
    await _until(_forgotten)

    assert [frame["meta"]["status"] for frame in room.sent] == ["running", "completed"]
    other.client.room_send_ephemeral.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_client_missing_for_one_retry_is_waited_for() -> None:
    """An account between clients, as while it signs in again, sends its frames once its client is back."""
    room = FrameRoom()
    clients = iter([None])
    room.publish(make_snapshot(items=(_text("a"),)), client=lambda: next(clients, room.client))
    await _until(lambda: len(room.sent) == 1)

    assert "snapshot" in room.sent[0]


@pytest.mark.asyncio
async def test_a_client_missing_for_longer_ends_the_publisher() -> None:
    """An account without a client past one retry, as when its bot stopped, drops its runs and is forgotten."""
    room = FrameRoom()
    room.publish(make_snapshot(items=(_text("a"),)), client=lambda: None)
    await _until(_forgotten)

    room.client.room_send_ephemeral.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_error_in_the_loop_ends_the_publisher_and_a_later_run_starts_anew() -> None:
    """A bug building a frame ends the room's frames without touching the run; the next publish starts afresh."""
    room = FrameRoom()
    room.publish(make_snapshot(items=(_SubagentItem(kind="tool"),)))
    await _until(_forgotten)
    room.publish(make_snapshot(delegation_id="d2", items=(_text("a"),)))
    await _until(lambda: len(room.sent) == 1)

    assert (room.sent[0]["run"], room.sent[0]["seq"]) == ("d2", 0)


@pytest.mark.asyncio
async def test_caller_tool_call_id_rides_in_every_frame_meta_when_present() -> None:
    """`caller_tool_call_id` rides on snapshots and deltas whenever non-empty and is omitted when absent."""
    room = FrameRoom()
    base = make_snapshot(caller_tool_call_id="call-parent-1", items=(_text("Working"),))
    room.publish(base)
    await _until(lambda: len(room.sent) == 1)
    room.publish(replace(base, items=(_text("Working more"),)))
    await _until(lambda: len(room.sent) == 2)
    room.publish(make_snapshot(delegation_id="d2", subagent_id="d2", caller_tool_call_id=None, items=(_text("No id"),)))
    await _until(lambda: len(room.sent) == 3)

    assert ["snapshot" in frame for frame in room.sent] == [True, False, True]
    assert room.sent[0]["meta"]["caller_tool_call_id"] == "call-parent-1"
    assert room.sent[1]["meta"]["caller_tool_call_id"] == "call-parent-1"
    assert "caller_tool_call_id" not in room.sent[2]["meta"]


@pytest.mark.asyncio
@pytest.mark.parametrize("previews", [True, False], ids=["previews", "hidden"])
async def test_subagent_tool_ended_at_and_running_progress_wire_contract(previews: bool) -> None:
    """Running tools carry `progress` only with previews and omit `ended_at`; completion clears `progress` and sets `ended_at`."""
    room = FrameRoom()
    activity = _activity()
    call = ReportedCall("call-1", "bash", {"command": "pytest -q"}, result="1 passed")
    activity.tool_started(ToolStarted(call=call), now=1000.5)
    room.publish(activity.snapshot(), previews=previews)
    await _until(lambda: len(room.sent) == 1)

    activity.tool_progress("call-1", "running test_a")
    room.publish(activity.snapshot(), previews=previews)
    if previews:
        await _until(lambda: len(room.sent) == 2)
    else:
        await asyncio.sleep(0.05)
        assert len(room.sent) == 1

    activity.tool_completed(ToolCompleted(call=call), now=1003.25)
    room.publish(activity.snapshot(), previews=previews)
    expected_after_complete = 3 if previews else 2
    await _until(lambda: len(room.sent) == expected_after_complete)

    first_tool = _frame_tools(room.sent[0])[0]
    assert first_tool["started_at"] == 1000.5
    assert "ended_at" not in first_tool
    assert "progress" not in first_tool

    if previews:
        progress_tool = _frame_tools(room.sent[1])[0]
        assert "delta" in room.sent[1]
        assert progress_tool["progress"] == "running test_a"
        assert "ended_at" not in progress_tool

    done_tool = _frame_tools(room.sent[-1])[0]
    assert done_tool["type"] == "tool_call_completed"
    assert done_tool["started_at"] == 1000.5
    assert done_tool["ended_at"] == 1003.25
    assert "progress" not in done_tool


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True], ids=["plaintext", "encrypted"])
async def test_oversized_running_progress_fits_without_stop(encrypted: bool) -> None:
    """Oversized running progress drops cleanly during frame fitting and never triggers STOP."""
    room = FrameRoom(encrypted=encrypted)
    activity = _activity()
    for index in range(20):
        call = ReportedCall(f"call-{index}", "bash", {"command": f"run-{index}"})
        activity.tool_started(ToolStarted(call=call), now=1000.0 + index)
        activity.tool_progress(f"call-{index}", "😀" * 1_000)
    room.publish(activity.snapshot(), previews=True)
    await _until(lambda: len(room.sent) == 1)
    # Subsequent progress update while progress is fitted out stays silent rather than overflowing.
    activity.tool_progress("call-0", "😁" * 1_000)
    room.publish(activity.snapshot(), previews=True)
    await asyncio.sleep(0.05)
    activity.set_status("completed", 1050.0, result="done")
    room.publish(activity.snapshot(), previews=True)
    await _until(_forgotten)

    assert len(room.sent) == 2
    assert max(room.sent_bytes) <= _MAX_FRAME_BYTES
    assert room.encrypted == []
    first_tools = room.sent[0]["snapshot"]["tools"]
    assert all("progress" not in entry for entry in first_tools)
    # Progress was dropped first while args_preview stayed intact because the frame fits without progress.
    assert all(entry["args_preview"] == f"command=run-{index}" for index, entry in enumerate(first_tools))
    final_tools = room.sent[-1]["snapshot"]["tools"]
    assert all(entry["ended_at"] == 1050.0 for entry in final_tools)


@pytest.mark.asyncio
async def test_a_huge_caller_tool_call_id_still_fits_the_room() -> None:
    """An oversized `caller_tool_call_id` is bounded so a frame without text still fits encrypted rooms."""
    room = FrameRoom(encrypted=True)
    snapshot = replace(_activity().snapshot(), caller_tool_call_id="😀" * 5_000)
    room.publish(snapshot)
    await _until(lambda: len(room.sent) == 1)
    room.publish(replace(snapshot, status="completed", ended_at=1001.0))
    await _until(_forgotten)

    assert max(room.sent_bytes) <= _MAX_FRAME_BYTES
    assert room.encrypted == []
    assert [frame["meta"]["caller_tool_call_id"] for frame in room.sent] == ["😀" * 256] * 2


@pytest.mark.asyncio
async def test_fitting_drops_running_progress_before_cutting_oldest_text() -> None:
    """When a snapshot with running progress and usage overflows, progress drops before any oldest text is cut."""
    room = FrameRoom()
    entry = ToolTraceEntry(type="tool_call_started", tool_name="run_shell_command", args_preview="command=pytest")
    used = {"input_tokens": 100, "output_tokens": 10, "tool_calls": 1}

    def run(run_id: str, text_length: int, *, progress: str, usage: dict[str, int] | None = None) -> SubagentSnapshot:
        tool_item = replace(_tool(entry, "running"), progress=progress)
        return make_snapshot(
            delegation_id=run_id,
            subagent_id=run_id,
            items=(_text("a" * text_length), tool_item),
            usage=usage,
        )

    # Size `at_the_cap` so the frame with running progress fits exactly without usage, then add usage (~55 bytes).
    room.publish(run("d1", 1_000, progress="p" * 200))
    await _until(lambda: len(room.sent) == 1)
    at_the_cap = 1_000 + _MAX_FRAME_BYTES - room.sent_bytes[0]
    room.publish(run("d2", at_the_cap, progress="p" * 200))
    room.publish(run("d3", at_the_cap, progress="p" * 200, usage=used))
    await _until(lambda: len(room.sent) == 3)

    without_usage, with_usage = sorted(room.sent[1:], key=lambda frame: frame["run"])
    assert room.sent_bytes[1] == _MAX_FRAME_BYTES
    assert room.sent_bytes[2] <= _MAX_FRAME_BYTES
    assert _frame_tools(without_usage)[0]["progress"] == "p" * 200
    assert "progress" not in _frame_tools(with_usage)[0]
    assert _frame_tools(with_usage)[0]["args_preview"] == "command=pytest"
    assert with_usage["meta"]["usage"] == used
    # Dropping progress alone made the frame fit, so none of the oldest text was cut.
    assert with_usage["snapshot"]["md"] == without_usage["snapshot"]["md"]

    # When dropping a short progress string is not enough to offset usage, previews still stay by cutting only the remainder.
    room.publish(run("d4", 1_000, progress="ok"))
    await _until(lambda: len(room.sent) == 4)
    small_progress_cap = 1_000 + _MAX_FRAME_BYTES - room.sent_bytes[3]
    room.publish(run("d5", small_progress_cap, progress="ok", usage=used))
    await _until(lambda: len(room.sent) == 5)

    trimmed = room.sent[4]
    assert room.sent_bytes[4] <= _MAX_FRAME_BYTES
    assert "progress" not in _frame_tools(trimmed)[0]
    assert _frame_tools(trimmed)[0]["args_preview"] == "command=pytest"
    assert trimmed["meta"]["usage"] == used
    assert len(trimmed["snapshot"]["md"]) < small_progress_cap

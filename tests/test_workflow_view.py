"""What people see of a workflow run: its card in the thread and its live frames (engine harness level)."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio

from mindroom.config.models import ModelPricing
from mindroom.live_frames import subagents as subagents_module
from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY
from mindroom.matrix.large_messages import fits_one_event
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import PLUGIN_TOOLS_CHANGED
from mindroom.workflow_runs import live_publisher as workflow_frames_module
from mindroom.workflow_runs import view as view_module
from mindroom.workflow_runs.graph import graph_meta, node_label
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.replay import split_key
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.subagent_activity_helpers import make_snapshot
from tests.workflow_helpers import NodeFailed, StackRoom, WorkflowStack, set_run, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_TITLE = "Audit the invented module"
_NOW = {"op": "now"}


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """The harness with a room, and one started run that has a job and a title."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        stack.show()
        await stack.start(title=_TITLE, job_id="job-1")
        yield stack
        await stack.engine.close()


def _room(stack: WorkflowStack) -> StackRoom:
    assert stack.room is not None
    return stack.room


def _cards(stack: WorkflowStack) -> list[dict[str, Any]]:
    """Return the card of the stack's run as each post or edit of it said it, in order."""
    return _room(stack).carried(WORKFLOW_RUN_CONTENT_KEY)


async def _shown(stack: WorkflowStack) -> dict[str, Any]:
    """Build the view of the stack's run now, and return its card as the room last got it."""
    await stack.views.show(stack.run_id)
    return _cards(stack)[-1]


def _complete_node(
    stack: WorkflowStack,
    key: str,
    kind: str,
    request: dict[str, object],
    **fields: object,
) -> WorkflowNode:
    """Persist a completed call without running its agent or shell."""
    lane, idx = split_key(key)
    values: dict[str, Any] = {"label": node_label(kind, request), **fields}
    saved = stack.store.put_node(
        WorkflowNode(
            run_id=stack.run_id,
            key=key,
            lane=lane,
            idx=idx,
            kind=kind,
            request=request,
            digest="placeholder",
            state=WorkflowNodeState.COMPLETED,
            attempt=1,
            **values,
        ),
        stack.store.get_run(stack.run_id).epoch,
    )
    assert saved is not None
    return saved


def _frames(stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Turn live frames on, and return the list that gets what each view queues: account, room, run, meta, graph."""
    queued: list[tuple[Any, ...]] = []
    monkeypatch.setattr(view_module, "publish_run", lambda *args, **_options: queued.append(args))
    stack.views.live_frames = lambda: True
    return queued


@pytest.mark.asyncio
async def test_card_has_exactly_the_pinned_content_and_a_text_for_other_clients(stack: WorkflowStack) -> None:
    """The card is one notice of the run's agent in the run's thread, with the run's numbers and a plain text."""
    _complete_node(stack, "@0", "agent", {"prompt": "Inspect samples."})
    card = await _shown(stack)
    event_id, event_type, content = _room(stack).events[0]

    assert card == {
        "run": stack.run_id,
        "agent": "watcher",
        "job_id": "job-1",
        "requester": "@alice:example.test",
        "title": _TITLE,
        "status": "running",
        "counts": {
            "queued": 0,
            "running": 0,
            "waiting": 0,
            "completed": 1,
            "failed": 0,
            "indeterminate": 0,
            "cached": 0,
        },
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "tool_calls": 0,
            # Decimal strings: a homeserver signs the card, and what it signs holds no float.
            "cost_usd": "0",
            "attempt_cost_usd": "0",
            "projected_cost_usd": "0",
            "cost_unknown": False,
        },
        "phases": [],
        "attempt": 1,
        "started_at": card["started_at"],
        "ended_at": None,
        "error": None,
        "large": False,
    }
    assert isinstance(card["started_at"], int)
    assert (event_type, content["msgtype"]) == ("m.room.message", "m.notice")
    assert content["body"] == (
        f'Workflow "{_TITLE}" running: 1 done, 0 running, 0 waiting. Stop it with !cancel_job job-1.'
    )
    assert content["m.relates_to"]["event_id"] == "$thread:example.test"
    assert stack.store.get_run(stack.run_id).card_event_id == event_id

    # The terminal notice still names the original owner if a different account serves it.
    stack.engine.served_by = lambda _run: "alternate-watcher"
    await stack.finish_attempt("done")
    final = await _shown(stack)
    edit = _room(stack).events[-1][2]
    assert WORKFLOW_RUN_CONTENT_KEY not in edit
    assert edit["m.new_content"][WORKFLOW_RUN_CONTENT_KEY] == final
    assert final["agent"] == "watcher"
    assert final["graph"]["nodes"] == [
        {
            "id": "n1",
            "kind": "agent",
            "label": "Inspect samples.",
            "status": "completed",
            "order": [0, 0],
            "turns": 1,
            "usage": {"input_tokens": 0, "output_tokens": 0, "tool_calls": 0, "cost_usd": 0},
        },
    ]


@pytest.mark.asyncio
async def test_plain_text_card_includes_the_redacted_description(stack: WorkflowStack) -> None:
    """A standard Matrix client can read the safe run description without interpreting custom content."""
    set_run(stack.store, stack.run_id, description="  Check \n https://sample:fictionalPass123@fixture.test  ")

    await _shown(stack)

    assert _room(stack).events[0][2]["body"].endswith("\nCheck https://***@fixture.test")


@pytest.mark.asyncio
async def test_sleep_does_not_show_as_a_human_wait_on_the_card_or_graph(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat gets an active run and a non-actionable timer until there is a real question to answer."""
    queued = _frames(stack, monkeypatch)
    await stack.submit("@0", "sleep", {"seconds": 3600})

    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.WAITING
    card = await _shown(stack)
    assert card["status"] == "running"
    assert (card["counts"]["running"], card["counts"]["waiting"]) == (1, 0)
    *_, meta, graph = queued[-1]
    assert meta["status"] == "running"
    assert [(row["status"], row["waiting_on"]) for row in graph.nodes] == [("running", "timer")]

    await stack.submit("@1", "ask", {"question": "Ready?"})
    card = await _shown(stack)
    assert card["status"] == "waiting"
    assert (card["counts"]["running"], card["counts"]["waiting"]) == (1, 1)


@pytest.mark.asyncio
async def test_live_test_captures_the_card_as_each_post_and_edit_said_it(
    stack: WorkflowStack,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the fault directory of a live test set, the card's content is kept each time the room took it."""
    faults = tmp_path / "faults"
    faults.mkdir()
    monkeypatch.setenv("MINDROOM_WORKFLOW_FAULT_DIR", str(faults))
    await _shown(stack)
    await stack.finish_attempt("done")
    last = await _shown(stack)

    kept = [json.loads(line) for line in (faults / "workflow_cards.jsonl").read_text().splitlines()]
    assert [card["status"] for card in kept] == ["running", "completed"]
    assert kept[-1] == last


@pytest.mark.asyncio
async def test_card_is_posted_once_across_a_restart(stack: WorkflowStack) -> None:
    """A primary that stopped after it sent the card and before it saved the event sends under the same transaction."""
    await _shown(stack)
    set_run(stack.store, stack.run_id, card_event_id=None)
    stack = await stack.restart()
    await stack.recover()
    await _shown(stack)

    posts = [content for _, _, content in _room(stack).events if "m.new_content" not in content]
    assert len(posts) == 1
    assert stack.store.get_run(stack.run_id).card_event_id == _room(stack).events[0][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [True, False])
async def test_view_hides_progress_before_recovery(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    restart: bool,
) -> None:
    """An orderly restart or a plugin reload ends the script before the workflow pass retires it."""
    script_run_id = stack.attempt.run_id
    async with stack.http() as client:
        assert (await client.post("status", json={"text": "Checking samples"})).status_code == 200
    assert (await _shown(stack))["status_text"] == "Checking samples"

    if restart:
        await stack.restart()
    else:
        await stack.scripts.end(script_run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
        stack._open_views()
    queued = _frames(stack, monkeypatch)
    assert stack.script_store.get_run(script_run_id).state is ScriptRunState.INTERRUPTED
    run = stack.store.get_run(stack.run_id)
    assert (run.state, run.attempt, run.status_text) == (WorkflowRunState.RUNNING, 1, "Checking samples")

    card = await _shown(stack)
    assert card["attempt"] == queued[-1][3]["attempt"] == 1
    assert "status_text" not in card
    assert "status_text" not in queued[-1][3]


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["revoked", "pending"])
async def test_run_without_its_owners_access_is_shown_nothing(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    access: str,
) -> None:
    """A card and a frame are acts of the run: while its owner's access is gone or unknown, none is sent."""
    queued = _frames(stack, monkeypatch)
    stack.access = access  # type: ignore[assignment]

    await stack.views.show(stack.run_id)

    assert (_cards(stack), queued) == ([], [])
    stack.access = None
    assert (await _shown(stack))["status"] == "running"
    assert len(queued) == 1


@pytest.mark.asyncio
async def test_frames_of_a_run_go_out_through_its_accounts_client_whatever_becomes_of_the_run(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One publisher sends every frame of an account in a room, and keeps the first client lookup it was given.

    So a run hands it the lookup an ordinary sub-agent does, by the account alone: a run whose own agent stopped
    must not end the frames of that account's other runs there.
    """
    lookups: list[Any] = []
    monkeypatch.setattr(view_module, "publish_run", lambda *_args, **options: lookups.append(options["client"]))
    stack.views.live_frames = lambda: True
    await stack.views.show(stack.run_id)
    [lookup] = lookups
    client = lookup()

    stack.engine.served_by = lambda _run: None

    assert client is _room(stack).client
    assert lookup() is client


@pytest.mark.asyncio
async def test_revoked_access_stops_an_open_frame_stream_without_stopping_other_streams(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once access is revoked the run's stream closes and sends no keepalive or final snapshot; other streams go on."""

    async def relays(_homeserver_url: str) -> bool:
        return True

    monkeypatch.setattr(subagents_module, "homeserver_relays_live_frames", relays)
    monkeypatch.setattr(subagents_module, "_SEND_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(subagents_module, "RETRY_BACKOFF_SECONDS", 0.01)
    monkeypatch.setattr(workflow_frames_module, "_SNAPSHOT_INTERVAL_SECONDS", 0.05)
    stack.views.live_frames = lambda: True
    room = _room(stack)
    account = stack.context.agent_name
    try:
        subagents_module.publish(
            account,
            room.room_id,
            make_snapshot(),
            previews=True,
            client=lambda: room.client,
            homeserver_url=stack.views.homeserver_url,
        )
        await stack.views.show(stack.run_id)
        await stack.until(
            lambda: "io.mindroom.workflow" in room.sent_types and "io.mindroom.subagents" in room.sent_types,
        )
        wf_before = room.sent_types.count("io.mindroom.workflow")
        sub_before = room.sent_types.count("io.mindroom.subagents")

        # Revoke access without calling show() first: keepalive must close the stream and send nothing.
        stack.access = "revoked"
        await asyncio.sleep(0.15)
        assert room.sent_types.count("io.mindroom.workflow") == wf_before

        # Calling show() while revoked, including after the run ends, sends nothing more.
        await stack.finish_attempt("done")
        await stack.views.show(stack.run_id)
        await asyncio.sleep(0.05)
        assert room.sent_types.count("io.mindroom.workflow") == wf_before

        # The unrelated ordinary subagent stream on the same publisher still sends frames.
        subagents_module.publish(
            account,
            room.room_id,
            make_snapshot(status="completed"),
            previews=True,
            client=lambda: room.client,
            homeserver_url=stack.views.homeserver_url,
        )
        await stack.until(lambda: room.sent_types.count("io.mindroom.subagents") > sub_before)
        await stack.until(lambda: subagents_module._PUBLISHERS == {})
    finally:
        tasks = [pub._task for pub in subagents_module._PUBLISHERS.values() if pub._task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        subagents_module._PUBLISHERS.clear()


@pytest.mark.asyncio
async def test_fresh_run_reads_as_starting_but_gets_no_card(stack: WorkflowStack) -> None:
    """A run with no attempt reads as starting and has no card yet."""
    fresh = stack.reserve(title="Not started yet")
    status = json.loads(await stack.call("workflow_read", action="get", run_id=fresh.run_id))
    listed = json.loads(await stack.call("workflow_read", action="list"))["runs"]
    meta = graph_meta(fresh, (), {**status["usage"], "projected_cost_usd": 0}, large=False)
    await stack.views.show(fresh.run_id)

    assert (fresh.state, fresh.attempt, status["counts"]) == (WorkflowRunState.STARTING, 0, {})
    assert next(row["status"] for row in listed if row["run_id"] == fresh.run_id) == "starting"
    assert status["status"] == meta["status"] == "starting"
    assert _cards(stack) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("with_agent", [False, True], ids=["waiting-ask", "running-job-wins"])
async def test_live_calls_determine_display_status_between_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_agent: bool,
) -> None:
    """A replay leaves the run starting, but live calls still determine what readers see."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        stack.show()
        frames = _frames(stack, monkeypatch)
        await stack.open_jobs()
        gate = asyncio.Event()
        try:
            await stack.start(title=_TITLE)
            ask = await stack.submit("@0", "ask", {"question": "Continue?"})
            assert ask.state == "waiting"
            if with_agent:
                stack.script_agents(monkeypatch)
                stack.child_script([Await(gate.wait), *answer("survived replay")])
                await stack.submit("@1", "agent", {"prompt": "Check the draft."})

            # A plugin reload interrupts the script process, not the work it already handed off.
            await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=PLUGIN_TOOLS_CHANGED)
            await stack.engine.settle(stack.store.get_run(stack.run_id), replay=True)
            run, nodes = stack.status(stack.run_id)
            assert (run.state, run.attempt, nodes[0].state) == (WorkflowRunState.STARTING, 1, WorkflowNodeState.WAITING)
            if with_agent:
                assert nodes[1].state is WorkflowNodeState.RUNNING
                handle = nodes[1].handle
                assert handle is not None
                assert handle.kind == "job"
                assert stack.node_job("@1").status == "running"

            status = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id))
            [listed] = json.loads(await stack.call("workflow_read", action="list"))["runs"]
            card = await _shown(stack)
            expected = "running" if with_agent else "waiting"
            assert status["status"] == listed["status"] == frames[-1][3]["status"] == card["status"] == expected
            assert stack.store.get_run(stack.run_id).state is WorkflowRunState.STARTING
            assert (await stack.engine.launch(stack.run_id, stack.context)).attempt == 2
        finally:
            gate.set()
            await stack.close()


@pytest.mark.asyncio
async def test_card_is_edited_on_status_phase_and_waiting_changes_and_else_every_ten_minutes(
    stack: WorkflowStack,
) -> None:
    """The card follows the run's status, its phases and whether it waits at once, and its numbers every ten minutes."""
    await _shown(stack)
    assert len(_cards(stack)) == 1

    # A call that completed changes only numbers: no edit before ten minutes passed.
    await stack.result("@0", "value", _NOW)
    await _shown(stack)
    assert len(_cards(stack)) == 1
    stack.now += 601
    assert (await _shown(stack))["counts"]["completed"] == 1
    assert len(_cards(stack)) == 2

    # A new phase is shown at once.
    await stack.result("@1", "value", _NOW, {"phase": "Audit"})
    assert (await _shown(stack))["phases"] == ["Audit"]
    assert len(_cards(stack)) == 3

    # And so is the run's status.
    await stack.finish_attempt("done")
    last = await _shown(stack)
    assert (last["status"], len(_cards(stack))) == ("completed", 4)
    assert last["ended_at"] >= last["started_at"]
    assert _room(stack).events[-1][2]["m.new_content"]["body"] == f'Workflow "{_TITLE}" completed: 2 done.'
    # Nothing changed since: no further edit.
    stack.now += 601
    await _shown(stack)
    assert len(_cards(stack)) == 4


@pytest.mark.asyncio
async def test_progress_changes_live_frames_without_editing_the_card(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A status update is redacted in both views and gets hidden when the run ends."""
    queued = _frames(stack, monkeypatch)
    text = " Check samples.\ncurl -u alice:fictionalSecret99 https://fixture.test   " + "x" * 510
    set_run(stack.store, stack.run_id, description=text)
    async with stack.http() as client:
        assert (await client.post("status", json={"text": text})).status_code == 200
        card = await _shown(stack)
        for field, limit in (("description", 300), ("status_text", 200)):
            assert card[field] == queued[-1][3][field]
            assert card[field].startswith("Check samples. curl -u alice:***redacted*** https://fixture.test x")
            assert len(card[field]) == limit
        body = _room(stack).events[-1][2]["body"]
        assert body.endswith(f"\n{card['description']}")
        assert "fictionalSecret99" not in json.dumps((card, queued[-1][3], body))

        await stack.views.start()
        assert (await client.post("status", json={"text": "Progress changed"})).status_code == 200
        await stack.until(lambda: queued[-1][3].get("status_text") == "Progress changed")
        assert (await client.post("status", json={"text": " \n "})).status_code == 200
        await stack.until(lambda: "status_text" not in queued[-1][3])
        assert len(_cards(stack)) == 1
        assert (await client.post("status", json={"text": "Wrapping up"})).status_code == 200

    await stack.finish_attempt("done")
    await stack.until(lambda: len(_cards(stack)) == 2)
    final = _cards(stack)[-1]
    assert stack.store.get_run(stack.run_id).status_text == "Wrapping up"
    assert final["description"] == card["description"]
    assert "status_text" not in final
    assert "status_text" not in queued[-1][3]
    await stack.views.close()


@pytest.mark.asyncio
async def test_card_of_a_run_that_works_for_72_hours_is_edited_fewer_than_450_times(stack: WorkflowStack) -> None:
    """A run whose numbers change all the time and whose status does not edits its card six times an hour at most."""
    await stack.result("@0", "value", _NOW)
    await stack.views.show(stack.run_id)
    built = stack.views._build(stack.run_id)
    assert built is not None
    run, nodes, used, graph, _show_status = built
    meta = graph_meta(run, nodes, used, large=False)
    client = _room(stack).client
    for step in range(1, 72 * 12):
        stack.now += 300
        if step % 2 == 0:
            meta = {**meta, "counts": {**meta["counts"], "completed": step // 2 + 1}}
        await stack.views._card(run, meta, graph, client)

    assert 400 < len(_cards(stack)) < 450


@pytest.mark.asyncio
async def test_resumed_fanout_counts_calls_and_reports_handled_failures(stack: WorkflowStack) -> None:
    """A resumed fan-out counts calls, not groups, and completes with a report even when calls fail."""
    foreach = {"members": ["/0:a"]}
    parallel = {"members": ["/0:a/0:p0", "/0:a/0:p1", "/0:a/0:p2"]}
    await stack.submit("@0", "group", {"op": "foreach"}, foreach)
    await stack.submit("/0:a@0", "group", {"op": "parallel"}, parallel)
    await stack.result("/0:a/0:p0@0", "value", _NOW)
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id, job_id="job-2")
    await stack.submit("@0", "group", {"op": "foreach"}, foreach)
    await stack.submit("/0:a@0", "group", {"op": "parallel"}, parallel)
    assert (await stack.submit("/0:a/0:p0@0", "value", _NOW)).cached
    with pytest.raises(NodeFailed, match="The counter failed") as tool_error:
        await stack.result("/0:a/0:p1@0", "tool", tool_args("counter", "fail"))
    assert tool_error.value.kind == "indeterminate"
    script_error = await stack.submit("/0:a/0:p2@0", "error", {"type": "ValueError", "message": "missing input"})
    assert script_error.state == "failed"
    await stack.result("@1", "value", _NOW)
    await _shown(stack)
    assert _room(stack).events[-1][2]["body"] == (
        f'Workflow "{_TITLE}" running: 2 done, 0 running, 0 waiting, 2 failed. Stop it with !cancel_job job-2.'
    )

    await stack.finish_attempt("the report")
    card = await _shown(stack)
    status = json.loads(await stack.call("workflow_read", action="get", run_id=stack.run_id, nodes="all"))
    assert (status["status"], status["attempt"]) == (card["status"], card["attempt"]) == ("completed", 2)
    assert {group["kind"] for group in card["graph"]["groups"]} == {"foreach", "parallel"}
    assert [node["kind"] for node in status["nodes"]] == ["value", "tool", "error", "value"]
    assert [node["id"] for node in status["failed"]] == ["n4", "n5"]
    counts = card["counts"]
    for state in ("queued", "running", "waiting", "completed", "failed", "indeterminate"):
        assert status["counts"].get(state, 0) == counts[state]
    assert (counts["completed"], counts["failed"], counts["indeterminate"], counts["cached"]) == (2, 1, 1, 1)
    assert _room(stack).events[-1][2]["m.new_content"]["body"] == f'Workflow "{_TITLE}" completed: 2 done, 2 failed.'
    delivery = await stack.engine.delivery(stack.store.get_run(stack.run_id))
    assert delivery == (
        '2 calls failed, handled by script (n4, n5); workflow_read(action="get", run_id=..., nodes="failed") shows them.'
        "\n\nthe report"
    )


@pytest.mark.asyncio
async def test_failed_run_card_carries_the_last_line_of_its_error(stack: WorkflowStack) -> None:
    """A failed run's card says why in one line: the last of its traceback, which names the error."""
    traceback = 'Traceback (most recent call last):\n  File "main.py", line 3, in main\nValueError: no topics\n'
    await stack.finish_attempt(error=traceback)
    card = await _shown(stack)

    assert (card["status"], card["error"]) == ("failed", "ValueError: no topics")


@pytest.mark.asyncio
async def test_final_card_edit_is_receivable_in_an_encrypted_room(tmp_path: Path) -> None:
    """The last edit of a large run's card carries the graph, and the whole edit event fits one event once encrypted."""
    with workflow_stack(tmp_path, require_approval=()) as stack:
        stack.show(encrypted=True)
        await stack.start(title="検査 " * 30, job_id="job-1")
        for index in range(300):
            await stack.submit(f"@{index}", "value", _NOW, {"phase": f"相 {index % 7}", "label": "検査 " * 16})
        await stack.views.show(stack.run_id)
        await stack.finish_attempt("done")
        await stack.views.show(stack.run_id)
        room = _room(stack)
        edit = room.events[-1][2]
        card = edit["m.new_content"][WORKFLOW_RUN_CONTENT_KEY]

        assert card["status"] == "completed"
        assert card["counts"]["completed"] == 300
        assert 0 < len(card["graph"]["nodes"]) < 300
        assert len(card["graph"]["nodes"]) + card["graph"]["omitted"]["completed"] == 300
        assert card["graph"]["phases"] == card["phases"]
        assert WORKFLOW_RUN_CONTENT_KEY not in edit
        assert fits_one_event(room.client, room.room_id, edit, room_encrypted=True)
        assert room.encrypted_size(edit) < 65_536
        await stack.engine.close()


_COMPETITION_MODELS = [f"Model {letter}" for letter in "ABCDEF"]


@pytest.mark.asyncio
async def test_encrypted_terminal_edit_keeps_all_35_calls_in_declared_fanout_order(tmp_path: Path) -> None:
    """A realistic nested workload fits in one replacement; scheduling cannot reorder the declared branches."""
    with workflow_stack(tmp_path, require_approval=()) as stack:
        stack.show(encrypted=True)
        await stack.start(title="Benchmark sample collections", job_id="job-1")
        await _shown(stack)
        expected: dict[str, tuple[str, str, list[int], str | None]] = {}
        grouped: dict[str, tuple[str, list[int], tuple[str, ...]]] = {}

        def group(
            key: str,
            kind: str,
            label: str,
            suffixes: list[str],
            branch: int = 0,
            *,
            inferred: bool = False,
        ) -> tuple[str, ...]:
            lane, idx = split_key(key)
            members = tuple(f"{lane}/{idx}:{suffix}" for suffix in suffixes)
            saved = _complete_node(
                stack,
                key,
                "group",
                {"op": kind},
                label=kind if inferred else label,
                members=members,
            )
            grouped[f"n{saved.seq}"] = (label, [branch, idx], members)
            return members

        def call(
            key: str,
            label: str,
            branch: int,
            *,
            phase: str,
            name: str | None = None,
            is_shell: bool = False,
            sandbox: bool = False,
        ) -> None:
            if is_shell:
                request = tool_args("shell", "run_shell_command", args=[f"/usr/bin/{label}", "sample.py", "literal"])
                links = {"sandbox": "true", "worker_wait_ms": "1500"} if sandbox else {}
            else:
                request = {"prompt": label}
                links = {"agent": "reader", "model": "fixture-instruct", "delegation_id": "del-" + "a" * 32}
            output = (
                "Collected the reproducible measurements for the placeholder sample collection. "
                "All four baseline rows match; the final draft explains why each sample retained its expected score."
            )
            kind = "tool" if is_shell else "agent"
            explicit_label = f"Sample {branch + 1} · shell" if sandbox else None
            saved = _complete_node(
                stack,
                key,
                kind,
                request,
                phase=phase,
                links=links,
                name=name,
                label=explicit_label or node_label(kind, request, name),
                result={"output": output} if is_shell else output,
                started_at="2026-11-22T10:00:00+00:00",
                ended_at="2026-11-22T10:05:00+00:00",
            )
            expected[f"n{saved.seq}"] = (
                kind,
                explicit_label or (f"Shell · {label}" if is_shell else name or label),
                [branch, saved.idx],
                output,
            )

        batches = group("@0", "foreach", "Candidate batches", ["b3", "a2", "e7", "d4", "c5", "f1"])
        for batch, (lane, model) in reversed(list(enumerate(zip(batches, _COMPETITION_MODELS, strict=True)))):
            variants = group(f"{lane}@0", "parallel", model, ["p0", "p1", "p2"], batch, inferred=True)
            for variant, (child, task) in enumerate(zip(variants, ("code", "logic", "poem"), strict=True)):
                call(f"{child}@0", f"Draft a {task} candidate", variant, phase="Draft", name=f"{model} {task}")
        for i in range(6):
            saved = _complete_node(stack, f"@{i + 1}", "value", {"op": "random"}, phase="Draft", result=i / 6)
            expected[f"n{saved.seq}"] = ("value", "random", [0, i + 1], None)
        call("@7", "python3", 0, phase="Ground truth", is_shell=True)
        shells, judges = group("@8", "parallel", "Evaluate candidates", ["p0", "p1"])
        # Judges obtain lower DB sequence IDs than shells, and foreach member lanes are not lexically sorted.
        for i, lane in enumerate(group(f"{judges}@0", "foreach", "Judges", ["c3", "a1", "b2"], 1)):
            call(f"{lane}@0", f"Judge sample {i + 1}", i, phase="Score")
        for i, lane in reversed(list(enumerate(group(f"{shells}@0", "foreach", "Benchmarks", list("fedcba"))))):
            call(f"{lane}@0", "python3", i, phase="Score", is_shell=True, sandbox=True)
        call("@9", "Summarize the candidate comparisons", 0, phase="Report")

        assert (built := stack.views._build(stack.run_id)) is not None
        assert {f"n{node.seq}": node.members for node in built[1] if node.kind == "group"} == {
            node_id: members for node_id, (_, _, members) in grouped.items()
        }
        await stack.finish_attempt("done")
        graph = (await _shown(stack))["graph"]
        room = _room(stack)
        _, _, edit = room.events[-1]
        assert graph["omitted"]["completed"] == 0
        assert len(graph["nodes"]) == len(expected) == 35
        assert {
            row["id"]: (row["kind"], row["label"], row["order"], row.get("preview")) for row in graph["nodes"]
        } == expected
        assert {row["id"]: (row.get("label"), row["order"], row["branches"]) for row in graph["groups"]} == {
            node_id: (label, order, len(members)) for node_id, (label, order, members) in grouped.items()
        }
        sandboxed = [row for row in graph["nodes"] if row.get("sandbox")]
        assert (len(sandboxed), {row["worker_wait_ms"] for row in sandboxed}) == (6, {1500})
        assert (len(room.events), WORKFLOW_RUN_CONTENT_KEY in edit) == (2, False)
        assert fits_one_event(room.client, room.room_id, edit, room_encrypted=True)
        assert room.encrypted_size(edit) < 65_536
        await stack.engine.close()


@pytest.mark.asyncio
async def test_large_run_is_marked_once_and_its_card_says_so(stack: WorkflowStack) -> None:
    """A run with more than 25 agent calls is marked large once: one log line, and the card is edited at once."""
    await _shown(stack)
    for index in range(26):
        node = await stack.submit(f"@{index}", "agent", {"prompt": f"Look into part {index}."})
        assert node.state in ("failed", "queued", "running")
    card = await _shown(stack)
    await _shown(stack)

    assert card["large"] is True
    assert stack.store.get_run(stack.run_id).large is True
    assert stack.store.log(stack.run_id) == ["Large run: 26 agents, about $0.00 projected."]
    assert len(_cards(stack)) == 2


@pytest.mark.asyncio
async def test_running_node_names_the_sub_agent_run_that_shows_what_it_uses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What an agent that still runs used is in no ledger yet: its row names the run whose own frames say it."""
    options = {"extra_tools": ("workflow",), "require_approval": (), "pricing": ModelPricing(input=1, output=2)}
    with workflow_stack(tmp_path, **options) as stack:
        stack.show()
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start(title=_TITLE, job_id="job-1")
        queued = _frames(stack, monkeypatch)
        wrote, gate = asyncio.Event(), asyncio.Event()

        async def held() -> None:
            wrote.set()
            await gate.wait()

        # Held in its second request: the feed has what the first one used by then.
        first = calls(tool_call("append", "c1", line="a"), metrics=usage(100_000, 0))
        stack.child_script(first, [Await(held), *answer("done")])
        await stack.submit("@0", "agent", {"prompt": "Append a line."})
        await asyncio.wait_for(wrote.wait(), 5)
        await stack.views.show(stack.run_id)
        (row,) = queued[-1][4].nodes
        meta = queued[-1][3]

        assert (row["status"], row["agent"]) == ("running", "watcher")
        assert row["usage"] == {"input_tokens": 0, "output_tokens": 0, "tool_calls": 0, "cost_usd": 0}
        assert row["run"] == stack.store.get_node(stack.run_id, "@0").links["delegation_id"]
        assert meta["counts"]["running"] == 1
        gate.set()
        await stack.until(lambda: stack.store.get_node(stack.run_id, "@0").state is WorkflowNodeState.COMPLETED)
        await stack.close()


def _floats(value: object) -> list[float]:
    parts = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [value] if isinstance(value, float) else [found for part in parts for found in _floats(part)]


@pytest.mark.asyncio
async def test_card_holds_no_float_so_that_a_homeserver_can_sign_it(stack: WorkflowStack) -> None:
    """A room event is signed as canonical JSON, which has no float: the card says each cost as a decimal string."""
    await stack.result("@0", "value", _NOW)
    priced = {"input_tokens": 3, "output_tokens": 4, "tool_calls": 0, "cost_usd": 0.1234567}
    stack.store.add_usage(stack.run_id, "@0", 1, 1, 1, priced)
    await _shown(stack)
    await stack.finish_attempt("done")
    card = await _shown(stack)

    assert (card["usage"]["cost_usd"], card["usage"]["input_tokens"]) == ("0.123457", 3)
    assert card["graph"]["nodes"][0]["usage"] == {**priced, "cost_usd": "0.123457"}
    assert [_floats(content) for _, _, content in _room(stack).events] == [[], []]


@pytest.mark.asyncio
async def test_final_card_edit_that_fails_is_sent_again_until_it_lands(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing writes to an ended run again, so the views send the card of its end until the room took it, once."""
    monkeypatch.setattr(view_module, "_REFRESH_SECONDS", 0.02)
    monkeypatch.setattr(view_module, "_SETTLE_SECONDS", 0.005)
    await stack.views.start()
    await stack.result("@0", "value", _NOW)
    await stack.until(lambda: len(_cards(stack)) == 1)
    room, sends = _room(stack), _room(stack).client.room_send
    room.refuse_sends = True
    await stack.finish_attempt("done")
    tried = sends.await_count
    await stack.until(lambda: sends.await_count >= tried + 2)
    assert stack.store.get_run(stack.run_id).card_epoch is None

    room.refuse_sends = False
    await stack.until(lambda: _cards(stack)[-1]["status"] == "completed")
    await stack.until(lambda: stack.store.get_run(stack.run_id).card_epoch == stack.store.get_run(stack.run_id).epoch)
    sent = sends.await_count
    await asyncio.sleep(0.2)
    await stack.views.close()

    assert ("graph" in _cards(stack)[-1], len(_cards(stack)), sends.await_count) == (True, 2, sent)
    assert (stack.views._due, stack.views._unsent, stack.views._cards) == ({}, {}, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("posted", [True, False], ids=["card posted", "never shown"])
async def test_run_that_ended_while_nobody_showed_it_gets_the_card_of_its_end_at_the_next_start(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    posted: bool,
) -> None:
    """A primary that stopped before it sent the end leaves a run whose card does not say it: the next one sends it."""
    monkeypatch.setattr(view_module, "_SETTLE_SECONDS", 0.005)
    await stack.result("@0", "value", _NOW)
    if posted:
        await _shown(stack)
    await stack.finish_attempt("done")
    assert stack.store.unshown_runs() == [stack.run_id]

    await stack.views.start()
    await stack.until(lambda: stack.store.get_run(stack.run_id).card_epoch == stack.store.get_run(stack.run_id).epoch)
    await stack.views.close()

    assert (_cards(stack)[-1]["status"], "graph" in _cards(stack)[-1]) == ("completed", True)
    assert stack.store.unshown_runs() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "completed"])
async def test_resumed_run_that_ends_with_the_same_status_sends_its_final_card_again(
    stack: WorkflowStack,
    status: str,
) -> None:
    """Ending a resumed attempt with the same status as before still sends that attempt's final card."""
    if status == "failed":
        await stack.finish_attempt(error="ValueError: first")
    else:
        await stack.finish_attempt("first")
    first = await _shown(stack)
    assert (first["status"], first["attempt"], "graph" in first) == (status, 1, True)
    assert stack.store.unshown_runs() == []

    await stack.resume(stack.run_id)
    running = await _shown(stack)
    assert (running["status"], running["attempt"]) == ("running", 2)

    if status == "failed":
        await stack.finish_attempt(error="ValueError: second")
    else:
        await stack.finish_attempt("second")
    assert stack.store.unshown_runs() == [stack.run_id]

    second = await _shown(stack)
    assert (second["status"], second["attempt"], "graph" in second) == (status, 2, True)
    assert stack.store.unshown_runs() == []


@pytest.mark.asyncio
async def test_card_whose_post_was_never_confirmed_is_edited_to_say_the_end(stack: WorkflowStack) -> None:
    """A post sent again returns the event of the first send, whatever that says: the end of a run is an edit."""
    await _shown(stack)
    # The primary stopped after the room took the card and before it saved the card's event.
    set_run(stack.store, stack.run_id, card_event_id=None)
    await stack.finish_attempt("done")

    assert (await _shown(stack))["status"] == "completed"

    posts = [event_id for event_id, _, content in _room(stack).events if "m.new_content" not in content]
    assert posts == [stack.store.get_run(stack.run_id).card_event_id]


@pytest.mark.asyncio
async def test_views_follow_the_writes_of_a_run_by_themselves(stack: WorkflowStack) -> None:
    """Once started, the views show each run that is written: no caller asks for a view."""
    await stack.views.start()
    await stack.result("@0", "value", _NOW)
    await stack.until(lambda: len(_cards(stack)) == 1)
    await stack.finish_attempt("done")
    await stack.until(lambda: _cards(stack)[-1]["status"] == "completed")
    await stack.views.close()

    assert "graph" in _cards(stack)[-1]
    assert stack.store.on_change is None


@pytest.mark.asyncio
async def test_run_inside_a_run_gets_no_card_and_shows_as_a_group(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nested run is shown in the run around it, as a group that counts its calls."""
    await stack.submit("@0", "tool", tool_args("counter", "text", size=1))
    await stack.until(lambda: stack.store.get_node(stack.run_id, "@0").state is WorkflowNodeState.COMPLETED)
    outer = stack.run_id
    inner = stack.reserve(parent_run_id=outer, parent_node_key="@0", title="Inner")
    stack.run_id = outer
    await stack.engine.nest(inner)
    await stack.engine.launch(inner.run_id, stack.context)
    stack.run_id = inner.run_id
    assert (await stack.submit("@0", "sleep", {"seconds": 3600})).state == "waiting"
    stack.run_id = outer
    published = _frames(stack, monkeypatch)
    await stack.views.show(inner.run_id)
    await stack.views.show(outer)

    assert [card["run"] for card in _cards(stack)] == [outer]
    assert [args[2] for args in published] == [outer]
    (group,) = published[0][4].groups
    assert (group["kind"], group["parent"]) == ("workflow", "n1")
    assert (group["total"], group["done"], group["failed"]) == (1, 0, 0)


@pytest.mark.asyncio
async def test_unsendable_final_card_backoff_never_overflows(stack: WorkflowStack) -> None:
    """Long-running retries of an unsendable final card stay capped instead of overflowing float conversion."""
    await stack.finish_attempt("done")
    stack.access = "revoked"
    stack.views._unsent[stack.run_id] = 1025

    await stack.views.show(stack.run_id)

    assert stack.views._unsent[stack.run_id] == 1026
    assert stack.views._due[stack.run_id] > 0


@pytest.mark.asyncio
async def test_view_build_scopes_log_and_node_usage_on_rerun_and_includes_previews(stack: WorkflowStack) -> None:
    """Rerunning a node scopes logs and per-node usage to the current execution while totals keep multi-attempt spend."""
    assert await stack.result("@0", "tool", tool_args("counter", "text", size=4)) == "xxxx"
    node1 = stack.store.get_node(stack.run_id, "@0")
    assert node1 is not None
    stack.store.add_usage(stack.run_id, "@0", node1.generation, 1, 1, {"input_tokens": 10, "cost_usd": 0.50})
    stack.store.append_log(stack.run_id, stack.store.get_run(stack.run_id).epoch, "attempt 1 log")
    await stack.finish_attempt("done-1")

    built1 = stack.views._build(stack.run_id)
    assert built1 is not None
    assert built1[3].log == ["attempt 1 log"]
    assert built1[3].nodes[0]["preview"] == "xxxx"
    assert built1[3].nodes[0]["usage"]["cost_usd"] == pytest.approx(0.50)

    await stack.resume(stack.run_id, rerun=[f"n{node1.seq}"])
    assert await stack.result("@0", "tool", tool_args("counter", "text", size=2)) == "xx"
    node2 = stack.store.get_node(stack.run_id, "@0")
    assert node2 is not None
    assert node2.generation == 2
    stack.store.add_usage(stack.run_id, "@0", node2.generation, 1, 2, {"input_tokens": 5, "cost_usd": 0.25})
    stack.store.append_log(stack.run_id, stack.store.get_run(stack.run_id).epoch, "attempt 2 log")

    built2 = stack.views._build(stack.run_id)
    assert built2 is not None
    _run, _nodes, usage_totals, graph, _show_status = built2
    assert graph.log == ["attempt 2 log"]
    assert graph.nodes[0]["preview"] == "xx"
    assert graph.nodes[0]["usage"]["cost_usd"] == pytest.approx(0.25)
    assert graph.nodes[0]["usage"]["input_tokens"] == 5
    assert usage_totals["cost_usd"] == pytest.approx(0.75)
    assert usage_totals["attempt_cost_usd"] == pytest.approx(0.25)

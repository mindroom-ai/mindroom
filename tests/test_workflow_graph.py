"""The graph of a workflow run as frames show it: rows, fitting and deltas (pure level)."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom.live_frames.transport import frame_fits
from mindroom.workflow_runs.graph import (
    MESSAGE_LINES,
    REPLACE,
    fit_snapshot,
    graph_delta,
    graph_meta,
    graph_rows,
    node_label,
    projected_cost_usd,
)
from mindroom.workflow_runs.models import (
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRun,
    WorkflowRunState,
    display_run_status,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

_ROOM = "!room:example.test"
_CLIENT: Any = SimpleNamespace(rooms={_ROOM: SimpleNamespace(encrypted=True)})
_RUN = WorkflowRun(
    run_id="wf-" + "a" * 32,
    agent_name="watcher",
    owner_user_id="@alice:example.test",
    room_id=_ROOM,
    thread_root_event_id="$thread:example.test",
    execution_identity={},
    persona=None,
    title="Audit the invented module",
    source="",
    source_digest="",
    args=None,
    max_concurrent=16,
    max_cost_usd=None,
    resource_profile=None,
    runtime_seconds_left=None,
    origin_job_id=None,
    state=WorkflowRunState.RUNNING,
    attempt=1,
    created_at="2026-11-22T10:00:00+00:00",
)
_USAGE = {
    "input_tokens": 10,
    "output_tokens": 5,
    "tool_calls": 2,
    "cost_usd": 1.5,
    "attempt_cost_usd": 0.5,
    "projected_cost_usd": 3.0,
    "cost_unknown": False,
}
_STARTED = "2026-11-22T10:00:{:02d}+00:00"


def _node(seq: int, key: str | None = None, **fields: Any) -> WorkflowNode:  # noqa: ANN401
    key = f"@{seq}" if key is None else key
    lane, _, index = key.rpartition("@")
    values: dict[str, Any] = {
        "run_id": _RUN.run_id,
        "key": key,
        "seq": seq,
        "kind": "agent",
        "lane": lane,
        "idx": int(index) if index.isdecimal() else 0,
        "digest": "d",
        "request": {},
        "attempt": 1,
        "label": f"call {seq}",
        "cached": False,
        "started_at": _STARTED.format(seq % 60),
    }
    return WorkflowNode(**(values | fields))


def _nodes(*, label: str = "call", **states: int) -> list[WorkflowNode]:
    """Return agent calls in the root lane, as many in each state as *states* says."""
    made: list[WorkflowNode] = []
    for state, count in states.items():
        for _ in range(count):
            made.append(_node(len(made) + 1, state=WorkflowNodeState(state), label=label))
    return made


def _group(seq: int, key: str, op: str = "foreach", **fields: Any) -> WorkflowNode:  # noqa: ANN401
    fields.setdefault("label", op)
    return _node(seq, key, kind="group", request={"op": op}, state=WorkflowNodeState.COMPLETED, **fields)


def _fits(meta: dict[str, object]) -> Any:  # noqa: ANN401
    """Return the transport's own check of a frame with *meta*, as it goes out to an encrypted room."""

    def fits(snapshot: dict[str, object]) -> bool:
        frame = {"v": 1, "run": _RUN.run_id, "sid": "s" * 32, "seq": 0, "meta": meta, "snapshot": snapshot}
        return frame_fits(_CLIENT, _ROOM, frame, event_type="io.mindroom.workflow")

    return fits


def _fitted(
    nodes: Iterable[WorkflowNode],
    edges: Iterable[tuple[str, str, int]] = (),
    log: Iterable[str] = (),
    messages: Iterable[dict[str, Any]] = (),
    previews: dict[str, str] | None = None,
) -> Any:  # noqa: ANN401
    nodes = list(nodes)
    meta = graph_meta(_RUN, nodes, _USAGE, large=False)
    snapshot = fit_snapshot(
        graph_rows(nodes, {}, edges, list(log), messages=list(messages), previews=previews),
        fits=_fits(meta),
    )
    assert _fits(meta)(snapshot)
    return meta, snapshot


def test_label_is_name_or_first_prompt_line_redacted_and_cut() -> None:
    """A call is labelled by its name, else by the first line of its prompt, with no credential and at most 80 characters."""
    assert node_label("agent", {"prompt": "Research tides.\nCite sources."}, None) == "Research tides."
    assert node_label("agent", {"prompt": "Research tides."}, "tides") == "tides"
    assert node_label("ask", {"question": "Deploy?\nPlease answer."}, None) == "Deploy?"
    assert node_label("tool", {"toolkit": "files", "function": "read"}, None) == "files.read"
    assert node_label("group", {"op": "foreach"}, None) == "foreach"
    assert node_label("error", {"type": "KeyError", "message": "'x'"}, None) == "KeyError"
    assert len(node_label("agent", {"prompt": "x" * 500}, None)) == 80
    secret = node_label("agent", {"prompt": "Use api_key=sk-inventedinventedinvented1234 now"}, None)
    assert "sk-invented" not in secret


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["/usr/bin/python3", "-c", "placeholder literal"], "Shell · python3"),
        (
            "# Invented fixture\nset -eu\nexport MODE=fixture\npath=$(mktemp -d)\n"
            "cd /tmp && mkdir -p samples\n"
            "echo 'cGxhY2Vob2xkZXI=' | base64 -d > input.txt\ncat input.txt\n"
            "timeout 3s env MODE=sample /usr/bin/python3 score.py # output",
            "Shell · python3",
        ),
        ("echo ';' placeholder-literal && /usr/bin/python3 sample.py", "Shell · python3"),
        ("echo 'not; a; command' && cat /tmp/sample", "Shell"),
        ("cd 'unterminated\nplaceholder", "Shell"),
        ("cat <<'END'\nplaceholder\nEND\npython3 run.py", "Shell"),
        ("echo $(placeholder-command)", "Shell"),
        ("echo ok >| sample-literal.txt", "Shell"),
        ("2>/dev/null python3 score.py", "Shell"),
        (r"echo $'Don\'t share; sample-literal #1'", "Shell"),
        ("NOTE=${NOTE:-review sample-literal tomorrow}\ntrue", "Shell"),
        (["env", "-C/tmp/sample-literal", "python3"], "Shell"),
        ('tmp=$(mktemp -d); cd "$tmp" && timeout 3s python3 score.py', "Shell · python3"),
        ('tmp="$(mktemp -d)" && timeout 3s python3 score.py', "Shell · python3"),
        ('"placeholder-literal"', "Shell"),
        (["bash", "-lc", "echo placeholder"], "Shell · bash"),
        (["MODE=sample", "placeholder-literal"], "Shell"),
        ("timeout 3s MODE=sample placeholder-literal", "Shell"),
        ("echo sample ||| placeholder-literal", "Shell"),
        (["/bin/" + "x" * 120, "placeholder"], "Shell · " + "x" * 57 + "... [truncated]"),
        (["python3", 123], "Shell"),
        (None, "Shell"),
    ],
)
def test_shell_label_shows_only_a_safe_executable(command: object, expected: str) -> None:
    """Real SDK shell args show the command only, never its preparation, inputs, or output paths."""
    args = {"toolkit": "shell", "function": "run_shell_command", "arguments": {"args": command}}
    assert node_label("tool", args) == expected
    assert node_label("tool", args, "Score samples") == "Score samples"


@pytest.mark.parametrize(
    ("kind", "args", "expected"),
    [
        ("agent", {"prompt": "Research tides.\nCite sources."}, "Research tides."),
        (
            "tool",
            {"toolkit": "shell", "function": "run_shell_command", "arguments": {"args": ["python3", "sample.py"]}},
            "Shell · python3",
        ),
    ],
    ids=["agent", "shell"],
)
def test_whitespace_name_uses_fallback_label(kind: str, args: dict[str, object], expected: str) -> None:
    """A blank name must not hide the prompt or safe shell summary."""
    assert node_label(kind, args, " \t\n") == expected


def test_row_shows_a_name_as_it_shows_a_label() -> None:
    """A row's name is what a person reads, as its label is: without a credential and in 80 characters at most."""
    named = [_node(1, name="reader api_key=sk-inventedinventedinvented1234"), _node(2, name="x" * 500), _node(3)]
    secret, long, plain = graph_rows(named, {}, [], []).nodes

    assert ("sk-invented" in secret["name"], len(long["name"]), "name" in plain) == (False, 80, False)


def test_meta_has_exactly_the_pinned_fields_and_true_counts() -> None:
    """The meta of a frame names the run, where it stands, and counts every call, a cancelled one as failed."""
    nodes = [
        *_nodes(queued=3, running=2, waiting=1, completed=4, failed=1, cancelled=1, indeterminate=2),
        _node(90, state=WorkflowNodeState.COMPLETED, cached=True),
        _group(91, "@91"),
        _node(92, state=WorkflowNodeState.FAILED, stale=True),
    ]
    meta = graph_meta(_RUN, nodes, _USAGE | {"extra": 1}, large=True)

    assert meta == {
        "agent": "watcher",
        "thread_id": "$thread:example.test",
        "title": "Audit the invented module",
        "status": "running",
        "attempt": 1,
        "started_at": 1795341600,
        "ended_at": None,
        "max_concurrent": 16,
        "max_cost_usd": None,
        "large": True,
        "counts": {
            "queued": 3,
            "running": 2,
            "waiting": 1,
            "completed": 5,
            "failed": 2,
            "indeterminate": 2,
            "cached": 1,
        },
        "usage": _USAGE,
    }


def test_rows_have_exactly_the_pinned_fields() -> None:
    """A call's row and a group's row carry the fields the frame contract names, and nothing else."""
    group = _group(1, "@0", phase="Audit", members=("/0:a",))
    call = _node(
        2,
        "/0:a@0",
        name="agent-2",
        phase="Audit",
        state=WorkflowNodeState.FAILED,
        error={"kind": "failed", "message": "boom " * 100},
        ended_at=_STARTED.format(9),
        links={"agent": "watcher", "model": "default", "delegation_id": "del", "subagent_id": "sub", "job_id": "job"},
    )
    used = {"input_tokens": 7, "output_tokens": 3, "tool_calls": 1, "cost_usd": 0.12, "cost_unknown": False}
    graph = graph_rows([group, call], {call.key: used}, [("n2", "n2", 3)], ["a line"])

    assert graph.phases == ["Audit"]
    assert graph.groups == [
        {"id": "n1", "kind": "foreach", "phase": 0, "order": [0, 0], "total": 1, "done": 0, "failed": 1, "branches": 1},
    ]
    row = graph.nodes[0]
    assert len(row["error"]) == 200
    assert row["error"].startswith("boom boom")
    assert graph.nodes == [
        {
            "id": "n2",
            "kind": "agent",
            "label": "call 2",
            "name": "agent-2",
            "phase": 0,
            "group": "n1",
            "status": "failed",
            "order": [0, 0],
            "agent": "watcher",
            "model": "default",
            "run": "del",
            "job": "job",
            "turns": 1,
            "started_at": 1795341602,
            "ended_at": 1795341609,
            "error": row["error"],
            "usage": {"input_tokens": 7, "output_tokens": 3, "tool_calls": 1, "cost_usd": 0.12},
        },
    ]
    assert graph.edges == [{"from": "n2", "to": "n2", "kind": "message", "count": 3}]
    assert graph.log == ["a line"]


@pytest.mark.parametrize(
    ("op", "label", "expected"),
    [
        ("parallel", "", "Model A"),
        ("parallel", " group ", "Model A"),
        ("parallel", "parallel", "Model A"),
        ("parallel", "Independent candidates", "Independent candidates"),
        ("workflow", "workflow", None),
    ],
)
def test_group_label_uses_only_current_direct_call_names(op: str, label: str, expected: str | None) -> None:
    """Only unnamed fan-outs may derive a label, without consulting stale or nested calls or groups."""
    nodes = [
        _group(1, "@0", op, label=label),
        _node(2, "/0:p0@0", name="Model A code"),
        _node(3, "/0:p1@0", name="Model A logic"),
        _node(4, "/0:p2@0", name="Model A poem"),
        _group(5, "/0:p0@1"),
        _node(6, "/0:p0/1:a@0"),
        _node(7, "/0:p2@1", stale=True),
    ]
    assert graph_rows(nodes, {}, [], []).groups[0].get("label") == expected


@pytest.mark.parametrize("names", [("Model A code",), (None, None), ("Model A code", "Model A logic", " ")])
def test_group_label_requires_multiple_explicit_child_names(names: tuple[str | None, ...]) -> None:
    """Neither call labels nor prompts can stand in for a missing name."""
    nodes = [_group(1, "@0", "parallel")]
    nodes.extend(
        _node(i + 2, f"/0:p{i}@0", name=name, label=f"Task {i}", request={"prompt": f"Prompt {i}"})
        for i, name in enumerate(names)
    )
    assert "label" not in graph_rows(nodes, {}, [], []).groups[0]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("Model A\u2014code", "Model A \u2013 logic", "Model A"),
        ("Model A-code", "Model A: logic", "Model A"),
        ("Model A/code", "Model A · logic", "Model A"),
        ("Model A | code", "  Model A logic  ", "Model A"),
        ("Model: A/B (v2.1) / code", "Model: A/B (v2.1) | logic", "Model: A/B (v2.1)"),
        ("Model Alpha code", "Model Alpine logic", "Model"),
        ("Alpha code", "Alpine logic", None),
        ("Unit:East", "Unit:West", None),
        ("Model A", "Model A code", "Model"),
        ("Model A code", "Model A code", "Model A"),
        ("ModelA", "ModelA", None),
    ],
)
def test_group_label_is_longest_prefix_at_a_proper_boundary(first: str, second: str, expected: str | None) -> None:
    """The prefix ends at a delimiter in both names and leaves each with a suffix."""
    nodes = [_group(1, "@0"), _node(2, "/0:a@0", name=first), _node(3, "/0:b@0", name=second)]
    assert graph_rows(nodes, {}, [], []).groups[0].get("label") == expected


def test_inferred_group_label_is_redacted_and_capped() -> None:
    """An inferred label has the same text limits as an explicitly labelled group."""
    prefix = 'api_key="sk-inventedinventedinvented1234" ' + "x" * 100
    nodes = [_group(1, "@0"), _node(2, "/0:a@0", name=f"{prefix} code"), _node(3, "/0:b@0", name=f"{prefix} logic")]
    label = graph_rows(nodes, {}, [], []).groups[0].get("label", "")
    assert "sk-invented" not in label
    assert len(label) == 80


def test_inferred_group_label_redacts_full_names_before_splitting() -> None:
    """Splitting a URL at a hyphen can lose the @ that identifies its password to the redactor."""
    nodes = [
        _group(1, "@0"),
        _node(2, "/0:a@0", name="https://sample:fictionalPass123-east@fixture.test code"),
        _node(3, "/0:b@0", name="https://sample:fictionalPass123-west@fixture.test logic"),
    ]
    assert graph_rows(nodes, {}, [], []).groups[0].get("label") == "https://***@fixture.test"


def test_sibling_order_survives_an_append_to_another_branch() -> None:
    """Order comes from the declared lanes, not from the number or submission order of sibling rows."""
    group = _group(1, "@0", "parallel", label="parallel", members=("/0:p1", "/0:p0"))
    other = _node(2, "/0:p0@4", started_at=None)
    first = _group(3, "/0:p1@2", label="api_key=sk-inventedinventedinvented1234 " + "x" * 100, members=("/0:p1/2:p9",))
    body = _node(4, "/0:p1/2:p9@1")
    fallback = _node(5, "/0:p2@0")
    removed = _node(6, "/0:p1/2:former@1")
    came = _node(7, "/0:p1@1")
    _, before = _fitted([group, other, first, body, fallback, removed])
    _, after = _fitted([group, other, first, body, fallback, removed, came])

    assert [row["order"] for row in before["groups"]] == [[0, 0], [0, 2]]
    outer, inner = before["groups"]
    assert "label" not in outer
    assert "sk-invented" not in inner["label"]
    assert len(inner["label"]) <= 80
    assert [row.get("order") for row in before["nodes"]] == [[1, 4], [0, 1], [2, 0], None]
    assert graph_delta(before, after) == {"groups": [after["groups"][0]], "nodes": [after["nodes"][-1]]}
    assert after["nodes"][-1]["order"] == [0, 1]


@pytest.mark.parametrize(("op", "unknown_lane"), [("foreach", "/0:item"), ("parallel", "/0:pbad")])
def test_sibling_order_without_stored_members(op: str, unknown_lane: str) -> None:
    """Without declared members, a child has order only if its lane encodes a numeric branch."""
    graph = graph_rows(
        [
            _group(1, "@0", op),
            _group(2, f"{unknown_lane}@0"),
            _node(3, f"{unknown_lane}@1"),
            _group(4, "/0:p2@3"),
            _node(5, "/0:p0@4"),
        ],
        {},
        [],
        [],
    )

    root, unknown_group, numbered_group = graph.groups
    unknown_node, numbered_node = graph.nodes
    assert root["order"] == [0, 0]
    assert "order" not in unknown_group
    assert "order" not in unknown_node
    assert numbered_group["order"] == [2, 3]
    assert numbered_node["order"] == [0, 4]


@pytest.mark.parametrize(
    ("members", "expected"),
    [(("/0:p1", "/0:p0"), [0, 0]), (None, [1, 0])],
    ids=["declared", "fallback"],
)
def test_nested_workflow_group_uses_caller_lane_for_order(members: tuple[str, ...] | None, expected: list[int]) -> None:
    """A nested run orders by its caller's branch but displays under the exact caller node."""
    caller = _node(2, "/0:p1@2")
    nodes = [
        _group(1, "@0", "parallel", members=members),
        caller,
        _group(3, f"{caller.key}/wf-{'b' * 32}", "workflow", lane=caller.key),
    ]
    nested = graph_rows(nodes, {}, [], []).groups[1]
    assert nested["parent"] == "n2"
    assert nested.get("order") == expected


def test_compact_rows_keep_only_meaningful_metadata() -> None:
    """Compact rows keep explicit session turn counts, usage, cache and sandbox waits."""
    shell, short, invalid, session, agent = graph_rows(
        [
            _node(1, kind="tool", cached=True, links={"sandbox": "true", "worker_wait_ms": "1000"}),
            _node(2, kind="tool", links={"sandbox": "false", "worker_wait_ms": "999"}),
            _node(3, kind="tool", links={"worker_wait_ms": "1.5"}),
            _node(4, kind="session", started_at=None),
            _node(5, links={"turn": "-1"}),
        ],
        {"@3": {"tool_calls": 1}},
        [],
        [],
    ).nodes

    assert (shell["cached"], shell["sandbox"], shell["worker_wait_ms"]) == (True, True, 1000)
    assert not {"usage", "turns", "cached", "sandbox", "worker_wait_ms", "phase", "group"} & short.keys()
    assert "worker_wait_ms" not in invalid
    assert invalid["usage"]["tool_calls"] == 1
    assert session["turns"] == 0
    assert "started_at" not in session
    assert not any(session["usage"].values())
    assert "turns" not in agent


def test_1000_unfinished_nodes_with_long_unicode_labels_fit_and_counts_stay_true() -> None:
    """A frame of a large run shows what a person can act on first and counts the rest, by status."""
    nodes = _nodes(queued=900, running=60, failed=40, label="検査 " * 16)
    meta, snapshot = _fitted(nodes)
    shown = Counter(node["status"] for node in snapshot["nodes"])

    assert shown["failed"] == 40
    assert shown["queued"] + snapshot["omitted"]["queued"] == 900
    assert shown["running"] + snapshot["omitted"]["running"] == 60
    assert 0 < len(snapshot["nodes"]) < 1000
    assert meta["counts"]["queued"] == 900
    assert meta["counts"]["failed"] == 40


@pytest.mark.parametrize(
    ("shown", "omitted_calls"),
    [
        (0, (1, 2, 2, 2, 3)),
        (2, (1, 2, 1, 2, 2)),
        (5, (1, 1, 1, 2, 0)),
        (6, (1, 1, 0, 2, 0)),
        (10, (0, 0, 0, 0, 0)),
    ],
)
def test_rows_come_in_the_order_a_person_can_act_on(
    shown: int,
    omitted_calls: tuple[int, int, int, int, int],
) -> None:
    """Keep calls in priority order and count omitted calls by status at each visible prefix."""
    nodes = [
        _node(1, state=WorkflowNodeState.COMPLETED, ended_at=_STARTED.format(10)),
        _node(2, state=WorkflowNodeState.COMPLETED, ended_at=_STARTED.format(20)),
        _node(3, state=WorkflowNodeState.QUEUED),
        _node(4, state=WorkflowNodeState.RUNNING),
        _node(5, state=WorkflowNodeState.INDETERMINATE),
        _node(6, state=WorkflowNodeState.WAITING, waiting_on="user"),
        # Non-human waits rank alongside working calls.
        _node(7, state=WorkflowNodeState.WAITING, waiting_on="peer"),
        _node(8, kind="sleep", state=WorkflowNodeState.WAITING, waiting_on="timer"),
        _node(9, state=WorkflowNodeState.CANCELLED),
        _node(10, state=WorkflowNodeState.FAILED),
    ]
    graph = graph_rows(nodes, {}, (), [])
    snapshot = fit_snapshot(graph, fits=lambda form: len(form["nodes"]) <= shown)

    ordered_ids = ["n6", "n5", "n9", "n10", "n4", "n7", "n8", "n3", "n2", "n1"]
    assert [node["id"] for node in snapshot["nodes"]] == ordered_ids[:shown]
    queued, running, waiting, completed, failed = omitted_calls
    assert snapshot["omitted"] == {
        "queued": queued,
        "running": running,
        "waiting": waiting,
        "completed": completed,
        "failed": failed,
        "edges": 0,
        "messages": 0,
        "groups": 0,
        "phases": 0,
        "log": 0,
    }


def test_dense_edges_are_counted_when_left_out() -> None:
    """Edges come after every call, the busiest first, and the ones left out are counted."""
    nodes = _nodes(completed=100)
    edges = [(f"n{1 + index % 100}", f"n{1 + index // 100}", index) for index in range(5000)]
    _, snapshot = _fitted(nodes, edges)

    assert len(snapshot["nodes"]) == 100
    assert 0 < len(snapshot["edges"]) < 5000
    assert snapshot["omitted"]["edges"] + len(snapshot["edges"]) == 5000
    assert snapshot["edges"][0]["count"] == 4999


def test_groups_that_do_not_fit_fold_into_their_parent() -> None:
    """Inner groups leave a frame that has no room for them, and the group around them keeps its total."""
    nodes: list[WorkflowNode] = []
    lane = ""
    for depth in range(2000):
        nodes.append(_group(depth + 1, f"{lane}@0"))
        lane = f"{lane}/0:p0"
    nodes.append(_node(2001, f"{lane}@0", state=WorkflowNodeState.COMPLETED))
    whole = graph_rows(nodes, {}, [], [])
    meta, snapshot = _fitted(nodes)
    kept = len(snapshot["groups"])

    assert len(whole.groups) == 2000
    assert 1 < kept < 2000
    assert snapshot["groups"] == whole.groups[:kept]
    assert snapshot["groups"][0]["total"] == 1
    assert snapshot["omitted"]["groups"] + kept == 2000
    # As many as fit: one group more would not. The calls come only once every group is there.
    assert not _fits(meta)({**snapshot, "groups": whole.groups[: kept + 1]})
    assert (snapshot["nodes"], snapshot["omitted"]["completed"]) == ([], 1)


def test_groups_that_fit_are_all_kept_with_their_calls() -> None:
    """A graph that fits keeps every group, also the innermost, and each call names its own."""
    nodes = [_group(1, "@0"), _group(2, "/0:p0@0"), _node(3, "/0:p0/0:p0@0", state=WorkflowNodeState.RUNNING)]
    whole = graph_rows(nodes, {}, [], [])
    _, snapshot = _fitted(nodes)

    assert (len(whole.groups), snapshot["groups"], snapshot["omitted"]["groups"]) == (2, whole.groups, 0)
    assert [(node["id"], node["group"]) for node in snapshot["nodes"]] == [("n3", "n2")]


def test_log_is_left_out_before_the_groups_are() -> None:
    """Groups that fit only without the log lines stay whole, and the log is counted as left out."""
    log, count, snapshot = ["行" * 200] * 20, 0, {"log": ["a line"]}
    while snapshot["log"] and count < 5000:
        count += 25
        _, snapshot = _fitted([_group(seq + 1, f"@{seq}") for seq in range(count)], log=log)

    assert (len(snapshot["groups"]), snapshot["omitted"]["groups"]) == (count, 0)
    assert (snapshot["log"], snapshot["omitted"]["log"]) == ([], 20)


def test_delta_has_only_changed_rows_and_new_log_lines() -> None:
    """Between two snapshots a delta names the rows that changed or came, and the log lines that were added."""
    one, two = _node(1, state=WorkflowNodeState.RUNNING), _node(2, state=WorkflowNodeState.RUNNING)
    _, before = _fitted([one, two], log=["one"])
    renamed, came = (
        _node(2, state=WorkflowNodeState.RUNNING, label="renamed"),
        _node(3, state=WorkflowNodeState.RUNNING),
    )
    _, after = _fitted([one, renamed, came], log=["one", "two"])

    delta = graph_delta(before, after)

    assert delta == {"nodes": [after["nodes"][1], after["nodes"][2]], "log_append": ["two"]}
    assert graph_delta(after, after) is None


def test_log_window_that_moved_appends_only_the_new_lines() -> None:
    """A log longer than a frame shows keeps its last 20 lines, and a delta adds the ones that came."""
    lines = [f"line {index}" for index in range(30)]
    _, before = _fitted([], log=lines[:25])
    _, after = _fitted([], log=lines)

    assert before["log"] == lines[5:25]
    assert graph_delta(before, after) == {"log_append": lines[25:]}


def test_removed_row_or_changed_phases_asks_for_a_snapshot() -> None:
    """A row that went, another list of phases, or another count of what was left out needs a whole snapshot."""
    one, two = _node(1, state=WorkflowNodeState.RUNNING), _node(2, state=WorkflowNodeState.RUNNING)
    _, both = _fitted([one, two])
    _, single = _fitted([one])
    _, phased = _fitted([_node(1, state=WorkflowNodeState.RUNNING, phase="Audit"), two])

    assert graph_delta(both, single) is REPLACE
    assert graph_delta(both, phased) is REPLACE
    assert graph_delta(both, {**both, "omitted": {**both["omitted"], "queued": 1}}) is REPLACE


def test_huge_log_and_500_long_phase_names_with_no_nodes_fall_back_to_counts_and_fit() -> None:
    """Text that is too long for a frame is cut, and what still does not fit is replaced by its count."""
    nodes = [
        _node(index + 1, state=WorkflowNodeState.COMPLETED, phase=f"{index} " + "相" * 300) for index in range(500)
    ]
    meta, snapshot = _fitted(nodes, log=["行" * 5000] * 400)

    assert meta["counts"]["completed"] == 500
    assert snapshot["phases"] == []
    assert snapshot["nodes"] == []
    assert snapshot["omitted"]["phases"] == 500
    assert snapshot["omitted"]["completed"] == 500
    assert snapshot["omitted"]["log"] == 20


def test_long_texts_are_cut_in_the_frame_and_not_in_the_run() -> None:
    """A title and a phase name are cut to 80 characters, and the log to its last 20 lines of 200 characters."""
    nodes = [_node(1, phase="p" * 300)]
    graph = graph_rows(nodes, {}, [], ["l" * 900] * 50)
    meta = graph_meta(WorkflowRun(**{**_fields(_RUN), "title": "t" * 300}), nodes, _USAGE, large=False)

    assert graph.phases == ["p" * 80]
    assert graph.log == ["l" * 200] * 20
    assert len(meta["title"]) == 80
    assert meta["title"].startswith("tttt")


def test_counts_only_form_fits_for_any_run() -> None:
    """A run with more groups than any frame holds still sends a frame: its counts."""
    nodes = [_group(index + 1, f"@{index}") for index in range(10_000)]
    _, snapshot = _fitted(nodes)

    assert snapshot == {
        "phases": [],
        "groups": [],
        "nodes": [],
        "edges": [],
        "messages": [],
        "omitted": {
            "queued": 0,
            "running": 0,
            "waiting": 0,
            "completed": 0,
            "failed": 0,
            "edges": 0,
            "messages": 0,
            "groups": 10_000,
            "phases": 0,
            "log": 0,
        },
        "log": [],
    }


def test_projection_includes_failed_turns_in_the_average() -> None:
    """The projection is what was spent plus the average of every finished turn for each agent still to end."""
    assert projected_cost_usd([0.6, 0.0, 0.3], open_agents=4, spent=0.9) == 0.9 + 0.3 * 4
    assert projected_cost_usd([], open_agents=4, spent=0.0) == 0.0


def test_stale_nodes_are_not_in_the_graph() -> None:
    """A call the script no longer reaches is in no row and in no count."""
    nodes = [_node(1, state=WorkflowNodeState.COMPLETED), _node(2, state=WorkflowNodeState.FAILED, stale=True)]
    meta, snapshot = _fitted(nodes)

    assert [node["id"] for node in snapshot["nodes"]] == ["n1"]
    assert meta["counts"]["failed"] == 0


def test_starting_display_status_ignores_stale_calls_groups_and_non_human_waits() -> None:
    """Stale calls, group nodes, and non-human waits do not change the displayed status."""
    run = replace(_RUN, state=WorkflowRunState.STARTING)
    nodes = (
        _node(1, state=WorkflowNodeState.RUNNING, stale=True),
        _node(2, kind="group", state=WorkflowNodeState.WAITING),
        _node(3, state=WorkflowNodeState.WAITING, waiting_on="peer"),
        _node(4, kind="sleep", state=WorkflowNodeState.WAITING, waiting_on="timer"),
    )
    assert display_run_status(run, iter(nodes)) == "starting"


def test_run_inside_a_run_is_a_group_under_the_call_that_started_it() -> None:
    """The group of a nested run names the call it is under, and counts the calls it is told the run has."""
    call = _node(1, state=WorkflowNodeState.RUNNING)
    nested = _group(2, "@1/wf-" + "b" * 32, op="workflow", lane="@1", idx=0)
    graph = graph_rows([call, nested], {}, [], [], inside={nested.key: Counter(completed=2, failed=1, queued=4)})

    assert graph.groups == [
        {"id": "n2", "kind": "workflow", "order": [0, 0], "parent": "n1", "total": 7, "done": 2, "failed": 1},
    ]


def _msg(index: int, text: str | None = None) -> dict[str, Any]:
    return {
        "seq": index + 1,
        "from": "n1",
        "from_name": "sender",
        "to": "n2",
        "to_name": "receiver",
        "text": f"msg {index}" if text is None else text,
        "sent_at": 1795341600 + index,
    }


def test_node_previews_apply_only_to_completed_work_nodes_and_are_redacted() -> None:
    """Completed agent, turn and tool nodes carry redacted bounded previews; other states and kinds omit them."""
    nodes = [
        _node(1, kind="agent", state=WorkflowNodeState.COMPLETED),
        _node(2, kind="turn", state=WorkflowNodeState.COMPLETED),
        _node(3, kind="tool", state=WorkflowNodeState.COMPLETED),
        _node(4, kind="agent", state=WorkflowNodeState.RUNNING),
        _node(5, kind="state", state=WorkflowNodeState.COMPLETED),
        _node(6, kind="agent", state=WorkflowNodeState.COMPLETED),
    ]
    previews = {
        "@1": "Use api_key=sk-inventedinventedinvented1234 " + "x" * 300,
        "@2": "turn summary",
        "@3": "tool output",
        "@4": "should not show while running",
        "@5": "should not show for state",
        "@6": "   ",
    }
    rows = {row["id"]: row for row in graph_rows(nodes, {}, [], [], previews=previews).nodes}

    assert "sk-invented" not in rows["n1"]["preview"]
    assert len(rows["n1"]["preview"]) <= 200
    assert (rows["n2"]["preview"], rows["n3"]["preview"]) == ("turn summary", "tool output")
    assert all("preview" not in rows[node_id] for node_id in ("n4", "n5", "n6"))


def test_messages_keep_newest_under_tight_frame_cap_and_count_omitted() -> None:
    """fit_snapshot counts both >MESSAGE_LINES window trimming and tight-frame truncation in omitted.messages."""
    messages = [_msg(index, "文" * 180 + f" #{index}") for index in range(60)]
    graph = graph_rows([], {}, [], [], messages=messages)
    assert (graph.messages, graph.omitted_messages) == (messages[-MESSAGE_LINES:], 10)

    # 52 eligible messages (50 shown + 2 omitted by window) reports omitted.messages == 2 when all 50 fit.
    _, windowed = _fitted([], messages=[_msg(index) for index in range(MESSAGE_LINES + 2)])
    assert (len(windowed["messages"]), windowed["omitted"]["messages"]) == (MESSAGE_LINES, 2)

    nodes = _nodes(completed=10)
    meta = graph_meta(_RUN, nodes, _USAGE, large=False)
    full = graph_rows(nodes, {}, [], [], messages=messages[-MESSAGE_LINES:], omitted_messages=10)
    # Tight cap that fits all nodes plus a subset of messages, leaving both window- and size-omitted messages counted.
    tight_bytes = 6_000
    snapshot = fit_snapshot(full, fits=lambda candidate: len(str(candidate).encode()) <= tight_bytes)

    assert len(snapshot["nodes"]) == 10
    assert 0 < len(snapshot["messages"]) < MESSAGE_LINES
    assert snapshot["omitted"]["messages"] + len(snapshot["messages"]) == 60
    assert snapshot["messages"] == full.messages[-len(snapshot["messages"]) :]
    assert meta["counts"]["completed"] == 10


def test_delta_tracks_messages_append_sliding_window_and_replace() -> None:
    """Message deltas append new messages across normal growth and sliding windows, and REPLACE on omitted/edit changes."""
    msgs = [_msg(index) for index in range(MESSAGE_LINES + 5)]
    _, before = _fitted([], messages=msgs[:2])
    _, after = _fitted([], messages=msgs[:4])
    assert graph_delta(before, after) == {"messages_append": msgs[2:4]}
    assert graph_delta(after, after) is None

    # Sliding window at MESSAGE_LINES with unchanged omitted count appends only the newly arrived messages.
    _, win_before = _fitted([], messages=msgs[:MESSAGE_LINES])
    win_after = {**win_before, "messages": msgs[3 : MESSAGE_LINES + 3]}
    assert graph_delta(win_before, win_after) == {"messages_append": msgs[MESSAGE_LINES : MESSAGE_LINES + 3]}
    # Growing omitted.messages (52 -> 55) forces REPLACE so the client receives the updated omitted count.
    _, omitted_52 = _fitted([], messages=msgs[: MESSAGE_LINES + 2])
    _, omitted_55 = _fitted([], messages=msgs)
    assert graph_delta(omitted_52, omitted_55) is REPLACE

    # Removal, clearing, or editing an existing message forces REPLACE.
    _, shorter = _fitted([], messages=msgs[:1])
    _, cleared = _fitted([], messages=[])
    _, edited = _fitted([], messages=[{**msgs[0], "text": "changed"}, msgs[1]])
    assert graph_delta(before, shorter) is REPLACE
    assert graph_delta(before, cleared) is REPLACE
    assert graph_delta(before, edited) is REPLACE


def _fields(run: WorkflowRun) -> dict[str, Any]:
    return {name: getattr(run, name) for name in run.__dataclass_fields__}

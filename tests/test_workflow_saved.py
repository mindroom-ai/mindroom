"""Tests for saved workflows: file storage, AST parsing, snapshotting, toolkit, SDK run(), and !workflows."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

import mindroom.workflow as workflow_sdk
from mindroom.commands.handler import _format_workflows_listing, _workflows_command
from mindroom.commands.parsing import (
    _COMMAND_DOCS,
    COMMAND_TYPES_WITH_SIDE_EFFECTS,
    CommandType,
    command_parser,
    get_command_help,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import RUNTIME_RESTARTED
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs.models import WorkflowNode, WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.replay import DIRTY_DIGEST
from mindroom.workflow_runs.saved import (
    SavedWorkflow,
    list_saved,
    save_source,
    validate_workflow_name,
)
from tests.identity_helpers import entity_ids
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.workflow_helpers import (
    CallFailed,
    FakeWorkflowGateway,
    WorkflowStack,
    completed,
    sdk_env,
    tool_args,
    workflow_stack,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path
    from types import ModuleType

    from mindroom.workflow_runs.models import WorkflowRun


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """Engine harness with a workspace ready for saved workflows."""
    with workflow_stack(tmp_path) as harness:
        yield harness
        await harness.engine.close()


@pytest_asyncio.fixture
async def tool_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Engine harness with the workflow toolkit and background job runtime."""
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: True)
    with workflow_stack(tmp_path, extra_tools=("workflow",)) as harness:
        await harness.open_jobs()
        yield harness
        await harness.close()


@pytest.fixture
def gateway(tmp_path: Path) -> Iterator[FakeWorkflowGateway]:
    """Fake workflow gateway for pure SDK tests."""
    with FakeWorkflowGateway(tmp_path / "capability") as fake:
        yield fake


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, gateway: FakeWorkflowGateway) -> ModuleType:
    """SDK module wired to the fake gateway."""
    sdk_env(monkeypatch, gateway)
    return workflow_sdk


@pytest.fixture
def in_main(sdk: ModuleType) -> Iterator[None]:
    """Run the test as if inside `main(args)`."""
    sdk._local.lane = sdk._Lane("")
    yield
    sdk._local.lane = None


def test_list_saved_parses_without_running_the_file(tmp_path: Path) -> None:
    """Listing saved workflows reads docstrings and literal ARGS via AST without importing or executing code."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "dangerous.py").write_text(
        """\"\"\"Audit a branch before merging.

More details on line two.
\"\"\"
raise SystemExit(99)

ARGS = {"base": "Branch to compare against", "strict": "Fail on warnings"}

def main(args):
    return args
""",
        encoding="utf-8",
    )
    (workflows / "bare.py").write_text(
        "ARGS = compute_at_runtime()\ndef main(args):\n    return 1\n",
        encoding="utf-8",
    )
    (workflows / "README.md").write_text("ignored", encoding="utf-8")
    (workflows / "__init__.py").write_text("# ignored invalid name", encoding="utf-8")

    listed = list_saved(tmp_path)

    assert listed == [
        SavedWorkflow(name="bare", description="", args={}),
        SavedWorkflow(
            name="dangerous",
            description="Audit a branch before merging.",
            args={"base": "Branch to compare against", "strict": "Fail on warnings"},
        ),
    ]


def test_list_saved_parses_utf8_bom_metadata(tmp_path: Path) -> None:
    """Listing saved workflows extracts docstring and literal ARGS from UTF-8 BOM files."""
    workflows = tmp_path / "workflows"
    workflows.mkdir()
    (workflows / "bom-check.py").write_bytes(
        '\ufeff"""Check BOM metadata."""\nARGS = {"target": "Target name"}\ndef main(args):\n    return args\n'.encode(),
    )

    assert list_saved(tmp_path) == [
        SavedWorkflow(name="bom-check", description="Check BOM metadata.", args={"target": "Target name"}),
    ]


def test_save_refuses_to_replace_a_different_file_and_accepts_an_identical_one(tmp_path: Path) -> None:
    """Saving adds a missing docstring, accepts identical content, and refuses to overwrite different content."""
    source = "def main(args):\n    return 1\n"
    written = tmp_path / "workflows" / "review-branch.py"

    save_source(tmp_path, "review-branch", source, description="Review a branch.")
    saved_bytes = written.read_bytes()
    assert list_saved(tmp_path) == [SavedWorkflow(name="review-branch", description="Review a branch.", args={})]

    # Identical effective content is accepted idempotently.
    save_source(tmp_path, "review-branch", source, description="Review a branch.")
    assert written.read_bytes() == saved_bytes

    # Existing docstring is preserved rather than duplicated.
    with_doc = """\"\"\"Keep me.\"\"\"\n\ndef main(args):\n    return 2\n"""
    save_source(tmp_path, "has-doc", with_doc, description="Ignored description.")
    assert (tmp_path / "workflows" / "has-doc.py").read_bytes() == with_doc.encode("utf-8")

    # Different content raises the exact plan error message and leaves the file untouched.
    with pytest.raises(
        ValueError,
        match=r"^workflows/review-branch\.py already exists with different content\. Pick another name or edit the file\.$",
    ):
        save_source(tmp_path, "review-branch", "def main(args):\n    return 99\n", description="Review a branch.")
    assert written.read_bytes() == saved_bytes


def test_two_simultaneous_saves_leave_one_winner(tmp_path: Path) -> None:
    """Two racing saves with different content produce one written file and one conflict error."""
    barrier = threading.Barrier(2)
    results: list[str | BaseException] = []
    lock = threading.Lock()

    def worker(body: str) -> None:
        barrier.wait()
        try:
            save_source(tmp_path, "race", body, description=None)
            outcome: str | BaseException = "ok"
        except BaseException as exc:
            outcome = exc
        with lock:
            results.append(outcome)

    first = "def main(args):\n    return 1\n"
    second = "def main(args):\n    return 2\n"
    threads = [threading.Thread(target=worker, args=(first,)), threading.Thread(target=worker, args=(second,))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    ok = [item for item in results if item == "ok"]
    errors = [item for item in results if isinstance(item, ValueError)]
    assert len(ok) == 1
    assert len(errors) == 1
    assert "already exists with different content" in str(errors[0])
    assert (tmp_path / "workflows" / "race.py").read_text(encoding="utf-8") in {first, second}


@pytest.mark.parametrize("bad_name", ["../x", "Has Space", "", "-lead", "_lead", "a" * 65, "sub/dir", "ok\n"])
def test_bad_names_and_symlinks_are_refused(tmp_path: Path, bad_name: str) -> None:
    """Invalid names are refused by validation and save."""
    with pytest.raises(ValueError, match="workflow name"):
        validate_workflow_name(bad_name)
    with pytest.raises(ValueError, match="workflow name"):
        save_source(tmp_path, bad_name, "def main(args):\n    return 1\n", description=None)


@pytest.mark.asyncio
async def test_symlinks_are_refused(tmp_path: Path, stack: WorkflowStack) -> None:
    """A symlinked workflows directory or symlinked workflow file is refused without following the link."""
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.py"
    secret.write_text("def main(args):\n    return 1\n", encoding="utf-8")

    # Symlinked workflows directory.
    ws_dir_link = tmp_path / "ws_dir"
    ws_dir_link.mkdir()
    (ws_dir_link / "workflows").symlink_to(outside)
    symlink_error = r"Too many levels of symbolic links|Not a directory"
    with pytest.raises(OSError, match=symlink_error):
        save_source(ws_dir_link, "other", "def main(args):\n    return 2\n", description=None)
    with pytest.raises(OSError, match=symlink_error):
        list_saved(ws_dir_link)

    # Symlinked file inside a real workflows directory (and refused by confined engine source read).
    workspace = stack.context.agent_workspace_root(create=True)
    (workspace / "workflows").mkdir(parents=True)
    (workspace / "workflows" / "secret.py").symlink_to(secret)
    with pytest.raises(OSError, match=symlink_error):
        save_source(workspace, "secret", "def main(args):\n    return 2\n", description=None)
    assert list_saved(workspace) == []
    with pytest.raises(ValueError, match=symlink_error):
        await nodes_module.resolve_source(stack.engine, stack.context, {"name": "secret"})


@pytest.mark.usefixtures("in_main")
def test_sdk_run_calls_main_in_a_child_lane(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """`run(name, args)` submits a group node and executes the saved workflow in lane `/0:run`."""
    helper_source = (
        b"from mindroom.workflow import tool\n"
        b"def main(args):\n"
        b"    first = tool('files', 'read', path=args['p'])\n"
        b"    second = tool('files', 'stat', path=args['p'])\n"
        b"    return f'{first}:{second}'\n"
    )
    gateway.sources["helper"] = helper_source
    gateway.respond = lambda req: completed(
        f"{req['args']['function']}({req['args']['arguments']['path']})" if req["kind"] == "tool" else None,
    )

    result = sdk.run("helper", {"p": "a.txt"})
    after = sdk.tool("files", "read", path="b.txt")

    assert result == "read(a.txt):stat(a.txt)"
    assert after == "read(b.txt)"
    assert [(node["key"], node["kind"]) for node in gateway.nodes] == [
        ("@0", "group"),
        ("/0:run@0", "tool"),
        ("/0:run@1", "tool"),
        ("@1", "tool"),
    ]
    assert gateway.nodes[0]["args"] == {
        "op": "run",
        "name": "helper",
        "source_sha256": hashlib.sha256(helper_source).hexdigest(),
    }
    assert gateway.nodes[0]["meta"]["members"] == ["/0:run"]


@pytest.mark.usefixtures("in_main")
def test_sdk_run_registers_module_for_future_annotations_and_dataclass(
    gateway: FakeWorkflowGateway,
    sdk: ModuleType,
) -> None:
    """`run(name)` registers its module in `sys.modules` during exec/main and removes it on exit."""
    gateway.sources["dc"] = (
        b"from __future__ import annotations\n"
        b"from dataclasses import dataclass\n"
        b"@dataclass\n"
        b"class Item:\n"
        b"    label: str\n"
        b"def main(args):\n"
        b"    return Item(label=args['label']).label\n"
    )
    assert sdk.run("dc", {"label": "ok"}) == "ok"
    assert not any(name.startswith("__workflow_run_dc") for name in sys.modules)


@pytest.mark.usefixtures("in_main")
def test_sdk_run_passes_omitted_args_as_none(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """`run(name)` passes `args` unchanged (None when omitted, {} when passed explicitly)."""
    gateway.sources["echo"] = b"def main(args):\n    return ('none' if args is None else args)\n"
    assert sdk.run("echo") == "none"
    assert sdk.run("echo", {}) == {}


@pytest.mark.usefixtures("in_main")
def test_sdk_run_stops_at_depth_limit(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A self-calling saved workflow fails cleanly at the nested run() depth limit."""
    gateway.sources["loop"] = b"from mindroom.workflow import run\ndef main(args):\n    return run('loop')\n"
    with pytest.raises(sdk.WorkflowError, match="depth"):
        sdk.run("loop")
    assert gateway.requests[2][1].endswith("/sources/loop?key=%2F0%3Arun%400")


@pytest.mark.usefixtures("in_main")
def test_sdk_run_source_failure_keeps_call_key(gateway: FakeWorkflowGateway, sdk: ModuleType) -> None:
    """A script can catch a source error without shifting the keys of subsequent calls."""
    gateway.refuse = (404, {"detail": "Missing source."})
    with pytest.raises(sdk.WorkflowError, match="Missing source"):
        sdk.run("missing")
    gateway.refuse = None
    gateway.sources["sub"] = b"def main(args):\n    return 'ok'\n"

    assert sdk.run("sub") == "ok"
    assert [path.rsplit("/", 1)[-1] for method, path in gateway.requests if method == "GET"] == [
        "missing?key=%400",
        "sub?key=%400",
    ]
    assert gateway.nodes[0]["key"] == "@0"


@pytest.mark.asyncio
async def test_run_executes_the_bytes_snapshotted_for_the_attempt(stack: WorkflowStack) -> None:
    """Changing the saved file on disk mid-attempt still returns the attempt's first snapshotted bytes."""
    workspace = stack.context.agent_workspace_root(create=True)
    v1 = b"def main(args):\n    return 'v1'\n"
    v2 = b"def main(args):\n    return 'v2'\n"
    save_source(workspace, "sub", v1)
    await stack.start(source="def main(args):\n    return 1\n")

    async with stack.http() as client:
        first = await client.get("sources/sub")
        assert first.status_code == 200
        # Overwrite on disk between two run("sub") calls of the same attempt.
        (workspace / "workflows" / "sub.py").write_bytes(v2)
        second = await client.get("sources/sub")
        missing = await client.get("sources/missing")
        invalid_key = await client.get("sources/sub", params={"key": "@bad"})

    assert second.status_code == 200
    assert missing.status_code == 404
    assert invalid_key.status_code == 422
    expected_sha = hashlib.sha256(v1).hexdigest()
    assert first.json()["sha256"] == expected_sha
    assert second.json()["sha256"] == expected_sha
    assert base64.b64decode(first.json()["source_b64"]) == v1
    assert base64.b64decode(second.json()["source_b64"]) == v1

    group_args = {"op": "run", "name": "sub", "source_sha256": expected_sha}
    receipt = await stack.submit("@0", "group", group_args, {"members": ["/0:run"]})
    assert receipt.cached is False
    stored = stack.store.get_node(stack.run_id, "@0")
    assert stored is not None
    assert stored.request["source_sha256"] == expected_sha


async def _saved_snapshot(stack: WorkflowStack, key: str | None = None) -> tuple[bytes, str]:
    async with stack.http() as client:
        response = await client.get("sources/sub", params=None if key is None else {"key": key})
    assert response.status_code == 200, response.text
    snap = response.json()
    return base64.b64decode(snap["source_b64"]), snap["sha256"]


async def _submit_saved_group(stack: WorkflowStack, key: str) -> tuple[bytes, str, bool]:
    raw, sha256 = await _saved_snapshot(stack, key)
    receipt = await stack.submit(
        key,
        "group",
        {"op": "run", "name": "sub", "source_sha256": sha256},
        {"members": [f"/{key.removeprefix('@')}:run"]},
    )
    return raw, sha256, receipt.cached


async def _restart_attempt(stack: WorkflowStack) -> WorkflowRun:
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.INTERRUPTED, reason=RUNTIME_RESTARTED)
    run = stack.store.get_run(stack.run_id)
    assert (await stack.engine.settle(run, replay=True)).state is WorkflowRunState.STARTING
    return await stack.engine.launch(stack.run_id, stack.context, recovering=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", [True, False], ids=["restart", "resume"])
@pytest.mark.parametrize("deleted", [False, True], ids=["edited", "deleted"])
async def test_replay_pins_saved_source(stack: WorkflowStack, recovery: bool, deleted: bool) -> None:
    """A saved source edit or deletion does not invalidate the run group or its dependent calls on replay."""
    workspace = stack.context.agent_workspace_root(create=True)
    v1 = b"def main(args):\n    return 'v1'\n"
    sha1 = hashlib.sha256(v1).hexdigest()
    save_source(workspace, "sub", v1)
    assert (await stack.start(source="def main(args):\n    return 1\n")).attempt == 1
    inner = tool_args("counter", "append", line="inside")
    after = tool_args("counter", "append", line="after")
    assert await _submit_saved_group(stack, "@0") == (v1, sha1, False)
    await stack.result("/0:run@0", "tool", inner)
    await stack.result("@1", "tool", after)

    path = workspace / "workflows" / "sub.py"
    if deleted:
        path.unlink()
    else:
        path.write_bytes(b"def main(args):\n    return 'v2'\n")
    if recovery:
        run = await _restart_attempt(stack)
    else:
        await stack.finish_attempt(result="done")
        await stack.end_attempt(ScriptRunState.EXITED)
        run = await stack.resume(stack.run_id)
    assert run.attempt == 2
    assert run.previous_source_digest == run.source_digest

    snapshot = await _submit_saved_group(stack, "@0")
    inner_receipt = await stack.settled(await stack.submit("/0:run@0", "tool", inner))
    after_receipt = await stack.settled(await stack.submit("@1", "tool", after))
    generations = [node.generation for node in stack.store.nodes(stack.run_id)]
    changed = [
        line for line in stack.store.log(stack.run_id) if "changed between attempts without a script edit" in line
    ]
    assert (snapshot, inner_receipt.cached, after_receipt.cached, generations, changed) == (
        (v1, sha1, True),
        True,
        True,
        [1, 1, 1],
        [],
    )


@pytest.mark.asyncio
async def test_explicit_group_rerun_refreshes_only_its_snapshot(stack: WorkflowStack) -> None:
    """Same-name sibling groups can pin different revisions and keep them after another restart."""
    workspace = stack.context.agent_workspace_root(create=True)
    v1 = b"def main(args):\n    return 'v1'\n"
    v2 = b"def main(args):\n    return 'v2'\n"
    old = (v1, hashlib.sha256(v1).hexdigest())
    new = (v2, hashlib.sha256(v2).hexdigest())
    save_source(workspace, "sub", v1)
    await stack.start()
    assert await _submit_saved_group(stack, "@0") == (*old, False)
    assert await _submit_saved_group(stack, "@1") == (*old, False)
    target, _ = stack.store.nodes(stack.run_id)
    await stack.end_attempt(ScriptRunState.FAILED)

    path = workspace / "workflows" / "sub.py"
    path.write_bytes(v2)
    await stack.resume(stack.run_id, rerun=[f"n{target.seq}"])
    assert await _saved_snapshot(stack, "@0") == new
    path.unlink()
    assert await _submit_saved_group(stack, "@0") == (*new, False)
    # Though dirtied by @0, @1 still executes its own snapshot, not the current attempt's v2.
    assert await _submit_saved_group(stack, "@1") == (*old, False)

    assert (await _restart_attempt(stack)).attempt == 3
    assert await _submit_saved_group(stack, "@0") == (*new, True)
    assert await _submit_saved_group(stack, "@1") == (*old, True)
    assert await _saved_snapshot(stack) == new  # Unkeyed callers get the latest pin.
    assert not stack.store.log(stack.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("rerun_inner", [False, True], ids=["upstream", "inner"])
async def test_rerunning_a_tool_keeps_the_saved_source_pinned(stack: WorkflowStack, rerun_inner: bool) -> None:
    """Replaying an inner tool or dirtying a group via an upstream tool must not reread its file."""
    workspace = stack.context.agent_workspace_root(create=True)
    save_source(workspace, "sub", b"def main(args):\n    return 'v1'\n")
    await stack.start()
    tool = tool_args("counter", "append", line="effect")
    await stack.result("@0", "tool", tool)
    raw, sha256, _ = await _submit_saved_group(stack, "@1")
    await stack.result("/1:run@0", "tool", tool)
    upstream, _, inner = stack.store.nodes(stack.run_id)
    await stack.end_attempt(ScriptRunState.FAILED)
    (workspace / "workflows" / "sub.py").unlink()

    await stack.resume(stack.run_id, rerun=[f"n{(inner if rerun_inner else upstream).seq}"])
    await stack.result("@0", "tool", tool)
    group = stack.store.get_node(stack.run_id, "@1")
    assert group is not None
    assert (group.digest == DIRTY_DIGEST) == (not rerun_inner)
    assert await _submit_saved_group(stack, "@1") == (raw, sha256, rerun_inner)
    await stack.result("/1:run@0", "tool", tool)
    assert not stack.store.log(stack.run_id)


@pytest.mark.asyncio
async def test_start_by_name_snapshots_the_file(tool_stack: WorkflowStack) -> None:
    """`workflow(action="start", name=...)` snapshots the saved file at start so later edits do not change `run.source`."""
    workspace = tool_stack.context.agent_workspace_root(create=True)
    original = "def main(args):\n    return 'original'\n"
    save_source(workspace, "daily-brief", original, description="Daily brief.")

    handle = json.loads(
        await tool_stack.call(
            "workflow_write",
            action="start",
            name="daily-brief",
            args={"day": "mon"},
            description=" ",
        ),
    )
    run_id = handle["run_id"]
    await tool_stack.until(lambda: tool_stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)

    (workspace / "workflows" / "daily-brief.py").write_text("def main(args):\n    return 'edited'\n", encoding="utf-8")

    stored = tool_stack.store.get_run(run_id)
    assert "original" in stored.source
    assert "edited" not in stored.source
    assert stored.description == "Daily brief."

    with pytest.raises(CallFailed, match=r"Give exactly one of source, path, or name\."):
        await tool_stack.call("workflow_write", action="start", source=original, name="daily-brief")


@pytest.mark.asyncio
async def test_save_workflow_refuses_another_owners_run(tool_stack: WorkflowStack) -> None:
    """Another requester cannot save a run they do not own, while the owner can save it once."""
    source = "def main(args):\n    return 'ok'\n"
    handle = json.loads(
        await tool_stack.call("workflow_write", action="start", source=source, description="  My flow. \n"),
    )
    run_id = handle["run_id"]
    await tool_stack.until(lambda: tool_stack.store.get_run(run_id).state is WorkflowRunState.RUNNING)
    assert tool_stack.store.get_run(run_id).description == "My flow."

    other = replace(tool_stack.context, requester_id="@bob:example.test")
    with pytest.raises(CallFailed, match=rf"No workflow run {run_id} in your runs\."):
        await tool_stack.call("workflow_write", action="save", context=other, run_id=run_id, name="stolen")

    saved = json.loads(await tool_stack.call("workflow_write", action="save", run_id=run_id, name="my-flow"))
    assert saved == {"name": "my-flow", "path": "workflows/my-flow.py"}
    workspace = tool_stack.context.agent_workspace_root(create=False)
    listed = list_saved(workspace)
    assert [(item.name, item.description) for item in listed] == [("my-flow", "My flow.")]


@pytest.mark.asyncio
async def test_a_finished_run_writes_nothing_into_a_shared_workspace(tool_stack: WorkflowStack) -> None:
    """Two requesters sharing a workspace leave no run result files in that workspace."""
    workspace = tool_stack.context.agent_workspace_root(create=True)
    before = {path.relative_to(workspace) for path in workspace.rglob("*")}

    handle = json.loads(
        await tool_stack.call("workflow_write", action="start", source="def main(args):\n    return 'secret'\n"),
    )
    tool_stack.run_id = handle["run_id"]
    await tool_stack.until(lambda: tool_stack.store.get_run(tool_stack.run_id).state is WorkflowRunState.RUNNING)
    await tool_stack.finish_attempt(result={"secret": "only-in-store"})
    await tool_stack.end_attempt(ScriptRunState.EXITED)
    await tool_stack.until(lambda: tool_stack.store.get_run(tool_stack.run_id).state is WorkflowRunState.COMPLETED)

    after = {path.relative_to(workspace) for path in workspace.rglob("*")}
    assert after == before


@pytest.mark.asyncio
async def test_list_workflow_runs_has_this_conversations_runs_and_the_saved_files(tool_stack: WorkflowStack) -> None:
    """`workflow(action="list")` returns only the owner's runs in this conversation plus saved workflow metadata."""
    workspace = tool_stack.context.agent_workspace_root(create=True)
    save_source(
        workspace,
        "audit",
        """\"\"\"Audit a repository.\"\"\"
ARGS = {"branch": "Branch name"}
def main(args):
    return args
""",
    )
    source = '"""\nCheck samples.\nThis line is not a summary.\n"""\ndef main(args):\n    return 1\n'
    own = json.loads(await tool_stack.call("workflow_write", action="start", source=source, title="Mine"))
    await tool_stack.until(lambda: tool_stack.store.get_run(own["run_id"]).state is WorkflowRunState.RUNNING)
    run = tool_stack.store.get_run(own["run_id"])
    tool_stack.store.set_status(run.run_id, run.epoch, "Checking samples")

    other_thread = replace(
        tool_stack.context,
        target=replace(
            tool_stack.context.target,
            source_thread_id="$other-thread:example.test",
            resolved_thread_id="$other-thread:example.test",
        ),
    )
    other_thread_run = json.loads(
        await tool_stack.call(
            "workflow_write",
            action="start",
            context=other_thread,
            source="def main(args):\n    return 2\n",
        ),
    )
    await tool_stack.until(
        lambda: tool_stack.store.get_run(other_thread_run["run_id"]).state is WorkflowRunState.RUNNING,
    )

    other_user = replace(tool_stack.context, requester_id="@bob:example.test")
    other_user_run = json.loads(
        await tool_stack.call(
            "workflow_write",
            action="start",
            context=other_user,
            source="def main(args):\n    return 3\n",
        ),
    )
    await tool_stack.until(lambda: tool_stack.store.get_run(other_user_run["run_id"]).state is WorkflowRunState.RUNNING)

    assert len(tool_stack.store.list_runs(limit=2)) == 2
    listing = json.loads(await tool_stack.call("workflow_read", action="list"))
    assert [run["run_id"] for run in listing["runs"]] == [own["run_id"]]
    assert listing["runs"][0]["title"] == "Mine"
    assert listing["runs"][0]["description"] == "Check samples."
    assert listing["runs"][0]["status_text"] == "Checking samples"
    details = json.loads(await tool_stack.call("workflow_read", action="get", run_id=own["run_id"]))
    assert (details["description"], details["status_text"]) == ("Check samples.", "Checking samples")
    assert listing["saved"] == [
        {"name": "audit", "description": "Audit a repository.", "args": {"branch": "Branch name"}},
    ]

    tool_stack.run_id = own["run_id"]
    await tool_stack.finish_attempt(result="Done")
    ended = json.loads(await tool_stack.call("workflow_read", action="get", run_id=own["run_id"]))
    assert (ended["description"], ended["status_text"]) == ("Check samples.", None)
    listing = json.loads(await tool_stack.call("workflow_read", action="list"))
    assert listing["runs"][0]["status_text"] is None


@pytest.mark.asyncio
async def test_workflows_command_is_parsed_and_listed_in_help() -> None:
    """`!workflows` and `/workflows` parse as CommandType.WORKFLOWS and appear in `!help`."""
    bang = command_parser.parse("!workflows")
    slash = command_parser.parse("/workflows")
    assert bang is not None
    assert slash is not None
    assert bang.type == CommandType.WORKFLOWS
    assert slash.type == CommandType.WORKFLOWS
    assert CommandType.WORKFLOWS not in COMMAND_TYPES_WITH_SIDE_EFFECTS
    assert CommandType.WORKFLOWS in _COMMAND_DOCS
    assert "/workflows" in get_command_help()
    assert _format_workflows_listing([], []) == "No workflow runs or saved workflows here."
    rendered = _format_workflows_listing(
        [],
        [
            (
                "watcher",
                SavedWorkflow(
                    name="audit",
                    description="Audit a repo.",
                    args={"base": "Branch"},
                ),
            ),
        ],
    )
    assert "Saved workflows:" in rendered
    assert "- watcher: `audit`: Audit a repo. (args: `base`)" in rendered


@pytest.mark.asyncio
async def test_workflows_command_shows_running_node_during_startup(stack: WorkflowStack) -> None:
    """`!workflows` shows a still-running agent while the run itself is starting."""
    run = stack.reserve(attempt=1)
    stack.store.put_node(
        WorkflowNode(
            run_id=run.run_id,
            key="@0",
            kind="agent",
            lane="",
            idx=0,
            digest="digest",
            request={},
            state=WorkflowNodeState.RUNNING,
            attempt=run.attempt,
        ),
        run.epoch,
    )

    async def candidates(_room: object, _requester: str) -> list[object]:
        return []

    ctx = SimpleNamespace(workflow_engine=stack.engine, responder_candidates_for_room=candidates)
    room = SimpleNamespace(room_id=stack.context.room_id)
    reply = await _workflows_command(
        ctx,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        stack.context.requester_id,
        stack.context.resolved_thread_id,
    )
    assert reply == f"Workflow runs:\n- {run.agent_name}: `{run.run_id}` (running, attempt 1)"
    assert stack.store.get_run(run.run_id).state is WorkflowRunState.STARTING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "args", "status"),
    [("sleep", {"seconds": 3600}, "running"), ("ask", {"question": "Ready?"}, "waiting")],
)
async def test_workflow_listings_distinguish_timers_from_questions(
    tool_stack: WorkflowStack,
    kind: str,
    args: dict[str, object],
    status: str,
) -> None:
    """Both listings show a human wait only for an open question, not a timer."""
    tool_stack.show()
    run = await tool_stack.start()
    assert (await tool_stack.submit("@0", kind, args)).state == "waiting"
    assert tool_stack.store.get_run(run.run_id).state is WorkflowRunState.WAITING

    async def candidates(_room: object, _requester: str) -> list[object]:
        return []

    ctx = SimpleNamespace(workflow_engine=tool_stack.engine, responder_candidates_for_room=candidates)
    room = SimpleNamespace(room_id=run.room_id)
    reply = await _workflows_command(
        ctx,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        run.owner_user_id,
        run.thread_root_event_id,
    )
    [listed] = json.loads(await tool_stack.call("workflow_read", action="list"))["runs"]

    assert (reply, listed["run_id"], listed["status"]) == (
        f"Workflow runs:\n- {run.agent_name}: `{run.run_id}` ({status}, attempt 1)",
        run.run_id,
        status,
    )


@pytest.mark.asyncio
async def test_workflows_command_lists_owner_runs_and_room_saved_workflows(tool_stack: WorkflowStack) -> None:
    """`!workflows` prints the requester's runs here and saved workflows of workflow-enabled room agents."""
    workspace = tool_stack.context.agent_workspace_root(create=True)
    save_source(
        workspace,
        "triage",
        """\"\"\"Triage incoming issues.\"\"\"
ARGS = {"repo": "Repository slug"}
def main(args):
    return args
""",
    )
    secret_title = "Deploy password=example-only " + "a" * 100
    own = json.loads(
        await tool_stack.call(
            "workflow_write",
            action="start",
            source="def main(args):\n    return 1\n",
            title=secret_title,
        ),
    )
    await tool_stack.until(lambda: tool_stack.store.get_run(own["run_id"]).state is WorkflowRunState.RUNNING)
    other_user = replace(tool_stack.context, requester_id="@bob:example.test")
    other = json.loads(
        await tool_stack.call(
            "workflow_write",
            action="start",
            context=other_user,
            source="def main(args):\n    return 2\n",
            title="Bob run",
        ),
    )
    await tool_stack.until(lambda: tool_stack.store.get_run(other["run_id"]).state is WorkflowRunState.RUNNING)

    agent_mid = entity_ids(tool_stack.context.config, tool_stack.context.runtime_paths)["watcher"]

    async def candidates(_room: object, _requester: str) -> list[object]:
        return [agent_mid]

    ctx = SimpleNamespace(
        workflow_engine=tool_stack.engine,
        config=tool_stack.context.config,
        runtime_paths=tool_stack.context.runtime_paths,
        responder_candidates_for_room=candidates,
    )
    room = SimpleNamespace(room_id=tool_stack.context.room_id)

    reply = await _workflows_command(
        ctx,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        tool_stack.context.requester_id,
        tool_stack.context.resolved_thread_id,
    )
    assert f"- watcher: `{own['run_id']}`" in reply
    assert "example-only" not in reply
    assert "***redacted***" in reply
    assert "a" * 80 not in reply
    assert other["run_id"] not in reply
    assert "- watcher: `triage`: Triage incoming issues. (args: `repo`)" in reply


@pytest.mark.asyncio
async def test_workflow_listings_and_source_reads_preserve_workspace_symlinks(tool_stack: WorkflowStack) -> None:
    """Listing workflows and reading saved workflow sources must not reconcile or unlink workspace symlinks."""
    workspace = tool_stack.context.agent_workspace_root(create=True)
    save_source(
        workspace,
        "triage",
        b'"""Triage incoming issues."""\ndef main(args):\n    return 1\n',
    )
    notes = workspace / "notes"
    notes.mkdir()
    knowledge_dir = workspace / "knowledge"
    knowledge_dir.mkdir(exist_ok=True)
    shortcut = knowledge_dir / "current"
    shortcut.symlink_to("../notes")

    agent_mid = entity_ids(tool_stack.context.config, tool_stack.context.runtime_paths)["watcher"]

    async def candidates(_room: object, _requester: str) -> list[object]:
        return [agent_mid]

    ctx = SimpleNamespace(
        workflow_engine=tool_stack.engine,
        config=tool_stack.context.config,
        runtime_paths=tool_stack.context.runtime_paths,
        responder_candidates_for_room=candidates,
    )
    room = SimpleNamespace(room_id=tool_stack.context.room_id)

    reply = await _workflows_command(
        ctx,  # type: ignore[arg-type]
        room,  # type: ignore[arg-type]
        tool_stack.context.requester_id,
        tool_stack.context.resolved_thread_id,
    )
    assert "- watcher: `triage`" in reply
    assert shortcut.is_symlink()
    assert str(shortcut.readlink()) == "../notes"

    listed = json.loads(await tool_stack.call("workflow_read", action="list"))
    assert [item["name"] for item in listed["saved"]] == ["triage"]
    assert shortcut.is_symlink()
    assert str(shortcut.readlink()) == "../notes"

    raw = await nodes_module.resolve_source(tool_stack.engine, tool_stack.context, {"name": "triage"})
    assert b"Triage incoming issues." in raw
    assert shortcut.is_symlink()
    assert str(shortcut.readlink()) == "../notes"


def test_workflow_can_be_explicitly_configured_as_a_standalone_toolkit(tmp_path: Path) -> None:
    """Explicit workflow authorship does not require shell or script."""
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {"planner": {"display_name": "Planner", "tools": ["workflow"]}},
        },
        test_runtime_paths(tmp_path),
    )
    assert config.agents["planner"].tool_names == ["workflow"]
    assert builtin_tool_registry().entries["workflow"].executes_code

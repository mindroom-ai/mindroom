"""Workflow session forks replay typed tool history without executing it again."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

import mindroom.workflow as sdk
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.models import CompactionConfig, ModelConfig, ModelPricing
from mindroom.delegation.background import delegation_child
from mindroom.delegation.state import child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.history.storage import update_pruned_tool_outputs
from mindroom.session_storage.store import delete_runs_in_transaction
from mindroom.workflow_runs.store import WorkflowRunStoreError
from tests.fakes.scripted_model import Await, answer, calls, tool_call, usage
from tests.fakes.summary_model import summary_model
from tests.minimal_agent_fixtures import agent_cli_api, install_scripted_shell  # noqa: F401 - shared fixture
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_mocks import install_model_providers
from tests.workflow_helpers import FakeWorkflowGateway, NodeFailed, completed, sdk_env, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path
    from typing import Any

    from mindroom.llm.provider import ModelRequest
    from mindroom.workflow_runs.models import WorkflowNode
    from tests.workflow_helpers import WorkflowStack


def _ask(session: str, turn: int, message: str) -> dict[str, object]:
    return {"session": session, "turn": turn, "message": message}


def _fork(session: str, turn: int, name: str) -> dict[str, object]:
    return {"fork": session, "turn": turn, "name": name}


def _assert_history(
    request: ModelRequest,
    original_call: dict[str, Any],
    sentinel: str,
    latest: str,
    *absent: str,
) -> None:
    messages = request.messages
    replayed_calls = [call for message in messages for call in message.tool_calls or ()]
    assert replayed_calls == [original_call]
    results = [message for message in messages if message.role == "tool"]
    assert [(message.tool_call_id, message.content) for message in results] == [("original-call", sentinel)]
    text = "\n".join(str(message.content) for message in messages if message.role in ("user", "assistant"))
    assert all(wanted in text for wanted in ("Investigate", "Done investigating", latest))
    assert "Earlier conversation:" not in text
    assert not any(value in text for value in absent)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
@pytest.mark.parametrize("minimal", [False, True], ids=["standard", "minimal"])
async def test_forks_replay_tool_messages_and_continue_independently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    minimal: bool,
) -> None:
    """A tool-only fact reaches both provider requests; later parent and sibling facts do not."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        try:
            sentinel = "invented-cobalt-6038"
            stack.counting_tool.answers.append(sentinel)

            async def invented_result(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
                stack.counting_tool.calls += 1
                return sentinel

            if minimal:
                install_scripted_shell(monkeypatch, invented_result)
            original_call = (
                tool_call("bash", "original-call", command="invented-test-result")
                if minimal
                else tool_call("answer", "original-call")
            )
            model = stack.child_script(
                calls(original_call, metrics=usage(10, 1)),
                answer("Done investigating", usage(11, 1)),
                answer("parent-private-answer", usage(12, 1)),
                answer("first-branch-result", usage(13, 1)),
                answer("second-branch-result", usage(14, 1)),
                answer("followup-result", usage(15, 1)),
            )
            await stack.result("@0", "session", {"name": "researcher", "minimal": minimal})
            assert await stack.result("@1", "turn", _ask("@0", 1, "Investigate")) == "Done investigating"
            assert [(m.tool_call_id, m.content) for m in model.requests[1].messages if m.role == "tool"] == [
                ("original-call", sentinel),
            ]
            await stack.result("@2", "session", _fork("@0", 1, "branch-a"))
            await stack.result("@3", "session", _fork("@0", 1, "branch-b"))
            assert len(model.requests) == 2
            await stack.result("@4", "turn", _ask("@0", 2, "parent-private-prompt"))
            alpha_answer, beta_answer = await asyncio.gather(
                stack.result("@5", "turn", _ask("@2", 1, "branch-alpha-prompt")),
                stack.result("@6", "turn", _ask("@3", 1, "branch-beta-prompt")),
            )
            assert {alpha_answer, beta_answer} == {"first-branch-result", "second-branch-result"}
            await stack.result("@7", "turn", _ask("@2", 2, "alpha-followup-prompt"))

            for request in model.requests[3:5]:
                if "branch-alpha-prompt" in str(request.messages[-1].content):
                    own, sibling = "branch-alpha-prompt", "branch-beta-prompt"
                else:
                    own, sibling = "branch-beta-prompt", "branch-alpha-prompt"
                _assert_history(request, original_call, sentinel, own, sibling, "parent-private")
            _assert_history(
                model.requests[-1],
                original_call,
                sentinel,
                "alpha-followup-prompt",
                "branch-beta-prompt",
                "parent-private",
            )
            followup_answers = [
                message.content
                for message in model.requests[-1].messages
                if message.role == "assistant" and not message.tool_calls
            ]
            assert followup_answers == ["Done investigating", alpha_answer]
            assert any("branch-alpha-prompt" in str(message.content) for message in model.requests[-1].messages)
            parent, a, b, followup = (delegation_child(stack.node_job(key)) for key in ("@1", "@5", "@6", "@7"))
            assert len({child.subagent_id for child in (parent, a, b)}) == 3
            assert len({child.session_id for child in (parent, a, b)}) == 3
            assert (a.session_id, a.subagent_id) == (followup.session_id, followup.subagent_id)
            assert stack.counting_tool.calls == 1
            storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(a))
            seeded, *_asked = storage.list_runs(a.session_id)
            assert seeded.run_id != parent.run_id
            assert not seeded.tools
            assert not seeded.provider_calls
            totals = stack.store.usage_summary(stack.run_id).totals
            assert (totals["input_tokens"], totals["output_tokens"]) == (75, 6)
        finally:
            await stack.close()


@pytest_asyncio.fixture
async def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Start the workflow owner with real stores, jobs, and delegation."""
    with workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        try:
            yield stack
        finally:
            await stack.close()


def _node(stack: WorkflowStack, key: str) -> WorkflowNode:
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    return node


def _users(request: ModelRequest) -> list[str]:
    return [
        str(message.content) for message in request.messages if message.role == "user" and not message.is_turn_context
    ]


@pytest.mark.asyncio
async def test_fork_of_empty_fork_stays_empty(stack: WorkflowStack) -> None:
    """A nested cut before either first ask inherits options, not the turns its ancestors make later."""
    model = stack.child_script(answer("root only"), answer("first branch only"), answer("nested"))
    await stack.result(
        "@0",
        "session",
        {"name": "root", "system": "Be brief.", "max_cost_usd": 1, "output_path": "root.txt"},
    )
    await stack.result("@1", "session", _fork("@0", 0, "a"))
    await stack.result("@2", "session", _fork("@1", 0, "b"))
    assert not model.requests
    for key, session, text in (("@3", "@0", "root"), ("@4", "@1", "first branch"), ("@5", "@2", "nested")):
        await stack.result(key, "turn", _ask(session, 1, text))
    assert len(_users(model.requests[-1])) == 1
    assert "nested" in _users(model.requests[-1])[0]
    child = delegation_child(stack.node_job("@5"))
    assert child.persona is not None
    assert child.persona.system_prompt == "Be brief."
    assert child.max_cost_usd == 1
    (output,) = stack.tmp_path.rglob("root.txt")
    assert output.read_text() == "root only"


@pytest.mark.asyncio
async def test_fork_rejects_busy_unknown_stale_and_untrusted_source(stack: WorkflowStack) -> None:
    """Registration cannot enter a live turn, read a foreign identity, or inject its own options."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        entered.set()
        await release.wait()

    stack.child_script((Await(hold), *answer("complete")))
    await stack.result("@0", "session", {"name": "root"})
    pending = await stack.submit("@1", "turn", _ask("@0", 1, "run"))
    try:
        await asyncio.wait_for(entered.wait(), SETTLE_TIMEOUT_SECONDS)
        with pytest.raises(WorkflowRunStoreError, match="already in a turn"):
            await stack.result("@2", "session", _fork("@0", 1, "busy"))
    finally:
        release.set()
    assert (await stack.settled(pending)).result == "complete"
    for args, diagnostic in (
        (_fork("@99", 0, "missing"), "unknown or stale"),
        (_fork("@0", 0, "stale"), "stale session turn boundary"),
        (_fork("@0", 2, "unsettled"), "settled turn history"),
        (_fork("@0", 1, "root"), "different name"),
        (_fork("@0", 1, "forged") | {"session_id": "foreign", "tools": ["shell"]}, "settled turn number"),
    ):
        with pytest.raises(WorkflowRunStoreError, match=diagnostic):
            await stack.result("@2", "session", args)


@pytest.mark.asyncio
async def test_removed_history_cannot_be_seeded_after_registration(stack: WorkflowStack) -> None:
    """Removing the actual replay row prevents both a new cut and using an already registered cut."""
    model = stack.child_script(answer("summary"))
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", _ask("@0", 1, "find a fact"))
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    child = delegation_child(stack.node_job("@1"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(child))
    with storage.transaction(write=True, session_id=child.session_id) as conn:
        assert delete_runs_in_transaction(conn, storage.names, [child.run_id], session_id=child.session_id) == {
            child.run_id,
        }
    with pytest.raises(WorkflowRunStoreError, match="exact session history is unavailable"):
        await stack.result("@3", "session", _fork("@0", 1, "other"))
    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@4", "turn", _ask("@2", 1, "what was it?"))
    assert len(model.requests) == 1
    assert _node(stack, "@4").handle is None


@pytest.mark.asyncio
async def test_nested_fork_rejects_pruning_in_the_branch_copy(stack: WorkflowStack) -> None:
    """The original result still exists, but the immediate source no longer replays it in full."""
    sentinel = "invented-violet-9105"
    stack.counting_tool.answers.append(sentinel)
    call = tool_call("answer", "original-call")
    model = stack.child_script(calls(call), answer("Done investigating"), answer("branch answer"))
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", _ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    await stack.result("@3", "turn", _ask("@2", 1, "branch question"))
    _assert_history(model.requests[-1], call, sentinel, "branch question")
    await stack.result("@4", "session", _fork("@2", 1, "registered-before-prune"))
    child = delegation_child(stack.node_job("@3"))
    storage = open_child_storage(stack.context.config, stack.context.runtime_paths, child_execution_identity(child))
    session = storage.load_session(child.session_id)
    assert session is not None
    inherited = next(message for message in session.runs[0].messages if message.role == "tool")
    assert inherited.content == sentinel
    assert update_pruned_tool_outputs(storage, session=session, add_ids=[inherited.id])

    with pytest.raises(WorkflowRunStoreError, match="exact session history is unavailable"):
        await stack.result("@5", "session", _fork("@2", 1, "registered-after-prune"))
    with pytest.raises(NodeFailed, match="exact session history is unavailable"):
        await stack.result("@6", "turn", _ask("@4", 1, "extend nested branch"))
    # This was a branch-local prune: the original can still be forked.
    await stack.result("@7", "session", _fork("@0", 1, "other"))
    assert len(model.requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["transitive", "budget"])
async def test_fork_rejects_changed_fallback_destination(stack: WorkflowStack, route: str) -> None:
    """An unchanged requested alias does not authorize a replacement endpoint in either fallback chain."""
    config = stack.context.config
    primary = config.models["default"]
    config.models["backup"] = primary.model_copy(update={"host": "https://original.example.test"})
    if route == "budget":
        primary.pricing = ModelPricing(input=1, output=1)
        config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="backup")
    else:
        primary.fallbacks = ["intermediate"]
        config.models["intermediate"] = primary.model_copy(update={"fallbacks": ["backup"]})
    model = stack.child_script(answer("first finding"), answer("must not run"))
    await stack.result("@0", "session", {"name": "root", "model": "default"})
    await stack.result("@1", "turn", _ask("@0", 1, "investigate"))
    if route == "budget":
        assert delegation_child(stack.node_job("@1")).model_name == "backup"
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    live = config.model_copy(deep=True)
    live.models["backup"].host = "https://replacement.example.test"
    stack.context = replace(stack.context, config_provider=lambda: live)

    with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
        await stack.result("@3", "turn", _ask("@2", 1, "extend"))
    assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [None, "summary", "summary-backup", "mid-turn"])
async def test_fork_compaction_uses_only_pinned_destinations(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    changed: str | None,
) -> None:
    """The first branch ask can compact inherited history only on the pinned routes."""
    config = stack.context.config
    config.models["default"] = ModelConfig(provider="openai", id="child-model", context_window=12_000)
    config.models["summary"] = ModelConfig(
        provider="openai",
        id="summary-model",
        context_window=16_000,
        fallbacks=["summary-backup"],
    )
    config.models["summary-backup"] = ModelConfig(provider="openai", id="backup-model", context_window=16_000)
    config.defaults.compaction = CompactionConfig(model="summary", replay_window_tokens=4_000, reserve_tokens=0)
    summary = summary_model("Condensed finding", default=None)
    install_model_providers(monkeypatch, {"summary": summary})
    live = config
    stack.context = replace(stack.context, config_provider=lambda: live)

    def replace_route(route: str) -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.models[route].host = "https://replacement.example.test"

    async def reload_if_needed() -> None:
        if changed == "mid-turn":
            replace_route("summary")

    sentinel = "invented-saffron-2937"
    stack.counting_tool.answers.extend([sentinel, "More details"])
    large_step = calls(tool_call("answer", "branch-finding"), content="Report entry. " * 1_250)
    model = stack.child_script(
        calls(tool_call("answer", "finding")),
        answer("Investigated"),
        [Await(reload_if_needed), *large_step],
        answer("Extended"),
    )
    await stack.result("@0", "session", {"name": "root"})
    await stack.result("@1", "turn", _ask("@0", 1, "Investigate"))
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    assert not summary.requests
    branch_ask = _ask("@2", 1, "Extend the finding")
    if changed is None:
        assert await stack.result("@3", "turn", branch_ask) == "Extended"
        (fold,) = summary.requests
        assert any(sentinel in message.get_content_string() for message in fold.messages)
    elif changed == "mid-turn":
        # A failed fold can still leave a viable request on the turn's already-bound chat route.
        assert await stack.result("@3", "turn", branch_ask) == "Extended"
        assert not summary.requests
        assert any(message.role == "tool" and message.content == sentinel for message in model.requests[-1].messages)
    else:
        replace_route(changed)
        with pytest.raises(NodeFailed, match="model, persona, tools or worker policy changed"):
            await stack.result("@3", "turn", branch_ask)
        assert not summary.requests
        assert len(model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_model", [True, False], ids=["revoked-model", "widened-tools"])
async def test_fork_reauthorizes_before_a_child_can_start(stack: WorkflowStack, revoke_model: bool) -> None:
    """A stale fork cannot send history on a now-forbidden model or under widened tool policy."""
    model = stack.child_script(answer("condition found"))
    await stack.result("@0", "session", {"name": "root", "model": "default"})
    await stack.result("@1", "turn", _ask("@0", 1, "investigate"))
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    live = stack.context.config.model_copy(deep=True)
    caller = live.agents[stack.context.agent_name]
    if revoke_model:
        live.models["alternate"] = live.models["default"]
        caller.allowed_subagent_models = ["alternate"]
    else:
        caller.tools = [*caller.tools, "thread_model"]
    stack.context = replace(stack.context, config_provider=lambda: live)
    diagnostic = "model is not allowed" if revoke_model else "tools or worker policy changed"
    with pytest.raises(NodeFailed, match=diagnostic):
        await stack.result("@3", "turn", _ask("@2", 1, "extend"))
    assert len(model.requests) == 1
    assert _node(stack, "@3").handle is None


@pytest.mark.asyncio
async def test_cut_survives_restart_and_changed_branch_turn_with_corrections(stack: WorkflowStack) -> None:
    """The cut and schema repair survive a restart; a changed branch turn gets a fresh exact prefix."""
    parent_turn = _ask("@0", 1, "parent question") | {"schema": {"type": "boolean"}}
    stack.child_script(answer("invalid answer"), answer("true"), answer("first response"), answer("discard me"))
    await stack.result("@0", "session", {"name": "root"})
    assert await stack.result("@1", "turn", parent_turn) is True
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    await stack.restart(kill=True)
    assert await stack.recover() == [stack.run_id]
    for key, kind, args in (
        ("@0", "session", {"name": "root"}),
        ("@1", "turn", parent_turn),
        ("@2", "session", _fork("@0", 1, "branch")),
    ):
        assert (await stack.submit(key, kind, args)).cached
    await stack.result("@3", "turn", _ask("@2", 1, "branch question"))
    await stack.result("@4", "turn", _ask("@2", 2, "discarded question"))
    old = delegation_child(stack.node_job("@4"))
    await stack.finish_attempt("first attempt")
    await stack.restart()
    await stack.resume(stack.run_id, source="def main(args): return 2")
    model = stack.child_script(answer("new response"), answer("nested response"))
    for key, kind, args in (
        ("@0", "session", {"name": "root"}),
        ("@1", "turn", parent_turn),
        ("@2", "session", _fork("@0", 1, "branch")),
        ("@3", "turn", _ask("@2", 1, "branch question")),
    ):
        assert (await stack.submit(key, kind, args)).cached
    await stack.result("@4", "turn", _ask("@2", 2, "changed question"))
    assert delegation_child(stack.node_job("@4")).session_id != old.session_id
    await stack.result("@5", "session", _fork("@2", 2, "nested"))
    await stack.result("@6", "turn", _ask("@5", 1, "nested question"))
    for request in model.requests:
        users = "\n".join(_users(request))
        assert all(
            piece in users
            for piece in ("parent question", "Your answer did not match", "branch question", "changed question")
        )
        assert "discarded question" not in users
        assert [m.content for m in request.messages if m.role == "assistant"][:3] == [
            "invalid answer",
            "true",
            "first response",
        ]


@pytest.mark.asyncio
async def test_fork_lineage_changes_for_new_parent_generation_but_not_later_turns(stack: WorkflowStack) -> None:
    """An unchanged wire call cannot reuse a cut made from a different source generation."""

    async def register_and_ask_parent(later: str) -> bool:
        await stack.result("@0", "session", {"name": "root"})
        await stack.result("@1", "turn", _ask("@0", 1, "the source"))
        registered = await stack.submit("@2", "session", _fork("@0", 1, "branch"))
        await stack.result("@3", "turn", _ask("@0", 2, later))
        return registered.cached

    stack.child_script(answer("first finding"), answer("later"))
    assert not await register_and_ask_parent("old later question")
    await stack.finish_attempt("round one")
    await stack.resume(stack.run_id, source="def main(args): return 2")
    with pytest.raises(WorkflowRunStoreError, match="unknown or stale session"):
        await stack.result("@6", "session", _fork("@0", 0, "not a current source"))
    with pytest.raises(WorkflowRunStoreError, match="registered in the current workflow attempt"):
        await stack.result("@6", "turn", _ask("@2", 1, "not a current branch"))
    stack.child_script(answer("new later"))
    assert await register_and_ask_parent("changed later question")
    assert _node(stack, "@2").generation == 1
    saved = _node(stack, "@2")
    await stack.finish_attempt("round two")
    await stack.resume(stack.run_id, rerun=["n2"])
    model = stack.child_script(answer("second finding"), answer("parent only"), answer("branch answer"))
    assert not await register_and_ask_parent("changed later question")
    updated = _node(stack, "@2")
    assert (updated.generation, updated.wire_digest) == (2, saved.wire_digest)
    assert updated.digest != saved.digest
    await stack.result("@4", "turn", _ask("@2", 1, "branch question"))
    history = [m.content for m in model.requests[-1].messages if m.role == "assistant"]
    assert history == ["second finding"]


@pytest.mark.asyncio
async def test_fork_preserves_run_boundaries_for_history_limits(stack: WorkflowStack) -> None:
    """The latest-run window keeps the parent's correction, not its whole flattened transcript."""
    stack.context.config.defaults.num_history_runs = 1
    model = stack.child_script(answer("unparseable"), answer("true"), answer("branch answer"))
    await stack.result("@0", "session", {"name": "root"})
    assert await stack.result("@1", "turn", _ask("@0", 1, "original question") | {"schema": {"type": "boolean"}})
    await stack.result("@2", "session", _fork("@0", 1, "branch"))
    await stack.result("@3", "turn", _ask("@2", 1, "branch question"))
    users = "\n".join(_users(model.requests[-1]))
    assert "Your answer did not match" in users
    assert "original question" not in users
    assert [m.content for m in model.requests[-1].messages if m.role == "assistant"] == ["true"]


def test_sdk_fork_uses_its_own_registration_and_turn_counter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fork sends only its source and cut, and its own first turn starts at one."""
    with FakeWorkflowGateway(tmp_path / "capability") as gateway:
        sdk_env(monkeypatch, gateway)
        monkeypatch.setattr(sdk._local, "lane", sdk._Lane(""), raising=False)
        gateway.respond = lambda _request: completed("ok")
        parent = sdk.spawn("researcher", model="fast", output_path="parent.txt")
        parent.ask("investigate")
        a = parent.fork()
        b = a.fork("review")
        parent.ask("parent only")
        sdk.parallel([lambda: a.ask("A"), lambda: b.ask("B")])
    registrations = [(node["key"], node["args"]) for node in gateway.nodes if node["kind"] == "session"]
    assert registrations[1:] == [
        ("@2", {"fork": "@0", "turn": 1, "name": "researcher-fork-@2"}),
        ("@3", {"fork": "@2", "turn": 0, "name": "review"}),
    ]
    asks = [(node["args"]["session"], node["args"]["turn"]) for node in gateway.nodes if node["kind"] == "turn"]
    assert sorted(asks) == [("@0", 1), ("@0", 2), ("@2", 1), ("@3", 1)]

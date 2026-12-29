"""Forks send the copied turns, not a transcript or another run of the source tools."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.models import ModelConfig, ReasoningConfig
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.delegation.lifecycle import prepare_child_turn
from mindroom.delegation.sessions import load_subagent, reserve_subagent_turn, update_subagent_turn
from mindroom.delegation.state import DelegationTerminalStatus, SubagentPersona, child_execution_identity
from mindroom.delegation.storage import open_child_storage
from mindroom.history.run_checkpoint import INTERRUPTED_CALL_RESULT, recover_interrupted_run
from mindroom.history.storage import append_compaction_chunk, read_chunk_basis, update_pruned_tool_outputs
from mindroom.llm.media import Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.delegation_helpers import (
    ReportTools,
    ScriptedAgents,
    _delegate_runtime_context,
    _runtime_paths,
    default_delegation_executor,
    direct_failure_text,
    inline_delegation_config,
    registered_report_tool,
    subagent_id_from_result,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import agent_cli_api  # noqa: F401 - the fixture starts the minimal CLI endpoint
from tests.test_delegation_direct_audit import _identity
from tests.test_delegation_minimal_mode import _live_context
from tests.tool_job_helpers import DelegatingLeader, answer_of

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.session_storage.store import ConversationStore
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@dataclass
class _ForkTools:
    config: Config
    paths: RuntimePaths
    owner: ToolExecutionIdentity
    context: ToolRuntimeContext
    tools: DelegateTools

    async def child(self, subagent_id: str) -> DelegationChild:
        return await load_subagent(subagent_id, owner=self.owner, config=self.config, runtime_paths=self.paths, depth=0)

    async def reserve_source(
        self,
        status: DelegationTerminalStatus = "completed",
        *,
        agent_name: str = "worker",
        dedicated: bool = False,
        sandbox: WorkerSandboxConfig | None = None,
    ) -> DelegationChild:
        source = prepare_child_turn(
            "leader",
            agent_name,
            "Source",
            owner=self.owner,
            config=self.config,
            runtime_paths=self.paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode="standard",
            previous=None,
            persona=None,
            dedicated_worker=dedicated,
            worker_resource_profile="large" if dedicated else None,
            worker_sandbox=sandbox,
        )
        source.status = status
        await reserve_subagent_turn(source, owner=self.owner, runtime_paths=self.paths)
        return source

    def storage(self, child: DelegationChild) -> ConversationStore:
        return open_child_storage(self.config, self.paths, child_execution_identity(child))


@pytest.fixture
def fork_tools(tmp_path: Path) -> Iterator[_ForkTools]:
    """Allow two provider routes and keep a third model out of the allowlist."""
    config = inline_delegation_config(
        {
            "leader": AgentConfig(
                display_name="Leader",
                delegate_to=["leader", "worker"],
                allowed_subagent_models=["default", "other"],
            ),
            "worker": AgentConfig(display_name="Worker", tools=["report"]),
        },
        models={
            "default": ModelConfig(provider="openai", id="source-model"),
            "other": ModelConfig(
                provider="anthropic",
                id="branch-model",
                reasoning=ReasoningConfig(levels=["high"], default="high"),
            ),
            "blocked": ModelConfig(provider="openai", id="unavailable-model"),
        },
    )
    paths = _runtime_paths(tmp_path)
    with registered_report_tool():
        entity_ids(config, paths)
        context = _delegate_runtime_context(config, paths, execution_identity=_identity())
        owner = context.execution_identity
        tools = DelegateTools(
            "leader",
            paths,
            config,
            tmp_path,
            owner,
            delegation_executor=default_delegation_executor(),
        )
        yield _ForkTools(config, paths, owner, context, tools)


@pytest.mark.asyncio
@pytest.mark.parametrize("through_loop", [False, True], ids=["direct-tool", "inline-turn"])
async def test_fork_copies_completed_turns_without_running_their_tools(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
    through_loop: bool,
) -> None:
    """The new model sees paired tool messages from the cut, while the source and other branch stay unchanged."""
    f = fork_tools
    worker = ScriptedModel(
        [calls(tool_call("write_report", "research")), answer("First finding"), answer("Second finding")],
    )
    branch = ScriptedModel([answer("Earlier branch"), answer("Latest branch"), answer("Followed the branch")])
    agents = ScriptedAgents({"worker": worker, "other@high": branch, "leader": ScriptedModel([])})
    agents.install(monkeypatch)
    leader = DelegatingLeader(f.config, f.paths, f.owner, agents)

    async def fork(task: str, turn: int | None) -> str:
        args = {"task": task, "agent_name": "worker", "fork_of": source_id[:8], "model": "other@high", "at_turn": turn}
        if through_loop:
            reply = await leader.reply(calls(tool_call("run_subagent", task, **args)), answer("Parent"), run_id=task)
            return subagent_id_from_result(answer_of(reply, task).content)
        return subagent_id_from_result(
            await f.tools.run_subagent(
                task,
                agent_name="worker",
                fork_of=source_id[:8],
                model="other@high",
                at_turn=turn,
            ),
        )

    with tool_runtime_context(f.context):
        source_id = subagent_id_from_result(await f.tools.run_subagent("Investigate", agent_name="worker"))
        assert "Second finding" in str(await f.tools.continue_subagent(source_id, "Check another lead"))
        source = await f.child(source_id)
        before = f.storage(source).list_runs(source.session_id)
        early_id, latest_id = await fork("early", 1), await fork("latest", None)
        assert "Followed the branch" in str(await f.tools.continue_subagent(early_id, "Check this"))
        early, latest = await f.child(early_id), await f.child(latest_id)
        assert f.storage(source).list_runs(source.session_id) == before
    assert ReportTools.written == ["written"]
    assert len({source.session_id, early.session_id, latest.session_id}) == 3
    assert [(c.forked_from_subagent_id, c.forked_at_turn, c.requested_model_name) for c in (early, latest)] == [
        (source_id, 1, "other@high"),
        (source_id, 2, "other@high"),
    ]
    for request in branch.requests:
        assert [(m.tool_call_id, m.content) for m in request.messages if m.role == "tool"] == [
            ("research", "report written"),
        ]
    assert [[m.content for m in r.messages if m.role == "assistant" and not m.tool_calls] for r in branch.requests] == [
        ["First finding"],
        ["First finding", "Second finding"],
        ["First finding", "Earlier branch"],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("damage", "diagnostic"),
    [
        ("missing", "unavailable"),
        ("cancelled", "no completed turns"),
        ("summary", "compacted"),
        ("inline", "compacted messages"),
        ("pruned", "pruned tool output"),
        ("native", "native checkpoint"),
        ("unpaired", "unpaired tool calls"),
        ("media", "missing media"),
    ],
)
async def test_fork_refuses_incomplete_history_before_creating_a_child(
    fork_tools: _ForkTools,
    damage: str,
    diagnostic: str,
) -> None:
    """None of these replay views is a complete source for a new session."""
    f = fork_tools
    source = await f.reserve_source("cancelled" if damage == "cancelled" else "completed")
    if damage != "missing":
        message = Message(role="assistant", content="Evidence")
        if damage == "inline":
            message.meta = MessageMeta(compaction_summary="run")
        if damage == "native":
            message.provider_data = {AFTER_CHECKPOINT_KEY: {}}
        if damage == "unpaired":
            message.tool_calls = [tool_call("write_report", "missing-result", text="one")]
        if damage == "media":
            message.images = [Image(url="https://example.invalid/image.png")]
        session = ConversationSession(session_id=source.session_id, kind="agent", owner_id="worker")
        run = RunRecord(
            run_id=source.run_id,
            session_id=source.session_id,
            agent_id="worker",
            user_id=f.owner.requester_id,
            status=RunStatus.cancelled if damage == "cancelled" else RunStatus.completed,
            messages=[message],
        )
        storage = f.storage(source)
        storage.save_run(session, run, record_usage=False)
        if damage == "pruned":
            assert update_pruned_tool_outputs(storage, session=session, add_ids=[message.id])
        if damage == "summary":
            basis = read_chunk_basis(storage, session, [run], previous_summary=None)
            assert basis is not None
            assert append_compaction_chunk(
                storage,
                session=session,
                basis=basis,
                included_run_ids=[run.run_id],
                summary="Short",
            )
    with tool_runtime_context(f.context):
        assert diagnostic in direct_failure_text(
            await f.tools.run_subagent("Branch", agent_name="worker", fork_of=source.subagent_id),
        )
    assert list((f.paths.storage_root / "subagent_sessions").glob("*.json")) == [
        f.paths.storage_root / "subagent_sessions" / f"{source.subagent_id}.json",
    ]


@pytest.mark.asyncio
async def test_fork_of_fork_keeps_multi_run_turn_boundaries_and_model_provenance(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovered work counts as a turn, while both legs of the first turn stay in one cut."""
    f = fork_tools
    source = await f.reserve_source("cancelled")
    session = ConversationSession(session_id=source.session_id, kind="agent", owner_id="worker")
    storage = f.storage(source)
    provenance = ModelProvenance(provider="openai", model_id="source-model")
    first = RunRecord(
        run_id="before-switch",
        session_id=source.session_id,
        agent_id="worker",
        user_id=f.owner.requester_id,
        status=RunStatus.completed,
        messages=[Message(role="assistant", content="First leg", meta=MessageMeta(model=provenance))],
    )
    second = replace(
        first,
        run_id="after-switch",
        metadata={CONTINUED_RUNS_METADATA_KEY: [first.run_id]},
        messages=[Message(role="assistant", content="Second leg")],
    )
    cancelled = replace(
        first,
        run_id=source.run_id,
        status=RunStatus.cancelled,
        messages=[Message(role="assistant", tool_calls=[tool_call("write_report", "interrupted")])],
    )
    for run in (first, second, cancelled):
        storage.save_run(session, run, record_usage=False)
    assert recover_interrupted_run(storage, session, cancelled)
    model = ScriptedModel([answer("First fork"), answer("Nested fork")])
    providers = ScriptedAgents({"other@high": model})
    providers.install(monkeypatch)
    with tool_runtime_context(f.context):
        branch = subagent_id_from_result(
            await f.tools.run_subagent(
                "Branch",
                agent_name="worker",
                fork_of=source.subagent_id,
                at_turn=2,
                model="other@high",
            ),
        )
        nested = await f.tools.run_subagent("Nested", agent_name="worker", fork_of=branch, at_turn=1)
        child = await f.child(subagent_id_from_result(nested))
    assert providers.built_models == ["other@high", "other@high"]
    branched, nested_request = model.requests
    assert [(m.tool_call_id, m.content) for m in branched.messages if m.role == "tool"] == [
        ("interrupted", INTERRUPTED_CALL_RESULT),
    ]
    assert not any(m.role == "tool" for m in nested_request.messages)
    assert [m.content for m in nested_request.messages if m.role == "assistant"] == ["First leg", "Second leg"]
    seeded, *_ = f.storage(child).list_runs(child.session_id)
    assert seeded.messages[0].meta.model == provenance
    assert seeded.run_id != first.run_id
    assert seeded.metadata is None


@pytest.mark.asyncio
async def test_bad_fork_arguments_and_other_conversations_do_not_start_a_child(
    fork_tools: _ForkTools,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source handle is not permission to choose another agent, model, or unavailable cut."""
    f = fork_tools
    model = ScriptedModel([answer("Source ready")])
    ScriptedAgents({"worker": model}).install(monkeypatch)
    with tool_runtime_context(f.context):
        source = subagent_id_from_result(await f.tools.run_subagent("Source", agent_name="worker"))
        for result, diagnostic in (
            (await f.tools.run_subagent("Fork", at_turn=1), "requires fork_of"),
            (await f.tools.run_subagent("Fork", fork_of=source, at_turn=0), "positive integer"),
            (
                await f.tools.run_subagent("Fork", agent_name="worker", fork_of=source, at_turn=2),
                "only 1 completed turn",
            ),
            (
                await f.tools.run_subagent("Fork", agent_name="worker", fork_of=source, model="blocked"),
                "model is not allowed",
            ),
            (await f.tools.run_subagent("Fork", fork_of=source, agent_name="leader"), 'pass agent_name="worker"'),
        ):
            assert diagnostic in direct_failure_text(result)
    limited = DelegateTools(
        "leader",
        f.paths,
        f.config,
        tmp_path,
        f.owner,
        persona=SubagentPersona(source_kind="inline", source_name="", system_prompt="Limited", tools=()),
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(f.context):
        assert 'pass agent_name="worker"' in direct_failure_text(await limited.run_subagent("Fork", fork_of=source))
    elsewhere = _delegate_runtime_context(
        f.config,
        f.paths,
        execution_identity=replace(f.owner, session_id="elsewhere"),
    )
    with tool_runtime_context(elsewhere):
        assert "not available in this conversation" in direct_failure_text(
            await f.tools.run_subagent("Fork", fork_of=source),
        )
    assert len(model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_authored_forks_inherit_options_but_not_permissions(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live tools and the caller's own persona cap apply even when no new persona is requested."""
    f = fork_tools
    caller = f.config.agents["leader"]
    caller.tools = ["shell", "calculator"]
    caller.dedicated_subagent_workers = True
    paths = replace(
        f.paths,
        process_env={
            **f.paths.process_env,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_API_KEY": "fake-test-key",
            "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://primary.test",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
        },
    )
    context = _delegate_runtime_context(f.config, paths, execution_identity=f.owner)
    minimal_context = _live_context(f.config, paths)
    context = replace(
        context,
        orchestrator=minimal_context.orchestrator,
        target=replace(context.target, reply_to_event_id="$parent-reply"),
        membership_turn_id="$turn",
    )
    workspace = agent_workspace_root_path(paths.storage_root, "leader")
    skill = workspace / "skills" / "notes" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: notes\ndescription: Read notes\n---\n\nReview notes.")
    model = ScriptedModel([answer("Ready")] * 5)
    ScriptedAgents({"leader": model}).install(monkeypatch)

    def toolkit(cap: SubagentPersona | None = None) -> DelegateTools:
        return DelegateTools(
            "leader",
            paths,
            f.config,
            workspace,
            f.owner,
            persona=cap,
            delegation_executor=default_delegation_executor(),
        )

    with idle_worker_cleanup_owner(), tool_runtime_context(context):
        tools = toolkit()
        source = subagent_id_from_result(
            await tools.run_subagent(
                "Read",
                minimal=True,
                system_prompt="Original role",
                tools=["shell", "calculator"],
                skills=["notes"],
                dedicated_worker=True,
                resource_profile="large",
            ),
        )
        original = await f.child(source)
        fork = await f.child(
            subagent_id_from_result(
                await tools.run_subagent(
                    "Fork",
                    fork_of=source,
                    dedicated_worker=True,
                    resource_profile="small",
                ),
            ),
        )
        assert fork.persona == original.persona
        assert fork.persona is not None
        assert fork.persona.kept_skills == ("notes",)
        assert (fork.agent_mode, fork.dedicated_worker, fork.worker_resource_profile) == ("minimal", True, "small")
        override = await f.child(
            subagent_id_from_result(
                await tools.run_subagent(
                    "Override",
                    fork_of=source,
                    minimal=False,
                    system_prompt="New role",
                    dedicated_worker=False,
                ),
            ),
        )
        assert override.agent_mode == "standard"
        assert override.persona is not None
        assert override.persona.system_prompt == "New role"
        assert (override.persona.tools, override.persona.kept_skills) == (None, None)
        unlimited = subagent_id_from_result(await tools.run_subagent("Read", system_prompt="Unrestricted tools"))
        cap = SubagentPersona(
            source_kind="inline",
            source_name="",
            system_prompt="Narrow caller",
            tools=("shell",),
            skills=("notes",),
        )
        narrow = toolkit(cap)
        assert "calculator" in direct_failure_text(
            await narrow.run_subagent("Fork", fork_of=source, dedicated_worker=False),
        )
        capped = await f.child(subagent_id_from_result(await narrow.run_subagent("Fork", fork_of=unlimited)))
        assert capped.persona is not None
        assert capped.persona.tools == ("shell",)
        caller.tools = ["shell"]
        assert "calculator" in direct_failure_text(await tools.run_subagent("Fork", fork_of=source))
    assert len(model.requests) == 5


@pytest.mark.asyncio
async def test_prompt_only_caller_does_not_author_an_unmodified_fork(
    fork_tools: _ForkTools,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forking a configured copy does not replace its prompt with the caller's."""
    f = fork_tools
    model = ScriptedModel([answer("Source"), answer("Fork")])
    ScriptedAgents({"leader": model}).install(monkeypatch)
    tools = DelegateTools(
        "leader",
        f.paths,
        f.config,
        tmp_path,
        f.owner,
        persona=SubagentPersona(source_kind="inline", source_name="", system_prompt="Caller only"),
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(f.context):
        source = await f.child(subagent_id_from_result(await tools.run_subagent("Start a configured copy")))
        fork = await f.child(subagent_id_from_result(await tools.run_subagent("Branch", fork_of=source.subagent_id)))
    assert source.persona is None
    assert fork.persona is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sandboxed", "scratch", "dedicated", "sandbox", "mount", "expected"),
    [
        (True, False, None, None, None, "refused"),
        (True, False, True, None, None, "refused"),
        (True, False, None, None, "inputs", "sandbox"),
        (True, False, None, False, None, "normal"),
        (True, False, False, None, None, "normal"),
        (True, True, True, None, None, "sandbox"),
        (False, False, None, None, None, "normal"),
        (False, False, None, False, None, "normal"),
    ],
    ids=[
        "omitted",
        "worker-only",
        "mount",
        "leave-sandbox",
        "leave-worker",
        "scratch",
        "plain-worker",
        "plain-sandbox-false",
    ],
)
async def test_fork_only_requires_explicit_sandbox_exit(
    fork_tools: _ForkTools,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sandboxed: bool,
    scratch: bool,
    dedicated: bool | None,
    sandbox: bool | None,
    mount: str | None,
    expected: str,
) -> None:
    """Use the call's normal placement without silently leaving a sandbox."""
    caller = fork_tools.config.agents["leader"]
    caller.tools = ["shell"]
    caller.worker_tools = [] if scratch else ["shell"]
    caller.worker_scope = "user_agent"
    caller.named_workers = 2
    caller.dedicated_subagent_workers = True
    scratch_env = {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.example.org"}
    paths = replace(
        fork_tools.paths,
        process_env={
            **(scratch_env if scratch else {}),
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
        },
    )
    context = _delegate_runtime_context(fork_tools.config, paths, execution_identity=fork_tools.owner)
    toolkit = DelegateTools(
        "leader",
        paths,
        fork_tools.config,
        tmp_path,
        context.execution_identity,
        delegation_executor=default_delegation_executor(),
    )
    f = replace(fork_tools, paths=paths, context=context, tools=toolkit)
    if mount is not None:
        workspace = resolve_agent_runtime("leader", f.config, paths, execution_identity=f.owner).workspace.root
        (workspace / mount).mkdir(parents=True)
    saved_sandbox = WorkerSandboxConfig() if sandboxed else None
    source = await f.reserve_source(agent_name="leader", dedicated=True, sandbox=saved_sandbox)
    store = f.storage(source)
    session = ConversationSession(session_id=source.session_id, kind="agent", owner_id="leader")
    store.save_run(
        session,
        RunRecord(
            run_id=source.run_id,
            session_id=source.session_id,
            agent_id="leader",
            user_id=f.owner.requester_id,
            status=RunStatus.completed,
            messages=[Message(role="assistant", content="Evidence")],
        ),
        record_usage=False,
    )
    model = ScriptedModel([answer("Branch")])
    ScriptedAgents({"leader": model}).install(monkeypatch)
    with idle_worker_cleanup_owner(), tool_runtime_context(context):
        result = await toolkit.run_subagent(
            "Branch",
            fork_of=source.subagent_id,
            dedicated_worker=dedicated,
            sandbox=sandbox,
            mount_dir=mount,
        )
    if expected == "refused":
        assert "it runs in a sandbox" in direct_failure_text(result)
        assert not model.requests
    else:
        child = await f.child(subagent_id_from_result(result))
        assert child.dedicated_worker is (expected == "sandbox")
        assert child.worker_sandbox == (WorkerSandboxConfig(mount) if expected == "sandbox" else None)


@pytest.mark.asyncio
async def test_fork_can_replace_a_persona_with_a_tool_the_caller_lost(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new persona can run, but inheriting the revoked tool is still refused."""
    f = fork_tools
    f.config.agents["leader"].tools = ["calculator"]
    live = f.config
    context = replace(f.context, config_provider=lambda: live)
    model = ScriptedModel([answer("Source"), answer("Replacement")])
    ScriptedAgents({"leader": model}).install(monkeypatch)
    with tool_runtime_context(context):
        source = subagent_id_from_result(
            await f.tools.run_subagent(
                "Start",
                system_prompt="Check arithmetic",
                tools=["calculator"],
            ),
        )
        live = f.config.model_copy(deep=True)
        live.agents["leader"].tools = []
        result = await f.tools.run_subagent("Branch", fork_of=source, system_prompt="Explain the conclusion")
        assert "Replacement" in str(result), result
        refused = await f.tools.run_subagent("Branch", fork_of=source)
    assert "calculator" in direct_failure_text(refused)
    assert len(model.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("fork", [True, False], ids=["fork", "follow-up"])
async def test_delegation_lookup_refuses_a_source_whose_storage_moved_since_build(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
    fork: bool,
) -> None:
    """A stale toolkit cannot copy or continue private history into a different storage scope."""
    f = fork_tools
    f.config.agents["worker"].private = AgentPrivateConfig(per="user", root="private_notes")
    live = f.config
    context = replace(f.context, config_provider=lambda: live)
    model = ScriptedModel([answer("Private evidence"), answer("Must not run")])
    ScriptedAgents({"worker": model}).install(monkeypatch)
    with tool_runtime_context(context):
        source = subagent_id_from_result(await f.tools.run_subagent("Start", agent_name="worker"))
        live = f.config.model_copy(deep=True)
        live.agents["worker"].private = None
        result = (
            await f.tools.run_subagent("Branch", agent_name="worker", fork_of=source)
            if fork
            else await f.tools.continue_subagent(source, "Follow up")
        )
    assert len(model.requests) == 1
    assert direct_failure_text(result) == "Subagent storage scope changed; start a new subagent."


@pytest.mark.asyncio
@pytest.mark.parametrize("fork", [True, False], ids=["private-fork", "shared-follow-up"])
async def test_delegated_history_keeps_its_scope_during_lookup(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
    fork: bool,
) -> None:
    """A reload after lookup begins cannot move history or run without it."""
    f = fork_tools
    private = AgentPrivateConfig(per="user", root="private_notes")
    f.config.agents["worker"].private = private if fork else None
    live = f.config
    context = replace(f.context, config_provider=lambda: live)
    model = ScriptedModel([answer("Source evidence"), answer("Must not run")])
    other = ScriptedModel([answer("Must not switch")])
    providers = ScriptedAgents({"worker": model, "other@high": other, "leader": ScriptedModel([])})
    providers.install(monkeypatch)

    def reload() -> None:
        nonlocal live
        live = f.config.model_copy(deep=True)
        live.agents["worker"].private = None if fork else private

    with tool_runtime_context(context):
        source_id = subagent_id_from_result(await f.tools.run_subagent("Start", agent_name="worker"))
        source = await f.child(source_id)
        prefix = source_id[:8]
        asyncio.get_running_loop().call_soon(reload)
        outcome = (
            await f.tools.run_subagent("Branch", agent_name="worker", fork_of=prefix)
            if fork
            else await f.tools.continue_subagent(prefix, "Next", model="other@high")
        )
        result = outcome if isinstance(outcome, str) else direct_failure_text(outcome)
    new_store = open_child_storage(live, f.paths, child_execution_identity(source))
    assert (len(model.requests) + len(other.requests), new_store.list_updated_sessions(since=0)) == (1, [])
    assert "Subagent storage scope changed; start a new subagent." in result


@pytest.mark.asyncio
async def test_running_subagent_cannot_be_forked(fork_tools: _ForkTools, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fork cannot copy an active turn's history or reserve a new handle."""
    f = fork_tools
    started, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        started.set()
        await release.wait()

    model = ScriptedModel([[Await(hold), *answer("Source answer")]])
    ScriptedAgents({"worker": model}).install(monkeypatch)
    with tool_runtime_context(f.context):
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(f.tools.run_subagent("Start", agent_name="worker"))
            try:
                await asyncio.wait_for(started.wait(), 10)
                [handle] = (f.paths.storage_root / "subagent_sessions").glob("*.json")
                result = await f.tools.run_subagent("Branch", agent_name="worker", fork_of=handle.stem)
                assert direct_failure_text(result).startswith("Subagent is busy or awaiting approval.")
                assert list(handle.parent.glob("*.json")) == [handle]
                assert len(model.requests) == 1
            finally:
                release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True], ids=["workflow-fork", "legacy-participant"])
async def test_workflow_bound_sources_cannot_be_forked(
    fork_tools: _ForkTools,
    monkeypatch: pytest.MonkeyPatch,
    legacy: bool,
) -> None:
    """A new persona cannot take history out of either workflow-owned scope."""
    f = fork_tools
    source = await f.reserve_source(agent_name="leader")
    if legacy:
        source.persona = SubagentPersona(source_kind="workflow", source_name="script", system_prompt="Participant")
        expected = "belongs to a Dynamic Workflow run"
    else:
        source.workflow_fork_policy = "saved-policy"
        expected = "Cannot continue a workflow session fork"
    await update_subagent_turn(source, f.paths)
    model = ScriptedModel([answer("Must not run")])
    ScriptedAgents({"leader": model}).install(monkeypatch)
    with tool_runtime_context(f.context):
        result = await f.tools.run_subagent("Branch", fork_of=source.subagent_id, system_prompt="New role")
    assert expected in direct_failure_text(result)
    assert not model.requests

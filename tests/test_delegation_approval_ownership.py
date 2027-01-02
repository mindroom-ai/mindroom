"""Approvals resume the exact child job, with its own tool, worker, and spending scope."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import AsyncMock

import pytest

from mindroom.approval import manager as approval_manager
from mindroom.approval.placement import scratch_approval_digest
from mindroom.attachments.storage import load_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.models import ModelConfig
from mindroom.delegation.background import delegation_child
from mindroom.delegation.recovery import read_child_run
from mindroom.delegation.state import child_execution_identity
from mindroom.event_journal.approval_calls import tool_job_run_id
from mindroom.llm.provider import ModelIdentity
from mindroom.llm.runs import RunStatus, ToolExecution
from mindroom.media_delivery import video_result
from mindroom.reply_lifecycle import WriteStage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.runtime import parent_channel, register_background_runtime
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.media_attachments import finalize_tool_media
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue  # noqa: TC001 - toolkit annotations are read at runtime.
from mindroom.tool_system.worker_routing import pinned_worker_kind, pinned_worker_state_scope_key, resolve_worker_key
from mindroom.workers import named
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.access_schema_support import with_responder_access
from tests.approval_card_helpers import wait_for_pending_card
from tests.auxiliary_shell_helpers import route_scratch, scratch_runtime_paths
from tests.bot_helpers import with_joined_tool_room
from tests.budget_helpers import priced_model
from tests.delegation_helpers import ScriptedAgents, _delegate_runtime_context, _runtime_paths, subagent_id_from_result
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.runtime_fakes import ready_runtime
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.approvals import approval_manager_for_test, handle_card_response_for_test
from tests.test_delegation_direct_audit import _identity
from tests.test_named_workers import _FakeBackend, _retired, _route_through, _static_worker_manager_lease
from tests.tool_job_helpers import DelegatingLeader, answer_of, delegating_config, tool_job_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.tool_jobs.runtime import BackgroundJob
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.tool_job_helpers import ProcessRuntime


@dataclass
class _Jobs:
    """One job runtime with real approval cards delivered to a fake Matrix transport."""

    runtime: ProcessRuntime
    manager: approval_manager.ApprovalManager
    posted: asyncio.Queue[str]
    owner: ToolExecutionIdentity

    async def next_card(self) -> tuple[BackgroundJob, ApprovalCardView]:
        """Read the next delivered card and the job it belongs to."""
        event_id = await asyncio.wait_for(self.posted.get(), 10)
        assert self.manager.cards is not None
        assert self.owner.room_id is not None
        card = await wait_for_pending_card(
            self.manager.cards.approvals,
            room_id=self.owner.room_id,
            card_event_id=event_id,
        )
        [job] = [job for job in self.runtime.retained_jobs() if tool_job_run_id(job.job_id) == card.call.owner_id]
        assert (card.owner_kind, job.status) == ("job", "awaiting_approval")
        return job, card

    async def decide(self, card: ApprovalCardView, *, approve: bool = True) -> None:
        """Record the requester's decision through the card response handler."""
        status = "approved" if approve else "denied"
        decision = await handle_card_response_for_test(
            self.manager,
            room_id=card.room_id,
            sender_id=self.owner.requester_id,
            card_event_id=card.card_event_id,
            status=status,
            authorize_responder=lambda _agent: True,
        )
        assert decision.recorded_status == status


@asynccontextmanager
async def _job_stack(
    config: Config,
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owner: ToolExecutionIdentity | None = None,
    joined_room: bool = False,
) -> AsyncIterator[_Jobs]:
    owner = owner or _identity()
    runtime = await tool_job_runtime(paths.storage_root)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    posted: asyncio.Queue[str] = asyncio.Queue()

    async def send(delivery: MatrixDelivery) -> str:
        event_id = f"$card:{delivery.delivery_id}:{delivery.stage.value}"
        if delivery.stage is WriteStage.INITIAL:
            posted.put_nowait(event_id)
        return event_id

    manager = approval_manager_for_test(
        paths,
        cards=runtime.journal.principal("router@shared"),
        prepare_approval_event=AsyncMock(side_effect=lambda _room, _thread, content, _agent: content),
        send_approval_delivery=send,
        sender_bot=lambda _sender, _room: object(),
    )
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: manager)
    try:
        context = _delegate_runtime_context(config, paths, execution_identity=owner)
        with tool_runtime_context(with_joined_tool_room(context) if joined_room else context):
            yield _Jobs(runtime, manager, posted, owner)
    finally:
        await manager.shutdown()
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


class _Notes(Toolkit):
    """Record an inert, in-memory side effect with the toolkit's name and the exact argument."""

    effects: ClassVar[list[tuple[str, str]]] = []
    toolkit_name = "notes"

    def __init__(self) -> None:
        super().__init__(name=self.toolkit_name, tools=[self.write_note])

    async def write_note(self, text: str) -> str:
        """Write one note."""
        self.effects.append((self.toolkit_name, text))
        return f"Wrote {text}"


class _OtherNotes(_Notes):
    """A different toolkit with the same function name."""

    toolkit_name = "other_notes"


class _ClipNotes(_Notes):
    def __init__(self) -> None:
        Toolkit.__init__(self, name=self.toolkit_name, tools=[self.view_clip, self.write_note])

    async def view_clip(self) -> ToolValue:
        """Return a ready view of the clip."""
        return finalize_tool_media(video_result(b"retained clip", filename="clip.mp4", metadata={}))


@pytest.mark.asyncio
@pytest.mark.parametrize("record_state", ["retained", "deleted", "changed"])
async def test_child_approval_rechecks_its_retained_video_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_state: str,
) -> None:
    """The actual managed child restores its own grant, not a deleted or modified copy of the paused view."""
    paths = _runtime_paths(tmp_path)
    config = delegating_config(
        child_tools=["notes"],
        rules=[ApprovalRuleConfig(match="write_note", action="require_approval")],
    )
    child_model = ScriptedModel(
        [
            calls(tool_call("view_clip", "view")),
            calls(tool_call("write_note", "note", text="approved note")),
            answer("Child done."),
        ],
    )
    agents = ScriptedAgents({"code": child_model})
    agents.install(monkeypatch)
    with registered_toolkit("notes", _ClipNotes):
        async with _job_stack(config, paths, monkeypatch) as jobs, asyncio.TaskGroup() as tasks:
            context = get_tool_runtime_context()
            assert context is not None
            with tool_runtime_context(replace(context, storage_path=paths.storage_root)):
                leader = DelegatingLeader(config, paths, jobs.owner, agents)
                parent = tasks.create_task(
                    leader.reply(
                        calls(tool_call("run_subagent", "delegate", agent_name="code", task="View the clip")),
                        answer("Done."),
                    ),
                )
                waiting = tasks.create_task(jobs.next_card())
                done, _ = await asyncio.wait((parent, waiting), return_when=asyncio.FIRST_COMPLETED)
                assert waiting in done, answer_of(parent.result(), "delegate")
                _, card = waiting.result()
                [video] = [video for message in child_model.requests[-1].messages for video in message.videos or ()]
                record = load_attachment(paths.storage_root, video.id)
                assert record is not None
                assert video.content == record.local_path.read_bytes() == b"retained clip"
                if record_state == "deleted":
                    record.local_path.unlink()
                elif record_state == "changed":
                    record.local_path.write_bytes(b"changed bytes")
                await jobs.decide(card)
                assert not answer_of(await parent, "delegate").tool_call_error
    assert [video for message in child_model.requests[-1].messages for video in message.videos or ()] == (
        [video] if record_state == "retained" else []
    )


def _add_unpresented_note(child: DelegationChild, config: Config, paths: RuntimePaths) -> None:
    """Model an extra harmless stored requirement never presented to the requester."""
    store = create_session_storage(child.child_agent_name, config, paths, child_execution_identity(child))
    session = store.load_session(child.session_id)
    record = store.get_run(child.run_id)
    assert session is not None
    assert record is not None
    assert record.status is RunStatus.paused
    record.tools = [
        *(record.tools or ()),
        ToolExecution(
            tool_call_id="unpresented",
            tool_name="write_note",
            tool_args={"text": "unpresented note"},
            requires_confirmation=True,
            confirmed=True,
        ),
    ]
    assert store.save_run(session, record, record_usage=False) == "written"


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["code", "leader"], ids=["other-agent", "self"])
@pytest.mark.parametrize("decision", ["approve", "deny_removed", "approve_removed", "wrong_owner", "approve_planted"])
async def test_child_job_only_restores_the_exact_approved_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
    target: str,
) -> None:
    """A card permits its call only, and cannot revive an unavailable tool or authorize another toolkit."""
    paths = _runtime_paths(tmp_path)
    config = delegating_config(
        child_tools=["notes"],
        rules=[ApprovalRuleConfig(match="write_note", action="require_approval")],
    )
    if target == "leader":
        config.agents["leader"].tools = ["notes"]
        config.agents["leader"].delegate_to = ["leader"]
        config.agents["leader"].allowed_subagent_models = ["report-model"]
        config.models["report-model"] = ModelConfig(provider="openai", id="report-model")
        with_responder_access(config, "leader", users=[_identity().requester_id or ""])
    model_args = {"model": "report-model"} if target == "leader" else {}
    # A note the child wrote before a pause belongs to the job, too.
    before = [calls(tool_call("notify_parent", "progress", message="Draft ready."))] if decision == "approve" else []
    child_model = ScriptedModel(
        [
            *before,
            calls(tool_call("write_note", "note", text="approved note")),
            answer("Child done."),
        ],
    )
    agents = ScriptedAgents({"code": child_model, "report-model": child_model})
    agents.install(monkeypatch)
    _Notes.effects.clear()
    with registered_toolkit("notes", _Notes), registered_toolkit("other_notes", _OtherNotes):
        async with _job_stack(config, paths, monkeypatch) as jobs, asyncio.TaskGroup() as tasks:
            leader = DelegatingLeader(config, paths, jobs.owner, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name=target, task="Write a note", **model_args)),
                    answer("Done."),
                ),
            )
            job, card = await jobs.next_card()
            child = delegation_child(job)
            assert card.invoking_agent == target
            assert _Notes.effects == []
            if before:
                channel = parent_channel(job)
                assert channel.next_seq == 2
                assert [(update.seq, update.message) for update in channel.updates] == [(1, "Draft ready.")]
                saved = await jobs.runtime._store.load_by_id(job.job_id)
                assert saved is not None
                assert "Draft ready." in saved.job_json
            if decision.endswith("removed"):
                config.agents[target].tools = []
            elif decision == "wrong_owner":
                config.agents[target].tools = ["other_notes"]
            elif decision == "approve_planted":
                _add_unpresented_note(child, config, paths)
            await jobs.decide(card, approve=decision != "deny_removed")
            finished = await asyncio.wait_for(parent, 10)
            result = answer_of(finished, "delegate")
            if decision in {"approve", "deny_removed"}:
                assert not result.tool_call_error
                assert "Child done." in str(result.content)
                assert [
                    message.tool_call_id for message in child_model.requests[-1].messages if message.role == "tool"
                ] == (["progress", "note"] if before else ["note"])
                [message] = [message for message in child_model.requests[-1].messages if message.tool_call_id == "note"]
                assert (message.tool_call_id, message.content) == (
                    "note",
                    "Wrote approved note" if decision == "approve" else "Not approved by requester",
                )
            else:
                assert result.tool_call_error
                assert len(child_model.requests) == 1
            assert _Notes.effects == ([("notes", "approved note")] if decision == "approve" else [])
            assert await read_child_run(child, config, paths) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("scratch", [False, True], ids=["workspace", "scratch"])
async def test_approved_child_shell_reaches_its_named_worker(  # noqa: PLR0915 - verify both turns and the exact approved call
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scratch: bool,
) -> None:
    """An actual approval wait leaves the first started worker live for the approved command."""
    paths = replace(
        _runtime_paths(tmp_path),
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
            **({"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.example.org"} if scratch else {}),
        },
    )
    config = delegating_config(
        child_tools=["shell"],
        rules=[
            ApprovalRuleConfig(
                match="run_shell_command",
                action="require_approval",
                arguments={"args": "printf approved"},
            ),
        ],
    )
    config.agents["code"].worker_scope = "user_agent"
    config.agents["code"].named_workers = 1
    if scratch:
        config.agents["code"].worker_tools = []
        config.defaults.allow_shell_without_worker = True
    arguments = {"args": "printf approved", "worker": "child-build"}
    child = ScriptedModel(
        [
            calls(tool_call("run_worker_command", "first", worker="child-build", args="printf first")),
            calls(tool_call("run_worker_command", "shell", **arguments)),
            answer("Child done."),
            calls(tool_call("run_worker_command", "new-turn", worker="child-build", args="printf follow-up")),
            answer("Follow-up done."),
        ],
    )
    agents = ScriptedAgents({"code": child})
    agents.install(monkeypatch)
    backend = _FakeBackend()
    posts = _route_through(monkeypatch, backend)
    monkeypatch.setattr(
        named,
        "lease_configured_primary_worker_manager",
        lambda _paths, **_kwargs: _static_worker_manager_lease(backend),
    )
    with idle_worker_cleanup_owner():
        async with _job_stack(config, paths, monkeypatch) as jobs, asyncio.TaskGroup() as tasks:
            leader = DelegatingLeader(config, paths, jobs.owner, agents)
            parent = tasks.create_task(
                leader.reply(
                    calls(tool_call("run_subagent", "delegate", agent_name="code", task="Run it")),
                    answer("Done."),
                ),
            )
            _, card = await jobs.next_card()
            assert card.invoking_agent == "code"
            assert card.explicit_confirmation
            assert len(posts) == 1
            assert not await _retired(backend)
            assert await jobs.manager.background_approval_matches(
                card.call.owner_id,
                card.call.tool_call_id,
                scratch_approval_digest("run_worker_command", arguments, paths, toolkit_name="shell"),
            )
            await jobs.decide(card)
            handoff = answer_of(await asyncio.wait_for(parent, 10), "delegate").get_content_string()
            assert "Child done." in handoff
            worker, reused = backend.specs
            assert worker.worker_key == reused.worker_key
            assert await _retired(backend) == [worker.worker_key]
            follow_up = await asyncio.wait_for(
                leader.reply(
                    calls(
                        tool_call(
                            "continue_subagent",
                            "continue",
                            subagent_id=subagent_id_from_result(handoff),
                            message="Again",
                        ),
                    ),
                    answer("Done again."),
                    run_id="follow-up-run",
                ),
                timeout=10,
            )
            assert "Follow-up done." in answer_of(follow_up, "continue").get_content_string()

    assert "[worker: child-build]" in child.requests[2].messages[-1].get_content_string()
    assert "[worker: child-build, started]" in child.requests[4].messages[-1].get_content_string()
    _, _, fresh = backend.specs
    assert fresh.worker_key != worker.worker_key
    assert (worker.sandbox is not None) == scratch
    scope = resolve_worker_key("user_agent", jobs.owner, agent_name="code")
    assert worker.state_scope_worker_key == pinned_worker_state_scope_key(worker.worker_key) == scope
    assert pinned_worker_kind(worker.worker_key) == "named"
    _, (_, request), _ = posts
    assert request["function_name"] == "run_shell_command"
    assert request["kwargs"] == {"args": arguments["args"]}
    if scratch:
        assert request["worker_key"] == "opaque-runner-1" != worker.worker_key
        assert request["execution_identity"] is request["routing_agent_name"] is request["config_snapshot"] is None
        assert (request["base_dir"], request["private_agent_names"]) == (None, [])
    else:
        assert request["worker_key"] == worker.worker_key
        assert request["routing_agent_name"] == "code"
        assert request["execution_identity"]["requester_id"] == jobs.owner.requester_id
    assert await _retired(backend) == sorted([worker.worker_key, fresh.worker_key])


@pytest.mark.asyncio
@pytest.mark.parametrize("auxiliary", [False, True], ids=["workspace", "auxiliary"])
@pytest.mark.parametrize("second", ["build", "extra"], ids=["reuse", "at-limit"])
async def test_child_keeps_its_named_workers_across_policy_pauses(  # noqa: PLR0915 - one parent/child worker lifecycle
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auxiliary: bool,
    second: str,
) -> None:
    """A rule can pause each child's shell call without a card or ending the child's fleet."""
    paths = (
        scratch_runtime_paths(tmp_path)
        if auxiliary
        else replace(
            _runtime_paths(tmp_path),
            process_env={
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "30",
                "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
            },
        )
    )
    config = delegating_config(
        rules=[ApprovalRuleConfig(match="run_shell_command", action="require_approval", arguments={"args": "false"})],
    )
    config.defaults.allow_shell_without_worker = auxiliary
    agent = config.agents["leader"]
    agent.tools = ["shell"]
    agent.worker_tools = [] if auxiliary else ["shell"]
    agent.worker_scope = "user_agent"
    agent.named_workers = 3
    agent.delegate_to = ["leader"]
    agent.allowed_subagent_models = ["child-model"]
    config.models["child-model"] = ModelConfig(provider="openai", id="child-model")
    with_responder_access(config, "leader", users=[_identity().requester_id or ""])
    backend = _FakeBackend()
    posts = _route_through(monkeypatch, backend)
    if auxiliary:
        route_scratch(monkeypatch, backend)
    else:
        monkeypatch.setattr(
            named,
            "lease_configured_primary_worker_manager",
            lambda _, **_kwargs: _static_worker_manager_lease(backend),
        )
    retired_at_next_step: list[str] = []

    async def drain_retirements() -> None:
        retired_at_next_step.extend(await _retired(backend))

    child = ScriptedModel(
        [
            calls(tool_call("run_worker_command", "first", worker="build", args="true")),
            [Await(drain_retirements), *calls(tool_call("run_worker_command", "second", worker=second, args="true"))],
            answer("Child done."),
        ],
    )
    agents = ScriptedAgents({"child-model": child})
    agents.install(monkeypatch)
    coordinator = ready_runtime(config, paths)._tool_job_runtime
    coordinator.publish_authorizer()
    try:
        with idle_worker_cleanup_owner(auxiliary_scratch=auxiliary):
            async with _job_stack(config, paths, monkeypatch) as jobs:
                context = get_tool_runtime_context()
                assert context is not None
                with tool_runtime_context(replace(context, config_provider=lambda: config, turn_id="parent-turn")):
                    result = await asyncio.wait_for(
                        DelegatingLeader(config, paths, jobs.owner, agents).reply(
                            calls(tool_call("run_worker_command", "p1", worker="parent-1", args="true")),
                            calls(tool_call("run_worker_command", "p2", worker="parent-2", args="true")),
                            calls(
                                tool_call(
                                    "run_subagent",
                                    "child",
                                    agent_name="leader",
                                    task="Build",
                                    model="child-model",
                                ),
                            ),
                            answer("Done."),
                        ),
                        timeout=10,
                    )
                assert jobs.posted.empty()
                assert "Child done." in answer_of(result, "child").get_content_string()
    finally:
        coordinator.release_instance()

    p1, p2, first, *later = [spec.worker_key for spec in backend.specs]
    assert len({p1, p2, first}) == 3
    assert "[worker: build, started]" in child.requests[1].messages[-1].get_content_string()
    last = child.requests[2].messages[-1].get_content_string()
    if second == "build":
        assert later == [first]
        assert "[worker: build]" in last
    else:
        assert "Cannot start worker 'extra': this agent already has 3 of the 3" in last
        assert not later
    assert not retired_at_next_step
    assert len(posts) == (4 if second == "build" else 3)
    assert await _retired(backend) == sorted([p1, p2, first])


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["fresh", "follow-up", "nested"])
@pytest.mark.parametrize(("cap", "requests"), [(1.0, 2), (1.2, 3)])
async def test_child_job_approval_counts_earlier_own_and_descendant_spend_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cap: float,
    requests: int,
    kind: str,
) -> None:
    """Approval resumes at $1.10 spent, so only the higher cap allows another model request."""
    follow_up = kind == "follow-up"
    nested = kind == "nested"
    paths = _runtime_paths(tmp_path)
    config = delegating_config(
        child_tools=["notes"],
        rules=[ApprovalRuleConfig(match="write_note", action="require_approval")],
    )
    config.agents["code"].delegate_to = ["reader"]
    config.agents["reader"] = AgentConfig(display_name="Reader", tools=[])
    with_responder_access(config, "reader", users=[_identity().requester_id or ""])
    config.models["default"] = ModelConfig.model_validate(priced_model("priced"))
    model = ModelIdentity(provider="OpenAI", id="priced")
    child = ScriptedModel(
        [
            *([answer("Initial answer", usage(750_000, 0))] if follow_up else []),
            calls(tool_call("run_subagent", "nested", agent_name="reader", task="Read"), metrics=usage(0, 0)),
            calls(tool_call("write_note", "note", text="approved note"), metrics=usage(600_000, 0)),
            answer("Child done.", usage(50_000, 0)),
        ],
        identity=model,
    )
    models = {"code": child, "reader": ScriptedModel([answer("Nested result", usage(500_000, 0))], identity=model)}
    if nested:
        config.agents["code"].delegate_to = ["editor"]
        config.agents["code"].tools = []
        config.agents["editor"] = AgentConfig(display_name="Editor", tools=["notes"], delegate_to=["reader"])
        with_responder_access(config, "editor", users=[_identity().requester_id or ""])
        models["editor"] = child
        models["code"] = ScriptedModel(
            [
                calls(tool_call("run_subagent", "edit", agent_name="editor", task="Write", max_cost_usd=cap)),
                answer("Finished editing."),
            ],
            identity=model,
        )
    agents = ScriptedAgents(models)
    agents.install(monkeypatch)
    _Notes.effects.clear()
    with registered_toolkit("notes", _Notes):
        async with _job_stack(config, paths, monkeypatch) as jobs, asyncio.TaskGroup() as tasks:
            leader = DelegatingLeader(config, paths, jobs.owner, agents)
            if follow_up:
                first = await leader.reply(
                    calls(tool_call("run_subagent", "initial", agent_name="code", task="Start")),
                    answer("Started."),
                    run_id="initial-parent",
                )
                child_id = subagent_id_from_result(answer_of(first, "initial").content)
                delegation = tool_call(
                    "continue_subagent",
                    "delegate",
                    subagent_id=child_id,
                    message="Write",
                    max_cost_usd=cap,
                )
            else:
                delegation = tool_call(
                    "run_subagent",
                    "delegate",
                    agent_name="code",
                    task="Write",
                    max_cost_usd=None if nested else cap,
                )
            parent = tasks.create_task(leader.reply(calls(delegation), answer("Done.")))
            job, card = await jobs.next_card()
            await jobs.decide(card)
            await asyncio.wait_for(parent, 10)
            settled = jobs.runtime.retained_job(job.job_id)
            assert settled is not None
            final = delegation_child(settled)
            assert final.depth == (2 if nested else 1)
            assert final.subagents_cost_usd == pytest.approx(0.50)
            assert final.cost_usd == pytest.approx(1.10 if requests == 2 else 1.15)
            assert len(child.requests) == requests + int(follow_up)
            assert _Notes.effects == [("notes", "approved note")]

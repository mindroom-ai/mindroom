"""Private subagent updates and explicitly handed-off artifacts."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom import ai
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.ai_policy import _narrow_ai_policy_scope, team_ai_policy_scope
from mindroom.attachments.storage import register_local_attachment
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.custom_tools.attachments import AttachmentTools
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.custom_tools.job import JobTools
from mindroom.custom_tools.subagent_parent import SubagentParentTools
from mindroom.delegation.direct import run_direct_child_turn
from mindroom.delegation.execution import delegation_call_job
from mindroom.delegation.lifecycle import (
    child_run_context,
    child_tool_runtime_context,
    prepare_child_turn,
    start_child_turn,
)
from mindroom.llm.messages import Message
from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
from mindroom.tool_jobs.conversation_key import ConversationKey
from mindroom.tool_jobs.follow_ups import follow_up_event
from mindroom.tool_jobs.instances import pin_background_tool_jobs, release_background_tool_jobs
from mindroom.tool_jobs.notices import JobNotices, job_notice_context, job_notice_hook
from mindroom.tool_jobs.runtime import (
    BackgroundOutcome,
    JobSpec,
    format_job_handle,
    parent_channel,
    register_background_runtime,
)
from mindroom.tool_system.runtime_context import register_tool_runtime_media_attachment, tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
)
from tests.access_schema_support import with_responder_access
from tests.delegation_helpers import ScriptedAgents, _runtime_paths, turn_tool_context
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import entity_ids
from tests.minimal_agent_fixtures import (
    agent_cli_api,  # noqa: F401 - fixture
    cli_window,
    install_scripted_shell,
    settled_receipt,
    shell_cli_owner,
)
from tests.test_background_delegation import _prepared_child
from tests.test_browser_mcp_outputs import PNG_BYTES
from tests.test_delegation_minimal_mode import _config, _live_context, _workspace
from tests.test_tool_job_follow_ups import _admitting_bot
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    admit_delegation_job,
    admit_delegation_spec,
    job_coordinator,
    start_delegation_job,
    tool_job_runtime,
    wait_for_status,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from mindroom.delegation.state import DelegationChild

from mindroom.delegation.parent_updates import (
    _MAX_BLOCKER_WAKES_PER_TURN,
    _MAX_RETAINED_UPDATES,
    PARENT_CHANNEL_KEY,
    ParentChannelState,
    parse_parent_channel,
    record_parent_update,
    serialize_parent_channel,
    undelivered_updates,
)


def test_updates_do_not_hide_an_unread_blocker() -> None:
    """Routine updates are pruned before a blocker, without dropping artifact grants."""
    state, blocker = record_parent_update(
        ParentChannelState(),
        message="Authorization: Bearer secret-token-123",
        attachment_ids=["att_example", "att_example"],
        kind="blocker",
        created_at="2026-11-28T00:00:00+00:00",
    )
    assert "secret-token-123" not in blocker.message
    for i in range(_MAX_RETAINED_UPDATES + 2):
        state, _ = record_parent_update(
            state,
            message=f"Progress {i}",
            attachment_ids=[],
            kind="update",
            created_at=blocker.created_at,
        )
    assert len(state.updates) == _MAX_RETAINED_UPDATES
    assert undelivered_updates(state)[0] == blocker
    assert state.attachment_ids == blocker.attachment_ids == ("att_example",)
    assert parse_parent_channel(json.loads(json.dumps(serialize_parent_channel(state)))) == state
    assert state.next_seq == _MAX_RETAINED_UPDATES + 4


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_inline_handoff_is_explicit(tmp_path: Path, *, failure: bool) -> None:
    """Only a notified artifact, not every registration, comes back to the caller."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    parent = replace(turn_tool_context(config, paths, owner), storage_path=tmp_path)
    attachment = AttachmentTools(tool_output_workspace_root=tmp_path)
    ids = []
    for name in ("private.txt", "report.txt"):
        (tmp_path / name).write_text(name)

    foreign = register_local_attachment(tmp_path, tmp_path / "report.txt", kind="file", room_id="!foreign:example.org")
    assert foreign is not None
    ephemeral = RuntimeEncryptedMediaAttachment(
        "att_ephemeral",
        "image.png",
        "mxc://example.org/image",
        "key",
        "iv",
        "hash",
        "image/png",
        1,
    )

    inherited = replace(ephemeral, attachment_id="att_inherited")
    register_tool_runtime_media_attachment(parent, inherited)

    async def child_body(turn: DelegationChild, **_kwargs: object) -> str:
        context = child_tool_runtime_context(parent, turn, config=config)
        assert context.runtime_media_attachments == {inherited.attachment_id: inherited}
        register_tool_runtime_media_attachment(context, ephemeral)
        with tool_runtime_context(context):
            toolkit = SubagentParentTools.build(enabled=True)
            assert toolkit is not None
            assert not toolkit.matches_caller(owner)
            assert "Provide a message" in await toolkit.notify_parent()
            context.runtime_attachment_ids.extend(("att_missing", foreign.attachment_id))
            for unavailable in ("att_missing", foreign.attachment_id, ephemeral.attachment_id):
                assert "must be available" in await toolkit.notify_parent(attachment_ids=[unavailable])
            for name in ("private.txt", "report.txt"):
                registered = await attachment.attachment(action="register", path=name)
                assert isinstance(registered, str)
                payload = json.loads(registered)
                assert payload["status"] == "ok", payload
                ids.append(payload["attachment_id"])
            receipt = json.loads(await toolkit.notify_parent("See report", attachment_ids=[ids[1]]))
            assert receipt["delivery"] == "on_return"
            assert parent.runtime_attachment_ids == [inherited.attachment_id]
        if failure:
            msg = "Child failed after notifying"
            raise RuntimeError(msg)
        return "Final answer"

    with tool_runtime_context(parent):
        assert SubagentParentTools.build(enabled=True) is None
        result = await run_direct_child_turn(
            child,
            owner=owner,
            parent_run_id=None,
            config=config,
            runtime_paths=paths,
            refresh_scheduler=None,
            run_child=child_body,
        )
    assert parent.runtime_attachment_ids == [inherited.attachment_id, ids[1]]
    assert parent.runtime_media_attachments == {inherited.attachment_id: inherited}
    assert ("Child failed after notifying" if failure else "Final answer") in result.text
    assert "See report" in result.handoff
    assert ids[1] in result.handoff
    assert ids[0] not in result.handoff


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller_zone", "target_zone", "outer", "policy", "inherits"),
    [
        (None, None, None, None, True),
        (["local", "remote"], ["local"], None, None, True),
        (["local"], ["remote"], None, None, False),
        (["local"], "any", None, None, False),
        (None, ["local", "remote"], ["local"], None, False),
        (["local"], "any", None, AIPolicyConfig(default=["local"]), True),
        (["local"], "any", None, AIPolicyConfig(default=["local"], purposes={"embedding": ["local", "remote"]}), False),
    ],
    ids=[
        "no-zones",
        "narrower",
        "other",
        "wider",
        "wider-than-outer-scope",
        "equal-under-instance-policy",
        "wider-under-purpose-override",
    ],
)
async def test_a_child_in_a_wider_zone_does_not_inherit_its_callers_turn_files(
    tmp_path: Path,
    caller_zone: list[str] | None,
    target_zone: list[str] | str | None,
    outer: list[str] | None,
    policy: AIPolicyConfig | None,
    *,
    inherits: bool,
) -> None:
    """Only another agent's child whose zone allows more than its caller's misses the files its caller's turn registered."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    config.ai_policy = policy
    config.agents["leader"].allow_ai_tags = caller_zone
    config.agents["code"].allow_ai_tags = target_zone
    copy = prepare_child_turn(
        "leader",
        "leader",
        "task",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="standard",
        previous=None,
        persona=None,
    )
    media = RuntimeEncryptedMediaAttachment(
        "att_media",
        "image.png",
        "mxc://example.org/a",
        "k",
        "iv",
        "h",
        "image/png",
        1,
    )
    parent = replace(
        turn_tool_context(config, paths, owner),
        attachment_ids=("att_conversation",),
        runtime_attachment_ids=["att_download"],
        runtime_media_attachments={media.attachment_id: media},
    )
    seen = {}
    with tool_runtime_context(parent), _narrow_ai_policy_scope(outer, label="outer"):
        for turn in (child, copy):
            await start_child_turn(
                turn,
                parent_run_id=None,
                config=config,
                runtime_paths=paths,
                caller_execution_identity=owner,
            )
            async with child_run_context(turn, config=config, runtime_paths=paths):
                context = child_tool_runtime_context(parent, turn, config=config)
                seen[turn.child_agent_name] = (
                    context.attachment_ids,
                    context.runtime_attachment_ids,
                    context.runtime_media_attachments,
                )
    turn_files = (("att_conversation",), ["att_download"], {media.attachment_id: media})
    assert seen == {"code": turn_files if inherits else (("att_conversation",), [], {}), "leader": turn_files}


@pytest.mark.asyncio
async def test_child_withholds_caller_files_after_a_teammates_zone_narrows(tmp_path: Path) -> None:
    """A child starting under live policy cannot inherit files based on a stale team cap."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    config.agents["teammate"] = AgentConfig(display_name="Teammate")
    for agent in config.agents.values():
        agent.allow_ai_tags = ["local", "remote"]
    live = config
    parent = replace(
        turn_tool_context(config, paths, owner),
        config_provider=lambda: live,
        runtime_attachment_ids=["att_download"],
    )
    with tool_runtime_context(parent), team_ai_policy_scope(config, ("leader", "teammate")):
        await start_child_turn(
            child,
            parent_run_id=None,
            config=config,
            runtime_paths=paths,
            caller_execution_identity=owner,
        )
        live = config.model_copy(deep=True)
        live.agents["teammate"].allow_ai_tags = ["local"]
        async with child_run_context(child, config=config, runtime_paths=paths):
            context = child_tool_runtime_context(parent, child, config=live)
            assert not context.runtime_attachment_ids


@pytest.mark.asyncio
async def test_delegated_tool_context_inherits_denials_only(tmp_path: Path) -> None:
    """An in-process delegate inherits neither its caller's PR exception nor its visible reply."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    context = turn_tool_context(config, paths, owner)
    scope = GitHubPRScope("github", context.requester_id, context.agent_name, context.room_id, "$root", "1" * 64)
    denied = frozenset({AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY})
    parent = replace(context, turn_restrictions=TurnRestrictions(denied, scope), _matrix_reply_available=True)
    await start_child_turn(
        child,
        parent_run_id=None,
        config=config,
        runtime_paths=paths,
        caller_execution_identity=owner,
    )
    with tool_runtime_context(parent):
        async with child_run_context(child, config=config, runtime_paths=paths):
            rebound = child_tool_runtime_context(parent, child, config=config)
            assert rebound.turn_restrictions == TurnRestrictions(denied)
            assert not rebound.matrix_reply_available
    assert parent.turn_restrictions.github_pr_scope == scope


@pytest.mark.asyncio
async def test_foreground_blocker_then_bounded_idle_wakes(  # noqa: PLR0915
    tmp_path: Path,
) -> None:
    """Nested notes stay local; a blocker releases the waiter, and idle wakes are coalesced and capped."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    parent = turn_tool_context(config, paths, owner)
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    bot = _admitting_bot()
    bot.has_active_response_for_target.return_value = False
    coordinator = job_coordinator(tmp_path, runtime, bot)
    routine, blocker, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await start_child_turn(
            child,
            parent_run_id=None,
            config=config,
            runtime_paths=paths,
            caller_execution_identity=owner,
        )
        async with child_run_context(child, config=config, runtime_paths=paths):
            ctx = child_tool_runtime_context(parent, child, config=config)
            nested = replace(child, delegation_id="nested", depth=2, caller_agent_name=child.child_agent_name)
            with tool_runtime_context(ctx):
                await start_child_turn(
                    nested,
                    parent_run_id=child.run_id,
                    config=config,
                    runtime_paths=paths,
                    caller_execution_identity=ctx.execution_identity,
                )
                async with child_run_context(nested, config=config, runtime_paths=paths) as local:
                    tools = SubagentParentTools.build(enabled=True)
                    assert tools is not None
                    assert (
                        json.loads(await tools.notify_parent("nested only", kind="blocker"))["delivery"] == "on_return"
                    )
                    assert local.parent_channel.updates[0].message == "nested only"
                    assert PARENT_CHANNEL_KEY not in runtime.retained_jobs()[0].adapter
                notify = SubagentParentTools.build(enabled=True)
                assert notify is not None
                assert json.loads(await notify.notify_parent("routine"))["delivery"] == "parent_job"
                routine.set()
                await blocker.wait()
                await notify.notify_parent("need input", kind="blocker")
                await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        with tool_runtime_context(parent):
            job, claim = await admit_delegation_job(runtime, child, owner=owner, operation=operation)
            async with asyncio.timeout(JOB_TEST_TIMEOUT):
                async with asyncio.TaskGroup() as tasks:
                    waited = tasks.create_task(runtime.wait(job.job_id, owner=owner, depth=0, claim=claim))
                    try:
                        await asyncio.wait_for(routine.wait(), JOB_TEST_TIMEOUT / 2)
                    except TimeoutError:
                        pytest.fail(str(runtime.retained_jobs()))
                    assert not waited.done()
                    await coordinator._admit_follow_ups(runtime)
                    bot.admit_job_follow_up.assert_not_awaited()
                    blocker.set()
                released = waited.result()
                assert released.claim is None
                assert released.job.status == "running"
                handle = json.loads(format_job_handle(released.job))
                assert handle["parent_updates"][-1]["message"] == "need input"
                assert "parent_updates" not in json.loads(await JobTools(paths).job(action="list"))[0]
                await coordinator._admit_follow_ups(runtime)
                bot.admit_job_follow_up.assert_not_awaited()
            for wake in range(_MAX_BLOCKER_WAKES_PER_TURN + 1):
                for text in ("first", "second"):
                    await runtime.record_parent_update(
                        job.job_id,
                        delegation_id=child.delegation_id,
                        message=text,
                        attachment_ids=(),
                        kind="blocker",
                    )
                # Two new blockers coalesce; repeating the pass cannot wake for the same sequence again.
                await coordinator._admit_follow_ups(runtime)
                await coordinator._admit_follow_ups(runtime)
                assert bot.admit_job_follow_up.await_count == min(wake + 1, _MAX_BLOCKER_WAKES_PER_TURN)
            assert bot.admit_job_follow_up.await_args.kwargs == {
                "subagent_update": True,
                "turn_restrictions": TurnRestrictions(),
            }
    finally:
        finish.set()
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


@pytest.mark.asyncio
@pytest.mark.parametrize("idle_woke", [False, True], ids=["unnoticed", "woke-without-delivery"])
async def test_wait_delivers_a_blocker_sent_before_it_started(tmp_path: Path, idle_woke: bool) -> None:
    """A standalone wait releases for an unread blocker, even after a follow-up was queued for it."""
    _, owner, child = _prepared_child(_runtime_paths(tmp_path))
    runtime = await tool_job_runtime(tmp_path)
    finish = asyncio.Event()

    async def operation() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome("completed", "done")

    try:
        job = await start_delegation_job(runtime, child, owner=owner, operation=operation)
        blocker = await runtime.record_parent_update(
            job.job_id,
            delegation_id=child.delegation_id,
            message="need input",
            attachment_ids=(),
            kind="blocker",
        )
        assert blocker is not None
        if idle_woke:
            await runtime.mark_blocker_woke(job.job_id, blocker.seq)
        [retained] = runtime.retained_jobs()
        state = parent_channel(retained)
        assert state.delivered_seq == 0
        assert state.woke_seq == (blocker.seq if idle_woke else 0)

        async with asyncio.timeout(2):
            waited = await runtime.wait(job.job_id, owner=owner, depth=0, claim=None)
        handle = json.loads(waited.handle())
        assert (handle["status"], waited.claim) == ("running", None)
        assert handle["parent_updates"] == [{"seq": blocker.seq, "kind": "blocker", "message": "need input"}]
        assert "note" not in handle
        [retained] = runtime.retained_jobs()
        assert parent_channel(retained).delivered_seq == blocker.seq

        async with asyncio.timeout(JOB_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
            waiting = tasks.create_task(runtime.wait(job.job_id, owner=owner, depth=0))
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(waiting), 0.02)
            finish.set()
        completed = waiting.result()
        assert (completed.job.status, completed.job.result) == ("completed", "done")
    finally:
        await runtime.shutdown()


def test_follow_up_source_flag_is_independent_of_event_id() -> None:
    """An event's source, not the spelling of its ID, classifies a blocker wake."""
    key = ConversationKey("leader", "!room:example.org", None, "@alice:example.org", False)
    blocker = follow_up_event(key, "opaque", sender_id="@leader:example.org", now_ms=1, subagent_update=True)
    ordinary = follow_up_event(key, "job-follow-up:room:jobs:blocker:1", sender_id="@leader:example.org", now_ms=1)
    assert blocker.source["subagent_update"] is True
    assert "subagent_update" not in ordinary.source


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_child_hands_off_png_and_accepts_steering_from_a_fresh_parent_turn(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Bash-only child hands off an image privately and reads steering from a fresh parent turn."""
    config = _config(helper_tools=["shell", "attachments"])
    config.defaults.allow_shell_without_worker = True
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    live = replace(_live_context(config, paths), storage_path=tmp_path)
    owner = live.execution_identity
    with_responder_access(config, "helper", users=[live.requester_id])
    workspace = _workspace(tmp_path, "helper")
    workspace.mkdir(parents=True)
    (workspace / "report.png").write_bytes(PNG_BYTES)
    ready, finish = asyncio.Event(), asyncio.Event()
    artifact = ""

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
        cli = shell_cli_owner(live.orchestrator.agent_cli_registry)

        async def call(toolkit: str, function: str, arguments: dict[str, object]) -> str:
            call_id = uuid4()
            await cli.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    toolkit=toolkit,
                    function=function,
                    arguments=arguments,
                    call_id=call_id,
                ),
            )
            receipt = await settled_receipt(cli, str(call_id))
            assert receipt["status"] == "completed", receipt
            return str(receipt["outcome"])

        nonlocal artifact
        artifact = json.loads(await call("attachments", "attachment", {"action": "register", "path": "report.png"}))[
            "attachment_id"
        ]
        return await call("subagent", "notify_parent", {"message": "See PNG", "attachment_ids": [artifact]})

    async def hold_child() -> None:
        ready.set()
        await finish.wait()

    install_scripted_shell(monkeypatch, shell)
    child = ScriptedModel(
        [
            calls(tool_call("bash", "child-bash", command="register and notify")),
            [Await(hold_child), *answer("Finished")],
            answer("Steered"),
        ],
    )
    ScriptedAgents({"helper": child}).install(monkeypatch)
    turn = prepare_child_turn(
        "leader",
        "helper",
        "Make an image",
        owner=owner,
        config=config,
        runtime_paths=paths,
        depth=0,
        budget_monitor=None,
        model=None,
        agent_mode="minimal",
        previous=None,
        persona=None,
    )
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    try:
        with tool_runtime_context(live):
            spec = delegation_call_job(
                turn,
                job_id=turn.delegation_id,
                runtime=runtime,
                owner=owner,
                parent_run_id=None,
                tool_name="run_subagent",
                arguments={"agent_name": "helper", "task": turn.task},
                run_child=ai.run_delegated_child_response,
                config=config,
                runtime_paths=paths,
                refresh_scheduler=None,
            )
            assert isinstance(spec, JobSpec), spec
            job, claim = await admit_delegation_spec(runtime, turn, spec, owner=owner)
            await runtime.release_wait(job.job_id, claim)
        await asyncio.wait_for(ready.wait(), JOB_TEST_TIMEOUT)
        system = "\n".join(str(m.content) for m in child.requests[0].messages if m.role == "system")
        assert "You are Helper (helper), a subagent running for `leader`" in system
        assert "mindroom-agent tools call subagent.notify_parent" in system
        assert artifact, [message.content for message in child.requests[-1].messages if message.role == "tool"]
        assert live.runtime_attachment_ids == []
        fresh = replace(live, attachment_ids=(), runtime_attachment_ids=[])
        with tool_runtime_context(fresh), job_notice_context(JobNotices()):
            hook = job_notice_hook(fresh.recipient)
            first, second = Message(role="tool", content="step one"), Message(role="tool", content="step two")
            listed = json.loads(await JobTools(paths).job(action="list"))
            assert listed[0]["parent_updates"][0]["message"] == "See PNG"
            assert listed[0]["attachment_ids"] == [artifact]
            assert "attachment_ids" not in listed[0]["parent_updates"][0]
            await hook([first], ())
            await hook([second], ())
            assert "See PNG" in str(first.content)
            assert second.content == "step two"
            assert fresh.runtime_attachment_ids == [artifact]
            assert "See PNG" not in str(await JobTools(paths).job(action="list"))
            delegate = DelegateTools("leader", paths, config, tmp_path, owner, calls_as_jobs=True)
            steer = await delegate.steer_subagent(turn.subagent_id, "Describe the PNG too")
            assert json.loads(steer)["status"] == "queued", steer
        finish.set()
        await wait_for_status(runtime, job.job_id, "completed")
        assert child.requests[-1].messages[-1].meta.parent_steering
        assert str(child.requests[-1].messages[-1].content).endswith("Describe the PNG too")
        with tool_runtime_context(replace(fresh, runtime_attachment_ids=[])):
            assert artifact in str(await JobTools(paths).job(action="collect"))
            opened = await AttachmentTools().attachment(action="get", attachment_id=artifact, view=True)
            assert isinstance(opened, ToolValue), opened
            assert opened.images[0].content == PNG_BYTES
        live.client.room_send.assert_not_called()
        live.client.upload.assert_not_called()
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelled", "interrupted"])
async def test_collect_keeps_unread_terminal_handoffs(
    tmp_path: Path,
    status: Literal["cancelled", "interrupted"],
) -> None:
    """A job that stopped still gives its caller the notes and artifacts it already recorded."""
    paths = _runtime_paths(tmp_path)
    config, owner, child = _prepared_child(paths)
    context = replace(turn_tool_context(config, paths, owner), storage_path=tmp_path)
    source = tmp_path / "report.txt"
    source.write_text("partial work")
    record = register_local_attachment(tmp_path, source, kind="file", room_id=context.room_id)
    assert record is not None
    finish = asyncio.Event()
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)

    async def operation() -> BackgroundOutcome:
        await finish.wait()
        return BackgroundOutcome(status, "Work stopped")

    try:
        job, claim = await admit_delegation_job(runtime, child, owner=owner, operation=operation)
        await runtime.release_wait(job.job_id, claim)
        await runtime.record_parent_update(
            job.job_id,
            delegation_id=child.delegation_id,
            message="Partial report",
            attachment_ids=(record.attachment_id,),
            kind="update",
        )
        finish.set()
        await wait_for_status(runtime, job.job_id, status)
        with tool_runtime_context(context):
            result = await JobTools(paths).job(action="collect")
        assert "Work stopped" in result
        assert "Partial report" in result
        assert record.attachment_id in result
        assert context.runtime_attachment_ids == [record.attachment_id]
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_child_messages_and_waits_through_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Bash-only child talks to an ordinary peer using the same tools through CLI dispatch."""
    config = _config(helper_tools=["shell"])
    config.defaults.allow_shell_without_worker = True
    paths = _runtime_paths(tmp_path)
    entity_ids(config, paths)
    live = replace(_live_context(config, paths), storage_path=tmp_path)
    for name in ("helper", "plain"):
        with_responder_access(config, name, users=[live.requester_id])
    owner = live.execution_identity
    minimal, peer = (
        prepare_child_turn(
            "leader",
            name,
            "Test the changes",
            owner=owner,
            config=config,
            runtime_paths=paths,
            depth=0,
            budget_monitor=None,
            model=None,
            agent_mode=mode,
            previous=None,
            persona=None,
            title=title,
        )
        for name, mode, title in (("helper", "minimal", "Coder"), ("plain", "standard", "Tester"))
    )
    active = asyncio.Barrier(2)

    async def shell(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001 - Scripted Bash signature.
        cli = shell_cli_owner(live.orchestrator.agent_cli_registry)

        async def call(function: str, **arguments: object) -> str:
            call_id = uuid4()
            await cli.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    toolkit="subagent",
                    function=function,
                    arguments=arguments,
                    call_id=call_id,
                ),
            )
            receipt = await settled_receipt(cli, str(call_id))
            assert receipt["status"] == "completed", receipt
            return str(receipt["outcome"])

        await active.wait()
        listing = json.loads(await call("list_peers"))
        assert listing["you"] == {"id": minimal.subagent_id, "started_by": "chat"}
        [tester] = listing["peers"]
        assert tester["id"] == peer.subagent_id
        assert tester["title"] == "Tester"
        assert tester["started_by"] == "chat"
        assert (
            json.loads(await call("send_peer_message", to=tester["id"], text="Ready for tests"))["status"] == "queued"
        )
        return await call("wait_for_peer_message", wait_seconds=3)

    install_scripted_shell(monkeypatch, shell)
    helper = ScriptedModel([calls(tool_call("bash", "bash", command="coordinate with tester")), answer("Done")])
    tester = ScriptedModel(
        [
            [Await(active.wait), *calls(tool_call("wait_for_peer_message", "wait", wait_seconds=3))],
            calls(tool_call("send_peer_message", "answer", to=minimal.subagent_id, text="Tests passed")),
            answer("Done"),
        ],
    )
    ScriptedAgents({"helper": helper, "plain": tester}).install(monkeypatch)
    runtime = await tool_job_runtime(tmp_path)
    instance = pin_background_tool_jobs(config, paths)
    register_background_runtime(paths, runtime)
    try:
        with tool_runtime_context(live):
            for child in (minimal, peer):
                spec = delegation_call_job(
                    child,
                    job_id=child.delegation_id,
                    runtime=runtime,
                    owner=owner,
                    parent_run_id=None,
                    tool_name="run_subagent",
                    arguments={"agent_name": child.child_agent_name, "task": child.task},
                    run_child=ai.run_delegated_child_response,
                    config=config,
                    runtime_paths=paths,
                    refresh_scheduler=None,
                )
                assert isinstance(spec, JobSpec), spec
                job, claim = await admit_delegation_spec(runtime, child, spec, owner=owner)
                await runtime.release_wait(job.job_id, claim)
        for child in (minimal, peer):
            outcome = await runtime.wait(child.delegation_id, owner=owner, depth=0, timeout=5)
            await runtime.release_wait(child.delegation_id, outcome.claim)
            assert outcome.job.status == "completed", outcome.job.result
        system = "\n".join(str(message.content) for message in helper.requests[0].messages if message.role == "system")
        assert "`subagent.list_peers` and `subagent.send_peer_message`" in system
        assert f'[MESSAGE from plain {peer.subagent_id}, "Tester"]\nTests passed' in str(
            helper.requests[-1].messages[-1].content,
        )
        assert f'[MESSAGE from helper {minimal.subagent_id}, "Coder"]\nReady for tests' in str(
            tester.requests[1].messages[-1].content,
        )
        assert any(
            "A message is queued" in str(message.content)
            for message in helper.requests[-1].messages
            if message.role == "tool"
        )
    finally:
        await runtime.shutdown()
        release_background_tool_jobs(paths, instance)

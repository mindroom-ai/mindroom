"""An interrupted agent turn carries its already-recorded graph exposure into restart recovery."""

from __future__ import annotations

import asyncio
import shutil
from contextlib import suppress
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom import reply_lifecycle as rl
from mindroom.ai import ai_response
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.history.conversation_text import utterances
from mindroom.history.interrupted_replay import is_interrupted_replay_run
from mindroom.history.run_checkpoint import save_run_checkpoint
from mindroom.history.run_visibility import is_model_history_visible_run
from mindroom.history.storage import new_scope_session
from mindroom.interactive import build_selection_prompt
from mindroom.interactive_models import InteractiveSelection
from mindroom.llm.errors import ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.media_inputs import MediaInputs
from mindroom.reply_presentation import PROGRESS_PLACEHOLDER, Segment
from mindroom.reply_turn.request import PreparedResponseRuntime
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import build_matrix_run_metadata
from mindroom.run_metadata_keys import RECALL_SOURCES_RUN_METADATA_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.approval_continuation_helpers import dispatch_approval
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.journal_membership_helpers import admit_room_membership
from tests.response_runner_helpers import _bot, _plain_request, _target
from tests.support.composable_graph_memory import GRAPH_TEXT, episode_text
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import make_ingress_facts
from tests.support.turn_mocks import install_model_providers
from tests.test_callable_goal import _accept_published_call
from tests.test_callable_goal import card_publication as card_publication  # noqa: PLC0414 - pytest fixture
from tests.test_reply_endings_characterization import _restart_reply_runtime, _turn

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.ai import AIStreamChunk
    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.message_target import MessageTarget
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_runner import ResponseRunner
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.session_storage.store import LoggedRun
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from tests.test_reply_endings_characterization import _Turn


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "recalled"),
    [
        ("human", True),
        ("selection", False),
        ("selection", True),
        ("interrupted-selection", True),
        ("replayed-selection", True),
        ("goal-selection", True),
        ("goal-human", True),
    ],
    ids=[
        "human",
        "unrecalled-selection",
        "selection",
        "interrupted-selection",
        "replayed-selection",
        "goal-selection",
        "goal-human",
    ],
)
async def test_selection_prompt_is_not_human_graph_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    recalled: bool,
    graph_search: AsyncMock,
    card_publication: Callable[[AgentBot], asyncio.Queue[tuple[int, dict[str, object]]]],
) -> None:
    """Skip a recalled selection only in graph evidence, not ordinary history or an unrecalled graph episode."""
    interrupted = source == "interrupted-selection"
    goal = source.startswith("goal-")
    human = source.endswith("human")

    async def fail() -> None:
        msg = "Model failed after writing"
        raise ProviderError(msg, provider="openai", status_code=401)

    steps = [TextDelta("Partial answer."), Await(fail)] if interrupted else answer("Acknowledged.")
    scripts = (
        [
            calls(tool_call("start_goal", "proposal", goal="Review the Atlas report")),
            calls(tool_call("wait_goal", "wait", reason="Pending review")),
            steps,
        ]
        if goal
        else [steps]
    )
    turn = await _turn(tmp_path, monkeypatch, streaming=True, scripts={"default": scripts}, seed_source=False)
    bot = turn.bot
    if recalled:
        bot.config.memory.recall = ["knowledge_graph"]
        bot.config.knowledge_graph.model = "default"
        bot.config.agents["general"].knowledge_graph = True
    published = card_publication(bot) if goal else None
    target = _target()
    room = bot.client.rooms[target.room_id]
    sender = "@user:localhost"
    journal = bot.journal_principal()
    await admit_room_membership(journal, target.room_id, "join")
    await journal.admit(
        InboundEvent(
            event_id="$event",
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=sender,
            origin_server_ts=1,
            source={},
        ),
    )
    value = "Atlas internal routing code 731"
    selection = InteractiveSelection("$question", "Use the Atlas report?", "1", "Yes", value, None)
    prompt = build_selection_prompt(selection)
    if human:
        request = _plain_request(target)
        envelope = replace(request.response_envelope, body=f"The user selected: {value}")
        await turn.runner.generate_response(replace(request, prompt=prompt, response_envelope=envelope))
    else:
        selections = unwrap_extracted_collaborator(bot._interactive_selections)
        selection_target = selections._interactive_selection_target(target.room_id, selection)
        if source == "replayed-selection":
            await _retire_selection_acknowledgement(turn, selection, selection_target, sender)
        await selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=make_ingress_facts(sender),
            source_event_id="$event",
            response_target=selection_target,
        )

    storage = turn.runner.deps.state_writer.create_storage(None)
    if published is not None:
        logged = await _approve_selection_goal(turn, target, published, graph_search)
    else:
        [logged] = storage.logged_runs(target.session_id)
    assert is_interrupted_replay_run(logged.run) is interrupted
    assert ((logged.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]) is recalled
    text = value if goal else "Use the Atlas report?"
    assert any(text in line.unredacted for line in utterances(logged.run))
    evidence = episode_text(bot.config, [logged], "conversation", agent_name="general")
    assert (text in evidence) is (human or not recalled), evidence


async def _retire_selection_acknowledgement(
    turn: _Turn,
    selection: InteractiveSelection,
    target: MessageTarget,
    sender: str,
) -> None:
    """Persist a real acknowledgement, then take over the journal before its selection runs."""
    bot = turn.bot
    selections = unwrap_extracted_collaborator(bot._interactive_selections)
    record = selections._selection_turn_record(
        selection,
        facts=make_ingress_facts(sender),
        source_event_id="$event",
        response_target=target,
    )
    visible = unwrap_extracted_collaborator(bot._visible_responses)
    ack = partial(
        visible.deliver_selection_acknowledgement,
        record,
        target=target,
        response_text=PROGRESS_PLACEHOLDER,
        delivery_turn_id="$event",
        ai_run_content={},
    )
    event_id, adopted_span = await ack()
    assert event_id is not None
    assert adopted_span is not None
    await _restart_reply_runtime(turn)
    assert await ack() == (event_id, None)


async def _approve_selection_goal(
    turn: _Turn,
    target: MessageTarget,
    cards: asyncio.Queue[tuple[int, dict[str, object]]],
    graph_search: AsyncMock,
) -> LoggedRun:
    """Approve the actual native proposal and read the fresh goal attempt it persisted."""
    _, card = cards.get_nowait()
    assert card["tool_name"] == "start_goal"
    approvals = turn.bot.journal_principal().approvals
    waiting = await approvals.approval_continuation_for_source("$event")
    assert waiting is not None
    assert any(GRAPH_TEXT in m.get_content_string() for m in turn.models["default"].requests[0].messages)
    graph_search.return_value = []
    ready = await _accept_published_call(turn.bot, waiting)
    await dispatch_approval(turn.runner.approvals, ready, target=target)
    storage = turn.runner.deps.state_writer.create_storage(None)
    [logged] = [item for item in storage.logged_runs(target.session_id) if item.run.run_id != waiting.run_id]
    return logged


def _agent_context(
    runner: ResponseRunner,
    request: ResponseRequest,
    target: MessageTarget,
    run_id: str,
) -> tuple[ResponseTurnContext, ToolRuntimeContext]:
    """Run a real agent turn with the same request handoff as a Matrix reply."""
    runtime = PreparedResponseRuntime(
        media_inputs=MediaInputs(),
        model_prompt=request.model_prompt or request.prompt,
        active_model_name="default",
        show_tool_calls=False,
        tool_context=runner.deps.tool_runtime.build_turn_context(
            target,
            user_id=request.user_id,
            turn_id=request.turn_id,
        ),
    )
    ctx = runner._agent_turn_context(
        request,
        runtime=runtime,
        run_id=run_id,
        active_event_ids=set(request.sources.logical_source_event_ids),
        knowledge=None,
        transient_enrichment_items=(),
        compaction_lifecycle=None,
    )
    return ctx, runtime.tool_context


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "restarts"),
    [(rl.SpanKind.REPLAY, 1), (rl.SpanKind.REGENERATION, 1), (rl.SpanKind.REGENERATION, 0), (rl.SpanKind.TURN, 0)],
    ids=["replay", "interrupted-edit", "new-edit", "new-turn"],
)
async def test_restart_recovery_seeds_only_the_attempts_of_the_resumed_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    kind: rl.SpanKind,
    restarts: int,
) -> None:
    """The real state writer recovers graph-derived prose before the new request's empty search."""
    bot = _bot(tmp_path)
    config = bot.config
    config.memory.recall = ["knowledge_graph"]
    config.knowledge_graph.model = "default"
    config.agents["general"].knowledge_graph = True
    graph_search.return_value = []
    runner = unwrap_extracted_collaborator(bot._response_runner)
    event_id = {rl.SpanKind.REPLAY: "$source", rl.SpanKind.REGENERATION: "$edit", rl.SpanKind.TURN: "$next"}[kind]
    target = _target(reply_to_event_id=event_id)
    prompt = "What happened to our new dome?"
    storage = runner.deps.state_writer.create_storage(None)
    scope = runner.deps.state_writer.history_scope()
    session = new_scope_session(session_id=target.session_id, scope=scope)
    marker = {RECALL_SOURCES_RUN_METADATA_KEY: ["knowledge_graph"]}
    checkpoint = RunRecord(
        run_id="before-restart",
        session_id=session.session_id,
        agent_id="general",
        metadata=build_matrix_run_metadata("$source", [], extra_metadata=marker),
        messages=[
            Message(role="user", content=prompt),
            Message(
                role="assistant",
                content=GRAPH_TEXT,
                tool_calls=[tool_call("calculate", "sum", action="add", a=1, b=2)],
            ),
        ],
    )
    await save_run_checkpoint(storage, session, checkpoint)
    handle = SimpleNamespace(
        span=SimpleNamespace(kind=kind),
        stopped_work=lambda: (),
        runtime=SimpleNamespace(
            interrupted_tool_calls=AsyncMock(return_value=()),
            restart_interruptions=AsyncMock(return_value=restarts),
        ),
    )
    request = replace(
        _plain_request(target, source_event_id=event_id),
        sources=ResponseSources(
            pending_event_ids=(event_id,),
            logical_source_event_ids=("$source" if kind is rl.SpanKind.REGENERATION else event_id,),
        ),
        prompt=prompt,
        matrix_run_metadata=marker,  # A caller-supplied copy cannot make a normal turn graph-exposed.
    )
    with monkeypatch.context() as patch:
        patch.setattr("mindroom.response_runner.current_span", lambda: handle)
        request = await runner._with_interrupted_attempt(
            request,
            session_id=session.session_id,
            history_scope=scope,
            execution_identity=None,
        )
    saved = storage.get_run(checkpoint.run_id)
    assert saved is not None
    assert saved.status is (RunStatus.completed if restarts else RunStatus.cancelled)
    ctx, tool_context = _agent_context(runner, request, target, "after-restart")
    model = ScriptedModel([answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    with tool_runtime_context(tool_context):
        result = await ai_response(ctx, bot.runtime_paths, config)

    assert result.completed is not None, result.text
    graph_search.assert_awaited_once()
    [sent] = model.requests
    assert all(not message.meta.recall_scopes for message in sent.messages)
    saw_earlier_reply = any(
        message.role == "assistant" and GRAPH_TEXT in message.get_content_string() for message in sent.messages
    )
    assert saw_earlier_reply is bool(restarts)
    [finished] = [row for row in storage.logged_runs(session.session_id) if row.run.run_id == "after-restart"]
    evidence = episode_text(config, [finished], "conversation", agent_name="general")
    assert (finished.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == (
        ["knowledge_graph"] if restarts else None
    ), evidence
    assert prompt in evidence
    assert (GRAPH_TEXT in evidence) is not bool(restarts)


async def _snapshot_first_prose(
    ctx: ResponseTurnContext,
    tool_context: ToolRuntimeContext,
    config: Config,
    paths: RuntimePaths,
    destination: Path,
) -> str:
    """Capture only what is durable while the first request has shown text but has not settled."""
    displayed: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    async def show(chunk: AIStreamChunk) -> None:
        if isinstance(chunk, TextDelta) and GRAPH_TEXT in chunk.text and not displayed.done():
            displayed.set_result(chunk.text)

    with tool_runtime_context(tool_context):
        running = asyncio.create_task(ai_response(ctx, paths, config, on_update=show))
    try:
        text = await asyncio.wait_for(displayed, timeout=8)
        shutil.copytree(paths.storage_root, destination, dirs_exist_ok=True)
    finally:
        running.cancel()
        with suppress(asyncio.CancelledError):
            await running

    return text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exposed", "source"),
    [(True, "human"), (False, "human"), (True, "managed"), (True, "rerun")],
)
async def test_restart_after_first_streamed_prose_carries_exposure_without_recovering_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    graph_search: AsyncMock,
    *,
    exposed: bool,
    source: str,
) -> None:
    """Copy storage mid-first request, before cancellation can save anything or a tool can run."""
    live = _bot(tmp_path / "live")
    restarted = _bot(tmp_path / "restarted")
    for bot in (live, restarted):
        bot.config.memory.recall = ["knowledge_graph"]
        bot.config.knowledge_graph.model = "default"
        bot.config.agents["general"].knowledge_graph = True
    graph_search.side_effect = [graph_search.return_value if exposed else [], []]
    model = ScriptedModel([[TextDelta(GRAPH_TEXT), Await(asyncio.Event().wait)], answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    target = _target(reply_to_event_id="$source")
    prompt = "What happened to our new dome?"
    request = replace(_plain_request(target, source_event_id="$source"), prompt=prompt)
    if source != "human":
        facts = (
            make_ingress_facts(
                "@mindroom_other:localhost",
                sender_entity_name="other",
                acting_requester_id=request.user_id,
            )
            if source == "managed"
            else make_ingress_facts(request.user_id, source_kind="rerun")
        )
        request = replace(request, response_envelope=replace(request.response_envelope, origin=facts.origin))
    live_runner = unwrap_extracted_collaborator(live._response_runner)
    ctx, tool_context = _agent_context(live_runner, request, target, "first-request")
    text = await _snapshot_first_prose(
        ctx,
        tool_context,
        live.config,
        live.runtime_paths,
        restarted.runtime_paths.storage_root,
    )

    runner = unwrap_extracted_collaborator(restarted._response_runner)
    storage = runner.deps.state_writer.create_storage(None)
    checkpoint = storage.get_run("first-request")
    handle = SimpleNamespace(
        span=SimpleNamespace(kind=rl.SpanKind.REPLAY),
        stopped_work=lambda: (Segment("answer", text),),
        runtime=SimpleNamespace(
            interrupted_tool_calls=AsyncMock(return_value=()),
            restart_interruptions=AsyncMock(return_value=1),
        ),
    )
    with monkeypatch.context() as patch:
        patch.setattr("mindroom.response_runner.current_span", lambda: handle)
        replay = await runner._with_interrupted_attempt(
            request,
            session_id=target.session_id,
            history_scope=runner.deps.state_writer.history_scope(),
            execution_identity=None,
        )
    ctx, tool_context = _agent_context(runner, replay, target, "replayed-request")
    with tool_runtime_context(tool_context):
        result = await ai_response(ctx, restarted.runtime_paths, restarted.config)
    assert result.completed is not None, result.text

    first, resumed = model.requests
    assert any(message.meta.recall_scopes for message in first.messages) is exposed
    assert all(not message.meta.recall_scopes for message in resumed.messages)
    assert any(message.role == "user" and GRAPH_TEXT in message.get_content_string() for message in resumed.messages)
    assert all(message.role != "assistant" for message in resumed.messages)
    [finished] = [row for row in storage.logged_runs(target.session_id) if row.run.run_id == "replayed-request"]
    evidence = episode_text(restarted.config, [finished], "conversation", agent_name="general")
    assert (finished.run.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == (
        ["knowledge_graph"] if exposed else None
    ), evidence
    assert (prompt in evidence) is (source == "human")
    assert (GRAPH_TEXT in evidence) is not exposed
    if exposed:
        assert checkpoint is not None
        assert checkpoint.status is RunStatus.cancelled
        assert (checkpoint.metadata or {}).get(RECALL_SOURCES_RUN_METADATA_KEY) == ["knowledge_graph"]
        assert not checkpoint.tools
        assert all(GRAPH_TEXT not in message.get_content_string() for message in checkpoint.messages)
        saved = storage.get_run(checkpoint.run_id)
        assert saved is not None
        assert not is_model_history_visible_run(saved)
    else:
        assert checkpoint is None

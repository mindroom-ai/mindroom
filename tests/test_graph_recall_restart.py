"""An interrupted agent turn carries its already-recorded graph exposure into restart recovery."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from mindroom import reply_lifecycle as rl
from mindroom.ai import ai_response
from mindroom.history.run_checkpoint import save_run_checkpoint
from mindroom.history.storage import new_scope_session
from mindroom.llm.messages import Message
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.media_inputs import MediaInputs
from mindroom.reply_turn.request import PreparedResponseRuntime
from mindroom.response_sources import ResponseSources
from mindroom.response_turn import build_matrix_run_metadata
from mindroom.run_metadata_keys import GRAPH_RECALL_RUN_METADATA_KEY
from mindroom.tool_system.runtime_context import tool_runtime_context
from tests.fakes.scripted_model import ScriptedModel, answer, tool_call
from tests.response_runner_helpers import _bot, _plain_request, _target
from tests.support.composable_graph_memory import GRAPH_TEXT, episode_text
from tests.support.composable_graph_memory import graph_search as graph_search  # noqa: PLC0414 - pytest fixture
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from pathlib import Path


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
    config.memory.backend = "knowledge_graph"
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
    marker = {GRAPH_RECALL_RUN_METADATA_KEY: True}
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
        run_id="after-restart",
        active_event_ids=set(request.sources.logical_source_event_ids),
        knowledge=None,
        transient_enrichment_items=(),
        compaction_lifecycle=None,
    )
    model = ScriptedModel([answer(GRAPH_TEXT)])
    install_model_providers(monkeypatch, {"default": model})
    with tool_runtime_context(runtime.tool_context):
        result = await ai_response(ctx, bot.runtime_paths, config)

    assert result.completed is not None, result.text
    graph_search.assert_awaited_once()
    [sent] = model.requests
    assert all(message.meta.graph_recall_scope is None for message in sent.messages)
    saw_earlier_reply = any(
        message.role == "assistant" and GRAPH_TEXT in message.get_content_string() for message in sent.messages
    )
    assert saw_earlier_reply is bool(restarts)
    [finished] = [row for row in storage.logged_runs(session.session_id) if row.run.run_id == "after-restart"]
    evidence = episode_text(config, [finished], "conversation", agent_name="general")
    assert (finished.run.metadata or {}).get(GRAPH_RECALL_RUN_METADATA_KEY) is (True if restarts else None), evidence
    assert prompt in evidence
    assert (GRAPH_TEXT in evidence) is not bool(restarts)

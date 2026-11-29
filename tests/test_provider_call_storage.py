"""Provider-attempt detail remains separate from the billing counters and replay messages."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, override

import pytest

from mindroom.agent_loop.helper import complete_prompt
from mindroom.agent_loop.model_loop import NO_HOOKS, run_model_loop
from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.tools import PreparedTools
from mindroom.history.compaction import scope_usage_recorder
from mindroom.history.summary_call import request_compaction_summary
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ProviderCallSink
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.usage import ProviderCall, RunMetrics
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.stats_storage import UsageSessionRow, UsageStorageSource, iter_usage_storage_rows
from mindroom.usage.storage import carry_request_usage
from tests.fakes.scripted_model import ScriptedModel, answer, usage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.llm.provider import StreamEvent
    from mindroom.session_storage.store import ConversationStore
    from mindroom.usage.stats_storage import UsageRunNode


def _call(attempt_id: str) -> ProviderCall:
    return ProviderCall(
        provider_attempt_id=attempt_id,
        provider="test-provider",
        started_at=123.0,
        duration_ms=30.0,
        outcome="completed",
    )


def _nodes(store: ConversationStore, *, team: bool = False) -> dict[str | None, UsageRunNode]:
    source = UsageStorageSource(
        path=store.path,
        path_label=store.path.name,
        scope="team" if team else "shared_agent",
        source_agent_id=None if team else "agent",
        allowed_agent_ids=frozenset({"agent"}),
        requester_isolated=False,
    )
    [row] = iter_usage_storage_rows(source)
    assert isinstance(row, UsageSessionRow)
    assert row.runs_available
    nodes = {node.run_id: node for node in row.runs}
    assert len(nodes) == len(row.runs)
    return nodes


def test_run_attempts_survive_reload_resave_and_fold(tmp_path: Path) -> None:
    """Reload mutable per-run attempts and replace the ledger snapshot even after the original message leaves."""
    store = create_state_storage("agent", tmp_path, HistoryScope(kind="agent", scope_id="agent"))
    session = ConversationSession(session_id="scope", kind="agent", owner_id="agent")
    metrics = usage(5, 2)
    message = Message(role="assistant", content="private reply", metrics=metrics)
    run = RunRecord(
        run_id="run",
        agent_id="agent",
        status=RunStatus.paused,
        messages=[message],
        metrics=RunMetrics(tokens=metrics.tokens),
        provider_calls=[_call("first")],
    )
    saved = run.to_dict()
    assert saved["provider_calls"] == [_call("first").to_dict()]
    assert "provider_calls" not in json.dumps(saved["messages"])
    assert "provider_calls" not in RunRecord(run_id="legacy").to_dict()
    assert store.save_run(session, run, record_usage=True) == "written"
    loaded = store.get_run("run")
    assert isinstance(loaded, RunRecord)
    assert loaded.provider_calls == run.provider_calls
    carry_request_usage(loaded, loaded.messages)
    loaded.messages.clear()
    loaded.provider_calls.append(_call("second"))
    assert store.save_run(session, loaded, record_usage=True) == "written"
    assert store.save_run(session, loaded, record_usage=True) == "written"

    node = _nodes(store)["run"]
    assert node.metrics["total_tokens"] == 7
    assert node.requests is not None
    assert len(node.requests) == 1
    assert node.provider_calls == (_call("first"), _call("second"))
    assert run.provider_calls == [_call("first")]


@pytest.mark.parametrize(
    "malformed",
    [None, {}, [42], [_call("valid").to_dict(), {**_call("invalid").to_dict(), "prompt": "private"}]],
)
def test_bad_or_absent_attempt_detail_does_not_discard_other_usage(tmp_path: Path, malformed: object) -> None:
    """A malformed sidecar does not make the ledger's existing counters or request detail unavailable."""
    store = create_state_storage("agent", tmp_path, HistoryScope(kind="agent", scope_id="agent"))
    session = ConversationSession(session_id="scope", kind="agent", owner_id="agent")
    metrics = usage(5, 2)
    run = RunRecord(
        run_id="run",
        agent_id="agent",
        messages=[Message(role="assistant", content="legacy", metrics=metrics)],
        metrics=RunMetrics(tokens=metrics.tokens),
    )
    assert store.save_run(session, run, record_usage=True) == "written"
    if malformed is not None:
        with store.transaction(write=True) as connection:
            connection.execute(
                "UPDATE agent_sessions_usage SET usage_data = json_set(usage_data, '$.provider_calls', json(?))",
                (json.dumps(malformed),),
            )
        assert not RunRecord.from_dict({**run.to_dict(), "provider_calls": malformed}).provider_calls
    node = _nodes(store)["run"]
    assert node.provider_calls is None
    assert node.metrics["total_tokens"] == 7
    assert node.requests is not None
    assert node.requests[0].metrics["total_tokens"] == 7


class _AttemptModel(ScriptedModel):
    @override
    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        sink = request.provider_call_sink
        assert sink is not None
        call = _call(f"attempt-{len(self.requests)}")
        sink.record(replace(call, run_id=sink.run_id, parent_run_id=sink.parent_run_id))
        async for event in super().stream(request):
            yield event


@pytest.mark.asyncio
async def test_shared_template_does_not_mix_leader_and_member_attempts(tmp_path: Path) -> None:
    """Each model loop owns its sink even when its template carries a different run's sink."""
    store = create_state_storage("team", tmp_path, HistoryScope(kind="team", scope_id="team"))
    session = ConversationSession(session_id="scope", kind="team", owner_id="team")
    model = _AttemptModel([answer("leader reply"), answer("member reply")])
    leader = TeamRunRecord(run_id="leader", team_id="team", metrics=RunMetrics())
    member = RunRecord(run_id="member", agent_id="agent", parent_run_id=leader.run_id, metrics=RunMetrics())
    for record in (leader, member):
        template = model.requests[0] if model.requests else ModelRequest(messages=())
        messages = [Message(role="user", content="prompt")]
        async for _event in run_model_loop(
            model,
            messages,
            PreparedTools(functions={}),
            record=record,
            run=RunContext(run_id=record.run_id, session=UnstoredSession("scope"), parent_run_id=record.parent_run_id),
            hooks=NO_HOOKS,
            max_tool_calls_per_turn=None,
            request_template=template,
        ):
            pass
        record.messages = messages
        record.status = RunStatus.completed
    for record in (member, leader):
        assert store.save_run(session, record, record_usage=True) == "written"

    nodes = _nodes(store, team=True)
    assert nodes["leader"].provider_calls == (replace(_call("attempt-0"), run_id="leader"),)
    assert nodes["member"].provider_calls == (replace(_call("attempt-1"), run_id="member", parent_run_id="leader"),)


@pytest.mark.asyncio
async def test_helpers_record_attempts_beside_requests(tmp_path: Path) -> None:
    """Prompt helpers and compaction use their own sinks, even if a summary forks another request."""
    store = create_state_storage("agent", tmp_path, HistoryScope(kind="agent", scope_id="agent"))
    session = ConversationSession(session_id="scope", kind="agent", owner_id="agent")
    model = _AttemptModel([answer("routing", usage(2, 1)), answer("summary")])
    helper = await complete_prompt(model, "private prompt", run_id="helper")
    for _ in range(2):
        store.save_independent_usage(
            session_id="scope",
            usage_id="routing:helper",
            kind="routing",
            requester_id=None,
            usage=helper.usage,
            initial_session=session,
        )
    unrelated: list[ProviderCall] = []
    request = ModelRequest(messages=(), provider_call_sink=ProviderCallSink(record=unrelated.append, run_id="reply"))
    summary_text = await request_compaction_summary(
        model=model,
        request=request,
        timeout_seconds=3,
        on_usage=scope_usage_recorder(store, "scope"),
    )
    assert summary_text == "summary"

    nodes = _nodes(store)
    [summary] = [node for node in nodes.values() if node.kind == "compaction_summary"]
    assert unrelated == []
    assert summary.requests is None
    assert summary.provider_calls == (_call("attempt-1"),)
    assert nodes["routing:helper"].requests is not None
    assert nodes["routing:helper"].provider_calls == (replace(_call("attempt-0"), run_id="helper"),)

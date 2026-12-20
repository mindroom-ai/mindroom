"""Provider-attempt detail remains separate from the billing counters and replay messages."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_loop.helper import complete_prompt
from mindroom.agent_loop.model_loop import NO_HOOKS, run_model_loop
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_loop.tools import PreparedTools
from mindroom.history.compaction import scope_usage_recorder
from mindroom.history.summary_call import CompactionDeadline, request_compaction_summary
from mindroom.history.types import HistoryScope
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.llm.usage import RunMetrics
from mindroom.session_storage.agent_storage import create_state_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.usage.stats_storage import UsageSessionRow, UsageStorageSource, iter_usage_storage_rows
from mindroom.usage.storage import carry_request_usage
from tests.fakes.scripted_model import ScriptedModel, answer, usage
from tests.providers.golden_support import pipeline_provider

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.store import ConversationStore
    from mindroom.usage.stats_storage import UsageRunNode


def _nodes(store: ConversationStore, *, team: bool = False) -> dict[str | None, UsageRunNode]:
    [row] = iter_usage_storage_rows(
        UsageStorageSource(
            path=store.path,
            path_label=store.path.name,
            scope="team" if team else "shared_agent",
            source_agent_id=None if team else "agent",
            allowed_agent_ids=frozenset({"agent"}),
            requester_isolated=False,
        ),
    )
    assert isinstance(row, UsageSessionRow)
    assert row.runs_available
    nodes = {node.run_id: node for node in row.runs}
    assert len(nodes) == len(row.runs)
    return nodes


async def _dispatch(
    model: ModelProvider,
    record: AnyRunRecord,
    session: ConversationSession,
    template: ModelRequest,
) -> None:
    record.messages.append(Message(role="user", content="prompt"))
    async for _ in run_model_loop(
        model,
        record.messages,
        PreparedTools(functions={}),
        record=record,
        run=RunContext(run_id=record.run_id, session=session, parent_run_id=record.parent_run_id),
        hooks=NO_HOOKS,
        max_tool_calls_per_turn=None,
        request_template=template,
    ):
        pass


@pytest.mark.asyncio
async def test_team_attempts_remain_run_local_across_reload_and_resave(tmp_path: Path) -> None:
    """Leader and member keep their own calls, even after reusing a template and folding older messages."""
    store = create_state_storage("team", tmp_path, HistoryScope(kind="team", scope_id="team"))
    session = ConversationSession(session_id="scope", kind="team", owner_id="team")
    adapter = ScriptedModel([answer("leader", usage(5, 2)), answer("member"), answer("leader again")])
    model = pipeline_provider(adapter)
    template = ModelRequest(messages=())
    leader = TeamRunRecord(run_id="leader", team_id="team", status=RunStatus.paused, metrics=RunMetrics())
    await _dispatch(model, leader, session, template)
    [first] = leader.provider_calls
    assert store.save_run(session, leader, record_usage=True) == "written"
    loaded = store.get_run("leader")
    assert isinstance(loaded, TeamRunRecord)
    carry_request_usage(loaded, loaded.messages)
    loaded.messages.clear()

    # Reuse the earlier sink, not the adapter's attempt-local on_send wrapper.
    template = replace(template, provider_call_sink=adapter.requests[0].provider_call_sink)
    member = RunRecord(run_id="member", agent_id="agent", parent_run_id="leader", metrics=RunMetrics())
    await _dispatch(model, member, session, template)
    member.status = RunStatus.completed
    assert store.save_run(session, member, record_usage=True) == "written"
    await _dispatch(model, loaded, session, template)
    for _ in range(2):
        assert store.save_run(session, loaded, record_usage=True) == "written"

    nodes = _nodes(store, team=True)
    leader_row, member_row = nodes["leader"], nodes["member"]
    assert leader_row.provider_calls is not None
    assert member_row.provider_calls is not None
    first_stored, second = leader_row.provider_calls
    [member_call] = member_row.provider_calls
    assert first_stored == first
    assert first.run_id == second.run_id == "leader"
    assert (member_call.run_id, member_call.parent_run_id) == ("member", "leader")
    assert len({first.provider_attempt_id, second.provider_attempt_id, member_call.provider_attempt_id}) == 3
    assert leader.provider_calls == [first]
    assert leader_row.metrics["total_tokens"] == 7
    assert leader_row.requests is not None
    [folded] = leader_row.requests
    assert folded.metrics["total_tokens"] == 7


@pytest.mark.asyncio
async def test_helper_and_compaction_ledger_keep_attempts_beside_usage(tmp_path: Path) -> None:
    """Helpers upsert by usage ID, and an unbilled compaction still records its dispatch separately."""
    store = create_state_storage("agent", tmp_path, HistoryScope(kind="agent", scope_id="agent"))
    session = ConversationSession(session_id="scope", kind="agent", owner_id="agent")
    adapter = ScriptedModel([answer("routing", usage(2, 1)), answer("summary")])
    model = pipeline_provider(adapter)
    helper = await complete_prompt(model, "private prompt", run_id="helper")
    [helper_call] = helper.usage.provider_calls
    assert helper_call.run_id == "helper"
    for _ in range(2):
        store.save_independent_usage(
            session_id="scope",
            usage_id="routing:helper",
            kind="routing",
            requester_id=None,
            usage=helper.usage,
            initial_session=session,
        )
    template = ModelRequest(
        messages=[Message(role="user", content="Summarize this conversation.")],
        provider_call_sink=adapter.requests[0].provider_call_sink,
    )
    await request_compaction_summary(
        model=model,
        request=template,
        deadline=CompactionDeadline(3),
        on_usage=scope_usage_recorder(store, "scope"),
    )

    # Simulate one malformed entry written beside a valid attempt. Usage and requests must remain readable.
    with store.transaction(write=True) as connection:
        connection.execute(
            "UPDATE agent_sessions_usage SET usage_data = json_set(usage_data, '$.provider_calls', "
            "json_array(42, json_extract(usage_data, '$.provider_calls[0]'))) WHERE run_id = 'routing:helper'",
        )
    nodes = _nodes(store)
    [summary] = [node for node in nodes.values() if node.kind == "compaction_summary"]
    assert summary.provider_calls is not None
    [summary_call] = summary.provider_calls
    assert summary_call.run_id is None
    assert summary.requests is None
    routing = nodes["routing:helper"]
    assert routing.provider_calls == helper.usage.provider_calls
    assert routing.metrics["total_tokens"] == 3
    assert routing.requests is not None
    [request] = routing.requests
    assert request.metrics["total_tokens"] == 3

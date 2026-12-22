"""Approval continuations clean up when a step fails: a team resume finalizes consumption, an agent one closes its run."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.delegation.state import DelegationState
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.types import HistoryScope
from mindroom.llm.provider import TextDelta
from mindroom.llm.runs import RunStatus, TeamRunRecord
from mindroom.reply_lifecycle import ReplyState
from mindroom.response_turn import PausedAnswer
from mindroom.session_storage.types import ConversationSession
from mindroom.teams.resume import continue_paused_team_run
from mindroom.teams.spec import TeamMode
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.delegation_helpers import turn_tool_context
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers
from tests.test_approval_turn_continuation import (
    _add,
    _approval_execution,
    _approved_add_continuation,
    _paused_turn,
    _usage_config,
)
from tests.test_approval_turn_continuation import (
    _identity as _approval_identity,
)
from tests.test_approved_run_setup import _add_helper, _chat, _delegate, _DeskTools, _helper_rows, _publish

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.llm.provider import ModelRequest, StreamEvent
    from mindroom.tool_system.events import StructuredStreamChunk


def _identity() -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )


def _config() -> Config:
    return Config(agents={"general": AgentConfig(display_name="General", rooms=[])})


@pytest.mark.asyncio
async def test_team_approval_finalizes_consumption_after_member_assembly_fails(tmp_path: Path) -> None:
    """A team resume whose members cannot be assembled still finalizes consumption, and that failure surfaces."""
    config = _config()
    paths = test_runtime_paths(tmp_path)
    identity = _identity()
    scope = ScopeSessionContext(
        scope=HistoryScope(kind="team", scope_id="research"),
        storage=MagicMock(),
        session=ConversationSession(
            session_id="session-1",
            kind="team",
            owner_id="research",
            runs=[TeamRunRecord(run_id="run-1", session_id="session-1", status=RunStatus.paused, team_id=None)],
        ),
        session_id="session-1",
        storage_factory=lambda: MagicMock(),
    )
    finalized: list[bool] = []

    async def fail_finalization() -> None:
        finalized.append(True)
        msg = "consumption finalization failed"
        raise RuntimeError(msg)

    with (
        patch("mindroom.teams.resume.load_scope_session", return_value=scope),
        patch("mindroom.teams.resume.resolve_exact_team_members", side_effect=RuntimeError("assembly failed")),
        patch("mindroom.teams.resume.finalize_consumption", new=fail_finalization),
        pytest.raises(RuntimeError, match="consumption finalization failed"),
    ):
        await continue_paused_team_run(
            member_names=("general",),
            mode=TeamMode.COORDINATE,
            config=config,
            runtime_paths=paths,
            execution_identity=identity,
            session_id="session-1",
            run_id="run-1",
            user_id=identity.requester_id,
            configured_team_name="research",
            model_name="default",
            refresh_scheduler=None,
            history_scope=scope.scope,
            progress=None,
            member_model_names=None,
            approval_calls=(),
            prior_tool_trace=(),
            prior_presentation_state=None,
            show_tool_calls=True,
            system_enrichment_items=(),
            quiet=False,
        )

    assert finalized == [True]


@pytest.mark.asyncio
async def test_an_agent_continuation_whose_publication_fails_closes_its_run_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model request is closed before a failure in the approval's progress callback escapes."""
    closed = asyncio.Event()

    class Model(ScriptedModel):
        async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
            if not self.requests:
                async for event in super().stream(request):
                    yield event
                return
            try:
                yield TextDelta("Working.")
                await asyncio.Event().wait()
            finally:
                closed.set()

    paths, config = _usage_config(tmp_path)
    identity = _approval_identity("publication-failure")
    install_model_providers(monkeypatch, {"default": Model([_add("approved", 1, 1)])})
    paused = await _paused_turn(config, paths, identity, "Add them.")

    async def progress(chunk: StructuredStreamChunk) -> None:
        if "Working." in chunk.content:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _approval_execution(tmp_path, config, paths).continue_run(
            _approved_add_continuation(paused, identity, "approval-publication"),
            paused_answer=PausedAnswer(text=paused.response_text, tool_trace=paused.tool_trace),
            tool_context=turn_tool_context(config, paths, identity),
            progress=progress,
            quiet=False,
            system_enrichment_items=(),
        )
    assert closed.is_set()


@pytest.mark.asyncio
async def test_stopping_a_reply_ends_its_approved_subagent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop reaches the approved child before the parent has resumed its model loop."""
    working, ended = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        working.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    async with _chat(tmp_path, monkeypatch, _delegate(), answer("Never sent.")) as chat:
        helper = _add_helper(chat, _publish(), answer("Never sent."))
        await chat.say()
        monkeypatch.setattr(_DeskTools, "during", hold)
        approval = asyncio.create_task(chat.decide(one=True))
        await asyncio.wait_for(working.wait(), 10)
        await chat.stop()
        await asyncio.wait_for(approval, 10)

        assert ended.is_set()
        assert len(helper.requests) == 1
        assert (await chat.shown()).state is ReplyState.CANCELLED
        [parent] = chat.rows()
        [child] = DelegationState.from_metadata(parent.metadata).children
        assert child.status == "cancelled"
        rows = _helper_rows(chat)
        assert rows
        assert all(row.status is not RunStatus.paused for row in rows)


@pytest.mark.asyncio
async def test_a_switch_after_an_approval_keeps_its_child_settled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fresh attempt must not copy the child state from before the approval."""
    switch = tool_call("thread_model", "switch", action="switch", model_name="large", when="after-toolcall")
    async with _chat(tmp_path, monkeypatch, _delegate(), calls(switch), answer("All done.")) as chat:
        _add_helper(chat, _publish(), answer("Published."))
        await chat.say()
        await chat.decide(one=True)

        assert (await chat.shown()).body.endswith("All done.")
        assert chat.raised == []
        spent, final = chat.rows()
        [child] = DelegationState.from_metadata(spent.metadata).children
        [carried] = DelegationState.from_metadata(final.metadata).children
        assert carried.child_agent_name == child.child_agent_name
        assert carried.status == child.status == "completed"

"""An approval resume sends the native replay policy the paused request ran with, when its route still holds.

Under that policy the request replays the stored checkpoint in place of the transcript it covers. The agent cases
resume a stored paused run; the team case pauses a ``squad`` turn on its checker's approval and resumes it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import pytest

from mindroom import ai
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig
from mindroom.event_journal.approval_calls import ApprovalCall, ApprovalDecision
from mindroom.history.replay import scope_visible_runs
from mindroom.history.storage import new_scope_session
from mindroom.history.types import HistoryScope
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.provider import Capabilities, NativeCompactionReplay, TurnCompleted
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord, ToolExecution
from mindroom.native_compaction import replay_basis, request_replay_basis
from mindroom.response_turn import (
    CompletedApprovalRun,
    PausedAnswer,
    PausedRun,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnResume,
)
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.fakes.scripted_model import ScriptedModel, ScriptStep, answer, calls, tool_call
from tests.history_helpers import _team_session, record_native_checkpoint
from tests.identity_helpers import entity_ids
from tests.providers.openai_family_support import responses_adapter
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths
from tests.support.sessions import seed_session
from tests.support.turn_mocks import install_model_providers
from tests.team_turn_helpers import SESSION_ID, delegate, member_approval, squad_turn
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelRequest, StreamEvent

pytestmark = pytest.mark.asyncio

_TRANSCRIPT = "Original canonical transcript"
_CHECKPOINT = {"type": "compaction", "id": "cmp_1", "encrypted_content": "checkpoint-bytes"}


@dataclass(frozen=True)
class _Compaction:
    """A route that compacts natively; ``route`` is what the rebuilt model would replay."""

    route: str

    def native_compaction_settings(
        self,
        *,
        threshold: int | None,
        history_generation: str,
        allow_authored: bool,
    ) -> NativeCompactionReplay | None:
        del history_generation, allow_authored
        if threshold is None:
            return None
        return NativeCompactionReplay(route=self.route, threshold=threshold)


class _RecordingModel(ScriptedModel):
    """A scripted provider that records each response's replay policy on it, as the Responses adapter does."""

    def __init__(
        self,
        turns: Sequence[Sequence[ScriptStep]],
        *,
        checkpoint_turns: Sequence[int] = (),
        capabilities: Capabilities,
        native_history_route: _Compaction,
    ) -> None:
        super().__init__(list(turns), capabilities=capabilities, native_history_route=native_history_route)
        self._checkpoint_turns = frozenset(checkpoint_turns)
        self._turn_index = 0

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Yield the next scripted turn, its completed response carrying the request's native settings."""
        turn_index = self._turn_index
        self._turn_index += 1
        items = [_CHECKPOINT] if turn_index in self._checkpoint_turns else []
        async for event in super().stream(request):
            if isinstance(event, TurnCompleted):
                event.message.meta = replace(event.message.meta, portable_replay=request.portable_replay)
                record_native_checkpoint(event.message, items, request.native_compaction)
            yield event


def _compacting_model(
    route: str = "route-a",
    turns: Sequence[Sequence[ScriptStep]] = (answer("Ready"),),
    *,
    checkpoint_turns: Sequence[int] = (),
) -> _RecordingModel:
    """Return a scripted provider whose route compacts natively and records each response's replay policy."""
    return _RecordingModel(
        list(turns),
        checkpoint_turns=checkpoint_turns,
        capabilities=Capabilities(native_compaction=True),
        native_history_route=_Compaction(route),
    )


def _paused_record(*, saved: dict[str, object] | None, portable: object = None) -> RunRecord:
    """Return a run paused on ``lookup`` whose last response recorded the given native provenance."""
    provider_data: dict[str, object] = {}
    if saved is not None:
        provider_data["mindroom_native_compaction"] = saved
    if portable is not None:
        provider_data["mindroom_portable_replay"] = portable
    tool = ToolExecution(tool_call_id="call-1", tool_name="lookup", tool_args={}, requires_confirmation=True)
    return RunRecord(
        run_id="run-1",
        session_id="session-1",
        status=RunStatus.paused,
        messages=[
            Message(role="system", content="You are General."),
            Message(role="user", content="Look up the port"),
            Message.from_dict(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                    ],
                    "provider_data": provider_data,
                },
            ),
        ],
        tools=[tool],
    )


def _checkpointed_messages() -> list[Message]:
    """Return an earlier finished exchange whose answer route-a compacted natively, after the transcript it covers."""
    checkpoint = {"route": "route-a", "threshold": 1024, "checkpoint_prefix": True, "items": [_CHECKPOINT]}
    return [
        Message(role="user", content=_TRANSCRIPT),
        Message(role="assistant", content="Noted.", meta=MessageMeta(native_compaction=checkpoint)),
    ]


def _checkpointed_run() -> RunRecord:
    """Return an earlier finished run of ``general`` holding the checkpointed exchange."""
    return RunRecord(
        run_id="run-0",
        agent_id="general",
        session_id="session-1",
        status=RunStatus.completed,
        messages=_checkpointed_messages(),
    )


def _responses_input(tmp_path: Path, request: ModelRequest) -> list[Any]:
    """Return the ``input`` a Responses route sends for ``request``, the projection that replays checkpoints."""
    return responses_adapter(tmp_path)._request_kwargs(request)["input"]


async def _resume_agent(
    paused: RunRecord,
    config: Config,
    paths: RuntimePaths,
    identity: ToolExecutionIdentity,
) -> None:
    """Continue the stored request through the response turn that owns its replay policy."""
    result = await ai.ai_response(
        ResponseTurnContext(
            entity_label="general",
            session_id=paused.session_id,
            run_id=paused.run_id,
            correlation_id=paused.run_id,
            reply_to_event_id=None,
            room_id=identity.room_id,
            thread_id=identity.resolved_thread_id,
            requester_id=identity.requester_id,
            matrix_run_metadata=paused.metadata,
            execution_identity=identity,
            active_model_name="default",
        ),
        paths,
        config,
        resume=TurnResume(
            paused=PausedRun(
                record=paused,
                model=turn_model(config, paths, "general"),
                calls=(ApprovalCall("call-1", "lookup", "general", 2**62, ApprovalDecision.DENIED, "Declined"),),
                required_tool_names=(),
                answer=PausedAnswer(text=paused.content or ""),
                replay_history=True,
            ),
            include_folded_tool_outputs=False,
        ),
    )
    assert result.failed is None
    assert result.completed is not None


async def _resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: ScriptedModel,
    paused: RunRecord,
    *,
    history: tuple[RunRecord, ...] = (),
) -> None:
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "defaults": {"tools": []},
                "memory": {"backend": "none"},
                "agents": {"general": {"display_name": "General", "tools": ["calculator"]}},
                "models": {"default": {"provider": "synthetic", "id": "synthetic"}},
            },
        ),
        paths,
    )
    entity_ids(config, paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    install_model_providers(monkeypatch, {"default": model})
    store = create_session_storage("general", config, paths, identity)
    session = new_scope_session(session_id="session-1", scope=HistoryScope(kind="agent", scope_id="general"))
    for run in (*history, paused):
        store.save_run(session, run, record_usage=False)
    await _resume_agent(paused, config, paths, identity)


@pytest.mark.parametrize("disable_before_pause", [False, True])
async def test_a_rebuilt_approval_resumes_the_paused_requests_native_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    disable_before_pause: bool,
) -> None:
    """The resume compacts at the paused request's threshold; a request that ran without compaction stays without.

    Compacting, it replays the stored checkpoint in place of the transcript it covers; without, the full transcript.
    """
    saved = {"route": "route-a", "threshold": None if disable_before_pause else 1024}
    model = _compacting_model()

    earlier = _checkpointed_run()
    await _resume(tmp_path, monkeypatch, model, _paused_record(saved=saved), history=(earlier,))

    [request] = model.requests
    expected = (
        None
        if disable_before_pause
        else NativeCompactionReplay(route="route-a", threshold=1024, basis=replay_basis(None, [earlier]))
    )
    assert request.native_compaction == expected
    replay = _responses_input(tmp_path, request)
    assert (_CHECKPOINT in replay) is not disable_before_pause
    assert (_TRANSCRIPT in json.dumps(replay)) is disable_before_pause


async def test_a_route_change_on_rebuild_replays_without_the_stored_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rebuilt model on another route cannot replay the paused route's checkpoints, so the resume sends none."""
    model = _compacting_model("route-b")
    paused = _paused_record(saved={"route": "route-a", "threshold": 1024})

    await _resume(tmp_path, monkeypatch, model, paused, history=(_checkpointed_run(),))

    [request] = model.requests
    assert request.native_compaction is None
    replay = _responses_input(tmp_path, request)
    assert _CHECKPOINT not in replay
    assert _TRANSCRIPT in json.dumps(replay)


@pytest.mark.parametrize(
    ("portable", "expected"),
    [(True, True), (False, False), (None, False), ("false", False)],
    ids=["bounded", "unbounded", "legacy", "malformed"],
)
async def test_a_rebuilt_approval_keeps_the_paused_requests_replay_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    portable: object,
    *,
    expected: bool,
) -> None:
    """Portable replay follows the provenance the paused response recorded; without it, stored continuation holds."""
    model = _compacting_model()

    await _resume(tmp_path, monkeypatch, model, _paused_record(saved=None, portable=portable))

    [request] = model.requests
    assert request.portable_replay is expected


@pytest.mark.usefixtures("squad_probe")
async def test_a_team_approval_resumes_the_paused_leader_requests_native_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resumed leader request runs under its paused request's native policy and replays the same checkpoint.

    The leader's route compacts at the team's threshold, and the team's earlier answer holds that route's checkpoint;
    both leader requests replay it in place of the transcript it covers. The threshold the team's config holds at
    resume differs from the paused request's, so the resumed request proves the policy is restored, not re-derived.
    """
    leader = _compacting_model(
        turns=[delegate("call-team", "checker", "Touch it"), answer("The checker touched it.")],
    )
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=(),
        checker=[calls(tool_call("touch", "call-touch", label="dangerous")), answer("Touched.")],
        approval_rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
    )
    team.models["default"] = leader
    team.config.models["default"].context_window = 200_000
    team.config.defaults.compaction = CompactionConfig(threshold_tokens=30_000)
    earlier = TeamRunRecord(
        run_id="run-0",
        team_id="squad",
        status=RunStatus.completed,
        messages=_checkpointed_messages(),
    )
    seed_session(team.storage, _team_session(SESSION_ID, team_id="squad", runs=[earlier]))
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream(show_tool_calls=False)
    team.config.defaults.compaction = CompactionConfig(threshold_tokens=50_000)

    result = await team.resume(
        raised.value.paused,
        approved=True,
        approvals=(member_approval("call-touch", "dangerous"),),
    )

    assert isinstance(result, CompletedApprovalRun)
    paused, resumed = leader.requests
    assert paused.native_compaction == NativeCompactionReplay(
        route="route-a",
        threshold=30_000,
        basis=replay_basis(None, [earlier]),
    )
    assert paused.portable_replay is True
    assert (resumed.native_compaction, resumed.portable_replay) == (paused.native_compaction, paused.portable_replay)
    for request in (paused, resumed):
        replay = _responses_input(tmp_path, request)
        assert _CHECKPOINT in replay
        assert _TRANSCRIPT not in json.dumps(replay)


@pytest.mark.parametrize("checkpoint_before_pause", [False, True])
async def test_agent_resume_derives_basis_with_intervening_turn_or_falls_back_when_paused_has_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoint_before_pause: bool,
) -> None:
    """An intervening turn updates the resumed basis before a checkpoint, or forces canonical resume after one."""
    earlier = RunRecord(
        run_id="run-0",
        agent_id="general",
        session_id="session-1",
        status=RunStatus.completed,
        messages=[Message(role="user", content=_TRANSCRIPT), Message(role="assistant", content="First answer.")],
    )
    intervening = RunRecord(
        run_id="run-intervening",
        agent_id="general",
        session_id="session-1",
        status=RunStatus.completed,
        messages=[
            Message(role="user", content="Intervening question"),
            Message(role="assistant", content="Intervening answer"),
        ],
    )
    old_basis = replay_basis(None, [earlier])
    saved: dict[str, object] = {"route": "route-a", "threshold": 1024, "basis": old_basis}
    if checkpoint_before_pause:
        saved["checkpoint_prefix"] = True
        saved["items"] = [_CHECKPOINT]
    paused = replace(_paused_record(saved=saved, portable=True), agent_id="general")
    # Pause happened after ``earlier``; ``intervening`` completed while approval was pending.
    model = _compacting_model(checkpoint_turns=() if checkpoint_before_pause else (0,))
    paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "defaults": {"tools": []},
                "memory": {"backend": "none"},
                "agents": {"general": {"display_name": "General", "tools": ["calculator"]}},
                "models": {"default": {"provider": "synthetic", "id": "synthetic"}},
            },
        ),
        paths,
    )
    entity_ids(config, paths)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@user:localhost",
        room_id="!room:localhost",
        thread_id="$thread",
        resolved_thread_id="$thread",
        session_id="session-1",
    )
    install_model_providers(monkeypatch, {"default": model})
    store = create_session_storage("general", config, paths, identity)
    scope = HistoryScope(kind="agent", scope_id="general")
    session = new_scope_session(session_id="session-1", scope=scope)
    for run in (earlier, paused, intervening):
        store.save_run(session, run, record_usage=False)
    await _resume_agent(paused, config, paths, identity)

    [resumed_request] = model.requests
    if checkpoint_before_pause:
        assert resumed_request.native_compaction is None
        replay = _responses_input(tmp_path, resumed_request)
        assert _CHECKPOINT not in replay
        assert "Intervening question" in json.dumps(replay)
        assert "Intervening answer" in json.dumps(replay)
        return

    expected_basis = replay_basis(None, [earlier, intervening])
    assert resumed_request.native_compaction == NativeCompactionReplay(
        route="route-a",
        threshold=1024,
        basis=expected_basis,
    )
    reloaded = store.load_session("session-1")
    assert reloaded is not None
    visible = scope_visible_runs(reloaded)
    assert [run.run_id for run in visible] == ["run-0", "run-intervening", "run-1"]
    next_basis = request_replay_basis(None, visible, "route-a")
    assert next_basis == replay_basis(None, visible)
    next_messages = [message for run in visible for message in run.messages] + [
        Message(role="user", content="Follow-up question"),
    ]
    next_request = replace(
        resumed_request,
        messages=tuple(next_messages),
        native_compaction=NativeCompactionReplay(route="route-a", threshold=1024, basis=next_basis),
    )
    next_replay = _responses_input(tmp_path, next_request)
    assert _CHECKPOINT in next_replay
    assert "Intervening question" not in json.dumps(next_replay)


@pytest.mark.usefixtures("squad_probe")
@pytest.mark.parametrize("checkpoint_before_pause", [False, True])
async def test_team_resume_derives_basis_with_intervening_turn_or_falls_back_when_paused_has_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoint_before_pause: bool,
) -> None:
    """Team approval resume updates basis across intervening turns, or resumes canonically if a checkpoint predates them."""
    leader = _compacting_model(
        turns=[delegate("call-team", "checker", "Touch it"), answer("The checker touched it.")],
        checkpoint_turns=(0,) if checkpoint_before_pause else (1,),
    )
    team = squad_turn(
        tmp_path,
        monkeypatch,
        leader=(),
        checker=[calls(tool_call("touch", "call-touch", label="dangerous")), answer("Touched.")],
        approval_rules=[ApprovalRuleConfig(match="touch", action="require_approval")],
    )
    team.models["default"] = leader
    team.config.models["default"].context_window = 200_000
    team.config.defaults.compaction = CompactionConfig(threshold_tokens=30_000)
    earlier = TeamRunRecord(
        run_id="run-0",
        team_id="squad",
        status=RunStatus.completed,
        messages=[Message(role="user", content=_TRANSCRIPT), Message(role="assistant", content="Earlier team reply.")],
    )
    seed_session(team.storage, _team_session(SESSION_ID, team_id="squad", runs=[earlier]))
    with pytest.raises(ResponsePausedForApproval) as raised:
        await team.stream(show_tool_calls=False)

    # Another team turn completes while the first run is paused for approval.
    intervening = TeamRunRecord(
        run_id="run-intervening",
        team_id="squad",
        session_id=SESSION_ID,
        status=RunStatus.completed,
        messages=[
            Message(role="user", content="Intervening team question"),
            Message(role="assistant", content="Intervening team answer"),
        ],
    )
    stored = team.storage.load_session(SESSION_ID)
    assert stored is not None
    assert team.storage.save_run(stored, intervening, record_usage=False) == "written"

    result = await team.resume(
        raised.value.paused,
        approved=True,
        approvals=(member_approval("call-touch", "dangerous"),),
    )

    assert isinstance(result, CompletedApprovalRun)
    paused_request, resumed_request = leader.requests
    assert paused_request.native_compaction == NativeCompactionReplay(
        route="route-a",
        threshold=30_000,
        basis=replay_basis(None, [earlier]),
    )
    if checkpoint_before_pause:
        assert resumed_request.native_compaction is None
        replay = _responses_input(tmp_path, resumed_request)
        assert _CHECKPOINT not in replay
        assert "Intervening team question" in json.dumps(replay)
        assert "Intervening team answer" in json.dumps(replay)
        return

    expected_basis = replay_basis(None, [earlier, intervening])
    assert resumed_request.native_compaction == NativeCompactionReplay(
        route="route-a",
        threshold=30_000,
        basis=expected_basis,
    )
    reloaded = team.storage.load_session(SESSION_ID)
    assert reloaded is not None
    visible = scope_visible_runs(reloaded)
    assert [run.run_id for run in visible] == ["run-0", "run-intervening", raised.value.paused.run_id]
    next_basis = request_replay_basis(None, visible, "route-a")
    assert next_basis == replay_basis(None, visible)
    next_messages = [message for run in visible for message in run.messages] + [
        Message(role="user", content="Next team turn"),
    ]
    next_request = replace(
        resumed_request,
        messages=tuple(next_messages),
        native_compaction=NativeCompactionReplay(route="route-a", threshold=30_000, basis=next_basis),
    )
    next_replay = _responses_input(tmp_path, next_request)
    assert _CHECKPOINT in next_replay
    assert "Intervening team question" not in json.dumps(next_replay)

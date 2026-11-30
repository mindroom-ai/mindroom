"""Room model locks cover outbound requests, turn resolution, and background inference."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.agent_loop.model_loop import EMPTY_REQUEST
from mindroom.config import judgment_resolution
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.mid_turn import MidTurnConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.contacts.policy import check_contact_message
from mindroom.delivery_gateway import ResponseIdentity
from mindroom.history.manual import resolve_manual_compaction_plan
from mindroom.history.types import HistoryScope
from mindroom.hooks import HookRegistry
from mindroom.judgment.evaluator import _probability_client, create_judgment_evaluator
from mindroom.judgment.state import JudgmentMessage, JudgmentQuestion, build_judgment_request
from mindroom.judgment.typesafe import _PINNED_MODEL
from mindroom.llm.errors import ProviderError
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.providers import registry
from mindroom.response_sources import Owned, ResponseSources
from mindroom.room_model_policy import (
    RoomModelPolicy,
    RoomModelPolicyViolation,
    active_lock_policy,
    room_model_policy_scope,
    strict_outbound_ai_scope,
)
from mindroom.room_settings import observe_room_settings_event
from mindroom.routing import suggest_responder
from mindroom.scheduling import runtime as scheduling_runtime
from mindroom.scheduling.executor import ScheduledWorkflowOutcome
from mindroom.scheduling.tasks import ScheduledTaskRecord, ScheduledWorkflow
from mindroom.teams.formation import select_ad_hoc_team_mode
from mindroom.teams.spec import TeamMode
from mindroom.thread_models import set_thread_model_override
from mindroom.thread_summary.generation import resolve_thread_summary_model_name
from mindroom.topic_generator import generate_room_topic_ai
from mindroom.turn_model import (
    ModelScope,
    TurnBudget,
    resolve_inherited_model,
    resolve_team_turn_models,
    resolve_turn_model,
)
from tests.conftest import (
    install_model_providers,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    runtime_paths_for,
    serve_conversation_reader,
    test_runtime_paths,
    unwrap_extracted_collaborator,
)
from tests.contacts.test_policy import ROOM as CONTACT_ROOM
from tests.contacts.test_policy import _config as _contact_config
from tests.contacts.test_policy import _record as _contact_record
from tests.contacts.test_policy import _tool_context
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import persist_entity_accounts
from tests.judgment_helpers import install_judgment_post
from tests.providers.bare_adapter import drain
from tests.providers.test_model_fallbacks import _answer, _Model
from tests.response_runner_helpers import _bot, _plain_request, _target
from tests.room_settings_helpers import RoomStateHomeserver
from tests.scheduling_helpers import scheduled_task_runtime, scheduling_bot
from tests.test_cancelled_response_hook import _envelope, _response_hook_service
from tests.test_thread_summary import _make_thread_history, _summary_pass

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

ROOM = "!room:localhost"
ALICE = "@alice:localhost"
LOCK = RoomModelPolicy(ROOM, ("local",))


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """Isolate the room's state and credentials."""
    return test_runtime_paths(tmp_path)


def _config(paths: RuntimePaths, **fields: object) -> Config:
    return validate_config_with_runtime(
        {
            "models": {
                "default": {"provider": "openai", "id": "task2-cloud", "context_window": 100_000},
                "retry": {"provider": "openai", "id": "task2-retry", "context_window": 100_000},
                "local": {
                    "provider": "llama_cpp",
                    "id": "task2-local",
                    "context_window": 80_000,
                    "host": "http://localhost:8080/v1",
                    "pricing": {"input": 1, "output": 2},
                    "fallbacks": ["default"],
                },
            },
            "agents": {"agent": {"display_name": "Agent", "contacts": {}}},
            **fields,
        },
        paths,
    )


def _observe(paths: RuntimePaths, values: list[str], room_id: str = ROOM) -> None:
    observe_room_settings_event(
        paths,
        room_id,
        {"type": ROOM_SETTINGS_EVENT_TYPE, "state_key": "allowed_models", "content": {"value": values}},
    )


@pytest.mark.asyncio
async def test_prebuilt_provider_checks_model_at_request_time(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An adapter built outside the room cannot bypass a later lock."""
    config = _config(paths)
    cloud = _Model("cloud", [_answer("cloud")])
    monkeypatch.setattr(registry, "_build_adapter", lambda *_args, **_kwargs: cloud)
    provider = registry.build_model_provider(config, paths)
    with room_model_policy_scope(LOCK), pytest.raises(RoomModelPolicyViolation, match="model_provider"):
        await drain(provider, EMPTY_REQUEST)
    assert not cloud.requests
    with room_model_policy_scope(LOCK), pytest.raises(RoomModelPolicyViolation, match="model_provider"):
        registry.build_model_provider(config, paths)


@pytest.mark.parametrize("prebuilt", [False, True])
@pytest.mark.asyncio
async def test_local_server_failure_cannot_use_cloud_fallback(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    prebuilt: bool,
) -> None:
    """Both the built chain and a cached chain are restricted by the room."""
    config = _config(paths)
    local = _Model("local", [[ProviderError("Server broke", provider="local", status_code=500)]])
    cloud = _Model("cloud", [_answer("cloud")])
    adapters = {"task2-local": local, "task2-cloud": cloud}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: adapters[model.id])
    provider = registry.build_model_provider(config, paths, "local") if prebuilt else None
    with room_model_policy_scope(LOCK):
        with pytest.raises(ProviderError, match="Server broke"):
            await drain(provider or registry.build_model_provider(config, paths, "local"), EMPTY_REQUEST)
        assert registry.fallback_chain(config, paths, "local") == ()
    assert local.requests
    assert not cloud.requests


def _resolve(config: Config, paths: RuntimePaths, scope: ModelScope, budget: TurnBudget | None, *, team: bool) -> str:
    if team:
        return resolve_team_turn_models(config, paths, scope, ["agent"], budget).member_model_names["agent"]
    return resolve_turn_model(config, paths, scope, budget).model_name


@pytest.mark.parametrize("team", [False, True])
def test_turn_redirects_saved_choice_but_rejects_explicit_choice(paths: RuntimePaths, team: bool) -> None:
    """A lock supersedes stored preferences, not a user's explicit selection."""
    config = _config(paths)
    set_thread_model_override(paths, thread_id="$thread", model_name="default", entity_names=["agent"], config=config)
    _observe(paths, ["local"])
    assert _resolve(config, paths, ModelScope("agent", ROOM, "$thread"), None, team=team) == "local"
    with strict_outbound_ai_scope():
        assert resolve_inherited_model(config, paths, "agent", ROOM)[0] == "local"
    with pytest.raises(RoomModelPolicyViolation, match="default"):
        _resolve(config, paths, ModelScope("agent", ROOM, explicit="default"), None, team=team)


@pytest.mark.parametrize("team", [False, True])
def test_turn_cannot_budget_swap_outside_lock(paths: RuntimePaths, team: bool) -> None:
    """An exhausted budget cannot silently move a permitted request to a forbidden model."""
    config = _config(paths, budgets={"monthly_limit_usd": 0, "fallback_model": "default"})
    _observe(paths, ["local"])
    with pytest.raises(RoomModelPolicyViolation, match=r"(?i)budget.*default"):
        _resolve(config, paths, ModelScope("agent", ROOM), TurnBudget(None, ALICE), team=team)


@pytest.mark.parametrize("backend", ["typesafe", "openai_decisions"])
def test_probability_judgments_abstain_without_opt_in(paths: RuntimePaths, backend: str) -> None:
    """No feature may silently substitute a default model for a forbidden judgment backend."""
    paths = replace(
        paths,
        process_env={**paths.process_env, "TYPESAFE_API_KEY": "test-key", "OPENAI_API_KEY": "test-key"},
    )
    config = _config(
        paths,
        judgments={"default": {"provider": backend}},
        agents={
            "agent": {
                "display_name": "Agent",
                "model": "local",
                "contacts": {},
                "cheap_model": "default",
                "cold_cache": {"enabled": True},
            },
        },
    )
    with room_model_policy_scope(LOCK):
        assert judgment_resolution.router_judgment(config) is None
        assert judgment_resolution.participation_judgment(config, ParticipationConfig()) is None
        assert judgment_resolution.mid_turn_judgment(config, MidTurnConfig()) is None
        assert judgment_resolution.contacts_judgment(config, "agent") is None
        assert judgment_resolution.cold_cache_judgment(config, ColdCacheConfig(), "local") is None
        assert judgment_resolution.cold_cache(config, "agent") is None
        settings = config.judgments["default"]
        assert (
            create_judgment_evaluator(settings, config, paths, owner="agent", question_id="test", threshold=0.5) is None
        )


@pytest.mark.asyncio
async def test_router_and_team_mode_redirect_after_judgment_abstains(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both routing paths use their normal LLM flow on the permitted alias, without consulting the judge."""
    config = _config(paths, judgments={"default": {"provider": "typesafe"}})
    _observe(paths, ["local"])
    local = ScriptedModel(
        [
            answer('{"entity_name":"agent","reasoning":"right agent"}'),
            answer('{"mode":"coordinate","reasoning":"split work"}'),
        ],
    )
    install_model_providers(monkeypatch, {"local": local})
    selection = await suggest_responder("Plan a trip", ["agent"], config, paths, room_id=ROOM)
    assert selection is not None
    assert selection.entity_name == "agent"
    assert await select_ad_hoc_team_mode("Plan a trip", ["agent"], config, paths, room_id=ROOM) is TeamMode.COORDINATE
    assert len(local.requests) == 2


def test_manual_compaction_redirects_and_drops_fallback(paths: RuntimePaths) -> None:
    """Budget the redirected summary model and leave no disallowed safeguard retry."""
    config = _config(paths, defaults={"compaction": {"model": "default", "fallback_model": "retry"}})
    _observe(paths, ["local"])
    result = resolve_manual_compaction_plan(HistoryScope("agent", "agent"), config, paths, ROOM, "$thread", None)
    assert not isinstance(result, str)
    _, inputs = result
    plan = inputs.execution_plan
    assert plan.compaction_model_name == "local"
    assert plan.compaction_context_window == 80_000
    assert plan.compaction_fallback_model_name is None


@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.asyncio
async def test_summary_and_topic_choose_allowed_model_or_skip(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    fail_closed: bool,
) -> None:
    """Automatic helper models follow the room lock, not their global default."""
    config = _config(paths)
    _observe(paths, [] if fail_closed else ["local"])
    local = ScriptedModel([answer('{"topic":"Local room topic"}')])
    install_model_providers(monkeypatch, {"local": local})
    assert resolve_thread_summary_model_name(config, paths, ROOM) == (None if fail_closed else "local")
    assert await generate_room_topic_ai(ROOM, "Room", config, paths) == (None if fail_closed else "Local room topic")
    assert len(local.requests) == (0 if fail_closed else 1)


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.asyncio
async def test_probability_evaluator_rechecks_scope_when_invoked(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    opt_in: bool,
) -> None:
    """An opted-in judge can answer; a cached judge built unlocked still cannot bypass the lock."""
    paths = replace(paths, process_env={**paths.process_env, "TYPESAFE_API_KEY": "test-key"})
    config = _config(paths, judgments={"default": {"provider": "typesafe", "allow_in_locked_rooms": opt_in}})
    settings = config.judgments["default"]
    request = build_judgment_request(
        JudgmentQuestion(id="test", instructions="Is this a request?", when_true="yes", when_false="no"),
        [JudgmentMessage("user", "Please help")],
        instructions="",
    )
    post = AsyncMock(
        return_value=(
            f'{{"model":"{_PINNED_MODEL}","answers":{{"test":{{"type":"noul","noul":0.95}}}},'
            '"usage":{"input_tokens":10,"output_tokens":1}}'
        ).encode(),
    )
    install_judgment_post(monkeypatch, post)
    evaluate = create_judgment_evaluator(settings, config, paths, owner="agent", question_id="test", threshold=0.5)
    assert evaluate is not None
    with room_model_policy_scope(LOCK):
        if opt_in:
            assert (await evaluate(request)).decision is True
            post.assert_awaited_once()
        else:
            with pytest.raises(RoomModelPolicyViolation, match="typesafe"):
                await evaluate(request)
            with pytest.raises(RoomModelPolicyViolation, match="typesafe"):
                _probability_client(settings, paths, question_id="test", threshold=0.5)
            post.assert_not_awaited()


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.asyncio
async def test_contacts_denies_only_when_room_lock_prevents_a_configured_judge(
    tmp_path: Path,
    configured: bool,
) -> None:
    """A locked room still permits contacts that do not require a judge."""
    config, paths = _contact_config(tmp_path, judgment={"provider": "openai_decisions"} if configured else None)
    _observe(paths, ["default"], CONTACT_ROOM)
    verdict = await check_contact_message(
        _tool_context(config, paths),
        _contact_record(),
        "requester",
        room_id=CONTACT_ROOM,
        thread_id="$thread",
        text="Hello",
        adds_message=False,
    )
    assert verdict.action == ("deny" if configured else "send")
    if configured:
        assert "room model lock" in verdict.feedback


@pytest.mark.parametrize("fail_closed", [False, True])
@pytest.mark.asyncio
async def test_passive_titling_reenters_lock(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    fail_closed: bool,
) -> None:
    """Passive titles resolve the room even outside a response and constrain the Matrix title-model override."""
    config = _config(paths, defaults={"thread_summary_first_threshold": 2, "thread_summary_passive": True})
    persist_entity_accounts(config, paths)
    _observe(paths, [] if fail_closed else ["local"])
    thread = f"$lock-summary-{fail_closed}"
    homeserver = RoomStateHomeserver()
    homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "thread_summary_model"] = {"value": "default"}
    client = make_matrix_client_mock(user_id="@bot:localhost")
    client.room_get_state_event.side_effect = homeserver.client().room_get_state_event.side_effect
    client.room_send.return_value = nio.RoomSendResponse("$summary", ROOM)
    reader = make_conversation_reader_mock()
    serve_conversation_reader(reader, _make_thread_history(2), room_id=ROOM, thread_id=thread)
    local = _Model("local", [_answer("local", '{"title":"Plan a trip"}')])
    cloud = _Model("cloud", [_answer("cloud", '{"title":"Plan a trip"}')])
    monkeypatch.setattr(
        registry,
        "_build_adapter",
        lambda model, *_args, **_kwargs: local if model.id == "task2-local" else cloud,
    )
    with strict_outbound_ai_scope():
        await _summary_pass(client, config, paths, reader, room_id=ROOM, thread_id=thread, delivered_response=None)
    assert len(local.requests) == (0 if fail_closed else 1)
    assert not cloud.requests


@pytest.mark.asyncio
async def test_detached_reply_mirror_rechecks_room_at_execution(tmp_path: Path) -> None:
    """The mirror's empty Context must regain the room's current policy, not the response's old one."""
    seen = asyncio.get_running_loop().create_future()

    async def mirror() -> None:
        seen.set_result(active_lock_policy())

    config, hooks = _response_hook_service(tmp_path, HookRegistry.empty(), reply_mirror=lambda *_args: mirror())
    envelope = _envelope()
    identity = ResponseIdentity(
        response_kind="ai",
        response_envelope=envelope,
        correlation_id="mirror",
        turn_id="mirror",
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
    )
    with strict_outbound_ai_scope(), room_model_policy_scope(LOCK):
        await hooks._emit_after_response(
            identity=identity,
            response_text="Answer",
            response_event_id="$answer",
            delivery_kind="sent",
        )
        _observe(runtime_paths_for(config), ["default"], envelope.room_id)
        assert await asyncio.wait_for(seen, timeout=2) == RoomModelPolicy(envelope.room_id, ("default",))


@pytest.mark.asyncio
async def test_detached_schedule_verifies_live_policy_when_firing(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scheduled executor, including its hooks, must not run unscoped in the runner's empty Context."""
    config = _config(paths)
    homeserver = RoomStateHomeserver()
    bot = scheduling_bot(homeserver.client(), agent_name="agent")
    runtime = scheduled_task_runtime(paths, bot, config=config)
    homeserver.events["m.room.member", ALICE] = {"membership": "join"}
    workflow = ScheduledWorkflow(
        schedule_type="once",
        execute_at=datetime.now(UTC),
        message="Reminder",
        description="Reminder",
        room_id=ROOM,
        created_by=ALICE,
    )
    expected = asyncio.get_running_loop().create_future()

    async def execute(*_args: object, **_kwargs: object) -> ScheduledWorkflowOutcome:
        expected.set_result(active_lock_policy())
        return ScheduledWorkflowOutcome(status="delivered")

    monkeypatch.setattr(
        scheduling_runtime,
        "_get_pending_task_record",
        AsyncMock(return_value=ScheduledTaskRecord("test", ROOM, "pending", None, workflow)),
    )
    monkeypatch.setattr(scheduling_runtime, "_save_task_status", AsyncMock())
    monkeypatch.setattr(scheduling_runtime.scheduling_executor, "execute_scheduled_workflow", execute)
    with strict_outbound_ai_scope(), room_model_policy_scope(RoomModelPolicy(ROOM, ("default",))):
        assert runtime._start_runner("agent", "test", workflow)
        homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "allowed_models"] = {"value": ["local"]}
        _, runner = runtime._runners["test"]
        await asyncio.wait_for(runner, timeout=2)
    assert expected.done()
    assert expected.result() == LOCK


@pytest.mark.asyncio
async def test_response_runner_posts_lock_notice_instead_of_raising(tmp_path: Path) -> None:
    """A direct runner entry still settles the fail-closed turn with a visible room notice."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    target = _target()
    _observe(bot.runtime_paths, [], target.room_id)
    with strict_outbound_ai_scope():
        assert await runner.generate_response(_plain_request(target)) == Owned()
    notices = [call.kwargs["content"]["body"] for call in bot.client.room_send.await_args_list]
    assert any("Room model lock:" in text and "Malformed" in text for text in notices)

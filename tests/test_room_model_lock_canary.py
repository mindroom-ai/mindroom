"""Exercise room privacy across the real provider wires and subsystem entrypoints."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from itertools import count
from typing import TYPE_CHECKING
from unittest.mock import Mock
from urllib.parse import quote

import httpx
import nio
import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.config.agent import ResponderAccessConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.contacts.policy import check_contact_message
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.custom_tools.knowledge_graph import KnowledgeGraphTools
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.matrix_voice_message import MatrixVoiceMessageTools
from mindroom.custom_tools.memory import MemoryTools
from mindroom.custom_tools.openai_media import OpenAITools
from mindroom.custom_tools.skill_manage import SkillManageTools
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.factory import create_configured_embedder
from mindroom.event_journal import EventClass, EventKind
from mindroom.history.manual import schedule_compaction_before_next_reply
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.hooks import EVENT_SCHEDULE_FIRED, HookRegistry, HookRegistryState, hook
from mindroom.judgment.cold_cache import select_cold_cache_model
from mindroom.judgment.state import JudgmentMessage
from mindroom.knowledge.read_protocol import DISTANCE_KEY
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.knowledge.utils import configured_reranker
from mindroom.llm.errors import ProviderError
from mindroom.llm.provider import RequestOverrides
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix.users import AgentMatrixUser
from mindroom.mid_turn_judgment import create_mid_turn_gate
from mindroom.participation_judgment import create_participation_decider
from mindroom.providers.registry import build_model_provider
from mindroom.reactive_triggers import ReactiveTriggerService, TriageSpec
from mindroom.room_model_policy import (
    RoomModelPolicy,
    RoomModelPolicyViolation,
    active_lock_policy,
    resolve_room_model_policy,
    room_model_policy_scope,
    strict_outbound_ai_scope,
)
from mindroom.routing import suggest_responder
from mindroom.teams.formation import select_ad_hoc_team_mode
from mindroom.teams.spec import TeamMode
from mindroom.thread_export import ThreadExportSource, ThreadExportTarget, export_threads_to_sources
from mindroom.thread_export.models import ThreadExportRoom
from mindroom.thread_export.storage import prepare_export_root
from mindroom.tool_system.agent_tool_calls import AgentToolCallStep
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from mindroom.tools import exa as exa_module
from mindroom.voice.handler import prepare_voice_message, transcribe_speech
from tests.bot_helpers import _matrix_room, make_test_agent_bot
from tests.conftest import (
    TEST_PASSWORD,
    bind_runtime_paths,
    drain_coalescing,
    install_runtime_journal_support,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    serve_conversation_reader,
)
from tests.contacts.test_policy import ROOM as CONTACT_ROOM
from tests.contacts.test_policy import _config as _contact_config
from tests.contacts.test_policy import _record as _contact_record
from tests.contacts.test_policy import _tool_context as _contact_context
from tests.delegation_helpers import default_delegation_executor, turn_tool_context
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.journal_helpers import admit_dispatch_event
from tests.providers.bare_adapter import completed, drain
from tests.providers.test_model_fallbacks import EMPTY_REQUEST
from tests.response_runner_helpers import _plain_request, _target
from tests.room_model_lock_canary_helpers import canary_wires, locked_canary  # noqa: F401 - fixtures
from tests.room_settings_helpers import RoomStateHomeserver, seed_unlocked_room
from tests.scheduling_helpers import scheduled_task_runtime, scheduling_bot
from tests.test_agent_tool_calls import _catalog, _events, _function
from tests.test_automation_dreaming import _started, _workspace
from tests.test_delegation_direct_audit import _identity
from tests.test_knowledge_index_reader import _reader
from tests.test_matrix_message_tool import _make_context
from tests.test_memory_auto_flush import (
    T0,
    _Clock,
    _entry,
    _run,
    _seed,
    _thread,
    _worker,
)
from tests.test_reactive_triggers_pipeline import _OWNER, _ROOM_A, _ROOM_B, _bot, _room_event, _rule
from tests.test_room_model_lock_enforcement import ROOM, _observe
from tests.test_room_model_lock_isolation import _lock_reader
from tests.test_scheduled_task_runtime import TASK_ID, _save_task, _SharedRoom, _workflow
from tests.test_skill_learning import ALICE as LEARNER
from tests.test_skill_learning import HANDWRITTEN, _count, _learner, _runner, _tool_turn
from tests.test_skill_learning import _seed as _seed_learning
from tests.test_thread_models import _conversation_event
from tests.test_thread_summary import _make_thread_history, _sent_summaries, _summary_pass
from tests.test_tool_hooks import _plugin
from tests.test_voice_command_processing import _make_voice_event

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock

    from mindroom.hooks import ScheduleFiredContext
    from tests.room_model_lock_canary_helpers import Canary


_FALLBACK_REQUEST = replace(EMPTY_REQUEST, overrides=RequestOverrides(transient_retries="fallback"))


def _matrix_client() -> AsyncMock:
    client = make_matrix_client_mock(user_id="@mindroom_general:localhost")

    def state(room: str, event_type: str, key: str = "") -> object:
        if event_type == ROOM_SETTINGS_EVENT_TYPE and key == "allowed_models" and room in {ROOM, _ROOM_A}:
            return nio.RoomGetStateEventResponse({"value": ["local"]}, event_type, key, room)
        return nio.RoomGetStateEventError("Absent", "M_NOT_FOUND", room_id=room)

    client.room_get_state_event.side_effect = state
    event_ids = count()
    client.room_send.side_effect = lambda room_id, **_: nio.RoomSendResponse(f"$canary-{next(event_ids)}", room_id)
    return client


@pytest.mark.asyncio
async def test_reply_compaction_titles_and_fallbacks(locked: Canary) -> None:
    """The real turn and title writers send useful output, until a forbidden fallback would be required."""
    paths, config = locked.paths, locked.config()
    client = _matrix_client()
    config.agents["general"].access = ResponderAccessConfig(users=["@user:localhost"])
    config.agents["general"].thread_mode = "room"
    persist_entity_accounts(config, paths)
    bot = make_test_agent_bot(
        AgentMatrixUser("general", client.user_id, "General", TEST_PASSWORD),
        config,
        paths,
        [ROOM],
    )
    room = _matrix_room(ROOM, client.user_id, user_ids=(client.user_id, "@user:localhost"))
    client.rooms[ROOM] = room
    bot.client = client
    bot.running = True
    install_runtime_journal_support(bot)

    async def reply_to(event_id: str, prompt: str) -> None:
        event = _conversation_event(bot, event_id, prompt)
        await admit_dispatch_event(bot._journal_dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
        await bot._on_message(room, event)
        await asyncio.wait_for(drain_coalescing(bot), timeout=5)

    before = _workspace_files(paths.storage_root)
    await reply_to("$event", "What should we bring to the picnic?")
    assert any(locked.allowed.text in call.kwargs["content"]["body"] for call in client.room_send.await_args_list)
    assert ("/v1/chat/completions", "local-model", 200) in locked.allowed.calls

    scope = HistoryScope("agent", "general")
    assert (
        await schedule_compaction_before_next_reply(
            scope=scope,
            agent_name="general",
            session_id=ROOM,
            runtime_paths=paths,
            config=config,
            execution_identity=None,
            active_model_name=None,
            room_id=ROOM,
        )
        is None
    )
    locked.allowed.text = "The picnic needs a bicycle."
    await reply_to("$compact", "What else should we bring?")
    storage = create_scope_session_storage(scope=scope, config=config, runtime_paths=paths, execution_identity=None)
    session = storage.load_session(ROOM)
    assert session is not None
    assert session.summary is not None
    assert session.summary.text == locked.allowed.text

    # Cache a fully built chain while unlocked; its retry must still obey the lock at request time.
    with room_model_policy_scope(None):
        cached = build_model_provider(config, paths, "local")
    locked.allowed.status = 500
    with (
        room_model_policy_scope(resolve_room_model_policy(config, paths, ROOM)),
        pytest.raises(ProviderError, match="canary endpoint"),
    ):
        await drain(cached, _FALLBACK_REQUEST)
    assert ("/v1/chat/completions", "local-model", 500) in locked.allowed.calls
    locked.allowed.status = 200

    config.budgets = BudgetsConfig(monthly_limit_usd=0, fallback_model="budget")
    prior_requests = len(locked.allowed.calls)
    await reply_to("$budget", "Where is the picnic?")
    assert any(
        "Room model lock:" in call.kwargs["content"]["body"] and "budget" in call.kwargs["content"]["body"]
        for call in client.room_send.await_args_list
    )
    assert len(locked.allowed.calls) == prior_requests
    config.budgets = None

    locked.allowed.text = '{"title":"Violet bicycles","keep_current":false}'
    reader = make_conversation_reader_mock()
    for thread, delivery in (("$auto-title", {}), ("$passive-title", {"delivered_response": None})):
        serve_conversation_reader(reader, _make_thread_history(2), room_id=ROOM, thread_id=thread)
        await _summary_pass(client, config, paths, reader, room_id=ROOM, thread_id=thread, **delivery)
    assert [notice["summary"] for notice in _sent_summaries(client)] == ["Violet bicycles", "Violet bicycles"]
    assert _workspace_files(paths.storage_root) == before
    assert {call.kwargs["room_id"] for call in client.room_send.await_args_list} == {ROOM}


@pytest.mark.asyncio
async def test_detached_schedule_fires_under_the_live_room_lock(locked: Canary) -> None:
    """A schedule:fired hook can use the allowed wire from the runner's fresh Context."""
    config, paths = locked.config(), locked.paths
    owner = entity_ids(config, paths)["general"].full_id
    room = _SharedRoom({owner: 100})
    client = room.client(owner)
    client.room_send.return_value = nio.RoomSendResponse("$scheduled", ROOM)

    @hook(EVENT_SCHEDULE_FIRED)
    async def infer(ctx: ScheduleFiredContext) -> None:
        assert active_lock_policy() == RoomModelPolicy(ROOM, ("local",))
        turn = completed(await drain(build_model_provider(config, paths, "local"), EMPTY_REQUEST))
        ctx.message_text = turn.message.get_content_string()

    hooks = HookRegistryState(HookRegistry.from_plugins([_plugin("canary-schedule", [infer])])).lifetime()
    bot = scheduling_bot(client, agent_name="general", conversation_reader=make_conversation_reader_mock())
    runtime = scheduled_task_runtime(paths, bot, config=config, hooks=hooks)
    workflow = _workflow().model_copy(update={"thread_id": None})
    await _save_task(runtime, client, workflow)

    # Neither cached room state nor the caller's scope has the restriction the runner should use.
    seed_unlocked_room(paths, ROOM)
    room._put(ROOM_SETTINGS_EVENT_TYPE, "allowed_models", {"value": ["local"]}, owner)
    with room_model_policy_scope(RoomModelPolicy(ROOM, ("default",))):
        runtime.start_new_task(TASK_ID, workflow, owner_id=owner)
        await asyncio.wait_for(runtime._runners[TASK_ID][1], timeout=5)
    assert room.task()["content"]["status"] == "completed"
    assert locked.allowed.calls == [("/v1/chat/completions", "local-model", 200)]
    client.room_send.assert_awaited_once()
    assert locked.allowed.text in client.room_send.await_args.kwargs["content"]["body"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_embedder_clients")
async def test_unlocked_wire_reaches_the_forbidden_listener(wires: Canary, tmp_path: Path) -> None:
    """Show the forbidden listener really is wired into the retry, judges, and service clients."""
    wires.allowed.status = 500
    config, paths = wires.config(), wires.paths
    persist_entity_accounts(config, paths)
    with strict_outbound_ai_scope(True), room_model_policy_scope(None):
        turn = completed(await drain(build_model_provider(config, paths, "local"), _FALLBACK_REQUEST))
        assert turn.message.get_content_string() == wires.forbidden.text
        for judgment in ("default", "decisions"):
            decide = create_participation_decider(
                ParticipationConfig(judgment=judgment),
                config,
                paths,
                agent_name="general",
            )
            assert decide is not None
            assert isinstance(await decide((JudgmentMessage("user", "Plan a picnic"),)), str)
        with pytest.raises(EmbedderRequestError):
            await create_configured_embedder(config, paths).aembed(["picnic"], purpose="query")
        scorer = configured_reranker(config, paths)
        assert scorer is not None
        with pytest.raises(httpx.HTTPStatusError, match="400"):
            await scorer.ascore("picnic", ["Take a violet bicycle."])
        assert await transcribe_speech(b"voice", config, paths) is None
        ctx = _make_context(storage_path=tmp_path / "unlocked-voice", thread_id=None)
        with tool_runtime_context(replace(ctx, config=config, runtime_paths=paths)):
            tts = MatrixVoiceMessageTools(api_key="fake-key", model="example/tts", allow_in_locked_rooms=True)
            assert json.loads(await tts.matrix_voice_message("Plan a picnic"))["status"] == "error"
    assert wires.allowed.calls == [("/v1/chat/completions", "local-model", 500)]
    assert [(path, status) for path, _, status in wires.forbidden.calls] == [
        ("/v1/chat/completions", 200),
        ("/v1/systemone", 400),
        ("/v1/decisions", 400),
        ("/v1/embeddings", 400),
        ("/v2/rerank", 400),
        ("/v1/audio/transcriptions", 400),
        ("/v1/audio/speech", 400),
    ]
    assert wires.forbidden.calls[0][1] == "cloud-fallback"


@pytest.mark.asyncio
async def test_routing_and_judgments(locked: Canary, tmp_path: Path) -> None:
    """Local helper inference still works; decisions that need a forbidden judge abstain."""
    paths, config = locked.paths, locked.config()
    locked.allowed.text = '{"entity_name":"general","reasoning":"Can help"}'
    selection = await suggest_responder("Help plan a picnic", ["general"], config, paths, room_id=ROOM)
    assert selection is not None
    assert selection.entity_name == "general"
    locked.allowed.text = '{"mode":"coordinate","reasoning":"Split the tasks"}'
    assert (
        await select_ad_hoc_team_mode("Plan a picnic", ["general"], config, paths, room_id=ROOM) is TeamMode.COORDINATE
    )

    with room_model_policy_scope(resolve_room_model_policy(config, paths, ROOM)):
        assert (
            create_participation_decider(ParticipationConfig(judgment="decisions"), config, paths, agent_name="general")
            is None
        )
        assert (
            create_mid_turn_gate(
                config,
                paths,
                _plain_request(_target()).response_envelope,
                prompt="Hello",
                has_media=False,
            )
            is None
        )
        assert (
            await select_cold_cache_model(
                ColdCacheConfig(enabled=True, idle_seconds=1, judgment="decisions"),
                config=config,
                runtime_paths=paths,
                agent_name="general",
                agent_model="local",
                cheap_model="default",
                idle_seconds=60,
                context=(JudgmentMessage("assistant", "A picnic was proposed."),),
                prompt="When?",
            )
            == "local"
        )

    contact, contact_paths = _contact_config(
        tmp_path / "contact",
        judgment={"provider": "openai_decisions"},
        process_env=dict(paths.process_env),
    )
    _observe(contact_paths, ["default"], CONTACT_ROOM)
    result = await check_contact_message(
        _contact_context(contact, contact_paths),
        _contact_record(),
        "requester",
        room_id=CONTACT_ROOM,
        thread_id="$thread",
        text="Dinner at eight?",
        adds_message=False,
    )
    assert result.action == "deny"
    assert "room model lock" in result.feedback
    assert len(locked.allowed.calls) == 2


def _workspace_files(root: Path) -> dict[Path, bytes]:
    return {
        item.relative_to(root): item.read_bytes()
        for item in root.rglob("*")
        if item.is_file()
        and (
            {"memory", "skills", "thread_exports"}.intersection(item.relative_to(root).parts)
            or item.name == "MEMORY.md"
        )
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_embedder_clients")
async def test_memory_knowledge_voice_and_ai_tool(locked: Canary, tmp_path: Path) -> None:
    """File memory and FTS keep working without shared writes or hidden network AI."""
    paths, config, client = locked.paths, locked.config(), _matrix_client()
    persist_entity_accounts(config, paths)
    memory = agent_workspace_root_path(paths.storage_root, "general") / "MEMORY.md"
    memory.parent.mkdir(parents=True, exist_ok=True)
    memory.write_text("- [id=known] violet bicycle\n", encoding="utf-8")
    before = _workspace_files(tmp_path)
    ctx = replace(
        _make_context(storage_path=tmp_path / "matrix", thread_id=None),
        config=config,
        runtime_paths=paths,
        client=client,
    )
    with room_model_policy_scope(None):
        embedder = create_configured_embedder(config, paths)
    reader = _reader(tmp_path / "knowledge", embedder)
    scorer = configured_reranker(config, paths)
    assert scorer is not None
    knowledge = AgentKnowledge((KnowledgeSource(KnowledgeSourceDescription("docs", ""), reader),), scorer)
    with room_model_policy_scope(resolve_room_model_policy(config, paths, ROOM)), tool_runtime_context(ctx):
        memories = MemoryTools("general", config, paths)
        assert "[keyword] violet bicycle" in await memories.memory("search", query="violet")
        assert "room model lock" in await memories.memory("add", content="a private picnic")
        [hit] = await knowledge.asearch("alpha")
        assert hit.content == "alpha"
        assert DISTANCE_KEY not in hit.meta_data
        with pytest.raises(RoomModelPolicyViolation):
            await scorer.ascore("alpha", [hit.content])
        with pytest.raises(RoomModelPolicyViolation):
            await embedder.aembed(["alpha"], purpose="query")
        with pytest.raises(RoomModelPolicyViolation, match="STT"):
            await transcribe_speech(b"voice", config, paths)
        voice = await prepare_voice_message(
            client,
            paths.storage_root,
            nio.MatrixRoom(ROOM, client.user_id),
            _make_voice_event(sender=_OWNER),
            config,
            runtime_paths=paths,
            thread_id=None,
            membership_index=AgentReplyMembershipIndex(),
        )
        assert voice is not None
        assert "[Attached voice message]" in voice.text
        tts = MatrixVoiceMessageTools(api_key="fake-key", model="example/tts", allow_in_locked_rooms=True)
        result = json.loads(await tts.matrix_voice_message("Keep this in the room"))
        assert result["status"] == "error"
        assert "room model lock" in result["message"]

        image = OpenAITools(api_key="fake-key").openai_generate_image
        catalog = await _catalog(tmp_path / "tool", [replace(_function(image), name="openai")])
        [step] = await _events(catalog, "openai", image.__name__, {"prompt": "A purple bicycle"})
        assert isinstance(step, AgentToolCallStep)
        assert step.call.is_error
        assert "room model lock" in str(step.call.result)
    assert _workspace_files(tmp_path) == before
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_exa_ai_calls_never_reach_the_client(locked: Canary, monkeypatch: pytest.MonkeyPatch) -> None:
    """The live tool dispatcher refuses Exa at admission, before any SDK requests."""
    client = Mock()
    monkeypatch.setattr(
        exa_module,
        "_require_exa",
        lambda: exa_module._ExaImports(exa_cls=Mock(return_value=client), timeout_error_cls=TimeoutError),
    )
    tool = exa_module.exa_tools()(api_key="fake-key", enable_research=True)
    paths = locked.paths
    catalog = await _catalog(paths.storage_root, [adapt_toolkit(tool)])
    with room_model_policy_scope(resolve_room_model_policy(locked.config(), paths, ROOM)):
        for name, arguments in (
            ("exa_lookup", {"action": "answer", "query": "Private question"}),
            ("exa_research", {"instructions": "Private instructions"}),
        ):
            [step] = await _events(catalog, "exa", name, arguments)
            assert isinstance(step, AgentToolCallStep)
            assert step.kind == "completed"
            assert step.call.is_error
            assert "room model lock" in str(step.call.result)
    assert client.mock_calls == []


@pytest.mark.asyncio
async def test_skill_and_graph_tools_cannot_publish_locked_room_content(locked: Canary) -> None:
    """Neither tool can carry private room text into a library shared with another room."""
    paths, config = locked.paths, locked.config()
    config.agents["general"].knowledge_graph = True
    config.agents["general"].knowledge_graph_edits = True
    root = agent_workspace_root_path(paths.storage_root, "general") / "skills"
    root.parent.mkdir(parents=True, exist_ok=True)
    before = _workspace_files(paths.storage_root)

    with room_model_policy_scope(resolve_room_model_policy(config, paths, ROOM)):
        skills = SkillManageTools("general", config, paths, root)
        content = HANDWRITTEN.replace("Body", "Private picnic")
        created = await skills.skill_manage("create", "handwritten", content=content)
        assert "room model lock" in json.loads(created)["error"]
        graph = KnowledgeGraphTools("general", config, paths, None)
        assert "room model lock" in await graph.knowledge_graph("update_summary", entity_id="picnic", summary="Private")
        assert "room model lock" in await graph.knowledge_graph("merge", duplicate_id="private", into_id="public")

    assert _workspace_files(paths.storage_root) == before


@pytest.mark.asyncio
async def test_delegation_reactive_fire_and_cross_room_tools(locked: Canary, tmp_path: Path) -> None:
    """A child keeps its origin, and neither tools nor trigger delivery bridge incompatible rooms."""
    config = locked.config(
        agents={
            name: {"display_name": name.title(), "access": {"users": [_OWNER]}, "delegate_to": [name]}
            for name in ("general", "research")
        },
        triggers={"enabled": True, "reactive_enabled": True},
    )
    paths, client = locked.paths, _matrix_client()
    persist_entity_accounts(config, paths)
    identity = replace(_identity(), agent_name="general", room_id=ROOM, requester_id=_OWNER)
    ctx = replace(turn_tool_context(config, paths, identity), client=client)
    child = DelegateTools(
        "general",
        paths,
        config,
        tmp_path,
        execution_identity=identity,
        delegation_executor=default_delegation_executor(),
    )
    with tool_runtime_context(ctx):
        assert (await child.run_subagent("Plan a picnic")).startswith(locked.allowed.text)
        assert "room model lock" in await child.run_subagent("Try a forbidden model", model="default")
    assert locked.allowed.calls == [("/v1/chat/completions", "local-model", 200)]

    client.rooms = {room: nio.MatrixRoom(room, client.user_id) for room in (ROOM, _ROOM_A, _ROOM_B)}
    owner_membership = {"type": "m.room.member", "state_key": _OWNER, "content": {"membership": "join"}}
    client.room_get_state.side_effect = lambda room: nio.RoomGetStateResponse([owner_membership], room)
    bot = _bot(client=client)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: config,
        bots=lambda: {"research": bot},
        memberships=AgentReplyMembershipIndex(),
    )
    store = service.store
    assert store is not None
    for rule in (
        _rule(trigger_id="judge", triage=TriageSpec(instructions="Review", judgment="decisions")),
        _rule(trigger_id="fire"),
    ):
        store.create_trigger(rule)
        store.enqueue_firing(rule.trigger_id, "event", _room_event(text="The picnic moved"))
    await service.drain_due_firings_once()
    judged, fired = store.get_firing(1), store.get_firing(2)
    assert judged is not None
    assert (judged.status, judged.triage_reason) == ("triaged_no", "room_model_lock")
    assert fired is not None
    assert (fired.status, fired.error_message) == ("skipped", "room_model_lock")

    client.joined_members.return_value = nio.JoinedMembersResponse.from_dict({"joined": {_OWNER: {}}}, ROOM)
    tool = MatrixMessageTools()
    for source, destination, kwargs in (
        (_ROOM_B, ROOM, {"action": "read"}),
        (ROOM, _ROOM_B, {"action": "send", "message": "A private picnic"}),
    ):
        ctx = replace(
            _make_context(storage_path=tmp_path / "tools", room_id=source, requester_id=_OWNER, thread_id=None),
            config=config,
            runtime_paths=paths,
            client=client,
        )
        with tool_runtime_context(ctx), room_model_policy_scope(resolve_room_model_policy(config, paths, source)):
            result = json.loads(await tool.matrix_message(room_id=destination, **kwargs))
        assert result["status"] == "error"
        assert "room model lock" in result["message"].lower()
    client.room_messages.assert_not_awaited()
    client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_background_processors_leave_private_workspaces_untouched(
    locked: Canary,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise eligible background work without letting private text become a shared input."""
    paths = locked.paths
    config = bind_runtime_paths(locked.config(), paths)
    client = _matrix_client()
    clock, session = _Clock(), _thread("auto-flush", ROOM)
    worker = _worker(config, clock)
    worker.room_lock_reader = _lock_reader(config, paths, monkeypatch, ROOM, {"value": ["local"]})
    await worker._run_cycle(config)
    _seed(config, session, [_run("private", session, T0 + 1)])
    clock.now = T0 + 10

    workspace = _workspace(tmp_path / "dreaming")
    workspace.config.models.update(config.models)
    public = "!public:localhost"
    workspace.write(f"thread_exports/{quote(ROOM, safe='')}/picnic.yaml", "messages: []\n")
    _observe(workspace.paths, ["local"], ROOM)
    export_root = tmp_path / "thread_exports"
    prepare_export_root(export_root)
    before = _workspace_files(tmp_path)
    await worker._run_cycle(config)
    assert _entry(paths.storage_root, session)["seq"] > 0

    source = ThreadExportSource(
        client,
        make_conversation_reader_mock(),
        (ThreadExportRoom("private", ROOM, "", "Private"),),
        "general",
        AgentReplyMembershipIndex(),
    )
    (stats,) = await export_threads_to_sources(
        config=config,
        runtime_paths=paths,
        full_pass=True,
        sources=(source,),
        targets=(ThreadExportTarget(output_dir=export_root),),
    )
    assert (stats.rooms_exported, stats.failures) == (0, 0)
    client.room_messages.assert_not_awaited()

    assert workspace.check() is None

    learner, learning_paths = _learner(tmp_path / "learner", private=True)
    learner.models.update(config.models)
    _seed_learning(learner, learning_paths, _tool_turn("r1"), identity=LEARNER)
    homeserver = RoomStateHomeserver()
    runner = _runner(learning_paths, homeserver.client())
    task = await _count(runner, learner, identity=LEARNER)
    assert task is not None
    assert LEARNER.room_id is not None
    # The queued review enters a fresh context and checks the state at execution, not when it was queued.
    homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "allowed_models"] = {"value": ["local"]}
    _observe(learning_paths, ["local"], LEARNER.room_id)
    await task
    assert locked.allowed.calls == []
    assert _workspace_files(tmp_path) == before
    client.room_send.assert_not_awaited()

    seed_unlocked_room(workspace.paths, public)
    workspace.write(f"thread_exports/{quote(public, safe='')}/picnic.yaml", "messages: []\n")
    _started(workspace)
    assert quote(public, safe="") in workspace.agenda()
    assert quote(ROOM, safe="") not in workspace.agenda()

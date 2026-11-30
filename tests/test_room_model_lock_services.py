"""Non-LLM services and AI tools honor the active room model lock."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpx
import nio
import pytest

from mindroom.agent_loop.tools import plan_tool_batch
from mindroom.api import main
from mindroom.api.app_state import app_state
from mindroom.bot import AgentBot
from mindroom.call_transcripts.notes import ModelNotesWriter
from mindroom.call_transcripts.service import CallTranscriptService
from mindroom.call_transcripts.store import CallTranscriptStore
from mindroom.call_transcripts.transcriber import SpeechTranscriber
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import ATTACHMENT_IDS_KEY, VOICE_RAW_AUDIO_FALLBACK_KEY
from mindroom.custom_tools.matrix_voice_message import MatrixVoiceMessageTools
from mindroom.embeddings import factory
from mindroom.entity_resolution import persist_offline_entity_accounts
from mindroom.knowledge import registry, rerank
from mindroom.knowledge.read_protocol import DISTANCE_KEY
from mindroom.knowledge.search import AgentKnowledge, KnowledgeSource, KnowledgeSourceDescription
from mindroom.knowledge.utils import configured_reranker
from mindroom.llm.media import Audio
from mindroom.matrix.event_types import ROOM_SETTINGS_EVENT_TYPE
from mindroom.matrix_rtc.call_tools import CallAgentTooling
from mindroom.matrix_rtc.voice_agent import CallAgentResponse, CascadedVoiceAgentOptions
from mindroom.room_model_policy import (
    RoomModelPolicy,
    RoomModelPolicyViolation,
    active_lock_policy,
    resolve_room_model_policy,
    room_model_policy_scope,
    strict_outbound_ai_scope,
)
from mindroom.room_settings import cached_allowed_models_state, observe_room_settings_event
from mindroom.tool_system.agent_tool_calls import AgentToolCallStep
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.settings import resolve_tool_settings
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.voice import handler as voice
from tests.api.test_dictation import ADMIN
from tests.api.test_dictation import _wav as _dictation_wav
from tests.api.test_dictation import api as voice_dictation_api  # noqa: F401 - pytest fixture
from tests.authorization_helpers import isolated_membership_index
from tests.call_transcripts.test_models import ANN, _patch_stt, _transcript
from tests.call_transcripts.test_models import _config as _notes_config
from tests.call_transcripts.test_service import FakeClock, FakeNotes, FakeRoom, _wav
from tests.conftest import install_model_providers, runtime_paths_for, test_runtime_paths
from tests.fakes.scripted_model import ScriptedModel, answer, usage
from tests.knowledge_test_support import _config as _knowledge_config
from tests.room_settings_helpers import RoomStateHomeserver
from tests.test_agent_tool_calls import _catalog, _events, _function
from tests.test_knowledge_index_reader import _Embedder, _reader
from tests.test_knowledge_read_lifetime import publication  # noqa: F401 - pytest fixture
from tests.test_knowledge_rerank import _serve
from tests.test_matrix_rtc_call_manager import (
    GRANT,
    ROOM_ID,
    FakeBridge,
    _agent_call_state_event,
    _call_execution_identity_from_tool_kwargs,
    _cascaded_config,
    _client,
    _config,
    _live_config,
    _manager,
    _origin_tool_support,
    _remote_member_event,
    _room,
    _state_response,
)
from tests.test_matrix_rtc_call_origin import ORIGIN_ROOM
from tests.test_matrix_voice_message import _context as _voice_context
from tests.test_matrix_voice_message import _media_tools_on_path as _media_tools_on_path  # noqa: PLC0414
from tests.test_matrix_voice_message import (
    _reset_matrix_voice_message_rate_limit as _reset_matrix_voice_message_rate_limit,  # noqa: PLC0414
)
from tests.test_matrix_voice_message import speech as speech  # noqa: PLC0414
from tests.test_room_model_lock_enforcement import LOCK, ROOM, _observe
from tests.test_room_model_lock_enforcement import _config as _voice_config
from tests.test_voice_command_processing import _make_voice_event
from tests.test_voice_handler import _recording_stt_client

if TYPE_CHECKING:
    from pathlib import Path

    from tests.api.test_dictation import DictationHarness
    from tests.test_matrix_voice_message import _SpeechMocks


_KNOWLEDGE_LOCK = RoomModelPolicy("!knowledge:localhost", ("local",))


@pytest.mark.asyncio
@pytest.mark.parametrize(("opt_in", "allowed_models"), [(False, ("local",)), (True, ("local",)), (True, ())])
async def test_configured_embedder_checks_sync_and_async_calls_in_the_current_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opt_in: bool,
    allowed_models: tuple[str, ...],
) -> None:
    """A prebuilt embedder cannot bypass a later room lock, including a fail-closed lock."""
    config = Config(memory={"embedder": {"provider": "sentence_transformers", "allow_in_locked_rooms": opt_in}})
    provider = Mock(embed=Mock(return_value=[[1.0]]), aembed=AsyncMock(return_value=[[1.0]]))
    monkeypatch.setattr(factory, "create_sentence_transformers_embedder", Mock(return_value=provider))
    embedder = factory.create_configured_embedder(config, test_runtime_paths(tmp_path))

    with room_model_policy_scope(replace(_KNOWLEDGE_LOCK, allowed_models=allowed_models)):
        if opt_in and allowed_models:
            assert embedder.embed(["doc"], purpose="document") == [[1.0]]
            assert await embedder.aembed(["query"], purpose="query") == [[1.0]]
        else:
            with pytest.raises(RoomModelPolicyViolation):
                embedder.embed(["doc"], purpose="document")
            with pytest.raises(RoomModelPolicyViolation):
                await embedder.aembed(["query"], purpose="query")
            provider.embed.assert_not_called()
            provider.aembed.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("embed_opt_in", "rerank_opt_in"), [(False, True), (True, False), (True, True)])
async def test_locked_knowledge_keeps_keyword_hits_and_only_runs_allowed_services(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    embed_opt_in: bool,
    rerank_opt_in: bool,
) -> None:
    """Even an opted-in reranker is skipped when the published index must search only FTS5."""
    config = Config(
        memory={"embedder": {"provider": "sentence_transformers", "allow_in_locked_rooms": embed_opt_in}},
        reranker={"provider": "cohere", "model": "fake", "allow_in_locked_rooms": rerank_opt_in},
    )
    paths = test_runtime_paths(tmp_path)
    embed = AsyncMock(return_value=[[1.0, 0.0]])
    score = AsyncMock(return_value=[0.9])
    build = Mock(return_value=Mock(ascore=score))
    monkeypatch.setattr(factory, "create_sentence_transformers_embedder", Mock(return_value=Mock(aembed=embed)))
    monkeypatch.setattr(rerank, "_create_reranker", build)
    embedder = factory.create_configured_embedder(config, paths)
    reader = replace(_reader(tmp_path, _Embedder()), embedder=embedder, max_matrix_bytes=None if embed_opt_in else 0)
    source = KnowledgeSource(KnowledgeSourceDescription("docs", ""), reader)
    knowledge = AgentKnowledge((source,), configured_reranker(config, paths))

    with room_model_policy_scope(_KNOWLEDGE_LOCK):
        [hit] = await knowledge.asearch("alpha")
        if not rerank_opt_in:
            assert knowledge.reranker is not None
            with pytest.raises(RoomModelPolicyViolation):
                await knowledge.reranker.ascore("alpha", [hit.content])

    assert hit.content == "alpha"
    assert (DISTANCE_KEY in hit.meta_data) == embed_opt_in
    assert embed.call_count == embed_opt_in
    assert build.call_count == score.call_count == (embed_opt_in and rerank_opt_in)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["cohere", "sentence_transformers", "vertex_ai", "typesafe", "openai_decisions"])
async def test_prebuilt_reranker_rejects_direct_scoring_after_room_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    """All reranker implementations reject direct calls rather than relying on the retrieval check."""
    settings = {"provider": provider}
    if provider in {"cohere", "sentence_transformers", "vertex_ai"}:
        settings["model"] = "fake"
    config = Config(reranker=settings)
    assert config.reranker is not None
    paths = replace(
        test_runtime_paths(tmp_path),
        process_env={"TYPESAFE_API_KEY": "synthetic", "OPENAI_API_KEY": "synthetic"},
    )
    forbidden = Mock(side_effect=AssertionError("disallowed reranker was used"))
    _serve(monkeypatch, forbidden)
    monkeypatch.setattr(rerank, "_google_request_auth", forbidden)
    monkeypatch.setattr(rerank, "ensure_sentence_transformers_dependencies", Mock())
    monkeypatch.setattr(rerank._CrossEncoderReranker, "_score", forbidden)
    scorer = await rerank.build_reranker(config.reranker, paths)

    with room_model_policy_scope(_KNOWLEDGE_LOCK), pytest.raises(RoomModelPolicyViolation):
        await scorer.ascore("query", ["document"])
    forbidden.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("publication")
async def test_locked_published_index_never_builds_an_untrusted_embedder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with a cold reader cache and unavailable embedding dependencies, an index answers from FTS5."""
    config = _knowledge_config(tmp_path, bases={"docs": tmp_path / "docs"}, agent_bases=["docs"])
    build = Mock(side_effect=RuntimeError("No embedding client installed"))
    monkeypatch.setattr(registry, "create_configured_embedder", build)
    with room_model_policy_scope(_KNOWLEDGE_LOCK):
        lookup = registry.get_published_index("docs", config=config, runtime_paths=runtime_paths_for(config))
        assert lookup.reader is not None
        assert [hit.content for hit in await lookup.reader.asearch("original", limit=5)] == ["original"]
    build.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "opt_in", "raw_entry"),
    [
        ("local", False, False),
        ("local", True, False),
        ("local", True, True),
        ("removed", True, False),
        ("removed", True, True),
    ],
)
async def test_locked_voice_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
    *,
    opt_in: bool,
    raw_entry: bool,
) -> None:
    """Only opted-in STT runs; raw audio is prepared only if at least one model is permitted."""
    paths = test_runtime_paths(tmp_path)
    config = _voice_config(
        paths,
        voice={"enabled": True, "stt": {"api_key": "test-stt", "allow_in_locked_rooms": opt_in}},
    )
    persist_offline_entity_accounts(config, paths)
    _observe(paths, [alias])
    client_factory, stt_requests = _recording_stt_client("as spoken")
    monkeypatch.setattr(voice.httpx, "AsyncClient", client_factory)
    download = AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg"))
    monkeypatch.setattr(voice, "_download_audio", download)
    local, cloud = ScriptedModel([answer("cleaned locally")]), ScriptedModel([answer("cleaned remotely")])
    install_model_providers(monkeypatch, {"local": local, "default": cloud})
    room = nio.MatrixRoom(ROOM, "@mindroom_router:localhost")
    event = _make_voice_event(sender="@alice:localhost")
    args = (AsyncMock(), paths.storage_root, room, event, config)
    with strict_outbound_ai_scope():
        prepared = (
            await voice.prepare_raw_voice_fallback_message(*args, runtime_paths=paths, thread_id=None)
            if raw_entry
            else await voice.prepare_voice_message(
                *args,
                runtime_paths=paths,
                thread_id=None,
                membership_index=isolated_membership_index(),
            )
        )
    assert prepared is not None
    sends_to_stt = opt_in and alias == "local" and not raw_entry
    assert len(stt_requests) == len(local.requests) == int(sends_to_stt)
    assert not cloud.requests
    content = prepared.source["content"]
    assert (content.get(VOICE_RAW_AUDIO_FALLBACK_KEY) is True) != sends_to_stt
    assert len(content.get(ATTACHMENT_IDS_KEY, [])) == download.await_count == int(alias == "local")
    if sends_to_stt:
        assert prepared.text.endswith("cleaned locally")


@pytest.mark.asyncio
async def test_speech_choke_point_denies_before_connecting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct callers cannot reach the configured STT endpoint without an opt-in."""
    paths = test_runtime_paths(tmp_path)
    client_factory, stt_requests = _recording_stt_client("must not receive this")
    monkeypatch.setattr(voice.httpx, "AsyncClient", client_factory)
    with room_model_policy_scope(LOCK), pytest.raises(RoomModelPolicyViolation, match="STT"):
        await voice.transcribe_speech(b"audio", _voice_config(paths, voice={"stt": {"api_key": "test-stt"}}), paths)
    assert not stt_requests


@pytest.mark.asyncio
async def test_dictation_checks_room_on_each_request(
    voice_dictation_api: DictationHarness,  # noqa: F811 - pytest fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock acquired after the status probe forbids the upload, without breaking roomless clients or opt-in."""
    api = voice_dictation_api
    config = _voice_config(
        api.runtime_paths,
        administrators=[ADMIN],
        voice={"enabled": True, "stt": {"api_key": "test-stt"}},
    )
    api.publish(config)
    homeserver = RoomStateHomeserver()
    client = homeserver.client()
    client.rooms = {ROOM: nio.MatrixRoom(ROOM, "@mindroom_router:localhost")}
    client.user_id = "@mindroom_router:localhost"
    monkeypatch.setattr(app_state(main.app), "room_bots", {"router": SimpleNamespace(client=client, running=True)})
    with strict_outbound_ai_scope():
        assert (await api.status(ADMIN, room_id=ROOM)).status_code == 200
        homeserver.events[ROOM_SETTINGS_EVENT_TYPE, "allowed_models"] = {"value": ["default"]}
        assert (await api.transcribe(ADMIN, audio=_dictation_wav(), room_id=ROOM)).status_code == 403
        assert (await api.status(ADMIN, room_id=ROOM)).status_code == 403
        assert not api.stt_requests

        assert (await api.transcribe(ADMIN, audio=_dictation_wav())).status_code == 200
        opted_in = config.model_copy(deep=True)
        opted_in.voice.stt.allow_in_locked_rooms = True
        api.publish(opted_in)
        assert (await api.transcribe(ADMIN, audio=_dictation_wav(), room_id=ROOM)).status_code == 200

        # A failed steward refresh is 503 even with a recent lock, whether STT opted in or not.
        client.room_get_state_event.side_effect = TimeoutError
        assert (await api.transcribe(ADMIN, audio=_dictation_wav(), room_id=ROOM)).status_code == 503
        api.publish(config)
        assert (await api.status(ADMIN, room_id=ROOM)).status_code == 503
    assert len(api.stt_requests) == 2


def _allowed_models(*aliases: str) -> dict[str, object]:
    return {"type": ROOM_SETTINGS_EVENT_TYPE, "state_key": "allowed_models", "content": {"value": list(aliases)}}


@pytest.fixture
def _call_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the real call lifecycle with in-process Matrix and media doubles."""
    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.get_api_key_for_service", lambda *_: "test-key")
    monkeypatch.setattr("mindroom.matrix_rtc.call_backends.request_sfu_grant", AsyncMock(return_value=GRANT))

    async def respond(*_args: object) -> CallAgentResponse:
        policy = active_lock_policy()
        assert policy is not None
        assert policy.allowed_models == ("local",)
        return CallAgentResponse("scoped reply")

    async def tooling(**kwargs: object) -> CallAgentTooling:
        if kwargs["enable_responder"]:
            assert kwargs["active_model_name"] == "local"
        return CallAgentTooling(
            tools=(),
            instructions="Helper",
            execution_identity=_call_execution_identity_from_tool_kwargs(kwargs),
            responder=respond,
        )

    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.build_call_tools", tooling)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_call_network")
@pytest.mark.parametrize("profile", ["realtime", "live", "untrusted-stt", "untrusted-tts", "trusted"])
async def test_locked_call_joins_only_with_two_speech_opt_ins_and_scoped_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
) -> None:
    """Read the Matrix lock at first join, and put a permitted agent behind the trusted speech services."""
    config = {"realtime": _config, "live": _live_config}.get(profile, lambda: _cascaded_config(call_model="fast"))()
    config.models["local"] = ModelConfig(provider="openai", id="trusted-model")
    call_config = config.calls.resolve_agent_config("helper")
    if call_config.backend == "cascaded":
        call_config.stt.allow_in_locked_rooms = profile != "untrusted-stt"
        call_config.tts.allow_in_locked_rooms = profile != "untrusted-tts"
    client, bridge = _client(), FakeBridge()
    client.room_get_state.return_value = _state_response(_remote_member_event(), _allowed_models("local"))
    memory = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.transcript.add_agent_memory", memory)
    config.agents["helper"].memory_backend = "file"
    manager = _manager(client, bridge, tmp_path, config)
    try:
        with strict_outbound_ai_scope():
            await manager._reconcile(_room())
            if profile != "trusted":
                assert bridge.connected_grant is None
                return
            assert isinstance(bridge.agent_options, CascadedVoiceAgentOptions)
            assert (await bridge.agent_options.respond("hello", None)).text == "scoped reply"
            assert bridge.agent_options.on_conversation_turn is not None
            bridge.agent_options.on_conversation_turn("user", "Do not archive this", time.time())
    finally:
        await manager.shutdown()
    assert not list(tmp_path.rglob("*.md"))
    memory.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_call_network")
@pytest.mark.parametrize("verified", [True, False], ids=["locked", "unverified"])
async def test_protected_origin_is_not_read_and_live_call_lock_closes_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    verified: bool,
) -> None:
    """An unlocked call cannot read a locked or unverified origin, or stay connected after it gets its own lock."""
    config = _config()
    config.models["local"] = ModelConfig(provider="openai", id="trusted-model")
    client, bridge = _client(), FakeBridge()
    client.rooms[ORIGIN_ROOM] = _room(room_id=ORIGIN_ROOM)
    client.room_get_state_event.return_value = (
        nio.RoomGetStateEventResponse({"value": ["local"]}, ROOM_SETTINGS_EVENT_TYPE, "allowed_models", ORIGIN_ROOM)
        if verified
        else nio.RoomGetStateEventError("unavailable", "M_UNKNOWN", ORIGIN_ROOM)
    )
    client.room_get_state.return_value = _state_response(_remote_member_event(), _agent_call_state_event())
    resolver = AsyncMock()
    monkeypatch.setattr("mindroom.matrix_rtc.call_manager.resolve_call_origin_context", resolver)
    manager = _manager(client, bridge, tmp_path, config, tool_support=_origin_tool_support())
    try:
        await manager._reconcile(_room())
        assert bridge.connected_grant == GRANT
        resolver.assert_not_awaited()
        observe_room_settings_event(test_runtime_paths(tmp_path), ROOM_ID, _allowed_models("local"))
        await manager.on_room_model_lock_changed(ROOM_ID)
        assert bridge.closed
        assert manager.live_call(ROOM_ID) is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_call_transcripts_gate_stt_and_redirect_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A locked call's audio never reaches untrusted STT, and its notes use only the allowed alias."""
    paths = test_runtime_paths(tmp_path)
    config = _notes_config(paths)
    transcript = _transcript()
    requests = _patch_stt(monkeypatch, httpx.Response(200, json={"text": "Actually transcribed"}))
    trusted = ScriptedModel([answer('{"summary":"Notes from the permitted model."}', usage(10, 3))])
    forbidden = ScriptedModel([answer('{"summary":"Wrong model."}', usage(10, 3))])
    install_model_providers(monkeypatch, {"default": trusted, "notes": forbidden})

    async def room_policy(room_id: str) -> RoomModelPolicy | None:
        assert room_id == transcript.room_id
        return resolve_room_model_policy(config, paths, room_id)

    writer = ModelNotesWriter(lambda: config, paths)
    clock = FakeClock()
    observe_room_settings_event(paths, transcript.room_id, _allowed_models("default"))
    service = CallTranscriptService(
        CallTranscriptStore(paths.storage_root),
        FakeRoom(),
        SpeechTranscriber(lambda: config, paths),
        FakeNotes(),
        clock=clock,
        room_policy=room_policy,
    )
    try:
        call = await service.join(transcript.room_id, ANN)
        with strict_outbound_ai_scope():
            line = await service.speech(call.id, ANN, audio=_wav(), started_at=clock())
            assert line is not None
            assert line.kind == "gap"
            assert not requests
            config.voice.stt.allow_in_locked_rooms = True
            line = await service.speech(call.id, ANN, audio=_wav(), started_at=clock())
            assert line is not None
            assert line.text == "Actually transcribed"
            assert len(requests) == 1
            assert await writer.write_notes(transcript) == "Notes from the permitted model."
            observe_room_settings_event(paths, transcript.room_id, _allowed_models("stale"))
            assert await writer.write_notes(transcript) is None
        assert not forbidden.requests
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_live_settings_callback_applies_lock_before_call_reconciliation(tmp_path: Path) -> None:
    """The sync callback notifies the call runtime using the live setting, before any re-read."""
    room_id = "!call:localhost"
    paths = test_runtime_paths(tmp_path)

    async def changed(changed_room_id: str) -> None:
        assert cached_allowed_models_state(paths, changed_room_id).values == ("default",)

    notify = AsyncMock(side_effect=changed)
    bot = SimpleNamespace(
        runtime_paths=paths,
        client=None,
        orchestrator=SimpleNamespace(on_room_model_lock_changed=notify),
        _in_room=AsyncMock(return_value=True),
    )
    event = nio.UnknownEvent.from_dict(
        {
            "type": ROOM_SETTINGS_EVENT_TYPE,
            "state_key": "allowed_models",
            "event_id": "$lock",
            "sender": "@admin:localhost",
            "origin_server_ts": 1,
            "content": {"value": ["default"]},
        },
    )
    await AgentBot._on_room_state_event(bot, nio.MatrixRoom(room_id, "@agent:localhost"), event)
    notify.assert_awaited_once_with(room_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "registered",
    [
        "openai",
        "gemini",
        "groq",
        "eleven_labs",
        "cartesia",
        "claude_agent",
        "fal",
        "replicate",
        "lumalabs",
        "modelslabs",
    ],
)
@pytest.mark.parametrize("gate", [None, ToolGate.CONFIRM])
async def test_locked_cli_refuses_registered_ai_tool_even_under_a_preset(
    tmp_path: Path,
    registered: str,
    gate: ToolGate | None,
) -> None:
    """Neither direct dispatch nor approval may run an AI-service tool under a lock."""
    sent = []

    async def synthesize() -> str:
        sent.append("room content")
        return "synthesized"

    toolkit = replace(_function(synthesize, gate=gate), name=registered)
    catalog = await _catalog(tmp_path, [toolkit], owners={"synthesize": "authored-preset"})
    with room_model_policy_scope(RoomModelPolicy("!room:test", ("local",))):
        events = await _events(catalog, registered, "synthesize")

    assert not sent
    [event] = events
    assert isinstance(event, AgentToolCallStep)
    assert event.kind == "completed"
    assert event.call.is_error
    assert "room model lock" in str(event.call.result)


def test_locked_model_tool_batch_refuses_ai_tool_before_approval() -> None:
    """Normal model calls, not only CLI calls, must refuse before generating an approval."""

    def synthesize() -> str:
        pytest.fail("Locked content reached an AI tool entrypoint")

    function = replace(
        adapt_callable(synthesize),
        toolkit="authored-preset",
        registered_toolkit="openai",
        gate=ToolGate.CONFIRM,
    )
    with room_model_policy_scope(RoomModelPolicy("!room:test", ("local",))):
        batch = plan_tool_batch(
            [{"id": "tts", "function": {"name": "synthesize", "arguments": "{}"}}],
            {"synthesize": function},
            calls_so_far=0,
            max_tool_calls_per_turn=None,
            entity=None,
            failing_tools={},
        )

    assert not batch.planned
    assert "room model lock" in batch.answers([])[0].get_content_string()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opted_in", "base_url", "tts_url", "model", "expected"),
    [
        (False, "https://tts.example", None, "tts-test", None),
        (True, None, None, "provider/model", None),
        (True, " ", " ", "tts-test", None),
        (True, None, "https://openrouter.ai/api/v1", "provider/model", None),
        (True, None, "https://tts.example/audio/speech/", "provider/model", "https://tts.example"),
        (True, "https://api.openai.com/v1", None, "tts-test", "https://api.openai.com/v1"),
        (True, "https://openrouter.ai/api/v1", "https://tts.example", "provider/model", "https://openrouter.ai/api/v1"),
    ],
)
async def test_locked_matrix_voice_checks_the_synthesis_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    speech: _SpeechMocks,
    *,
    opted_in: bool,
    base_url: str | None,
    tts_url: str | None,
    model: str,
    expected: str | None,
) -> None:
    """Only opted-in, explicitly configured destinations may receive locked text."""
    monkeypatch.setattr("mindroom.custom_tools.matrix_voice_message.get_secret_from_env", lambda *_: tts_url)
    context = _voice_context(tmp_path, thread_id=None)
    overrides = {"allow_in_locked_rooms": True} if opted_in else {}
    toolkit = MatrixVoiceMessageTools(api_key="test-key", base_url=base_url, model=model, **overrides)
    with room_model_policy_scope(RoomModelPolicy(context.room_id, ("local",))), tool_runtime_context(context):
        payload = json.loads(await toolkit.matrix_voice_message("private text"))

    if expected is None:
        assert payload["status"] == "error"
        assert "room model lock" in payload["message"]
        speech.openai.assert_not_called()
        speech.send_audio.assert_not_awaited()
    else:
        assert payload["status"] == "ok"
        speech.openai.assert_called_once_with(api_key="test-key", base_url=expected)
        speech.send_audio.assert_awaited_once()


@pytest.mark.parametrize("authored_endpoint", [False, True])
def test_matrix_voice_lock_does_not_trust_delegated_tool_credentials(
    tmp_path: Path,
    *,
    authored_endpoint: bool,
) -> None:
    """A credential manager cannot opt in or substitute its own TTS endpoint."""
    stored = {"base_url": "https://untrusted.example", "allow_in_locked_rooms": True}
    tools = builtin_tool_registry()
    paths = test_runtime_paths(tmp_path)
    settings = resolve_tool_settings(
        "matrix_voice_message",
        paths,
        tools=tools,
        worker_target=None,
        credential_overrides=stored,
    )
    assert not settings.values.get("allow_in_locked_rooms")
    authored: dict[str, object] = {"allow_in_locked_rooms": True}
    if authored_endpoint:
        authored["base_url"] = "https://trusted.example"
    settings = resolve_tool_settings(
        "matrix_voice_message",
        paths,
        tools=tools,
        worker_target=None,
        credential_overrides=stored,
        tool_config_overrides=authored,
    )
    assert bool(settings.values.get("allow_in_locked_rooms")) == authored_endpoint

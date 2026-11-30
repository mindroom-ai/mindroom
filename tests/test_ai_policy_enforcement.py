"""The policy denies destinations before outbound transports and optional SDK setup."""

from __future__ import annotations

import socket
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Never, cast
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import nio
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

import mindroom.embeddings.signatures as embedder_signatures
import mindroom.knowledge.rerank as rerank_module
import mindroom.memory.config as memory_module
import mindroom.providers.claude_code.builder as claude_builder
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.ai_policy import AIPolicyError
from mindroom.api import dictation
from mindroom.avatar_generation import _generate_missing_avatars
from mindroom.budgets.monitor import budget_model
from mindroom.call_transcripts.transcriber import SpeechTranscriber
from mindroom.cli.doctor import _check_memory_config, _check_providers
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.calls import CascadedCallProfile, LiveCallProfile, RealtimeCallProfile
from mindroom.config.main import Config
from mindroom.embeddings.embedder_health import probe_embedder
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.factory import create_configured_embedder, embedder_client_signature
from mindroom.error_handling import describe_reply_error
from mindroom.event_journal import EventJournalStore
from mindroom.history.summarizer import _load_compaction_model
from mindroom.hooks import HookBindings
from mindroom.inbound_turn_normalizer import InboundTurnNormalizer, InboundTurnNormalizerDeps
from mindroom.judgment.evaluator import create_judgment_evaluator
from mindroom.judgment.state import JudgmentMessage, JudgmentQuestion, build_judgment_request
from mindroom.knowledge.retrieval import Candidate, Selection, retrieve
from mindroom.knowledge.utils import configured_reranker
from mindroom.llm.errors import AuthenticationFailed, ProviderError
from mindroom.llm.media import Image
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, TurnCompleted
from mindroom.logging_config import get_logger
from mindroom.matrix.guarded_rooms import guarded_room
from mindroom.matrix.identity import MatrixID
from mindroom.matrix_rtc import call_backends
from mindroom.message_target import MessageTarget
from mindroom.providers import registry
from mindroom.skill_learning.reviewer import _fork_policy_allows
from mindroom.tool_system import dependencies, metadata, tool_hooks
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.turn_store import TurnStore
from mindroom.voice import handler as voice_handler
from mindroom.voice.ingress import VoiceIngress, VoiceIngressDeps
from mindroom.voice.readiness import VoiceReadiness
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.conftest import test_runtime_paths
from tests.fakes.scripted_model import Await, ScriptedModel, answer

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, StreamEvent


@pytest.fixture
def forbid_outbound_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Fail each prohibited call and keep evidence even when a caller catches its error."""
    calls: list[str] = []

    def tripwire(name: str) -> Never:
        calls.append(name)
        raise AssertionError(name)

    for package in (httpx, httpx2):
        name = package.__name__

        def send(*_args: object, _name: str = name, **_kwargs: object) -> Never:
            tripwire(f"{_name}.Client.send")

        async def asend(*_args: object, _name: str = name, **_kwargs: object) -> Never:
            tripwire(f"{_name}.AsyncClient.send")

        monkeypatch.setattr(package.Client, "send", send)
        monkeypatch.setattr(package.AsyncClient, "send", asend)
    monkeypatch.setattr(socket, "create_connection", lambda *_a, **_kw: tripwire("socket.create_connection"))
    for module in (dependencies, memory_module, claude_builder, embedder_signatures):
        monkeypatch.setattr(module, "ensure_optional_deps", lambda *_a, **_kw: tripwire("ensure_optional_deps"))
    return calls


@pytest.fixture
def runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Make missing credentials unable to explain why a transport was never reached."""
    paths = test_runtime_paths(tmp_path)
    return replace(
        paths,
        process_env={**paths.process_env, "OPENAI_API_KEY": "test-openai-key", "TYPESAFE_API_KEY": "test-typesafe-key"},
    )


async def _stream(provider: ModelProvider, request: ModelRequest) -> list[StreamEvent]:
    return [event async for event in provider.stream(request)]


@pytest.mark.asyncio
async def test_model_build_and_retained_stream_block_before_media_and_failover(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A blocked primary never builds, downloads media, or reaches its fallback."""
    config = Config.model_validate(
        {
            "models": {
                "default": {"provider": "openai", "id": "test", "tags": ["local"], "fallbacks": ["other"]},
                "other": {"provider": "claude_code", "id": "test", "tags": ["zdr"]},
                "vertex": {"provider": "vertexai_claude", "id": "test"},
            },
        },
    )
    retained = registry.build_model_provider(config, runtime_paths)
    config.ai_policy = AIPolicyConfig(default=["local"], purposes={"chat": ["zdr"]})
    resolve = Mock(side_effect=AssertionError("credential resolution reached"))
    with monkeypatch.context() as patch:
        patch.setattr(registry, "configured_model", resolve)
        with pytest.raises(AIPolicyError) as denied:
            registry.build_model_provider(config, runtime_paths)
    resolve.assert_not_called()
    assert not isinstance(denied.value, ProviderError)
    info = describe_reply_error(denied.value)
    assert info.title == "Blocked by AI policy"
    assert not info.retryable
    assert all(text in info.summary for text in ("models.default", "chat", "zdr", "replaces default"))
    request = ModelRequest(
        messages=(Message(role="user", content="look", images=[Image(url="https://media.invalid/photo")]),),
    )
    with pytest.raises(AIPolicyError):
        await _stream(retained, request)
    # Counting tokens must not require policy approval or install an optional provider SDK.
    assert registry.model_token_counter(config, runtime_paths, "default") is not None
    assert registry.model_token_counter(config, runtime_paths, "other") is not None
    no_adc = replace(
        runtime_paths,
        process_env={**runtime_paths.process_env, "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "nonexistent.json")},
    )
    assert registry.model_token_counter(config, no_adc, "vertex") is not None
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_outage_skips_blocked_fallback_before_build(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real failover streams past a disallowed destination without constructing it."""
    config = Config.model_validate(
        {
            "models": {
                name: {
                    "provider": "openai",
                    "id": name,
                    "tags": tags,
                    "fallbacks": ["blocked", "allowed"] if name == "default" else [],
                }
                for name, tags in [("default", ["local"]), ("blocked", []), ("allowed", ["local"])]
            },
            "ai_policy": {"default": ["local"]},
        },
    )

    async def outage() -> None:
        msg = "test outage"
        raise AuthenticationFailed(msg, provider="openai")

    failed = ScriptedModel([[Await(outage)]])
    permitted = ScriptedModel([answer("permitted fallback")])
    built: list[str] = []

    def build(model: ModelConfig, *_args: object, **_kwargs: object) -> ScriptedModel:
        built.append(model.id)
        return {"default": failed, "allowed": permitted}[model.id]

    monkeypatch.setattr(registry, "_build_adapter", build)
    events = await _stream(
        registry.build_model_provider(config, runtime_paths),
        ModelRequest(messages=(Message(role="user", content="test"),)),
    )
    [done] = [event for event in events if isinstance(event, TurnCompleted)]
    assert done.message.content == "permitted fallback"
    assert done.message.meta.fallback_model == "allowed"
    assert built == ["default", "allowed"]
    assert forbid_outbound_network == []


def test_secondary_llm_targets_cannot_bypass_policy(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
) -> None:
    """A budget swap, a compaction model and a skill-review fork are not trust grants."""
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "test",
                    "pricing": {"input": 5, "output": 5},
                    "tags": ["local"],
                    "fallbacks": ["other"],
                },
                "other": {"provider": "claude_code", "id": "test", "tags": ["chat-only"]},
            },
            "budgets": {"fallback_model": "other", "monthly_limit_usd": 0},
            "ai_policy": {"default": ["local"], "purposes": {"summary": "any"}},
        },
    )
    chosen = budget_model(config, runtime_paths, None, "@alice:localhost", "default")
    assert chosen == "other"
    with pytest.raises(AIPolicyError, match=r"models\.other.*chat"):
        registry.build_model_provider(config, runtime_paths, chosen)
    with pytest.raises(AIPolicyError, match=r"models\.other.*chat"):
        _load_compaction_model(config, runtime_paths, "other")
    assert config.ai_policy is not None
    config.ai_policy.purposes["chat"] = ["local", "chat-only"]
    assert not _fork_policy_allows(config, "other")
    assert not _fork_policy_allows(config, "default")  # A fallback could take the captured chat request.
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_embedder_probe_retained_handle_and_mem0(
    runtime_paths: RuntimePaths,
    tmp_path: Path,
    forbid_outbound_network: list[str],
) -> None:
    """Both semantic embedding clients and Mem0 honor the configured allowlists."""
    config = Config.model_validate(
        {"ai_policy": {"default": ["local"]}, "memory": {"backend": "mem0", "embedder": {"tags": ["local"]}}},
    )
    policy = config.ai_policy
    assert policy is not None
    embedder = create_configured_embedder(config, runtime_paths, caller_retries=True)
    signature = embedder_client_signature(config, runtime_paths)
    collection = memory_module.mem0_collection_name(config)
    with pytest.raises(AIPolicyError, match=r"memory\.llm"):
        await memory_module.create_memory_instance(tmp_path, config, runtime_paths)
    policy.purposes["embedding"] = []
    assert embedder_client_signature(config, runtime_paths) != signature
    assert memory_module.mem0_collection_name(config) == collection
    with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
        create_configured_embedder(config, runtime_paths)
    assert "memory.embedder is blocked" in (probe_embedder(config, runtime_paths) or "")
    with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
        await memory_module.create_memory_instance(tmp_path, config, runtime_paths)
    with pytest.raises(AIPolicyError):
        embedder.embed(["text"], purpose="query")
    with pytest.raises(AIPolicyError):
        await embedder.aembed(["text"], purpose="document")
    assert forbid_outbound_network == []
    policy.purposes["embedding"] = ["local"]
    with pytest.raises(EmbedderRequestError):
        embedder.embed(["permitted control"], purpose="query")
    assert forbid_outbound_network == ["httpx2.Client.send"]


@pytest.mark.parametrize("backend", ["cohere", "sentence_transformers", "vertex_ai", "typesafe", "openai_decisions"])
@pytest.mark.asyncio
async def test_reranker_denial_precedes_thread_and_keeps_hybrid_order(
    backend: str,
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reranker denials leave hybrid order intact and log once, without a traceback."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": []},
            "reranker": {
                "provider": backend,
                **({"model": "test"} if backend not in {"typesafe", "openai_decisions"} else {}),
            },
        },
    )
    assert config.reranker is not None
    submit = Mock(side_effect=AssertionError("reranker thread reached"))
    monkeypatch.setattr(rerank_module._rerank_thread, "submit", submit)
    candidates = [Candidate("first", "first", 0.8), Candidate("second", "second", 0.7)]
    with capture_logs() as logs:
        for _ in range(2):
            with pytest.raises(AIPolicyError):
                await rerank_module.build_reranker(config.reranker, runtime_paths, ai_policy=config.ai_policy)
            assert (
                await retrieve(
                    "query",
                    candidates,
                    Selection(limit=2),
                    reranker=configured_reranker(config, runtime_paths),
                )
                == candidates
            )
    assert [(event["event"], event["consequence"]) for event in logs] == [("ai_policy_blocked", "kept_search_order")]
    submit.assert_not_called()
    assert forbid_outbound_network == []


@pytest.mark.parametrize("backend", ["typesafe", "openai_decisions", "llm"])
@pytest.mark.asyncio
async def test_judgment_abstains_before_network(
    backend: str,
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
) -> None:
    """Probability and LLM judgment denials both abstain instead of dispatching."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test"}},
            "ai_policy": {"default": ["local"]},
            "judgments": {
                "judge": {"provider": backend, **({"model": "default"} if backend == "llm" else {"tags": ["local"]})},
            },
        },
    )
    policy = config.ai_policy
    assert policy is not None
    settings = config.judgments["judge"]
    evaluate = create_judgment_evaluator(settings, config, runtime_paths, threshold=0.5, owner="test", question_id="q")
    assert evaluate is not None
    policy.purposes["judgment"] = []
    if backend != "llm":
        assert (
            create_judgment_evaluator(settings, config, runtime_paths, threshold=0.5, owner="test", question_id="q")
            is None
        )
    request = build_judgment_request(
        JudgmentQuestion(id="q", instructions="Is it simple?", when_true="Yes", when_false="No"),
        (JudgmentMessage("user", "Sort apple and pear."),),
        instructions="",
    )
    result = await evaluate(request)
    assert result.decision is None
    assert result.failure == "policy_blocked"
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_retained_probability_reranker_checks_its_own_purpose(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
) -> None:
    """A bound batch rechecks rerank, not the separate ordinary judgment allowlist."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": [], "purposes": {"rerank": ["local"]}},
            "reranker": {"provider": "typesafe", "tags": ["local"]},
        },
    )
    assert config.ai_policy is not None
    assert config.reranker is not None
    reranker = await rerank_module.build_reranker(config.reranker, runtime_paths, ai_policy=config.ai_policy)
    config.ai_policy.purposes.update(rerank=[], judgment=["local"])
    with pytest.raises(AIPolicyError, match="rerank"):
        await reranker.ascore("query", ["first hit"])
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_stt_and_dictation_refuse_before_credentials_or_audio(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct STT, call transcripts and both HTTP routes refuse the same destination."""
    config = Config.model_validate({"voice": {"dictation": True}, "ai_policy": {"default": ["local"]}})
    lookup = Mock(wraps=voice_handler.get_api_key_for_service)
    monkeypatch.setattr(voice_handler, "get_api_key_for_service", lookup)
    assert voice_handler.resolve_stt_connection(config, runtime_paths) is None
    with pytest.raises(AIPolicyError, match=r"voice\.stt.*speech"):
        await voice_handler.transcribe_speech(b"audio", config, runtime_paths)
    transcriber = SpeechTranscriber(lambda: config, runtime_paths)
    assert await transcriber.transcribe(b"audio", call_id="call", user_id="user", seconds=1) is None
    monkeypatch.setattr(
        dictation,
        "require_client_user",
        AsyncMock(return_value=SimpleNamespace(user_id="@user:local")),
    )
    snapshot = SimpleNamespace(runtime_config=config, runtime_paths=runtime_paths)
    monkeypatch.setattr(dictation.config_lifecycle, "bind_current_request_snapshot", lambda _: snapshot)
    app = FastAPI()
    app.include_router(dictation.router)
    async with httpx.ASGITransport(app=app) as transport:
        for method, path in (("GET", "status"), ("POST", "transcribe")):
            request = httpx.Request(method, f"http://localhost/api/dictation/v1/{path}", content=b"not multipart")
            response = await transport.handle_async_request(request)
            assert response.status_code == 403
            await response.aread()
            assert "voice.stt is blocked by AI policy (speech)" in response.json()["error"]
    lookup.assert_not_called()
    assert forbid_outbound_network == []
    config.voice.stt.tags = ["local"]
    connection = voice_handler.resolve_stt_connection(config, runtime_paths)
    assert connection is not None
    assert connection[1] == "test-openai-key"
    assert await voice_handler.transcribe_speech(b"audio", config, runtime_paths) is None
    assert forbid_outbound_network == ["httpx.AsyncClient.send"]


@pytest.mark.asyncio
async def test_voice_policy_drops_ingress_once_and_allows_fresh_preparation(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Denied audio never becomes a fallback turn or checkpoint, even on replay."""
    config = Config.model_validate(
        {"models": {"default": {"provider": "openai", "id": "test"}}, "ai_policy": {"default": ["local"]}},
    )
    room = nio.MatrixRoom("!voice:localhost", "@bot:localhost")
    event = cast(
        "nio.RoomMessageAudio",
        nio.RoomMessageAudio.from_dict(
            {
                "type": "m.room.message",
                "event_id": "$voice",
                "sender": "@user:localhost",
                "origin_server_ts": 1,
                "content": {"msgtype": "m.audio", "body": "voice.ogg", "url": "mxc://localhost/voice"},
            },
        ),
    )
    target = MessageTarget.resolve(room.room_id, "$thread", event.event_id)
    journal = EventJournalStore.open_sqlite(tmp_path / "journal.sqlite")
    runtime = Mock(
        config=config,
        client=Mock(spec=nio.AsyncClient),
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )
    runtime.orchestrator.event_journal_store.return_value = journal
    logger = get_logger(__name__)
    normalizer = InboundTurnNormalizer(InboundTurnNormalizerDeps(runtime, logger, tmp_path, runtime_paths))
    store = Mock(spec=TurnStore, prepared_voice_for_source=AsyncMock(return_value=None))
    store.record_prepared_voice.side_effect = lambda _room, _event, source: source
    readiness = VoiceReadiness(normalizer, store, logger)
    download = AsyncMock(return_value=None)
    monkeypatch.setattr(voice_handler, "_download_audio", download)
    delivery = Mock(send_text=AsyncMock(return_value="$notice"))
    bot_id = MatrixID.parse("@bot:localhost")
    deps = VoiceIngressDeps(runtime, logger, runtime_paths, bot_id, Mock(), Mock(), delivery, readiness, Mock())
    ingress = VoiceIngress(deps)
    kwargs = {"room": room, "event": event, "coalescing_thread_id": "$thread", "dispatch_timing": None}
    try:
        with guarded_room(room.room_id):
            assert await ingress._ready_voice_event(**kwargs, voice_target=target, facts=Mock()) is None
        delivery.send_text.assert_not_called()
        for _ in range(2):
            assert await ingress._ready_voice_event(**kwargs, voice_target=target, facts=Mock()) is None
        delivery.send_text.assert_awaited_once()
        assert delivery.send_text.call_args.args[0].response_text == (
            "Audio wasn't processed because voice.stt is blocked by AI policy (speech)."
        )
        download.assert_not_called()
        store.record_prepared_voice.assert_not_called()
        config.voice.stt.tags = ["local"]
        await readiness.prepare(**kwargs, target=target)
        assert download.await_count == 2  # Ordinary failures still reach the raw-audio fallback.
        assert await voice_handler._process_transcription("raw transcript", config, runtime_paths) == "raw transcript"
        store.prepared_voice_for_source.return_value = store.record_prepared_voice.call_args.args[2]
        config.voice.stt.tags = []
        with pytest.raises(AIPolicyError):
            await readiness.prepare(**kwargs, target=target)
    finally:
        await journal.close()
    assert forbid_outbound_network == []


@pytest.mark.parametrize("blocked", ["realtime", "live", "stt", "tts"])
def test_call_backend_gates_every_component_before_any_credential_lookup(
    blocked: str,
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cascaded call never reads one component's key before checking the other component."""
    fields = {"model": "test", "credentials_service": "openai"}
    if blocked == "realtime":
        profile = RealtimeCallProfile(backend="realtime", voice="test", **fields)
    elif blocked == "live":
        profile = LiveCallProfile(backend="live", voice="test", **fields)
    else:
        services = {name: {**fields, "tags": [] if name == blocked else ["local"]} for name in ("stt", "tts")}
        profile = CascadedCallProfile.model_validate({"backend": "cascaded", **services})
    lookup = Mock(wraps=call_backends.get_api_key_for_service)
    monkeypatch.setattr(call_backends, "get_api_key_for_service", lookup)
    kwargs = {"agent_name": "agent", "room_id": None}
    policy = AIPolicyConfig(default=["local"])
    assert call_backends.resolve_voice_backend(profile, runtime_paths, ai_policy=policy, **kwargs) is None
    lookup.assert_not_called()
    assert call_backends.resolve_voice_backend(profile, runtime_paths, **kwargs) is not None
    lookup.assert_called()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_ai_tools_hide_before_construction_and_recheck_retained_calls(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Authored facts stay intact and a live policy replacement reaches an already bound tool."""
    names = ["scheduler", "duckduckgo", "matrix_voice_message", "openai"]
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent", "tools": names}},
            "ai_policy": {"default": ["local"], "tool_tags": {"matrix_voice_message": ["local"]}},
        },
    )
    tools = builtin_tool_registry()
    agent_tools = resolve_agent_tools(config, "agent", tools)
    assert set(agent_tools.facts.tool_names) == set(names)
    assert set(agent_tools.tool_names) == {entry.name for entry in agent_tools.candidates()} == set(names[:-1])
    install = Mock(side_effect=AssertionError("dependency check reached"))
    monkeypatch.setattr(metadata, "ensure_tool_deps", install)
    with pytest.raises(AIPolicyError, match=r"tools\.openai.*ai_tool"):
        metadata.get_tool_by_name("openai", runtime_paths, tools=tools, runtime_config=config, worker_target=None)
    install.assert_not_called()
    active = [config]
    context = make_test_tool_runtime_context(
        agent_name="agent",
        target=MessageTarget.resolve("!room:localhost", None, "$event"),
        requester_id="@user:localhost",
        client=Mock(),
        config=config,
        config_provider=lambda: active[0],
        runtime_paths=runtime_paths,
        conversation_reader=Mock(),
        relations=Mock(),
    )
    retained = AsyncMock(return_value="sent")
    kwargs = {
        "registered_toolkit": "matrix_voice_message",
        "detached_hooks": HookBindings(),
        "config": config,
        "runtime_paths": runtime_paths,
        "origin": None,
        "approval_gate": None,
    }
    with tool_runtime_context(context):
        assert await tool_hooks._execute_bridge("matrix_voice_message", retained, {}, **kwargs) == "sent"
        active[0] = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
        with pytest.raises(AIPolicyError, match="matrix_voice_message"):
            await tool_hooks._execute_bridge("matrix_voice_message", retained, {}, **kwargs)
    retained.assert_awaited_once()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_avatar_and_doctor_skip_blocked_destinations(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI checks cannot probe forbidden inference destinations, including the implicit memory LLM."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test"}},
            "memory": {"backend": "mem0"},
            "ai_policy": {"default": []},
        },
    )
    with pytest.raises(AIPolicyError, match=r"tools\.avatar_generation.*ai_tool"):
        await _generate_missing_avatars(config, runtime_paths, {("spaces", "root_space")})
    assert _check_providers(config, runtime_paths) == _check_memory_config(config, runtime_paths) == (0, 0, 0)
    printed = capsys.readouterr().out
    assert printed.count("Skipped due to AI policy:") == 3
    assert forbid_outbound_network == []
    config.ai_policy = None
    with pytest.raises(AssertionError, match=r"httpx\.Client\.send"):
        _check_providers(config, runtime_paths)
    assert forbid_outbound_network == ["httpx.Client.send"]

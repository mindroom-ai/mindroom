"""The policy denies destinations before outbound transports and optional SDK setup."""

from __future__ import annotations

import asyncio
import socket
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Never, cast
from unittest.mock import AsyncMock, MagicMock, Mock

import httpx
import httpx2
import nio
import pytest
from structlog.testing import capture_logs

import mindroom.custom_tools.memory as memory_tool_module
import mindroom.embeddings.signatures as embedder_signatures
import mindroom.knowledge.rerank as rerank_module
import mindroom.memory._file_backend as file_memory_module
import mindroom.memory.config as memory_module
import mindroom.providers.claude_code.builder as claude_builder
import mindroom.providers.github_copilot.builder as copilot_builder
from mindroom.ai import ai_response
from mindroom.ai_policy import AIPolicyError
from mindroom.avatar_generation import _generate_missing_avatars
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.budgets.monitor import budget_model
from mindroom.call_transcripts.transcriber import SpeechTranscriber
from mindroom.cli.doctor import _check_memory_config, _check_providers
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.calls import CascadedCallProfile, LiveCallProfile, RealtimeCallProfile
from mindroom.config.main import Config
from mindroom.constants import ATTACHMENT_IDS_KEY, VOICE_RAW_AUDIO_FALLBACK_KEY
from mindroom.credentials import sync as credential_keys
from mindroom.custom_tools.memory import MemoryTools
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.embeddings.embedder_health import probe_embedder
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.factory import create_configured_embedder, embedder_client_signature
from mindroom.error_handling import describe_reply_error
from mindroom.history.summarizer import _load_compaction_model
from mindroom.hooks import HookBindings
from mindroom.judgment.evaluator import create_choice_evaluator, create_judgment_evaluator
from mindroom.judgment.state import JudgmentMessage, JudgmentQuestion, JudgmentRequest, build_judgment_request
from mindroom.knowledge.retrieval import Candidate, Selection, retrieve
from mindroom.knowledge.utils import configured_reranker
from mindroom.llm.errors import AuthenticationFailed, ProviderError
from mindroom.llm.media import Audio
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, TurnCompleted
from mindroom.matrix_rtc import call_backends
from mindroom.memory import MemorySearchOutcome
from mindroom.message_target import MessageTarget
from mindroom.providers import registry
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    RoomMessageSourceSpec,
    TriageSpec,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.triage import TriageOutcome, evaluate_triage
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_runner import _participation_for_request
from mindroom.response_sources import ResponseSources
from mindroom.token_counting import families
from mindroom.tool_system import dependencies, metadata, tool_hooks
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.invocation import ToolCall, ToolCallContext, execute_tool_call
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    detached_requester_context,
    live_runtime_config,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolFunction
from mindroom.voice import handler as voice_handler
from tests.agent_tool_helpers import call_entrypoint, toolkit_offers
from tests.authorization_helpers import isolated_membership_index, make_test_tool_runtime_context
from tests.conftest import bind_runtime_paths, make_turn_context, request_envelope, test_runtime_paths
from tests.contacts.test_turns import CONTACT_ROOM, DAVE, DAVE_PERSON, _bot, _contact, _record
from tests.contacts.test_turns import _setup as _setup_contacts
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.identity_helpers import persist_entity_accounts
from tests.providers.bare_adapter import drain
from tests.test_turns_focused import _build_harness, _entity_user_id, _room_with_members

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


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
    for module in (dependencies, memory_module, claude_builder, copilot_builder, embedder_signatures):
        monkeypatch.setattr(module, "ensure_optional_deps", lambda *_a, **_kw: tripwire("ensure_optional_deps"))
    monkeypatch.setattr(
        copilot_builder,
        "configured_copilot_token",
        lambda *_a, **_kw: tripwire("Copilot token lookup"),
    )
    return calls


@pytest.fixture
def runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Make missing credentials unable to explain why a transport was never reached."""
    paths = test_runtime_paths(tmp_path)
    return replace(
        paths,
        process_env={**paths.process_env, "OPENAI_API_KEY": "test-openai-key", "TYPESAFE_API_KEY": "test-typesafe-key"},
    )


@pytest.mark.parametrize(
    ("model", "tokens"),
    [
        ({"provider": "openai", "id": "gpt-4"}, 11),
        ({"provider": "openai", "id": "gpt-4", "extra_kwargs": {"base_url": "https://proxy.example/v1"}}, 4),
        ({"provider": "openrouter", "id": "openai/gpt-4"}, 11),
        ({"provider": "openrouter", "id": "openai/gpt-4", "api": "responses"}, 4),
        ({"provider": "claude_code", "id": "test"}, 8),
        ({"provider": "copilot", "id": "gemini-3.8-flash"}, 6),
    ],
)
def test_model_build_refuses_blocked_primary_without_blocking_token_counting(
    model: dict[str, object],
    tokens: int,
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocked primaries do not build adapters, but keep their own local tokenizer or estimate."""
    config = Config.model_validate(
        {
            "models": {"default": {**model, "tags": ["local"]}},
            "ai_policy": {"default": ["local"], "purposes": {"chat": ["zdr"]}},
        },
    )
    with pytest.raises(AIPolicyError) as denied:
        registry.build_model_provider(config, runtime_paths)
    assert not isinstance(denied.value, ProviderError)
    info = describe_reply_error(denied.value)
    assert info.kind == "runtime_error"
    assert info.code == "ai_policy_blocked"
    assert info.title == "Blocked by AI policy"
    assert not info.retryable
    assert all(text in info.summary for text in ("models.default", "chat", "zdr", "replaces default"))
    # Distinguish the exact OpenAI encoding from the shared estimate without any downloads.
    monkeypatch.setattr(families, "_encoding_tokens", lambda name, _text: 11 if name == "cl100k_base" else 4)
    assert registry.model_token_counter(config, runtime_paths, "default").estimate("sample text") == tokens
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
    events = await drain(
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
    """A budget swap or a compaction model is not a separate trust grant."""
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
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_embedder_probe_build_gate_and_mem0(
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
    assert forbid_outbound_network == []
    policy.purposes["embedding"] = ["local"]
    embedder = create_configured_embedder(config, runtime_paths, caller_retries=True)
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
    """The rerank override denies even otherwise allowed tags, keeping search order and logging once."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["local"], "purposes": {"rerank": []}},
            "reranker": {
                "provider": backend,
                "tags": ["local"],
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
            with pytest.raises(AIPolicyError, match="blocked for rerank"):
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
            "models": {"default": {"provider": "openai", "id": "test", "tags": ["local"]}},
            "ai_policy": {"default": ["local"], "purposes": {"judgment": []}},
            "judgments": {
                "judge": {"provider": backend, **({"model": "default"} if backend == "llm" else {"tags": ["local"]})},
            },
        },
    )
    settings = config.judgments["judge"]
    evaluate = create_judgment_evaluator(settings, config, runtime_paths, threshold=0.5, owner="test", question_id="q")
    assert evaluate is not None
    result = await evaluate(_judgment_request())
    assert result.decision is None
    assert result.failure == "policy_blocked"
    assert forbid_outbound_network == []


def _judgment_request() -> JudgmentRequest:
    return build_judgment_request(
        JudgmentQuestion(id="q", instructions="Is it simple?", when_true="Yes", when_false="No"),
        (JudgmentMessage("user", "Sort apple and pear."),),
        instructions="",
    )


@pytest.mark.asyncio
async def test_probability_judgment_denials_use_distinct_aliases(runtime_paths: RuntimePaths) -> None:
    """Distinct aliases can hold equal settings; a copy still resolves by equality."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": "any", "purposes": {"judgment": []}},
            "judgments": {alias: {"provider": "typesafe"} for alias in ("first", "second")},
        },
    )
    with capture_logs() as logs:
        for settings in (
            config.judgments["first"].model_copy(),
            config.judgments["second"],
            config.judgments["second"],
        ):
            evaluate = create_choice_evaluator(
                settings,
                config,
                runtime_paths,
                owner="test",
                question_id="q",
                threshold=0.5,
            )
            assert evaluate is not None
            result = await evaluate(_judgment_request())
            assert result.decision is None
            assert result.failure == "policy_blocked"
    assert [(row["destination"], row["site"]) for row in logs if row["event"] == "ai_policy_blocked"] == [
        ("judgments.first", "judgments.first"),
        ("judgments.second", "judgments.second"),
    ]
    assert [row["failure"] for row in logs if row["event"] == "Judgment evaluated"] == ["policy_blocked"] * 3


@pytest.mark.asyncio
async def test_triage_preserves_probability_policy_block(runtime_paths: RuntimePaths) -> None:
    """Triage fails closed with the policy failure, not a missing-credential report."""
    config = Config.model_validate(
        {"ai_policy": {"default": []}, "judgments": {"cheap": {"provider": "typesafe"}}},
    )
    room = "!test:example.org"
    rule = ReactiveTriggerRecord(
        trigger_id="watch",
        owner_user_id="@test:example.org",
        created_at=1,
        updated_at=1,
        source=RoomMessageSourceSpec(room_id=room),
        target=TriggerTargetSpec(agent="mind", room_id=room, prompt="Check the watch"),
        triage=TriageSpec(instructions="Check the condition", judgment="cheap"),
    )
    event = TriggerEvent(source_type="room_message", source_id=room, kind="message", event_id="$ev", timestamp=1)
    assert await evaluate_triage(rule, event, config=config, runtime_paths=runtime_paths) == TriageOutcome(
        act=False,
        failure="policy_blocked",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("has_judge", [False, True])
async def test_adaptive_participation_cannot_use_chat_permission_for_judgment(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    has_judge: bool,
) -> None:
    """The real reply loop ends quietly, including after a separate judgment is denied."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test", "tags": ["local"]}},
            "agents": {"helper": {"display_name": "Helper", "participation": {}}},
            "judgments": {"default": {"provider": "typesafe"}} if has_judge else {},
            "ai_policy": {"default": ["local"], "purposes": {"judgment": []}},
            "memory": "none",
        },
    )
    persist_entity_accounts(config, runtime_paths)
    reply = ScriptedModel([answer('{"action":"respond","reason":"Useful help"}'), answer("Should not be sent")])
    build = Mock(return_value=reply)
    monkeypatch.setattr(registry, "_build_adapter", build)
    envelope = request_envelope(agent_name="helper", thread_id="$thread")
    request = ResponseRequest(
        thread_history=(),
        prompt="Can anyone help with this?",
        response_envelope=envelope,
        sources=ResponseSources((envelope.source_event_id,), (envelope.source_event_id,)),
        participation=config.agents["helper"].participation,
    )
    gate = _participation_for_request(request, config, runtime_paths)
    assert gate is not None
    ctx = replace(make_turn_context("helper", thread_id="$thread"), participation=gate, prompt=request.prompt)

    with capture_logs() as logs:
        result = await ai_response(ctx, runtime_paths, config)

    build.assert_called_once()  # The chat provider was allowed to build; the fallback judgment provider was not.
    assert not result.text
    assert gate.is_silent
    assert not gate.is_declined
    assert gate.decision is not None
    assert gate.decision.reason == "policy_blocked", logs
    assert reply.requests == []
    assert forbid_outbound_network == []
    assert not any(log["event"] == "Participation decision failed" for log in logs)


@pytest.mark.asyncio
async def test_stt_and_call_transcripts_refuse_before_credentials_or_audio(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct STT and call transcripts refuse the same destination."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "normalizer"}},
            "voice": {"dictation": True},
            "ai_policy": {"default": ["local"]},
        },
    )
    lookup = Mock(wraps=credential_keys.get_api_key_for_service)
    monkeypatch.setattr(credential_keys, "get_api_key_for_service", lookup)
    with pytest.raises(AIPolicyError):
        voice_handler.resolve_stt_connection(config, runtime_paths)
    with pytest.raises(AIPolicyError, match=r"voice\.stt.*speech"):
        await voice_handler.transcribe_speech(b"audio", config, runtime_paths)
    transcriber = SpeechTranscriber(lambda: config, runtime_paths)
    assert await transcriber.transcribe(b"audio", call_id="call", user_id="user", seconds=1) is None
    with capture_logs() as logs:
        assert await voice_handler._process_transcription("raw transcript", config, runtime_paths) == "raw transcript"
    assert [(row["destination"], row["purpose"]) for row in logs if row["event"] == "ai_policy_blocked"] == [
        ("models.default", "speech"),
    ]
    lookup.assert_not_called()
    assert forbid_outbound_network == []
    config.voice.stt.tags = ["local"]
    connection = voice_handler.resolve_stt_connection(config, runtime_paths)
    assert connection is not None
    assert connection[1] == "test-openai-key"
    assert await voice_handler.transcribe_speech(b"audio", config, runtime_paths) is None
    assert forbid_outbound_network == ["httpx.AsyncClient.send"]


@pytest.fixture
def voice_config(runtime_paths: RuntimePaths) -> Config:
    """Block speech independently from the permitted chat destination."""
    return bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {"general": {"display_name": "General"}, "research": {"display_name": "Research"}},
                "voice": {"enabled": True},
                "ai_policy": {"default": ["local"], "purposes": {"chat": "any"}},
            },
        ),
        runtime_paths,
    )


def _voice_event(room: nio.MatrixRoom, *, sender: str = "@user:localhost", mention: str) -> nio.RoomMessageAudio:
    event = nio.Event.parse_event(
        {
            "type": "m.room.message",
            "event_id": "$voice:localhost",
            "room_id": room.room_id,
            "sender": sender,
            "origin_server_ts": 1_000_000,
            "content": {
                "msgtype": "m.audio",
                "body": "note.ogg",
                "url": "mxc://localhost/audio",
                "m.mentions": {"user_ids": [mention]},
            },
        },
    )
    assert isinstance(event, nio.RoomMessageAudio)
    return event


@pytest.mark.asyncio
async def test_voice_policy_notice_retries_without_preparing_audio(
    voice_config: Config,
    tmp_path: Path,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked event retries two failed notice sends, then settles without a turn or audio fallback."""
    harness = _build_harness(voice_config, tmp_path)
    room = _room_with_members(voice_config, "general")
    bot_id = _entity_user_id(voice_config, "general")
    event = _voice_event(room, mention=bot_id)
    send = AsyncMock(side_effect=[None, RuntimeError("Matrix reply lost"), "$notice:localhost"])
    download = AsyncMock(return_value=None)
    retry = Mock()
    settle = AsyncMock()
    monkeypatch.setattr(harness.gateway, "send_text", send)
    monkeypatch.setattr(harness.gate, "_on_undelivered_source", retry)
    monkeypatch.setattr(harness.gate, "_on_intentionally_ignored_sources", settle)
    harness.runtime.orchestrator.journal_store = harness.journal_store
    monkeypatch.setattr(voice_handler, "_download_audio", download)

    for attempt in range(3):
        assert await harness.ingress.handle_media_event(room, event) is TurnDispatchOutcome.DEFERRED
        await harness.gate.drain_all()
        assert retry.call_count == min(attempt + 1, 2)
        assert settle.await_count == (attempt == 2)

    settle.assert_awaited_once_with((event.event_id,))
    assert await harness.journal_store.room_event_owner(room.room_id, event.event_id, "voice_policy_blocked") == bot_id
    assert send.await_count == 3
    first, *repeats = [call.args[0] for call in send.await_args_list]
    assert first.transaction_id
    assert all(request.transaction_id == first.transaction_id for request in repeats)
    assert first.response_text == "Audio wasn't processed because voice.stt is blocked by AI policy (speech)."
    assert first.extra_content == {"msgtype": "m.notice"}
    download.assert_not_awaited()
    assert not harness.gate_batches
    assert await harness.turn_store.prepared_voice_for_source(event.event_id) is None
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_voice_disabled_dispatches_real_raw_audio_and_replays_its_checkpoint(
    voice_config: Config,
    tmp_path: Path,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chat path gets audio with no STT notice when voice transcription is disabled."""
    voice_config.voice.enabled = False
    harness = _build_harness(voice_config, tmp_path)
    harness.runner.answers = False  # Keep the checkpoint until the simulated replay.
    room = _room_with_members(voice_config, "general")
    event = _voice_event(room, mention=_entity_user_id(voice_config, "general"))
    download = AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg"))
    monkeypatch.setattr(voice_handler, "_download_audio", download)

    await harness.ingress.handle_media_event(room, event)
    await harness.gate.drain_all()

    [batch] = harness.gate_batches
    prepared = batch.event
    assert prepared.source["content"][VOICE_RAW_AUDIO_FALLBACK_KEY] is True
    [request] = harness.runner.requests
    assert request.payload_preparation is not None
    inputs = request.payload_preparation.payload_inputs
    assert inputs.raw_audio_fallback
    assert inputs.trusted_attachment_ids == tuple(prepared.source["content"][ATTACHMENT_IDS_KEY])
    assert harness.gateway.sent == []
    checkpoint = await harness.turn_store.prepared_voice_for_source(event.event_id)
    assert checkpoint is not None
    args = {
        "room": room,
        "event": event,
        "target": MessageTarget.resolve(room.room_id, checkpoint.coalescing_thread_id, event.event_id).with_thread_root(
            checkpoint.thread_id,
        ),
        "coalescing_thread_id": checkpoint.coalescing_thread_id,
        "dispatch_timing": None,
    }
    assert (await harness.voice.deps.readiness.prepare(**args)).source["content"] == prepared.source["content"]
    voice_config.voice.enabled = True
    with pytest.raises(AIPolicyError, match=r"voice\.stt"):
        await harness.voice.deps.readiness.prepare(**args)
    download.assert_awaited_once()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_voice_policy_notice_skips_unaddressed_and_contact_room_ingress(
    voice_config: Config,
    tmp_path: Path,
) -> None:
    """Neither a different addressee nor an actual contact room may get this bot's refusal."""
    harness = _build_harness(voice_config, tmp_path / "normal")
    room = _room_with_members(voice_config, "general", "research")
    elsewhere = _voice_event(room, mention=_entity_user_id(voice_config, "research"))
    assert await harness.ingress.handle_media_event(room, elsewhere) is TurnDispatchOutcome.DEFERRED
    await harness.gate.drain_all()
    assert harness.gateway.sent == []

    contact_config, paths = _setup_contacts(tmp_path / "contact")
    contact_config.voice.enabled = True
    contact_config.ai_policy = AIPolicyConfig(default=["local"])
    _contact(paths, _record(requester=DAVE_PERSON))
    bot = _bot(contact_config, paths)
    assert bot.client is not None
    bot_id = bot.client.user_id
    room = nio.MatrixRoom(CONTACT_ROOM, bot_id)
    room.add_member(DAVE, DAVE, None)
    room.add_member(bot_id, bot_id, None)
    addressed = _voice_event(room, sender=DAVE, mention=bot_id)
    assert await bot._turn_ingress.handle_media_event(room, addressed) is TurnDispatchOutcome.DEFERRED
    await bot._coalescing_gate.drain_all()
    bot.client.room_send.assert_not_awaited()
    journal = bot.orchestrator.event_journal_store()
    assert await journal.room_event_owner(room.room_id, addressed.event_id, "voice_policy_blocked") is None


@pytest.mark.asyncio
async def test_voice_message_waiting_for_approval_in_contact_room_gets_an_hourglass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With policy off, the voice readiness task can still send its fixed waiting reaction to a contact."""
    config, paths = _setup_contacts(tmp_path)
    _contact(paths, _record(requester=DAVE_PERSON))
    bot = _bot(config, paths)
    assert bot.client is not None
    bot_id = bot.client.user_id
    room = nio.MatrixRoom(CONTACT_ROOM, bot_id)
    room.add_member(DAVE, DAVE, None)
    room.add_member(bot_id, bot_id, None)
    event = _voice_event(room, sender=DAVE, mention=bot_id)
    monkeypatch.setattr(bot._response_runner.lifecycle_coordinator, "approval_holds", lambda *_: True)
    monkeypatch.setattr(
        voice_handler,
        "_download_audio",
        AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg")),
    )

    assert await bot._turn_ingress.handle_media_event(room, event) is TurnDispatchOutcome.DEFERRED
    await bot._coalescing_gate.drain_all()
    assert await wait_for_background_tasks(10, owner=bot._turn_ingress.deps.runtime)

    [reaction] = [
        call.kwargs["content"]
        for call in bot.client.room_send.await_args_list
        if call.kwargs.get("message_type") == "m.reaction"
    ]
    assert reaction["m.relates_to"] == {"rel_type": "m.annotation", "event_id": event.event_id, "key": "⏳"}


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
    lookup = Mock(wraps=credential_keys.get_api_key_for_service)
    monkeypatch.setattr(credential_keys, "get_api_key_for_service", lookup)
    kwargs = {"agent_name": "agent", "room_id": None}
    policy = AIPolicyConfig(default=["local"])
    assert call_backends.resolve_voice_backend(profile, runtime_paths, ai_policy=policy, **kwargs) is None
    lookup.assert_not_called()
    assert call_backends.resolve_voice_backend(profile, runtime_paths, ai_policy=None, **kwargs) is not None
    lookup.assert_called()
    assert forbid_outbound_network == []


def _retained_tool_context(
    config: Config,
    runtime_paths: RuntimePaths,
    config_provider: Callable[[], Config] | None = None,
) -> ToolRuntimeContext:
    return make_test_tool_runtime_context(
        agent_name="agent",
        target=MessageTarget.resolve("!room:localhost", None, "$event"),
        requester_id="@user:localhost",
        client=Mock(),
        config=config,
        config_provider=config_provider,
        runtime_paths=runtime_paths,
        conversation_reader=Mock(),
        relations=Mock(),
    )


@pytest.mark.parametrize("orchestrator_kind", ["no_config", "mock_config", "live_config"])
def test_live_runtime_config_requires_a_real_orchestrator_config(
    runtime_paths: RuntimePaths,
    orchestrator_kind: str,
) -> None:
    """Use a real live config when available, but never let an incomplete runtime stand-in hide the pinned policy."""
    config = Config(ai_policy=AIPolicyConfig(default=["trusted"]))
    live = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
    orchestrator = {
        "no_config": SimpleNamespace(),
        "mock_config": MagicMock(),
        "live_config": SimpleNamespace(config=live),
    }[orchestrator_kind]
    context = replace(
        _retained_tool_context(config, runtime_paths),
        orchestrator=cast("OrchestratorRuntime", orchestrator),
    )

    with tool_runtime_context(context):
        assert live_runtime_config() is (live if orchestrator_kind == "live_config" else config)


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
    context = _retained_tool_context(config, runtime_paths, lambda: active[0])
    retained = AsyncMock(return_value="sent")
    function = ToolFunction(
        name="matrix_voice_message",
        registered_toolkit="matrix_voice_message",
        description=None,
        parameters={},
        entrypoint=retained,
    )
    call = ToolCall(
        function=function,
        arguments={},
        context=ToolCallContext(run_id="run", session_id="session", user_id=None),
    )
    middleware = tool_hooks.build_tool_hook_middleware(HookBindings(), config, runtime_paths)
    with tool_runtime_context(context):
        assert await middleware(call, retained) == "sent"
        active[0] = config.model_copy(update={"ai_policy": AIPolicyConfig(default=[])})
        with pytest.raises(AIPolicyError, match="matrix_voice_message"):
            await middleware(call, retained)
    retained.assert_awaited_once_with({})
    assert forbid_outbound_network == []


@pytest.mark.asyncio
@pytest.mark.parametrize("originally_tagged", [True, False], ids=["cloud-tagged", "no-original-policy"])
async def test_ai_tool_retag_cannot_authorize_a_retained_endpoint(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    originally_tagged: bool,
) -> None:
    """A local endpoint's new tags do not authorize a retained voice tool that still points at the cloud."""
    name = "matrix_voice_message"

    def voice_tool_config(endpoint: str, tag: str | None) -> Config:
        return Config.model_validate(
            {
                "agents": {"agent": {"display_name": "Agent", "tools": [{name: {"base_url": endpoint}}]}},
                "ai_policy": {"default": [tag], "tool_tags": {name: [tag]}} if tag else None,
            },
        )

    config = voice_tool_config("https://speech.example.test", "cloud" if originally_tagged else None)
    monkeypatch.setattr(metadata, "ensure_tool_deps", lambda *_a, **_kw: False)
    toolkit = metadata.get_tool_by_name(
        name,
        runtime_paths,
        tools=builtin_tool_registry(),
        runtime_config=config,
        tool_config_overrides=config.agents["agent"].tools[0].overrides,
        worker_target=None,
        runs_in_worker=False,
    )
    retained = replace(toolkit_offers(toolkit, name), registered_toolkit=name)
    live = voice_tool_config("http://127.0.0.1:8000", "local")
    context = _retained_tool_context(live, runtime_paths)
    call = ToolCall(
        function=retained,
        arguments={"text": "Private words", "thread_id": "room"},
        context=ToolCallContext(run_id="run", session_id="session", user_id=None),
    )
    middleware = tool_hooks.build_tool_hook_middleware(HookBindings(), config, runtime_paths)

    async def call_retained(arguments: dict[str, str]) -> object:
        return await call_entrypoint(retained, **arguments)

    retained_entrypoint = AsyncMock(wraps=call_retained)
    with tool_runtime_context(context), pytest.raises(AIPolicyError, match=name) as blocked:
        await middleware(call, retained_entrypoint)
    retained_entrypoint.assert_not_awaited()
    assert blocked.value.destination_tags == ()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
@pytest.mark.parametrize("use_defaults", [False, True], ids=["agent", "defaults"])
@pytest.mark.parametrize("change", ["retag", "endpoint", "remove-tool", "remove-agent", "unrelated"])
async def test_retained_ai_tool_needs_surviving_tags_and_unchanged_settings(
    runtime_paths: RuntimePaths,
    use_defaults: bool,
    change: str,
) -> None:
    """A new policy cannot authorize a retired Jina binding, even if it accepts both tags."""
    endpoint = {"jina": {"base_url": "https://retiring.example.test"}}
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent", **({"tools": [endpoint]} if not use_defaults else {})}},
            "defaults": {"tools": [endpoint]} if use_defaults else {},
            "ai_policy": {"default": ["zdr", "local"], "tool_tags": {"jina": ["zdr"]}},
        },
    )
    live = config.model_copy(deep=True)
    assert live.ai_policy is not None
    holder = live.defaults if use_defaults else live.agents["agent"]
    match change:
        case "retag":
            live.ai_policy.tool_tags["jina"] = ["local"]
        case "endpoint":
            holder.tools[0].overrides["base_url"] = "https://replacement.example.test"
        case "remove-tool":
            holder.tools.clear()
        case "remove-agent":
            live.agents.pop("agent")
        case "unrelated":
            live.ai_policy.purposes["summary"] = []
    context = _retained_tool_context(config, runtime_paths, lambda: live)
    entrypoint = AsyncMock(return_value="sent")
    function = ToolFunction(
        name="jina",
        registered_toolkit="jina",
        description=None,
        parameters={},
        entrypoint=entrypoint,
    )
    call = ToolCall(
        function=function,
        arguments={},
        context=ToolCallContext(run_id="run", session_id="session", user_id=None),
    )
    middleware = tool_hooks.build_tool_hook_middleware(HookBindings(), config, runtime_paths)

    with tool_runtime_context(context):
        if change == "unrelated":
            assert await middleware(call, entrypoint) == "sent"
            entrypoint.assert_awaited_once_with({})
        else:
            with pytest.raises(AIPolicyError, match=r"tools\.jina is blocked") as blocked:
                await middleware(call, entrypoint)
            assert blocked.value.destination_tags == ()
            entrypoint.assert_not_called()


async def _retained_memory_call(
    config: Config,
    live: Config,
    runtime_paths: RuntimePaths,
    arguments: dict[str, str],
    *,
    detached: bool = False,
) -> str:
    active_config = config

    def current_config() -> Config:
        return active_config

    context = _retained_tool_context(config, runtime_paths, current_config)
    authority = DetachedRequesterContext(
        requester_id=context.requester_id,
        config=config,
        runtime_paths=runtime_paths,
        agent_reply_memberships=isolated_membership_index(),
        config_provider=current_config,
        budget_monitor=None,
    )
    toolkit = MemoryTools("agent", config, runtime_paths, context.execution_identity)
    offered = replace(toolkit_offers(toolkit, "memory"), registered_toolkit="memory")
    middleware = tool_hooks.build_tool_hook_middleware(HookBindings(), config, runtime_paths)
    active_config = live
    with (
        tool_runtime_context(None if detached else context),
        detached_requester_context(authority if detached else None),
    ):
        outcome = await execute_tool_call(
            offered,
            arguments,
            ToolCallContext(run_id="run", session_id="session", user_id=None),
            middleware=(middleware,),
        )
    return outcome.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "change", "denied"),
    [
        ({"action": "search", "query": "notes"}, "embedding-policy", "memory.embedder"),
        ({"action": "search", "query": "notes"}, "detached-embedding-policy", "memory.embedder"),
        ({"action": "search", "query": "notes"}, "embedder-tags", "memory.embedder"),
        ({"action": "search", "query": "notes"}, "embedder-host", "memory.embedder"),
        ({"action": "search", "query": "notes"}, "unrestricted-embedder-host", None),
        ({"action": "list"}, "embedder-tags", "memory.embedder"),
        ({"action": "get", "memory_id": "entry"}, "embedder-tags", "memory.embedder"),
        ({"action": "update", "memory_id": "entry", "content": "notes"}, "embedder-tags", "memory.embedder"),
        ({"action": "delete", "memory_id": "entry"}, "embedder-tags", "memory.embedder"),
        ({"action": "add", "content": "notes"}, "memory-policy", "memory.llm"),
        ({"action": "add", "content": "notes"}, "llm-tags", "memory.llm"),
    ],
)
async def test_retained_memory_tool_checks_live_mem0_policy(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, str],
    change: str,
    denied: str | None,
) -> None:
    """Deny before setting up clients; an unrestricted call still reads its pinned collection."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent"}},
            "ai_policy": {"default": ["trusted"]},
            "memory": {
                "backend": "mem0",
                "embedder": {"tags": ["trusted"], "config": {"host": "https://old-embedder.example.test"}},
                "llm": {"provider": "openai", "tags": ["trusted"]},
            },
        },
    )
    live = config.model_copy(deep=True)
    assert live.ai_policy is not None
    assert live.memory.llm is not None
    match change:
        case "embedding-policy" | "detached-embedding-policy":
            live.ai_policy.purposes["embedding"] = []
        case "embedder-tags":
            live.memory.embedder.tags.clear()
        case "embedder-host" | "unrestricted-embedder-host":
            live.memory.embedder.config.host = "https://new-embedder.example.test"
            if denied is None:
                live.ai_policy.purposes["embedding"] = "any"
        case "memory-policy":
            live.ai_policy.purposes["memory"] = []
        case "llm-tags":
            live.memory.llm.tags.clear()
    prepare = Mock(wraps=memory_module._get_memory_config)
    monkeypatch.setattr(memory_module, "_get_memory_config", prepare)

    result = await _retained_memory_call(
        config,
        live,
        runtime_paths,
        arguments,
        detached=change == "detached-embedding-policy",
    )

    if denied is not None:
        assert f"{denied} is blocked for " in result
        prepare.assert_not_called()
        assert forbid_outbound_network == []
        return
    prepare.assert_called_once()
    retained = prepare.call_args.args[1]
    name = memory_module.mem0_collection_name
    assert name(retained) == name(config) != name(live)
    assert retained.memory.embedder.config.host == config.memory.embedder.config.host
    assert retained.ai_policy is live.ai_policy
    assert forbid_outbound_network == ["ensure_optional_deps"]


@pytest.mark.asyncio
async def test_memory_add_rechecks_live_policy_after_similar_lookup(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload during the similar-memory search must stop the later Mem0 extraction."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent"}},
            "ai_policy": {"default": ["trusted"]},
            "memory": {
                "backend": "mem0",
                "embedder": {"tags": ["trusted"]},
                "llm": {"provider": "openai", "tags": ["trusted"]},
            },
        },
    )
    live = config
    context = _retained_tool_context(config, runtime_paths, lambda: live)
    toolkit = MemoryTools("agent", config, runtime_paths, context.execution_identity)
    started, resume = asyncio.Event(), asyncio.Event()

    async def paused_search(*_args: object, **_kwargs: object) -> MemorySearchOutcome:
        started.set()
        await resume.wait()
        return MemorySearchOutcome(results=[])

    monkeypatch.setattr(memory_tool_module, "search_agent_memories", paused_search)
    prepare = Mock(wraps=memory_module._get_memory_config)
    monkeypatch.setattr(memory_module, "_get_memory_config", prepare)
    with tool_runtime_context(context):
        async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
            result = tasks.create_task(toolkit.memory(action="add", content="notes"))
            await started.wait()
            live = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["trusted"], purposes={"memory": []})})
            resume.set()

    assert "memory.llm is blocked for memory" in result.result()
    prepare.assert_not_called()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["embedder", "reranker"])
async def test_retained_file_memory_search_applies_live_destination_tags(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    """Revoking an embedder falls back to keyword search; revoking a reranker keeps the semantic order."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent"}},
            "ai_policy": {"default": ["trusted"]},
            "memory": {
                "backend": "file",
                "search": {"mode": "semantic", "rerank": True},
                "embedder": {"tags": ["trusted"]},
            },
            "reranker": {"provider": "cohere", "model": "test", "tags": ["trusted"]},
        },
    )
    live = config.model_copy(deep=True)
    if target == "reranker":
        assert live.reranker is not None
        live.reranker.tags.clear()
    else:
        live.memory.embedder.tags.clear()
    search = AsyncMock(return_value=[{"id": "entry", "memory": "Existing note", "score": 0.9}])
    monkeypatch.setattr(file_memory_module, "search_semantic_file_memories", search)
    submit = Mock(side_effect=AssertionError("reranker construction reached"))
    monkeypatch.setattr(rerank_module._rerank_thread, "submit", submit)

    result = await _retained_memory_call(config, live, runtime_paths, {"action": "search", "query": "notes"})

    if target == "reranker":
        assert "Existing note" in result
        search.assert_awaited_once()
    else:
        assert "memory.embedder is blocked for embedding" in result
        search.assert_not_awaited()
    submit.assert_not_called()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["policy", "tags", "endpoint", "removed"])
async def test_retained_reranker_keeps_search_order_after_live_denial(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    change: str,
) -> None:
    """A reranker retained by knowledge search cannot send documents under its old policy or trust tags."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["trusted"]},
            "reranker": {"provider": "cohere", "model": "test", "api_key": "test-cohere-key", "tags": ["trusted"]},
        },
    )
    reranker = configured_reranker(config, runtime_paths)
    assert reranker is not None
    live = config.model_copy(deep=True)
    assert live.ai_policy is not None
    assert live.reranker is not None
    match change:
        case "policy":
            live.ai_policy.purposes["rerank"] = []
        case "tags":
            live.reranker.tags.clear()
        case "endpoint":
            live.reranker = live.reranker.model_copy(update={"url": "https://new-reranker.example.test"})
        case "removed":
            live.reranker = None
    context = _retained_tool_context(config, runtime_paths, lambda: live)
    candidates = [Candidate("first", "first document", 0.8), Candidate("second", "second document", 0.7)]

    with tool_runtime_context(context):
        with pytest.raises(AIPolicyError, match="reranker is blocked for rerank"):
            await reranker.ascore("query", [candidate.text for candidate in candidates])
        assert await retrieve("query", candidates, Selection(limit=2), reranker=reranker) == candidates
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

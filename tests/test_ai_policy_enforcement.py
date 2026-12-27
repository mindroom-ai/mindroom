"""The policy denies destinations before outbound transports and optional SDK setup."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from structlog.testing import capture_logs

import mindroom.custom_tools.memory as memory_tool_module
import mindroom.knowledge.rerank as rerank_module
import mindroom.memory.config as memory_module
import mindroom.memory.file_backend as file_memory_module
from mindroom.ai import ai_response
from mindroom.ai_policy import AIPolicyError, _narrow_ai_policy_scope, agent_ai_policy_scope, team_ai_policy_scope
from mindroom.avatar_generation import _generate_missing_avatars
from mindroom.budgets.monitor import budget_model
from mindroom.call_transcripts.transcriber import SpeechTranscriber
from mindroom.cli.doctor import _check_memory_config, _check_providers
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.calls import CascadedCallProfile, LiveCallProfile, RealtimeCallProfile
from mindroom.config.main import Config
from mindroom.config.model_policy import ModelPolicyError
from mindroom.credentials import sync as credential_keys
from mindroom.custom_tools.memory import MemoryTools
from mindroom.embeddings.embedder_health import probe_embedder
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.factory import create_configured_embedder, embedder_client_signature
from mindroom.error_handling import describe_reply_error
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.summarizer import _load_compaction_model, load_summarizer, summarize_runs
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import HookBindings
from mindroom.judgment.evaluator import create_choice_evaluator, create_judgment_evaluator
from mindroom.judgment.state import (
    ChoiceQuestion,
    JudgmentMessage,
    JudgmentQuestion,
    JudgmentRequest,
    build_judgment_request,
)
from mindroom.knowledge.retrieval import Candidate, Selection, retrieve
from mindroom.knowledge.utils import configured_reranker
from mindroom.llm.errors import AuthenticationFailed, ModelSafeguardRefusal, ProviderError, ProviderUnavailable
from mindroom.llm.media import File
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ModelSelected, TurnCompleted
from mindroom.matrix_rtc import call_backends
from mindroom.memory.shared import MemorySearchOutcome
from mindroom.message_target import MessageTarget
from mindroom.providers import registry
from mindroom.providers.pipeline import fallback as fallback_stage
from mindroom.providers.pipeline import remote_media, retry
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
from mindroom.tool_system import metadata, tool_hooks
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.invocation import ToolCall, ToolCallContext, execute_tool_call
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import (
    DetachedRequesterContext,
    live_config_context,
    live_runtime_config,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolFunction
from mindroom.voice import handler as voice_handler
from tests.agent_tool_helpers import call_entrypoint, toolkit_offers
from tests.ai_policy_helpers import forbid_outbound_network as forbid_outbound_network  # noqa: PLC0414 - pytest fixture
from tests.authorization_helpers import isolated_membership_index, make_test_tool_runtime_context
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.fakes.summary_model import summary_model
from tests.history_helpers import _completed_run
from tests.identity_helpers import persist_entity_accounts
from tests.providers.bare_adapter import drain
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_inputs import request_envelope
from tests.support.turn_mocks import make_turn_context

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.models import ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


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
@pytest.mark.parametrize("scoped", [False, True], ids=["instance", "retained-zone"])
async def test_outage_skips_blocked_fallback_before_build(
    scoped: bool,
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
                    "host": "https://agent-scope.example.test" if scoped else None,
                    "tags": tags,
                    "fallbacks": ["blocked", "allowed"] if name == "default" else [],
                }
                for name, tags in [("default", ["local"]), ("blocked", []), ("allowed", ["local"])]
            },
            "ai_policy": None if scoped else {"default": ["local"]},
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
    with _narrow_ai_policy_scope(["local"], label="agents.helper") if scoped else nullcontext():
        provider = registry.build_model_provider(config, runtime_paths)
    request = ModelRequest(messages=(Message(role="user", content="test"),))
    events = await drain(provider, request)
    [done] = [event for event in events if isinstance(event, TurnCompleted)]
    assert done.message.content == "permitted fallback"
    assert done.message.meta.fallback_model == "allowed"
    assert built == ["default", "allowed"]
    assert len(failed.requests) == 1
    if scoped:
        with (
            _narrow_ai_policy_scope([], label="agents.restricted"),
            pytest.raises(AIPolicyError, match=r"models\.default"),
        ):
            await drain(provider, request)
        assert len(failed.requests) == 1
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_retained_provider_denies_revoked_primary_in_cooldown(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A primary in cooldown must still be allowed before an eligible fallback can run."""
    config = Config.model_validate(
        {
            "models": {
                "primary": {"provider": "openai", "id": "primary", "tags": ["zdr"], "fallbacks": ["backup"]},
                "backup": {"provider": "openai", "id": "backup", "tags": ["local"]},
            },
            "ai_policy": {"default": ["local", "zdr"]},
        },
    )
    primary = ScriptedModel([answer("Primary response")])
    backup = ScriptedModel([answer("Fallback response")])

    def build(model: ModelConfig, *_args: object, **_kwargs: object) -> ScriptedModel:
        return {"primary": primary, "backup": backup}[model.id]

    monkeypatch.setattr(registry, "_build_adapter", build)
    provider = registry.build_model_provider(config, runtime_paths, "primary")
    cooldown_key = registry._cooldown_key(config, "primary", runtime_paths=runtime_paths)
    monkeypatch.setitem(fallback_stage._COOLDOWN_UNTIL, cooldown_key, float("inf"))
    live = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["local"])})
    request = ModelRequest(messages=(Message(role="user", content="test"),))

    with (
        capture_logs() as logs,
        live_config_context(lambda: live),
        pytest.raises(AIPolicyError, match=r"models\.primary"),
    ):
        await drain(provider, request)

    assert primary.requests == backup.requests == []
    assert [log["destination"] for log in logs if log["event"] == "ai_policy_blocked"] == ["models.primary"]


@pytest.mark.asyncio
@pytest.mark.parametrize("during", ["download", "retry"])
async def test_coordinator_dispatch_rechecks_policy_after_pipeline_wait(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    during: str,
) -> None:
    """Download preparation and retry backoff cannot carry a revoked team grant into an adapter dispatch."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "coordinator", "tags": ["local"]}},
            "agents": {name: {"display_name": name, "allow_ai_tags": ["local"]} for name in ("writer", "checker")},
        },
    )
    live = config
    revoked = config.model_copy(deep=True)
    revoked.agents["checker"].allow_ai_tags = []

    async def download(*_args: object) -> tuple[bytes, str]:
        nonlocal live
        await asyncio.sleep(0)
        live = revoked
        return b"file contents", "text/plain"

    async def outage() -> None:
        nonlocal live
        live = revoked
        msg = "Transient outage"
        raise ProviderUnavailable(msg, provider="openai")

    if during == "download":
        monkeypatch.setattr(remote_media, "_download", download)
        message = Message(role="user", content="Read this", files=[File(url="https://media.example.test/notes")])
        adapter = ScriptedModel([answer("Read it")])
    else:
        monkeypatch.setattr(retry, "_retry_delay_seconds", lambda _attempt: 0.0)
        message = Message(role="user", content="Try this")
        adapter = ScriptedModel([[Await(outage)], answer("Recovered")])
    monkeypatch.setattr(registry, "_build_adapter", Mock(return_value=adapter))

    with team_ai_policy_scope(config, ("writer", "checker")):
        provider = registry.build_model_provider(config, runtime_paths)
    with live_config_context(lambda: live), pytest.raises(AIPolicyError, match=r"models\.default"):
        await drain(provider, ModelRequest(messages=(message,)))

    assert live is revoked
    assert len(adapter.requests) == (0 if during == "download" else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("during_build", [False, True], ids=["primary-outage", "before-fallback-dispatch"])
async def test_outage_skips_fallback_revoked_during_request(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    *,
    during_build: bool,
) -> None:
    """Failover still reaches the next authorized route when the first fallback loses its grant."""
    config = Config.model_validate(
        {
            "models": {
                name: {
                    "provider": "openai",
                    "id": name,
                    "tags": ["local"],
                    "fallbacks": ["first", "second"] if name == "primary" else [],
                }
                for name in ("primary", "first", "second")
            },
            "ai_policy": {"default": ["local"]},
        },
    )
    live = config
    revoked = config.model_copy(deep=True)
    revoked.models["first"].tags = []

    async def outage() -> None:
        nonlocal live
        if not during_build:
            live = revoked
        msg = "Primary outage"
        raise AuthenticationFailed(msg, provider="openai")

    adapters = {
        "primary": ScriptedModel([[Await(outage)]]),
        "first": ScriptedModel([]),
        "second": ScriptedModel([answer("Authorized fallback")]),
    }
    built: list[str] = []

    def build(model: ModelConfig, *_args: object, **_kwargs: object) -> ScriptedModel:
        nonlocal live
        built.append(model.id)
        if during_build and model.id == "first":
            live = revoked
        return adapters[model.id]

    monkeypatch.setattr(registry, "_build_adapter", build)
    provider = registry.build_model_provider(config, runtime_paths, "primary")
    with live_config_context(lambda: live):
        request = ModelRequest(messages=(Message(role="user", content="test"),))
        events = await drain(provider, request)
    [completed] = [event for event in events if isinstance(event, TurnCompleted)]
    assert completed.message.meta.fallback_model == "second"
    assert [event.model_name for event in events if isinstance(event, ModelSelected)] == ["primary", "second"]
    assert built == (["primary", "first", "second"] if during_build else ["primary", "second"])
    assert len(adapters["second"].requests) == 1
    assert adapters["first"].requests == []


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
@pytest.mark.parametrize("blocked", ["primary", "backup"])
@pytest.mark.parametrize("fence", ["ai_tags", "model_aliases"])
async def test_load_summarizer_uses_reloaded_principal_caps(
    runtime_paths: RuntimePaths,
    blocked: str,
    fence: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shared factory refuses a cloud primary or skips a cloud fallback under the new cap."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent", "model": "primary"}},
            "models": {
                name: {
                    "provider": "openai",
                    "id": f"test-{name}",
                    "context_window": 48_000,
                    "tags": ["cloud" if name == blocked else "local"],
                }
                for name in ("primary", "backup")
            },
        },
    )
    config.models["primary"].fallbacks = ["backup"]
    live = config.model_copy(deep=True)
    if fence == "ai_tags":
        live.agents["agent"].allow_ai_tags = ["local"]
    else:
        live.agents["agent"].allowed_models = ["backup" if blocked == "primary" else "primary"]
    inputs = resolve_history_preparation_inputs(
        config=live,
        history_settings=live.resolve_scope("agent").history_settings,
        active_model_name="primary",
    )
    refusal = ModelSafeguardRefusal(provider="OpenAI")
    primary = summary_model(refusal, model_id="test-primary", provider="OpenAI")
    build = Mock(return_value=primary)
    monkeypatch.setattr(registry, "_build_adapter", build)
    error_type = AIPolicyError if fence == "ai_tags" else ModelPolicyError
    with (
        agent_ai_policy_scope(config, "agent"),
        pytest.raises(error_type, match="primary") if blocked == "primary" else nullcontext(),
    ):
        summarizer = load_summarizer(
            inputs.execution_plan,
            inputs.history_settings,
            config=live,
            runtime_paths=runtime_paths,
            session_id="session",
            scope=HistoryScope(kind="agent", scope_id="agent"),
            on_usage=None,
        )
        if blocked == "backup":
            assert summarizer.model.name == "primary"
            [backup] = summarizer.fallbacks
            assert backup.name == "backup"
            assert backup.eligible is not None
            assert backup.eligible() is False
            with pytest.raises(ModelSafeguardRefusal) as raised:
                await summarize_runs(summarizer, None, [_completed_run("old", agent_id="agent")])
            assert raised.value is refusal
    assert build.call_count == len(primary.requests) == int(blocked == "backup")


@pytest.mark.asyncio
async def test_summary_skips_bound_active_fallback_when_policy_scope_narrows(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider built under a wider cap is not a grant to reuse it for compaction."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent", "model": "active"}},
            "defaults": {"compaction": {"model": "summary"}},
            "models": {
                "active": {"provider": "openai", "id": "test-active", "context_window": 48_000, "tags": ["cloud"]},
                "summary": {"provider": "openai", "id": "test-summary", "context_window": 48_000, "tags": ["local"]},
            },
        },
    )
    refusal = ModelSafeguardRefusal(provider="OpenAI")
    primary = summary_model(refusal, model_id="test-summary", provider="OpenAI")
    backup = summary_model("Blocked fallback", model_id="test-active", provider="OpenAI")
    adapters = {provider.identity.id: provider for provider in (primary, backup)}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kwargs: adapters[model.id])
    active = registry.build_model_provider(config, runtime_paths, "active")
    inputs = resolve_history_preparation_inputs(
        config=config,
        history_settings=config.resolve_scope("agent").history_settings,
        active_model_name="active",
    )
    with _narrow_ai_policy_scope(["local"], label="delegated scope"):
        summarizer = load_summarizer(
            inputs.execution_plan,
            inputs.history_settings,
            config=config,
            runtime_paths=runtime_paths,
            session_id="session",
            scope=HistoryScope(kind="agent", scope_id="agent"),
            on_usage=None,
            active_model=active,
        )
    assert summarizer.model.name == "summary"
    [fallback] = summarizer.fallbacks
    assert fallback.name == "active"
    assert fallback.model is active
    assert fallback.eligible is not None
    assert fallback.eligible() is False
    with pytest.raises(ModelSafeguardRefusal) as raised:
        await summarize_runs(summarizer, None, [_completed_run("old", agent_id="agent")])
    assert raised.value is refusal
    assert len(primary.requests) == 1
    assert not backup.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["allow-existing-tag", "replace-destination", "add-unpinned-tag", "narrow-agent-cap"],
)
async def test_lazy_compaction_fallback_build_uses_live_policy(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A new grant still requires a pinned tag, an unchanged route, and permission from the live agent cap."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["local"]},
            "agents": {"agent": {"display_name": "Agent", "model": "primary", "allow_ai_tags": ["local", "cloud"]}},
            "models": {
                name: {"provider": "openai", "id": name, "context_window": 48_000} for name in ("primary", "backup")
            },
        },
    )
    config.models["primary"].fallbacks = ["backup"]
    config.models["primary"].tags = ["local"]
    config.models["backup"].tags = [] if change == "add-unpinned-tag" else ["cloud"]
    reloaded = config.model_copy(deep=True)
    reloaded.ai_policy = AIPolicyConfig(default=["local", "cloud"])
    reloaded.models["backup"].tags = ["cloud"]
    if change == "replace-destination":
        reloaded.models["backup"].id = "replacement"
    if change == "narrow-agent-cap":
        reloaded.agents["agent"].allow_ai_tags = ["local"]
    live = config
    refusal = ModelSafeguardRefusal(provider="OpenAI")
    built: list[str] = []

    async def refuse_after_reload() -> None:
        nonlocal live
        assert built == ["primary"]
        live = reloaded
        raise refusal

    primary = summary_model([Await(refuse_after_reload)], model_id="primary", provider="OpenAI")
    backup = summary_model("Backup summary", model_id="backup", provider="OpenAI")
    adapters = {provider.identity.id: provider for provider in (primary, backup)}

    def build(model: ModelConfig, *_args: object, **_kwargs: object) -> ScriptedModel:
        built.append(model.id)
        return adapters[model.id]

    monkeypatch.setattr(registry, "_build_adapter", build)
    settings = config.resolve_scope("agent").history_settings
    plan = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name="primary")
    with agent_ai_policy_scope(config, "agent"), live_config_context(lambda: live):
        summarizer = load_summarizer(
            plan.execution_plan,
            settings,
            config=config,
            runtime_paths=runtime_paths,
            session_id="session",
            scope=HistoryScope(kind="agent", scope_id="agent"),
            on_usage=None,
        )
        [route] = summarizer.fallbacks
        assert route.model is None
        assert route.loader is not None
        assert route.eligible is not None
        assert not route.eligible()
        runs = [_completed_run("old", agent_id="agent")]
        if change == "allow-existing-tag":
            assert await summarize_runs(summarizer, None, runs) == ("Backup summary", "backup")
            assert route.eligible()
            assert built == ["primary", "backup"]
            assert len(backup.requests) == 1
        else:
            with pytest.raises(ModelSafeguardRefusal) as raised:
                await summarize_runs(summarizer, None, runs)
            assert raised.value is refusal
            assert not route.eligible()
            with pytest.raises(AIPolicyError, match=r"models\.backup"):
                route.load()
            assert built == ["primary"]
            assert not backup.requests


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
    with _narrow_ai_policy_scope([], label="agents.helper"):
        assert embedder_client_signature(config, runtime_paths) == signature
        with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
            create_configured_embedder(config, runtime_paths)
        with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
            await memory_module.create_memory_instance(tmp_path, config, runtime_paths)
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
@pytest.mark.parametrize("denial", ["instance", "creation-zone", "execution-zone"])
@pytest.mark.asyncio
async def test_judgment_abstains_before_network(
    backend: str,
    denial: str,
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
) -> None:
    """Probability and LLM judgment denials both abstain instead of dispatching."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test", "tags": ["local"]}},
            "ai_policy": {"default": ["local"], "purposes": {"judgment": []}} if denial == "instance" else None,
            "judgments": {
                "judge": {"provider": backend, **({"model": "default"} if backend == "llm" else {"tags": ["local"]})},
            },
        },
    )
    settings = config.judgments["judge"]
    with _narrow_ai_policy_scope([], label="agents.restricted") if denial == "creation-zone" else nullcontext():
        evaluate = create_judgment_evaluator(
            settings,
            config,
            runtime_paths,
            threshold=0.5,
            owner="test",
            question_id="q",
        )
    assert evaluate is not None
    with _narrow_ai_policy_scope([], label="agents.restricted") if denial == "execution-zone" else nullcontext():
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
@pytest.mark.parametrize("scope_at_creation", [True, False], ids=["bound", "ambient"])
async def test_choice_judgment_uses_reloaded_principal_caps(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    *,
    scope_at_creation: bool,
) -> None:
    """Refresh both a captured principal and one supplied only when the evaluator runs."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent"}},
            "judgments": {"judge": {"provider": "typesafe", "tags": ["cloud"]}},
        },
    )
    live = config.model_copy(deep=True)
    live.agents["agent"].allow_ai_tags = ["local"]
    request = build_judgment_request(
        ChoiceQuestion(id="q", instructions="Pick a subject.", options=(("math", "Math"), ("art", "Art"))),
        (JudgmentMessage("user", "Add two and three."),),
        instructions="",
    )
    # A denial at creation must report policy_blocked even when no credential is available.
    paths = replace(runtime_paths, process_env={}) if scope_at_creation else runtime_paths
    with agent_ai_policy_scope(config, "agent") if scope_at_creation else nullcontext():
        evaluate = create_choice_evaluator(
            live.judgments["judge"],
            live,
            paths,
            owner="test",
            question_id="q",
            threshold=0.5,
        )
    assert evaluate is not None
    with nullcontext() if scope_at_creation else agent_ai_policy_scope(config, "agent"):
        result = await evaluate(request)
    assert result.failure == "policy_blocked"
    assert forbid_outbound_network == []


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
    transcriber = SpeechTranscriber(runtime_paths)
    assert await transcriber.transcribe(b"audio", config=config, call_id="call", user_id="user", seconds=1) is None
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


def test_live_runtime_config_uses_only_live_sources(runtime_paths: RuntimePaths) -> None:
    """A bound snapshot is not live, even with an outer request provider."""
    snapshot, current = Config(), Config()
    context = _retained_tool_context(snapshot, runtime_paths)
    orchestrator = Mock(config=current)
    detached = DetachedRequesterContext(
        requester_id=context.requester_id,
        config=snapshot,
        runtime_paths=runtime_paths,
        agent_reply_memberships=isolated_membership_index(),
        config_provider=lambda: current,
        budget_monitor=None,
    )
    assert live_runtime_config() is None
    with live_config_context(lambda: snapshot):
        assert live_runtime_config() is snapshot
        with detached_requester_context(detached):
            assert live_runtime_config() is current
            with tool_runtime_context(context):
                assert live_runtime_config() is None
    with tool_runtime_context(replace(context, orchestrator=orchestrator)):
        assert live_runtime_config() is current
    with tool_runtime_context(replace(context, orchestrator=orchestrator, config_provider=lambda: snapshot)):
        assert live_runtime_config() is snapshot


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
@pytest.mark.parametrize("scoped", [False, True], ids=["instance", "agent-zone"])
async def test_memory_add_rechecks_live_policy_after_similar_lookup(
    scoped: bool,
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload during the similar-memory search must stop the later Mem0 extraction."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Agent", "allow_ai_tags": ["trusted"] if scoped else None}},
            "ai_policy": None if scoped else {"default": ["trusted"]},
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
            live = config.model_copy(deep=True)
            if scoped:
                assert live.memory.llm is not None
                live.memory.llm.tags.clear()
            else:
                live.ai_policy = AIPolicyConfig(default=["trusted"], purposes={"memory": []})
            resume.set()

    assert "memory.llm is blocked for memory" in result.result()
    prepare.assert_not_called()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_delegated_memory_add_rechecks_caller_zone_after_similar_lookup(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller's live zone still applies after lookup even if the delegated agent is unrestricted."""
    config = Config.model_validate(
        {
            "agents": {
                "caller": {"display_name": "Caller", "allow_ai_tags": ["cloud", "local"]},
                "agent": {"display_name": "Agent"},
            },
            "memory": {
                "backend": "mem0",
                "embedder": {"tags": ["cloud", "local"]},
                "llm": {"provider": "openai", "tags": ["cloud"]},
            },
        },
    )
    live = config
    context = _retained_tool_context(config, runtime_paths, lambda: live)
    toolkit = MemoryTools("agent", config, runtime_paths, context.execution_identity)

    async def reload_during_lookup(*_args: object, **_kwargs: object) -> MemorySearchOutcome:
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents["caller"].allow_ai_tags = ["local"]
        return MemorySearchOutcome(results=[])

    monkeypatch.setattr(memory_tool_module, "search_agent_memories", reload_during_lookup)
    with tool_runtime_context(context), agent_ai_policy_scope(config, "caller"):
        result = await toolkit.memory(action="add", content="notes")

    assert "memory.llm is blocked for memory in agents.caller" in result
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
@pytest.mark.parametrize("change", ["policy", "source-policy", "tags", "endpoint", "removed", "scoped-tags"])
async def test_retained_reranker_keeps_search_order_on_policy_denial(
    runtime_paths: RuntimePaths,
    forbid_outbound_network: list[str],
    change: str,
) -> None:
    """A reranker retained by knowledge search cannot send documents under its old policy or trust tags."""
    config = Config.model_validate(
        {
            "ai_policy": None if change == "scoped-tags" else {"default": ["trusted"]},
            "reranker": {"provider": "cohere", "model": "test", "api_key": "test-cohere-key", "tags": ["trusted"]},
        },
    )
    live = config.model_copy(deep=True)
    assert live.reranker is not None
    match change:
        case "policy" | "source-policy":
            assert live.ai_policy is not None
            live.ai_policy.purposes["rerank"] = []
        case "tags" | "scoped-tags":
            live.reranker.tags.clear()
        case "endpoint":
            live.reranker = live.reranker.model_copy(update={"url": "https://new-reranker.example.test"})
        case "removed":
            live.reranker = None
    # A detached tool snapshot cannot override the reranker's own source config.
    source_policy = change == "source-policy"
    context = _retained_tool_context(config, runtime_paths, None if source_policy else lambda: live)
    reranker = configured_reranker(live if source_policy else config, runtime_paths)
    assert reranker is not None
    candidates = [Candidate("first", "first document", 0.8), Candidate("second", "second document", 0.7)]

    scope = _narrow_ai_policy_scope(["trusted"], label="agents.helper") if change == "scoped-tags" else nullcontext()
    with tool_runtime_context(context), scope:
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


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_fence", [False, True], ids=["fallback-already-outside-fence", "retained-provider"])
async def test_fallback_does_not_send_history_outside_entity_fence(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    reload_fence: bool,
) -> None:
    """An outage must not send any requests to a fallback fenced off before or after provider construction."""
    config = Config.model_validate(
        {
            "agents": {"agent": {"display_name": "Local", "model": "local", "allowed_models": ["local", "cloud"]}},
            "models": {
                "local": {"provider": "openai", "id": "local", "fallbacks": ["cloud"]},
                "cloud": {"provider": "openai", "id": "cloud"},
            },
        },
    )
    live = config.model_copy(deep=True)
    live.agents["agent"].allowed_models = ["local"]

    async def outage() -> None:
        msg = "Primary outage"
        raise AuthenticationFailed(msg, provider="openai")

    models = {"local": ScriptedModel([[Await(outage)]]), "cloud": ScriptedModel([answer("Wrong destination")])}
    monkeypatch.setattr(registry, "_build_adapter", lambda model, *_args, **_kw: models[model.id])
    with agent_ai_policy_scope(config if reload_fence else live, "agent"):
        provider = registry.build_model_provider(config if reload_fence else live, runtime_paths, "local")
    request = ModelRequest(messages=(Message(role="user", content="private history"),))
    with live_config_context(lambda: live), pytest.raises(AuthenticationFailed):
        await drain(provider, request)
    assert len(models["local"].requests) == 1
    assert models["cloud"].requests == []

    # The same retained provider also refuses a tightened primary, before reaching its adapter.
    live.agents["agent"].allowed_models = ["cloud"]
    with live_config_context(lambda: live), pytest.raises(ModelPolicyError, match="local"):
        await drain(provider, request)
    assert len(models["local"].requests) == 1
    assert models["cloud"].requests == []

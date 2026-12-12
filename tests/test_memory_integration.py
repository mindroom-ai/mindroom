"""Integration tests for memory-enhanced AI responses."""

from __future__ import annotations

from collections.abc import Generator  # noqa: TC003
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest

from mindroom.ai import _memory_conversation, _prepare_agent_and_prompt, ai_response
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.delegation.personas import _inline_persona
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.types import HistoryScope, ScopeSummary
from mindroom.hooks.enrichment import render_transient_context
from mindroom.llm.prompt_cache import PromptCachePolicy
from mindroom.memory.contracts import MemoryAccessDeniedError
from mindroom.memory.entrypoint_snapshots import ConversationRef, entrypoint_snapshot_path
from mindroom.memory.functions import MemoryPromptParts, search_agent_memories
from mindroom.providers.identity import model_identity
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import persist_entity_accounts
from tests.memory_plugin_support import memory_provider, memory_turn
from tests.support.turn_mocks import install_model_providers, make_turn_context

if TYPE_CHECKING:
    from pathlib import Path


class TestMemoryIntegration:
    """Test memory integration with AI responses."""

    @staticmethod
    def _config() -> Config:
        return Config(
            agents={"general": AgentConfig(display_name="General")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
        )

    @pytest.fixture
    def model(self, monkeypatch: pytest.MonkeyPatch) -> ScriptedModel:
        """Answer the agent's one request with the scripted provider."""
        model = ScriptedModel([answer("Test response")])
        install_model_providers(monkeypatch, {"default": model})
        return model

    @pytest.fixture
    def mock_memory_functions(self) -> Generator[AsyncMock]:
        """Mock memory prompt splitting."""
        with patch("mindroom.ai.build_memory_prompt_parts", new_callable=AsyncMock) as mock_build:
            # Set up async side effects
            async def build_side_effect(
                prompt: str,
                *_args: object,
                **_kwargs: dict[str, object],
            ) -> MemoryPromptParts:
                return MemoryPromptParts(transient_turn_context=f"[Enhanced memory] {prompt}")

            mock_build.side_effect = build_side_effect
            yield mock_build

    @pytest.fixture
    def config(self) -> Config:
        """Build the minimal config needed for memory integration tests."""
        return self._config()

    @staticmethod
    def _runtime_paths(tmp_path: Path) -> RuntimePaths:
        return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path)

    @pytest.mark.asyncio
    async def test_ai_response_with_memory(
        self,
        model: ScriptedModel,
        mock_memory_functions: AsyncMock,
        tmp_path: Path,
        config: Config,
    ) -> None:
        """Test that AI response uses memory enhancement and names the turn's conversation for file memory."""
        mock_build = mock_memory_functions
        config.memory.backend = "file"
        runtime_paths = self._runtime_paths(tmp_path)
        persist_entity_accounts(config, runtime_paths)

        response = await ai_response(
            replace(
                make_turn_context("general", session_id="test_session", room_id="!test:room"),
                prompt="What is 2+2?",
            ),
            runtime_paths,
            config,
        )

        # Verify response
        assert response.text == "Test response"

        # Verify memory enhancement was applied
        database = create_session_storage("general", config, runtime_paths, execution_identity=None).path
        mock_build.assert_called_once_with(
            "What is 2+2?",
            "general",
            config,
            runtime_paths,
            execution_identity=None,
            conversation=ANY,
        )
        conversation = mock_build.call_args.kwargs["conversation"]
        assert isinstance(conversation, ConversationRef)
        assert conversation.snapshot == entrypoint_snapshot_path(database, "test_session")
        assert conversation.route_key

        # The recalled memory follows the prompt as turn context, which the run stores there.
        [request] = model.requests
        _stable, _turn, prompt, transient = request.messages
        assert prompt.role == "user"
        assert prompt.content == "What is 2+2?"
        assert prompt.is_turn_context is False
        assert transient.role == "user"
        assert transient.content == render_transient_context(("[Enhanced memory] What is 2+2?",))
        assert transient.is_turn_context is True

        # Note: Memory storage now happens at the bot level, not in ai_response

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend", ["mem0", "file"])
    async def test_turn_replies_when_embedding_policy_blocks_memory_recall(
        self,
        backend: Literal["mem0", "file"],
        model: ScriptedModel,
        tmp_path: Path,
        config: Config,
    ) -> None:
        """A policy denial reaches the turn as context, not as a failed reply."""
        config.memory.backend = backend
        config.memory.search.mode = "semantic"
        config.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
        runtime_paths = self._runtime_paths(tmp_path)
        persist_entity_accounts(config, runtime_paths)
        query = "Atlas ships Friday"
        if backend == "file":
            daily = agent_workspace_root_path(tmp_path, "general") / "memory" / "daily.md"
            daily.parent.mkdir(parents=True)
            daily.write_text(f"{query}\n", encoding="utf-8")

        outcome = await search_agent_memories(query, "general", config, runtime_paths)
        assert outcome.degraded_reason == "memory.embedder is blocked for embedding (accepted tags: none)."
        assert [hit["memory"] for hit in outcome.results] == ([query] if backend == "file" else [])

        response = await ai_response(
            replace(make_turn_context("general", session_id="session"), prompt=query),
            runtime_paths,
            config,
        )

        assert response.text == "Test response"
        [request] = model.requests
        [notice] = [message.content for message in request.messages if message.is_turn_context]
        assert isinstance(notice, str)
        assert f"Semantic memory search is unavailable this turn ({outcome.degraded_reason})" in notice
        if backend == "file":
            assert query in notice

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("model")
    async def test_ai_response_without_room_id(
        self,
        mock_memory_functions: AsyncMock,
        tmp_path: Path,
        config: Config,
    ) -> None:
        """Test AI response without room context."""
        mock_build = mock_memory_functions
        runtime_paths = self._runtime_paths(tmp_path)

        await ai_response(
            replace(make_turn_context("general", session_id="test_session", room_id=None), prompt="Hello"),
            runtime_paths,
            config,
        )

        # Verify memory enhancement remains agent-scoped; mem0 inlines no MEMORY.md to keep.
        mock_build.assert_called_once_with(
            "Hello",
            "general",
            config,
            runtime_paths,
            execution_identity=None,
            conversation=None,
        )

        # Note: Memory storage now happens at the bot level, not in ai_response

    @pytest.mark.asyncio
    async def test_ai_response_error_handling(self, tmp_path: Path, config: Config) -> None:
        """Test error handling in AI response."""
        # Mock memory to prevent real memory instance creation during error handling
        mock_memory = AsyncMock()
        mock_memory.search.return_value = {"results": []}

        with (
            patch("mindroom.ai.create_agent", side_effect=Exception("Model error")),
            patch("mindroom.memory._backend.create_memory_instance", return_value=mock_memory),
        ):
            response = await ai_response(
                replace(make_turn_context("general", session_id="session"), prompt="Test"),
                self._runtime_paths(tmp_path),
                config,
            )

            # Should return user-friendly error message and structured error metadata
            assert response.text == "⚠️ Model error"
            assert response.failed is not None
            assert response.failed.error_info == {
                "kind": "runtime_error",
                "title": "Reply failed",
                "summary": "Model error",
                "retryable": False,
                "fallback": "⚠️ Model error",
            }

    @pytest.mark.asyncio
    async def test_memory_persistence_across_calls(
        self,
        tmp_path: Path,
        config: Config,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test that memory persists across multiple AI calls."""
        # This is more of a documentation test showing expected behavior
        mock_memory = AsyncMock()

        # First call - no memories
        mock_memory.search.return_value = {"results": []}

        install_model_providers(monkeypatch, {"default": ScriptedModel([answer("First response"), answer("A is 1.")])})
        with patch("mindroom.memory._backend.create_memory_instance", return_value=mock_memory):
            # First interaction
            await ai_response(
                replace(make_turn_context("general", session_id="session1"), prompt="Remember this: A=1"),
                self._runtime_paths(tmp_path),
                config,
            )

            # Note: Memory storage now happens at the bot level, not in ai_response
            # This test just demonstrates the memory integration with prompt enhancement

            # Reset for second call
            mock_memory.reset_mock()

            # Second call - should find previous memory (only user prompt stored)
            mock_memory.search.return_value = {"results": [{"memory": "Remember this: A=1", "id": "1"}]}

            await ai_response(
                replace(make_turn_context("general", session_id="session2"), prompt="What is A?"),
                self._runtime_paths(tmp_path),
                config,
            )

            # Memory search should have been called
            mock_memory.search.assert_called_with(
                "What is A?",
                filters={"user_id": "agent_general"},
                top_k=3,
                threshold=pytest.approx(1 / 2.8),
            )


@pytest.mark.parametrize(
    "history_limit",
    [{"num_history_runs": 5}, {"max_tool_calls_from_history": 3}, {"compaction": {"enabled": False}}],
)
def test_memory_conversation_skips_turns_without_a_cached_system_prompt_to_keep(
    history_limit: dict[str, object],
    tmp_path: Path,
) -> None:
    """Only a file-memory conversation whose system prompt can stay cached keeps a MEMORY.md copy.

    A persona recalls no memory, a minimal agent reads it on demand, and a replay limit shifts the history; without
    compaction, fitting a long conversation into the context window drops its oldest runs, which acts as one.
    """
    session = ConversationSession(
        session_id="thread",
        kind="agent",
        owner_id="general",
        summary=ScopeSummary(text=" Earlier work. ", updated_at=datetime.now(UTC)),
    )
    database = tmp_path / "general" / "sessions" / "general.db"
    scope_context = ScopeSessionContext(
        scope=HistoryScope("agent", "general"),
        storage=MagicMock(path=database),
        session=session,
        session_id="thread",
        storage_factory=lambda: MagicMock(),
    )
    ctx = make_turn_context("general", session_id="thread")
    mem0 = TestMemoryIntegration._config()
    config = Config(
        agents={"general": AgentConfig(display_name="General")},
        models={"default": ModelConfig(provider="openai", id="test-model")},
        memory={"backend": "file"},
    )
    limited = Config(
        agents={"general": AgentConfig(display_name="General", **history_limit)},
        models={"default": ModelConfig(provider="openai", id="test-model")},
        memory={"backend": "file"},
    )

    provider = ScriptedModel([])
    paths = TestMemoryIntegration._runtime_paths(tmp_path)
    snapshot = _memory_conversation(ctx, config, paths, scope_context, provider=provider)
    assert snapshot is not None
    assert snapshot.compaction == ("Earlier work.", None)
    assert snapshot.snapshot == entrypoint_snapshot_path(database, "thread")
    assert snapshot.cache_policy == provider.capabilities.prompt_cache
    routed = replace(provider, model_params={"prompt_cache_key": "new routing key"})
    switched = _memory_conversation(ctx, config, paths, scope_context, provider=routed)
    assert switched is not None
    assert snapshot.route_key == provider.cache_route_key
    assert switched.route_key == routed.cache_route_key
    assert switched.route_key != snapshot.route_key
    disabled = replace(
        provider,
        identity=model_identity(config.models["default"]),
        capabilities=replace(provider.capabilities, prompt_cache=None),
    )
    assert _memory_conversation(ctx, config, paths, scope_context, provider=disabled) is None
    # Claude Code cannot fork a prompt cache, but its live process can reuse a stable system prompt.
    cli = replace(disabled, identity=model_identity(ModelConfig(provider="claude_code", id="claude-sonnet-5-5")))
    cli_snapshot = _memory_conversation(ctx, config, paths, scope_context, provider=cli)
    assert cli_snapshot is not None
    assert cli_snapshot.cache_policy == PromptCachePolicy(warm_ttl_seconds=240.0, cold_ttl_seconds=1800.0)
    assert _memory_conversation(ctx, mem0, paths, scope_context, provider=provider) is None
    assert (
        _memory_conversation(replace(ctx, agent_mode="minimal"), config, paths, scope_context, provider=provider)
        is None
    )
    assert _memory_conversation(ctx, limited, paths, scope_context, provider=provider) is None
    scheduled = replace(ctx, scheduled_history_budget=ScheduledHistoryBudget(limit=0, source_event_id="$schedule"))
    assert _memory_conversation(scheduled, config, paths, scope_context, provider=provider) is None
    persona = replace(ctx, persona=_inline_persona("You are a reviewer.", None, None, None))
    assert _memory_conversation(persona, config, paths, scope_context, provider=provider) is None
    # Compaction nobody configured never runs on its own, so a long conversation drops its oldest runs instead.
    unauthored = Config(
        agents={"general": AgentConfig(display_name="General")},
        defaults=DefaultsConfig(compaction=None),
        models={"default": ModelConfig(provider="openai", id="test-model")},
        memory={"backend": "file"},
    )
    assert _memory_conversation(ctx, unauthored, paths, scope_context, provider=provider) is None


@pytest.mark.asyncio
async def test_denied_recall_never_calls_model_or_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused plugin recall aborts preparation, not just the memory branch."""
    model = ScriptedModel([answer("unexpected")])
    install_model_providers(monkeypatch, {"default": model})
    async with memory_turn(tmp_path) as turn:
        memory_provider(turn.plugins).failure = MemoryAccessDeniedError()
        with (
            patch("mindroom.memory._backend.create_memory_instance") as fallback,
            pytest.raises(MemoryAccessDeniedError),
        ):
            await _prepare_agent_and_prompt(
                replace(make_turn_context("general"), prompt="hello"),
                config=turn.config,
                runtime_paths=turn.runtime_paths,
                scope_context=None,
                current_event_id=None,
            )
        fallback.assert_not_called()
        assert not model.requests

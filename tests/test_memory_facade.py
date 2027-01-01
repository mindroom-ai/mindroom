"""Tests for the public memory facade."""
# ruff: noqa: D101, D102, D103

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx
import pytest
from openai import AuthenticationError

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.embeddings.errors import EmbedderRequestError, openai_embedder_error
from mindroom.embeddings.health_state import capture_embedder_health_recorder, get_embedder_failure
from mindroom.memory import functions as memory
from mindroom.memory.contracts import MemoryCapabilities
from mindroom.memory.functions import MemoryPromptParts
from mindroom.memory.functions import add_agent_memory as public_add_agent_memory
from mindroom.memory.functions import build_memory_prompt_parts as public_build_memory_prompt_parts
from mindroom.memory.functions import delete_agent_memory as public_delete_agent_memory
from mindroom.memory.functions import get_agent_memory as public_get_agent_memory
from mindroom.memory.functions import list_all_agent_memories as public_list_all_agent_memories
from mindroom.memory.functions import search_agent_memories as public_search_agent_memories
from mindroom.memory.functions import store_conversation_memory as public_store_conversation_memory
from mindroom.memory.functions import update_agent_memory as public_update_agent_memory
from mindroom.memory.prompting import format_memories_as_context
from mindroom.prompts import MEMORY_CONTEXT_PROMPT_TEMPLATE
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_scope_root_path, agent_workspace_root_path
from tests.memory_test_support import MockTeamConfig, offline_vector_memory
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for
from tests.support.turn_mocks import make_visible_message

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.memory.shared import MemoryResult


async def add_agent_memory(
    content: str,
    agent_name: str,
    config: Config,
    metadata: dict | None = None,
) -> None:
    await public_add_agent_memory(
        content,
        agent_name,
        config,
        runtime_paths_for(config),
        metadata,
    )


async def search_agent_memories(
    query: str,
    agent_name: str,
    config: Config,
    limit: int = 3,
) -> list[MemoryResult]:
    outcome = await public_search_agent_memories(
        query,
        agent_name,
        config,
        runtime_paths_for(config),
        limit,
    )
    assert outcome.degraded_reason is None
    return outcome.results


async def list_all_agent_memories(
    agent_name: str,
    config: Config,
    limit: int = 100,
) -> list[MemoryResult]:
    return await public_list_all_agent_memories(
        agent_name,
        config,
        runtime_paths_for(config),
        limit,
    )


async def get_agent_memory(
    memory_id: str,
    agent_name: str,
    config: Config,
) -> MemoryResult | None:
    return await public_get_agent_memory(
        memory_id,
        agent_name,
        config,
        runtime_paths_for(config),
    )


async def update_agent_memory(
    memory_id: str,
    content: str,
    agent_name: str,
    config: Config,
) -> None:
    await public_update_agent_memory(
        memory_id,
        content,
        agent_name,
        config,
        runtime_paths_for(config),
    )


async def delete_agent_memory(
    memory_id: str,
    agent_name: str,
    config: Config,
) -> None:
    await public_delete_agent_memory(
        memory_id,
        agent_name,
        config,
        runtime_paths_for(config),
    )


async def build_memory_prompt_parts(
    prompt: str,
    agent_name: str,
    config: Config,
) -> MemoryPromptParts:
    return await public_build_memory_prompt_parts(
        prompt,
        agent_name,
        config,
        runtime_paths_for(config),
    )


async def store_conversation_memory(
    prompt: str,
    caller: str | list[str],
    session_id: str,
    config: Config,
    **kwargs: object,
) -> None:
    await public_store_conversation_memory(
        prompt,
        caller,
        session_id,
        config,
        runtime_paths_for(config),
        **kwargs,
    )


def _test_config(storage_path: Path) -> Config:
    runtime_paths = resolve_runtime_paths(
        config_path=storage_path / "config.yaml",
        storage_path=storage_path,
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
        },
    )
    return bind_runtime_paths(
        Config(
            agents={
                "agent": AgentConfig(display_name="Agent"),
                "calculator": AgentConfig(display_name="Calculator"),
                "data_analyst": AgentConfig(display_name="Data Analyst"),
                "finance": AgentConfig(display_name="Finance"),
                "general": AgentConfig(display_name="General"),
                "helper": AgentConfig(display_name="Helper"),
                "test_agent": AgentConfig(display_name="Test Agent"),
            },
        ),
        runtime_paths,
    )


def _team_file_dir(config: Config, scope_user_id: str) -> Path:
    return runtime_paths_for(config).storage_root / "team_memory" / scope_user_id


def _embedder_auth_error() -> EmbedderRequestError:
    """Return the classified error of an embedder rejecting its API key."""
    request = httpx.Request("POST", "http://embeddings.local/v1/embeddings")
    response = httpx.Response(401, request=request, json={"error": {"message": "bad key"}})
    return openai_embedder_error(AuthenticationError("Error code: 401", response=response, body=None))


class TestMemoryFacade:
    @pytest.fixture
    def storage_path(self, tmp_path: Path) -> Path:
        return tmp_path

    @pytest.fixture
    def config(self, storage_path: Path) -> Config:
        return _test_config(storage_path)

    def test_format_memories_as_context(self) -> None:
        memories: list[MemoryResult] = [
            {"memory": "First memory", "id": "1"},
            {"memory": "Second memory", "id": "2"},
        ]

        context = format_memories_as_context(
            memories,
            "agent",
            prompt_template=MEMORY_CONTEXT_PROMPT_TEMPLATE,
        )
        expected = "[Recalled agent memories — may not be relevant]\n- First memory\n- Second memory"
        assert context == expected

    def test_format_memories_as_context_empty(self) -> None:
        assert format_memories_as_context([], "agent", prompt_template=MEMORY_CONTEXT_PROMPT_TEMPLATE) == ""

    @pytest.mark.asyncio
    async def test_memory_context_keeps_handoff_identity_separate_from_history(self, config: Config) -> None:
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="calculator",
            requester_id="@bot:example.org",
            room_id="!room:example.org",
            thread_id="$thread",
            resolved_thread_id="$resolved",
            session_id="original",
        )
        history = [make_visible_message(sender="@bot:example.org", body="Previous answer")]
        with patch("mindroom.memory._vector_backend.VectorMemoryBackend.store_conversation", autospec=True) as store:
            await store_conversation_memory(
                "Team turn",
                ["finance", "calculator"],
                "handoff",
                config,
                execution_identity=identity,
                team_name="pair",
                user_id="@alice:example.org",
                thread_history=history,
            )
            await store_conversation_memory(
                "Solo turn",
                "calculator",
                "solo",
                config,
                execution_identity=identity,
                team_name="pair",
                thread_history=history,
            )
        team, solo = store.await_args_list
        _, ctx, messages = team.args
        assert ctx.backend == "vector"
        assert ctx.caller == ("calculator", "finance")
        assert ctx.team_name == "pair"
        assert ctx.agent_name is None
        assert ctx.identity is identity
        assert ctx.session_id == "handoff"
        assert ctx.requester_id == "@alice:example.org"
        assert messages == [
            {"role": "assistant", "content": "Previous answer", "speaker": "@bot:example.org"},
            {"role": "user", "content": "Team turn", "speaker": "@alice:example.org"},
        ]
        _, other, messages = solo.args
        assert other is not ctx
        assert other.agent_name == "calculator"
        assert other.team_name is None
        assert other.requester_id == identity.requester_id
        assert messages == [{"role": "user", "content": "Solo turn"}]

    @pytest.mark.asyncio
    async def test_unbound_plugin_memory_fails_instead_of_saving_to_vector(self, config: Config) -> None:
        config.memory.backend = "plugin:notes"
        with pytest.raises(RuntimeError, match="Memory backend unavailable"):
            await add_agent_memory("Remember this", "general", config)

    @pytest.mark.asyncio
    async def test_disabled_backend_crud_facade_does_not_fall_through_to_vector(
        self,
        storage_path: Path,
        config: Config,
    ) -> None:
        config.memory.backend = "none"

        with patch(
            "mindroom.memory.config.create_configured_embedder",
            side_effect=AssertionError("disabled memory must not construct a vector embedder"),
        ) as mock_create:
            await add_agent_memory("Remember this", "general", config)
            search_results = await search_agent_memories("Remember", "general", config)
            list_results = await list_all_agent_memories("general", config)
            get_result = await get_agent_memory("memory-1", "general", config)
            await update_agent_memory("memory-1", "Updated", "general", config)
            await delete_agent_memory("memory-1", "general", config)

        assert search_results == []
        assert list_results == []
        assert get_result is None
        mock_create.assert_not_called()
        assert not any(storage_path.rglob("MEMORY.md"))

    @pytest.mark.asyncio
    async def test_legacy_agent_override_and_mixed_team_use_only_vector_storage(
        self,
        config: Config,
        storage_path: Path,
    ) -> None:
        config.memory.backend = "file"
        config.agents["calculator"].memory_backend = "mem0"
        config.teams = {"pair": MockTeamConfig(agents=["calculator", "general"])}
        async with offline_vector_memory():
            await store_conversation_memory("Friday is the release", "calculator", "solo", config)
            await store_conversation_memory("Thursday is the rehearsal", ["calculator", "general"], "team", config)
            [own] = await list_all_agent_memories("calculator", config)
            [team] = await search_agent_memories("rehearsal", "calculator", config)
        assert own["metadata"] == {"agent": "calculator", "type": "conversation", "session_id": "solo"}
        assert team["metadata"] == {
            "is_team": True,
            "team_members": ["calculator", "general"],
            "type": "conversation",
            "session_id": "team",
        }
        assert (
            agent_scope_root_path(storage_path / "agent_state", "calculator") / "vector_memory" / "facts.sqlite3"
        ).is_file()
        assert (storage_path / "team_memory" / "vector_memory" / "facts.sqlite3").is_file()
        assert not _team_file_dir(config, "team_calculator+general").exists()
        assert not agent_workspace_root_path(storage_path, "calculator").joinpath("MEMORY.md").is_file()

    @pytest.mark.asyncio
    async def test_recall_reports_classified_embedder_failure_and_recovers(self, config: Config) -> None:
        recorder = capture_embedder_health_recorder(config)
        try:
            with patch("mindroom.memory.config.create_configured_embedder", side_effect=_embedder_auth_error()):
                parts = await build_memory_prompt_parts("Original prompt", "agent", config)
            assert "Semantic memory search is unavailable this turn" in parts.transient_turn_context
            assert "embedder authentication failed (HTTP 401)" in parts.transient_turn_context
            assert "Do not claim to have checked stored memories." in parts.transient_turn_context
            assert get_embedder_failure() == "embedder authentication failed (HTTP 401)"
            async with offline_vector_memory():
                assert await build_memory_prompt_parts("Original prompt", "agent", config) == MemoryPromptParts()
            assert get_embedder_failure() is None
        finally:
            recorder.record(None)

    @pytest.mark.asyncio
    async def test_unclassified_search_error_propagates(self, config: Config) -> None:
        with (
            patch("mindroom.memory.config.create_configured_embedder", side_effect=OSError("storage unavailable")),
            pytest.raises(OSError, match="storage unavailable"),
        ):
            await search_agent_memories("Original prompt", "agent", config)

    @pytest.mark.asyncio
    async def test_team_turn_resolves_file_backend_from_agent_overrides(
        self,
        config: Config,
    ) -> None:
        """A team whose members all use file memory writes one team `MEMORY.md`, which every member reads."""
        config.memory.backend = "mem0"
        config.agents["calculator"].memory_backend = "file"
        config.agents["general"].memory_backend = "file"
        config.teams = {"pair": MockTeamConfig(agents=["general", "calculator"])}

        with patch(
            "mindroom.memory.config.create_configured_embedder",
            side_effect=AssertionError("Vector memory should not be used for a file-backed team"),
        ):
            await store_conversation_memory(
                "Quarterly numbers are due Friday",
                ["general", "calculator"],
                "session-team",
                config,
            )
            [team_memory] = await search_agent_memories("Quarterly", "calculator", config)
            from_general = await get_agent_memory(team_memory["id"], "general", config)

        team_file = _team_file_dir(config, "team_calculator+general") / "MEMORY.md"
        assert "Quarterly numbers are due Friday" in team_file.read_text(encoding="utf-8")
        assert from_general is not None
        assert from_general["memory"] == "Quarterly numbers are due Friday"


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", ["file", "mem0", "none"])
async def test_builtin_capabilities_and_scope_rejection_need_no_store_or_view(tmp_path: Path, selector: str) -> None:
    config = _test_config(tmp_path)
    config.memory.backend = selector
    paths = runtime_paths_for(config)
    with (
        patch("mindroom.memory.config.create_configured_embedder") as store,
        patch.object(memory, "current_plugins") as view,
    ):
        assert memory.memory_capabilities("general", config, paths) == MemoryCapabilities(
            stores_conversations=selector != "none",
            supports_entrypoint_context=selector == "file",
        )
        with pytest.raises(ValueError, match="scope"):
            await public_search_agent_memories("question", "general", config, paths, scope="notes")
        store.assert_not_called()
        view.assert_not_called()

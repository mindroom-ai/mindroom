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
from mindroom.memory.prompting import format_memories_as_context
from mindroom.prompts import MEMORY_CONTEXT_PROMPT_TEMPLATE
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_scope_root_path, agent_workspace_root_path
from tests.memory_test_support import MockTeamConfig, offline_vector_memory
from tests.runtime_fixture_helpers import bind_runtime_paths, runtime_paths_for
from tests.support.turn_mocks import make_visible_message

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.memory.shared import MemoryResult


async def _search(query: str, agent_name: str, config: Config) -> list[MemoryResult]:
    outcome = await memory.search_agent_memories(query, agent_name, config, runtime_paths_for(config))
    assert outcome.degraded_reason is None
    return outcome.results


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
                "finance": AgentConfig(display_name="Finance"),
                "general": AgentConfig(display_name="General"),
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
    def config(self, tmp_path: Path) -> Config:
        return _test_config(tmp_path)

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
            await memory.store_conversation_memory(
                "Team turn",
                ["finance", "calculator"],
                "handoff",
                config,
                runtime_paths_for(config),
                execution_identity=identity,
                team_name="pair",
                user_id="@alice:example.org",
                thread_history=history,
            )
            await memory.store_conversation_memory(
                "Solo turn",
                "calculator",
                "solo",
                config,
                runtime_paths_for(config),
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
            await memory.add_agent_memory("Remember this", "general", config, runtime_paths_for(config))

    @pytest.mark.asyncio
    async def test_disabled_backend_crud_facade_does_not_fall_through_to_vector(
        self,
        tmp_path: Path,
        config: Config,
    ) -> None:
        config.memory.backend = "none"

        with patch(
            "mindroom.memory.config.create_configured_embedder",
            side_effect=AssertionError("disabled memory must not construct a vector embedder"),
        ) as mock_create:
            await memory.add_agent_memory("Remember this", "general", config, runtime_paths_for(config))
            search_results = await _search("Remember", "general", config)
            list_results = await memory.list_all_agent_memories("general", config, runtime_paths_for(config))
            get_result = await memory.get_agent_memory("memory-1", "general", config, runtime_paths_for(config))
            await memory.update_agent_memory("memory-1", "Updated", "general", config, runtime_paths_for(config))
            await memory.delete_agent_memory("memory-1", "general", config, runtime_paths_for(config))

        assert search_results == []
        assert list_results == []
        assert get_result is None
        mock_create.assert_not_called()
        assert not any(tmp_path.rglob("MEMORY.md"))

    @pytest.mark.asyncio
    async def test_legacy_agent_override_and_mixed_team_use_only_vector_storage(
        self,
        config: Config,
        tmp_path: Path,
    ) -> None:
        config.memory.backend = "file"
        config.agents["calculator"].memory_backend = "mem0"
        config.teams = {"pair": MockTeamConfig(agents=["calculator", "general"])}
        async with offline_vector_memory():
            await memory.store_conversation_memory(
                "Friday is the release",
                "calculator",
                "solo",
                config,
                runtime_paths_for(config),
            )
            await memory.store_conversation_memory(
                "Thursday is the rehearsal",
                ["calculator", "general"],
                "team",
                config,
                runtime_paths_for(config),
            )
            [own] = await memory.list_all_agent_memories("calculator", config, runtime_paths_for(config))
            [team] = await _search("rehearsal", "calculator", config)
        assert own["metadata"] == {"agent": "calculator", "type": "conversation", "session_id": "solo"}
        assert team["metadata"] == {
            "is_team": True,
            "team_members": ["calculator", "general"],
            "type": "conversation",
            "session_id": "team",
        }
        assert (
            agent_scope_root_path(tmp_path / "agent_state", "calculator") / "vector_memory" / "facts.sqlite3"
        ).is_file()
        assert (tmp_path / "team_memory" / "vector_memory" / "facts.sqlite3").is_file()
        assert not _team_file_dir(config, "team_calculator+general").exists()
        assert not agent_workspace_root_path(tmp_path, "calculator").joinpath("MEMORY.md").is_file()

    @pytest.mark.asyncio
    async def test_recall_reports_classified_embedder_failure_and_recovers(self, config: Config) -> None:
        recorder = capture_embedder_health_recorder(config)
        try:
            with patch("mindroom.memory.config.create_configured_embedder", side_effect=_embedder_auth_error()):
                parts = await memory.build_memory_prompt_parts(
                    "Original prompt",
                    "agent",
                    config,
                    runtime_paths_for(config),
                )
            assert "Semantic memory search is unavailable this turn" in parts.transient_turn_context
            assert "embedder authentication failed (HTTP 401)" in parts.transient_turn_context
            assert "Do not claim to have checked stored memories." in parts.transient_turn_context
            assert get_embedder_failure() == "embedder authentication failed (HTTP 401)"
            async with offline_vector_memory():
                assert (
                    await memory.build_memory_prompt_parts(
                        "Original prompt",
                        "agent",
                        config,
                        runtime_paths_for(config),
                    )
                    == MemoryPromptParts()
                )
            assert get_embedder_failure() is None
        finally:
            recorder.record(None)

    @pytest.mark.asyncio
    async def test_unclassified_search_error_propagates(self, config: Config) -> None:
        with (
            patch("mindroom.memory.config.create_configured_embedder", side_effect=OSError("storage unavailable")),
            pytest.raises(OSError, match="storage unavailable"),
        ):
            await _search("Original prompt", "agent", config)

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
            await memory.store_conversation_memory(
                "Quarterly numbers are due Friday",
                ["general", "calculator"],
                "session-team",
                config,
                runtime_paths_for(config),
            )
            [team_memory] = await _search("Quarterly", "calculator", config)
            from_general = await memory.get_agent_memory(
                team_memory["id"],
                "general",
                config,
                runtime_paths_for(config),
            )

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
            await memory.search_agent_memories("question", "general", config, paths, scope="notes")
        store.assert_not_called()
        view.assert_not_called()

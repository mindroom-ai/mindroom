"""Tests for memory configuration."""

from __future__ import annotations

import asyncio
import re
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import httpx
import ollama
import openai
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom.agent_loop.helper import complete_prompt_with_failed_usage
from mindroom.ai_policy import AIPolicyError, require_vector_embedder_allowed
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config, config_validation_issues
from mindroom.config.memory import MemoryConfig, _MemoryEmbedderConfig, _MemoryLLMConfig
from mindroom.config.models import EmbedderConfig, RouterConfig
from mindroom.config.personal_agents import PersonalAgentRosterEntry, expand_personal_agents
from mindroom.config.resolution import memory_plugin_selectors, memory_search
from mindroom.constants import RuntimePaths, env_key_for_provider, resolve_primary_runtime_paths
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.credentials.sync import _EMBEDDER_KEYLESS_PLACEHOLDER_API_KEY
from mindroom.embeddings import ollama_embedder, openai_embedder
from mindroom.embeddings.errors import EmbedderRequestError
from mindroom.embeddings.factory import create_configured_embedder, resolve_embedder_settings
from mindroom.llm.errors import ProviderError
from mindroom.memory._vector_backend import _ExtractedFacts
from mindroom.memory.config import memory_model_config, open_memory_embedder, vector_collection_name
from mindroom.memory.vector_store import vector_memory_path
from mindroom.model_defaults import (
    CEREBRAS_HOST_DEFAULT,
    GROQ_HOST_DEFAULT,
    MEMORY_OLLAMA_LLM,
    OPENROUTER_BASE_URL_DEFAULT,
)
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.path_globs import matches_root_glob
from mindroom.providers import registry as provider_registry
from mindroom.providers.ollama import adapter as ollama_adapter
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.pipeline import wrapped
from mindroom.tool_system.runtime_context import live_config_context
from tests.memory_test_support import wire_openai_extraction
from tests.providers.family_support import chat_chunk, groq_reply
from tests.providers.golden_support import SentRequest, Wire, ndjson_response, sse_response
from tests.support.config_reload import orchestrator_runtime_paths

if TYPE_CHECKING:
    from mindroom.embeddings.openai_embedder import OpenAIEmbedder
    from mindroom.llm.provider import ModelRequest
    from mindroom.llm.usage import HelperUsage

_SAVED_OLLAMA = "http://saved-ollama:11434"
_DOTENV_URL = "http://dotenv.local/v1"
_CONFIGURED_OLLAMA = "http://config-ollama:11434"


def _runtime_paths(tmp_path: Path, process_env: dict[str, str] | None = None) -> RuntimePaths:
    return resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env=process_env,
    )


@pytest.mark.parametrize("selector", ["plugin:notes-v2", "plugin:my_notes", "plugin:file"])
def test_plugin_selectors_need_no_registration_for_pure_config(selector: str) -> None:
    """Manifest names, including names shared with built-ins, are valid without loading plugins."""
    assert MemoryConfig(backend=selector).backend == selector
    assert AgentConfig(display_name="Writer", memory_backend=selector).memory_backend == selector


@pytest.mark.parametrize(
    "selector",
    ["plugin:", "plugin:Bad", " plugin:x", "plugin: x", "plugin:x ", "plugin:x:y", "plugin:__headless__", "unknown"],
)
def test_plugin_selectors_reject_invalid_spelling(selector: str) -> None:
    """Neither selector is trimmed, case folded or interpreted as an alias."""
    with pytest.raises(ValidationError):
        MemoryConfig.model_validate({"backend": selector})
    with pytest.raises(ValidationError):
        AgentConfig.model_validate({"display_name": "Writer", "memory_backend": selector})


def test_personal_plugin_team_defers_missing_member_until_expansion() -> None:
    """Expansion checks the actual user's choice, not the global or template default."""
    entry = PersonalAgentRosterEntry(
        template="pet",
        user_id="@a:example.org",
        username="a",
        agent_name="pet_a",
        matrix_username=None,
        user_display_name="A",
        source_room_id="!lobby:example.org",
    )
    overrides = {entry.user_id: {"memory_backend": "plugin:notes"}, "@b:example.org": {"memory_backend": None}}
    data = {
        "memory": {"backend": "plugin:global"},
        "agents": {"writer": {"display_name": "Writer", "memory_backend": "plugin:notes"}},
        "personal_agents": {
            "pet": {"agent": {"display_name": "Pet", "memory_backend": "plugin:pet"}, "users": overrides},
        },
        "teams": {"research": {"display_name": "R", "role": "Help", "agents": ["writer", "pet_a"]}},
    }
    offline = Config.model_validate(data, context={"allow_unexpanded_personal_agents": True})
    assert offline.team_has_unexpanded_members(offline.teams["research"])
    expanded = Config.model_validate(expand_personal_agents(data, [entry]).data)
    assert memory_plugin_selectors(expanded) == {
        "memory.backend": "global",
        "agents.writer.memory_backend": "notes",
        "agents.pet_a.memory_backend": "notes",
        "personal_agents.pet.agent.memory_backend": "pet",
        "personal_agents.pet.users[@a:example.org].memory_backend": "notes",
    }
    overrides[entry.user_id]["memory_backend"] = "file"
    with pytest.raises(ValidationError, match=r"research.*writer=plugin:notes.*pet_a=file"):
        Config.model_validate(expand_personal_agents(data, [entry]).data)
    overrides[entry.user_id]["memory_backend"] = "plugin:Bad"
    with pytest.raises(ValidationError, match=r"personal_agents.pet.users.*memory_backend"):
        Config.model_validate(data, context={"allow_unexpanded_personal_agents": True})


class TestMemoryConfig:
    """Test memory configuration."""

    def test_memory_collection_name_changes_when_embedder_changes(self) -> None:
        """Different embedder settings should isolate memories into different collections."""
        openai_memory = MemoryConfig(
            embedder=_MemoryEmbedderConfig(
                provider="openai",
                config=EmbedderConfig(model="text-embedding-3-small"),
            ),
            llm=None,
        )
        local_memory = MemoryConfig(
            embedder=_MemoryEmbedderConfig(
                provider="sentence_transformers",
                config=EmbedderConfig(model="sentence-transformers/all-MiniLM-L6-v2"),
            ),
            llm=None,
        )
        openai_config = Config(memory=openai_memory, router=RouterConfig(model="default"))
        local_config = Config(memory=local_memory, router=RouterConfig(model="default"))

        assert vector_collection_name(openai_config) != vector_collection_name(local_config)

    def test_memory_collection_name_changes_when_embedder_prefixes_change(self) -> None:
        """Memories embedded with prefixes are isolated from unprefixed ones."""

        def collection(**prefixes: str) -> str:
            embedder = _MemoryEmbedderConfig(
                provider="openai",
                config=EmbedderConfig(model="embeddinggemma-2", **prefixes),
            )
            return vector_collection_name(
                Config(memory=MemoryConfig(embedder=embedder, llm=None), router=RouterConfig(model="default")),
            )

        assert len({collection(), collection(query_prefix="q: "), collection(document_prefix="d: ")}) == 3

    def test_embedder_prefixes_reach_the_client_and_its_identity(self, tmp_path: Path) -> None:
        """Changing a prefix builds a new client, since it changes every vector the client returns."""
        runtime_paths = _runtime_paths(tmp_path)

        def config_with(prefix: str | None) -> Config:
            return Config(
                memory={
                    "embedder": {
                        "provider": "openai",
                        "config": {
                            "model": "embeddinggemma-2",
                            "host": "http://local/v1",
                            "api_key": "sk-test",
                            "query_prefix": prefix,
                            "document_prefix": "d: ",
                        },
                    },
                },
                router=RouterConfig(model="default"),
            )

        embedder = cast("OpenAIEmbedder", create_configured_embedder(config_with("q: "), runtime_paths))

        assert (embedder.query_prefix, embedder.document_prefix) == ("q: ", "d: ")
        assert (
            resolve_embedder_settings(config_with("q: "), runtime_paths).client_signature
            != resolve_embedder_settings(config_with("other: "), runtime_paths).client_signature
        )

    @pytest.mark.parametrize(
        ("provider", "fields", "message"),
        [
            (
                "ollama",
                {"api_key": "sk-test"},
                "memory.embedder.config.api_key does not apply to the ollama provider; remove it",
            ),
            (
                "sentence_transformers",
                {"credentials_service": "embedder"},
                "memory.embedder.config.credentials_service does not apply to the sentence_transformers provider;"
                " remove it",
            ),
            (
                "sentence_transformers",
                {"query_prefix": "q: "},
                "memory.embedder.config.query_prefix does not apply to the sentence_transformers provider; remove it",
            ),
            (
                "huggingface",
                {"api_key": "sk-test", "credentials_service": "embedder", "document_prefix": "d: "},
                "memory.embedder.config.credentials_service, memory.embedder.config.api_key and"
                " memory.embedder.config.document_prefix do not apply to the huggingface provider; remove them",
            ),
            (
                "sentence_transformers",
                {"host": "http://local:8080"},
                "memory.embedder.config.host does not apply to the sentence_transformers provider; remove it",
            ),
            (
                "huggingface",
                {"host": "http://tei.local"},
                "memory.embedder.config.host does not apply to the huggingface provider; remove it",
            ),
            (
                "Ollama",
                {"api_key": "sk-test"},
                "memory.embedder.config.api_key does not apply to the ollama provider; remove it",
            ),
            (
                "ollama",
                {"dimensions": 768},
                "memory.embedder.config.dimensions does not apply to the ollama provider; remove it",
            ),
            (
                "sentence-transformers",
                {"dimensions": 256},
                "memory.embedder.config.dimensions does not apply to the sentence_transformers provider; remove it",
            ),
        ],
    )
    def test_embedder_rejects_the_fields_its_provider_ignores(
        self,
        provider: str,
        fields: dict[str, object],
        message: str,
    ) -> None:
        """A field the provider would silently ignore is a config error that names the field."""
        with pytest.raises(ValidationError, match=re.escape(message)):
            _MemoryEmbedderConfig.model_validate({"provider": provider, "config": {"model": "embed", **fields}})

    @pytest.mark.parametrize("blank", [None, "", "   "])
    @pytest.mark.parametrize("provider", ["ollama", "sentence_transformers", "huggingface"])
    def test_embedder_fields_left_unset_load_with_any_provider(self, provider: str, blank: str | None) -> None:
        """A null, empty, or whitespace-only field sets nothing, so a provider that ignores it still loads."""
        unset = {"api_key": blank, "credentials_service": None, "query_prefix": blank, "document_prefix": blank}

        embedder = _MemoryEmbedderConfig.model_validate({"provider": provider, "config": {"model": "embed", **unset}})

        assert embedder.provider == provider

    @pytest.mark.parametrize(
        ("provider", "fields"),
        [
            (
                "openai",
                {
                    "credentials_service": "embedder",
                    "api_key": "sk-test",
                    "host": "http://local/v1",
                    "dimensions": 768,
                    "query_prefix": "q: ",
                    "document_prefix": "d: ",
                },
            ),
            (" OpenAI ", {"api_key": "sk-test", "query_prefix": "q: "}),
            ("ollama", {"host": "http://ollama.local:11434"}),
            # A Mem0-only provider's collection name includes dimensions, so it stays accepted though unread.
            ("huggingface", {"dimensions": 384}),
            ("Sentence-Transformers", {}),
        ],
    )
    def test_embedder_accepts_the_fields_its_provider_may_set(self, provider: str, fields: dict[str, object]) -> None:
        """The provider name is spelled as model providers are, and each accepted field loads as configured."""
        embedder = _MemoryEmbedderConfig.model_validate({"provider": provider, "config": {"model": "embed", **fields}})

        assert embedder.provider == provider.strip().lower().replace("-", "_")
        assert embedder.config.model_dump(exclude_none=True) == {"model": "embed", **fields}

    @pytest.mark.asyncio
    async def test_keyless_local_endpoint_constructs_both_real_clients(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With no key anywhere, both real client paths construct via the placeholder (keyless local mode)."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        runtime_paths = _runtime_paths(tmp_path)
        config = Config(
            memory={
                "embedder": {
                    "provider": "openai",
                    "config": {"model": "embeddinggemma:300m", "host": "http://localhost:9292/v1"},
                },
            },
            router=RouterConfig(model="default"),
        )

        knowledge_embedder = cast("OpenAIEmbedder", create_configured_embedder(config, runtime_paths))
        assert knowledge_embedder.api_key == _EMBEDDER_KEYLESS_PLACEHOLDER_API_KEY
        assert knowledge_embedder._sdk_client().api_key == _EMBEDDER_KEYLESS_PLACEHOLDER_API_KEY

        async with open_memory_embedder(config, runtime_paths) as embedder:
            vector_embedder = cast("OpenAIEmbedder", embedder)
            assert vector_embedder.api_key == _EMBEDDER_KEYLESS_PLACEHOLDER_API_KEY
            assert vector_embedder._sdk_client().api_key == _EMBEDDER_KEYLESS_PLACEHOLDER_API_KEY

    @pytest.mark.parametrize(
        ("model", "effective_dimensions"),
        [("text-embedding-3-small", 1536), ("text-embedding-3-large", 3072)],
    )
    def test_memory_collection_name_ignores_equivalent_mem0_openai_default_dimensions(
        self,
        model: str,
        effective_dimensions: int,
    ) -> None:
        """Equivalent Mem0 OpenAI defaults should reuse the same memory collection."""
        implicit_default = MemoryConfig(
            embedder=_MemoryEmbedderConfig(
                provider="openai",
                config=EmbedderConfig(model=model),
            ),
            llm=None,
        )
        explicit_default = MemoryConfig(
            embedder=_MemoryEmbedderConfig(
                provider="openai",
                config=EmbedderConfig(model=model, dimensions=effective_dimensions),
            ),
            llm=None,
        )
        implicit_config = Config(memory=implicit_default, router=RouterConfig(model="default"))
        explicit_config = Config(memory=explicit_default, router=RouterConfig(model="default"))

        assert vector_collection_name(implicit_config) == vector_collection_name(explicit_config)

    def test_custom_openai_compatible_memory_collection_name_tracks_explicit_dimensions(self) -> None:
        """Custom OpenAI-compatible embedders must not treat omitted dimensions as explicit 1536."""
        implicit_dimensions = MemoryConfig(
            embedder=_MemoryEmbedderConfig(
                provider="openai",
                config=EmbedderConfig(
                    model="gemini-embedding-2",
                    host="http://example.com/v1",
                ),
            ),
            llm=None,
        )
        explicit_dimensions = MemoryConfig(
            embedder=_MemoryEmbedderConfig(
                provider="openai",
                config=EmbedderConfig(
                    model="gemini-embedding-2",
                    host="http://example.com/v1",
                    dimensions=1536,
                ),
            ),
            llm=None,
        )
        implicit_config = Config(memory=implicit_dimensions, router=RouterConfig(model="default"))
        explicit_config = Config(memory=explicit_dimensions, router=RouterConfig(model="default"))

        assert vector_collection_name(implicit_config) != vector_collection_name(explicit_config)

    def test_relative_storage_path_remains_stable_after_cwd_change(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Relative storage paths should be anchored once and survive later cwd changes."""
        project_root = tmp_path / "project"
        project_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.chdir(project_root)

        embedder_config = _MemoryEmbedderConfig(
            provider="ollama",
            config=EmbedderConfig(model="test", host=None),
        )
        memory = MemoryConfig(embedder=embedder_config, llm=None)
        config = Config(memory=memory, router=RouterConfig(model="default"))
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=orchestrator_runtime_paths(Path("mindroom_data")),
            config=config,
        )

        other_cwd = tmp_path / "other"
        other_cwd.mkdir(parents=True, exist_ok=True)
        monkeypatch.chdir(other_cwd)

        db = vector_memory_path(orchestrator.runtime_paths.storage_root)

        expected_storage = (project_root / "mindroom_data").resolve()
        assert orchestrator.runtime_paths.storage_root == expected_storage
        assert db == expected_storage / "vector_memory" / "facts.sqlite3"

    def test_memory_auto_flush_batch_config_is_parameterized(self) -> None:
        """Auto-flush batch/extractor limits should be configurable."""
        memory = MemoryConfig.model_validate(
            {
                "backend": "file",
                "auto_flush": {
                    "enabled": True,
                    "batch": {
                        "max_sessions_per_cycle": 7,
                        "max_sessions_per_agent_per_cycle": 2,
                    },
                    "extractor": {
                        "max_messages_per_flush": 12,
                        "max_chars_per_flush": 9000,
                    },
                },
            },
        )
        assert memory.backend == "file"
        assert memory.auto_flush.enabled is True
        assert memory.auto_flush.batch.max_sessions_per_cycle == 7
        assert memory.auto_flush.batch.max_sessions_per_agent_per_cycle == 2
        assert memory.auto_flush.extractor.max_messages_per_flush == 12
        assert memory.auto_flush.extractor.max_chars_per_flush == 9000

    def test_memory_auto_flush_extractor_model_must_be_configured(self) -> None:
        """A misspelled extractor model fails when the config loads, not on every flush."""
        with pytest.raises(ValidationError, match=r"Unknown memory\.auto_flush\.extractor\.model: 'fast'"):
            Config(memory={"auto_flush": {"extractor": {"model": "fast"}}})

    def test_memory_auto_flush_default_interval_is_5_minutes(self) -> None:
        """Without the reply path waking it, auto-flush passes every five minutes by default."""
        memory = MemoryConfig()
        assert memory.auto_flush.flush_interval_seconds == 300

    def test_retired_auto_flush_fields_still_load(self) -> None:
        """A config the dashboard saved with the retired dirty-queue fields loads, and a save drops them."""
        memory = MemoryConfig.model_validate(
            {
                "backend": "file",
                "auto_flush": {"enabled": True, "max_dirty_age_seconds": 600, "max_cross_session_reprioritize": 5},
            },
        )
        assert memory.auto_flush.enabled is True
        assert memory.model_dump(exclude_unset=True) == {"backend": "file", "auto_flush": {"enabled": True}}

        with pytest.raises(ValidationError) as exc_info:
            MemoryConfig.model_validate({"auto_flush": {"max_dirty_age": 600}})
        assert config_validation_issues(exc_info.value) == [
            (("auto_flush", "max_dirty_age"), "Unknown key 'max_dirty_age': remove it or correct its spelling"),
        ]

    def test_retired_team_memory_fields_still_load(self) -> None:
        """A config the dashboard saved with the retired team-read switch and memory.file settings loads, and a save drops them."""
        memory = MemoryConfig.model_validate(
            {
                "backend": "file",
                "team_reads_member_memory": True,
                "file": {"path": "team_memory", "max_entrypoint_lines": 9, "max_entrypoint_tokens": 5},
            },
        )
        assert memory.model_dump(exclude_unset=True) == {"backend": "file"}

    def test_misspelled_embedder_field_fails_config_load(self) -> None:
        """An embedder field MindRoom does not define fails config load, naming its location, instead of doing nothing."""
        with pytest.raises(ValidationError) as exc_info:
            Config(memory={"embedder": {"provider": "openai", "config": {"base_url": "http://localhost:8080/v1"}}})

        assert config_validation_issues(exc_info.value) == [
            (("memory", "embedder", "config", "base_url"), "Unknown key 'base_url': remove it or correct its spelling"),
        ]

    def test_memory_config_accepts_disabled_backend(self) -> None:
        """The memory config should accept disabled memory in object and shorthand form."""
        explicit = MemoryConfig.model_validate({"backend": "none"})
        shorthand = MemoryConfig.model_validate("none")

        assert explicit.backend == "none"
        assert shorthand.backend == "none"

    def test_config_accepts_global_disabled_memory_shorthand(self) -> None:
        """The root config should normalize memory: none to a disabled memory config."""
        config = Config(
            agents={"scratch": {"display_name": "Scratch"}},
            memory="none",
            router=RouterConfig(model="default"),
        )

        assert config.memory.backend == "none"
        assert config.resolve_scope("scratch").memory_backend == "none"
        assert config.uses_file_memory() is False

    def test_config_accepts_per_agent_disabled_memory_backend(self) -> None:
        """Per-agent memory_backend should support disabling memory for one agent."""
        config = Config(
            agents={
                "general": {"display_name": "General"},
                "scratch": {"display_name": "Scratch", "memory_backend": "none"},
            },
            memory={"backend": "mem0"},
            router=RouterConfig(model="default"),
        )

        assert config.resolve_scope("general").memory_backend == "vector"
        assert config.resolve_scope("scratch").memory_backend == "none"
        assert config.uses_file_memory() is False


def test_memory_search_defaults_to_keyword_daily_files() -> None:
    """File-memory search should default to keyword mode over daily memory files."""
    config = Config(router=RouterConfig(model="default"))

    search = memory_search(config, None)

    assert search.mode == "keyword"
    assert search.include == ["memory/**/*.md"]
    assert search.include_entrypoint is False


def test_agent_memory_search_override_merges_per_field() -> None:
    """Per-agent memory search overrides should inherit omitted global fields."""
    config = Config(
        memory={
            "search": {
                "mode": "semantic",
                "include": ["memory/**/*.md"],
                "include_entrypoint": False,
            },
        },
        agents={
            "openclaw": AgentConfig(
                display_name="OpenClaw",
                memory_backend="file",
                memory_search={"include_entrypoint": True},
            ),
        },
        router=RouterConfig(model="default"),
    )

    search = memory_search(config, "openclaw")

    assert search.mode == "semantic"
    assert search.include == ["memory/**/*.md"]
    assert search.include_entrypoint is True


def test_agent_memory_search_can_override_include_patterns() -> None:
    """Per-agent memory search should support custom include patterns."""
    config = Config(
        memory={
            "search": {
                "mode": "semantic",
                "include": ["memory/**/*.md"],
                "include_entrypoint": False,
            },
        },
        agents={
            "openclaw": AgentConfig(
                display_name="OpenClaw",
                memory_backend="file",
                memory_search={
                    "include": ["memory/**/*.md", "decisions/**/*.md"],
                    "include_entrypoint": True,
                },
            ),
        },
        router=RouterConfig(model="default"),
    )

    search = memory_search(config, "openclaw")

    assert search.include == ["memory/**/*.md", "decisions/**/*.md"]
    assert search.include_entrypoint is True


def test_memory_search_include_pattern_matches_direct_and_nested_daily_files() -> None:
    """The root glob matcher should treat memory/**/*.md as daily-memory files."""
    assert matches_root_glob("memory/2026-06-02.md", "memory/**/*.md")
    assert matches_root_glob("memory/2026/06/02.md", "memory/**/*.md")
    assert not matches_root_glob("MEMORY.md", "memory/**/*.md")
    assert not matches_root_glob("docs/runbook.md", "memory/**/*.md")


def test_memory_search_rejects_unsafe_include_pattern() -> None:
    """Memory search include patterns must stay inside the memory root."""
    with pytest.raises(ValueError, match=r"memory\.search\.include"):
        Config(
            memory={"search": {"include": ["../secret.md"]}},
            router=RouterConfig(model="default"),
        )
    with pytest.raises(ValueError, match=r"memory\.search\.include"):
        Config.model_validate(
            {"agents": {"mind": {"display_name": "Mind", "memory_search": {"include": ["../secret.md"]}}}},
        )


def test_old_selector_round_trips_as_vector() -> None:
    """The released selector remains valid input for both global and agent configuration."""
    config = Config.model_validate(
        {
            "agents": {"helper": {"display_name": "Helper", "memory_backend": "mem0"}},
            "memory": {"backend": "mem0"},
        },
    )
    data = config.model_dump(mode="json")
    assert data["memory"]["backend"] == data["agents"]["helper"]["memory_backend"] == "vector"
    assert Config.model_validate(data).memory.backend == "vector"


_CUSTOM_ENDPOINT = "https://extraction.example.test/v1"
_OTHER_ENDPOINT = "https://other.example.test/v1"
_CEREBRAS_ENDPOINT = f"{CEREBRAS_HOST_DEFAULT}/v1"
_GROQ_ENDPOINT = f"{GROQ_HOST_DEFAULT}/openai/v1"
_APP_ATTRIBUTION = {"site_url": "https://app.example.test", "app_name": "Memory extraction test"}


@pytest.mark.parametrize(
    ("provider", "exported", "settings", "endpoint", "key", "token_field"),
    [
        (
            "openai",
            {},
            {"model": "gpt-6-luna", "openai_base_url": _CUSTOM_ENDPOINT, "store": None},
            _CUSTOM_ENDPOINT,
            "inline",
            None,
        ),
        ("openai", {}, {"model": "o3-mini"}, _DOTENV_URL, "inline", None),
        ("openai", {"OTHER_KEY": "do-not-send"}, {"api_key": None}, _DOTENV_URL, "${OTHER_KEY}", "max_tokens"),
        ("openai", {}, {"model": "o1-preview", "reasoning_effort": "low"}, _DOTENV_URL, "inline", None),
        ("openai", {}, {"model": "o3-mini", "is_reasoning_model": False}, _DOTENV_URL, "inline", "max_tokens"),
        ("openai", {}, {"model": "gpt-5o"}, _DOTENV_URL, "inline", None),
        ("openai", {}, {"model": "gateway/GPT-5o-mini", "reasoning_effort": "low"}, _DOTENV_URL, "inline", None),
        ("openai", {}, {"model": "gpt-5o-micro"}, _DOTENV_URL, "inline", None),
        (
            "openai",
            {},
            {"model": "gpt-5o", "is_reasoning_model": False},
            _DOTENV_URL,
            "inline",
            "max_completion_tokens",
        ),
        ("openai", {}, {"openai_base_url": _CEREBRAS_ENDPOINT}, _CEREBRAS_ENDPOINT, "inline", "max_tokens"),
        ("openai", {}, {"openai_base_url": _GROQ_ENDPOINT}, _GROQ_ENDPOINT, "inline", "max_tokens"),
        ("openai", {}, {"store": False}, _DOTENV_URL, "inline", "max_tokens"),
        ("openai", {}, {"model": "o3-mini", "store": True}, _DOTENV_URL, "inline", None),
        (
            "openrouter",
            {},
            {"model": "openai/gpt-5-mini", "is_reasoning_model": False},
            OPENROUTER_BASE_URL_DEFAULT,
            "inline",
            "max_completion_tokens",
        ),
        (
            "openrouter",
            {"OPENROUTER_API_KEY": "exported"},
            {"openai_base_url": _OTHER_ENDPOINT, "store": True, **_APP_ATTRIBUTION},
            OPENROUTER_BASE_URL_DEFAULT,
            "exported",
            "max_tokens",
        ),
        (
            "openrouter",
            {"OPENROUTER_API_KEY": "exported"},
            {
                "model": "anthropic/claude-sonnet-4-6",
                "openai_base_url": _OTHER_ENDPOINT,
                "openrouter_base_url": _CUSTOM_ENDPOINT,
                "site_url": _APP_ATTRIBUTION["site_url"],
            },
            _CUSTOM_ENDPOINT,
            "exported",
            "max_tokens",
        ),
        (
            "openrouter",
            {},
            {
                "model": "anthropic/claude-sonnet-4-6",
                "openai_base_url": _CUSTOM_ENDPOINT,
                "openrouter_base_url": _OTHER_ENDPOINT,
                "store": False,
                **_APP_ATTRIBUTION,
            },
            _CUSTOM_ENDPOINT,
            "inline",
            "max_tokens",
        ),
        (
            "openrouter",
            {},
            {"api_key": None, "openrouter_base_url": _OTHER_ENDPOINT},
            OPENROUTER_BASE_URL_DEFAULT,
            "shared",
            "max_tokens",
        ),
    ],
)
@pytest.mark.asyncio
async def test_extraction_chat_wire_preserves_endpoint_auth_and_parameters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    exported: dict[str, str],
    settings: dict[str, Any],
    endpoint: str,
    key: str,
    token_field: str | None,
) -> None:
    """The adapters send the released endpoint, credential and sampling controls with JSON object mode."""
    paths = _runtime_paths(tmp_path, {"OPENAI_BASE_URL": _DOTENV_URL, **exported})
    get_runtime_shared_credentials_manager(paths).save_credentials(
        provider,
        {"api_key": "${OTHER_KEY}" if "OTHER_KEY" in exported else "shared", "_source": "ui"},
    )
    llm_config = {
        "model": "gateway/model",
        "api_key": "inline",
        "temperature": 0.25,
        "top_p": 0.7,
        "max_tokens": 321,
        **settings,
    }
    config = Config(memory=MemoryConfig(llm=_MemoryLLMConfig(provider=provider, config=llm_config)))
    content = '{"memory":[{"text":"A saved fact"}]}'
    if endpoint == _GROQ_ENDPOINT:
        reply = groq_reply(content)
    else:
        reply = sse_response(
            [
                chat_chunk({"content": content}),
                chat_chunk({}, finish_reason="stop"),
                chat_chunk(None),
                "[DONE]",
            ],
        )
    wire = Wire(reply)
    wire_openai_extraction(monkeypatch, wire)
    async with (
        wire.client,
        provider_registry.open_extraction_provider(memory_model_config(config, paths), config, paths) as model,
    ):
        extracted = await complete_prompt_with_failed_usage(
            model,
            "A saved fact",
            system_prompt="Extract memories as JSON.",
            schema=_ExtractedFacts,
            repair_json=False,
        )
    assert extracted.content == _ExtractedFacts.model_validate({"memory": [{"text": "A saved fact"}]})
    assert extracted.usage.metrics.tokens.total_tokens == 49
    [request] = wire.requests
    assert str(request.url) == f"{endpoint}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {key}"
    if provider == "openrouter" and exported and settings.get("app_name"):
        assert request.headers["HTTP-Referer"] == _APP_ATTRIBUTION["site_url"]
        assert request.headers["X-Title"] == _APP_ATTRIBUTION["app_name"]
    else:
        assert "HTTP-Referer" not in request.headers
        assert "X-Title" not in request.headers
    body = wire.body()
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"] == [
        {"role": "system", "content": "Extract memories as JSON."},
        {"role": "user", "content": "A saved fact"},
    ]
    if endpoint in {_CEREBRAS_ENDPOINT, _GROQ_ENDPOINT}:
        assert "stream_options" not in body
    else:
        assert body["stream_options"] == {"include_usage": True}
    if settings.get("store") is None or (provider == "openrouter" and exported):
        assert "store" not in body
    else:
        assert body["store"] is settings["store"]
    controls = {
        name: body[name] for name in ("temperature", "top_p", "max_tokens", "max_completion_tokens") if name in body
    }
    assert controls == ({"temperature": 0.25, "top_p": 0.7, token_field: 321} if token_field else {})
    assert body.get("reasoning_effort") == settings.get("reasoning_effort")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_count", [1, 2, 3])
async def test_extraction_retries_transient_dispatches_and_accounts_only_for_actual_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_count: int,
) -> None:
    """Retry only the selected route twice, recording each HTTP attempt and exactly one reported usage."""
    config = Config(memory={"llm": {"provider": "openai", "config": {"model": "test", "api_key": "test-key"}}})
    paths = _runtime_paths(tmp_path, {})
    wire = Wire(
        *(
            httpx.Response(
                status,
                headers={"Retry-After": "0.001"},
                json={"error": {"message": "Do not log this synthetic memory content"}},
            )
            for status in (429, 503, 503)[:failure_count]
        ),
        sse_response(
            [
                chat_chunk({"content": '{"memory":[{"text":"A fact"}]}'}),
                chat_chunk({}, finish_reason="stop"),
                chat_chunk(None),
                "[DONE]",
            ],
        ),
    )
    wire_openai_extraction(monkeypatch, wire)
    billed: list[HelperUsage] = []
    async with (
        wire.client,
        provider_registry.open_extraction_provider(memory_model_config(config, paths), config, paths) as model,
    ):

        async def complete() -> HelperUsage:
            result = await complete_prompt_with_failed_usage(
                model,
                "A fact",
                schema=_ExtractedFacts,
                on_failed_usage=billed.append,
            )
            assert result.content == _ExtractedFacts.model_validate({"memory": [{"text": "A fact"}]})
            return result.usage

        with capture_logs() as logs:
            if failure_count == 3:
                with pytest.raises(ProviderError):
                    await complete()
            else:
                billed.append(await complete())
    retries = [entry for entry in logs if entry.get("event") == "provider_request_retried"]
    assert len(retries) == min(failure_count, 2)
    assert all(entry.get("error") is None for entry in retries)
    [spent] = billed
    assert len(wire.requests) == min(failure_count + 1, 3)
    assert len(spent.provider_calls) == len(wire.requests)
    assert len({call.provider_attempt_id for call in spent.provider_calls}) == len(wire.requests)
    assert all(wire.body(i) == wire.body(0) for i in range(len(wire.requests)))
    assert spent.metrics.tokens.total_tokens == (49 if failure_count < 3 else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["revoke", "cancel"])
async def test_extraction_stops_in_retry_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    """Cancellation or live policy denial during backoff must not dispatch again."""
    config = Config(memory={"llm": {"provider": "openai", "config": {"model": "test", "api_key": "test-key"}}})
    paths = _runtime_paths(tmp_path, {})
    wire = Wire(httpx.Response(429))
    wire_openai_extraction(monkeypatch, wire)
    live = config
    waiting, release = asyncio.Event(), asyncio.Event()

    async def backoff(_delay: float) -> None:
        waiting.set()
        await release.wait()

    monkeypatch.setattr(wrapped, "asyncio", SimpleNamespace(sleep=backoff))
    failed: list[HelperUsage] = []
    async with (
        wire.client,
        provider_registry.open_extraction_provider(memory_model_config(config, paths), config, paths) as model,
        asyncio.TaskGroup() as group,
    ):

        async def extract() -> None:
            with pytest.raises(asyncio.CancelledError if cancel else AIPolicyError):
                await complete_prompt_with_failed_usage(model, "A fact", on_failed_usage=failed.append)

        with live_config_context(lambda: live):
            task = group.create_task(extract())
        async with asyncio.timeout(3):
            await waiting.wait()
        if cancel:
            task.cancel()
        else:
            live = config.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"memory": []})})
        release.set()
    [spent] = failed
    assert len(wire.requests) == len(spent.provider_calls) == 1
    assert spent.metrics.tokens.total_tokens == 0


@pytest.mark.asyncio
async def test_extraction_policy_revoked_while_chat_prepares_never_reaches_wire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload after stream admission still refuses the extraction at the actual send boundary."""
    paths = _runtime_paths(tmp_path, {})
    llm = _MemoryLLMConfig(provider="openai", config={"api_key": "test-key", "model": "gpt-6-luna"})
    config = Config(memory=MemoryConfig(llm=llm))
    live = config
    wire = Wire(sse_response(["[DONE]"]))
    wire_openai_extraction(monkeypatch, wire)
    prepare = ChatAdapter._request_kwargs
    preparing, release = threading.Event(), threading.Event()

    def pause(
        adapter: ChatAdapter,
        request: ModelRequest,
        *,
        for_dispatch: bool = False,
        inline_file_ids: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        preparing.set()
        assert release.wait(5)
        return prepare(adapter, request, for_dispatch=for_dispatch, inline_file_ids=inline_file_ids)

    monkeypatch.setattr(ChatAdapter, "_request_kwargs", pause)
    failed: list[HelperUsage] = []
    async with (
        wire.client,
        provider_registry.open_extraction_provider(memory_model_config(config, paths), config, paths) as model,
    ):
        with live_config_context(lambda: live):
            result = asyncio.create_task(
                complete_prompt_with_failed_usage(
                    model,
                    "A fact",
                    schema=_ExtractedFacts,
                    on_failed_usage=failed.append,
                ),
            )
        try:
            assert await asyncio.to_thread(preparing.wait, 5)
            live = config.model_copy(update={"ai_policy": AIPolicyConfig(default="any", purposes={"memory": []})})
        finally:
            release.set()
        with pytest.raises(AIPolicyError, match=r"memory\.llm"):
            await result
    assert not wire.requests
    assert not failed


def test_upgraded_openai_memory_binding_requires_explicit_openrouter(tmp_path: Path) -> None:
    """Exporting both keys must not silently redirect legacy extraction input to OpenAI."""
    openai_key, openrouter_key = env_key_for_provider("openai"), env_key_for_provider("openrouter")
    assert openai_key is not None
    assert openrouter_key is not None
    paths = _runtime_paths(tmp_path, {openai_key: "test-openai", openrouter_key: "test-openrouter"})
    config = Config(memory={"backend": "mem0", "llm": {"provider": "openai", "config": {"model": "legacy-model"}}})

    with pytest.raises(ValueError, match=r"memory\.llm\.provider: openrouter"):
        memory_model_config(config, paths)
    config.memory.llm = _MemoryLLMConfig(provider="openrouter", config={"model": "legacy-model"})
    assert memory_model_config(config, paths).provider == "openrouter"


@pytest.mark.parametrize(
    ("exported", "message"),
    [
        ({"OPENAI_API_KEY": "test-openai"}, "set memory.llm.config.api_key or a shared OpenRouter key"),
        ({"OPENROUTER_API_KEY": "  "}, "Set OPENROUTER_API_KEY to a non-blank literal key"),
    ],
)
def test_openrouter_memory_rejects_ambiguous_credentials(
    tmp_path: Path,
    exported: dict[str, str],
    message: str,
) -> None:
    """Extraction must not send an ambient OpenAI key or replace a nonempty OpenRouter export."""
    config = Config(memory={"llm": {"provider": "openrouter", "config": {"openrouter_base_url": _CUSTOM_ENDPOINT}}})
    with pytest.raises(ValueError, match=re.escape(message)):
        memory_model_config(config, _runtime_paths(tmp_path, exported))


@pytest.mark.parametrize(
    ("exported", "models"),
    [(True, ["example/model-a", "example/model-b"]), (False, ["unused"]), (True, [])],
)
def test_openrouter_extraction_rejects_only_an_active_legacy_model_list(
    tmp_path: Path,
    exported: bool,
    models: list[str],
) -> None:
    """Only the process-export path used a nonempty legacy fallback list instead of the single model."""
    process_env = {"OPENROUTER_API_KEY": "test-openrouter"} if exported else {}
    paths = _runtime_paths(tmp_path, process_env)
    config = Config(
        memory={"llm": {"provider": "openrouter", "config": {"model": "explicit-model", "models": models}}},
    )
    if exported and models:
        with pytest.raises(ValueError, match=r"Replace memory\.llm\.config\.models with a single"):
            memory_model_config(config, paths)
    else:
        assert memory_model_config(config, paths).id == "explicit-model"


def test_extraction_defaults_and_ollama_endpoint_precedence(tmp_path: Path) -> None:
    """Omitted models and explicit versus saved endpoints retain released extraction defaults."""
    paths = _runtime_paths(tmp_path, {"OLLAMA_HOST": _SAVED_OLLAMA})
    config = Config()
    default = memory_model_config(config, paths)
    assert (default.id, default.host) == (MEMORY_OLLAMA_LLM, _SAVED_OLLAMA)
    config.memory.llm = _MemoryLLMConfig(provider="ollama", config={"host": _CONFIGURED_OLLAMA})
    assert memory_model_config(config, paths).host == _SAVED_OLLAMA
    config.memory.llm.config["ollama_base_url"] = _CONFIGURED_OLLAMA
    assert memory_model_config(config, paths).host == _CONFIGURED_OLLAMA
    config.memory.llm = _MemoryLLMConfig(provider="openai")
    assert memory_model_config(config, paths).id == "gpt-5-mini"
    config.memory.llm = _MemoryLLMConfig(provider="anthropic")
    assert memory_model_config(config, paths).id == "claude-sonnet-4-6"


@pytest.mark.parametrize("exported", [False, True])
@pytest.mark.asyncio
async def test_default_ollama_extraction_sends_facts_schema_and_closes_its_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported: bool,
) -> None:
    """Exercise the default provider's real SDK request rather than a chat-shaped mock."""
    (tmp_path / ".env").write_text("OLLAMA_API_KEY=dotenv-key\n")
    if exported:
        monkeypatch.setenv("OLLAMA_API_KEY", "test-ollama-key")
    else:
        monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    paths = _runtime_paths(tmp_path, {"OLLAMA_HOST": _SAVED_OLLAMA})
    config = Config(
        memory={
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": MEMORY_OLLAMA_LLM,
                    "api_key": "${IGNORED_OLLAMA_KEY}",
                    "top_p": 1.0,
                },
            },
        },
    )
    wire = Wire(
        ndjson_response(
            [
                {
                    "model": MEMORY_OLLAMA_LLM,
                    "done": True,
                    "done_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"memory":[{"text":"The launch is Friday.","id":"0","attributed_to":"user",'
                        '"linked_memory_ids":[]}]}',
                    },
                    "prompt_eval_count": 14,
                    "eval_count": 8,
                },
            ],
        ),
    )
    clients: list[ollama.AsyncClient] = []

    def client(*, host: str | None, headers: dict[str, str] | None) -> ollama.AsyncClient:
        result = ollama.AsyncClient(host=host, headers=headers, transport=wire.transport)
        clients.append(result)
        return result

    monkeypatch.setattr(ollama_adapter, "AsyncClient", client)
    async with (
        wire.client,
        provider_registry.open_extraction_provider(memory_model_config(config, paths), config, paths) as model,
    ):
        extracted = await complete_prompt_with_failed_usage(model, "Friday launch", schema=_ExtractedFacts)
    item = {"text": "The launch is Friday.", "id": "0", "attributed_to": "user", "linked_memory_ids": []}
    assert extracted.content == _ExtractedFacts.model_validate({"memory": [item]})
    assert extracted.usage.metrics.tokens.total_tokens == 22
    [request] = wire.requests
    assert str(request.url) == f"{_SAVED_OLLAMA}/api/chat"
    assert request.headers.get("Authorization") == ("Bearer test-ollama-key" if exported else None)
    item_schema = wire.body()["format"]["$defs"]["_ExtractedFact"]
    assert set(item_schema["properties"]) == set(item)
    assert item_schema["required"] == ["text"]
    assert "pattern" not in item_schema["properties"]["text"]
    assert wire.body()["model"] == MEMORY_OLLAMA_LLM
    assert wire.body()["options"] == {"temperature": 0.1, "top_p": 1, "num_predict": 2000}
    [opened] = clients
    assert opened._client.is_closed


@pytest.mark.asyncio
async def test_ollama_vector_embedder_sends_extracted_facts_in_one_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native memory sends an extraction's documents in one request and keeps vector order."""
    paths = _runtime_paths(tmp_path, {"OLLAMA_HOST": _SAVED_OLLAMA})
    config = Config(memory={"embedder": {"provider": "ollama", "config": {"model": "embed-model"}}})
    facts = {"The launch is Friday.": [1.0, 0.0], "The launch is in Paris.": [0.0, 1.0]}

    def respond(_request: SentRequest) -> httpx.Response:
        inputs = wire.body()["input"]
        texts = [inputs] if isinstance(inputs, str) else inputs
        return httpx.Response(200, json={"embeddings": [facts[text] for text in texts]})

    wire = Wire(respond)
    monkeypatch.setattr(ollama_embedder, "AsyncClient", partial(ollama.AsyncClient, transport=wire.transport))
    async with (
        wire.client,
        open_memory_embedder(
            config,
            paths,
            before_request=lambda: require_vector_embedder_allowed(config, config),
        ) as embedder,
    ):
        vectors = await embedder.aembed(list(facts), purpose="document")

    assert [request.url.path for request in wire.requests] == ["/api/embed"]
    assert wire.body()["input"] == list(facts)
    assert vectors == list(facts.values())


@pytest.mark.parametrize(
    ("status", "revoke_after", "expected_paths"),
    [
        (401, None, ["/api/embed"]),
        (404, None, ["/api/embed", "/api/pull", "/api/embed"]),
        (404, "/api/embed", ["/api/embed"]),
        (404, "/api/pull", ["/api/embed", "/api/pull"]),
    ],
    ids=["auth-rejected", "model-missing", "blocked-before-pull", "blocked-before-reissue"],
)
@pytest.mark.asyncio
async def test_ollama_vector_embedder_only_pulls_a_missing_model_and_closes_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    revoke_after: str | None,
    expected_paths: list[str],
) -> None:
    """Only a missing model triggers a pull, and each subsequent request still needs live policy approval."""
    (tmp_path / ".env").write_text("OLLAMA_API_KEY=dotenv-key\n")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    paths = _runtime_paths(tmp_path, {"OLLAMA_HOST": _SAVED_OLLAMA})
    config = Config(memory={"embedder": {"provider": "ollama", "config": {"model": "embed-model"}}})
    facts = ["first fact", "second fact"]
    vectors = [[1.0, 0.0], [0.0, 1.0]]

    def respond(request: SentRequest) -> httpx.Response:
        if request.url.path == revoke_after:
            config.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
        if request.url.path == "/api/pull":
            return httpx.Response(200, json={"status": "success"})
        if len(wire.requests) == 1:
            return httpx.Response(status, json={"error": "model not found" if status == 404 else "unauthorized"})
        return httpx.Response(200, json={"embeddings": vectors})

    wire = Wire(respond)
    clients: list[ollama.AsyncClient] = []

    def client(*, host: str | None, headers: dict[str, str] | None) -> ollama.AsyncClient:
        result = ollama.AsyncClient(host=host, headers=headers, transport=wire.transport)
        clients.append(result)
        return result

    monkeypatch.setattr(ollama_embedder, "AsyncClient", client)
    async with (
        wire.client,
        open_memory_embedder(
            config,
            paths,
            before_request=lambda: require_vector_embedder_allowed(config, config),
        ) as embedder,
    ):
        if status == 401:
            with pytest.raises(EmbedderRequestError, match=r"^embedder authentication failed \(HTTP 401\)$"):
                await embedder.aembed(facts, purpose="document")
        elif revoke_after is not None:
            with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
                await embedder.aembed(facts, purpose="document")
        else:
            assert await embedder.aembed(facts, purpose="document") == vectors
    assert [request.url.path for request in wire.requests] == expected_paths
    assert all(wire.body(i)["input"] == facts for i, path in enumerate(expected_paths) if path == "/api/embed")
    assert all("Authorization" not in request.headers for request in wire.requests)
    [opened] = clients
    assert opened._client.is_closed


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_embedder_clients")
async def test_openai_vector_embedder_rechecks_policy_before_the_next_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A revocation while the first embedding request is in flight stops the second at dispatch."""
    config = Config(memory={"embedder": {"provider": "openai", "config": {"model": "test", "api_key": "test-key"}}})
    paths = _runtime_paths(tmp_path, {})

    def check() -> None:
        require_vector_embedder_allowed(config, config)

    def respond(_request: SentRequest) -> httpx.Response:
        config.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    wire = Wire(respond)
    monkeypatch.setattr(openai_embedder, "MODEL_HTTP_CLIENT", wire.client)
    monkeypatch.setattr(openai_embedder, "_MAX_TEXTS_PER_REQUEST", 1)
    async with wire.client, open_memory_embedder(config, paths, before_request=check) as embedder:
        with pytest.raises(AIPolicyError, match=r"memory\.embedder"):
            await embedder.aembed(["first", "must not send"], purpose="document")
    assert len(wire.requests) == 1
    assert wire.body()["input"] == "first"


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_embedder_clients")
@pytest.mark.parametrize("status", [429, 503, 401, 200])
async def test_openai_vector_embedder_retries_only_transient_failed_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    """A retry repeats only the failed batch; credentials and malformed successful responses are terminal."""
    config = Config(memory={"embedder": {"provider": "openai", "config": {"model": "test", "api_key": "test-key"}}})
    paths = _runtime_paths(tmp_path, {})
    transient = status in {429, 503}
    failure = httpx.Response(status, json={"data": []}, headers={"Retry-After": "0.001"})
    wire = Wire(
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}),
        failure,
        failure,
        httpx.Response(200, json={"data": [{"index": 0, "embedding": [2.0]}]}),
    )
    monkeypatch.setattr(openai_embedder, "MODEL_HTTP_CLIENT", wire.client)
    monkeypatch.setattr(openai_embedder, "_MAX_TEXTS_PER_REQUEST", 1)
    async with wire.client, open_memory_embedder(config, paths, before_request=lambda: None) as embedder:
        if transient:
            assert await embedder.aembed(["first", "second"], purpose="document") == [[1.0], [2.0]]
        else:
            with pytest.raises(EmbedderRequestError, match="401" if status == 401 else "0 embeddings for 1"):
                await embedder.aembed(["first", "second"], purpose="document")
    assert [wire.body(i)["input"] for i in range(len(wire.requests))] == [
        "first",
        *(["second"] * (3 if transient else 1)),
    ]
    assert all(request.headers["x-stainless-retry-count"] == "0" for request in wire.requests)


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_embedder_clients")
@pytest.mark.parametrize("cancel", [False, True], ids=["revoke", "cancel"])
async def test_openai_vector_embedder_stops_in_retry_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    """A transient response cannot yield a second send after policy revocation or cancellation."""
    config = Config(memory={"embedder": {"provider": "openai", "config": {"model": "test", "api_key": "test-key"}}})
    paths = _runtime_paths(tmp_path, {})
    failed = asyncio.Event()

    def rate_limited(_request: SentRequest) -> httpx.Response:
        failed.set()
        return httpx.Response(429, headers={"Retry-After": "0.2"})

    async def reject_sdk_retry(*_args: object, **_kwargs: object) -> None:
        pytest.fail("SDK retried below the policy check")

    wire = Wire(rate_limited)
    monkeypatch.setattr(openai_embedder, "MODEL_HTTP_CLIENT", wire.client)
    monkeypatch.setattr(openai.AsyncOpenAI, "_sleep_for_retry", reject_sdk_retry)
    async with (
        wire.client,
        open_memory_embedder(
            config,
            paths,
            before_request=lambda: require_vector_embedder_allowed(config, config),
        ) as embedder,
        asyncio.TaskGroup() as group,
    ):

        async def embed() -> None:
            with pytest.raises(asyncio.CancelledError if cancel else AIPolicyError):
                await embedder.aembed(["synthetic memory"], purpose="query")

        task = group.create_task(embed())
        async with asyncio.timeout(3):
            await failed.wait()
        assert not task.done()
        if cancel:
            task.cancel()
        else:
            config.ai_policy = AIPolicyConfig(default="any", purposes={"embedding": []})
    assert len(wire.requests) == 1

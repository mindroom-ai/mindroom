"""Tests for centralized default model identifiers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from mindroom import model_defaults
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.personal_agents import PersonalAgentRosterEntry, expand_personal_agents
from mindroom.config.resolution import resolve_scope
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.history.native import configure_native_history
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.matrix_identifiers import agent_username_localpart
from mindroom.providers.anthropic.messages import build_provider as build_claude_provider
from mindroom.providers.anthropic.wire import checks_thinking_prefix
from mindroom.providers.model_families import parse_claude_model, parse_gemini_version, parse_openai_gpt_version
from mindroom.providers.openai.build import build_provider
from mindroom.providers.openai.responses import ResponsesAdapter
from tests.providers.openai_family_support import provider_runtime
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from mindroom.providers.anthropic.settings import ClaudeRouteKind


def test_default_model_strings_are_not_redeclared_in_source() -> None:
    """Runtime code should import default model IDs from mindroom.model_defaults."""
    repo_root = Path(__file__).resolve().parents[1]
    model_defaults_path = repo_root / "src" / "mindroom" / "model_defaults.py"
    ignored_paths = {
        model_defaults_path,
        repo_root / "src" / "mindroom" / "tools_metadata.json",
    }
    model_strings = {
        value
        for name, value in vars(model_defaults).items()
        if name.isupper()
        if isinstance(value, str) and any(marker in value for marker in ("-", ".", "/", ":"))
    }

    offenders: list[str] = []
    for root in (repo_root / "src" / "mindroom", repo_root / "scripts"):
        for path in root.rglob("*"):
            if path in ignored_paths or path.suffix not in {".py", ".yaml", ".yml", ".json"}:
                continue
            text = path.read_text(encoding="utf-8")
            offenders.extend(
                f"{path.relative_to(repo_root)} contains {model_string!r}"
                for model_string in model_strings
                if model_string in text
            )

    assert offenders == []


def test_saas_default_config_models_match_central_defaults() -> None:
    """The generated Helm default config should stay in sync with the central SaaS model defaults."""
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "cluster" / "k8s" / "instance" / "default-config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["models"] == {
        name: preset.to_config_dict() for name, preset in model_defaults._SAAS_MODEL_PRESETS.items()
    }
    assert config["memory"]["embedder"]["config"]["model"] == model_defaults._OPENROUTER_OPENAI_EMBEDDING_SMALL


def test_saas_default_config_works_with_only_an_openrouter_key() -> None:
    """Hosted tenants may only have an OpenRouter key for chat, memory, and voice."""
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "cluster" / "k8s" / "instance" / "default-config.yaml"
    config = Config.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))

    assert config.models[config.router.model].provider == "openrouter"
    assert config.models[config.personal_agents["mind"].agent.model].provider == "openrouter"
    # File memory extracts with the agent's own model, so no separate memory LLM is needed.
    assert config.memory.backend == "file"
    assert config.voice.enabled is True
    assert config.voice.stt.provider == "openai_compatible"
    assert config.voice.stt.model == model_defaults._OPENROUTER_OPENAI_TRANSCRIPTION
    assert config.voice.stt.host == model_defaults.OPENROUTER_BASE_URL_DEFAULT
    assert config.voice.stt.credentials_service == "openrouter"
    assert config.models[config.voice.intelligence.model].provider == "openrouter"
    voice_tool = next(
        tool for tool in config.personal_agents["mind"].agent.tools if tool.name == "matrix_voice_message"
    )
    assert voice_tool.defer is True
    assert voice_tool.overrides == {"model": "elevenlabs/eleven-v4-turbo", "voice": "sarah"}
    embedder = config.memory.embedder
    assert embedder.provider == "openai"
    assert embedder.config.host == model_defaults.OPENROUTER_BASE_URL_DEFAULT
    assert embedder.config.credentials_service == "openrouter"
    assert embedder.config.dimensions == 1536
    # Platform-provisioned OpenRouter keys reject ":free" model variants.
    assert not [name for name, model in config.models.items() if model.id.endswith(":free")]


def test_saas_default_config_is_generated_from_config_init(tmp_path: Path) -> None:
    """The committed Helm seed config must match what scripts/sync_config.py renders from the config init starter."""
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "cluster" / "k8s" / "instance" / "default-config.yaml"
    spec = importlib.util.spec_from_file_location("_sync_config", repo_root / "scripts" / "sync_config.py")
    assert spec is not None
    assert spec.loader is not None
    sync_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_config)

    generated = sync_config.saas_config()

    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == generated
    assert "include_personal_rooms" not in generated["matrix_space"]
    assert generated["agents"] == {}
    assert "matrix_username" not in generated["personal_agents"]["mind"]
    agent = generated["personal_agents"]["mind"]["agent"]
    assert agent["skill_learning"] == {"enabled": True}
    assert {"match": "matrix_api_write", "action": "require_approval"} in generated["tool_approval"]["rules"]
    assert {"match": "publish_report", "action": "require_approval"} in generated["tool_approval"]["rules"]
    # An explicit worker_tools list would override the chart's sandbox routing for execution tools.
    assert "worker_tools" not in generated["defaults"]
    assert "allow_shell_without_worker" not in generated["defaults"]
    assert "mcp_servers" not in generated

    runtime = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "MATRIX_HOMESERVER": "http://tuwunel:8008",
            "MINDROOM_WORKER_BACKEND": "static_runner",
            "MINDROOM_SANDBOX_PROXY_URL": "http://localhost:8766",
            "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
            "MINDROOM_SANDBOX_PROXY_TOOLS": "shell,file,coding",
            "MINDROOM_STATIC_RUNNER_AGENT_STORAGE": "true",
        },
    )
    config = validate_config_with_runtime(generated, runtime)
    assert config.tool_approval.default == "auto_approve"
    assert not any(rule.matches_tool("matrix_api_read") for rule in config.tool_approval.rules)
    mind_tools = config.personal_agents["mind"].agent.tools
    assert {
        "triggers",
        "report_publishing",
        "thread_snooze",
        "personal_status",
        "desktop",
        "matrix_voice_message",
        "matrix_api",
        "code_mode",
    } <= {tool.name for tool in mind_tools if tool.defer}
    excluded_tools = {"update_awareness", "script", "workflow", "mcp_matrix_mcp"}
    assert excluded_tools.isdisjoint(tool.name for tool in [*mind_tools, *config.defaults.tools])
    assert "update_awareness" not in yaml.dump(generated)


def test_saas_default_config_expands_a_personal_mind(tmp_path: Path) -> None:
    """The hosted seed gives each onboarded human a named, owner-scoped Mind."""
    repo_root = Path(__file__).resolve().parents[1]
    seed = yaml.safe_load((repo_root / "cluster/k8s/instance/default-config.yaml").read_text(encoding="utf-8"))
    template = Config.model_validate(seed).personal_agents["mind"]
    entry = PersonalAgentRosterEntry(
        template="mind",
        user_id="@alice:example.test",
        username="alice",
        agent_name=template.agent_name("mind", "alice"),
        matrix_username=template.rendered_matrix_username("alice"),
        user_display_name="Alice Example",
        source_room_id="!lobby:example.test",
    )

    expanded = expand_personal_agents(seed, [entry])
    config = Config.model_validate(expanded.data)
    mind = config.agents["alice_mind"]

    assert expanded.instances[entry.agent_name].matrix_username is None
    assert agent_username_localpart(entry.agent_name, test_runtime_paths(tmp_path)) == "mindroom_alice_mind"
    assert template.workspace_template == "mind"
    assert mind.display_name == "Alice's Mind"
    assert mind.role == "Personal assistant for @alice:example.test with persistent file-based identity and memory"
    assert mind.access.users == ["@alice:example.test"]
    assert mind.access.members_of_rooms == []
    assert mind.worker_scope == "user"
    assert mind.rooms == []
    assert mind.accept_invites is True
    assert mind.delegate_to == ["alice_mind"]


@pytest.mark.asyncio
async def test_saas_default_plans_native_compaction_on_sol_with_mounted_key(tmp_path: Path) -> None:
    """The generated seed uses Sol on Responses and the tenant's mounted OpenRouter key."""
    config_path = Path(__file__).resolve().parents[1] / "cluster/k8s/instance/default-config.yaml"
    config = Config.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    key_file = tmp_path / "openrouter_key"
    key_file.write_text("test-tenant-key\n", encoding="utf-8")
    runtime = resolve_runtime_paths(
        config_path=tmp_path / config_path.name,
        storage_path=tmp_path / "data",
        process_env={"OPENROUTER_API_KEY_FILE": str(key_file)},
    )
    model_name = config.personal_agents["mind"].agent.model
    assert model_name == "default"
    adapter = build_provider(config.models[model_name], provider_runtime(runtime))
    assert isinstance(adapter, ResponsesAdapter)
    assert adapter.identity.id == "openai/gpt-6.2-sol"
    assert adapter.settings.reasoning_effort == "low"
    assert adapter.capabilities.native_compaction is True
    assert (await adapter.clients.client()).api_key == "test-tenant-key"

    settings = resolve_scope(config, None).history_settings
    inputs = resolve_history_preparation_inputs(config=config, history_settings=settings, active_model_name=model_name)
    assert inputs.execution_plan.replay_window_tokens == 1_050_000
    native = configure_native_history(
        adapter,
        plan=inputs.execution_plan,
        history_settings=settings,
        session=None,
        allowed=True,
        runs=[],
        static_tokens=1_000,
    )
    assert native is not None
    assert native.native_compaction is not None
    assert config.defaults.compaction is not None
    assert native.native_compaction.threshold == config.defaults.compaction.threshold_tokens == 200_000


def test_saas_named_gemini_preset_uses_current_helium() -> None:
    """The named Helium preset should use the current Gemini Helium model."""
    expected_model = "google/gemini-helium"
    superseded_models = {
        "google/gemini-3-flash-preview",
        "google/gemini-3.5-flash",
        "google/gemini-3.8-flash",
        "google/gemini-4-hydrogen",
    }

    assert model_defaults._SAAS_MODEL_PRESETS["gemini_helium"].id == expected_model
    assert superseded_models.isdisjoint(preset.id for preset in model_defaults._SAAS_MODEL_PRESETS.values())


def test_anthropic_frontier_presets_use_current_models() -> None:
    """Every Anthropic surface should expose current Fable and Opus IDs."""
    anthropic_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["anthropic"])
    bedrock_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["bedrock_claude"])
    openrouter_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["openrouter"])
    vertex_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["vertexai_claude"])

    assert anthropic_alternatives["fable"] == model_defaults.ModelPreset("anthropic", "claude-fable-5-2", 1_000_000)
    assert anthropic_alternatives["opus"] == model_defaults.ModelPreset("anthropic", "claude-opus-5-6", 1_000_000)
    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["bedrock_claude"] == model_defaults.ModelPreset(
        "bedrock_claude",
        "anthropic.claude-opus-5-5",
        1_000_000,
    )
    assert bedrock_alternatives["fable"] == model_defaults.ModelPreset(
        "bedrock_claude",
        "anthropic.claude-fable-5-1",
        1_000_000,
    )
    assert openrouter_alternatives["fable"] == model_defaults.ModelPreset(
        "openrouter",
        "anthropic/claude-fable-5.2",
        1_000_000,
    )
    assert openrouter_alternatives["opus"] == model_defaults.ModelPreset(
        "openrouter",
        "anthropic/claude-opus-5.6",
        1_000_000,
    )
    assert vertex_alternatives["fable"] == model_defaults.ModelPreset(
        "vertexai_claude",
        "claude-fable-5-2",
        1_000_000,
    )
    assert vertex_alternatives["opus"] == model_defaults.ModelPreset(
        "vertexai_claude",
        "claude-opus-5-6",
        1_000_000,
    )
    assert model_defaults._SAAS_MODEL_PRESETS["fable"] == model_defaults.ModelPreset(
        "openrouter",
        "anthropic/claude-fable-5.2",
        1_000_000,
    )
    assert model_defaults._SAAS_MODEL_PRESETS["opus"] == model_defaults.ModelPreset(
        "openrouter",
        "anthropic/claude-opus-5.6",
        1_000_000,
    )


@pytest.mark.parametrize(
    ("model_id", "supported"),
    [
        ("claude-opus-5-6", True),
        ("claude-sonnet-5-6", True),
        ("claude-haiku-5-5", True),
        ("claude-fable-5-2", True),
        ("claude-opus-5", True),
        ("claude-sonnet-5", True),
        ("claude-haiku-5", False),
        ("claude-mythos-preview", True),
        ("claude-fable-5-9", True),
        ("claude-opus-6-0", True),
        ("claude-sonnet-6-0", True),
        ("claude-haiku-6-0", True),
        ("claude-nova-5-0", True),
    ],
)
def test_native_compaction_on_direct_claude_tracks_release(tmp_path: Path, model_id: str, *, supported: bool) -> None:
    """Established and future Claude releases get compaction at their tier's documented floor."""
    model = ModelConfig(provider="anthropic", id=model_id)
    assert build_claude_provider(model, test_runtime_paths(tmp_path)).capabilities.native_compaction is supported


def _current_presets() -> list[model_defaults.ModelPreset]:
    """Return every model preset config init and the hosted platform write."""
    return [
        *model_defaults.CONFIG_INIT_MODEL_PRESETS.values(),
        *(
            preset
            for alternatives in model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES.values()
            for _, preset in alternatives
        ),
        *(preset for additions in model_defaults.CONFIG_INIT_ADDITIONAL_MODELS.values() for _, preset in additions),
        *model_defaults._SAAS_MODEL_PRESETS.values(),
    ]


def test_shipped_model_presets_name_parseable_releases() -> None:
    """The provider capabilities can identify the release behind each Claude, GPT, and Gemini default."""
    for preset in _current_presets():
        namespace = preset.id.partition("/")[0] if preset.provider == "openrouter" else preset.provider
        if namespace in {"anthropic", "bedrock_claude", "vertexai_claude", "claude_code"}:
            parsed = parse_claude_model(preset.id)
            assert parsed is not None, preset
        elif namespace in {"openai", "codex"}:
            assert parse_openai_gpt_version(preset.id) is not None, preset
        elif namespace in {"google", "gemini"}:
            assert parse_gemini_version(preset.id) is not None, preset


def test_thinking_prefix_check_covers_current_claude_models() -> None:
    """Every Claude preset on a Claude wire must pass `checks_thinking_prefix`, so a default bump cannot leave one out."""
    routes: tuple[ClaudeRouteKind, ...] = ("anthropic", "vertexai_claude", "bedrock_claude")
    claude_presets = {
        (preset.id, route) for preset in _current_presets() for route in routes if preset.provider == route
    }
    assert len(claude_presets) >= 6
    assert [preset for preset in sorted(claude_presets) if not checks_thinking_prefix(*preset)] == []


def test_sampling_rule_covers_current_claude_models() -> None:
    """Every current Claude default must count as rejecting non-default sampling, on its own route or a gateway.

    A default bump to a model the rule does not name would send it the thread summary temperature.
    """
    claude_ids = {preset.id for preset in _current_presets() if "claude" in preset.id}
    assert len(claude_ids) >= 12
    assert [
        model_id for model_id in sorted(claude_ids) if not model_defaults.claude_rejects_sampling_controls(model_id)
    ] == []


def test_current_google_and_openrouter_specialist_models() -> None:
    """Google media and OpenRouter specialist presets should use current IDs."""
    openrouter_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["openrouter"])

    assert model_defaults.GOOGLE_IMAGE == "gemini-nano-banana-3"
    assert model_defaults.GOOGLE_VEO == "veo-3.1-generate-001"
    assert openrouter_alternatives["gemini_helium"] == model_defaults.ModelPreset(
        "openrouter",
        "google/gemini-helium",
        1_048_576,
    )
    assert "gemini_lite" not in openrouter_alternatives
    assert "gemini_lite" not in model_defaults._SAAS_MODEL_PRESETS
    assert openrouter_alternatives["kimi"] == model_defaults.ModelPreset(
        "openrouter",
        "moonshotai/kimi-k3.1-pro",
        1_048_576,
    )


def test_current_generation_media_models() -> None:
    """Built-in media tools should use the current provider model IDs."""
    assert model_defaults.OPENAI_TRANSCRIPTION == "gpt-transcribe"
    assert model_defaults.OPENAI_TTS == "gpt-realtime-2.1-mini"
    assert model_defaults.OPENAI_AVATAR_IMAGE == "gpt-image-2.6-sunburst"
    assert model_defaults.OPENAI_AVATAR_PROMPT == "gpt-6.3-astra"
    assert model_defaults.OPENAI_IMAGE == "gpt-image-2.6-sunburst"
    assert model_defaults.GROQ_TTS == "canopylabs/orpheus-v1-english"
    assert model_defaults.ELEVENLABS_TTS == "eleven_v4"


def test_sonnet_presets_use_current_generation() -> None:
    """Sonnet presets should track the current provider-specific Sonnet generation."""
    bedrock_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["bedrock_claude"])

    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["anthropic"].id == "claude-sonnet-5-6"
    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["vertexai_claude"].id == "claude-sonnet-5-6"
    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["openrouter"].id == "anthropic/claude-sonnet-5.6"
    assert model_defaults._SAAS_MODEL_PRESETS["sonnet"].id == "anthropic/claude-sonnet-5.6"
    assert bedrock_alternatives["sonnet"].id == "anthropic.claude-sonnet-5-5"
    assert bedrock_alternatives["haiku"].id == "anthropic.claude-haiku-5-5"
    assert "claude-sonnet-5" not in {
        model_defaults.CONFIG_INIT_MODEL_PRESETS["anthropic"].id,
        model_defaults.CONFIG_INIT_MODEL_PRESETS["vertexai_claude"].id,
        model_defaults.CONFIG_INIT_MODEL_PRESETS["openrouter"].id,
        model_defaults._SAAS_MODEL_PRESETS["sonnet"].id,
        bedrock_alternatives["sonnet"].id,
        bedrock_alternatives["haiku"].id,
    }


def test_openai_presets_use_current_models() -> None:
    """OpenAI and Codex presets should use the current flagship and smaller GPT models."""
    openai_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["openai"])

    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["openai"] == model_defaults.ModelPreset(
        "openai",
        "gpt-6.3-astra",
        1_050_000,
    )
    assert parse_openai_gpt_version(model_defaults.CONFIG_INIT_MODEL_PRESETS["openai"].id) == (6, 3)
    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["codex"] == model_defaults.ModelPreset(
        "codex",
        "gpt-6.2-sol",
        258_000,
        reasoning_effort="medium",
        display_name="Sol",
    )
    assert dict(model_defaults.CONFIG_INIT_ADDITIONAL_MODELS["codex"]) == {
        "astra": model_defaults.ModelPreset(
            "codex",
            "gpt-6.3-astra",
            258_000,
            reasoning_effort="medium",
            display_name="Astra",
        ),
        "luna": model_defaults.ModelPreset("codex", "gpt-6-luna", 258_000, reasoning_effort="low", display_name="Luna"),
    }
    assert model_defaults.CONFIG_INIT_HELPER_MODELS["codex"] == "luna"
    assert model_defaults.CONFIG_INIT_MODEL_PRESETS["claude_code"] == model_defaults.ModelPreset(
        "claude_code",
        "claude-sonnet-5-6",
        200_000,
        display_name="Claude Sonnet 5.6",
    )
    assert dict(model_defaults.CONFIG_INIT_ADDITIONAL_MODELS["claude_code"]) == {
        "opus": model_defaults.ModelPreset(
            "claude_code",
            "claude-opus-5-6",
            200_000,
            display_name="Claude Opus 5.6",
        ),
        "haiku": model_defaults.ModelPreset(
            "claude_code",
            "claude-haiku-5-5",
            200_000,
            display_name="Claude Haiku 5.5",
        ),
    }
    assert model_defaults.CONFIG_INIT_HELPER_MODELS["claude_code"] == "haiku"
    assert dict(model_defaults.CONFIG_INIT_ADDITIONAL_MODELS["codex"])["luna"].to_config_dict() == {
        "provider": "codex",
        "id": "gpt-6-luna",
        "display_name": "Luna",
        "context_window": 258_000,
        "extra_kwargs": {"reasoning_effort": "low"},
    }
    assert openai_alternatives == {
        "openai_sol": model_defaults.ModelPreset("openai", "gpt-6.2-sol", 1_050_000),
        "openai_luna": model_defaults.ModelPreset("openai", "gpt-6-luna", 1_050_000),
    }
    assert model_defaults._SAAS_MODEL_PRESETS["sol"] == model_defaults.ModelPreset(
        "openrouter",
        "openai/gpt-6.2-sol",
        1_050_000,
    )
    assert model_defaults._SAAS_MODEL_PRESETS["luna"] == model_defaults.ModelPreset(
        "openrouter",
        "openai/gpt-6-luna",
        1_050_000,
    )


def test_glm_presets_use_current_generation() -> None:
    """GLM presets should track the current GLM generation on OpenRouter."""
    openrouter_alternatives = dict(model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["openrouter"])

    assert model_defaults._SAAS_MODEL_PRESETS["glm"].id == "z-ai/glm-5.4"
    assert openrouter_alternatives["glm"].id == "z-ai/glm-5.4"


def test_config_init_openrouter_alternatives_cover_saas_openrouter_models() -> None:
    """Config init should comment every non-default OpenRouter model alias we expose elsewhere."""
    openrouter_saas_aliases = {
        name
        for name, preset in model_defaults._SAAS_MODEL_PRESETS.items()
        if preset.provider == "openrouter" and name not in {"default", "sonnet"}
    }
    openrouter_alternative_aliases = {
        name for name, _preset in model_defaults.CONFIG_INIT_MODEL_ALTERNATIVES["openrouter"]
    }

    assert openrouter_alternative_aliases == openrouter_saas_aliases


@pytest.mark.parametrize(
    ("model_id", "rejects"),
    [
        ("claude-sonnet-5-6", True),
        ("anthropic.claude-opus-5-5", True),
        ("anthropic/claude-fable-5.1", True),
        ("anthropic/claude-fable-5.2@preset/review", True),
        ("anthropic/claude-opus-4.5@preset/claude-opus-5-6", False),
        ("anthropic/claude-fable-5.2@preset/claude-opus-4-5", True),
        ("@preset/review", False),
        ("Claude-Opus-5-6", True),
        ("claude-sonnet-4-5", False),
        ("claude-opus-4-7", True),
        ("anthropic/claude-opus-4.8", True),
        ("claude-opus-4-6", False),
        ("claude-opus-4-6[1m]", False),
        ("claude-opus-4-7foo", False),
        ("claude-mythos-preview", True),
        ("claude-haiku-5-5", True),
        ("anthropic.claude-haiku-5-5", True),
        ("anthropic/claude-haiku-5.5", True),
        ("claude-haiku-4-5", False),
        ("claude-haiku-5-5@20261001", True),
        ("us.anthropic.claude-opus-4-7-v1:0", True),
        ("claude-opus-5-6-20261001", True),
        ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", False),
        ("databricks-claude-sonnet-5-6", True),
        ("anthropic/claude-fable-5.9", True),
        ("claude-opus-6-0", True),
        ("claude-nova-5-0", True),
        ("foreign/claude-fable-5.9", True),
        ("foreign/llama-3", False),
        ("anthropic/not-claude", False),
        ("vertex_ai/claude-opus-4-7@20260101", True),
        ("azure_ai/claude-sonnet-5-6", True),
        ("litellm_proxy/claude-sonnet-5-6", True),
        ("arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0", False),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-5-5-v1:0", True),
        ("arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/claude-sonnet-5-6", False),
    ],
)
def test_claude_sampling_rule_reads_the_model_behind_any_route_spelling(model_id: str, *, rejects: bool) -> None:
    """Direct, dated, Vertex, Bedrock, and gateway ids name the same generation, in any letter case."""
    assert model_defaults.claude_rejects_sampling_controls(model_id) is rejects


@pytest.mark.parametrize(
    ("model_id", "rejects"),
    [
        ("gpt-6-luna", True),
        ("openai/gpt-7", True),
        ("gpt-6.1-sol", True),
        ("gpt-5-mini", True),
        ("gpt-5.5", True),
        ("gpt-5-2025-08-07", True),
        ("GPT-6-Astra", True),
        ("gpt-6.3-astra", True),
        ("openai/gpt-6-luna", True),
        ("openai/gpt-6.2-sol@preset/review", True),
        ("OpenAI/GPT-6.2-sol@PRESET/review", True),
        ("@preset/review", False),
        ("OpenAI/GPT-5.4-mini", True),
        ("azure/gpt-5.6-terra", True),
        ("gpt-6.2_sol", True),
        ("azure/gpt-5_mini", True),
        ("gpt-5.4foo", False),
        ("gpt-4.1", False),
        ("o3-mini", False),
        ("openai/gpt-4o", False),
        ("anthropic/claude-sonnet-5.6", False),
        ("my-gpt-6-proxy", False),
    ],
)
def test_openai_sampling_rule_reads_the_model_behind_a_gateway_prefix(model_id: str, *, rejects: bool) -> None:
    """GPT-5 and GPT-6 ids match directly or behind a gateway prefix, in any letter case, and only at the start."""
    assert model_defaults.openai_rejects_sampling_controls(model_id) is rejects

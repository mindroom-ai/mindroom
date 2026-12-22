"""Focused tests for shared config validation helpers."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from pydantic import BaseModel, ValidationError
from structlog.testing import capture_logs

from mindroom.agent_policy import PRIVATE_KNOWLEDGE_BASE_ID_PREFIX
from mindroom.config import judgment_resolution
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.calls import CascadedCallProfile, LiveCallProfile, LiveCustomVoice, RealtimeCallProfile
from mindroom.config.judgment import OpenAIDecisionsJudgmentConfig
from mindroom.config.knowledge import KnowledgeRerankerConfig
from mindroom.config.main import Config, ConfigRuntimeValidationError, config_validation_issues
from mindroom.config.models import DefaultsConfig, EmbedderConfig, ToolConfigEntry, ToolTracePreviewConfig
from mindroom.config.runtime import load_config, validate_config_with_runtime
from mindroom.config.triggers import TriggersConfig
from mindroom.config.validation import duplicate_items, validate_history_limit_choice
from mindroom.config.voice import SpeechServiceConfig, VoiceSTTConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.matrix.state import update_matrix_state
from mindroom.orchestration.config_warnings import warn_about_config_risks
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("tools", "private_per", "paired"),
    [
        (["browser"], "user_agent", True),
        (["browser_mcp", "shell"], "user_agent", True),
        (["browser", "shell"], "user", False),
        (["shell"], "user_agent", False),
    ],
    ids=["browser-only", "mixed-computer", "private-user", "no-browser"],
)
def test_thread_workers_exclude_only_agents_providing_computer(
    tmp_path: Path,
    tools: list[str],
    private_per: str,
    paired: bool,
) -> None:
    """Validate the actual Computer provider, not a deployment flag or the browser toolkit alone."""
    paths = test_runtime_paths(tmp_path)
    paths = replace(
        paths,
        process_env={
            **paths.process_env,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_WORKER_COMPUTER_ENABLED": "true",
        },
    )
    data = {
        "models": {"default": {"provider": "openai", "id": "default-model"}},
        "agents": {
            "code": {
                "display_name": "Code",
                "include_default_tools": False,
                "tools": tools,
                "worker_tools": tools,
                "private": {"per": private_per},
                "thread_workers": True,
            },
        },
    }
    if paired:
        with pytest.raises(ConfigRuntimeValidationError, match=r"agents\.code\.thread_workers.*Computer.*disable"):
            validate_config_with_runtime(data, paths)
    else:
        assert validate_config_with_runtime(data, paths).agents["code"].thread_workers


def test_config_source_rejects_thread_workers_on_scratch_only_kubernetes(tmp_path: Path) -> None:
    """The YAML loader refuses incompatible placement instead of silently offering local tools."""
    paths = test_runtime_paths(tmp_path)
    paths = replace(
        paths,
        process_env={
            **paths.process_env,
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.example.org",
        },
    )
    paths.config_path.write_text(
        "models:\n  default: {provider: openai, id: test}\nagents:\n  code: {display_name: Code, thread_workers: true}\n",
    )
    with pytest.raises(ConfigRuntimeValidationError, match=r"agents\.code\.thread_workers.*scratch-only"):
        load_config(paths)


def test_tool_trace_preview_config_defaults_and_independent_overrides() -> None:
    """Overriding only the total cap does not require lowering the per-value cap."""
    assert DefaultsConfig().tool_trace_preview.model_dump() == {
        "max_arg_value_chars": 2000,
        "max_args_chars": 2500,
        "max_result_chars": 2000,
    }
    config = Config.model_validate({"defaults": {"tool_trace_preview": {"max_args_chars": 7}}})
    limits = config.defaults.tool_trace_preview.to_limits()
    assert (limits.max_arg_value_chars, limits.max_args_chars, limits.max_result_chars) == (2000, 7, 2000)
    custom = ToolTracePreviewConfig(max_arg_value_chars=4, max_args_chars=9, max_result_chars=1).to_limits()
    assert (custom.max_arg_value_chars, custom.max_args_chars, custom.max_result_chars) == (4, 9, 1)


@pytest.mark.parametrize("field", ["max_arg_value_chars", "max_args_chars", "max_result_chars"])
def test_tool_trace_preview_config_rejects_nonpositive_limits(field: str) -> None:
    """Every cap must be positive at load time and on assignment."""
    with pytest.raises(ValidationError, match=field):
        ToolTracePreviewConfig.model_validate({field: 0})
    with pytest.raises(ValidationError, match=field):
        setattr(ToolTracePreviewConfig(), field, 0)


@pytest.mark.parametrize("field", ["max_arg_value_chars", "max_args_chars", "max_result_chars"])
def test_tool_trace_preview_config_validates_the_maximum(field: str) -> None:
    """Every cap reserves room for the redactor's lookahead."""
    maximum = 65_024
    config = ToolTracePreviewConfig.model_validate({field: maximum})
    assert getattr(config, field) == maximum
    with pytest.raises(ValidationError, match=field):
        ToolTracePreviewConfig.model_validate({field: maximum + 1})
    with pytest.raises(ValidationError, match=field):
        setattr(config, field, maximum + 1)


def test_tool_trace_preview_config_rejects_extra_fields() -> None:
    """A misspelled limit is a config error, not a silent default."""
    with pytest.raises(ValidationError, match="max_arg_chars"):
        ToolTracePreviewConfig.model_validate({"max_arg_chars": 3})


def test_duplicate_items_preserves_first_duplicate_encounter_order() -> None:
    """Duplicate reporting should follow the first repeated occurrence."""
    assert duplicate_items(["alpha", "beta", "gamma", "beta", "alpha", "beta"]) == ["beta", "alpha"]


@pytest.mark.parametrize(
    ("compaction_model", "message"),
    [
        (
            "missing",
            "Compaction model references unknown models: agents.code.compaction.model -> missing, "
            "defaults.compaction.model -> missing, teams.ops.compaction.model -> missing",
        ),
        (
            "windowless",
            "Explicit compaction model references require a model with context_window: "
            "agents.code.compaction.model -> windowless, defaults.compaction.model -> windowless, "
            "teams.ops.compaction.model -> windowless",
        ),
    ],
)
def test_compaction_model_reference_errors_list_every_scope_sorted(compaction_model: str, message: str) -> None:
    """Compaction model errors name each scope's reference in sorted order, not authoring order."""
    compaction = {"model": compaction_model}
    data = {
        "models": {
            "default": {"provider": "openai", "id": "default-model", "context_window": 128_000},
            "windowless": {"provider": "openai", "id": "windowless-model"},
        },
        "defaults": {"compaction": compaction},
        "agents": {"code": {"display_name": "Code", "compaction": compaction}},
        "teams": {"ops": {"display_name": "Ops", "role": "Work", "agents": ["code"], "compaction": compaction}},
    }
    with pytest.raises(ValueError, match=re.escape(message)):
        Config.model_validate(data)


@pytest.mark.parametrize(
    ("private_extra", "memory_backend"),
    [
        ({}, "file"),
        ({"template_dir": "./mind_template"}, "none"),
    ],
)
def test_git_backed_private_knowledge_rejects_the_memory_notes_tree(
    private_extra: dict[str, str],
    memory_backend: str,
) -> None:
    """File memory and a private template each reserve the memory notes tree on their own."""
    private = {
        "per": "user",
        "root": "mind_data",
        "knowledge": {"path": "memory/notes", "git": {"repo_url": "https://github.com/example/repo"}},
        **private_extra,
    }
    data = {
        "models": {"default": {"provider": "openai", "id": "default-model"}},
        "agents": {"mind": {"display_name": "Mind", "private": private, "memory_backend": memory_backend}},
    }
    with pytest.raises(ValueError, match=r"git-backed private knowledge at 'memory/notes'.*dedicated subtree"):
        Config.model_validate(data)


def test_unknown_knowledge_base_assignments_are_listed_sorted() -> None:
    """Unknown knowledge base assignments are reported sorted by agent and base ID."""
    data = {
        "models": {"default": {"provider": "openai", "id": "default-model"}},
        "agents": {
            "zed": {"display_name": "Zed", "knowledge_bases": ["notes"]},
            "amy": {"display_name": "Amy", "knowledge_bases": ["wiki", "docs"]},
        },
    }
    with pytest.raises(
        ValueError,
        match=re.escape("Agents reference unknown knowledge bases: amy -> docs, amy -> wiki, zed -> notes"),
    ):
        Config.model_validate(data)


def test_unknown_knowledge_base_lookup_reports_it_is_not_configured() -> None:
    """Looking up a base ID that is neither configured nor a private agent base names that ID."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "default-model"}},
            "agents": {"code": {"display_name": "Code"}},
        },
    )
    for base_id in ("missing", f"{PRIVATE_KNOWLEDGE_BASE_ID_PREFIX}code", f"{PRIVATE_KNOWLEDGE_BASE_ID_PREFIX}ghost"):
        with pytest.raises(ValueError, match=re.escape(f"Knowledge base '{base_id}' is not configured")):
            config.get_knowledge_base_config(base_id)


@pytest.mark.parametrize("matrix_username", ["Jarvis", "jarvis smith", "@jarvis", "jarvis:example.org", ""])
def test_agent_matrix_username_must_be_a_matrix_localpart(matrix_username: str) -> None:
    """An agent's matrix_username is a bare localpart, checked by the rule every requested MindRoom account follows."""
    with pytest.raises(ValidationError, match="matrix_username must be a Matrix localpart"):
        AgentConfig(display_name="Jarvis", matrix_username=matrix_username)


def test_agent_matrix_username_accepts_a_localpart() -> None:
    """A localpart of lowercase letters, digits, and ._=/- is kept as written."""
    assert AgentConfig(display_name="Jarvis", matrix_username="jarvis.home-1").matrix_username == "jarvis.home-1"


def test_history_limit_choice_rejects_both_limits_with_existing_message() -> None:
    """Shared history validation should keep the existing user-facing message."""
    with pytest.raises(ValueError, match="num_history_runs and num_history_messages are mutually exclusive"):
        validate_history_limit_choice(num_history_runs=2, num_history_messages=10)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: ToolConfigEntry(name="shell", initial=True),
            "Tool entry initial=true requires defer=true",
        ),
        (
            lambda: AgentConfig(
                display_name="Code",
                knowledge_bases=["docs", "runbooks", "docs", "runbooks"],
            ),
            "Duplicate knowledge bases are not allowed: docs, runbooks",
        ),
        (
            lambda: TeamConfig(
                display_name="Team",
                role="Work",
                agents=["code", "research", "code", "research"],
            ),
            "Duplicate agents are not allowed in a team: code, research",
        ),
        (
            lambda: AuthorizationConfig(
                aliases={
                    "@alice:example.com": ["@telegram_1:example.com", "@discord_1:example.com"],
                    "@bob:example.com": ["@telegram_1:example.com", "@discord_1:example.com"],
                },
            ),
            "Duplicate bridge aliases are not allowed: @telegram_1:example.com, @discord_1:example.com",
        ),
    ],
)
def test_duplicate_validators_preserve_error_order(factory: object, match: str) -> None:
    """Config duplicate validators should preserve encounter-ordered duplicate names."""
    with pytest.raises(ValueError, match=match):
        factory()


@pytest.mark.parametrize(
    ("model", "required"),
    [
        (EmbedderConfig, {}),
        (KnowledgeRerankerConfig, {"provider": "cohere", "model": "rerank-v3.5"}),
        (OpenAIDecisionsJudgmentConfig, {"provider": "openai_decisions"}),
        (SpeechServiceConfig, {"model": "whisper-1", "api_key": "key"}),
        (VoiceSTTConfig, {"api_key": "key"}),
    ],
)
def test_optional_credential_service_references_are_validated(
    model: type[BaseModel],
    required: dict[str, object],
) -> None:
    """Every optional credentials_service may stay unset, is trimmed, and rejects an invalid service name."""

    def service(value: str | None) -> object:
        return model.model_validate({**required, "credentials_service": value}).model_dump()["credentials_service"]

    assert service(None) is None
    assert service(" ops ") == "ops"
    with pytest.raises(ValidationError, match="Service name can only include"):
        service("bad name")


def test_speech_service_blank_key_and_host_mean_unset() -> None:
    """Blank speech form fields are omitted settings, and a set host is trimmed before its URL check."""
    blank = SpeechServiceConfig.model_validate(
        {"model": "whisper-1", "credentials_service": "openai", "api_key": "  ", "host": " "},
    )
    assert (blank.api_key, blank.host) == (None, None)
    trimmed = SpeechServiceConfig.model_validate({"model": "whisper-1", "api_key": " k ", "host": " http://stt/v1/ "})
    assert (trimmed.api_key, trimmed.host) == ("k", "http://stt/v1")


@pytest.mark.parametrize(("model", "backend"), [(RealtimeCallProfile, "realtime"), (LiveCallProfile, "live")])
def test_required_call_credential_service_references_are_validated(model: type[BaseModel], backend: str) -> None:
    """A call profile's required credentials_service is trimmed and rejects an invalid service name."""

    def service(value: str) -> object:
        profile = {"backend": backend, "model": "m", "voice": "marin", "credentials_service": value}
        return model.model_validate(profile).model_dump()["credentials_service"]

    assert service(" ops ") == "ops"
    with pytest.raises(ValidationError, match="Service name can only include"):
        service("bad name")


@pytest.mark.parametrize(
    "aliases",
    [
        {"@alice:example.com": ["@bridge:example.com"], "@carol:example.com": ["@alice:example.com"]},
        {"@alice:example.com": ["@bob:example.com"], "@bob:example.com": ["@alice:example.com"]},
        {"@alice:example.com": ["@alice:example.com"]},
    ],
    ids=["chain", "cycle", "self-alias"],
)
def test_authorization_aliases_reject_canonical_ids_as_aliases(aliases: dict[str, list[str]]) -> None:
    """Alias resolution must remain idempotent at every authorization boundary."""
    with pytest.raises(ValueError, match="Canonical Matrix user IDs cannot also be bridge aliases"):
        AuthorizationConfig(aliases=aliases)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: DefaultsConfig(num_history_runs=2, num_history_messages=10),
            "num_history_runs and num_history_messages are mutually exclusive",
        ),
        (
            lambda: AgentConfig(display_name="Code", num_history_runs=2, num_history_messages=10),
            "num_history_runs and num_history_messages are mutually exclusive",
        ),
        (
            lambda: TeamConfig(
                display_name="Team",
                role="Work",
                agents=["code"],
                num_history_runs=2,
                num_history_messages=10,
            ),
            "num_history_runs and num_history_messages are mutually exclusive",
        ),
    ],
)
def test_history_limit_validators_preserve_error_message(factory: object, match: str) -> None:
    """Defaults, agents, and teams should reject ambiguous history limits consistently."""
    with pytest.raises(ValueError, match=match):
        factory()


@pytest.mark.parametrize(
    ("authored", "message"),
    [
        ({"mode": "broadcast"}, "Input should be 'coordinate' or 'collaborate'"),
        ({"instructions": ["Be brief."]}, "Extra inputs are not permitted"),
    ],
    ids=["unknown-mode", "misplaced-key"],
)
def test_a_team_entry_with_an_unknown_mode_or_key_fails_naming_it(authored: dict[str, object], message: str) -> None:
    """An invalid mode or a key a team does not have fails at load, naming the key, instead of running collaborate."""
    with pytest.raises(ValueError, match=message) as raised:
        TeamConfig.model_validate({"display_name": "Team", "role": "Work", "agents": ["code"], **authored})
    assert next(iter(authored)) in str(raised.value)


@pytest.mark.parametrize(
    ("data", "expected_message"),
    [
        (
            {
                "agents": {"one": {"display_name": "One", "rooms": ["voice"]}},
                "calls": {
                    "enabled": True,
                    "profiles": {
                        "voice": {
                            "backend": "realtime",
                            "model": "gpt-realtime",
                            "credentials_service": "openai",
                            "voice": "marin",
                        },
                    },
                    "agents": {"ghost": "voice"},
                },
            },
            "calls.agents references unknown agent(s): ghost",
        ),
        (
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "agents": {"one": {"display_name": "One", "model": "ghost"}},
            },
            "Unknown model for agents.one.model: 'ghost'. Configured models: default",
        ),
    ],
    ids=["model-validator", "runtime-validation"],
)
def test_whole_config_issues_report_config_location_without_pydantic_prefix(
    tmp_path: Path,
    data: dict[str, object],
    expected_message: str,
) -> None:
    """Whole-config ValidationError and ConfigRuntimeValidationError both report at `config` without Pydantic's prefix."""
    with pytest.raises(ValueError, match="ghost") as raised:
        validate_config_with_runtime(data, test_runtime_paths(tmp_path))

    assert config_validation_issues(raised.value) == [(("config",), expected_message)]


_OUTSIDE_ALIAS = "#ideas:example.org"
_FILE_MEMORY_AGENT = {"display_name": "General", "rooms": ["lobby"], "memory_backend": "file"}
_MODELS = {"default": {"provider": "openai", "id": "test-model"}}


@pytest.mark.parametrize(
    ("authored", "location", "room"),
    [
        (
            {"agents": {"general": {"display_name": "General", "rooms": [_OUTSIDE_ALIAS]}}},
            "agents.general.rooms",
            _OUTSIDE_ALIAS,
        ),
        (
            {
                "agents": {"code": {"display_name": "Code", "rooms": ["lobby"]}},
                "teams": {
                    "ops": {"display_name": "Ops", "role": "Work", "agents": ["code"], "rooms": [_OUTSIDE_ALIAS]},
                },
            },
            "teams.ops.rooms",
            _OUTSIDE_ALIAS,
        ),
        (
            {"rooms": {_OUTSIDE_ALIAS: {}}, "agents": {"general": _FILE_MEMORY_AGENT}},
            "rooms",
            _OUTSIDE_ALIAS,
        ),
        (
            {"agents": {"general": {**_FILE_MEMORY_AGENT, "room_thread_modes": {_OUTSIDE_ALIAS: "room"}}}},
            "agents.general.room_thread_modes",
            _OUTSIDE_ALIAS,
        ),
        (
            {
                "agents": {
                    "general": {
                        **_FILE_MEMORY_AGENT,
                        "automations": [{"name": "prompt_curation", "room": _OUTSIDE_ALIAS}],
                    },
                },
            },
            "agents.general.automations.prompt_curation.room",
            _OUTSIDE_ALIAS,
        ),
        (
            {
                "defaults": {"automations": [{"name": "prompt_curation", "room": "ideas"}]},
                "agents": {"general": _FILE_MEMORY_AGENT},
            },
            "defaults.automations.prompt_curation.room",
            "ideas",
        ),
        (
            {"agents": {"general": _FILE_MEMORY_AGENT}, "room_models": {"lobbby": "default"}},
            "room_models",
            "lobbby",
        ),
        (
            {"agents": {"general": _FILE_MEMORY_AGENT}, "room_thread_summary_models": {_OUTSIDE_ALIAS: "default"}},
            "room_thread_summary_models",
            _OUTSIDE_ALIAS,
        ),
    ],
    ids=[
        "agent-rooms",
        "team-rooms",
        "top-level-rooms",
        "room-thread-modes",
        "agent-automation",
        "unlisted-key",
        "room-models",
        "room-thread-summary-models",
    ],
)
def test_a_room_reference_that_names_no_room_fails_naming_where(
    tmp_path: Path,
    authored: dict[str, object],
    location: str,
    room: str,
) -> None:
    """An outside alias or an unlisted key resolves to no room at runtime, so loading the config names it."""
    with pytest.raises(ValueError, match="room ID") as raised:
        validate_config_with_runtime({**authored, "models": _MODELS}, test_runtime_paths(tmp_path))

    assert config_validation_issues(raised.value) == [
        (
            ("config",),
            "Each room reference must be a room key MindRoom manages, that room's full alias, or a ! room ID: "
            f"{location} -> {room}",
        ),
    ]


@pytest.mark.parametrize(
    ("namespace", "alias", "valid"),
    [
        ("", "#lobby:localhost", True),
        ("team1", "#lobby_team1:localhost", True),
        ("team1", "#lobby:localhost", False),
        ("", "#lobby:example.org", False),
    ],
    ids=["plain", "namespaced", "namespace-missing", "other-server"],
)
def test_only_the_exact_alias_mindroom_creates_for_a_room_key_names_that_room(
    tmp_path: Path,
    namespace: str,
    alias: str,
    *,
    valid: bool,
) -> None:
    """The full alias of a configured room key stays valid; the same localpart on another server or namespace does not."""
    runtime_paths = test_runtime_paths(tmp_path)
    runtime_paths = resolve_runtime_paths(
        config_path=runtime_paths.config_path,
        storage_path=runtime_paths.storage_root,
        process_env={**runtime_paths.process_env, "MINDROOM_NAMESPACE": namespace},
    )
    authored = {
        "models": _MODELS,
        "agents": {
            "one": {"display_name": "One", "rooms": ["lobby"]},
            "two": {
                "display_name": "Two",
                "rooms": [alias],
                "memory_backend": "file",
                "room_thread_modes": {alias: "room"},
                "automations": [{"name": "prompt_curation", "room": alias}],
            },
        },
    }
    if valid:
        assert validate_config_with_runtime(authored, runtime_paths).agents["two"].rooms == [alias]
    else:
        with pytest.raises(ValueError, match=re.escape(f"agents.two.rooms -> {alias}")):
            validate_config_with_runtime(authored, runtime_paths)


def test_room_model_maps_accept_rooms_and_summary_models_accept_entities(tmp_path: Path) -> None:
    """Model maps take a room key, its full alias, or a ! room ID, and summary models also take an agent or team."""
    rooms = {"lobby": "default", "#lobby:localhost": "default", "!outside:example.org": "default"}
    authored = {
        "models": _MODELS,
        "agents": {"general": _FILE_MEMORY_AGENT},
        "teams": {"crew": {"display_name": "Crew", "role": "Work", "agents": ["general"]}},
        "room_models": rooms,
        "room_thread_summary_models": {**rooms, "general": "default", "crew": "default"},
    }

    config = validate_config_with_runtime(authored, test_runtime_paths(tmp_path))

    assert config.room_models == rooms


def test_a_room_mindroom_recorded_keeps_its_alias_and_key_after_its_key_leaves_the_config(tmp_path: Path) -> None:
    """MindRoom's record still maps a room it created, so its alias and key keep naming it once no entity lists the key."""
    runtime_paths = test_runtime_paths(tmp_path)
    update_matrix_state(
        runtime_paths,
        lambda state: state.add_room("lobby", "!lobby:localhost", "#lobby:localhost", "Lobby"),
    )
    authored = {
        "models": _MODELS,
        "agents": {
            "general": {
                **_FILE_MEMORY_AGENT,
                "rooms": ["#lobby:localhost"],
                "room_thread_modes": {"lobby": "room"},
            },
        },
    }

    assert validate_config_with_runtime(authored, runtime_paths).agents["general"].rooms == ["#lobby:localhost"]


def test_knowledge_reranker_key_still_loads() -> None:
    """A config that still names the reranker `knowledge_reranker` loads it as `reranker`, and a save renames it."""
    config = Config.model_validate({"knowledge_reranker": {"provider": "cohere", "model": "rerank-v3.5"}})

    assert config.reranker == KnowledgeRerankerConfig(provider="cohere", model="rerank-v3.5")
    assert config.reranker.threshold == 0.5
    dumped = config.model_dump(exclude_unset=True)
    assert "knowledge_reranker" not in dumped
    assert dumped["reranker"] == {"provider": "cohere", "model": "rerank-v3.5"}


def test_both_reranker_keys_rejected() -> None:
    """Setting both the retired and the current reranker key fails, naming both."""
    reranker = {"provider": "cohere", "model": "rerank-v3.5"}

    with pytest.raises(ValidationError, match=r"'knowledge_reranker'.*'reranker'"):
        Config.model_validate({"knowledge_reranker": reranker, "reranker": reranker})


def test_external_trigger_policy_key_still_loads() -> None:
    """A config using the legacy trigger key loads it and saves it under the new name."""
    config = Config.model_validate({"external_trigger_policy": {"enabled": False}})

    assert config.triggers == TriggersConfig(enabled=False)
    dumped = config.model_dump(exclude_unset=True)
    assert "external_trigger_policy" not in dumped
    assert dumped["triggers"] == {"enabled": False}
    assert config.authored_model_dump()["triggers"] == {"enabled": False}


def test_null_external_trigger_policy_loads_defaults() -> None:
    """A null legacy trigger section uses the same defaults as an omitted section."""
    config = Config.model_validate({"external_trigger_policy": None})

    assert config.triggers == TriggersConfig()


def test_both_trigger_keys_rejected() -> None:
    """Setting both the retired and the current trigger key fails, naming both."""
    with pytest.raises(ValidationError, match=r"'external_trigger_policy'.*'triggers'"):
        Config.model_validate({"external_trigger_policy": {"enabled": False}, "triggers": {"enabled": True}})


@pytest.mark.parametrize("speed", [None, 0.25, 1, 1.0, 1.5])
def test_realtime_and_live_call_profiles_accept_valid_speed(speed: float | None) -> None:
    """Realtime and Live profiles accept valid numeric speeds and report their 0.25..1.5 bounds."""
    realtime = RealtimeCallProfile(
        backend="realtime",
        model="gpt-realtime-2.1",
        credentials_service="openai",
        voice="marin",
        speed=speed,
    )
    live = LiveCallProfile(
        backend="live",
        model="gpt-live-1.1",
        credentials_service="openai",
        voice="marin",
        speed=speed,
    )
    expected = float(speed) if speed is not None else None
    assert realtime.speed == expected
    assert live.speed == expected
    assert realtime.speaking_rate_bounds == (0.25, 1.5)
    assert live.speaking_rate_bounds == (0.25, 1.5)


@pytest.mark.parametrize(
    "bad_speed",
    [0.24, 1.51, True, False, float("nan"), float("inf"), float("-inf"), "nan", "inf"],
)
def test_realtime_and_live_call_profiles_reject_invalid_speed(bad_speed: object) -> None:
    """Realtime and Live profiles reject booleans, non-finite floats, and out-of-range speeds."""
    for model_cls, payload in (
        (
            RealtimeCallProfile,
            {
                "backend": "realtime",
                "model": "gpt-realtime-2.1",
                "credentials_service": "openai",
                "voice": "marin",
                "speed": bad_speed,
            },
        ),
        (
            LiveCallProfile,
            {
                "backend": "live",
                "model": "gpt-live-1.1",
                "credentials_service": "openai",
                "voice": "marin",
                "speed": bad_speed,
            },
        ),
    ):
        with pytest.raises(ValidationError):
            model_cls.model_validate(payload)


@pytest.mark.parametrize(
    ("model", "options", "expected"),
    [
        ("gpt-live-1.2", {}, False),
        ("gpt-live-1.2", {"native_video": True}, True),
        ("gpt-live-1.1", {"native_video": False}, False),
    ],
)
def test_live_call_profile_native_video_opt_in(model: str, options: dict[str, bool], expected: bool) -> None:
    """Native video requires explicit opt-in; voice-only profiles still accept other models."""
    profile = LiveCallProfile.model_validate(
        {"backend": "live", "model": model, "voice": "marin", "credentials_service": "openai", **options},
    )
    assert profile.native_video is expected


@pytest.mark.parametrize("model", ["gpt-live-1.1", "gpt-live-1.2-preview", "gpt-live-1.2 "])
def test_live_call_profile_rejects_native_video_for_other_models(model: str) -> None:
    """The verified native video model must match exactly, without aliases or normalization."""
    with pytest.raises(ValidationError, match=r"native_video requires model gpt-live-1\.2"):
        LiveCallProfile(backend="live", model=model, voice="marin", credentials_service="openai", native_video=True)


def test_live_call_profile_rejects_coerced_native_video_opt_in() -> None:
    """A string does not count as explicit native video opt-in."""
    with pytest.raises(ValidationError, match="valid boolean"):
        LiveCallProfile.model_validate(
            {
                "backend": "live",
                "model": "gpt-live-1.2",
                "voice": "marin",
                "credentials_service": "openai",
                "native_video": "true",
            },
        )


def test_live_call_profile_custom_voice_validation() -> None:
    """Live profiles accept strict custom voice references alongside built-in voice names."""
    profile = LiveCallProfile.model_validate(
        {
            "backend": "live",
            "model": "gpt-live-1.1",
            "credentials_service": "openai",
            "voice": {"id": "  voice_custom_123  "},
        },
    )
    assert profile.voice == LiveCustomVoice(id="voice_custom_123")
    assert profile.voice.model_dump() == {"id": "voice_custom_123"}

    for bad_voice in ({"id": "   "}, {"id": "voice_1", "extra": True}, {}):
        with pytest.raises(ValidationError):
            LiveCallProfile.model_validate(
                {
                    "backend": "live",
                    "model": "gpt-live-1.1",
                    "credentials_service": "openai",
                    "voice": bad_voice,
                },
            )


def test_cascaded_call_profile_speed_validation_and_bounds() -> None:
    """Cascaded profiles enforce vendor bounds, reject duplicate speed config, and validate realtime TTS extra_kwargs."""
    stt = SpeechServiceConfig(provider="openai", model="gpt-transcribe", credentials_service="openai")
    speech_tts = SpeechServiceConfig(provider="openai", model="tts-1", credentials_service="openai")
    realtime_tts = SpeechServiceConfig(provider="openai", model="gpt-realtime-2.1-mini", credentials_service="openai")

    fast = CascadedCallProfile(backend="cascaded", stt=stt, tts=speech_tts, speed=4.0)
    assert fast.speed == 4.0
    assert fast.speaking_rate_bounds == (0.25, 4.0)

    rt_profile = CascadedCallProfile(backend="cascaded", stt=stt, tts=realtime_tts, speed=1.5)
    assert rt_profile.speed == 1.5
    assert rt_profile.speaking_rate_bounds == (0.25, 1.5)

    rt_extra = CascadedCallProfile(
        backend="cascaded",
        stt=stt,
        tts=SpeechServiceConfig(
            provider="openai",
            model="gpt-realtime-2.1-mini",
            credentials_service="openai",
            extra_kwargs={"voice": "ash", "speed": 1.25},
        ),
    )
    assert rt_extra.tts.extra_kwargs["speed"] == 1.25

    with pytest.raises(ValidationError, match="not both"):
        CascadedCallProfile(
            backend="cascaded",
            stt=stt,
            tts=SpeechServiceConfig(
                provider="openai",
                model="tts-1",
                credentials_service="openai",
                extra_kwargs={"speed": 1.2},
            ),
            speed=1.2,
        )

    for bad_speed in (0.24, 4.01, True, False, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            CascadedCallProfile.model_validate(
                {"backend": "cascaded", "stt": stt.model_dump(), "tts": speech_tts.model_dump(), "speed": bad_speed},
            )

    with pytest.raises(ValidationError, match="gpt-realtime TTS speed"):
        CascadedCallProfile(backend="cascaded", stt=stt, tts=realtime_tts, speed=1.6)

    for bad_extra in (0.24, 1.6, True, False, float("nan"), float("inf"), "1.2", None):
        with pytest.raises(ValidationError, match=r"gpt-realtime TTS extra_kwargs\.speed"):
            CascadedCallProfile(
                backend="cascaded",
                stt=stt,
                tts=SpeechServiceConfig(
                    provider="openai",
                    model="gpt-realtime-2.1-mini",
                    credentials_service="openai",
                    extra_kwargs={"speed": bad_extra},
                ),
            )


@pytest.mark.parametrize("judgments", [None, {}])
def test_empty_judgment_registry_is_not_authored(judgments: dict[str, object] | None) -> None:
    """Empty and YAML null registries both resolve no default and disappear when saving."""
    config = Config.model_validate({"judgments": judgments})
    assert config.judgments == {}
    assert judgment_resolution.router_judgment(config) is None
    assert "judgments" not in config.authored_model_dump()


@pytest.mark.parametrize("alias", ["", " \t", "disabled"])
def test_judgment_registry_rejects_blank_and_reserved_keys(alias: str) -> None:
    """The opt-out sentinel and blank aliases cannot name backends."""
    with pytest.raises(ValidationError, match="Invalid judgments key"):
        Config.model_validate({"judgments": {alias: {"provider": "typesafe"}}})


@pytest.mark.parametrize(
    ("backend", "error"),
    [
        ({"provider": "llm", "model": "missing"}, r"judgments\.unused\.model"),
        ({"provider": "typesafe", "threshold": 0.6}, "threshold"),
    ],
)
def test_judgment_registry_validates_unused_backend_plumbing(backend: dict[str, object], error: str) -> None:
    """Even unused backends must be valid; thresholds belong to the callers."""
    with pytest.raises(ValidationError, match=error):
        Config.model_validate({"judgments": {"unused": backend}})


@pytest.mark.parametrize(
    ("payload", "site"),
    [
        ({"router": {"judgment": "missing"}}, "router"),
        ({"defaults": {"participation": {"enabled": False, "judgment": "missing"}}}, "defaults.participation"),
        (
            {"agents": {"code": {"display_name": "Code", "mid_turn": {"enabled": False, "judgment": "missing"}}}},
            "agents.code.mid_turn",
        ),
        (
            {"agents": {"code": {"display_name": "Code", "cold_cache": {"enabled": False, "judgment": "missing"}}}},
            "agents.code.cold_cache",
        ),
        (
            {"personal_agents": {"mind": {"agent": {"display_name": "Mind", "contacts": {"judgment": "missing"}}}}},
            "personal_agents.mind.agent.contacts",
        ),
    ],
)
def test_unknown_authored_judgment_is_rejected_even_when_inactive(payload: dict[str, object], site: str) -> None:
    """A default backend does not hide an unknown alias, including in a disabled feature or unused template."""
    with pytest.raises(ValidationError, match=re.escape(f"{site}.judgment references unknown judgment 'missing'")):
        Config.model_validate({**payload, "judgments": {"default": {"provider": "typesafe"}}})


@pytest.mark.parametrize(
    ("defaults", "agent", "site"),
    [({}, {"mid_turn": {}}, "agents.code.mid_turn"), ({"mid_turn": {}}, {}, "defaults.mid_turn")],
)
def test_active_mid_turn_requires_a_backend(
    defaults: dict[str, object],
    agent: dict[str, object],
    site: str,
) -> None:
    """A registry with only unrelated backends is not enough to activate mid-turn decisions."""
    with pytest.raises(ValidationError, match=re.escape(f"{site} needs mid_turn.judgment or judgments.default")):
        Config.model_validate(
            {
                "defaults": defaults,
                "agents": {"code": {"display_name": "Code", **agent}},
                "judgments": {"unrelated": {"provider": "typesafe"}},
            },
        )
    with pytest.raises(ValidationError, match="Use enabled: false to disable mid_turn"):
        Config.model_validate({"defaults": {"mid_turn": {"enabled": False, "judgment": "disabled"}}})


def test_feature_defaults_merge_authored_values_and_round_trip() -> None:
    """Partial overrides preserve defaults, explicit nulls clear them, and the authored form is unchanged."""
    payload = {
        "models": {"cheap": {"provider": "openai", "id": "cheap-model"}},
        "judgments": {"default": {"provider": "typesafe"}, "named": {"provider": "openai_decisions"}},
        "defaults": {
            "cheap_model": "cheap",
            "participation": {"threshold": 0.7, "judgment": "named", "decline_reaction": "👍"},
            "mid_turn": {"threshold": 0.91, "judgment": "named", "defer_reaction": "👀"},
            "cold_cache": {"threshold": 0.85, "judgment": "named", "idle_seconds": 30},
        },
        "agents": {
            "ordinary": {"display_name": "Ordinary"},
            "tuned": {
                "display_name": "Tuned",
                "participation": {"instructions": "Only if asked", "decline_reaction": None},
                "mid_turn": {"judgment": None, "defer_reaction": None},
                "cold_cache": {"idle_seconds": None, "threshold": 0.9},
            },
            "out": {
                "display_name": "Out",
                "participation": {"enabled": False},
                "mid_turn": {"enabled": False},
                "cold_cache": {"enabled": False},
            },
        },
    }
    authored = Config.model_validate(payload).authored_model_dump()
    assert authored == payload
    config = Config.model_validate(authored)
    assert judgment_resolution.participation(config, "ordinary") == config.defaults.participation
    assert judgment_resolution.mid_turn(config, "ordinary") == config.defaults.mid_turn
    assert judgment_resolution.cold_cache(config, "ordinary") == (config.defaults.cold_cache, "cheap")

    participation = judgment_resolution.participation(config, "tuned")
    assert participation is not None
    assert participation.model_dump() == {
        "enabled": True,
        "debounce_seconds": 3.0,
        "instructions": "Only if asked",
        "decline_reaction": None,
        "judgment": "named",
        "threshold": 0.7,
    }
    assert judgment_resolution.participation_judgment(config, participation) is config.judgments["named"]
    mid_turn = judgment_resolution.mid_turn(config, "tuned")
    assert mid_turn is not None
    assert (mid_turn.defer_reaction, mid_turn.judgment, mid_turn.threshold) == (None, None, 0.91)
    assert judgment_resolution.mid_turn_judgment(config, mid_turn) is config.judgments["default"]
    cold_cache = judgment_resolution.cold_cache(config, "tuned")
    assert cold_cache is not None
    cold_settings, cheap = cold_cache
    assert (cold_settings.idle_seconds, cold_settings.threshold, cheap) == (None, 0.9, "cheap")
    assert judgment_resolution.cold_cache_judgment(config, cold_settings, cheap) is config.judgments["named"]

    assert judgment_resolution.participation(config, "out") is None
    assert judgment_resolution.mid_turn(config, "out") is None
    assert judgment_resolution.cold_cache(config, "out") is None


@pytest.mark.parametrize("feature_defaults", [None, {"enabled": False, "threshold": 0.63}])
def test_agent_sections_opt_in_when_feature_defaults_are_off(feature_defaults: dict[str, object] | None) -> None:
    """Both an empty block and a field-only override enable a feature without an active default."""
    config = Config.model_validate(
        {
            "models": {"cheap": {"provider": "openai", "id": "cheap-model"}},
            "judgments": {"default": {"provider": "typesafe"}},
            "defaults": {
                "cheap_model": "cheap",
                **dict.fromkeys(("participation", "mid_turn", "cold_cache"), feature_defaults),
            },
            "agents": {
                "ordinary": {"display_name": "Ordinary"},
                "opt_in": {
                    "display_name": "Opt In",
                    "participation": {},
                    "mid_turn": {"instructions": "Urgent only"},
                    "cold_cache": {},
                },
            },
        },
    )
    assert judgment_resolution.participation(config, "ordinary") is None
    assert judgment_resolution.mid_turn(config, "ordinary") is None
    assert judgment_resolution.cold_cache(config, "ordinary") is None
    participation = judgment_resolution.participation(config, "opt_in")
    mid_turn = judgment_resolution.mid_turn(config, "opt_in")
    cold_cache = judgment_resolution.cold_cache(config, "opt_in")
    assert participation is not None
    assert participation.threshold == (0.5 if feature_defaults is None else 0.63)
    assert mid_turn is not None
    assert mid_turn.instructions == "Urgent only"
    assert cold_cache is not None
    assert cold_cache[0].threshold == (0.8 if feature_defaults is None else 0.63)


def test_inherited_cold_cache_skips_agents_without_a_compatible_cheap_model(tmp_path: Path) -> None:
    """Inheritance skips ineligible agents, while an explicit cold-cache block still fails validation."""
    payload = {
        "models": {
            "default": {"provider": "openai", "id": "large-model", "context_window": 120_000},
            "cheap": {"provider": "openai", "id": "cheap-model", "context_window": 80_000},
        },
        "defaults": {"cheap_model": "cheap", "cold_cache": {}},
        "agents": {
            "large": {"display_name": "Large"},
            "same": {"display_name": "Already cheap", "model": "cheap"},
            "out": {"display_name": "Out", "cold_cache": {"enabled": False}},
        },
    }
    config = Config.model_validate(payload)
    assert all(judgment_resolution.cold_cache(config, name) is None for name in config.agents)
    with capture_logs() as logs:
        warn_about_config_risks(config, test_runtime_paths(tmp_path))
    skips = {log["agent"]: log["reason"] for log in logs if "inherited defaults.cold_cache" in log["event"]}
    assert skips.keys() == {"large", "same"}
    assert "needs a context window" in skips["large"]
    assert "must differ" in skips["same"]

    for agent in ({"display_name": "Large", "cold_cache": {}}, {"display_name": "Large", "cheap_model": "cheap"}):
        with pytest.raises(ValidationError, match="needs a context window"):
            Config.model_validate({**payload, "agents": {"large": agent}})


def test_warns_once_when_defaults_cold_cache_has_no_cheap_model(tmp_path: Path) -> None:
    """An inactive deployment-wide default earns one warning, not a warning per agent."""
    config = Config.model_validate(
        {
            "defaults": {"cold_cache": {}},
            "agents": {"one": {"display_name": "One"}, "two": {"display_name": "Two"}},
        },
    )
    with capture_logs() as logs:
        warn_about_config_risks(config, test_runtime_paths(tmp_path))
    assert [log["event"] for log in logs if "defaults.cold_cache" in log["event"]] == [
        "defaults.cold_cache is inactive without a cheap_model",
    ]


def test_contacts_without_a_judgment_warn_without_logging_rules(tmp_path: Path) -> None:
    """A configured default or an explicit opt-out silences the warning; rule text is never logged."""
    rules = ["Private rule text"]
    payload = {
        "agents": {
            "unguarded": {"display_name": "Unguarded", "contacts": {"rules": rules}},
            "opt_out": {"display_name": "Opt Out", "contacts": {"rules": rules, "judgment": "disabled"}},
            "no_rules": {"display_name": "No Rules", "contacts": {}},
        },
    }
    paths = test_runtime_paths(tmp_path)
    with capture_logs() as logs:
        warn_about_config_risks(Config.model_validate(payload), paths)
    warnings = [log for log in logs if "outgoing contact messages" in log["event"]]
    assert [warning["agent"] for warning in warnings] == ["unguarded"]
    assert "judgment: disabled" in warnings[0]["event"]
    assert rules[0] not in repr(logs)

    with capture_logs() as logs:
        warn_about_config_risks(
            Config.model_validate({**payload, "judgments": {"default": {"provider": "typesafe"}}}),
            paths,
        )
    assert not any("outgoing contact messages" in log["event"] for log in logs)

"""AI policy schema, allowlist semantics, and denial reporting."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError
from structlog.testing import capture_logs

from mindroom.ai_policy import (
    AIPolicyError,
    _model_tags,
    _reset_reported_blocks,
    allowed_tags,
    check_tags_allowed,
    check_tool_allowed,
    require_tags_allowed,
)
from mindroom.config.ai_policy import AI_PURPOSES, AIPolicyConfig, AITags
from mindroom.config.calls import CascadedCallProfile, LiveCallProfile, RealtimeCallProfile
from mindroom.config.judgment import LLMJudgmentConfig, OpenAIDecisionsJudgmentConfig
from mindroom.config.knowledge import RerankerConfig
from mindroom.config.main import Config
from mindroom.config.memory import MemoryConfig
from mindroom.config.models import ModelConfig
from mindroom.config.voice import SpeechServiceConfig
from mindroom.config.worker_projection import worker_config_data


@pytest.mark.parametrize(
    "tags",
    [["any"], [" "], ["UPPER"], ["lo cal"], ["*"], ["-local"], ["a" * 65], ["local", " local "]],
)
def test_invalid_tags(tags: list[str]) -> None:
    """Reject malformed, reserved or duplicate tags, including duplicates after trimming."""
    with pytest.raises(ValidationError):
        TypeAdapter(AITags).validate_python(tags)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"default": "any"},
        {"default": ["any"]},
        {"default": [], "purposes": {"compaction": []}},
        {"default": [], "tool_tags": {"file": [], "coding": []}},
    ],
)
def test_invalid_policy(payload: dict[str, object]) -> None:
    """Do not silently accept absent defaults, unknown purposes or colliding tool tags."""
    with pytest.raises(ValidationError):
        Config.model_validate({"ai_policy": payload})


def test_destination_fields_and_inheritance() -> None:
    """All configured destinations carry validated tags; aliases cannot override inherited tags."""
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "openai",
                    "id": "test-model",
                    "tags": [" eu-zdr ", "a" * 64],
                    "reasoning": {"levels": ["low", "high"], "default": "low"},
                },
            },
        },
    )
    assert (
        _model_tags(config.models, "default@high") == tuple(config.models["default@high"].tags) == ("eu-zdr", "a" * 64)
    )
    assert ModelConfig(provider="openai", id="test-model").tags == []
    memory = MemoryConfig.model_validate({"embedder": {"tags": ["local"]}, "llm": {"tags": ["local"]}})
    assert memory.llm is not None
    assert memory.embedder.tags == memory.llm.tags == ["local"]
    assert all(
        TypeAdapter(RerankerConfig)
        .validate_python(
            {"provider": backend, "tags": ["local"], **({"model": "test"} if backend == "cohere" else {})},
        )
        .tags
        == ["local"]
        for backend in ("cohere", "typesafe", "openai_decisions")
    )
    assert OpenAIDecisionsJudgmentConfig(provider="openai_decisions").tags == []
    assert SpeechServiceConfig(model="test", credentials_service="openai", tags=["local"]).tags == ["local"]
    for backend, profile in (("realtime", RealtimeCallProfile), ("live", LiveCallProfile)):
        assert profile.model_validate(
            {"backend": backend, "model": "test", "voice": "test", "credentials_service": "openai", "tags": ["local"]},
        ).tags == ["local"]
    assert "tags" not in CascadedCallProfile.model_fields
    with pytest.raises(ValidationError, match="tags"):
        LLMJudgmentConfig.model_validate({"provider": "llm", "model": "default", "tags": ["local"]})


def test_workflows_and_scope() -> None:
    """Check every purpose under each operator workflow."""
    local = AIPolicyConfig(default=["local"])
    mixed = AIPolicyConfig(
        default=["local"],
        purposes={"chat": ["local", "zdr"], "judgment": ["local", "zdr"], "rerank": ["local", "zdr"]},
    )
    incremental = AIPolicyConfig(default="any", purposes={"embedding": ["local"], "speech": ["local"]})
    exceptions = AIPolicyConfig(default=["local", "zdr"], purposes={"speech": ["local"], "ai_tool": []})
    for purpose in AI_PURPOSES:
        assert allowed_tags(None, purpose) is None
        assert allowed_tags(local, purpose) == {"local"}
        assert allowed_tags(mixed, purpose) == (
            {"local", "zdr"} if purpose in {"chat", "judgment", "rerank"} else {"local"}
        )
        assert allowed_tags(incremental, purpose) == ({"local"} if purpose in {"embedding", "speech"} else None)
        assert allowed_tags(exceptions, purpose) == {"speech": {"local"}, "ai_tool": set()}.get(
            purpose,
            {"local", "zdr"},
        )
        assert check_tags_allowed(AIPolicyConfig(default=[]), purpose=purpose, destination="test", tags=["local"])
    assert check_tags_allowed(local, purpose="chat", destination="test", tags=[]) is not None
    assert check_tags_allowed(mixed, purpose="chat", destination="test", tags=["untrusted", "zdr"]) is None


def test_replacement_hint_only_applies_to_replaced_default_tags() -> None:
    """Explain a replaced default only when it would allow this destination."""
    policy = AIPolicyConfig(default=["local"], purposes={"chat": ["zdr"]})
    with pytest.raises(AIPolicyError, match=r"purposes\.chat replaces default; include 'local'") as blocked:
        require_tags_allowed(policy, purpose="chat", destination="test", tags=["local"])
    assert blocked.value.allowed_tags == ("zdr",)
    unrelated = check_tags_allowed(policy, purpose="chat", destination="test", tags=["cloud"])
    assert unrelated is not None
    assert unrelated.hint is None


def test_block_reporting_resets_for_a_reloaded_policy() -> None:
    """An identical reload gets its own report, while a check without a runtime site stays quiet."""
    policy = AIPolicyConfig(default=["local"])
    reloaded = AIPolicyConfig.model_validate(policy.model_dump())
    assert policy == reloaded
    with capture_logs() as logs:
        assert check_tags_allowed(policy, purpose="chat", destination="models.test", tags=[])
        for snapshot in (policy, policy, reloaded):
            assert check_tags_allowed(
                snapshot,
                purpose="chat",
                destination="models.test",
                tags=[],
                site="model_fallback",
                consequence="excluded_fallback",
            )
        assert check_tags_allowed(reloaded, purpose="chat", destination="models.test", tags=[], site="model_provider")
        _reset_reported_blocks()
        assert check_tags_allowed(reloaded, purpose="chat", destination="models.test", tags=[], site="model_provider")
    assert [(event["site"], event["consequence"]) for event in logs] == [
        ("model_fallback", "excluded_fallback"),
        ("model_fallback", "excluded_fallback"),
        ("model_provider", "refused"),
        ("model_provider", "refused"),
    ]


def test_worker_projection_preserves_policy_not_provider_secrets() -> None:
    """Ship trust rules to workers without sending provider settings."""
    config = Config.model_validate(
        {
            "ai_policy": {"default": ["local"], "tool_tags": {"file": ["local"]}},
            "models": {"default": {"provider": "openai", "id": "test", "api_key": "test-key"}},
        },
    )
    projected = worker_config_data(config.runtime_model_dump(), include_ai_policy=True)
    policy = Config.model_validate(projected).ai_policy
    assert policy is not None
    assert policy == config.ai_policy
    assert policy.tool_tags == {"filesystem": ["local"]}
    assert "models" not in projected
    assert check_tool_allowed(policy, "file", is_ai_service=True) is None
    assert check_tool_allowed(policy, "openai", is_ai_service=True) is not None
    assert check_tool_allowed(policy, "shell", is_ai_service=False) is None

"""Provider decorations must not change a model's tier or release."""

from __future__ import annotations

import pytest

from mindroom.providers.model_families import (
    ClaudeModel,
    has_claude_model_marker,
    parse_claude_model,
    parse_gemini_version,
    parse_openai_gpt_version,
)

__all__ = []


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("CLAUDE-OPUS-6-0", ClaudeModel("opus", (6, 0))),
        ("claude-sonnet-4-5-20250929", ClaudeModel("sonnet", (4, 5))),
        ("claude-sonnet-4@20250514", ClaudeModel("sonnet", (4, 0))),
        ("claude-sonnet-4-20250514[1m]", ClaudeModel("sonnet", (4, 0))),
        ("claude-opus-4-20250514[1m]", ClaudeModel("opus", (4, 0))),
        ("us.anthropic.claude-3-7-sonnet-20250219-v1:0", ClaudeModel("sonnet", (3, 7))),
        ("bedrock/us.anthropic.claude-fable-5-v1:0", ClaudeModel("fable", (5, 0))),
        (
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0",
            ClaudeModel("sonnet", (3, 5)),
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            ClaudeModel("sonnet", (4, 5)),
        ),
        (
            "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:inference-profile/us-gov.anthropic.claude-sonnet-5-5-v1:0",
            ClaudeModel("sonnet", (5, 5)),
        ),
        (
            "arn:aws-cn:bedrock:cn-north-1::foundation-model/anthropic.claude-sonnet-5-5-v1:0",
            ClaudeModel("sonnet", (5, 5)),
        ),
        ("anthropic.claude-fable-5-1-v1:0", ClaudeModel("fable", (5, 1))),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", ClaudeModel("sonnet", (4, 5))),
        ("us.anthropic.claude-opus-5-5-20260901-v1:0", ClaudeModel("opus", (5, 5))),
        ("~anthropic/claude-opus-5.6", ClaudeModel("opus", (5, 6))),
        ("anthropic/claude-fable-5.2", ClaudeModel("fable", (5, 2))),
        ("anthropic/claude-fable-5.2@preset/review", None),
        ("anthropic/claude-opus-4.5@preset/claude-opus-5-6", None),
        ("@preset/claude-opus-5-6", None),
        ("anthropic/claude-opus-5-20260723", ClaudeModel("opus", (5, 0))),
        ("anthropic/claude-opus-5-20260723:nitro", ClaudeModel("opus", (5, 0))),
        ("claude-opus-5-20260723[1m]", ClaudeModel("opus", (5, 0))),
        ("claude-opus-5-20260723-fast", ClaudeModel("opus", (5, 0))),
        ("anthropic/claude-3.7-sonnet:thinking", ClaudeModel("sonnet", (3, 7))),
        ("anthropic/claude-mythos-preview:nitro", ClaudeModel("mythos", None, is_mythos_preview=True)),
        ("claude-mythos-preview[1m]", ClaudeModel("mythos", None, is_mythos_preview=True)),
        ("vertex_ai/claude-opus-4-7@20260101", ClaudeModel("opus", (4, 7))),
        ("azure_ai/claude-sonnet-5-6", ClaudeModel("sonnet", (5, 6))),
        ("litellm_proxy/claude-sonnet-5-6", ClaudeModel("sonnet", (5, 6))),
        ("databricks-claude-sonnet-5-6", ClaudeModel("sonnet", (5, 6))),
        ("claude-4-10", ClaudeModel(None, (4, 10))),
        ("claude-opus-4-10", ClaudeModel("opus", (4, 10))),
        ("claude-3-opus", ClaudeModel("opus", (3, 0))),
        ("claude-2", ClaudeModel(None, (2, 0))),
        ("claude-instant-v1", ClaudeModel("instant", (1, 0))),
        ("anthropic.claude-mythos-preview-v1:0", ClaudeModel("mythos", None, is_mythos_preview=True)),
        ("arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/claude-opus-4-1", None),
        ("anthropic/claude-sonnet-latest", None),
        ("minimax/minimax-claude-5.2", None),
        ("foreign/claude-fable-5.2", ClaudeModel("fable", (5, 2))),
        ("foreign/llama-3", None),
        ("anthropic/not-claude", None),
        ("claude-opus-4-6[1m]", ClaudeModel("opus", (4, 6))),
        ("claude-opus-4-6foo", None),
        ("claude-3-5-sonnetfoo", None),
    ],
)
def test_claude_model_id(model_id: str, expected: ClaudeModel | None) -> None:
    assert parse_claude_model(model_id) == expected


def test_claude_preset_name_is_not_a_model_marker() -> None:
    assert has_claude_model_marker("@preset/claude-opus-5-6") is False


@pytest.mark.parametrize(
    ("model_id", "version"),
    [
        ("gpt-7", (7, 0)),
        ("openai/gpt-6.2-sol", (6, 2)),
        ("openai/gpt-6.2-sol@preset/gpt-6.2-sol", None),
        ("OpenAI/GPT-5.10:variant", (5, 10)),
        ("gpt-6@preview", (6, 0)),
        ("ft:gpt-5.4-2026-01-01:org::abc", (5, 4)),
        ("gpt-5.4foo", None),
        ("gpt-6.2_sol", None),
        ("gpt-4o", None),
        ("vendor/my-gpt-7-proxy", None),
    ],
)
def test_openai_gpt_version(model_id: str, version: tuple[int, int] | None) -> None:
    assert parse_openai_gpt_version(model_id) == version


@pytest.mark.parametrize(
    ("model_id", "version"),
    [
        ("gemini-5-pro", (5, 0)),
        ("gemini-helium", (4, 0)),
        ("models/gemini-helium-001", (4, 0)),
        ("google/gemini-helium.preview", (4, 0)),
        ("publishers/google/models/gemini-helium", (4, 0)),
        ("gemini-heliumx", None),
        ("openai/gemini-helium", None),
        ("models/gemini-4-neon-preview", (4, 0)),
        ("google/gemini-4-neon@preset/gemini-4-neon", None),
        ("GOOGLE/Gemini-3.5-Flash-Lite-001", (3, 5)),
        ("publishers/google/models/gemini-4-pro", (4, 0)),
        ("projects/my-proj/locations/us-central1/publishers/google/models/gemini-3.6-flash", (3, 6)),
        ("gemini-flash-latest", None),
        ("gemini-3.6foo", None),
        ("openai/gemini-4-pro", None),
        ("tunedModels/my-gemini-4", None),
    ],
)
def test_gemini_version(model_id: str, version: tuple[int, int] | None) -> None:
    assert parse_gemini_version(model_id) == version

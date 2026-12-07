"""Provider decorations must not change a model's tier or release."""

from __future__ import annotations

import pytest

from mindroom.providers.model_families import (
    ClaudeModel,
    parse_claude_model,
    parse_gemini_version,
    parse_openai_gpt_version,
)

__all__ = []


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("CLAUDE-OPUS-6-0", ClaudeModel("opus", (6, 0), "claude-opus-6-0")),
        ("claude-sonnet-4-5-20250929", ClaudeModel("sonnet", (4, 5), "claude-sonnet-4-5")),
        ("claude-sonnet-4@20250514", ClaudeModel("sonnet", (4, 0), "claude-sonnet-4")),
        ("us.anthropic.claude-3-7-sonnet-20250219-v1:0", ClaudeModel("sonnet", (3, 7), "claude-3-7-sonnet")),
        ("bedrock/us.anthropic.claude-fable-5-v1:0", ClaudeModel("fable", (5, 0), "claude-fable-5")),
        (
            "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0",
            ClaudeModel("sonnet", (3, 5), "claude-3-5-sonnet"),
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            ClaudeModel("sonnet", (4, 5), "claude-sonnet-4-5"),
        ),
        ("anthropic.claude-fable-5-1-v1:0", ClaudeModel("fable", (5, 1), "claude-fable-5-1")),
        ("~anthropic/claude-opus-5.5", ClaudeModel("opus", (5, 5), "claude-opus-5-5")),
        ("anthropic/claude-fable-5.2", ClaudeModel("fable", (5, 2), "claude-fable-5-2")),
        ("vertex_ai/claude-opus-4-7@20260101", ClaudeModel("opus", (4, 7), "claude-opus-4-7")),
        ("azure_ai/claude-sonnet-5-5", ClaudeModel("sonnet", (5, 5), "claude-sonnet-5-5")),
        ("litellm_proxy/claude-sonnet-5-5", ClaudeModel("sonnet", (5, 5), "claude-sonnet-5-5")),
        ("databricks-claude-sonnet-5-5", ClaudeModel("sonnet", (5, 5), "claude-sonnet-5-5")),
        ("claude-4-10", ClaudeModel(None, (4, 10), "claude-4-10")),
        ("claude-opus-4-10", ClaudeModel("opus", (4, 10), "claude-opus-4-10")),
        ("claude-3-opus", ClaudeModel("opus", (3, 0), "claude-3-opus")),
        ("claude-2", ClaudeModel(None, (2, 0), "claude-2")),
        ("claude-instant-v1", ClaudeModel("instant", (1, 0), "claude-instant")),
        ("anthropic.claude-mythos-preview-v1:0", ClaudeModel("mythos", None, "claude-mythos-preview", True)),
        ("arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/claude-opus-4-1", None),
        ("anthropic/claude-sonnet-latest", None),
        ("minimax/minimax-claude-5.2", None),
        ("foreign/claude-fable-5.2", ClaudeModel("fable", (5, 2), "claude-fable-5-2")),
        ("foreign/llama-3", None),
        ("anthropic/not-claude", None),
        ("claude-opus-4-6[1m]", ClaudeModel("opus", (4, 6), "claude-opus-4-6[1m]")),
        ("claude-opus-4-6foo", None),
        ("claude-3-5-sonnetfoo", None),
    ],
)
def test_claude_model_id(model_id: str, expected: ClaudeModel | None) -> None:
    assert parse_claude_model(model_id) == expected


@pytest.mark.parametrize(
    ("model_id", "version"),
    [
        ("gpt-7", (7, 0)),
        ("openai/gpt-6.2-sol", (6, 2)),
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
        ("models/gemini-4-neon-preview", (4, 0)),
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

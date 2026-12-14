"""The execution policy is a monotone, live intersection, not a data taint."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.ai_policy import (
    AIPolicyError,
    _narrow_ai_policy_scope,
    allowed_tags,
    current_ai_policy_scope,
    intersect_allowlists,
    narrowed_ai_policy,
    rebind_ai_policy_scope,
    require_tags_allowed,
    restricted_ai_policy_scope,
    with_ai_policy_scope,
)
from mindroom.config.agent import AgentConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.personal_agents import GeneratedAgentEdits, PersonalAgentTemplateConfig
from mindroom.custom_tools.self_config import SelfConfigTools

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


@pytest.mark.parametrize("tags", [None, "any", [], ["local"]])
def test_authored_agent_zone_accepts_inheritance_deny_all_and_tags(tags: object) -> None:
    """Only the operator-controlled agent config can set this field."""
    assert AgentConfig.model_validate({"display_name": "Agent", "allow_ai_tags": tags}).allow_ai_tags == tags


def test_zone_is_not_user_editable() -> None:
    """Generated-agent edits, self-config, and per-user template overrides cannot lift an operator's cap."""
    assert "allow_ai_tags" not in inspect.signature(SelfConfigTools.update_own_config).parameters
    with pytest.raises(ValidationError, match="allow_ai_tags"):
        GeneratedAgentEdits.model_validate({"allow_ai_tags": "any"})
    with pytest.raises(ValidationError, match="allow_ai_tags"):
        PersonalAgentTemplateConfig.model_validate(
            {
                "agent": {"display_name": "Agent", "allow_ai_tags": []},
                "users": {"@alice:example.org": {"allow_ai_tags": "any"}},
            },
        )


def test_tool_attestations_do_not_require_global_restriction() -> None:
    """An operator can tag AI-service tools without imposing an instance allowlist."""
    policy = AIPolicyConfig.model_validate({"default": "any", "tool_tags": {"jina": ["local"]}})
    assert allowed_tags(policy, "ai_tool") is None
    assert policy.tool_tags == {"jina": ["local"]}


def test_nested_scope_meets_global_and_captured_caps_and_unwinds() -> None:
    """Neither an inner scope nor a retained callback can widen restrictions; worker snapshots preserve the meet."""
    policy = AIPolicyConfig(default=["local", "remote"], purposes={"embedding": "any", "summary": []})
    assert intersect_allowlists(None, "any") is None
    with _narrow_ai_policy_scope(["local", "internal"], label="caller"):
        captured = restricted_ai_policy_scope()
    assert captured is not None
    with _narrow_ai_policy_scope(["remote", "local"], label="team"), rebind_ai_policy_scope(captured):
        with _narrow_ai_policy_scope("any", label="child"):
            assert allowed_tags(policy, "chat") == {"local"}
            assert allowed_tags(policy, "embedding") == {"local"}
            assert allowed_tags(policy, "summary") == set()
        worker = narrowed_ai_policy(policy)
        assert worker is not None
        assert worker.default == ["local"]
        assert worker.purposes == {"embedding": ["local"], "summary": []}
    assert current_ai_policy_scope() is None
    assert allowed_tags(policy, "chat") == {"local", "remote"}


def test_deny_all_applies_even_without_global_policy() -> None:
    """An explicit empty zone is distinct from inheritance, including on the denial reporting path."""
    with _narrow_ai_policy_scope([], label="agents.locked"), pytest.raises(AIPolicyError) as caught:
        require_tags_allowed(None, purpose="chat", destination="models.local", tags=["local"])
    assert caught.value.scope == "agents.locked"
    assert caught.value.allowed_tags == ()


@pytest.mark.asyncio
async def test_scope_decorator_binds_defaults_and_rejects_streaming_operations() -> None:
    """An awaited call is scoped, but a generator must explicitly bind during iteration."""
    decorate = with_ai_policy_scope(lambda tags: _narrow_ai_policy_scope(tags, label="default"))

    @decorate
    async def read(tags: tuple[str, ...] = ("local",)) -> frozenset[str] | None:  # noqa: ARG001
        return allowed_tags(None, "chat")

    def sync_stream() -> Iterator[int]:
        yield 1

    async def async_stream() -> AsyncIterator[int]:
        yield 1

    assert await read() == {"local"}
    assert current_ai_policy_scope() is None
    for stream in (sync_stream, async_stream):
        with pytest.raises(TypeError, match="inside the generator"):
            decorate(stream)

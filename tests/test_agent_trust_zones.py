"""The execution policy is a monotone, live intersection, not a data taint."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mindroom.ai_policy import (
    AIPolicyError,
    _narrow_ai_policy_scope,
    agent_ai_policy_scope,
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
from mindroom.config.main import ConfigRuntimeValidationError
from mindroom.config.personal_agents import (
    CreatedAgentEntry,
    GeneratedAgentEdits,
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    personal_agent_roster_path,
)
from mindroom.config.runtime import _template_approval_availability, validate_config_with_runtime
from mindroom.custom_tools.self_config import SelfConfigTools
from mindroom.personal_agents import _append_personal_agent_roster_entry
from mindroom.tool_system.registry import builtin_tool_registry
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path


@pytest.mark.parametrize("tags", [None, "any", [], ["local"]])
def test_authored_agent_zone_accepts_inheritance_deny_all_and_tags(tags: object) -> None:
    """Only the operator-controlled agent config can set this field."""
    assert AgentConfig.model_validate({"display_name": "Agent", "allow_ai_tags": tags}).allow_ai_tags == tags


def test_zone_is_not_user_editable() -> None:
    """Generated-agent edits and self-config cannot lift an operator's cap."""
    assert "allow_ai_tags" not in inspect.signature(SelfConfigTools.update_own_config).parameters
    with pytest.raises(ValidationError, match="allow_ai_tags"):
        GeneratedAgentEdits.model_validate({"allow_ai_tags": "any"})


def _pet_data(users: dict[object, object], *, template_key: object = "pet", **agent: object) -> dict[str, object]:
    template = {"agent": {"display_name": "Pet", "created_agents_per_owner": 1, **agent}, "users": users}
    models = {"default": {"provider": "openai", "id": "test"}}
    return {"models": models, "personal_agents": {template_key: template}}


def _personal_zone_data(template_zone: object, user_zone: object) -> dict[str, object]:
    return _pet_data({"@alice:example.org": {"allow_ai_tags": user_zone}}, allow_ai_tags=template_zone)


def _pet_entry(username: str) -> PersonalAgentRosterEntry:
    return PersonalAgentRosterEntry(
        template="pet",
        user_id=f"@{username}:example.org",
        username=username,
        agent_name=f"pet_{username}",
        matrix_username=None,
        user_display_name=username,
        source_room_id="!lobby:example.org",
    )


@pytest.mark.parametrize(
    ("template_zone", "user_zone", "expected"),
    [
        (None, ["local"], ["local"]),
        ("any", ["local"], ["local"]),
        (["local", "remote"], ["local"], ["local"]),
        (["local"], ["local", "remote"], ["local"]),
        (["local"], None, ["local"]),
        (["local"], "any", ["local"]),
        (["local"], [], []),
        ([], ["local"], []),
        (["local"], ["remote"], []),
        (None, ["zdr", "local"], ["local", "zdr"]),
        (["local", "zdr", "remote"], ["zdr", "cloud", "local"], ["local", "zdr"]),
        (["local", "remote"], ["remote", "zdr"], ["remote"]),
    ],
)
def test_one_users_zone_only_narrows_that_users_agent(
    tmp_path: Path,
    template_zone: object,
    user_zone: object,
    expected: list[str],
) -> None:
    """One user's zone applies to their agent and the agents it creates, never widening the template's."""
    paths = test_runtime_paths(tmp_path)
    created = CreatedAgentEntry(
        agent_name="pet_alice_research",
        creator="pet_alice",
        owner="@alice:example.org",
        edits=GeneratedAgentEdits(),
    )
    roster = PersonalAgentRoster(entries=[_pet_entry("alice"), _pet_entry("bob")], created=[created])
    roster_path = personal_agent_roster_path(paths)
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    roster_path.write_text(roster.model_dump_json(), encoding="utf-8")

    config = validate_config_with_runtime(_personal_zone_data(template_zone, user_zone), paths)

    assert config.agents["pet_alice"].allow_ai_tags == expected
    assert config.agents["pet_alice_research"].allow_ai_tags == expected
    assert config.agents["pet_bob"].allow_ai_tags == template_zone
    with agent_ai_policy_scope(config, "pet_alice"):
        assert allowed_tags(config.ai_policy, "chat") == frozenset(expected)


@pytest.mark.parametrize(
    ("template_zone", "user_zone", "offered"),
    [(["local"], ["cloud"], False), (["local"], None, False), (["local"], "any", False), (["cloud"], None, True)],
    ids=["wider-list", "null", "any", "allowed-by-template"],
)
def test_one_users_zone_never_widens_template_approval_availability(
    tmp_path: Path,
    template_zone: list[str],
    user_zone: object,
    offered: bool,
) -> None:
    """Approval validation sees no AI-service function that the narrowed agent cannot be offered."""
    data = _pet_data(
        {"@alice:example.org": {"allow_ai_tags": user_zone}},
        allow_ai_tags=template_zone,
        tools=["fal"],
    ) | {"ai_policy": {"default": "any", "tool_tags": {"fal": ["cloud"]}}}
    config = validate_config_with_runtime(data, test_runtime_paths(tmp_path))

    _toolkits, functions = _template_approval_availability(config, builtin_tool_registry())

    assert ("fal_generate_media" in functions) is offered


@pytest.mark.parametrize("onboarded", [False, True], ids=["new-user", "onboarded"])
@pytest.mark.parametrize(
    ("template_key", "user_key"),
    [("pet", b"@alice:example.org"), (b"pet", "@alice:example.org")],
    ids=["user-key", "template-key"],
)
def test_binary_personal_agent_keys_fail_validation(
    tmp_path: Path,
    onboarded: bool,
    template_key: object,
    user_key: object,
) -> None:
    """Expansion reads keys as written, so a decoded YAML !!binary key would audit a zone no agent gets."""
    paths = test_runtime_paths(tmp_path)
    if onboarded:
        _append_personal_agent_roster_entry(paths, _pet_entry("alice"))
    data = _pet_data({user_key: {"allow_ai_tags": ["local"]}}, template_key=template_key)

    with pytest.raises(ValidationError, match="keys must be text"):
        validate_config_with_runtime(data, paths)


@pytest.mark.parametrize(
    ("overrides", "rejected"),
    [({"allow_ai_tags": ["local"]}, True), ({"allow_ai_tags": None}, True), ({"role": "Help"}, False)],
    ids=["zone", "null-zone", "other-field"],
)
def test_alias_keyed_zone_fails_validation_naming_the_canonical_user(
    tmp_path: Path,
    overrides: dict[str, object],
    rejected: bool,
) -> None:
    """Agents are owned by canonical IDs, so a zone keyed by a bridge alias would never apply."""
    data = _pet_data({"@bridged_alice:example.org": overrides}) | {
        "authorization": {"aliases": {"@alice:example.org": ["@bridged_alice:example.org"]}},
    }
    paths = test_runtime_paths(tmp_path)

    if not rejected:
        validate_config_with_runtime(data, paths)
        return
    with pytest.raises(ValidationError, match=r"allow_ai_tags.*key it by @alice:example\.org"):
        validate_config_with_runtime(data, paths)


@pytest.mark.parametrize("onboarded", [False, True], ids=["new-user", "onboarded"])
@pytest.mark.parametrize("user_zone", ["local", ["Local"], ["local", "local"], [["local"]]])
def test_invalid_user_zone_fails_validation(tmp_path: Path, onboarded: bool, user_zone: object) -> None:
    """Narrowing never turns a malformed user zone into a valid one."""
    paths = test_runtime_paths(tmp_path)
    if onboarded:
        _append_personal_agent_roster_entry(paths, _pet_entry("alice"))

    with pytest.raises((ConfigRuntimeValidationError, ValidationError), match="allow_ai_tags"):
        validate_config_with_runtime(_personal_zone_data(["local"], user_zone), paths)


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

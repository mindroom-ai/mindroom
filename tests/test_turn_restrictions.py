"""Turn restriction invariants, including admission without Matrix authority."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Never
from unittest.mock import AsyncMock, Mock

import pytest

from mindroom.agent_loop.tools import plan_tool_batch
from mindroom.config.main import Config
from mindroom.constants import HOOK_SOURCE_KEY, TURN_RESTRICTIONS_KEY
from mindroom.hooks.context import HookBindings
from mindroom.matrix.provenance import TurnOutput, stamped
from mindroom.tool_system.authoring import tool
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.invocation import DETACHED_SESSION_ID, ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import DetachedRequesterContext
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome, check_turn_restrictions
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.turn_restrictions import (
    _MALFORMED_TURN_RESTRICTIONS,
    ALL_CAPABILITIES,
    AUTOMATION_WRITE_CAPABILITY,
    DENY_ALL,
    NO_TOOLS_DENIAL_MESSAGE,
    SLACK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
    default_capability_denial_message,
    draft_reopen_tombstone,
    from_legacy_hook_source,
    github_allowed_repos_digest,
    is_draft_reopen_tombstone,
    parse_turn_restrictions,
    turn_restrictions_from_trusted_content,
)
from tests.authorization_helpers import isolated_membership_index
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

_AUTOMATION = frozenset({AUTOMATION_WRITE_CAPABILITY})
_SLACK = frozenset({SLACK_WRITE_CAPABILITY})
_CLOSED = TurnRestrictions(_AUTOMATION | _SLACK)


@pytest.mark.parametrize(
    ("capability", "operation"),
    [(AUTOMATION_WRITE_CAPABILITY, "change or run automation"), (SLACK_WRITE_CAPABILITY, "write to Slack")],
)
def test_builtin_denials_explain_the_operation_and_next_step(capability: str, operation: str) -> None:
    """Tell the model how to ask for a fresh user turn in place of retrying the denied call."""
    message = default_capability_denial_message(capability)
    assert operation in message
    assert "Ask the user to request it in a new message" in message


def test_meet_and_bound_scope() -> None:
    """Denials combine monotonically and the bound exception cannot move."""
    digest = github_allowed_repos_digest(["example/one", "example/two"])
    assert digest == github_allowed_repos_digest(["Example/Two", "EXAMPLE/ONE"])
    scope = GitHubPRScope("source", "@user:test", "agent", "!room:test", None, digest)
    policy = TurnRestrictions(_AUTOMATION, scope).bind_thread_if_unbound("$root")
    assert policy.github_pr_scope == replace(scope, thread_id="$root")
    assert policy.bind_thread_if_unbound("$other") == policy
    assert TurnRestrictions.combine([None, TurnRestrictions(), policy, policy]) == policy
    assert TurnRestrictions.combine([TurnRestrictions(_SLACK), policy]) == TurnRestrictions(
        _AUTOMATION | _SLACK,
        policy.github_pr_scope,
    )
    assert TurnRestrictions.combine([policy, policy.derived()]) == TurnRestrictions(_AUTOMATION)
    assert TurnRestrictions.combine([policy, replace(policy, github_pr_scope=scope)]) == TurnRestrictions(_AUTOMATION)
    assert parse_turn_restrictions(json.loads(json.dumps(policy.to_dict()))) == policy
    assert TurnRestrictions.combine([policy, _MALFORMED_TURN_RESTRICTIONS]).github_pr_scope is None
    for denied in (policy.denied | {ALL_CAPABILITIES}, frozenset()):
        with pytest.raises(ValueError, match="GitHub PR exception"):
            replace(policy, denied=denied)
    malformed = (policy.to_dict() or {}) | {"denied": [ALL_CAPABILITIES, AUTOMATION_WRITE_CAPABILITY]}
    assert parse_turn_restrictions(malformed) == _MALFORMED_TURN_RESTRICTIONS
    assert stamped({}, TurnOutput(policy)) == {TURN_RESTRICTIONS_KEY: policy.derived().to_dict()}

    tool_ban = TurnRestrictions(no_tools=True)
    assert tool_ban.is_restricted
    assert not tool_ban.denied
    assert tool_ban.derived() == tool_ban
    assert not tool_ban.is_subsumed_by(DENY_ALL)
    assert not DENY_ALL.no_tools
    combined = TurnRestrictions.combine([policy, tool_ban])
    assert combined == TurnRestrictions(_AUTOMATION, no_tools=True)
    assert combined == TurnRestrictions.combine([tool_ban, policy])
    assert tool_ban.is_subsumed_by(combined)
    assert not combined.is_subsumed_by(tool_ban)
    assert tool_ban.to_dict() == {"denied": [], "no_tools": True}
    assert parse_turn_restrictions(tool_ban.to_dict()) == tool_ban
    assert parse_turn_restrictions(combined.to_dict()) == combined
    assert parse_turn_restrictions({"denied": [AUTOMATION_WRITE_CAPABILITY], "no_tools": False}).to_dict() == {
        "denied": [AUTOMATION_WRITE_CAPABILITY],
    }
    with pytest.raises(ValueError, match="cannot apply when tools are disabled"):
        replace(policy, no_tools=True)
    assert parse_turn_restrictions((policy.to_dict() or {}) | {"no_tools": True}) == _MALFORMED_TURN_RESTRICTIONS


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {},
        "invalid",
        {"denied": []},
        {"denied": [3]},
        {"denied": ["automation:write"], "github_pr_scope": {}},
        {"denied": [], "no_tools": False},
        {"no_tools": True},
        {"denied": ["automation:write"], "no_tools": "false"},
        {"denied": [], "no_tools": 1},
    ],
)
def test_bad_wire_metadata_fails_closed(value: object) -> None:
    """Malformed policies grant neither write capability."""
    assert parse_turn_restrictions(value) == _MALFORMED_TURN_RESTRICTIONS


def test_legacy_is_read_only_without_typed_metadata() -> None:
    """Legacy events retain denials only when typed policy is absent."""
    for hook_source, expected in {
        "event_source:slack": _CLOSED,
        "slack-watch/old": _CLOSED,
        "event_source:github:repo": TurnRestrictions(_AUTOMATION),
        "event_source:plugin": TurnRestrictions(_AUTOMATION),
        "github_pr:watch": TurnRestrictions(_AUTOMATION),
        "slack/normal": TurnRestrictions(),
    }.items():
        assert from_legacy_hook_source(hook_source) == expected
        assert turn_restrictions_from_trusted_content({HOOK_SOURCE_KEY: hook_source}) == expected
    explicit = TurnRestrictions(_SLACK)
    assert (
        turn_restrictions_from_trusted_content(
            {HOOK_SOURCE_KEY: "event_source:slack", TURN_RESTRICTIONS_KEY: explicit.to_dict()},
        )
        == explicit
    )


def test_draft_reopen_tombstone_requires_a_boolean_stamp() -> None:
    """Recognize only the canonical tombstone with a real boolean flag."""
    tombstone = draft_reopen_tombstone()
    assert is_draft_reopen_tombstone(tombstone)
    assert draft_reopen_tombstone() is not tombstone
    assert not is_draft_reopen_tombstone({TURN_RESTRICTIONS_KEY: {"denied": [], "no_tools": 1}})
    assert not is_draft_reopen_tombstone({**tombstone, "note": "not a removal"})


def test_trusted_matrix_null_denies_every_capability() -> None:
    """A malformed restriction stamp disables all tools, including tools without a declared capability."""
    policy = turn_restrictions_from_trusted_content({TURN_RESTRICTIONS_KEY: None})
    assert policy.denies_all
    assert policy.no_tools
    assert all(policy.denies(name) for name in (AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY, "plugin:charge"))

    @tool
    def mutate() -> None:
        """Use a tool with no named capability."""

    assert check_turn_restrictions(policy, function=adapt_callable(mutate), arguments={}, runtime_context=Mock()) == (
        NO_TOOLS_DENIAL_MESSAGE
    )


@pytest.mark.parametrize("required", ["plugin:charge", (AUTOMATION_WRITE_CAPABILITY, "plugin:charge")])
def test_wildcard_denial_cannot_be_waived_by_a_verifier(required: str | tuple[str, ...]) -> None:
    """A blanket capability denial blocks plugin capabilities without asking the verifier."""
    verifier = Mock(return_value=None)

    @tool(required_capability=required, capability_verifier=verifier)
    def mutate() -> None:
        """Use the plugin capability."""

    assert check_turn_restrictions(DENY_ALL, function=adapt_callable(mutate), arguments={}, runtime_context=Mock()) == (
        default_capability_denial_message("plugin:charge")
    )
    verifier.assert_not_called()


def test_capability_verifier_can_waive_only_primary_requirement() -> None:
    """An action-specific verifier never gets a chance to waive an additional denied capability."""
    verifier = Mock(return_value=None)
    primary, additional = "plugin:mutate", "plugin:charge"

    @tool(required_capability=(primary, additional), capability_verifier=verifier)
    def mutate() -> None:
        """Require both capabilities."""

    function, context = adapt_callable(mutate), Mock()
    policy = TurnRestrictions(frozenset({primary}))
    assert check_turn_restrictions(policy, function=function, arguments={}, runtime_context=context) is None
    verifier.assert_called_once_with(context, {}, policy)
    verifier.reset_mock()
    policy = TurnRestrictions(frozenset({primary, additional}))
    assert check_turn_restrictions(policy, function=function, arguments={}, runtime_context=context) == (
        default_capability_denial_message(additional)
    )
    verifier.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("no_tools", [False, True])
async def test_detached_capability_refusal_precedes_approval(tmp_path: Path, *, no_tools: bool) -> None:
    """Detached calls cannot use conversation exceptions or pause for approval."""

    @tool(required_capability=None if no_tools else AUTOMATION_WRITE_CAPABILITY, capability_verifier=lambda *_: None)
    def mutate() -> Never:
        """Never run from an external event."""
        pytest.fail("Policy must prevent the tool body")

    function = replace(adapt_callable(mutate), gate=ToolGate.POLICY)
    config = Config()
    paths = test_runtime_paths(tmp_path)
    authority = DetachedRequesterContext(
        "@alice:test",
        config,
        paths,
        isolated_membership_index(),
        lambda: config,
        None,
        turn_restrictions=TurnRestrictions(_AUTOMATION, no_tools=no_tools),
    )
    approval = AsyncMock()
    with detached_requester_context(authority):
        batch = plan_tool_batch(
            [{"id": "one", "function": {"name": "mutate", "arguments": "{}"}}],
            {"mutate": function},
            calls_so_far=0,
            max_tool_calls_per_turn=None,
            entity=None,
            failing_tools={},
        )
        assert not batch.planned
        result = await run_tool_call(
            function,
            {},
            ToolCallContext(run_id="run", session_id=DETACHED_SESSION_ID, user_id="@alice:test"),
            middleware=(build_tool_hook_middleware(HookBindings(), config, paths, approval_gate=approval),),
        )
    assert result.status == "denied"
    assert isinstance(result.value, ToolOutcome)
    assert result.value.refused_by == "turn_restrictions"
    approval.assert_not_awaited()

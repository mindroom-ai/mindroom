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
from mindroom.hooks import HookBindings
from mindroom.tool_system.authoring import tool
from mindroom.tool_system.invocation import DETACHED_SESSION_ID, ToolCallContext, run_tool_call
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_requester_context
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome, check_turn_restrictions
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import adapt_callable
from mindroom.turn_restrictions import (
    ALL_CAPABILITIES,
    AUTOMATION_WRITE_CAPABILITY,
    MALFORMED_TURN_RESTRICTIONS,
    SLACK_WRITE_CAPABILITY,
    UNRESTRICTED,
    GitHubPRScope,
    TurnRestrictions,
    default_capability_denial_message,
    from_legacy_hook_source,
    github_allowed_repos_digest,
    parse_present_turn_restrictions,
    parse_turn_restrictions,
    turn_restrictions_extra_content,
    turn_restrictions_from_trusted_content,
)
from tests.authorization_helpers import isolated_membership_index
from tests.conftest import test_runtime_paths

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
    assert TurnRestrictions.combine([policy, MALFORMED_TURN_RESTRICTIONS]).github_pr_scope is None
    for denied in (policy.denied | {ALL_CAPABILITIES}, frozenset()):
        with pytest.raises(ValueError, match="GitHub PR exception"):
            replace(policy, denied=denied)
    malformed = (policy.to_dict() or {}) | {"denied": [ALL_CAPABILITIES, AUTOMATION_WRITE_CAPABILITY]}
    assert parse_turn_restrictions(malformed) == MALFORMED_TURN_RESTRICTIONS
    assert turn_restrictions_extra_content(policy, derived=True) == {TURN_RESTRICTIONS_KEY: policy.derived().to_dict()}


@pytest.mark.parametrize(
    "value",
    [None, [], {}, "invalid", {"denied": []}, {"denied": [3]}, {"denied": ["automation:write"], "github_pr_scope": {}}],
)
def test_bad_wire_metadata_fails_closed(value: object) -> None:
    """Malformed policies grant neither write capability."""
    assert parse_turn_restrictions(value) == MALFORMED_TURN_RESTRICTIONS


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
            {HOOK_SOURCE_KEY: "event_source:slack", **turn_restrictions_extra_content(explicit)},
        )
        == explicit
    )
    assert parse_turn_restrictions(None) == UNRESTRICTED
    assert parse_present_turn_restrictions({}) == UNRESTRICTED
    assert parse_present_turn_restrictions({"turn_restrictions": None}, "turn_restrictions", derived=True) == _CLOSED
    assert turn_restrictions_from_trusted_content({TURN_RESTRICTIONS_KEY: None}) == _CLOSED


@pytest.mark.parametrize("required", ["plugin:charge", (AUTOMATION_WRITE_CAPABILITY, "plugin:charge")])
def test_trusted_matrix_null_denies_every_capability(required: str | tuple[str, ...]) -> None:
    """Neither a built-in denial nor a plugin denial can be waived under a malformed policy."""
    policy = turn_restrictions_from_trusted_content({TURN_RESTRICTIONS_KEY: None})
    assert policy.denies_all
    assert all(policy.denies(name) for name in (AUTOMATION_WRITE_CAPABILITY, SLACK_WRITE_CAPABILITY, "plugin:charge"))
    verifier = Mock(return_value=None)

    @tool(required_capability=required, capability_verifier=verifier)
    def mutate() -> None:
        """Use the plugin capability."""

    assert check_turn_restrictions(policy, function=adapt_callable(mutate), arguments={}, runtime_context=Mock()) == (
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
async def test_detached_capability_refusal_precedes_approval(tmp_path: Path) -> None:
    """Detached calls cannot use conversation exceptions or pause for approval."""

    @tool(required_capability=AUTOMATION_WRITE_CAPABILITY, capability_verifier=lambda *_args: None)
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
        turn_restrictions=TurnRestrictions(_AUTOMATION),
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

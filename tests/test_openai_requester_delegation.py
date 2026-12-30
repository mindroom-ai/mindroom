"""Requester-bound API authentication and real delegation authorization checks."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.requests import Request

from mindroom.ai import TurnResult
from mindroom.api import config_lifecycle, openai_compat
from mindroom.api.app_state import app_state
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, TeamConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import resolve_runtime_paths, subagent_sessions_dir
from mindroom.custom_tools.delegate import DelegateTools
from mindroom.llm.provider import TextDelta
from mindroom.routing_judgment import ResponderSelection
from mindroom.tool_system.context_scope import (
    detached_requester_context,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.runtime_context import DetachedRequesterContext, detached_tool_scope
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, agent_workspace_root_path
from tests.access_schema_support import membership_index
from tests.api.conftest import publish_api_config
from tests.budget_helpers import budget_monitor_with_spend
from tests.delegation_helpers import default_delegation_executor, direct_failure_text
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fakes import bind_test_embedded_runtime, openai_compat_app
from tests.runtime_fixture_helpers import bind_runtime_paths
from tests.support.turn_mocks import completed_ai_response_mock, completing, install_model_providers
from tests.test_delegation_dedicated_workers import require_bubblewrap  # noqa: F401 - pytest fixture

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.tool_system.tool_function import ToolOutcome


@dataclass
class _ApiHarness:
    client: TestClient
    config: Config
    runtime_paths: RuntimePaths


def _delegate_tools(
    api: _ApiHarness,
    execution_identity: ToolExecutionIdentity,
    agent_name: str = "leader",
    *,
    delegation_depth: int = 0,
) -> DelegateTools:
    workspace = agent_workspace_root_path(api.runtime_paths.storage_root, agent_name)
    return DelegateTools(
        agent_name,
        api.runtime_paths,
        api.config,
        workspace,
        execution_identity,
        delegation_depth=delegation_depth,
        delegation_executor=default_delegation_executor(),
    )


def _reply_text(result: str | ToolOutcome) -> str:
    """Project the tool result to text for a stub AI response that returns it directly."""
    return result if isinstance(result, str) else direct_failure_text(result)


@pytest.fixture
def api(tmp_path: Path) -> Iterator[_ApiHarness]:
    """Build an authenticated API with one permitted and one forbidden specialist."""
    config = Config(
        agents={
            "leader": AgentConfig(
                display_name="Leader",
                delegate_to=["specialist", "forbidden"],
                access=ResponderAccessConfig(users=["@alice:example.org"]),
            ),
            "specialist": AgentConfig(
                display_name="Specialist",
                access=ResponderAccessConfig(users=["@alice:example.org"]),
            ),
            "forbidden": AgentConfig(
                display_name="Forbidden",
                access=ResponderAccessConfig(users=["@bob:example.org"]),
            ),
        },
        models={"default": ModelConfig(provider="ollama", id="test-model")},
    )
    config.authorization.aliases = {"@alice:example.org": ["@bridge:example.org"]}
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={
            "OPENAI_COMPAT_API_KEYS": "alice-key,bob-key,legacy-key,bridge-key",
            "OPENAI_COMPAT_API_KEY_REQUESTERS": json.dumps(
                {
                    "alice-key": "@alice:example.org",
                    "bob-key": "@bob:example.org",
                    "bridge-key": "@bridge:example.org",
                    "revoked-key": "@alice:example.org",
                },
            ),
        },
    )
    persist_entity_accounts(config, runtime_paths)
    app = openai_compat_app(runtime_paths)
    publish_api_config(app, config)
    with TestClient(app) as client:
        yield _ApiHarness(client, config, runtime_paths)


@pytest.mark.asyncio
async def test_api_cannot_start_a_minimal_subagent_without_a_cli_endpoint(api: _ApiHarness) -> None:
    """A permitted API requester gets the mode refusal before a child is reserved."""
    identity = ToolExecutionIdentity("openai_compat", "leader", "@alice:example.org", None, None, None, "reply")
    authority = DetachedRequesterContext(
        requester_id="@alice:example.org",
        config=api.config,
        runtime_paths=api.runtime_paths,
        agent_reply_memberships=membership_index(api.config, {}),
        config_provider=lambda: api.config,
        budget_monitor=None,
    )
    with detached_requester_context(authority), detached_tool_scope(identity):
        result = await _delegate_tools(api, identity).run_subagent("Inspect", agent_name="specialist", minimal=True)

    assert (
        "minimal mode requires an active Matrix conversation context or a headless CLI endpoint"
        in direct_failure_text(result)
    )
    assert not list(subagent_sessions_dir(api.runtime_paths).glob("*.json"))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("key", ["alice-key", "bridge-key"])
def test_mapped_request_delegates_with_canonical_identity(api: _ApiHarness, stream: bool, key: str) -> None:
    """Run the real delegate tool from both API drivers, including after an SSE yield."""
    child_calls: list[ResponseTurnContext] = []

    async def child(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        child_calls.append(ctx)
        assert ctx.requester_id == "@alice:example.org"
        assert ctx.room_id is None
        assert ctx.outside_matrix is True
        assert get_tool_runtime_context() is None
        assert get_detached_requester_context() is not None
        return TurnResult("specialist result")

    async def delegate(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        assert ctx.requester_id == "@alice:example.org"
        assert execution_identity.requester_id == ctx.requester_id
        (identity,) = app_state(api.client.app).openai_responses
        assert (identity.responder, identity.requester_id) == ("leader", "@alice:example.org")
        tool = _delegate_tools(api, execution_identity)
        return _reply_text(await tool.run_subagent(agent_name="specialist", task="help"))

    async def streaming(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> AsyncIterator[TextDelta]:
        yield TextDelta("Working: ")
        yield TextDelta(await delegate(ctx))

    with (
        patch.object(openai_compat, "ai_response", side_effect=completing(delegate)),
        patch.object(openai_compat, "stream_agent_response", side_effect=streaming),
        patch("mindroom.ai.ai_response", side_effect=child),
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "X-Requester-ID": "@bob:example.org"},
            json={
                "model": "leader",
                "messages": [{"role": "user", "content": "help"}],
                "stream": stream,
                "user": "@bob:example.org",
            },
        )
    assert response.status_code == 200
    assert "specialist result" in response.text
    assert len(child_calls) == 1
    assert get_detached_requester_context() is None
    assert not app_state(api.client.app).openai_responses


def test_mapped_request_delegates_on_the_fallback_once_over_budget(api: _ApiHarness) -> None:
    """A delegated child must not keep an over-budget API requester on a priced model."""
    api.config.models["default"].pricing = ModelPricing(input=5, output=30)
    api.config.models["luna"] = ModelConfig(provider="ollama", id="cheap", pricing=ModelPricing(input=0.2, output=1.25))
    api.config.budgets = BudgetsConfig(fallback_model="luna", monthly_limit_usd=10)
    bind_test_embedded_runtime(
        api.client.app,
        budget_monitor=budget_monitor_with_spend(api.runtime_paths, {"@alice:example.org": 12.0}),
    )
    child_models: list[str | None] = []

    async def child(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        child_models.append(ctx.active_model_name)
        return TurnResult("specialist result")

    async def delegate(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        tool = _delegate_tools(api, execution_identity)
        return _reply_text(await tool.run_subagent(agent_name="specialist", task="help"))

    with (
        patch.object(openai_compat, "ai_response", side_effect=completing(delegate)),
        patch("mindroom.ai.ai_response", side_effect=child),
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": "leader", "messages": [{"role": "user", "content": "help"}]},
        )

    assert response.status_code == 200
    assert child_models == ["luna"]


@pytest.mark.parametrize(("key", "target"), [("legacy-key", "specialist"), ("alice-key", "forbidden")])
def test_delegation_fails_closed(api: _ApiHarness, key: str, target: str) -> None:
    """Unmapped callers and forbidden targets never reach child execution."""

    async def delegate(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        tool = _delegate_tools(api, execution_identity)
        return _reply_text(await tool.run_subagent(agent_name=target, task="help"))

    with (
        patch.object(openai_compat, "ai_response", side_effect=completing(delegate)),
        patch("mindroom.ai.ai_response", new_callable=AsyncMock) as child,
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "leader", "messages": [{"role": "user", "content": "help"}]},
        )
    assert response.status_code == 200
    assert "Cannot delegate" in response.text
    child.assert_not_called()


def test_mapped_model_visibility_and_direct_access(api: _ApiHarness) -> None:
    """The model list and direct selection enforce the same requester permissions."""
    headers = {"Authorization": "Bearer alice-key"}
    response = api.client.get("/v1/models", headers=headers)
    assert {model["id"] for model in response.json()["data"]} == {"auto", "leader", "specialist"}
    response = api.client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "forbidden", "messages": [{"role": "user", "content": "help"}]},
    )
    assert response.status_code == 403


def test_team_access_grants_its_members(api: _ApiHarness) -> None:
    """A team's own access decides team requests, even for members the caller cannot address directly."""
    api.config.teams["mixed"] = TeamConfig(
        display_name="Mixed",
        role="Test team",
        agents=["specialist", "forbidden"],
        access=ResponderAccessConfig(users=["@alice:example.org"]),
    )
    api.config.teams["closed"] = TeamConfig(
        display_name="Closed",
        role="Test team",
        agents=["specialist"],
        access=ResponderAccessConfig(users=["@bob:example.org"]),
    )
    headers = {"Authorization": "Bearer alice-key"}
    response = api.client.get("/v1/models", headers=headers)
    model_ids = {model["id"] for model in response.json()["data"]}
    assert "team/mixed" in model_ids
    assert "team/closed" not in model_ids
    response = api.client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "team/closed", "messages": [{"role": "user", "content": "help"}]},
    )
    assert response.status_code == 403


@pytest.mark.skipif(sys.platform != "linux", reason="directory sandboxes use bubblewrap")
@pytest.mark.usefixtures("require_bubblewrap")
@pytest.mark.parametrize("revocation", ["access", "team_removed", "target_access"])
def test_mapped_team_can_launch_local_self_copy_until_revoked(
    api: _ApiHarness,
    monkeypatch: pytest.MonkeyPatch,
    revocation: str,
) -> None:
    """A mounted self-copy requires both the mapped team's live grant and its own target grant."""
    config = api.config
    eligible = config.agents["leader"]
    eligible.tools = ["shell", "delegate"]
    eligible.worker_tools = []
    eligible.file_access = "unrestricted"
    eligible.delegate_to = ["leader"]
    eligible.model = "member"
    eligible.default_subagent_model = "child"
    config.models["member"] = config.models["child"] = config.models["default"].model_copy()
    config.defaults.allow_shell_without_worker = True
    config.memory.backend = "none"
    config.teams["squad"] = TeamConfig(
        display_name="Squad",
        role="Test team",
        agents=["leader"],
        access=ResponderAccessConfig(users=["@alice:example.org"]),
    )
    persist_entity_accounts(config, api.runtime_paths)
    project = agent_workspace_root_path(api.runtime_paths.storage_root, "leader") / "project"
    project.mkdir(parents=True)
    bash = shutil.which("bash") or "/bin/bash"

    async def revoke() -> None:
        live = config.model_copy(deep=True)
        if revocation == "team_removed":
            del live.teams["squad"]
            live.agents["squad"] = eligible
        elif revocation == "target_access":
            live.agents["leader"].access = ResponderAccessConfig(users=["@bob:example.org"])
        else:
            live.teams["squad"].access = ResponderAccessConfig(users=["@bob:example.org"])
        publish_api_config(api.client.app, live)

    leader = ScriptedModel(
        [
            calls(tool_call("delegate_task_to_member", "team-delegate", member_id="leader", task="Check")),
            answer("Done."),
        ],
    )
    member = ScriptedModel(
        [
            calls(tool_call("run_subagent", "mount", task="Check", mount_dir="project", network=False)),
            answer("Checked."),
        ],
    )
    child = ScriptedModel(
        [
            calls(tool_call("run_shell_command", "first", args=[bash, "-c", "printf before > before"])),
            [Await(revoke), *calls(tool_call("run_shell_command", "next", args=[bash, "-c", "printf after > after"]))],
            answer("Finished."),
        ],
    )
    install_model_providers(monkeypatch, {"default": leader, "member": member, "child": child})
    response = api.client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer alice-key"},
        json={"model": "team/squad", "messages": [{"role": "user", "content": "Check"}]},
    )
    assert response.status_code == 200
    [first] = [msg for msg in child.requests[1].messages if msg.tool_call_id == "first"]
    assert first.tool_call_error is not True, first.content
    assert (project / "before").read_text() == "before"
    [refusal] = [msg for msg in child.requests[-1].messages if msg.tool_call_id == "next"]
    assert refusal.content == "Local directory sandbox shell access was revoked."
    assert not (project / "after").exists()


def test_room_membership_access_reads_the_runtime_membership_index(api: _ApiHarness) -> None:
    """A caller granted through a room reaches the agent while no trigger delivery is bound."""
    api.config.agents["specialist"].rooms = ["lobby"]
    api.config.agents["specialist"].access = ResponderAccessConfig(members_of_rooms=["lobby"])
    bind_test_embedded_runtime(
        api.client.app,
        agent_reply_memberships=asyncio.run(
            membership_index(bind_runtime_paths(api.config, api.runtime_paths), {"lobby": {"@alice:example.org"}}),
        ),
    )
    assert app_state(api.client.app).external_trigger_runtime is None
    headers = {"Authorization": "Bearer alice-key"}
    response = api.client.get("/v1/models", headers=headers)
    assert "specialist" in {model["id"] for model in response.json()["data"]}
    with patch.object(openai_compat, "ai_response", new=completed_ai_response_mock(return_value="done")):
        response = api.client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "specialist", "messages": [{"role": "user", "content": "help"}]},
        )
    assert response.status_code == 200


def test_bot_identity_cannot_be_used_as_requester(api: _ApiHarness) -> None:
    """Mapped bot identities cannot gain the internal-sender authorization bypass."""
    api.config.bot_accounts = ["@alice:example.org"]
    response = api.client.get("/v1/models", headers={"Authorization": "Bearer alice-key"})
    assert response.status_code == 403


def test_mapping_does_not_authenticate_revoked_key(api: _ApiHarness) -> None:
    """Only the configured active key list grants authentication."""
    response = api.client.get("/v1/models", headers={"Authorization": "Bearer revoked-key"})
    assert response.status_code == 401


def test_nested_delegation_retains_authority_and_denies_forbidden_target(api: _ApiHarness) -> None:
    """A specialist can delegate again but cannot acquire another requester's grants."""
    api.config.agents["specialist"].delegate_to = ["forbidden"]

    async def parent(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        tool = _delegate_tools(api, execution_identity)
        return _reply_text(await tool.run_subagent(agent_name="specialist", task="help"))

    async def child(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> TurnResult:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        assert ctx.requester_id == "@alice:example.org"
        assert execution_identity.agent_name == "specialist"
        tool = _delegate_tools(api, execution_identity, "specialist", delegation_depth=1)
        return TurnResult(direct_failure_text(await tool.run_subagent(agent_name="forbidden", task="help")))

    with (
        patch.object(openai_compat, "ai_response", side_effect=completing(parent)),
        patch("mindroom.ai.ai_response", side_effect=child) as child_mock,
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": "leader", "messages": [{"role": "user", "content": "help"}]},
        )
    assert response.status_code == 200
    assert "not allowed to reply" in response.text
    assert child_mock.await_count == 1


@pytest.mark.parametrize("policy", ["revoke", "room", "replace_runtime"])
def test_delegation_rechecks_current_authorization(api: _ApiHarness, policy: str, tmp_path: Path) -> None:
    """Changed policy and absent room state cannot reuse authority from request admission."""

    async def parent(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        replacement = api.config.model_copy(deep=True)
        replacement.agents["specialist"].access = ResponderAccessConfig(
            current_room_members=True,
            members_of_rooms=["lobby"] if policy == "room" else [],
        )
        snapshot = config_lifecycle.require_api_state(api.client.app).snapshot
        snapshot.runtime_config = replacement
        if policy == "replace_runtime":
            snapshot.runtime_paths = resolve_runtime_paths(config_path=tmp_path / "replaced.yaml", process_env={})
        tool = _delegate_tools(api, execution_identity)
        return _reply_text(await tool.run_subagent(agent_name="specialist", task="help"))

    with (
        patch.object(openai_compat, "ai_response", side_effect=completing(parent)),
        patch("mindroom.ai.ai_response", new_callable=AsyncMock) as child,
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": "leader", "messages": [{"role": "user", "content": "help"}]},
        )
    assert response.status_code == 200
    assert "Cannot delegate" in response.text
    child.assert_not_called()


def test_delegation_rechecks_current_caller_allowlist(api: _ApiHarness) -> None:
    """Hot reload revoking a caller's delegation edge stops an active API run."""

    async def parent(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        execution_identity = ctx.execution_identity
        assert execution_identity is not None
        replacement = api.config.model_copy(deep=True)
        replacement.agents["leader"].delegate_to = []
        config_lifecycle.require_api_state(api.client.app).snapshot.runtime_config = replacement
        tool = _delegate_tools(api, execution_identity)
        return _reply_text(await tool.run_subagent(agent_name="specialist", task="help"))

    with (
        patch.object(openai_compat, "ai_response", side_effect=completing(parent)),
        patch("mindroom.ai.ai_response", new_callable=AsyncMock) as child,
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": "leader", "messages": [{"role": "user", "content": "help"}]},
        )
    assert response.status_code == 200
    assert "no longer an allowed target" in response.text
    child.assert_not_called()


def test_auto_route_only_receives_permitted_agents(api: _ApiHarness) -> None:
    """The routing model cannot select a target outside this caller's access."""
    with (
        patch.object(
            openai_compat,
            "suggest_responder",
            new=AsyncMock(return_value=ResponderSelection("specialist")),
        ) as route,
        patch.object(openai_compat, "ai_response", new=completed_ai_response_mock(return_value="done")),
    ):
        response = api.client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer alice-key"},
            json={"model": "auto", "messages": [{"role": "user", "content": "help"}]},
        )
    assert response.status_code == 200
    assert set(route.call_args.args[1]) == {"leader", "specialist"}


def test_rebound_key_has_a_separate_session(api: _ApiHarness) -> None:
    """Reassigning a key's canonical requester cannot open its former conversation."""
    sessions: list[str] = []

    async def parent(ctx: ResponseTurnContext, *_args: object, **_kwargs: object) -> str:
        sessions.append(ctx.session_id)
        return "done"

    api.config.agents["leader"].access = ResponderAccessConfig(users=["@alice:example.org", "@bob:example.org"])
    with patch.object(openai_compat, "ai_response", side_effect=completing(parent)):
        for requester in ["@alice:example.org", "@bob:example.org"]:
            with patch.object(openai_compat, "_api_key_requester", return_value=requester):
                response = api.client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer alice-key", "X-Session-ID": "same"},
                    json={"model": "leader", "messages": [{"role": "user", "content": "help"}]},
                )
            assert response.status_code == 200
    assert sessions[0] != sessions[1]


@pytest.mark.parametrize(
    "mapping",
    ["{", "[]", '{"key": null}', '{"key": 5}', '{"key": "alice"}', '{"key": "@*:example.org"}'],
)
def test_invalid_mapping_is_generic_configuration_error(tmp_path: Path, mapping: str) -> None:
    """Bad identity configuration fails closed without returning secrets."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        process_env={"OPENAI_COMPAT_API_KEYS": "key", "OPENAI_COMPAT_API_KEY_REQUESTERS": mapping},
    )
    request = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []})
    response = openai_compat.authenticate_request(request, "Bearer key", runtime_paths)
    assert isinstance(response, JSONResponse)
    assert response.status_code == 503
    assert json.loads(response.body)["error"]["message"] == "Invalid API requester configuration"

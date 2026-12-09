"""Retired tool names fail config loading rather than granting a replacement."""

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Depends, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mindroom.api.auth_user import AuthSource, SignedMatrixUser, bind_request_auth_user
from mindroom.api.credentials import router as credentials_router
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.custom_tools.script import ScriptTools
from mindroom.script_runs.models import ScriptToolGrant
from mindroom.script_runs.wire import WorkerScriptStatus
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import ToolMetadataValidationError, builtin_tool_registry
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.settings import resolve_tool_settings
from tests.api.conftest import make_api_app, publish_api_config
from tests.api.test_plugin_room_agents import ALICE, _room
from tests.runtime_fakes import bind_test_embedded_runtime
from tests.support.turn_inputs import bound_worker_launch_config
from tests.test_script_run_manager import _context as make_script_context
from tests.test_script_run_manager import _manager as make_script_manager

_DYNAMIC_WORKFLOW_GUIDANCE = (
    r"`workflow` executes arbitrary Python.*`allowed_tools` no longer applies.*inherits its caller's tools"
)
_OPENBB_GUIDANCE = r"Tool 'openbb' was removed; .*`yfinance`.*`financial_datasets_api`"
_LEGACY_TOOL_ENTRY = {"dynamic_workflow": {"allowed_tools": ["calculator"]}}


@pytest.mark.parametrize(
    ("name", "guidance"),
    [
        ("web_browser_tools", r"`browser`"),
        ("jira", r"`atlassian`"),
        ("confluence", r"`atlassian`"),
        ("python", r"`shell`.*`filesystem`"),
        ("openbb", r"`yfinance`.*`financial_datasets_api`"),
        ("dynamic_workflow", _DYNAMIC_WORKFLOW_GUIDANCE),
    ],
)
@pytest.mark.parametrize("scope", ["defaults", "agent", "worker"])
def test_retired_tool_points_to_explicit_replacement(tmp_path: Path, name: str, guidance: str, scope: str) -> None:
    """Removed names, including entries with overrides, explain how to replace the toolkit."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    agent: dict[str, object] = {"display_name": "Helper"}
    defaults: dict[str, object] = {}
    if scope == "defaults":
        defaults["tools"] = [name]
    elif scope == "agent":
        agent["tools"] = [_LEGACY_TOOL_ENTRY if name == "dynamic_workflow" else {name: {"all": True}}]
    else:
        agent["worker_tools"] = [name]

    with pytest.raises(ConfigRuntimeValidationError, match=rf"Tool '{name}' was removed; .*{guidance}"):
        validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "fake-model"}},
                "defaults": defaults,
                "agents": {"helper": agent},
            },
            paths,
        )
    assert name not in builtin_tool_registry().entries


@pytest.mark.parametrize(
    ("overrides", "location", "error"),
    [
        (
            {"defaults": {"worker_tools": ["openbb.openbb_get"]}},
            r"defaults\.worker_tools\[0\]",
            ConfigRuntimeValidationError,
        ),
        (
            {"listen": {"rooms": ["lobby"], "tools": ["openbb.openbb_get"]}},
            r"agents\.helper\.listen\.tools\[0\]",
            ConfigRuntimeValidationError,
        ),
        ({"contacts": {"tools": ["openbb.openbb_get"]}}, r"contacts\.tools", ValidationError),
        (
            {"personal_agents": {"personal": {"agent": {"display_name": "Helper", "tools": ["openbb.openbb_get"]}}}},
            "personal_agents would generate an invalid agent",
            ConfigRuntimeValidationError,
        ),
        (
            {"background_tool_jobs": {"exclude_toolkits": ["openbb.openbb_get"]}},
            r"background_tool_jobs\.exclude_toolkits",
            ValidationError,
        ),
        (
            {"triggers": {"script_check_allowed_tools": ["openbb.openbb_get"]}},
            r"triggers\.script_check_allowed_tools",
            ValidationError,
        ),
        (
            {"ai_policy": {"default": "any", "tool_tags": {"openbb": ["internal"]}}},
            r"ai_policy\.tool_tags",
            ValidationError,
        ),
        (
            {"tools": ["yfinance", {"script": {"allowed_tools": ["openbb.openbb_get"]}}]},
            r"agents\.helper\.tools\[1\]\.script\.allowed_tools",
            ConfigRuntimeValidationError,
        ),
        (
            {"defaults": {"tools": [{"script": {"allowed_tools": "yfinance, openbb.openbb_get"}}]}},
            r"defaults\.tools\[0\]\.script\.allowed_tools",
            ConfigRuntimeValidationError,
        ),
    ],
)
def test_retired_openbb_is_rejected_in_tool_restrictions_and_templates(
    tmp_path: Path,
    overrides: dict[str, object],
    location: str,
    error: type[Exception],
) -> None:
    """A qualified function name still identifies the retired toolkit even with a replacement already enabled."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    agent: dict[str, object] = {"display_name": "Helper", "rooms": ["lobby"], "tools": ["yfinance"]}
    data: dict[str, object] = {
        "models": {"default": {"provider": "openai", "id": "fake-model"}},
        "agents": {"helper": agent},
    }
    for key, value in overrides.items():
        (agent if key in {"listen", "contacts", "tools"} else data)[key] = value

    with pytest.raises(error, match=rf"(?s){location}.*{_OPENBB_GUIDANCE}"):
        validate_config_with_runtime(data, paths)


def test_dashboard_lists_and_deletes_retired_tool_settings_for_a_shared_worker_agent(tmp_path: Path) -> None:
    """Settings left by the previous release can be removed without touching other scopes."""

    async def authenticate(request: Request) -> None:
        bind_request_auth_user(request, SignedMatrixUser(ALICE, None, AuthSource.MATRIX_OPENID, ALICE))

    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    api_app = make_api_app(paths)
    api_app.include_router(credentials_router, dependencies=[Depends(authenticate)])
    bind_test_embedded_runtime(api_app)
    config = Config.model_validate(
        {
            "administrators": [ALICE],
            "models": {"default": {"provider": "openai", "id": "fake-model"}},
            "agents": {"helper": {"display_name": "Helper", "worker_scope": "shared", "tools": ["calculator"]}},
        },
    )
    publish_api_config(api_app, config)
    manager = get_runtime_credentials_manager(paths)
    primary_store = manager.for_primary_runtime_agent_scope("helper")
    service = "openbb"
    primary_store.save_credentials(service, {"configured": True})
    manager.save_credentials(service, {"configured": True})
    client = TestClient(api_app)
    params = {"agent_name": "helper"}

    listing = client.get("/api/credentials/list", params=params)
    assert listing.status_code == 200
    response = client.delete(f"/api/credentials/{service}", params=params)
    assert response.status_code == 200, response.json()
    assert not primary_store.get_credentials_path(service).exists()
    assert service in listing.json()
    assert service not in client.get("/api/credentials/list", params=params).json()
    assert manager.get_credentials_path(service).is_file()


def test_authored_script_allowlist_accepts_comma_separated_text(tmp_path: Path) -> None:
    """YAML's text shorthand still becomes an explicit list before launch validation."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    settings = resolve_tool_settings(
        "script",
        paths,
        tools=builtin_tool_registry(),
        worker_target=None,
        tool_config_overrides={"allowed_tools": "filesystem, calculator"},
    )
    assert settings.values["allowed_tools"] == ["filesystem", "calculator"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowlist", "guidance"),
    [
        (["yfinance", "openbb"], _OPENBB_GUIDANCE),
        (["openbb.openbb_get"], _OPENBB_GUIDANCE),
        (" openbb.openbb_get ", _OPENBB_GUIDANCE),
        ("filesystem", r"expected a list of strings.*Allowed Tools"),
        (",", r"expected a list of strings.*Allowed Tools"),
    ],
)
async def test_invalid_dashboard_script_allowlist_only_blocks_new_launches(
    tmp_path: Path,
    allowlist: list[str] | str,
    guidance: str,
) -> None:
    """Reject invalid saves and launches without rewriting the allowlist or hiding existing runs."""
    context = make_script_context(tmp_path)
    paths = context.runtime_paths
    api_app = make_api_app(paths)
    api_app.include_router(credentials_router)
    client = TestClient(api_app)
    endpoint = "/api/credentials/script"
    stored = {"allowed_tools": allowlist}

    manager, _, worker_client = make_script_manager(tmp_path)
    manager.grant_resolver = lambda _context: (ScriptToolGrant("filesystem", "write_file"),)
    manager.toolkit_name_resolver = lambda _context: frozenset({"filesystem"})
    with bound_worker_launch_config(context.config):
        existing = await manager.run(context, source="print('ok')\n")
    worker_client.status_results.append(WorkerScriptStatus(state="running"))
    get_runtime_credentials_manager(paths).save_credentials("script", stored)
    tools = builtin_tool_registry()
    toolkit = get_tool_by_name("script", paths, tools=tools, worker_target=None)
    assert isinstance(toolkit, ScriptTools)
    orchestrator = SimpleNamespace(script_runtime=SimpleNamespace(tool_manager=manager))
    with bound_worker_launch_config(context.config), tool_runtime_context(replace(context, orchestrator=orchestrator)):
        rejected = json.loads(await toolkit.script_write(action="start", source="print('ok')\n"))
        inspected = json.loads(await toolkit.script_read(action="get", run_id=existing.run_id))
        cancelled = json.loads(await toolkit.script_write(action="cancel", run_id=existing.run_id))

    message = rf"script\.allowed_tools: {guidance}"
    assert rejected["status"] == "error"
    assert re.search(message, rejected["message"])
    assert inspected["run"]["state"] == "running"
    assert cancelled["run"]["state"] == "cancelled"
    assert [run.run_id for run in manager.store.list_runs()] == [existing.run_id]
    assert client.get(endpoint).json()["credentials"] == stored

    response = client.post(endpoint, json={"credentials": stored})
    assert response.status_code == 400
    assert re.search(message, response.json()["detail"])

    response = client.post(endpoint, json={"credentials": {"allowed_tools": ["yfinance"]}})
    assert response.status_code == 200
    settings = resolve_tool_settings("script", paths, tools=tools, worker_target=None)
    assert settings.values["allowed_tools"] == ["yfinance"]


@pytest.mark.asyncio
async def test_retired_script_allowlist_does_not_hide_the_agent_workspace(tmp_path: Path) -> None:
    """Listing and direct access keep the workspace granted by the working filesystem toolkit."""
    room = _room(
        tmp_path,
        {"helper": AgentConfig(display_name="Helper", tools=["filesystem", "script"], access={"users": [ALICE]})},
    )
    get_runtime_credentials_manager(room.paths).save_credentials("script", {"allowed_tools": ["openbb"]})

    [listed] = await room.agents(ALICE)
    opened = await room.agent(ALICE, room.ids["helper"])
    assert listed.name == opened.name == "helper"
    assert listed.files == opened.files == "write"


@pytest.mark.parametrize("scope", ["listen", "template", "alongside-workflow"])
def test_retired_dynamic_workflow_is_not_skipped(tmp_path: Path, scope: str) -> None:
    """A restriction, unused template, or explicit replacement must not hide a retired entry."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    agent: dict[str, object] = {"display_name": "Helper"}
    data: dict[str, object] = {
        "models": {"default": {"provider": "openai", "id": "fake-model"}},
        "agents": {"helper": agent},
    }
    if scope == "listen":
        agent["rooms"] = ["lobby"]
        agent["listen"] = {"rooms": ["lobby"], "tools": ["dynamic_workflow.workflow_write"]}
        location = r"agents\.helper\.listen\.tools\[0\]"
    elif scope == "template":
        data["personal_agents"] = {"personal": {"agent": {"display_name": "Helper", "tools": [_LEGACY_TOOL_ENTRY]}}}
        location = "personal_agents would generate an invalid agent"
    else:
        agent["tools"] = ["workflow", _LEGACY_TOOL_ENTRY]
        location = r"agents\.helper\.tools\[1\]"

    with pytest.raises(ConfigRuntimeValidationError, match=rf"{location}.*Tool 'dynamic_workflow' was removed"):
        validate_config_with_runtime(data, paths)


def test_retired_dynamic_workflow_exclusion_requires_explicit_migration() -> None:
    """The retired alias cannot silently drop an exclusion for an explicitly enabled workflow toolkit."""
    with pytest.raises(
        ValidationError,
        match=r"(?s)background_tool_jobs\.exclude_toolkits.*use 'workflow' to preserve the exclusion",
    ):
        Config.model_validate(
            {
                "models": {"default": {"provider": "openai", "id": "fake-model"}},
                "agents": {"helper": {"display_name": "Helper", "tools": ["workflow"]}},
                "background_tool_jobs": {"exclude_toolkits": ["dynamic_workflow"]},
            },
        )


def test_stored_dynamic_workflow_settings_cannot_select_or_configure_workflow(tmp_path: Path) -> None:
    """Old dashboard settings neither expose the toolkit nor affect an explicit `workflow` entry."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    manager = get_runtime_credentials_manager(paths)
    manager.save_credentials(
        "dynamic_workflow",
        {"_source": "ui", "allowed_tools": ["calculator"], "max_concurrent_runs": 1},
    )
    manager.save_credentials("workflow", {"_source": "ui", "max_concurrent_runs": 3})
    tools = builtin_tool_registry()

    with pytest.raises(ToolMetadataValidationError, match=r"^Unknown tool: dynamic_workflow\."):
        get_tool_by_name("dynamic_workflow", paths, tools=tools, worker_target=None)
    settings = resolve_tool_settings("workflow", paths, tools=tools, worker_target=None)
    assert settings.values["max_concurrent_runs"] == 3
    assert "allowed_tools" not in settings.values

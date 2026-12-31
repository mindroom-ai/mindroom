"""Tests for the egress_credentials agent tool."""

from __future__ import annotations

import asyncio
import base64
import errno
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import replace
from datetime import timedelta
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import nio
import pytest
import yaml
from fastapi import FastAPI
from structlog.testing import capture_logs

from mindroom import secret_request_cards
from mindroom import secret_requests as secret_requests_module
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import config_lifecycle
from mindroom.api import main as api_main
from mindroom.approval import manager as approval_manager
from mindroom.approval.auto_approve_windows import start_auto_approve
from mindroom.approval.response import plan_approval_calls, publish_generation
from mindroom.bot import AgentBot
from mindroom.config.agent import AgentConfig
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.egress_broker import EgressService
from mindroom.config.egress_presets import EGRESS_PRESETS
from mindroom.config.load_attempt import load_config_attempt
from mindroom.config.main import Config
from mindroom.config.personal_agents import personal_agent_roster_path
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials import manager as credential_storage
from mindroom.credentials.manager import get_runtime_credentials_manager, scoped_credentials_path
from mindroom.custom_tools import egress_credentials as egress_credentials_module
from mindroom.custom_tools.egress_credentials import EgressCredentialsTools
from mindroom.egress_broker import user_services
from mindroom.egress_broker._relay import AuditEntry, Peer, Relay
from mindroom.egress_broker.audit import AuditLog
from mindroom.egress_broker.dial import DialPolicy
from mindroom.egress_broker.messages import ScopeInfo
from mindroom.egress_broker.rules import EgressRules, Route, inject_credentials, route_request
from mindroom.egress_broker.secrets import (
    delete_secret,
    egress_key_path,
    load_egress_document,
    save_egress_document,
    save_secret,
)
from mindroom.egress_broker.tokens import WorkerClaims
from mindroom.egress_broker.user_services import (
    _USER_SERVICES_CREDENTIAL_SERVICE,
    effective_config,
    load_user_services,
    save_user_service,
)
from mindroom.event_journal.approval_calls import ApprovalDecision, approval_arguments_digest, tool_job_run_id
from mindroom.event_journal.approval_cards import TIMEOUT_REASON
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent
from mindroom.llm.runs import RunStatus
from mindroom.matrix.authenticated_user import MatrixDeviceAddress
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.oauth.credential_lifecycle import resolve_oauth_credential_context
from mindroom.oauth.credential_store import _oauth_credential_database_path
from mindroom.oauth.github import github_oauth_provider
from mindroom.oauth.google import google_oauth_provider
from mindroom.orchestration.config_lifecycle import load_published_config
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.personal_agents import delete_created_agent
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.requester_identity import managed_entity_user_ids
from mindroom.response_sources import ResponseSources
from mindroom.runtime_protocols import OrchestratorRuntime
from mindroom.script_runs.models import ScriptToolGrant
from mindroom.script_runs.policy import resolve_current_script_tool
from mindroom.secret_requests import SECRET_REQUEST_CONTENT_KEY, secret_request_registry
from mindroom.tool_jobs.authorization import authority_snapshot
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_jobs.execution_authority import (
    JobCall,
    authorized_tool_call,
    check_current_execution_authority,
    enclosing_grant,
)
from mindroom.tool_jobs.instances import pin_background_tool_jobs
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_jobs.runtime import PRE_EXECUTION_APPROVAL_KEY, BackgroundOutcome, register_background_runtime
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolManagedInitArg, ToolStatus
from mindroom.tool_system.invocation import DETACHED_SESSION_ID, ToolCallContext, run_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_execution_scope, tool_runtime_context
from mindroom.tool_system.tool_hooks import owned_sync_tool_completion
from tests.access_schema_support import OBSERVER_USER_ID, joined_members_response, member_event, refresh_memberships
from tests.api.conftest import make_api_app, request_for, save_config, save_edited_config
from tests.approval_card_helpers import wait_for_pending_card
from tests.approval_continuation_helpers import approval_continuation
from tests.egress_broker.conftest import account_store, allow_oauth_reuse, connect_account, worker_target
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.matrix_state_helpers import save_matrix_state
from tests.oauth_test_utils import corrupt_oauth_credential_payload
from tests.reply_span_helpers import paused_for_approval
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
)
from tests.support.approvals import approval_manager_for_test, handle_card_response_for_test
from tests.tool_approval_helpers import gated_functions
from tests.tool_job_helpers import (
    JOB_TEST_TIMEOUT,
    ProcessRuntime,
    job_actor,
    job_owner,
    resume_job_turn,
    run_job_turn,
    start_job,
    tool_job_runtime,
    toolkit_job_tools,
    wait_for_status,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from concurrent.futures import Future
    from contextlib import AbstractContextManager
    from pathlib import Path
    from typing import Any

    from fastapi import Request

    from mindroom.approval.manager import ApprovalManager
    from mindroom.config.load_attempt import ConfigLoad
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.event_journal.approval_cards import ApprovalCardView
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.orchestration.config_updates import ConfigUpdatePlan
    from mindroom.tool_jobs.execution_authority import JobTool
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, WorkerScope

# The responder access checks of a secret request run for real.
pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

_ALICE = "@alice:example.org"
_BOB = "@bob:example.org"
_ROOM = "!room:example.org"
_CARD = "$card"
_REASON = "to open the pull request you asked for"
_SECRET = "ghp_super_secret_token_value"  # noqa: S105
_ACCESS_TOKEN = "gho_oauth_access_token_value"  # noqa: S105
_CONNECT_PATH = "/api/oauth/github/authorize"
_DRIVE_SERVICES: dict[str, object] = {"drive": {"preset": "google_drive"}}
_PRESET_SERVICES: dict[str, object] = {
    "github": {"preset": "github"},
    "openai": {"preset": "openai"},
}
_SERVICES: dict[str, object] = {
    "github": {
        "display_name": "GitHub",
        "rules": [{"host": "api.github.com", "auth": {"type": "bearer"}}],
    },
    "openai": {
        "rules": [{"host": "api.openai.com", "auth": {"type": "bearer"}}],
    },
}


# Serves the personal egress page: the broker is on behind trusted upstream auth.
_PAGE_SERVED = {"MINDROOM_EGRESS_BROKER_PORT": "8768", "MINDROOM_TRUSTED_UPSTREAM_AUTH_ENABLED": "true"}


def _runtime_paths(tmp_path: Path, **env: str) -> RuntimePaths:
    """Return a runtime on the Docker worker backend unless `env` names another, so `user_agent` workers are private.

    The broker is off unless `env` sets its port.
    """
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MINDROOM_NAMESPACE": "",
            "MINDROOM_WORKER_BACKEND": "docker",
            "MINDROOM_EGRESS_BROKER_PORT": "off",
            **env,
        },
    )


def _context(
    runtime_paths: RuntimePaths,
    services: dict[str, object] | None = None,
    agents: dict[str, AgentConfig] | None = None,
    *,
    memberships: AgentReplyMembershipIndex | None = None,
    room_mode: bool = False,
) -> ToolRuntimeContext:
    """Return Alice's turn on agent `code` in thread `$thread`, or in the room itself with `room_mode`."""
    config = Config(agents=agents or {}, egress_broker={"services": _SERVICES if services is None else services})
    client = make_matrix_client_mock(user_id="@mindroom_code:example.org")
    client.room_send.return_value = nio.RoomSendResponse(_CARD, _ROOM)
    return ToolRuntimeContext(
        agent_name="code",
        target=MessageTarget.resolve(
            room_id=_ROOM,
            thread_id="$thread",
            reply_to_event_id="$request",
            room_mode=room_mode,
        ),
        requester_id=_ALICE,
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        plugins=config_plugins(config, runtime_paths),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        agent_reply_memberships=memberships,
    )


def _list(
    tool: EgressCredentialsTools,
    context: ToolRuntimeContext | None,
    service: str | None = None,
) -> dict[str, object]:
    with tool_runtime_context(context):
        return json.loads(tool.list_egress_credentials(rules_for=service))


def _statuses(payload: dict[str, object]) -> dict[str, bool]:
    services = payload["services"]
    assert isinstance(services, list)
    return {entry["name"]: entry["configured"] for entry in services}


def _entry(payload: dict[str, object], name: str) -> dict[str, object]:
    services = payload["services"]
    assert isinstance(services, list)
    return next(entry for entry in services if entry["name"] == name)


def _unconfigured(name: str, display_name: str | None = None, **changes: object) -> dict[str, object]:
    """Return the entry of a config service with no key, no account, and no account to connect, plus `changes`."""
    return {
        "name": name,
        "display_name": display_name or name,
        "source": "config",
        "configured": False,
        "active_source": None,
        "oauth_reuse": None,
        "oauth_access": None,
        "can_connect_account": False,
        "provider": None,
        **changes,
    }


def _keyed(name: str, display_name: str | None = None, source: str = "config") -> dict[str, object]:
    """Return the entry of a service without an account login whose key is set."""
    return {
        "name": name,
        "display_name": display_name or name,
        "source": source,
        "configured": True,
        "active_source": "key",
        "oauth_reuse": None,
        "oauth_access": None,
    }


def _tool(
    runtime_paths: RuntimePaths,
    requester_id: str = _ALICE,
    worker_scope: WorkerScope | None = "user_agent",
) -> EgressCredentialsTools:
    return EgressCredentialsTools(
        runtime_paths=runtime_paths,
        worker_target=worker_target(requester_id, scope=worker_scope),
    )


def _save_service(
    manager: CredentialsManager,
    name: str,
    body: dict[str, object],
    services: dict[str, EgressService] | None = None,
    *,
    target: ResolvedWorkerTarget | None = None,
) -> None:
    """Save a scoped API-key service, defaulting to Alice's private store on agent `code`."""
    service = EgressService.model_validate(body)
    save_user_service(
        manager,
        target or worker_target(),
        name,
        service,
        config_services=services or {},
        oauth_providers=(),
    )


def _configure_github_client(manager: CredentialsManager) -> None:
    manager.save_credentials("github_oauth_client", {"client_id": "github-client-id", "client_secret": "gh-secret"})


def _connect_github(manager: CredentialsManager) -> None:
    connect_account(manager, account_store(_ALICE), _ACCESS_TOKEN)


def _allow_github(runtime_paths: RuntimePaths, requester_id: str = _ALICE) -> None:
    """Let Agent Keys use the requester's GitHub account for the `github` service."""
    allow_oauth_reuse(get_runtime_credentials_manager(runtime_paths), runtime_paths, account_store(requester_id))


def _configure_drive_client(manager: CredentialsManager) -> None:
    manager.save_credentials(
        "google_drive_oauth_client",
        {"client_id": "drive-client-id", "client_secret": "gd-secret"},
    )


def _connect_drive(
    runtime_paths: RuntimePaths,
    manager: CredentialsManager,
    worker_scope: WorkerScope | None,
) -> None:
    """Store Alice's Google Drive connection where the provider's own scope policy puts it for that call."""
    provider = google_oauth_provider("google_drive")
    target = worker_target(_ALICE, scope=worker_scope)
    store = resolve_oauth_credential_context(provider, runtime_paths, manager, target).worker_target
    connect_account(
        manager,
        store,
        _ACCESS_TOKEN,
        provider=provider,
        client_id="drive-client-id",
        refresh_token="drive-refresh",  # noqa: S106 - test credential
    )
    allow_oauth_reuse(manager, runtime_paths, target, "drive", provider=provider)


def test_reports_configured_status_per_requester_scope(tmp_path: Path) -> None:
    """Each requester sees only the secrets in their own scope, with the service's display name."""
    runtime_paths = _runtime_paths(tmp_path)
    save_secret(get_runtime_credentials_manager(runtime_paths), worker_target(), "github", _SECRET)
    context = _context(runtime_paths)

    alice = _list(_tool(runtime_paths), context)
    bob = _list(_tool(runtime_paths, _BOB), context)

    assert alice["tool"] == "egress_credentials"
    assert alice["services"] == [_keyed("github", "GitHub"), _unconfigured("openai")]
    assert _statuses(bob) == {"github": False, "openai": False}


def test_lists_the_scopes_own_services_next_to_config_services(tmp_path: Path) -> None:
    """A service the user defined in this agent's scope is listed with its status; other requesters never see it."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    context = _context(runtime_paths)
    _save_service(
        manager,
        "mine",
        {"display_name": "Mine", "rules": [{"host": "api.example.com", "auth": {"type": "bearer"}}]},
        context.config.egress_broker.services,
    )
    save_secret(manager, worker_target(), "mine", _SECRET)

    alice = _list(_tool(runtime_paths), context)
    bob = _list(_tool(runtime_paths, _BOB), context)

    assert _entry(alice, "mine") == {**_keyed("mine", "Mine", source="user"), "restrict_to_rules": False}
    assert _entry(alice, "github")["source"] == "config"
    assert _statuses(alice) == {"github": False, "openai": False, "mine": True}
    assert _statuses(bob) == {"github": False, "openai": False}


def test_a_restrict_only_limit_is_not_listed_as_a_missing_credential(tmp_path: Path) -> None:
    """A limit never takes a credential, so the agent is not told to ask for one; the service it limits stays listed."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    context = _context(runtime_paths)
    _save_service(
        manager,
        "github-limited",
        {"restrict_only": True, "rules": [{"host": "api.github.com", "path_prefix": "/repos/o/a"}]},
        context.config.egress_broker.services,
    )

    payload = _list(_tool(runtime_paths), context)

    assert _statuses(payload) == {"github": False, "openai": False}


def test_user_services_are_listed_without_config_services(tmp_path: Path) -> None:
    """With no operator services, the scope's own services are still listed instead of the no-services note."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    _save_service(manager, "mine", {"rules": [{"host": "api.example.com", "auth": {"type": "bearer"}}]}, {})

    payload = _list(_tool(runtime_paths), _context(runtime_paths, services={}))

    assert _statuses(payload) == {"mine": False}
    assert "No egress services" not in str(payload["note"])


def test_every_entry_says_who_defined_the_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`source` is `config` for the administrator's services and `user` for the scope's own, also when a status fails."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    context = _context(runtime_paths)
    mine = {"rules": [{"host": "api.example.com", "auth": {"type": "bearer"}}]}
    _save_service(manager, "mine", mine, context.config.egress_broker.services)
    tool = _tool(runtime_paths)

    payload = _list(tool, context)

    assert {entry["name"]: entry["source"] for entry in payload["services"]} == {
        "github": "config",
        "openai": "config",
        "mine": "user",
    }
    assert "`source` is `config` for a service the administrator defined and `user` for one the user added" in str(
        payload["note"],
    )

    def failing_status(*_args: object, **_kwargs: object) -> None:
        msg = "status exploded"
        raise RuntimeError(msg)

    monkeypatch.setattr(egress_credentials_module, "service_status", failing_status)

    fallback = _list(tool, context)

    assert {entry["name"]: entry["source"] for entry in fallback["services"]} == {
        "github": "config",
        "openai": "config",
        "mine": "user",
    }
    assert all(entry["configured"] is False for entry in fallback["services"])


def test_unscoped_target_reads_the_global_store(tmp_path: Path) -> None:
    """An agent without a worker scope uses the global secrets, which a scoped secret does not satisfy."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    save_secret(manager, None, "openai", _SECRET)
    save_secret(manager, worker_target(), "github", _SECRET)

    payload = _list(_tool(runtime_paths, worker_scope=None), _context(runtime_paths))

    assert _statuses(payload) == {"github": False, "openai": True}


def test_manage_url_points_at_the_dashboard_or_the_personal_page(tmp_path: Path) -> None:
    """The link follows the broker's rule: the personal page where it is served, else the dashboard."""
    dashboard = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example/")
    personal = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example", **_PAGE_SERVED)

    dashboard_payload = _list(_tool(dashboard, worker_scope="shared"), _context(dashboard))
    personal_payload = _list(_tool(personal), _context(personal))

    assert dashboard_payload["manage_url"] == "https://mindroom.example/"
    assert personal_payload["manage_url"] == "https://mindroom.example/connections/egress"
    assert "https://mindroom.example/connections/egress" in str(personal_payload["note"])


# What the tool says where a personal scope's keys cannot be set: the broker's refusal says the same.
_PAGE_NOT_SERVED_NOTE = (
    "Each user sets this agent's keys and accounts on the Connections page, which nobody can sign in to here. "
    "An administrator can enable Connections sign-in or make the agent shared."
)


@pytest.mark.parametrize("worker_scope", ["user", "user_agent"])
@pytest.mark.parametrize(
    "env",
    [
        {},
        {"MINDROOM_EGRESS_BROKER_PORT": "8768", "MINDROOM_CONNECTIONS_ALLOWED_ORIGINS": "[]"},
    ],
    ids=["broker-off", "chat-sign-in-off"],
)
def test_personal_scope_without_the_personal_page_is_sent_to_no_page(
    tmp_path: Path,
    worker_scope: WorkerScope,
    env: dict[str, str],
) -> None:
    """Only the personal page sets a personal scope's keys; where it is not served the tool names no page, as the broker."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example", **env)
    tool = _tool(runtime_paths, worker_scope=worker_scope)

    payload = _list(tool, _context(runtime_paths, _PRESET_SERVICES))
    no_services = _list(tool, _context(runtime_paths, services={}))

    note = str(payload["note"])
    assert payload["manage_url"] is None
    assert no_services["manage_url"] is None
    assert _PAGE_NOT_SERVED_NOTE in note
    assert "When `can_connect_account` is true, the user can still connect their `provider` account at" in note
    assert "connect_url" in note
    assert "https://" not in note
    assert "Never ask the user to paste a key into the chat: call `request_secret`" in note


@pytest.mark.parametrize("worker_scope", ["shared", None])
def test_shared_scope_without_the_personal_page_keeps_the_dashboard(
    tmp_path: Path,
    worker_scope: WorkerScope | None,
) -> None:
    """The dashboard sets shared and unscoped keys, so the tool still sends their users there."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")

    payload = _list(_tool(runtime_paths, worker_scope=worker_scope), _context(runtime_paths))

    assert payload["manage_url"] == "https://mindroom.example/"
    assert "at https://mindroom.example/" in str(payload["note"])
    assert _PAGE_NOT_SERVED_NOTE not in str(payload["note"])


def test_manage_url_is_null_without_a_public_url(tmp_path: Path) -> None:
    """Without a public URL the tool still answers and tells the agent to ask the operator."""
    runtime_paths = _runtime_paths(tmp_path, **_PAGE_SERVED)

    payload = _list(_tool(runtime_paths), _context(runtime_paths))

    assert payload["manage_url"] is None
    assert "operator" in str(payload["note"])


def test_output_never_contains_secret_values(tmp_path: Path) -> None:
    """Status output carries names and flags only, never a stored secret or its timestamp."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")
    manager = get_runtime_credentials_manager(runtime_paths)
    save_secret(manager, worker_target(), "github", _SECRET)
    save_secret(manager, worker_target(), "openai", _SECRET + "_two")
    tool = _tool(runtime_paths)

    with tool_runtime_context(_context(runtime_paths)):
        output = tool.list_egress_credentials()

    assert _statuses(json.loads(output)) == {"github": True, "openai": True}
    assert "ghp_" not in output
    assert "_updated_at" not in output
    assert "secret" not in set(json.loads(output))


def test_without_worker_target_explains_a_worker_scoped_agent_is_required(tmp_path: Path) -> None:
    """No worker target means no scope to check, so no services are listed."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")

    payload = _list(EgressCredentialsTools(runtime_paths=runtime_paths), _context(runtime_paths))

    assert payload["tool"] == "egress_credentials"
    assert payload["services"] == []
    assert payload["manage_url"] == "https://mindroom.example/"
    assert "worker-scoped" in str(payload["note"])


def test_without_runtime_context_returns_empty_services(tmp_path: Path) -> None:
    """Outside a live request there is no committed config, so the tool reports nothing instead of raising."""
    runtime_paths = _runtime_paths(tmp_path)

    payload = _list(_tool(runtime_paths), None)

    assert payload["services"] == []
    assert "configuration" in str(payload["note"])


def test_no_configured_services_says_so(tmp_path: Path) -> None:
    """A config with no egress services gets a note saying none are set up."""
    runtime_paths = _runtime_paths(tmp_path)

    payload = _list(_tool(runtime_paths), _context(runtime_paths, services={}))

    assert payload["services"] == []
    assert "No egress services" in str(payload["note"])
    assert "users can add services of their own" in str(payload["note"])


def test_registers_and_builds_via_metadata(tmp_path: Path) -> None:
    """The tool builds through the registry with runtime paths and worker target injected."""
    metadata = builtin_tool_registry().entries["egress_credentials"]
    assert metadata.display_name == "Egress Credentials"
    assert metadata.description == (
        "Opt this agent's shell calls into Agent Keys, inspect available keys, and request missing ones"
    )
    assert metadata.category is ToolCategory.INTEGRATIONS
    assert metadata.status is ToolStatus.AVAILABLE
    assert metadata.file_access is ToolFileAccess.NONE
    assert metadata.requires_primary_runtime is True
    assert metadata.managed_init_args == (ToolManagedInitArg.RUNTIME_PATHS, ToolManagedInitArg.WORKER_TARGET)
    assert metadata.function_names == ("list_egress_credentials", "request_secret", "edit_egress_service")

    tool = get_tool_by_name(
        "egress_credentials",
        _runtime_paths(tmp_path),
        worker_target=worker_target(),
        tools=builtin_tool_registry(),
    )

    assert isinstance(tool, EgressCredentialsTools)
    assert [function.__name__ for function in tool.functions.values()] == [
        "list_egress_credentials",
        "request_secret",
        "edit_egress_service",
    ]


@pytest.mark.parametrize("broker_on", [False, True])
def test_an_agent_gets_the_tool_only_while_the_broker_is_on(tmp_path: Path, *, broker_on: bool) -> None:
    """With the broker off a config that lists the tool stays valid, and the agent's tools leave it out."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_EGRESS_BROKER_PORT="8768" if broker_on else "off")
    agent = AgentConfig(display_name="Code", tools=["shell", "egress_credentials"], worker_scope="user_agent")
    config = bind_runtime_paths(Config(agents={"code": agent}), runtime_paths)

    tools = config_plugins(config, runtime_paths).tools
    toolkit_names = [entry.name for entry in resolve_agent_tools(config, "code", tools).candidates()]

    assert config.agents["code"].tool_names == ["shell", "egress_credentials"]
    assert "shell" in toolkit_names
    assert ("egress_credentials" in toolkit_names) is broker_on


def test_connected_account_is_the_active_source_without_a_key(tmp_path: Path) -> None:
    """A service whose GitHub account is connected and allowed reports `oauth` and no connect hint.

    Other requesters see none.
    """
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    _allow_github(runtime_paths)
    context = _context(runtime_paths, _PRESET_SERVICES)

    alice = _list(_tool(runtime_paths), context)
    bob = _list(_tool(runtime_paths, _BOB), context)

    assert _entry(alice, "github") == {
        "name": "github",
        "display_name": "GitHub",
        "source": "config",
        "configured": True,
        "active_source": "oauth",
        "oauth_reuse": True,
        "oauth_access": "read_write",
    }
    assert _entry(bob, "github")["configured"] is False


def test_list_reports_oauth_access(tmp_path: Path) -> None:
    """An allowed account says whether the agent may only read with it, so the agent knows why a write is refused."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    allow_oauth_reuse(manager, runtime_paths, account_store(_ALICE), access="read")
    context = _context(runtime_paths, _PRESET_SERVICES)

    payload = _list(_tool(runtime_paths), context)

    assert _entry(payload, "github") == {
        "name": "github",
        "display_name": "GitHub",
        "source": "config",
        "configured": True,
        "active_source": "oauth",
        "oauth_reuse": True,
        "oauth_access": "read",
    }
    assert _entry(payload, "openai")["oauth_access"] is None
    assert '`oauth_access: "read"`' in str(payload["note"])


def test_a_connected_account_agent_keys_may_not_use_is_named_until_it_is_allowed(tmp_path: Path) -> None:
    """An account serves only its tools until it is allowed, so the entry names it as not usable yet.

    The agent can then tell the user what allowing it means; nothing is offered to connect, and the connection is
    not read to say whether there is one.
    """
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    context = _context(runtime_paths, _PRESET_SERVICES)

    connected = _list(_tool(runtime_paths), context)
    unconnected = _list(_tool(runtime_paths, _BOB), context)
    _allow_github(runtime_paths, _BOB)
    allowed_unconnected = _list(_tool(runtime_paths, _BOB), context)

    assert _entry(connected, "github") == _unconfigured("github", "GitHub", oauth_reuse=False, provider="github")
    assert _entry(unconnected, "github") == _unconfigured("github", "GitHub", oauth_reuse=False, provider="github")
    assert _entry(allowed_unconnected, "github") == _unconfigured(
        "github",
        "GitHub",
        oauth_reuse=True,
        oauth_access="read_write",
        can_connect_account=True,
        provider="github",
    )


@pytest.mark.parametrize("worker_scope", ["shared", None], ids=["shared", "unscoped"])
def test_github_account_is_not_offered_where_requesters_share_a_worker(
    tmp_path: Path,
    worker_scope: str | None,
) -> None:
    """The broker never uses a GitHub account on a shared or unscoped worker, so the tool neither counts nor offers it."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    context = _context(runtime_paths, _PRESET_SERVICES)

    alice = _list(_tool(runtime_paths, worker_scope=worker_scope), context)

    assert _entry(alice, "github") == _unconfigured("github", "GitHub")


def test_github_account_is_not_offered_on_the_static_runner_without_the_opt_in(tmp_path: Path) -> None:
    """Every call shares the static runner's process, so a `user_agent` agent gets no GitHub account there either."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_WORKER_BACKEND="static_runner")
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    opted_in = {**_PRESET_SERVICES, "github": {"preset": "github", "oauth_on_shared_workers": True}}

    _allow_github(runtime_paths)

    refused = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))
    allowed = _list(_tool(runtime_paths), _context(runtime_paths, opted_in))

    assert _entry(refused, "github") == _unconfigured("github", "GitHub")
    assert _entry(allowed, "github")["active_source"] == "oauth"


def test_github_account_is_per_requester_on_a_shared_agent_with_the_opt_in(tmp_path: Path) -> None:
    """With `oauth_on_shared_workers`, GitHub follows the requester on a shared agent: Alice's account is not Bob's."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    _allow_github(runtime_paths)
    _allow_github(runtime_paths, _BOB)
    context = _context(
        runtime_paths,
        {**_PRESET_SERVICES, "github": {"preset": "github", "oauth_on_shared_workers": True}},
    )

    alice = _list(_tool(runtime_paths, worker_scope="shared"), context)
    bob = _list(_tool(runtime_paths, _BOB, "shared"), context)

    assert _entry(alice, "github")["active_source"] == "oauth"
    assert _entry(bob, "github")["active_source"] is None
    assert _entry(bob, "github")["can_connect_account"] is True


def test_explicit_key_wins_over_a_connected_account(tmp_path: Path) -> None:
    """With both sources present the entry names the key, the one the broker injects."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    save_secret(manager, worker_target(), "github", _SECRET)

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    assert _entry(payload, "github") == {**_keyed("github", "GitHub"), "oauth_reuse": False}


def test_unconfigured_service_says_whether_an_account_can_be_connected(tmp_path: Path) -> None:
    """Without a key or connection, a service with a connectable provider it may use offers to connect it.

    One without a provider does not.
    """
    runtime_paths = _runtime_paths(tmp_path)
    _configure_github_client(get_runtime_credentials_manager(runtime_paths))
    _allow_github(runtime_paths)

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    assert _entry(payload, "github") == _unconfigured(
        "github",
        "GitHub",
        oauth_reuse=True,
        oauth_access="read_write",
        can_connect_account=True,
        provider="github",
    )
    assert _entry(payload, "openai") == _unconfigured("openai", "OpenAI")


def test_provider_without_a_client_cannot_be_connected(tmp_path: Path) -> None:
    """A provider whose OAuth client is not configured offers no connection and is not named."""
    runtime_paths = _runtime_paths(tmp_path)
    _allow_github(runtime_paths)

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    entry = _entry(payload, "github")
    assert (entry["can_connect_account"], entry["provider"]) == (False, None)


def test_shared_service_account_is_not_injected_so_it_is_not_connected(tmp_path: Path) -> None:
    """A Google service account never supplies a token, and personal accounts are not connectable beside it."""
    runtime_paths = _runtime_paths(tmp_path, GOOGLE_SERVICE_ACCOUNT_FILE=str(tmp_path / "service-account.json"))
    _configure_drive_client(get_runtime_credentials_manager(runtime_paths))

    allow_oauth_reuse(
        get_runtime_credentials_manager(runtime_paths),
        runtime_paths,
        worker_target(),
        "drive",
        provider=google_oauth_provider("google_drive"),
    )

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _DRIVE_SERVICES))

    assert _entry(payload, "drive") == _unconfigured(
        "drive",
        "Google Drive",
        oauth_reuse=True,
        oauth_access="read_write",
    )


def test_google_account_follows_the_agent_scope_not_the_requester(tmp_path: Path) -> None:
    """A provider that is not requester-scoped uses the agent's connection: shared for all, per requester otherwise."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_drive_client(manager)
    _connect_drive(runtime_paths, manager, "shared")
    context = _context(runtime_paths, _DRIVE_SERVICES)

    shared_alice = _list(_tool(runtime_paths, worker_scope="shared"), context)
    shared_bob = _list(_tool(runtime_paths, _BOB, "shared"), context)
    per_requester_alice = _list(_tool(runtime_paths), context)

    assert _entry(shared_alice, "drive")["active_source"] == "oauth"
    assert _entry(shared_bob, "drive")["active_source"] == "oauth"
    assert _entry(per_requester_alice, "drive")["active_source"] is None
    assert _entry(per_requester_alice, "drive")["oauth_reuse"] is False
    assert _entry(per_requester_alice, "drive")["provider"] == "google_drive"

    _connect_drive(runtime_paths, manager, "user_agent")
    alice = _list(_tool(runtime_paths), context)
    bob = _list(_tool(runtime_paths, _BOB), context)

    assert _entry(alice, "drive")["active_source"] == "oauth"
    assert _entry(bob, "drive")["active_source"] is None


def test_one_failing_provider_does_not_fail_the_whole_listing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service whose account status cannot be read is reported as unconfigured; the others still answer."""
    runtime_paths = _runtime_paths(tmp_path)
    save_secret(get_runtime_credentials_manager(runtime_paths), worker_target(), "openai", _SECRET)

    def failing_status(*_args: object, **_kwargs: object) -> None:
        msg = f"provider exploded with {_ACCESS_TOKEN}"
        raise RuntimeError(msg)

    monkeypatch.setattr(egress_credentials_module, "oauth_status", failing_status)

    with capture_logs() as logs:
        payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    assert _entry(payload, "github") == _unconfigured("github", "GitHub")
    assert _entry(payload, "openai")["active_source"] == "key"
    failures = [log for log in logs if log["event"] == "egress_credentials_status_failed"]
    assert [(log["service"], log["error_type"]) for log in failures] == [("github", "RuntimeError")]
    assert _ACCESS_TOKEN not in repr(logs)


def test_unreadable_connection_cannot_be_connected_until_reset(tmp_path: Path) -> None:
    """A stored credential that cannot be decoded needs a reset first, so the agent is not told to connect."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    _allow_github(runtime_paths)
    provider = github_oauth_provider()
    corrupt_oauth_credential_payload(
        _oauth_credential_database_path(
            resolve_oauth_credential_context(provider, runtime_paths, manager, account_store(_ALICE)),
        ),
        base64.b64encode(b"not a credential"),
    )

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    entry = _entry(payload, "github")
    assert (entry["configured"], entry["can_connect_account"]) == (False, False)


def test_unknown_oauth_provider_is_ignored(tmp_path: Path) -> None:
    """A service naming a provider the registry lacks has no OAuth source, and the tool still answers."""
    runtime_paths = _runtime_paths(tmp_path)
    services = {"acme": {"oauth_provider": "acme", "rules": [{"host": "api.acme.test", "auth": {"type": "bearer"}}]}}

    payload = _list(_tool(runtime_paths), _context(runtime_paths, services))

    assert _entry(payload, "acme") == _unconfigured("acme")


def test_output_carries_no_token_or_connect_link(tmp_path: Path) -> None:
    """Neither an access token nor a one-time connect link reaches the model; only the manage page does."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example", **_PAGE_SERVED)
    manager = get_runtime_credentials_manager(runtime_paths)
    _configure_github_client(manager)
    _connect_github(manager)
    context = _context(runtime_paths, _PRESET_SERVICES)

    connected = _tool(runtime_paths)
    with tool_runtime_context(context):
        connected_output = connected.list_egress_credentials()
        unconnected_output = _tool(runtime_paths, _BOB).list_egress_credentials()

    for output in (connected_output, unconnected_output):
        assert _ACCESS_TOKEN not in output
        assert "github-refresh" not in output
        assert _CONNECT_PATH not in output
        assert "token=" not in output
        assert json.loads(output)["manage_url"] == "https://mindroom.example/connections/egress"


def test_note_points_at_connecting_an_account_or_adding_a_key(tmp_path: Path) -> None:
    """The note covers both fixes, where to do them, and that a key wins; it never asks for a pasted key."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example", **_PAGE_SERVED)

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    note = str(payload["note"])
    assert "neither an API key nor a connected account Agent Keys may use" in note
    assert "an API key wins over a connected account" in note
    assert (
        "`oauth_reuse: false` means Agent Keys may not use the `provider` account for that service: allowing it "
        "there lets this agent's shell commands act as that account with its full access, without the "
        "approval prompts its tools ask for. "
        "Only the user can allow it."
    ) in note
    assert (
        "When `can_connect_account` is true, the user can connect their `provider` account at "
        "https://mindroom.example/connections/egress"
    ) in note
    assert "otherwise, or to use their own key instead, they can add an API key there" in note
    assert "Never ask the user to paste a key into the chat: call `request_secret`" in note


def test_note_without_a_public_url_sends_the_agent_to_the_operator(tmp_path: Path) -> None:
    """With no manage link the note still names both fixes and tells the agent to ask the operator where to do them."""
    runtime_paths = _runtime_paths(tmp_path, **_PAGE_SERVED)

    payload = _list(_tool(runtime_paths), _context(runtime_paths, _PRESET_SERVICES))

    note = str(payload["note"])
    assert "ask the operator for it" in note
    assert "http" not in note


@pytest.mark.parametrize("worker_scope", ["shared", None])
def test_note_on_a_shared_agent_says_who_can_allow_an_account(tmp_path: Path, worker_scope: WorkerScope | None) -> None:
    """A shared agent's accounts are its managers' to allow, but a per-user account is each user's own."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")

    payload = _list(_tool(runtime_paths, worker_scope=worker_scope), _context(runtime_paths, _PRESET_SERVICES))

    assert (
        "On this shared agent only its credential managers or an administrator can allow its accounts, "
        "except a per-user account such as GitHub, which each user allows for themselves."
    ) in str(payload["note"])


def test_a_service_with_its_own_account_is_marked_and_the_note_names_the_header(tmp_path: Path) -> None:
    """The agent learns which service logs in with an account of its own and how a request picks a service."""
    runtime_paths = _runtime_paths(tmp_path, MINDROOM_PUBLIC_URL="https://mindroom.example")
    manager = get_runtime_credentials_manager(runtime_paths)
    context = _context(runtime_paths, _PRESET_SERVICES)
    save_user_service(
        manager,
        worker_target(),
        "mine",
        EgressService.model_validate({"preset": "google_drive", "oauth_separate_account": True}),
        config_services=context.config.egress_broker.services,
        oauth_providers={"google_drive"},
    )

    payload = _list(_tool(runtime_paths), context)

    assert _entry(payload, "mine")["separate_account"] is True
    assert "separate_account" not in _entry(payload, "github")
    assert "`X-Agent-Keys-Service: <name>`" in str(payload["note"])
    # A key wins elsewhere, but such a service takes none, so the agent never sends the user to add one for it.
    assert "a `separate_account: true` service takes no API key, only its own account" in str(payload["note"])


def test_an_administrator_key_is_listed_as_set_and_marked_as_the_administrators(tmp_path: Path) -> None:
    """A personal scope reads the administrator's key from the global store, and the entry says nobody else sets it."""
    runtime_paths = _runtime_paths(tmp_path)
    save_secret(get_runtime_credentials_manager(runtime_paths), None, "openai", _SECRET, admin_key=True)
    services = {**_SERVICES, "openai": {**_SERVICES["openai"], "admin_key": True}}

    payload = _list(_tool(runtime_paths), _context(runtime_paths, services))

    assert payload["services"] == [_unconfigured("github", "GitHub"), {**_keyed("openai"), "admin_key": True}]
    assert "`admin_key: true`" in payload["note"]


def test_a_github_app_service_lists_its_repositories(tmp_path: Path) -> None:
    """The agent learns which repositories the App covers and at what access, and that only an administrator changes it."""
    runtime_paths = _runtime_paths(tmp_path)
    get_runtime_credentials_manager(runtime_paths).save_credentials(
        "acme_app",
        {"auth_type": "github_app", "app_id": 1, "installation_id": 2, "private_key_file": "/run/secrets/app.pem"},
    )
    repositories = {"acme/api": "read_write", "acme/docs": "read"}
    app = {"credentials_service": "acme_app", "repositories": repositories}
    services = {**_SERVICES, "github": {**_SERVICES["github"], "github_app": app}}

    payload = _list(_tool(runtime_paths), _context(runtime_paths, services))

    assert payload["services"][0] == {
        "name": "github",
        "display_name": "GitHub",
        "source": "config",
        "configured": True,
        "active_source": "github_app",
        "oauth_reuse": None,
        "oauth_access": None,
        "github_app_repositories": repositories,
    }
    assert "`github_app_repositories`" in payload["note"]


def test_a_service_limited_to_other_agents_is_not_listed(tmp_path: Path) -> None:
    """The broker refuses this agent such a service, so it is not offered as one the user could fix."""
    runtime_paths = _runtime_paths(tmp_path)
    agents = {"code": AgentConfig(display_name="Code"), "other": AgentConfig(display_name="Other")}
    services = {**_SERVICES, "openai": {**_SERVICES["openai"], "agents": ["other"]}}

    payload = _list(_tool(runtime_paths), _context(runtime_paths, services, agents))

    assert [entry["name"] for entry in payload["services"]] == ["github"]


# The broker is on and the sandbox proxy runs shell in a worker, so agent `code` reaches Agent Keys, and MindRoom Chat
# may call this MindRoom to answer a card.
_BROKER_ENV = {
    "MINDROOM_SANDBOX_PROXY_URL": "http://sandbox-runner.test",
    "MINDROOM_EGRESS_BROKER_PORT": "8768",
    "MINDROOM_COMPUTER_ALLOWED_ORIGINS": '["https://chat.example.org"]',
}


@pytest.fixture(autouse=True)
def _homeserver_binds_openid(monkeypatch: pytest.MonkeyPatch) -> None:
    """The homeserver binds OpenID tokens, so Chat can sign in to this MindRoom with a client session."""
    monkeypatch.setattr(secret_request_cards, "homeserver_openid_binding", AsyncMock(return_value=True))


@pytest.fixture(autouse=True)
def _forget_secret_requests() -> Iterator[None]:
    """Leave the process-wide registry as each test found it."""
    before = set(secret_request_registry()._requests)
    yield
    for request_id in set(secret_request_registry()._requests) - before:
        secret_request_registry().discard(request_id)


def _asking(
    tmp_path: Path,
    services: dict[str, object] | None = None,
    *,
    worker_scope: WorkerScope = "user_agent",
    room_mode: bool = False,
    agent_fields: dict[str, object] | None = None,
    **env: str,
) -> tuple[EgressCredentialsTools, ToolRuntimeContext]:
    """Return the tool and Alice's turn on agent `code`: personal, or shared with Bob as its credential manager.

    `agent_fields` replace the agent's own.
    """
    runtime_paths = _runtime_paths(tmp_path, **{**_BROKER_ENV, **env})
    scope: dict[str, object] = (
        {"worker_scope": "shared", "credential_managers": [_BOB]}
        if worker_scope == "shared"
        else {"private": {"per": "user_agent"}}
    )
    agent = AgentConfig.model_validate(
        {
            "display_name": "Code",
            "tools": ["shell", "egress_credentials"],
            "include_default_tools": False,
            "access": {"users": [_ALICE, _BOB]},
            **scope,
            **(agent_fields or {}),
        },
    )
    context = _context(
        runtime_paths,
        services,
        {"code": agent},
        memberships=AgentReplyMembershipIndex(),
        room_mode=room_mode,
    )
    return _tool(runtime_paths, worker_scope=worker_scope), context


def _start(
    tool: EgressCredentialsTools,
    context: ToolRuntimeContext,
    service: str = "github",
    reason: str = _REASON,
    **shown: str,
) -> asyncio.Task[str]:
    with tool_runtime_context(context):
        return asyncio.create_task(tool.request_secret(service, reason, **shown))


async def _ask(
    tool: EgressCredentialsTools,
    context: ToolRuntimeContext,
    service: str = "github",
    reason: str = _REASON,
) -> dict[str, object]:
    return json.loads(await _start(tool, context, service, reason))


def _sent(context: ToolRuntimeContext) -> list[dict[str, object]]:
    """Return the content of every event the tool sent, in order."""
    return [call.kwargs["content"] for call in context.client.room_send.await_args_list]


async def _posted_card(context: ToolRuntimeContext, task: asyncio.Task[str]) -> dict[str, object]:
    """Return the card once the tool posted it and waits for the answer (it logs `secret_request_posted` then)."""
    with capture_logs() as logs:
        while not task.done() and not any(entry["event"] == "secret_request_posted" for entry in logs):  # noqa: ASYNC110 - the tool logs from its own task
            await asyncio.sleep(0)
    assert not task.done(), task.result()
    [card] = _sent(context)
    return card


def _request_id(card: dict[str, object]) -> str:
    request = card[SECRET_REQUEST_CONTENT_KEY]
    assert isinstance(request, dict)
    return request["request_id"]


def _final_card(context: ToolRuntimeContext, status: str) -> dict[str, object]:
    """Return the card's edit after checking it replaces the card with the same content in `status`."""
    card, edit = _sent(context)
    new_content = edit["m.new_content"]
    assert edit["m.relates_to"] == {"rel_type": "m.replace", "event_id": _CARD}
    assert new_content["msgtype"] == "m.notice"
    assert new_content[SECRET_REQUEST_CONTENT_KEY] == {**card[SECRET_REQUEST_CONTENT_KEY], "status": status}
    return new_content


@pytest.mark.asyncio
async def test_a_key_card_shows_a_link_and_a_field_hint(tmp_path: Path) -> None:
    """The agent can name the page that gives the key and hint at its form; both stay on the card's edit."""
    tool, context = _asking(tmp_path)

    task = _start(tool, context, url="https://github.com/settings/tokens", placeholder=" ghp_…\n")
    card = await _posted_card(context, task)
    secret_request_registry().resolve(_request_id(card), "declined")
    await task

    content = card[SECRET_REQUEST_CONTENT_KEY]
    assert (content["url"], content["placeholder"]) == ("https://github.com/settings/tokens", "ghp_…")
    assert card["body"].endswith("Where to get it: https://github.com/settings/tokens")
    _final_card(context, "declined")


@pytest.mark.asyncio
async def test_a_key_card_asks_for_the_overleaf_git_token(tmp_path: Path) -> None:
    """The Overleaf preset takes a key, so the card names Overleaf and the Git bridge host the token goes to."""
    tool, context = _asking(tmp_path, {"overleaf": {"preset": "overleaf"}})

    task = _start(tool, context, "overleaf", url="https://www.overleaf.com/user/settings")
    card = await _posted_card(context, task)
    secret_request_registry().resolve(_request_id(card), "declined")
    await task

    content = card[SECRET_REQUEST_CONTENT_KEY]
    assert (content["service"], content["display_name"]) == ("overleaf", "Overleaf")
    assert content["hosts"] == ["git.overleaf.com"]


@pytest.mark.asyncio
async def test_a_key_card_refuses_a_link_no_card_can_show(tmp_path: Path) -> None:
    """A link that is no `http` or `https` page posts no card and tells the agent why."""
    tool, context = _asking(tmp_path)

    result = json.loads(await _start(tool, context, url="javascript:alert(1)"))

    assert result["status"] == "error"
    assert "`url`" in result["message"]
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_card_for_a_service_with_a_key_says_it_replaces(tmp_path: Path) -> None:
    """Saving over a working key is the requester's choice, so the card tells them a key is already there."""
    tool, context = _asking(tmp_path)
    save_secret(get_runtime_credentials_manager(context.runtime_paths), worker_target(), "github", "ghp-old")

    task = _start(tool, context)
    card = await _posted_card(context, task)
    secret_request_registry().resolve(_request_id(card), "declined")
    await task

    assert card[SECRET_REQUEST_CONTENT_KEY]["replaces"] is True
    assert _final_card(context, "declined")[SECRET_REQUEST_CONTENT_KEY]["replaces"] is True


@pytest.mark.asyncio
async def test_a_key_in_another_scope_is_not_one_the_card_replaces(tmp_path: Path) -> None:
    """Only a key in the store the card's key goes to is replaced; Bob's own key for the agent is not."""
    tool, context = _asking(tmp_path)
    save_secret(get_runtime_credentials_manager(context.runtime_paths), worker_target(_BOB), "github", "ghp-bob")

    task = _start(tool, context)
    card = await _posted_card(context, task)
    secret_request_registry().resolve(_request_id(card), "declined")
    await task

    assert "replaces" not in card[SECRET_REQUEST_CONTENT_KEY]


@pytest.mark.asyncio
async def test_request_posts_card_and_returns_saved(tmp_path: Path) -> None:
    """The card goes into the thread with metadata only; the user's answer edits it and the agent learns `saved`."""
    tool, context = _asking(tmp_path)

    task = _start(tool, context)
    card = await _posted_card(context, task)
    request_id = _request_id(card)
    pending = secret_request_registry().claim(request_id, room_id=_ROOM, now=time.time())
    assert pending is not None
    assert pending.asking_device == MatrixDeviceAddress(context.client.user_id, context.client.device_id)
    secret_request_registry().resolve(request_id, "saved")
    result = json.loads(await task)

    assert (pending.requester_id, pending.agent_name, pending.target.service) == (_ALICE, "code", "github")
    assert pending.target.worker_target == worker_target()
    assert card["msgtype"] == "m.notice"
    assert card["body"] == "🔑 Code asks for your GitHub key. Open MindRoom Chat to enter it."
    assert card["m.relates_to"] == {
        "rel_type": "m.thread",
        "event_id": "$thread",
        "is_falling_back": False,
        "m.in_reply_to": {"event_id": "$request"},
    }
    assert card[SECRET_REQUEST_CONTENT_KEY] == {
        "request_id": request_id,
        "requester_id": _ALICE,
        "service": "github",
        "display_name": "GitHub",
        "hosts": ["api.github.com"],
        "reason": _REASON,
        "status": "pending",
        "expires_at": int(pending.expires_at * 1000),
    }
    assert _final_card(context, "saved")["body"] == "🔑 GitHub key saved."
    assert result["status"] == "saved"
    assert result["service"] == "github"
    assert "retry" in result["note"]
    assert "`X-Agent-Keys-Service: github`" in result["note"]


@pytest.mark.asyncio
async def test_request_declined_and_expired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A decline and an unanswered card each end the wait, edit the card, and tell the agent which it was."""
    tool, context = _asking(tmp_path)
    task = _start(tool, context)
    secret_request_registry().resolve(_request_id(await _posted_card(context, task)), "declined")
    declined = json.loads(await task)

    assert _final_card(context, "declined")["body"] == "🔑 GitHub key request declined."
    assert (declined["status"], declined["service"]) == ("declined", "github")
    assert "do not ask again" in declined["note"]

    monkeypatch.setattr(secret_requests_module, "SECRET_REQUEST_TTL_SECONDS", 0.01)
    tool, context = _asking(tmp_path)
    settled_during_edit: list[bool] = []

    async def send(**kwargs: object) -> nio.RoomSendResponse:
        content = kwargs["content"]
        assert isinstance(content, dict)
        if content.get("m.relates_to", {}).get("rel_type") == "m.replace":
            settled_during_edit.append(secret_request_registry()._requests[_request_id(content)].outcome.done())
        return nio.RoomSendResponse(_CARD, _ROOM)

    context.client.room_send.side_effect = send
    expired = await _ask(tool, context)

    assert _final_card(context, "expired")["body"] == "🔑 GitHub key request expired."
    assert (expired["status"], expired["service"]) == ("expired", "github")
    assert "15 minutes" in expired["note"]
    assert settled_during_edit == [True]


@pytest.mark.asyncio
async def test_cancelled_wait_edits_card_expired_and_discards(tmp_path: Path) -> None:
    """A stopped reply ends the wait: the card turns expired, the request is gone, and the cancellation propagates.

    The request is settled before the edit, so an answer arriving while the card turns expired is refused.
    """
    tool, context = _asking(tmp_path)
    claims_during_edit: list[object] = []

    async def send(**kwargs: object) -> nio.RoomSendResponse:
        content = kwargs["content"]
        assert isinstance(content, dict)
        if content.get("m.relates_to", {}).get("rel_type") == "m.replace":
            claim = secret_request_registry().claim(_request_id(content), room_id=_ROOM, now=time.time())
            claims_during_edit.append(claim)
        return nio.RoomSendResponse(_CARD, _ROOM)

    context.client.room_send.side_effect = send
    task = _start(tool, context)
    request_id = _request_id(await _posted_card(context, task))

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    _final_card(context, "expired")
    assert claims_during_edit == [None]
    assert secret_request_registry().claim(request_id, room_id=_ROOM, now=time.time()) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "service", "reason", "message"),
    [
        ("unknown", "gitlab", _REASON, "Unknown service 'gitlab'"),
        ("restrict-only", "github-limited", _REASON, "never takes a key"),
        ("admin-key", "openai", _REASON, "Only an administrator"),
        ("non-manager", "github", _REASON, "credential managers"),
        ("no-memberships", "github", _REASON, "cannot check"),
        ("empty-reason", "github", "  \n", "reason"),
        ("github-app", "acme", _REASON, "Acme takes no key"),
        ("separate-account", "mine", _REASON, "Google Drive takes no key; connect an account instead"),
        ("no-agent-keys", "github", _REASON, "This agent's commands do not reach Agent Keys"),
        ("not-a-user", "github", _REASON, "The requester may not use this agent"),
        ("not-a-person", "github", _REASON, "Only a person can answer a card"),
    ],
    ids=[
        "unknown",
        "restrict-only",
        "admin-key",
        "non-manager",
        "no-memberships",
        "empty-reason",
        "github-app",
        "separate-account",
        "no-agent-keys",
        "not-a-user",
        "not-a-person",
    ],
)
async def test_refuses_without_posting(
    tmp_path: Path,
    case: str,
    service: str,
    reason: str,
    message: str,
) -> None:
    """A service no key can be asked for, a requester who may not set the key, or no reason posts no card."""
    app = {"credentials_service": "acme_app", "repositories": {"acme/api": "read"}}
    services = {
        **_SERVICES,
        "openai": {**_SERVICES["openai"], "admin_key": True},
        "acme": {**_SERVICES["github"], "display_name": "Acme", "github_app": app},
    }
    agent_fields = {
        "no-agent-keys": {"tools": ["calculator", "egress_credentials"], "worker_tools": []},
        "not-a-user": {"access": {"users": [_BOB]}},
    }.get(case)
    tool, context = _asking(
        tmp_path,
        services,
        worker_scope="shared" if case == "non-manager" else "user_agent",
        agent_fields=agent_fields,
    )
    manager = get_runtime_credentials_manager(context.runtime_paths)
    if case == "restrict-only":
        limit = {"restrict_only": True, "rules": [{"host": "api.github.com", "path_prefix": "/repos/o/a"}]}
        _save_service(manager, "github-limited", limit, context.config.egress_broker.services)
    if case == "separate-account":
        save_user_service(
            manager,
            worker_target(),
            "mine",
            EgressService.model_validate({"preset": "google_drive", "oauth_separate_account": True}),
            config_services=context.config.egress_broker.services,
            oauth_providers={"google_drive"},
        )
    if case == "no-memberships":
        context = replace(context, agent_reply_memberships=None)
    if case == "not-a-person":
        # A bot account asks: no person could answer its card.
        context = replace(
            context,
            requester_id="@bridge-bot:example.org",
            config=context.config.model_copy(update={"bot_accounts": ["@bridge-bot:example.org"]}),
        )

    result = await _ask(tool, context, service, reason)

    assert result["status"] == "error"
    assert message in result["message"]
    assert result["link"] is None
    context.client.room_send.assert_not_awaited()


# A service the agent proposes, as the card shows it.
_ACME: dict[str, object] = {
    "display_name": "Acme",
    "rules": [
        {"host": "api.acme.test", "path_prefix": "/v1/", "auth": {"type": "bearer"}},
        {"host": "git.acme.test", "port": 8443, "auth": {"type": "header", "name": "X-Key"}},
    ],
    "placeholder_env": {"ACME_TOKEN": "mindroom-brokered"},
}
_ACME_SHOWN = {
    "name": "acme",
    "display_name": "Acme",
    "rules": [
        {"host": "api.acme.test", "path_prefix": "/v1/", "auth": {"type": "bearer"}},
        {"host": "git.acme.test", "path_prefix": "/", "port": 8443, "auth": {"type": "header", "name": "X-Key"}},
    ],
    "placeholder_env": {"ACME_TOKEN": "mindroom-brokered"},
}


def _propose(
    tool: EgressCredentialsTools,
    context: ToolRuntimeContext,
    new_service: dict[str, object],
    service: str = "acme",
) -> asyncio.Task[str]:
    with tool_runtime_context(context):
        return asyncio.create_task(tool.request_secret(service, _REASON, new_service=new_service))


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_scope", ["user_agent", "shared"])
async def test_a_card_proposes_a_new_service_that_only_saving_creates(
    tmp_path: Path,
    worker_scope: WorkerScope,
) -> None:
    """The card shows the proposed service's rules and env; nothing is stored until the user saves."""
    tool, context = _asking(tmp_path, worker_scope=worker_scope)
    if worker_scope == "shared":
        # On the shared agent its credential manager Bob answers for its keys.
        context = replace(context, requester_id=_BOB)

    task = _propose(tool, context, _ACME)
    card = await _posted_card(context, task)
    pending = secret_request_registry().claim(_request_id(card), room_id=_ROOM, now=time.time())
    assert pending is not None
    secret_request_registry().resolve(pending.request_id, "declined")
    await task

    content = card[SECRET_REQUEST_CONTENT_KEY]
    assert (content["service"], content["display_name"]) == ("acme", "Acme")
    assert content["hosts"] == ["api.acme.test", "git.acme.test"]
    assert content["new_service"] == _ACME_SHOWN
    assert "replaces" not in content
    assert pending.target.new_service == EgressService.model_validate({**_ACME, "oauth_provider": None})
    manager = get_runtime_credentials_manager(context.runtime_paths)
    assert load_user_services(manager, pending.target.worker_target) == {}
    assert _final_card(context, "declined")[SECRET_REQUEST_CONTENT_KEY]["new_service"] == _ACME_SHOWN


@pytest.mark.asyncio
async def test_a_proposed_preset_service_takes_a_key_not_an_account(tmp_path: Path) -> None:
    """A preset's account login is dropped: a service proposed in chat only ever uses the key the user saves."""
    tool, context = _asking(tmp_path)

    task = _propose(tool, context, {"preset": "github", "display_name": "GitHub (acme)"}, "github-acme")
    card = await _posted_card(context, task)
    pending = secret_request_registry().claim(_request_id(card), room_id=_ROOM, now=time.time())
    assert pending is not None
    secret_request_registry().resolve(pending.request_id, "declined")
    await task

    assert pending.target.new_service is not None
    assert pending.target.new_service.oauth_provider is None
    assert pending.target.new_service.authored_model_dump() == {
        "preset": "github",
        "display_name": "GitHub (acme)",
        "oauth_provider": None,
    }
    assert card[SECRET_REQUEST_CONTENT_KEY]["new_service"]["display_name"] == "GitHub (acme)"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "new_service", "message"),
    [
        pytest.param("github", _ACME, "already used by a service your administrator configured", id="config-name"),
        pytest.param("mine", _ACME, "already used by a service of your own", id="own-name"),
        pytest.param("Not A Name", _ACME, "must match", id="bad-name"),
        pytest.param("acme", {"display_name": "Acme"}, "at least one rule", id="no-rules"),
        pytest.param("acme", {**_ACME, "rules": [{"host": "x://y"}]}, "host must not contain scheme", id="bad-rule"),
        pytest.param("acme", {**_ACME, "agents": ["code"]}, "cannot set agents", id="operator-field"),
        pytest.param("acme", {**_ACME, "oauth_provider": "github"}, "cannot set oauth_provider", id="account"),
        pytest.param("acme", {**_ACME, "restrict_only": True}, "cannot set restrict_only", id="restrict-only"),
        pytest.param(
            "acme",
            {**_ACME, "placeholder_env": {"LD_PRELOAD": "x"}},
            "LD_PRELOAD is not allowed as a placeholder",
            id="placeholder",
        ),
        pytest.param(
            "acme",
            {**_ACME, "rules": [{"host": f"h{index}.acme.test", "auth": {"type": "bearer"}} for index in range(51)]},
            "at most 50 rules",
            id="too-many-rules",
        ),
        pytest.param("acme", _ACME, "these hosts cannot be used: api.acme.test, git.acme.test", id="denied-hosts"),
    ],
)
async def test_refuses_a_proposed_service_without_posting(
    tmp_path: Path,
    name: str,
    new_service: dict[str, object],
    message: str,
) -> None:
    """A proposal the Agent Keys page would refuse, or one that takes a name in use, posts no card and says why."""
    tool, context = _asking(tmp_path)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    _save_service(manager, "mine", _SERVICES["openai"], context.config.egress_broker.services)
    if message.startswith("these hosts"):
        # The operator allows only hosts its own services cover.
        broker = context.config.egress_broker.model_copy(update={"unmatched_hosts": "deny"})
        context = replace(context, config=context.config.model_copy(update={"egress_broker": broker}))

    result = json.loads(await _propose(tool, context, new_service, name))

    assert result["status"] == "error"
    assert message in result["message"]
    context.client.room_send.assert_not_awaited()
    assert set(load_user_services(manager, worker_target())) == {"mine"}


@pytest.mark.asyncio
async def test_refusal_names_the_agent_keys_page(tmp_path: Path) -> None:
    """Where the user can set the key on a page, a refusal links it, here for a service that needs host rules first."""
    tool, context = _asking(tmp_path, **_PAGE_SERVED, MINDROOM_PUBLIC_URL="https://mindroom.example.org")

    result = await _ask(tool, context, "gitlab")

    assert result["status"] == "error"
    assert "Unknown service 'gitlab'" in result["message"]
    assert result["link"] == "https://mindroom.example.org/connections/egress"
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no-chat-origin", "MINDROOM_COMPUTER_ALLOWED_ORIGINS"),
        ("no-openid-audience", "set `MINDROOM_PUBLIC_URL`"),
        ("no-openid-binding", "the homeserver binds OpenID tokens"),
        ("binding-check-failed", "the homeserver binds OpenID tokens"),
    ],
    ids=["no-chat-origin", "no-openid-audience", "no-openid-binding", "binding-check-failed"],
)
async def test_refuses_when_chat_cannot_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:
    """Without Chat allowed to call this MindRoom with a client session, nobody could answer, so no card is posted."""
    binding = {"no-openid-binding": False, "binding-check-failed": None}.get(case, True)
    monkeypatch.setattr(secret_request_cards, "homeserver_openid_binding", AsyncMock(return_value=binding))
    if case == "no-openid-audience":
        monkeypatch.setattr(secret_request_cards, "openid_audience", lambda _paths: None)
    tool, context = _asking(
        tmp_path,
        **_PAGE_SERVED,
        MINDROOM_PUBLIC_URL="https://mindroom.example.org",
        MINDROOM_COMPUTER_ALLOWED_ORIGINS="[]" if case == "no-chat-origin" else '["https://chat.example.org"]',
    )

    result = await _ask(tool, context)

    assert result["status"] == "error"
    assert message in result["message"]
    assert ("homeserver" in result["message"]) is (case in {"no-openid-binding", "binding-check-failed"})
    assert "The user can add the key on the Agent Keys page instead" in result["message"]
    assert result["link"] == "https://mindroom.example.org/connections/egress"
    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_refusal_without_a_page_says_where_the_key_goes(tmp_path: Path) -> None:
    """With no Agent Keys page to link, the refusal still reads right: the operator names the page."""
    tool, context = _asking(tmp_path, MINDROOM_COMPUTER_ALLOWED_ORIGINS="[]")

    result = await _ask(tool, context)

    assert result["link"] is None
    assert "or, when it is null, the page the operator names" in result["message"]
    context.client.room_send.assert_not_awaited()


async def _published_job_runtime(context: ToolRuntimeContext) -> ProcessRuntime:
    """Start the background job runtime of the context's storage root, which a call running in one of its jobs finds."""
    paths = context.runtime_paths
    if isinstance(context.orchestrator, _MultiAgentOrchestrator):
        instance = context.orchestrator._tool_job_runtime.publish_authorizer()
        assert instance.authorize_execution is not None
        runtime = await tool_job_runtime(paths.storage_root, authorize_execution=instance.authorize_execution)
    else:
        runtime = await tool_job_runtime(paths.storage_root)
        pin_background_tool_jobs(context.config, paths)
    register_background_runtime(paths, runtime)
    return runtime


async def _start_reply_job(
    runtime: ProcessRuntime,
    context: ToolRuntimeContext,
    operation: Callable[[], Awaitable[BackgroundOutcome]],
) -> None:
    """Start `operation` as a job of the reply `reply`, inside the context's tool calls."""
    with tool_runtime_context(context):
        await start_job(
            runtime,
            "ask",
            tool_name="request_secret",
            depth=0,
            adapter={},
            owner=job_owner(),
            operation=operation,
            reply_id="reply",
        )


async def _sends(context: ToolRuntimeContext, count: int) -> list[dict[str, object]]:
    """Return the events the tool sent once there are `count` of them."""
    while context.client.room_send.await_count < count:  # noqa: ASYNC110 - the job sends from its own task
        await asyncio.sleep(0)
    return _sent(context)


@pytest.mark.asyncio
async def test_stop_before_the_card_is_posted_posts_none(tmp_path: Path) -> None:
    """A Stop of the reply that started the call's job, before the call posts its card, cancels the job without one."""
    tool, context = _asking(tmp_path)
    runtime = await _published_job_runtime(context)
    go = asyncio.Event()

    async def ask_later() -> BackgroundOutcome:
        await go.wait()
        return BackgroundOutcome("completed", await tool.request_secret("github", _REASON))

    try:
        await _start_reply_job(runtime, context, ask_later)
        await runtime.cancel_stopped_reply("reply")
        go.set()
        await asyncio.wait_for(wait_for_status(runtime, "ask", "cancelled"), JOB_TEST_TIMEOUT)
    finally:
        await runtime.shutdown()

    context.client.room_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_withdraws_both_cards_of_a_job_after_one_is_answered(tmp_path: Path) -> None:
    """Two cards in one job: answering one leaves the job waiting on the other, so Stop still expires that card."""
    tool, context = _asking(tmp_path)
    runtime = await _published_job_runtime(context)

    async def ask_both() -> BackgroundOutcome:
        results = await asyncio.gather(tool.request_secret("github", _REASON), tool.request_secret("openai", _REASON))
        return BackgroundOutcome("completed", json.dumps(results))

    try:
        await _start_reply_job(runtime, context, ask_both)
        cards = await asyncio.wait_for(_sends(context, 2), JOB_TEST_TIMEOUT)
        await asyncio.wait_for(wait_for_status(runtime, "ask", "awaiting_approval"), JOB_TEST_TIMEOUT)
        github, openai = sorted(cards, key=lambda card: card[SECRET_REQUEST_CONTENT_KEY]["service"])
        secret_request_registry().resolve(_request_id(github), "saved")
        answered = (await asyncio.wait_for(_sends(context, 3), JOB_TEST_TIMEOUT))[2]

        assert answered["m.new_content"][SECRET_REQUEST_CONTENT_KEY]["status"] == "saved"
        assert runtime._entries["ask"].job.status == "awaiting_approval"

        await runtime.cancel_stopped_reply("reply")
        await asyncio.wait_for(wait_for_status(runtime, "ask", "cancelled"), JOB_TEST_TIMEOUT)
    finally:
        await runtime.shutdown()

    withdrawn = _sent(context)[3]
    assert withdrawn["m.new_content"][SECRET_REQUEST_CONTENT_KEY] == {
        **openai[SECRET_REQUEST_CONTENT_KEY],
        "status": "expired",
    }
    # The answer route claims before anything else, so it answers this request 404.
    assert secret_request_registry().claim(_request_id(openai), room_id=_ROOM, now=time.time()) is None


@pytest.mark.asyncio
async def test_stop_withdraws_the_card_of_a_background_job(tmp_path: Path) -> None:
    """Run as a background job, the call waits on its card as an approval does, so the reply's Stop expires the card."""
    tool, context = _asking(tmp_path)
    runtime = await _published_job_runtime(context)

    async def ask() -> BackgroundOutcome:
        return BackgroundOutcome("completed", await tool.request_secret("github", _REASON))

    try:
        await _start_reply_job(runtime, context, ask)
        await asyncio.wait_for(wait_for_status(runtime, "ask", "awaiting_approval"), JOB_TEST_TIMEOUT)
        request_id = _request_id(_sent(context)[0])

        await runtime.cancel_stopped_reply("reply")
        await asyncio.wait_for(wait_for_status(runtime, "ask", "cancelled"), JOB_TEST_TIMEOUT)
    finally:
        await runtime.shutdown()

    _final_card(context, "expired")
    assert secret_request_registry().claim(request_id, room_id=_ROOM, now=time.time()) is None
    assert request_id not in secret_request_registry()._requests


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reply", [True, False], ids=["reply-stop", "task-cancel"])
async def test_a_stopped_job_card_refuses_claims_before_wait_cleanup(tmp_path: Path, stop_reply: bool) -> None:
    """Admission closes even while the runtime lock prevents the human wait from unwinding."""
    tool, context = _asking(tmp_path)
    runtime = await _published_job_runtime(context)
    registry = secret_request_registry()

    async def ask() -> BackgroundOutcome:
        return BackgroundOutcome("completed", await tool.request_secret("github", _REASON))

    try:
        await _start_reply_job(runtime, context, ask)
        await asyncio.wait_for(wait_for_status(runtime, "ask", "awaiting_approval"), JOB_TEST_TIMEOUT)
        request_id = _request_id(_sent(context)[0])
        entry = runtime._entries["ask"]
        task = entry.task
        assert task is not None
        async with runtime._lock:
            stop = asyncio.create_task(runtime.cancel_stopped_reply("reply")) if stop_reply else None
            if not stop_reply:
                task.cancel()
            await asyncio.sleep(0)  # Let Stop mark the control or cancellation reach the waiting call.
            assert not entry.control.cancelled
            assert entry.control.reply_stopped if stop_reply else task.cancelling()
            claimed = registry.claim(request_id, room_id=_ROOM, now=time.time())
            if claimed is not None:
                registry.release(request_id)  # Do not leave the drain waiting for an answer on regression.
        if stop is not None:
            await asyncio.wait_for(stop, JOB_TEST_TIMEOUT)
        await asyncio.wait_for(_sends(context, 2), JOB_TEST_TIMEOUT)
    finally:
        await runtime.shutdown()

    assert claimed is None
    _final_card(context, "expired")


@pytest.mark.asyncio
async def test_a_save_that_fails_after_expiry_ends_the_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the claimed answer's save fails and gives the claim back, nobody can answer, so the card expires at once."""
    monkeypatch.setattr(secret_requests_module, "SECRET_REQUEST_TTL_SECONDS", 0.2)
    tool, context = _asking(tmp_path)
    task = _start(tool, context)
    request_id = _request_id(await _posted_card(context, task))
    assert secret_request_registry().claim(request_id, room_id=_ROOM, now=time.time()) is not None

    await asyncio.sleep(0.3)  # The request expires while its claimed answer is still being saved.
    assert not task.done()
    secret_request_registry().release(request_id)
    result = json.loads(await asyncio.wait_for(task, 5))

    assert result["status"] == "expired"
    _final_card(context, "expired")


@pytest.mark.asyncio
async def test_an_answer_saving_as_the_wait_ends_is_not_expired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key the route claimed before the TTL and stores just after it is reported and shown as saved."""
    monkeypatch.setattr(secret_requests_module, "SECRET_REQUEST_TTL_SECONDS", 0.2)
    tool, context = _asking(tmp_path)
    task = _start(tool, context)
    request_id = _request_id(await _posted_card(context, task))
    assert secret_request_registry().claim(request_id, room_id=_ROOM, now=time.time()) is not None

    await asyncio.sleep(0.3)  # The TTL elapses while the claimed answer is still being saved.
    assert not task.done()
    secret_request_registry().resolve(request_id, "saved")
    result = json.loads(await task)

    assert result["status"] == "saved"
    assert _final_card(context, "saved")["body"] == "🔑 GitHub key saved."


@pytest.mark.asyncio
async def test_stop_drains_a_claim_before_the_card_reaches_a_final_state(tmp_path: Path) -> None:
    """Repeated cancellation doesn't discard a card or mark it expired while its accepted answer is being saved."""
    tool, context = _asking(tmp_path)
    task = _start(tool, context)
    request_id = _request_id(await _posted_card(context, task))
    registry = secret_request_registry()
    pending = registry.claim(request_id, room_id=_ROOM, now=time.time())
    assert pending is not None
    try:
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not pending.outcome.done()
        assert not task.done()
        assert len(_sent(context)) == 1
    finally:
        registry.resolve(request_id, "saved")
        with pytest.raises(asyncio.CancelledError):
            await task
    _final_card(context, "saved")
    assert registry.claim(request_id, room_id=_ROOM, now=time.time()) is None


@pytest.mark.asyncio
async def test_room_mode_posts_without_a_thread_relation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn in the room itself gets its card in the room."""
    monkeypatch.setattr(secret_requests_module, "SECRET_REQUEST_TTL_SECONDS", 0.01)
    tool, context = _asking(tmp_path, room_mode=True)

    await _ask(tool, context)

    assert "m.relates_to" not in _sent(context)[0]


@pytest.mark.asyncio
async def test_failed_post_discards_the_request(tmp_path: Path) -> None:
    """A card that could not be sent is an error, and nobody can answer its request."""
    tool, context = _asking(tmp_path)
    context.client.room_send.return_value = nio.RoomSendError("server unavailable")

    result = await _ask(tool, context)

    assert result["status"] == "error"
    assert secret_request_registry().claim(_request_id(_sent(context)[0]), room_id=_ROOM, now=time.time()) is None


@pytest.mark.asyncio
async def test_failed_edit_keeps_the_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A card that cannot be edited is logged, without the reason, and the agent still learns the outcome."""
    monkeypatch.setattr(secret_requests_module, "SECRET_REQUEST_TTL_SECONDS", 0.01)
    tool, context = _asking(tmp_path)
    context.client.room_send.side_effect = [
        nio.RoomSendResponse(_CARD, _ROOM),
        nio.RoomSendError("server unavailable"),
    ]

    with capture_logs() as logs:
        result = await _ask(tool, context)

    assert result["status"] == "expired"
    assert [entry["event"] for entry in logs if entry["event"] == "secret_request_edit_failed"] == [
        "secret_request_edit_failed",
    ]
    assert [entry for entry in logs if _REASON in repr(entry)] == []


_GITHUB_ACME: dict[str, object] = {
    "preset": "github",
    "oauth_provider": None,
    "restrict_to_rules": True,
    "rules": [{"host": "api.github.com", "path_prefix": "/repos/mindroom-ai/", "auth": {"type": "bearer"}}],
}
_EDIT = {"restrict_to_rules": False}
_UPDATE_AUTH = {
    "rule": {"action": "update", "number": 1, "port": 8443, "auth": {"type": "header", "name": "X-Example"}},
}
_REMOVE_RULE = {"rule": {"action": "remove", "number": 2}}
_PRIVATE_AUTH = {
    "host": "api.github.com",
    "path_prefix": "/unrelated",
    "auth": {"type": "header", "name": "X-Private", "template": "invented-private-template {secret}"},
}
_ADD_PATH = {
    "rule": {"action": "add", "host": "API.GITHUB.COM.", "path_prefix": "/v1/decisions", "auth": {"type": "bearer"}},
}


def _file_config_payload(context: ToolRuntimeContext) -> dict[str, Any]:
    return context.config.authored_model_dump() | {"models": {"default": {"provider": "ollama", "id": "test-model"}}}


def _with_edit_policy(context: ToolRuntimeContext) -> ToolRuntimeContext:
    """Give unit-only turns an explicit published-policy provider, independent of tool fallback behavior."""
    orchestrator = Mock(spec=OrchestratorRuntime)
    orchestrator.config = context.config
    orchestrator.hold_agent_keys_edit_config = Mock(side_effect=nullcontext)
    orchestrator.hold_published_config = Mock(side_effect=lambda _: nullcontext(context.config))
    return replace(context, orchestrator=orchestrator)


def _with_embedded_policy(
    context: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any] | None = None,
) -> tuple[ToolRuntimeContext, FastAPI]:
    """Start the bot and the real API on a policy which the API can later replace independently."""
    paths = context.runtime_paths
    app = make_api_app(paths)
    monkeypatch.setattr(api_main, "app", app)
    save_config(request_for(app), _file_config_payload(context) if payload is None else payload)
    config, _ = config_lifecycle.read_app_committed_runtime_config(app)
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    context = replace(
        context,
        config=config,
        orchestrator=runtime,
        agent_reply_memberships=runtime.agent_reply_memberships,
    )
    return context, app


def _embedded_shared_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    service: dict[str, object] | None = None,
) -> tuple[EgressCredentialsTools, ToolRuntimeContext, FastAPI, CredentialsManager, ResolvedWorkerTarget]:
    """Publish an Alice-managed shared store with one authored service and no key yet."""
    tool, context = _asking(
        tmp_path,
        services={},
        worker_scope="shared",
        agent_fields={"credential_managers": [_ALICE]},
    )
    context, app = _with_embedded_policy(context, monkeypatch)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    target = worker_target(scope="shared")
    _save_service(manager, "github-acme", _GITHUB_ACME if service is None else service, target=target)
    return tool, context, app, manager, target


def _configured_egress_tools(context: ToolRuntimeContext, target: ResolvedWorkerTarget) -> dict[str, JobTool]:
    """Build the functions and retained authority from the applied registry, as agent assembly does."""
    config, paths = context.current_config, context.runtime_paths
    tools = config_plugins(config, paths).tools
    entry = next(
        item for item in resolve_agent_tools(config, "code", tools).candidates() if item.name == "egress_credentials"
    )
    toolkit = get_tool_by_name(
        entry.name,
        paths,
        tools=tools,
        worker_target=target,
        runtime_config=config,
        tool_config_overrides=entry.tool_config_overrides,
    )
    return toolkit_job_tools(toolkit, authored_name=entry.name, snapshot=authority_snapshot(config, "code"))


def _bound_egress_call(
    context: ToolRuntimeContext,
    tool: JobTool,
    **arguments: object,
) -> AbstractContextManager[None]:
    owner = context.execution_identity
    return authorized_tool_call(
        owner,
        JobCall(
            tool=tool,
            arguments=arguments,
            context=ToolCallContext(run_id="run", session_id=context.session_id, user_id=owner.requester_id),
            team=False,
        ),
    )


def _list_as_granted(
    tool: EgressCredentialsTools,
    context: ToolRuntimeContext,
    target: ResolvedWorkerTarget,
    service: str,
) -> dict[str, object]:
    listing = _configured_egress_tools(context, target)["list_egress_credentials"]
    with _bound_egress_call(context, listing, rules_for=service):
        return _list(tool, context, service)


async def _edit_turn(
    tool: EgressCredentialsTools,
    service: str,
    patch: dict[str, object],
    *,
    authored: dict[str, JobTool] | None = None,
) -> dict[str, object]:
    if authored is None:
        authored = toolkit_job_tools(tool, authored_name="egress_credentials")
    model = ScriptedModel(
        [calls(tool_call("edit_egress_service", "edit-1", service=service, edit_service=patch)), answer("done")],
    )
    record = await run_job_turn(job_actor(*authored.values()), model)
    [result] = record.tools or []
    return json.loads(str(result.result))


async def _edit_through_operator_policy(
    tool: EgressCredentialsTools,
    context: ToolRuntimeContext,
    runtime: ProcessRuntime,
    approvals: ApprovalManager,
) -> dict[str, object]:
    """Publish and answer the genuinely paused reply's policy card before resuming through job admission."""
    function = gated_functions(tool, context.config, approvals_as_jobs=True)["edit_egress_service"]
    authored = toolkit_job_tools(tool, authored_name="egress_credentials")[function.name]
    actor = job_actor(replace(authored, function=function), name="code")
    args = {"service": "github-acme", "edit_service": _EDIT}
    paused = await run_job_turn(actor, ScriptedModel([calls(tool_call(function.name, "edit-1", **args))]))
    assert paused.status is RunStatus.paused
    [requirement] = paused.requirements or []
    plan = await plan_approval_calls(
        ((requirement.tool_execution, "code"),),
        config=context.config,
        runtime_paths=context.runtime_paths,
        requester_id=_ALICE,
        toolkit_owners={("code", function.name): "egress_credentials"},
        room_id=_ROOM,
        thread_id="$thread",
    )
    responder = runtime.journal.principal("code@shared")
    await responder.admit(
        InboundEvent(
            event_id="$request",
            room_id=_ROOM,
            thread_id="$thread",
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=_ALICE,
            origin_server_ts=1000,
            source={"type": "m.room.message", "content": {"msgtype": "m.text", "body": "Edit the service"}},
        ),
    )
    continuation = approval_continuation(
        approval_id="edit-policy",
        run_id=paused.run_id,
        session_id=paused.session_id,
        entity_name="code",
        room_id=_ROOM,
        requester_id=_ALICE,
        sources=ResponseSources(("$request",), ("$request",)),
        calls=plan.calls,
        state="waiting",
        runtime_generation="runtime",
    )
    assert await paused_for_approval(responder, continuation) is not None
    await publish_generation(
        continuation,
        plan,
        config=context.config,
        runtime_paths=context.runtime_paths,
        store=responder.approvals,
        target=context.target,
        failure_reason="Policy card publication failed",
        retry_sources=lambda *_: None,
    )
    assert approvals.cards is not None
    card = await wait_for_pending_card(approvals.cards.approvals, room_id=_ROOM, card_event_id="$policy")
    assert card.owner_kind == "reply"
    await _settle_edit(approvals, card, "approved")
    settled = await responder.approvals.approval_continuation(continuation.approval_id)
    assert settled is not None
    assert settled.calls[0].decision == ApprovalDecision.APPROVED
    resumed = await resume_job_turn(actor, ScriptedModel([answer("done")]), paused)
    [result] = resumed.tools or []
    return json.loads(str(result.result))


async def _settle_edit(approvals: ApprovalManager, card: ApprovalCardView, decision: str) -> None:
    if decision == "expired":
        await approvals.expire_cards(lambda *_: True, reason=TIMEOUT_REASON)
        return
    resolved = await handle_card_response_for_test(
        approvals,
        room_id=_ROOM,
        sender_id=_ALICE,
        card_event_id=card.card_event_id,
        status="denied" if decision == "denied" else "approved",
        reason="Not this time." if decision == "denied" else None,
        authorize_responder=lambda _: True,
    )
    assert resolved.recorded_status == ("denied" if decision == "denied" else "approved")


async def _assert_disjoint_rule_routing(
    context: ToolRuntimeContext,
    target: ResolvedWorkerTarget,
    tmp_path: Path,
    *,
    restricted: bool,
) -> None:
    """Exercise the actual HTTP relay's route/refusal without opening a socket or reading a saved key."""
    operator = context.current_config.egress_broker
    manager = get_runtime_credentials_manager(context.runtime_paths)
    rules = EgressRules(operator=operator, effective=effective_config(operator, manager, target))
    claims = WorkerClaims.from_worker_target(target)
    assert claims is not None
    entry = AuditEntry(claims, "request", "GET", "api.github.com", "/v1/decisions")
    with closing(AuditLog(tmp_path / "routing.sqlite")) as audit:
        relay = Relay(
            audit=audit,
            rules_provider=lambda _: rules,
            manage_url=None,
            scope_info=lambda _: ScopeInfo(shared=True, managers=(_ALICE,), personal_page=False),
            dial_policy=DialPolicy(),
            max_body_bytes=1000,
        )
        writer = Mock(spec=asyncio.StreamWriter)
        peer = Peer.serving(asyncio.StreamReader(), writer)
        peer.reader.feed_data(b"GET /v1/decisions HTTP/1.1\r\nHost: api.github.com\r\n\r\n")
        await peer.next_event()
        routed = await relay.route(peer, entry, 443, [])
    if restricted:
        assert routed is None
        response = b"".join(call.args[0] for call in writer.write.call_args_list)
        assert response.startswith(b"HTTP/1.1 403 ")
        assert json.loads(response.split(b"\r\n\r\n", 1)[1])["error"] == "path_not_allowed"
        assert entry.service == "operator"
    else:
        assert routed is not None
        assert routed[1].match is not None
        assert routed[1].match.service == "github-acme"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision",
    [
        "approved",
        "denied",
        "expired",
        "system-denied",
        "system-expired",
        "save-error",
        "stale",
        "scope-changed",
        "stop",
        "policy-only",
        "labels",
        "restrict",
        "shared-add",
        "personal-update",
        "personal-remove",
        "stale-key",
        "stale-preset",
        "preset-add",
        "revoked-manager",
        "committed-revocation",
        "watcher-revocation",
        "comment-reload",
        "unrelated-policy",
        "exclude-edit",
        "include-list-only",
        "restricted-add",
        "policy-changed",
    ],
)
async def test_service_edit_requires_an_exact_job_approval(  # noqa: C901, PLR0912, PLR0915 - full review-to-routing flow
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
) -> None:
    """The generic card reviews the exact edits; approval saves them without touching the key."""
    grant_removed = decision in {"exclude-edit", "include-list-only"}
    published_add = decision in {"comment-reload", "unrelated-policy"}
    published = grant_removed or published_add or decision in {"committed-revocation", "watcher-revocation"}
    shared = published or decision in {"shared-add", "restricted-add", "revoked-manager"}
    operator = {"rules": [{**_GITHUB_ACME["rules"][0], "path_prefix": "/approved"}]}
    if decision == "restricted-add":
        operator["restrict_to_rules"] = True
    scope = "shared" if shared else ("user" if decision == "personal-update" else "user_agent")
    tool, context = _asking(
        tmp_path,
        services={"operator": operator} if decision in {"shared-add", "restricted-add"} else {},
        worker_scope=scope,
        agent_fields=({"credential_managers": [_ALICE]} if shared else {"private": {"per": scope}}),
        MINDROOM_PUBLIC_URL="https://mindroom.example",
        **_PAGE_SERVED,
    )
    app = None
    paths = context.runtime_paths
    if published:
        context, app = _with_embedded_policy(context, monkeypatch)
        old_config = context.config
        if decision == "comment-reload":
            runtime_owner = context.orchestrator
            assert isinstance(runtime_owner, _MultiAgentOrchestrator)
            bot = AgentBot(
                AgentMatrixUser("code", "@mindroom_code:example.org", "Code", None),
                rooms=[],
                orchestrator=runtime_owner,
            )
            bot.client = context.client
            bot_context = bot.tool_runtime_support.build_context(context.target, user_id=_ALICE)
            assert bot_context is not None
            assert bot_context.orchestrator is runtime_owner
            # The real reload path publishes the comment to the API but does not replace the bot config.
            paths.config_path.write_text(
                "# Comment only\n" + paths.config_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            assert await runtime_owner.config_reload._update_config() is False
            current, _ = config_lifecycle.read_app_committed_runtime_config(app)
            assert bot_context.current_config is old_config
            assert current.source_fingerprint != old_config.source_fingerprint
            context = bot_context
    else:
        context = _with_edit_policy(context)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    target = worker_target(scope=scope)
    started = {**_GITHUB_ACME}
    patch: dict[str, object] = _EDIT
    expected_review = {
        "service": "github-acme",
        "restrict_to_rules": "true → false",
        "effect": "Other requests to these hosts may now pass, possibly with another service's key or account; "
        "this key's destinations do not change.",
    }
    if decision == "labels":
        started.update(display_name=None, description="old")
        patch = {"display_name": "x", "description": "new"}
        expected_review = {"service": "github-acme", "display_name": 'null → "x"', "description": '"old" → "new"'}
    if decision == "restrict":
        started["restrict_to_rules"] = False
        patch = {"restrict_to_rules": True}
        expected_review.update(
            restrict_to_rules="false → true",
            effect="On matching hosts and ports, requests not covered by any of your personal rules will be blocked.",
        )
    if shared or decision in {"stale-key", "stale-preset", "preset-add", "policy-changed"}:
        patch = _ADD_PATH
    added_host = "reports.ops.example.test" if decision in {"stale-preset", "preset-add"} else "api.github.com"
    if decision in {"stale-preset", "preset-add"}:
        started.pop("rules")
        patch = {"rule": {**_ADD_PATH["rule"], "host": added_host}}
    if decision == "personal-update":
        patch = _UPDATE_AUTH
        started["rules"] = [*started["rules"], _PRIVATE_AUTH]
    if decision == "personal-remove":
        patch = _REMOVE_RULE
        started["rules"] = [*started["rules"], _ADD_PATH["rule"] | {"host": "api.github.com"}]
        del started["rules"][1]["action"]
    if decision in {"shared-add", "restricted-add"}:
        started["restrict_to_rules"] = False
    _save_service(manager, "github-acme", started, target=target)
    if decision in {"shared-add", "restricted-add"}:
        # It is a different user service that imposes the restriction, not the one being edited.
        sibling = {"rules": [{**started["rules"][0], "path_prefix": "/sibling"}], "restrict_to_rules": True}
        _save_service(manager, "sibling", sibling, target=target)
    should_save = published_add or decision in {
        "approved",
        "labels",
        "restrict",
        "shared-add",
        "restricted-add",
        "personal-update",
        "personal-remove",
        "preset-add",
    }

    def stored_entry(name: str = "github-acme") -> dict[str, object]:
        document = load_egress_document(manager, target, _USER_SERVICES_CREDENTIAL_SERVICE)
        assert document is not None
        return document["services"][name]

    before = stored_entry()
    sibling_before = stored_entry("sibling") if decision in {"shared-add", "restricted-add"} else None
    save_secret(manager, target, "github-acme", _SECRET)
    key_path = egress_key_path(manager, target, "github-acme")
    assert key_path is not None
    key_bytes, mtime = key_path.read_bytes(), key_path.stat().st_mtime_ns

    def route(path: str, port: int = 443, host: str = "api.github.com") -> Route:
        operator = context.current_config.egress_broker
        broker = effective_config(operator, manager, target)
        return route_request(EgressRules(operator=operator, effective=broker), host, port, path)

    initial_route = route("/rate_limit")
    assert initial_route.refusal == (
        None if decision in {"restrict", "stale-preset", "preset-add"} else "path_not_allowed"
    )
    assert initial_route.restricted_by_operator is (decision == "restricted-add")
    if decision in {"shared-add", "restricted-add"}:
        not_yet_allowed = route("/v1/decisions")
        assert not_yet_allowed.refusal == "path_not_allowed"
        assert not_yet_allowed.restricted_by == ("operator" if decision == "restricted-add" else "sibling")
    runtime = await _published_job_runtime(context)
    authored = _configured_egress_tools(context, target) if published else None
    cards = runtime.journal.principal("router@shared")
    initial: asyncio.Future[MatrixDelivery] = asyncio.get_running_loop().create_future()

    async def send(delivery: MatrixDelivery) -> str:
        if delivery.stage is DeliveryStage.INITIAL:
            if delivery.payload.get("approval_target") != "background_script":
                return "$policy"
            initial.set_result(delivery)
            return "$edit"
        return f"$final-{delivery.delivery_id}"

    approvals = approval_manager_for_test(
        context.runtime_paths,
        cards=cards,
        send_approval_delivery=send,
        prepare_approval_event=AsyncMock(side_effect=lambda _room, _thread, content, _sender: content),
        sender_bot=lambda _entity, _room: object(),
    )
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: approvals)
    failed_write = Mock(side_effect=OSError(errno.ENOSPC, "No space left on device", "/secret/internal/path"))
    if decision == "policy-only":
        context.config.tool_approval.rules = [
            ApprovalRuleConfig(match="edit_egress_service", action="require_approval"),
        ]
    else:
        start_auto_approve(
            context.runtime_paths,
            room_id=_ROOM,
            thread_id="$thread",
            requester_id=_ALICE,
            duration=timedelta(minutes=5),
        )
    owner = context.execution_identity
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                reply = asyncio.create_task(
                    _edit_through_operator_policy(tool, context, runtime, approvals)
                    if decision == "policy-only"
                    else _edit_turn(tool, "github-acme", patch, authored=authored),
                )
                ready, _ = await asyncio.wait(
                    {initial, reply},
                    timeout=JOB_TEST_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                assert initial in ready, reply.result() if reply in ready else "No approval card posted"
                content = initial.result().payload
                card = await wait_for_pending_card(cards.approvals, room_id=_ROOM, card_event_id="$edit")
                [job] = await runtime.list_jobs(owner=owner, depth=0)
                assert (card.owner_kind, job.status) == ("job", "awaiting_approval")
                assert job.adapter[PRE_EXECUTION_APPROVAL_KEY] is True
                assert content["background_run_id"] == tool_job_run_id(job.job_id)
                assert content["background_call_id"] == "edit-1"
                assert content["explicit_confirmation"]
                assert "auto_approve_options" not in content
                sweep = await approvals.pending_card_event_ids(
                    room_id=_ROOM,
                    thread_id="$thread",
                    approver_user_id=_ALICE,
                )
                assert not sweep
                if "rule" in patch:
                    review = content["arguments"]
                    assert set(review) == {"target", "rule", "effect"}
                    assert ("Shared" if shared else "Personal") in review["target"]
                    assert 'service "github-acme" on agent "code"' in review["target"]
                    assert added_host in review["rule"]
                    assert "saved key is unchanged" in review["effect"]
                    if decision != "personal-remove":
                        assert "only if administrator policy allows" in review["effect"]
                    assert "which paths this store allows" in review["effect"]
                    if decision == "personal-update":
                        assert review["rule"] == (
                            'Update rule 1: "api.github.com", any port, path prefix "/repos/mindroom-ai/"; '
                            'bearer in header "Authorization" → "api.github.com", port 8443, '
                            'path prefix "/repos/mindroom-ai/"; header "X-Example" (key as-is)'
                        )
                    elif decision == "personal-remove":
                        assert "Remove rule 2" in review["rule"]
                        assert "will no longer permit sending it" in review["effect"]
                    else:
                        assert f"Add rule {len(EgressService.model_validate(started).rules) + 1}" in review["rule"]
                        assert "/v1/decisions" in review["rule"]
                        if decision in {"stale-preset", "preset-add"}:
                            assert "replaces the inherited github rules" in review["effect"]
                    assert "invented-private-template" not in json.dumps(content)
                    assert "sibling" not in json.dumps(review)
                    assert _SECRET not in json.dumps(content)
                else:
                    assert content["arguments"] == expected_review
                assert stored_entry() == before
                if decision == "save-error":
                    monkeypatch.setattr(user_services, "save_egress_document", failed_write)
                if decision == "revoked-manager":
                    context.config.agents["code"].credential_managers = [_BOB]
                if decision == "committed-revocation":
                    assert app is not None
                    save_edited_config(
                        request_for(app),
                        lambda payload: payload["agents"]["code"].pop("credential_managers"),
                    )
                if decision == "watcher-revocation":
                    payload = _file_config_payload(context)
                    payload["agents"]["code"].pop("credential_managers")
                    paths.config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
                    # Unpublished direct edits do not replace live policy.
                    assert "rules" in _list_as_granted(tool, context, target, "github-acme")
                    assert load_published_config(paths, api_enabled=True).loaded
                if decision in {"committed-revocation", "watcher-revocation"}:
                    assert app is not None
                    current, _ = config_lifecycle.read_app_committed_runtime_config(app)
                    assert not current.agents["code"].credential_managers
                    assert context.current_config.agents["code"].credential_managers == [_ALICE]
                    assert "rules" not in _list_as_granted(tool, context, target, "github-acme")
                if grant_removed:
                    assert app is not None
                    assert authored is not None
                    filters = (
                        {"exclude_tools": ["edit_egress_service"]}
                        if decision == "exclude-edit"
                        else {"include_tools": ["list_egress_credentials", "request_secret"]}
                    )
                    save_edited_config(
                        request_for(app),
                        lambda payload: payload["agents"]["code"].update(
                            tools=["shell", {"egress_credentials": filters}],
                        ),
                    )
                    current, _ = config_lifecycle.read_app_committed_runtime_config(app)
                    reloaded = replace(context, config=current, config_provider=None)
                    assert "edit_egress_service" not in _configured_egress_tools(reloaded, target)
                    assert "edit_egress_service" in authored
                    assert _entry(_list(tool, context), "github-acme")["configured"] is True
                if decision == "unrelated-policy":
                    assert app is not None
                    save_edited_config(
                        request_for(app),
                        lambda payload: payload["agents"]["code"].update(instructions=["unrelated"]),
                    )
                if decision == "policy-changed":
                    context.config.egress_broker.unmatched_hosts = "deny"
                if decision == "stale-key":
                    save_secret(manager, target, "github-acme", "invented-rotated-key")
                    key_bytes, mtime = key_path.read_bytes(), key_path.stat().st_mtime_ns
                if decision == "stale-preset":
                    monkeypatch.setitem(EGRESS_PRESETS["github"], "display_name", "Changed preset")
                if decision == "stale":
                    before = {**before, "description": "Changed on Agent Keys"}
                    _save_service(manager, "github-acme", before)
                if decision == "scope-changed":
                    context.config.agents["code"] = AgentConfig(
                        display_name="Code",
                        worker_scope="shared",
                        tools=["shell", "egress_credentials"],
                    )
                if decision == "stop":
                    await runtime.cancel(job.job_id, owner=owner, depth=0)
                    await asyncio.wait_for(asyncio.gather(reply, return_exceptions=True), JOB_TEST_TIMEOUT)
                elif decision in {"system-denied", "system-expired"}:
                    await cards.approvals.resolve_approval_call(
                        card.call,
                        requested_status="expired" if decision == "system-expired" else "denied",
                        reason="Unavailable.",
                    )
                    result = await asyncio.wait_for(reply, JOB_TEST_TIMEOUT)
                    assert result["status"] == "error"
                    assert "Unavailable. Use the Agent Keys page" in str(result["message"])
                else:
                    await _settle_edit(approvals, card, "denied" if decision == "policy-only" else decision)
                    result = await asyncio.wait_for(reply, JOB_TEST_TIMEOUT)
                    if decision in {"denied", "policy-only", "expired"}:
                        reason = TIMEOUT_REASON if decision == "expired" else "Not this time."
                        assert result == {"status": "declined", "message": reason}
                    else:
                        assert result["status"] == ("saved" if should_save else "error")
                    recorded = await cards.approvals.detached_decision(card.call)
                    assert recorded is not None
                    assert recorded.arguments_digest == approval_arguments_digest(
                        {"review": content["arguments"], "approver": _ALICE},
                    )
                    if decision in {"stale", "stale-key", "stale-preset"}:
                        assert "changed" in str(result["message"])
                    if decision in {"revoked-manager", "committed-revocation", "watcher-revocation"}:
                        assert "credential managers" in str(result["message"])
                    if decision == "policy-changed":
                        assert "administrator" in str(result["message"])
                    if decision == "scope-changed":
                        assert "personal" in str(result["message"])
                    if decision == "save-error":
                        failed_write.assert_called_once()
                        assert "Could not save the service change. Use the Agent Keys page" in str(result["message"])
                        assert result["link"] == "https://mindroom.example/connections/egress"
                        assert "/secret/internal/path" not in json.dumps(result)
    finally:
        await runtime.shutdown()
        await approvals.shutdown()
        if published:
            assert isinstance(context.orchestrator, _MultiAgentOrchestrator)
            context.orchestrator._tool_job_runtime.release_instance()

    if published_add or decision in {"shared-add", "restricted-add", "preset-add"}:
        prior_rules = EgressService.model_validate(before).rules
        assert stored_entry() == {
            **before,
            "rules": [
                *[rule.model_dump(exclude_unset=True) for rule in prior_rules],
                {"host": added_host, "path_prefix": "/v1/decisions", "auth": {"type": "bearer"}},
            ],
        }
        if decision in {"shared-add", "restricted-add"}:
            await _assert_disjoint_rule_routing(context, target, tmp_path, restricted=decision == "restricted-add")
        else:
            match = route("/v1/decisions", host=added_host).match
            assert match is not None
            assert match.service == "github-acme"
            assert match.auth.type == "bearer"
    elif decision == "personal-update":
        updated, unrelated = before["rules"]
        assert stored_entry() == {
            **before,
            "rules": [{**updated, "port": 8443, "auth": {"type": "header", "name": "X-Example"}}, unrelated],
        }
        path = "/repos/mindroom-ai/app"
        assert route(path).match is None
        match = route(path, port=8443).match
        assert match is not None
        assert match.service == "github-acme"
        headers, _ = inject_credentials([], path.encode(), match.auth, _SECRET)
        assert headers == [(b"x-example", _SECRET.encode())]
    elif decision == "personal-remove":
        assert stored_entry() == {**before, "rules": before["rules"][:1]}
        assert route("/v1/decisions").refusal == "path_not_allowed"
    else:
        assert stored_entry() == ({**before, **patch} if should_save else before)
    assert (key_path.read_bytes(), key_path.stat().st_mtime_ns) == (key_bytes, mtime)
    if sibling_before is not None:
        assert stored_entry("sibling") == sibling_before
    if decision == "restrict":
        personal_refusal = route("/rate_limit")
        assert personal_refusal.refusal == "path_not_allowed"
        assert personal_refusal.restricted_by_operator is False
    if decision == "approved":
        public = route("/rate_limit")
        assert (public.refusal, public.match) == (None, None)
        private = route("/repos/mindroom-ai/app/pulls")
        assert private.match is not None
        assert private.match.service == "github-acme"
        operator = EgressService.model_validate(_GITHUB_ACME)
        broker = context.config.egress_broker.model_copy(update={"services": {"operator": operator}})
        rules = EgressRules(operator=broker, effective=effective_config(broker, manager, target))
        operator_refusal = route_request(rules, "api.github.com", 443, "/rate_limit")
        assert operator_refusal.refusal == "path_not_allowed"
        assert operator_refusal.restricted_by_operator is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "patch", "message"),
    [
        ("disabled", _EDIT, "API-key"),
        ("own", {"enabled": False}, "only"),
        ("own", {"rules": []}, "only"),
        ("own", {**_ADD_PATH, **_EDIT}, "mixed"),
        ("own", {"rule": []}, "object"),
        ("own", {"rule": {"action": "replace", "number": 1}}, "one rule action"),
        ("own", {"rule": {"action": "remove", "number": True}}, "integer"),
        ("own", {"rule": {"action": "remove", "number": 1}}, "last rule"),
        (
            "own",
            {
                "rule": {
                    "action": "add",
                    "host": "API.GITHUB.COM.",
                    "path_prefix": "/repos/mindroom-ai/",
                    "auth": {"type": "query", "name": "key"},
                },
            },
            "overlaps",
        ),
        ("own", {"rule": {"action": "update", "number": 1, "host": "API.GITHUB.COM."}}, "no changes"),
        ("own", {"rule": {"action": "update", "number": 1, "auth": {"type": "header"}}}, "invalid"),
        ("own", {"rule": {"action": "update", "number": 1, "host": "api.github.com@other.test"}}, "review"),
        ("own", {"rule": {"action": "update", "number": 1, "path_prefix": "/switch\u202ehere"}}, "review"),
        (
            "own",
            {"rule": {"action": "update", "number": 1, "path_prefix": "/ghp_abcdefghijklmnopqrstuvwxyz0123456789"}},
            "review",
        ),
        ("private-auth", {"rule": {"action": "update", "number": 2, "auth": {"type": "bearer"}}}, "review"),
        ("shared", _ADD_PATH, "credential managers"),
        ("agent-request", _ADD_PATH, "Only a person"),
        ("unscoped", _ADD_PATH, "named shared"),
        ("own", {"preset": "openai"}, "only"),
        ("own", {"restrict_to_rules": "false"}, "boolean"),
        ("own", {"restrict_to_rules": True}, "no changes"),
        ("own", {"description": "switch\u202ehere"}, "review"),
        ("own", {"description": "ghp_abcdefghijklmnopqrstuvwxyz0123456789"}, "review"),
        ("own", {"description": "x" * 1800}, "review"),
        ("own", {**_EDIT, "description": "Also change the description"}, "review"),
        ("config", _EDIT, "administrator"),
        ("shadowed", _EDIT, "administrator"),
        ("oauth", _EDIT, "API-key"),
        ("admin_key", _EDIT, "administrator"),
        ("github_app", _EDIT, "administrator"),
        ("restrict_only", _EDIT, "API-key"),
        ("shared", _EDIT, "personal"),
        ("unknown", _EDIT, "Unknown"),
        ("foreign", _EDIT, "Unknown"),
        ("inline", _EDIT, "managed conversation job"),
        ("unavailable", _EDIT, "unavailable"),
    ],
)
async def test_refused_service_edits_never_ask_or_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    patch: dict[str, object],
    message: str,
) -> None:
    """Unsupported services and unreviewable edits give a page fallback without posting a card."""
    configured = {
        "config": {},
        "shadowed": {},
        "admin_key": {"admin_key": True},
        "github_app": {
            "github_app": {"credentials_service": "acme_app", "repositories": {"acme/api": "read"}},
        },
    }.get(case)
    tool, context = _asking(
        tmp_path,
        {"github-acme": {**_GITHUB_ACME, **configured}} if configured is not None else {},
        worker_scope="shared" if case == "shared" else "user_agent",
        agent_fields={"private": None, "worker_scope": None} if case == "unscoped" else None,
    )
    if case != "unavailable":
        context = _with_edit_policy(context)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    target = worker_target()
    if case == "unscoped":
        tool = _tool(context.runtime_paths, worker_scope=None)
    if case == "agent-request":
        [agent_id] = sorted(managed_entity_user_ids("code", context.config, context.runtime_paths))
        context = replace(context, requester_id=agent_id)
    if case == "private-auth":
        _save_service(manager, "github-acme", {**_GITHUB_ACME, "rules": [*_GITHUB_ACME["rules"], _PRIVATE_AUTH]})
    if case == "disabled":
        _save_service(manager, "github-acme", {**_GITHUB_ACME, "enabled": False})
        assert "github-acme" not in _statuses(_list(tool, context))
    if case in {"own", "inline", "shadowed", "unavailable"}:
        _save_service(manager, "github-acme", _GITHUB_ACME)
    if case == "foreign":
        save_user_service(
            manager,
            worker_target(_BOB),
            "github-acme",
            EgressService.model_validate(_GITHUB_ACME),
            config_services={},
            oauth_providers=(),
        )
    if case == "oauth":
        save_user_service(
            manager,
            target,
            "github-acme",
            EgressService(preset="github"),
            config_services={},
            oauth_providers={"github"},
        )
    if case == "restrict_only":
        _save_service(manager, "github-acme", {"preset": "github", "restrict_only": True})
    before = load_user_services(manager, target)
    runtime = await (tool_job_runtime(tmp_path) if case == "inline" else _published_job_runtime(context))
    approvals = AsyncMock()
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: approvals)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                result = await _edit_turn(tool, "github-acme", patch)
    finally:
        await runtime.shutdown()
    assert result["status"] == "error"
    assert message in str(result["message"])
    assert "Agent Keys page" in str(result["message"])
    approvals.request_background_approval.assert_not_called()
    assert "invented-private-template" not in json.dumps(result)
    assert "ghp_abcdefghijklmnopqrstuvwxyz0123456789" not in json.dumps(result)
    assert load_user_services(manager, target) == before


@pytest.mark.asyncio
async def test_rule_discovery_is_on_demand_and_for_the_current_store_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named lookup shows ordered summaries only while the requester can manage that store."""
    basic = {"host": "api.github.com", "port": 8443, "auth": {"type": "basic", "username": "invented-private-name"}}
    service = {**_GITHUB_ACME, "rules": [basic, _PRIVATE_AUTH]}
    tool, context, _, manager, target = _embedded_shared_service(tmp_path, monkeypatch, service=service)
    save_secret(manager, target, "github-acme", _SECRET)
    with tool_runtime_context(context):
        assert tool.list_egress_credentials() == tool.list_egress_credentials(rules_for=None)
    assert "rules" not in _entry(_list(tool, context), "github-acme")
    listing = _configured_egress_tools(context, target)["list_egress_credentials"]
    model = ScriptedModel([calls(tool_call(listing.function.name, "list-1", rules_for="github-acme")), answer("done")])
    runtime = await _published_job_runtime(context)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                record = await run_job_turn(job_actor(listing, name="code"), model)
        [result] = record.tools or []
    finally:
        await runtime.shutdown()
        assert isinstance(context.orchestrator, _MultiAgentOrchestrator)
        context.orchestrator._tool_job_runtime.release_instance()
    assert json.loads(str(result.result)) == {
        "service": "github-acme",
        "rules": [
            {"number": 1, "host": "api.github.com", "port": 8443, "path_prefix": "/", "auth_type": "basic"},
            {
                "number": 2,
                "host": "api.github.com",
                "path_prefix": "/unrelated",
                "auth_type": "template",
                "auth_name": "X-Private",
            },
        ],
    }
    context.config.agents["code"].credential_managers = [_BOB]
    denied = _list_as_granted(tool, context, target, "github-acme")
    assert denied["status"] == "error"
    assert "rules" not in denied
    [agent_id] = sorted(managed_entity_user_ids("code", context.config, context.runtime_paths))
    assert "rules" not in _list_as_granted(tool, replace(context, requester_id=agent_id), target, "github-acme")


@pytest.mark.asyncio
async def test_personal_rule_edit_rechecks_live_membership_for_the_canonical_requester(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bridge sender may edit Alice's store while admitted, but not after Stop or losing membership."""
    alias = "@bridge-alice:example.org"
    _, context = _asking(tmp_path, services={})
    paths = context.runtime_paths
    payload = _file_config_payload(context)
    payload["authorization"] = {"aliases": {_ALICE: [alias]}}
    payload["agents"]["code"]["access"] = {"members_of_rooms": ["project"]}
    payload["rooms"] = {"project": {"display_name": "Project"}}
    context, _ = _with_embedded_policy(replace(context, requester_id=alias), monkeypatch, payload)
    config = context.config
    memberships = context.agent_reply_memberships
    assert memberships is not None
    state = MatrixState.load(runtime_paths=paths)
    state.add_room("project", _ROOM, "#project:example.org", "Project")
    save_matrix_state(state, paths)
    observer = make_matrix_client_mock(user_id=OBSERVER_USER_ID)
    observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[_ROOM])
    observer.joined_members.return_value = joined_members_response(_ROOM, alias)
    await refresh_memberships(memberships, config, paths, observer)

    manager = get_runtime_credentials_manager(paths)
    target = worker_target()
    bound = worker_target(alias)
    tool = EgressCredentialsTools(runtime_paths=paths, worker_target=bound)
    _save_service(manager, "github-acme", _GITHUB_ACME)
    assert "rules" in _list_as_granted(tool, context, bound, "github-acme")
    prepare = egress_credentials_module._prepare_edit
    empty_key = prepare(context, bound, "github-acme", _ADD_PATH)
    assert "No key is saved; this edit adds none." in empty_key.review
    save_secret(manager, target, "github-acme", _SECRET)
    key_path = egress_key_path(manager, target, "github-acme")
    assert key_path is not None
    real_open = type(key_path).open

    def no_key_open(path: Path, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - pass through the file interface
        assert path != key_path, "A rule edit opened the key file"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(type(key_path), "open", no_key_open)
    baseline = prepare(context, bound, "github-acme", _ADD_PATH)
    assert baseline.approver == _ALICE
    assert baseline.slot == key_path
    with job_control_context(JobControl(reply_stopped=True)), pytest.raises(asyncio.CancelledError):
        prepare(context, bound, "github-acme", _ADD_PATH, baseline=baseline)
    memberships.apply_member_event(
        config,
        _ROOM,
        member_event(alias, "leave", previous="join"),
        control_user_id=OBSERVER_USER_ID,
    )
    assert "rules" not in _list_as_granted(tool, context, bound, "github-acme")
    with pytest.raises(ValueError, match="requester may not use"):
        prepare(context, bound, "github-acme", _ADD_PATH, baseline=baseline)
    assert len(load_user_services(manager, target)["github-acme"].rules) == 1


@pytest.mark.asyncio
async def test_published_alias_must_agree_with_the_bot_before_discovery_or_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newly published alias cannot confer management authority until the bot recognizes it too."""
    tool, context = _asking(
        tmp_path,
        services={},
        worker_scope="shared",
        agent_fields={"credential_managers": [_ALICE]},
    )
    alias = "@bridge-alice:example.org"
    payload = _file_config_payload(context)
    payload["agents"]["code"]["access"]["users"].append(alias)
    context, app = _with_embedded_policy(replace(context, requester_id=alias), monkeypatch, payload)
    target = worker_target(alias, scope="shared")
    _save_service(get_runtime_credentials_manager(context.runtime_paths), "github-acme", _GITHUB_ACME, target=target)
    save_edited_config(request_for(app), lambda data: data.update(authorization={"aliases": {_ALICE: [alias]}}))
    runtime = await _published_job_runtime(context)
    approvals = AsyncMock()
    monkeypatch.setattr(approval_manager, "get_approval_store", lambda: approvals)
    try:
        async with execution_resources():
            with tool_runtime_context(context):
                authored = _configured_egress_tools(context, target)
                edit = await _edit_turn(tool, "github-acme", _ADD_PATH, authored=authored)
        assert edit["status"] == "error"
        assert "requester changed" in str(edit["message"])
        approvals.request_background_approval.assert_not_called()
        assert _entry(_list(tool, context), "github-acme")["source"] == "user"
        with _bound_egress_call(context, authored["list_egress_credentials"], rules_for="github-acme"):
            assert "rules" not in _list(tool, context, "github-acme")
    finally:
        await runtime.shutdown()
        assert isinstance(context.orchestrator, _MultiAgentOrchestrator)
        context.orchestrator._tool_job_runtime.release_instance()


@pytest.mark.asyncio
async def test_script_style_rule_discovery_refuses_without_an_exact_grant_after_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The script resolver still sees bot policy but its ordinary non-job dispatch cannot disclose numbered rules."""
    tool, context, app, _, target = _embedded_shared_service(tmp_path, monkeypatch)
    assert "rules" in _list_as_granted(tool, context, target, "github-acme")
    save_edited_config(
        request_for(app),
        lambda data: data["agents"]["code"].update(
            tools=["shell", {"egress_credentials": {"exclude_tools": ["list_egress_credentials"]}}],
        ),
    )
    denied = _list_as_granted(tool, context, target, "github-acme")
    assert denied["status"] == "error"
    assert "rules" not in denied
    grant = ScriptToolGrant("egress_credentials", "list_egress_credentials")
    published, _ = config_lifecycle.read_app_committed_runtime_config(app)
    assert resolve_current_script_tool(replace(context, config=published, config_provider=None), grant) is None
    script_tool = resolve_current_script_tool(context, grant)
    assert script_tool is not None
    call = ToolCallContext(run_id="script", session_id=DETACHED_SESSION_ID, user_id=_ALICE)
    with tool_execution_scope(context):
        ordinary = await run_tool_call(script_tool.function, {}, call, middleware=())
        named = await run_tool_call(script_tool.function, {"rules_for": "github-acme"}, call, middleware=())
    assert ordinary.succeeded
    assert _entry(json.loads(str(ordinary.value)), "github-acme")["source"] == "user"
    assert named.succeeded
    result = json.loads(str(named.value))
    assert result["status"] == "error"
    assert "rules" not in result


@pytest.mark.parametrize("binding", ["wrong-function", "wrong-service", "old-argument", "enclosing"])
def test_rule_discovery_requires_the_entering_named_list_grant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    binding: str,
) -> None:
    """Neither an unrelated retained call nor an inherited grant authorizes this lookup."""
    tool, context, _, _, target = _embedded_shared_service(tmp_path, monkeypatch)
    authored = _configured_egress_tools(context, target)
    function = "request_secret" if binding == "wrong-function" else "list_egress_credentials"
    service = "other" if binding == "wrong-service" else "github-acme"
    if function == "request_secret":
        args = {"service": service, "reason": "invented"}
    else:
        args = {"service" if binding == "old-argument" else "rules_for": service}
    with (
        _bound_egress_call(context, authored[function], **args),
        enclosing_grant() if binding == "enclosing" else nullcontext(),
    ):
        result = _list(tool, context, "github-acme")
    assert result["status"] == "error"
    assert "rules" not in result


@pytest.mark.parametrize(
    "change",
    ["deleted-generated", "failed-load", "unavailable", "unloaded", "other-runtime", "no-api"],
)
def test_rule_discovery_requires_valid_published_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """An old bot cannot disclose rules or prepare a card without the live policy and roster."""
    tool, context = _asking(
        tmp_path,
        services={},
        worker_scope="shared",
        agent_fields={"credential_managers": [_ALICE]},
    )
    paths = context.runtime_paths
    payload = _file_config_payload(context)
    if change == "deleted-generated":
        payload["agents"]["creator"] = {**payload["agents"].pop("code"), "created_agents_per_owner": 1}
        roster = personal_agent_roster_path(paths)
        roster.parent.mkdir(parents=True, exist_ok=True)
        roster.write_text(
            json.dumps({"created": [{"agent_name": "code", "creator": "creator", "owner": _ALICE, "edits": {}}]}),
            encoding="utf-8",
        )
    context, app = _with_embedded_policy(context, monkeypatch, payload)
    old_config = context.config
    manager = get_runtime_credentials_manager(paths)
    target = worker_target(scope="shared")
    _save_service(manager, "github-acme", _GITHUB_ACME, target=target)
    assert "rules" in _list_as_granted(tool, context, target, "github-acme")
    if change == "deleted-generated":
        assert old_config.generated_agent_owners("code") == (_ALICE,)
        delete_created_agent(old_config, paths, agent_name="code", requester_id=_ALICE)
    elif change == "failed-load":
        paths.config_path.write_text("invented-private-config-detail: [", encoding="utf-8")
        assert load_published_config(paths, api_enabled=True).error is not None
    elif change == "unavailable":
        monkeypatch.setattr(api_main, "app", FastAPI())
    elif change == "unloaded":
        monkeypatch.setattr(api_main, "app", make_api_app(paths))
    elif change == "other-runtime":
        config_lifecycle.publish_runtime_paths(
            config_lifecycle.require_api_state(app),
            _runtime_paths(tmp_path / "other"),
        )
        save_config(request_for(app), payload)
    else:
        assert isinstance(context.orchestrator, _MultiAgentOrchestrator)
        context.orchestrator.api_enabled = False
    assert context.current_config.agents["code"].credential_managers == [_ALICE]
    result = _list_as_granted(tool, context, target, "github-acme")
    assert result["status"] == "error"
    assert "rules" not in result
    with pytest.raises(ValueError, match=r"unavailable|generated agent") as refused:
        egress_credentials_module._prepare_edit(context, target, "github-acme", _ADD_PATH)
    assert "invented-private-config-detail" not in str(refused.value)


@pytest.mark.parametrize("mutation", ["config", "watcher", "rotate", "delete"])
def test_approved_rule_write_excludes_concurrent_policy_commit_or_key_write(  # noqa: C901, PLR0915 - one edit and multiple writer paths
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    """A competing writer cannot land in the final approval-check-to-save window."""
    _, context, app, manager, target = _embedded_shared_service(tmp_path, monkeypatch)
    paths = context.runtime_paths
    save_secret(manager, target, "github-acme", _SECRET)
    key_path = egress_key_path(manager, target, "github-acme")
    assert key_path is not None
    prior_key = key_path.stat()
    prepare = egress_credentials_module._prepare_edit
    baseline = prepare(context, target, "github-acme", _ADD_PATH)
    if mutation == "config":
        with pytest.raises(ValueError, match="tool grant"):
            prepare(context, target, "github-acme", _ADD_PATH, baseline=baseline)
    checked, finish_edit, attempting, wrote = Event(), Event(), Event(), Event()

    def delayed_save(
        manager: CredentialsManager,
        target: ResolvedWorkerTarget | None,
        name: str,
        document: dict[str, Any],
    ) -> None:
        checked.set()
        assert finish_edit.wait(10)
        assert not wrote.is_set()
        assert key_path.stat() == prior_key
        save_egress_document(manager, target, name, document)

    if mutation == "config":
        bind = config_lifecycle.bind_current_request_snapshot

        def mark_bind(request: Request) -> config_lifecycle.ApiSnapshot:
            attempting.set()
            return bind(request)

        monkeypatch.setattr(config_lifecycle, "bind_current_request_snapshot", mark_bind)
    if mutation == "watcher":

        def mark_load(paths: RuntimePaths) -> ConfigLoad:
            attempt = load_config_attempt(paths)
            attempting.set()  # The watcher reads disk before taking the publication lock.
            return attempt

        monkeypatch.setattr(config_lifecycle, "load_config_attempt", mark_load)

    def competing_write() -> None:
        if mutation in {"rotate", "delete"}:
            attempting.set()
        if mutation == "config":
            save_edited_config(request_for(app), lambda data: data["agents"]["code"].pop("credential_managers"))
        elif mutation == "watcher":
            payload = _file_config_payload(context)
            payload["agents"]["code"].pop("credential_managers")
            paths.config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            assert load_published_config(paths, api_enabled=True).loaded
        elif mutation == "rotate":
            save_secret(manager, target, "github-acme", "invented-rotated-key")
        else:
            delete_secret(manager, target, "github-acme")
        wrote.set()

    monkeypatch.setattr(user_services, "save_egress_document", delayed_save)
    tool = _configured_egress_tools(context, target)["edit_egress_service"]

    def approved_edit() -> None:
        with _bound_egress_call(context, tool, service="github-acme", edit_service=_ADD_PATH):
            prepare(context, target, "github-acme", _ADD_PATH, baseline=baseline)

    with ThreadPoolExecutor(max_workers=2) as pool:
        edit = pool.submit(approved_edit)
        try:
            assert checked.wait(5)
            writer = pool.submit(competing_write)
            assert attempting.wait(5)
            assert not wrote.wait(0.3)
        finally:
            finish_edit.set()
        edit.result(timeout=5)
        writer.result(timeout=5)
    assert wrote.is_set()
    assert len(load_user_services(manager, target)["github-acme"].rules) == 2
    if mutation in {"config", "watcher"}:
        current, _ = config_lifecycle.read_app_committed_runtime_config(app)
        assert not current.agents["code"].credential_managers
        assert key_path.stat() == prior_key
    elif mutation == "rotate":
        assert key_path.stat() != prior_key
    else:
        assert not key_path.exists()


_BEARER_REPORTS = {"host": "reports.ops.example.test", "path_prefix": "/reports", "auth": {"type": "bearer"}}
_QUERY_REPORTS = {"host": "reports.ops.example.test", "auth": {"type": "query", "name": "invented-private-param"}}


@pytest.mark.parametrize(
    ("action", "fields", "other_service", "other_selector", "refused"),
    [
        ("add", {"path_prefix": "/reports"}, "same", {}, True),  # same selector, different auth
        ("remove", {}, "same", {}, True),  # uncovers query fallback
        ("update", {"path_prefix": "/archive"}, "same", {}, True),  # moving away uncovers fallback
        ("update", {"path_prefix": "/"}, "same", {}, True),  # moving onto identical selector
        ("update", {"path_prefix": "/archive/daily"}, "same", {"path_prefix": "/archive"}, True),
        ("add", {"path_prefix": "/reports/monthly"}, "user", {}, True),
        ("remove", {}, "operator", {"host": "*.ops.example.test", "port": 443}, True),
        ("add", {"path_prefix": "/reports-old"}, "operator", {"path_prefix": "/reports"}, False),
        ("remove", {}, "user", {"host": "*.ops.example.test", "port": 8443}, False),
        ("remove", {}, "user", {"host": "*.example.test"}, False),  # exactly one wildcard label
        ("remove", {}, "disabled", {}, False),
    ],
)
def test_rule_review_refuses_overlapping_broker_selectors_without_details(
    tmp_path: Path,
    action: str,
    fields: dict[str, object],
    other_service: str,
    other_selector: dict[str, object],
    refused: bool,
) -> None:
    """A one-rule card must not conceal a competing way the broker could send a credential."""
    competing = {**_QUERY_REPORTS, **other_selector}
    # An add starts without the bearer rule, except in the duplicate-selector case.
    first = {**_BEARER_REPORTS, "port": 443}
    patch: dict[str, object] = {"action": action, **fields}
    if action == "add":
        patch |= {"host": first["host"], "port": first["port"], "auth": {"type": "header", "name": "X-Key"}}
    else:
        patch["number"] = 1
    quiet = {**_BEARER_REPORTS, "host": "other.example.test"}
    rules = [quiet] if action == "add" and other_service != "same" else [first, quiet]
    if other_service == "same":
        rules.append(competing)
    other: dict[str, object] = {"rules": [competing]}
    if other_service == "disabled":
        other["enabled"] = False
    _, context = _asking(tmp_path, services={"other": other} if other_service == "operator" else {})
    manager = get_runtime_credentials_manager(context.runtime_paths)
    target = worker_target()
    _save_service(manager, "reports", {"rules": rules}, context.config.egress_broker.services)
    if other_service in {"user", "disabled"}:
        _save_service(manager, "other", other)
    save_secret(manager, target, "reports", _SECRET)
    before = load_user_services(manager, target)
    prepare = egress_credentials_module._prepare_edit
    context = _with_edit_policy(context)
    if refused:
        with pytest.raises(ValueError, match="overlaps") as result:
            prepare(context, target, "reports", {"rule": patch})
        assert "invented-private-param" not in str(result.value)
    else:
        assert action.title() in prepare(context, target, "reports", {"rule": patch}).review
    assert load_user_services(manager, target) == before


@pytest.mark.parametrize("failed_read", [1, 2], ids=["initial-read", "save-guard"])
def test_reviewed_edit_read_failure_preserves_document_and_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_read: int,
) -> None:
    """Neither the initial read nor the physical save guard can fail open."""
    _, context = _asking(tmp_path, services={})
    context = _with_edit_policy(context)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    target = worker_target()
    siblings = {"disabled": {**_GITHUB_ACME, "enabled": False}, "invalid": {"rules": "invalid"}}
    service = _USER_SERVICES_CREDENTIAL_SERVICE
    save_egress_document(manager, target, service, {"services": {"github-acme": _GITHUB_ACME, **siblings}})
    save_secret(manager, target, "github-acme", _SECRET)
    key = egress_key_path(manager, target, "github-acme")
    assert key is not None
    key_bytes, key_stat = key.read_bytes(), key.stat()
    path = scoped_credentials_path(service, credentials_manager=manager, worker_target=target)
    document_bytes, document_mtime = path.read_bytes(), path.stat().st_mtime_ns
    prepare = egress_credentials_module._prepare_edit
    baseline = prepare(context, target, "github-acme", _ADD_PATH)
    tool = _configured_egress_tools(context, target)["edit_egress_service"]
    read_payload = credential_storage._read_credentials_payload
    reads = 0

    def fail_once(file: Path) -> bytes | None:
        nonlocal reads
        if file == path:
            reads += 1
            if reads == failed_read:
                raise OSError(errno.EIO, "invented transient read failure")
        return read_payload(file)

    with (
        monkeypatch.context() as patch,
        _bound_egress_call(context, tool, service="github-acme", edit_service=_ADD_PATH),
    ):
        patch.setattr(credential_storage, "_read_credentials_payload", fail_once)
        error, message = (
            (ValueError, "Unknown service") if failed_read == 1 else (OSError, "invented transient read failure")
        )
        with pytest.raises(error, match=message):
            prepare(context, target, "github-acme", _ADD_PATH, baseline=baseline)
    assert reads == failed_read
    assert (path.read_bytes(), path.stat().st_mtime_ns) == (document_bytes, document_mtime)
    assert key.stat() == key_stat
    assert key.read_bytes() == key_bytes


def test_rule_review_checks_siblings_even_with_cached_empty_store(tmp_path: Path) -> None:
    """A stale empty merge is not evidence that the authored rule has no sibling overlap."""
    _, context = _asking(tmp_path, services={})
    context = _with_edit_policy(context)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    target = worker_target()
    assert not effective_config(context.config.egress_broker, manager, target).services
    rule = {"host": "api.github.com", "path_prefix": "/v1/decisions", "auth": {"type": "bearer"}}
    entries = {"github-acme": _GITHUB_ACME, "other": {"rules": [rule]}}
    save_egress_document(manager, target, _USER_SERVICES_CREDENTIAL_SERVICE, {"services": entries})
    with pytest.raises(ValueError, match="overlaps"):
        egress_credentials_module._prepare_edit(context, target, "github-acme", _ADD_PATH)


_PUBLIC_RULE = {"host": "api.example.test", "port": 443, "path_prefix": "/public", "auth": {"type": "bearer"}}
_OTHER_HOST_RULE = {**_PUBLIC_RULE, "host": "other.example.test"}


@pytest.mark.parametrize(
    ("case", "before_blocked", "after_blocked", "refused"),
    [
        ("remove", True, False, True),
        ("move-port", True, False, True),
        ("add", False, True, True),
        ("move-host", False, True, True),
        ("same-host-add", True, True, False),
        ("sibling-covers", True, True, False),
        ("path-auth-only", True, True, False),
        ("non-restricting", False, False, False),
    ],
)
def test_rule_review_checks_store_restriction_coverage(
    tmp_path: Path,
    case: str,
    before_blocked: bool,
    after_blocked: bool,
    refused: bool,
) -> None:
    """Even a disjoint path can gain or lose a different credential when host coverage changes."""
    operator = {"rules": [{**_PUBLIC_RULE, "host": "*.example.test", "path_prefix": "/private"}]}
    _, context = _asking(tmp_path, services={"invented-hidden-operator": operator})
    context = _with_edit_policy(context)
    manager = get_runtime_credentials_manager(context.runtime_paths)
    broker = context.config.egress_broker
    target = worker_target()
    rules = [_OTHER_HOST_RULE, _PUBLIC_RULE] if case not in {"add", "move-host"} else [_OTHER_HOST_RULE]
    if case == "move-host":
        rules.append({**_PUBLIC_RULE, "host": "third.example.test"})
    start = {"rules": rules, "restrict_to_rules": case != "non-restricting"}
    _save_service(manager, "reports", start, broker.services)
    if case == "sibling-covers":
        sibling = {**_PUBLIC_RULE, "path_prefix": "/sibling"}
        _save_service(manager, "sibling", {"rules": [sibling], "restrict_to_rules": True}, broker.services)
    if case in {"add", "same-host-add"}:
        added = _PUBLIC_RULE if case == "add" else {**_PUBLIC_RULE, "path_prefix": "/extra"}
        operation = {"action": "add", **added}
        changed = [*rules, added]
    elif case in {"move-host", "move-port", "path-auth-only"}:
        fields = {
            "move-host": {"host": "api.example.test"},
            "move-port": {"port": 8443},
            "path-auth-only": {"path_prefix": "/updated", "auth": {"type": "header", "name": "X-Invented"}},
        }[case]
        operation = {"action": "update", "number": 2, **fields}
        changed = [rules[0], {**rules[1], **fields}]
    else:
        operation = {"action": "remove", "number": 2}
        changed = rules[:1]

    effective = effective_config(broker, manager, target)
    candidate = EgressService.model_validate({**start, "rules": changed})
    edited = effective.model_copy(update={"services": {**effective.services, "reports": candidate}})
    for config, blocked in [(effective, before_blocked), (edited, after_blocked)]:
        route = route_request(EgressRules(broker, config), "api.example.test", 443, "/private", agent_name="code")
        if blocked:
            assert route.refusal == "path_not_allowed"
            assert not route.restricted_by_operator
        else:
            assert route.refusal is None
            assert route.match is not None
            assert route.match.service == "invented-hidden-operator"

    prepare = egress_credentials_module._prepare_edit
    if refused:
        with pytest.raises(ValueError, match="restriction coverage") as result:
            prepare(context, target, "reports", {"rule": operation})
        assert "invented-hidden-operator" not in str(result.value)
        assert "/private" not in str(result.value)
    else:
        assert (
            prepare(context, target, "reports", {"rule": operation}).candidate_effective == candidate.model_dump_json()
        )
    assert effective_config(broker, manager, target).services["reports"] == effective.services["reports"]


async def _run_retained_edit(
    context: ToolRuntimeContext,
    target: ResolvedWorkerTarget,
    *,
    executor: ThreadPoolExecutor | None = None,
    service: str = "github-acme",
    patch: dict[str, object] | None = None,
) -> dict[str, object]:
    """Enter the exact configured call using its registered live execution authorizer."""
    runtime = context.orchestrator
    assert isinstance(runtime, _MultiAgentOrchestrator)
    retained = _configured_egress_tools(context, target)["edit_egress_service"]
    tool = retained.toolkit
    assert isinstance(tool, EgressCredentialsTools)
    patch = _ADD_PATH if patch is None else patch
    runtime._tool_job_runtime.publish_authorizer()
    try:
        with (
            tool_runtime_context(context),
            _bound_egress_call(
                context,
                retained,
                service=service,
                edit_service=patch,
            ),
        ):
            check_current_execution_authority(require_live=True)
            async with owned_sync_tool_completion(executor):
                return json.loads(await tool.edit_egress_service(service, patch))
    finally:
        runtime._tool_job_runtime.release_instance()


@pytest.mark.asyncio
async def test_approved_edits_serialize_after_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A peer's approved write waits instead of being mistaken for a reload."""
    _, context, _, manager, target = _embedded_shared_service(tmp_path, monkeypatch)
    _save_service(manager, "other", {"rules": [_OTHER_HOST_RULE]}, target=target)
    other_patch = {"rule": {**_ADD_PATH["rule"], "host": _OTHER_HOST_RULE["host"]}}
    waiting = asyncio.Queue[asyncio.Event]()
    saving, second_approved = asyncio.Event(), asyncio.Event()
    finish = Event()
    loop = asyncio.get_running_loop()

    async def approve(*_args: object, **_kwargs: object) -> tuple[str, None]:
        release = asyncio.Event()
        waiting.put_nowait(release)
        await release.wait()
        if saving.is_set():
            second_approved.set()
        return "approved", None

    def save(
        manager: CredentialsManager,
        target: ResolvedWorkerTarget | None,
        name: str,
        document: dict[str, Any],
    ) -> None:
        loop.call_soon_threadsafe(saving.set)
        assert finish.wait(10)
        save_egress_document(manager, target, name, document)

    monkeypatch.setattr(egress_credentials_module, "ask_tool_call_review", approve)
    monkeypatch.setattr(user_services, "save_egress_document", save)
    async with asyncio.timeout(JOB_TEST_TIMEOUT), asyncio.TaskGroup() as tasks:
        try:
            first = tasks.create_task(_run_retained_edit(context, target))
            allow_first = await waiting.get()
            second = tasks.create_task(_run_retained_edit(context, target, service="other", patch=other_patch))
            allow_second = await waiting.get()
            allow_first.set()
            await saving.wait()
            allow_second.set()
            await second_approved.wait()
        finally:
            finish.set()
    assert first.result() == {"status": "saved", "service": "github-acme"}
    assert second.result() == {"status": "saved", "service": "other"}
    services = load_user_services(manager, target)
    assert len(services["github-acme"].rules) == len(services["other"].rules) == 2


@pytest.mark.asyncio
async def test_approved_edit_refuses_admitted_bot_reload_after_dashboard_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admitted A-to-B bot transition still owns publication after the dashboard restores A."""
    _, context, app, manager, target = _embedded_shared_service(tmp_path, monkeypatch)
    runtime = context.orchestrator
    assert isinstance(runtime, _MultiAgentOrchestrator)
    save_secret(manager, target, "github-acme", _SECRET)
    key_path = egress_key_path(manager, target, "github-acme")
    assert key_path is not None
    prior_key = (key_path.read_bytes(), key_path.stat().st_mtime_ns)
    review_ready, approve = asyncio.Event(), asyncio.Event()
    admitted, publish = asyncio.Event(), asyncio.Event()

    async def review(*_args: object, **_kwargs: object) -> tuple[str, None]:
        review_ready.set()
        await approve.wait()
        return "approved", None

    async def apply(_old: Config, plan: ConfigUpdatePlan) -> bool:
        assert not plan.new_config.agents["code"].credential_managers
        admitted.set()
        await publish.wait()
        runtime._publish_config(plan, None)
        return False

    monkeypatch.setattr(egress_credentials_module, "ask_tool_call_review", review)
    monkeypatch.setattr(runtime.config_reload, "apply_update_plan", apply)
    monkeypatch.setattr(runtime.config_reload, "after_reload", AsyncMock())
    payload = _file_config_payload(context)
    reply = asyncio.create_task(_run_retained_edit(context, target))
    reload = None
    try:
        await asyncio.wait_for(review_ready.wait(), JOB_TEST_TIMEOUT)
        save_edited_config(request_for(app), lambda data: data["agents"]["code"].pop("credential_managers"))
        reload = asyncio.create_task(runtime.config_reload._update_config())
        await asyncio.wait_for(admitted.wait(), JOB_TEST_TIMEOUT)
        save_config(request_for(app), payload)
        dashboard, _ = config_lifecycle.read_app_committed_runtime_config(app)
        assert (
            dashboard.agents["code"].credential_managers
            == runtime.config.agents["code"].credential_managers
            == [_ALICE]
        )
        approve.set()
        result = await asyncio.wait_for(reply, JOB_TEST_TIMEOUT)
        assert result["status"] == "error"
        assert "Use the Agent Keys page instead" in str(result["message"])
        assert runtime.config is context.config
    finally:
        publish.set()
        approve.set()
        if reload is not None:
            await asyncio.wait_for(reload, JOB_TEST_TIMEOUT)
        await asyncio.gather(reply, return_exceptions=True)
    assert not runtime.config.agents["code"].credential_managers
    assert len(load_user_services(manager, target)["github-acme"].rules) == 1
    assert (key_path.read_bytes(), key_path.stat().st_mtime_ns) == prior_key


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_approved_edit_holds_bot_publication_until_leaf_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    """Bot publication cannot land after the final checks, even if the tool task is cancelled."""
    _, context, _, manager, target = _embedded_shared_service(tmp_path, monkeypatch)
    runtime = context.orchestrator
    assert isinstance(runtime, _MultiAgentOrchestrator)
    leaf_started, attempted, publishing = asyncio.Event(), asyncio.Event(), asyncio.Event()
    finish = Event()
    loop = asyncio.get_running_loop()
    old = runtime.config
    new = old.model_copy(deep=True)
    new.agents["code"].credential_managers = []

    def save(
        manager: CredentialsManager,
        target: ResolvedWorkerTarget | None,
        name: str,
        document: dict[str, Any],
    ) -> None:
        loop.call_soon_threadsafe(leaf_started.set)
        assert finish.wait(10)
        assert runtime.config is old
        save_egress_document(manager, target, name, document)

    async def apply(_old: Config, plan: ConfigUpdatePlan) -> bool:
        publishing.set()
        runtime._publish_config(plan, None)
        return False

    async def reload() -> bool:
        attempted.set()
        return await runtime.config_reload._apply_config_update_steps(
            fully_applied_config=old,
            requested_config=new,
            repair_config=None,
            requested_plan=None,
        )

    monkeypatch.setattr(egress_credentials_module, "ask_tool_call_review", AsyncMock(return_value=("approved", None)))
    monkeypatch.setattr(user_services, "save_egress_document", save)
    monkeypatch.setattr(runtime.config_reload, "apply_update_plan", apply)
    reply = asyncio.create_task(_run_retained_edit(context, target))
    update = None
    try:
        await asyncio.wait_for(leaf_started.wait(), JOB_TEST_TIMEOUT)
        if cancel:
            reply.cancel()
        update = asyncio.create_task(reload())
        await asyncio.wait_for(attempted.wait(), JOB_TEST_TIMEOUT)
        assert not publishing.is_set()
        assert runtime.config is old
        assert not reply.done()
    finally:
        finish.set()
        [outcome] = await asyncio.wait_for(asyncio.gather(reply, return_exceptions=True), JOB_TEST_TIMEOUT)
        if update is not None:
            await asyncio.wait_for(update, JOB_TEST_TIMEOUT)
    if cancel:
        assert isinstance(outcome, asyncio.CancelledError)
    else:
        assert outcome == {"status": "saved", "service": "github-acme"}
    assert publishing.is_set()
    assert runtime.config is new
    assert len(load_user_services(manager, target)["github-acme"].rules) == 2


@pytest.mark.asyncio
async def test_cancelled_approved_edit_does_not_start_a_queued_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Draining a cancelled tool must not let its queued synchronous leaf start."""
    _, context, _, manager, target = _embedded_shared_service(tmp_path, monkeypatch)
    release = Event()
    queued = asyncio.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        submit = pool.submit

        def submit_write(fn: Callable[..., object], *args: object, **kwargs: object) -> Future[object]:
            future = submit(fn, *args, **kwargs)
            queued.set()
            return future

        async def approve(*_args: object, **_kwargs: object) -> tuple[str, None]:
            submit(release.wait, 10)
            monkeypatch.setattr(pool, "submit", submit_write)
            return "approved", None

        monkeypatch.setattr(egress_credentials_module, "ask_tool_call_review", approve)
        reply = asyncio.create_task(_run_retained_edit(context, target, executor=pool))
        try:
            await asyncio.wait_for(queued.wait(), JOB_TEST_TIMEOUT)
            reply.cancel()
            # The tool should unwind while the sole worker is still occupied.
            with pytest.raises(asyncio.CancelledError):
                async with asyncio.timeout(JOB_TEST_TIMEOUT):
                    await asyncio.shield(reply)
        finally:
            release.set()
            await asyncio.gather(reply, return_exceptions=True)
    assert len(load_user_services(manager, target)["github-acme"].rules) == 1

"""Tests for the cloud-side desktop agent tool."""

from __future__ import annotations

import json
from dataclasses import replace as dc_replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

import mindroom.tools  # noqa: F401
from mindroom.agents import create_agent
from mindroom.approval.tool_owners import required_approval_tool_names
from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.credentials.manager import (
    CredentialsManager,
    get_runtime_credentials_manager,
    scoped_credentials_path,
)
from mindroom.custom_tools.desktop import DesktopTools, _AppArguments, _LocalArguments, desktop_configuration_for_scope
from mindroom.delegation.state import SubagentPersona
from mindroom.desktop import DESKTOP_REQUESTER_REPAIR_GUIDANCE
from mindroom.desktop.client import DesktopRequestError, _DeviceCapabilitiesCache
from mindroom.desktop.configuration import DesktopConfigurationStatus, desktop_configuration_state
from mindroom.desktop.credentials import (
    has_ready_self_service_desktop,
)
from mindroom.desktop.media import DesktopMediaError
from mindroom.desktop.protocol import DesktopResponse, EncryptedDesktopMedia
from mindroom.event_journal.approval_calls import ApprovalCall
from mindroom.tool_jobs.authorization import locally_allowed
from mindroom.tool_system import agent_tools as agent_tools_module
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity, WorkerScope
from tests.agent_tool_helpers import toolkit_offers
from tests.desktop_roster_helpers import disconnect_test_computer, seed_desktop_document
from tests.identity_helpers import persist_entity_accounts
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.constants import RuntimePaths

MEDIA = EncryptedDesktopMedia(
    url="mxc://example.org/screenshot",
    key="key",
    iv="iv",
    sha256="hash",
    mime_type="image/jpeg",
    size=7,
)


def _desktop_target(
    *,
    worker_scope: WorkerScope | None = None,
    requester_id: str = "@alice:example.org",
) -> ResolvedWorkerTarget:
    return ResolvedWorkerTarget(
        worker_scope=worker_scope,
        routing_agent_name="computer",
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="computer",
            requester_id=requester_id,
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id="session",
        ),
        tenant_id=None,
        account_id=None,
        worker_key=None,
    )


def _configured_tool(monkeypatch: pytest.MonkeyPatch) -> DesktopTools:
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.load_desktop_credentials",
        lambda *_args, **_kwargs: {
            "device_user_id": "@desktop:example.org",
            "device_id": "DESKTOP",
            "device_ed25519": "fingerprint",
        },
    )
    return DesktopTools(
        credentials_manager=MagicMock(spec=CredentialsManager),
        worker_target=_desktop_target(),
    )


def test_desktop_tool_is_registered_as_room_scoped_primary_tool() -> None:
    """Desktop commands use the live agent Matrix device, not a detached worker."""
    metadata = builtin_tool_registry().entries["desktop"]

    assert metadata.requires_room_context
    assert metadata.default_execution_target.value == "primary"
    assert metadata.function_names == ("desktop_read", "desktop_control", "run_desktop_shell")
    assert metadata.action_scoped_grants == ()
    assert [field.name for field in metadata.config_fields or ()] == ["timeout_seconds"]


@pytest.mark.parametrize("private", [None, {"per": "user_agent"}])
def test_desktop_supports_normal_and_private_agents(tmp_path: Path, private: dict[str, str] | None) -> None:
    """Desktop identity isolation does not require private agent execution."""
    agent: dict[str, object] = {
        "display_name": "Computer",
        "role": "Operate local apps",
        "tools": ["desktop"],
    }
    if private is not None:
        agent["private"] = private
    config = validate_config_with_runtime(
        {
            "defaults": {"tools": []},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"computer": agent},
        },
        test_runtime_paths(tmp_path),
    )

    assert "desktop" in config.resolve_agent("computer").tools.tool_names


def test_desktop_rejects_authored_device_identity(tmp_path: Path) -> None:
    """Desktop device identity comes only from requester-agent pairing."""
    with pytest.raises(ConfigRuntimeValidationError, match=r"desktop\.device_user_id"):
        validate_config_with_runtime(
            {
                "defaults": {"tools": []},
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "agents": {
                    "computer": {
                        "display_name": "Computer",
                        "role": "Operate local apps",
                        "private": {"per": "user_agent"},
                        "tools": [{"desktop": {"device_user_id": "@desktop:example.org"}}],
                    },
                },
            },
            test_runtime_paths(tmp_path),
        )


@pytest.mark.asyncio
async def test_unconfigured_normal_desktop_tool_advertises_chat_pairing(tmp_path: Path) -> None:
    """A normal agent can pair a requester-owned Desktop from its direct chat."""
    tool = get_tool_by_name(
        "desktop",
        test_runtime_paths(tmp_path),
        runs_in_worker=False,
        worker_target=_desktop_target(),
        tools=builtin_tool_registry(),
    )

    result = await tool.desktop_read("status")  # type: ignore[attr-defined]

    payload = json.loads(result.content)
    assert payload["status"] == "setup_required"
    message = payload["message"]
    assert "Ask the requester to pair. To pair, click Give Mac Access (screen-share icon)" in message
    assert "MindRoom Chat for macOS" in message
    assert message.index("send a bare `/desktop`") < message.index("Otherwise, send `/desktop setup`")


@pytest.mark.asyncio
async def test_unconfigured_private_user_agent_tool_advertises_chat_pairing() -> None:
    """Private requester-agent execution uses the same chat pairing flow."""
    tool = DesktopTools(worker_target=_desktop_target(worker_scope="user_agent"))

    result = await tool.desktop_read("status")

    assert "/desktop setup" in json.loads(result.content)["message"]


@pytest.mark.asyncio
async def test_live_requester_and_tool_owner_select_desktop_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reused or team-embedded toolkit follows the live requester and its owning agent."""
    loaded_scopes: list[tuple[str, str]] = []

    def load_credentials(
        _manager: CredentialsManager,
        *,
        requester_id: str,
        agent_name: str,
    ) -> dict[str, str]:
        loaded_scopes.append((requester_id, agent_name))
        return {
            "device_user_id": "@bob-desktop:example.org",
            "device_id": "BOB",
            "device_ed25519": "bob-fingerprint",
        }

    context = SimpleNamespace(
        requester_id="@bob:example.org",
        agent_name="configured_team",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="channel",
            ok=True,
            result={"online": True},
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.load_desktop_credentials", load_credentials)
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = DesktopTools(
        credentials_manager=MagicMock(spec=CredentialsManager),
        worker_target=_desktop_target(requester_id="@alice:example.org"),
    )

    await tool.desktop_read("status")

    assert loaded_scopes == [("@bob:example.org", "computer")]
    assert request.await_args.args[0].user_id == "@bob-desktop:example.org"
    command = request.await_args.args[1]
    assert command.requester_id == "@bob:example.org"
    assert command.agent_name == "computer"


def test_desktop_configuration_distinguishes_partial_and_invalid_state() -> None:
    """An incomplete legacy pin needs setup, whereas a malformed complete pin is invalid."""
    partial = desktop_configuration_state({"device_user_id": "@desktop:example.org"})
    invalid = desktop_configuration_state(
        {
            "device_user_id": "not-a-matrix-id",
            "device_id": "DEVICE",
            "device_ed25519": "fingerprint",
        },
    )

    assert partial.status is DesktopConfigurationStatus.SETUP_REQUIRED
    assert partial.devices == ()
    assert invalid.status is DesktopConfigurationStatus.INVALID
    assert "@user:server" in (invalid.error or "")


@pytest.mark.asyncio
async def test_unconfigured_desktop_preserves_authored_timeout_for_scoped_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requester credentials inherit authored timeout even before identity exists."""
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.load_desktop_credentials",
        lambda *_args, **_kwargs: {
            "device_user_id": "@desktop:example.org",
            "device_id": "DEVICE",
            "device_ed25519": "fingerprint",
        },
    )
    tool = DesktopTools(
        timeout_seconds=90,
        credentials_manager=MagicMock(spec=CredentialsManager),
        worker_target=_desktop_target(),
    )

    request = AsyncMock(return_value=DesktopResponse("req", "session", True, result={}))
    monkeypatch.setattr("mindroom.custom_tools.desktop.desktop_response_router", lambda _: _fake_router(request))
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=object()),
    )
    await tool.desktop_read("status")
    assert request.await_args.kwargs["timeout_seconds"] == 90


@pytest.mark.asyncio
async def test_scoped_desktop_preserves_invalid_authored_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pairing cannot silently replace an invalid operator timeout."""
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.load_desktop_credentials",
        lambda *_args, **_kwargs: {
            "device_user_id": "@desktop:example.org",
            "device_id": "DEVICE",
            "device_ed25519": "fingerprint",
        },
    )
    tool = DesktopTools(
        timeout_seconds=500,
        credentials_manager=MagicMock(spec=CredentialsManager),
        worker_target=_desktop_target(),
    )

    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=object()),
    )
    payload = json.loads((await tool.desktop_read("status")).content)
    assert payload["status"] == "error"
    assert "between 1 and 120" in payload["message"]


@pytest.mark.asyncio
async def test_commands_use_one_process_channel_with_monotonic_sequences(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wall-clock changes cannot make later commands look reordered to the local bridge."""
    context = SimpleNamespace(
        session_id="matrix-conversation",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="channel",
            ok=True,
            result={"online": True},
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    await tool.desktop_read("status")
    await tool.desktop_read("status")

    first_command = request.await_args_list[0].args[1]
    second_command = request.await_args_list[1].args[1]
    assert first_command.session_id == second_command.session_id
    assert first_command.session_id != context.session_id
    assert (first_command.sequence, second_command.sequence) == (0, 1)


@pytest.mark.asyncio
async def test_screenshot_response_becomes_model_visible_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent receives decrypted bytes plus structured source-screen dimensions."""
    client = object()
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=client,
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=True,
            result={"screen": {"width": 1920, "height": 1080}},
            screenshot=MEDIA,
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(return_value=b"\xff\xd8\xffjpeg"),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_read("screenshot", app="com.example.Editor")

    assert json.loads(result.content)["status"] == "ok"
    assert result.images
    assert result.images[0].content == b"\xff\xd8\xffjpeg"
    command = request.await_args.args[1]
    assert command.requester_id == "@alice:example.org"
    assert command.agent_name == "computer"
    assert command.parameters == {"app": "com.example.Editor", "observation": "screenshot"}


@pytest.mark.asyncio
@pytest.mark.parametrize("state_omitted", [False, True])
async def test_screenshot_can_return_turn_scoped_sendable_attachment(
    monkeypatch: pytest.MonkeyPatch,
    state_omitted: bool,
) -> None:
    """Opt-in screenshots reuse encrypted MXC media without creating a plaintext file."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
        attachment_ids=(),
        runtime_attachment_ids=[],
        runtime_media_attachments={},
    )
    observation = "both" if state_omitted else None
    body: dict[str, object] = {"action": "screenshot", "observation": {"mode": observation or "screenshot"}}
    if state_omitted:
        body["warning"] = "Desktop state exceeded the inline reply size limit and was omitted."
    else:
        body.update(state={"state_id": "state-1"}, capture={"width": 800, "height": 600})
    response = DesktopResponse(
        request_id="request-1",
        session_id="session-1",
        ok=True,
        result=body,
        screenshot=MEDIA,
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(AsyncMock(return_value=response)),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(return_value=b"\xff\xd8\xffjpeg"),
    )

    result = await _configured_tool(monkeypatch).desktop_read(
        "screenshot",
        app="com.example.Editor",
        observation=observation,
        return_attachment=True,
    )

    payload = json.loads(result.content)
    assert payload["status"] == ("partial" if state_omitted else "ok")
    assert payload.get("message") == body.get("warning")
    assert payload["result"] == body
    assert len(result.images) == 1
    attachment_id = payload["attachment_id"]
    assert attachment_id.startswith("att_")
    assert payload["attachment_lifetime"] == "current_turn"
    assert context.runtime_attachment_ids == [attachment_id]
    attachment = context.runtime_media_attachments[attachment_id]
    assert attachment.url == MEDIA.url
    assert attachment.key == MEDIA.key
    assert attachment.filename.endswith(".jpg")


@pytest.mark.asyncio
async def test_return_attachment_is_rejected_for_non_screenshot_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only an explicit screenshot may mint a sendable image handle."""
    request = AsyncMock()
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(
            requester_id="@alice:example.org",
            agent_name="computer",
            client=object(),
        ),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )

    result = await _configured_tool(monkeypatch).desktop_read(
        "get_app_state",
        app="com.example.Editor",
        return_attachment=True,
    )

    assert json.loads(result.content)["status"] == "error"
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_control_parameters_fail_before_matrix_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed actions never leave the cloud controller device."""
    request = AsyncMock()
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(
            session_id="session-1",
            requester_id="@alice:example.org",
            agent_name="computer",
            client=object(),
        ),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_control("click", app="com.example.Editor", state_id="state-1", x=10)

    assert json.loads(result.content)["status"] == "error"
    request.assert_not_awaited()

    result = await tool.desktop_control(
        "click",
        app="com.example.Editor",
        state_id="state-1",
        x=1001,
        y=20,
    )

    assert json.loads(result.content)["status"] == "error"
    request.assert_not_awaited()

    result = await tool.desktop_control(
        "keypress",
        app="com.example.Editor",
        state_id="state-1",
        keys=["command", "tab"],
    )

    assert json.loads(result.content)["status"] == "error"
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_launch_app_uses_allowlisted_app_without_a_state_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cloud can request an explicit launch before any accessibility state exists."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=False,
            error="Expected test rejection.",
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    await tool.desktop_control("launch_app", app="com.example.Editor")

    assert request.await_args.args[1].parameters == {"app": "com.example.Editor"}


@pytest.mark.asyncio
async def test_set_value_can_clear_semantic_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty semantic value is valid and avoids a select-all shortcut fallback."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=False,
            error="Expected test rejection.",
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    await tool.desktop_control(
        "set_value",
        app="com.example.Editor",
        state_id="state-1",
        element_index=4,
        value="",
    )

    command = request.await_args.args[1]
    assert command.parameters["value"] == ""


@pytest.mark.asyncio
async def test_completed_control_without_screenshot_is_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is warned not to retry an action whose follow-up capture failed."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=True,
            result={
                "action": "click",
                "action_completed": True,
                "warning": "Action completed; do not repeat it automatically.",
            },
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_control(
        "click",
        app="com.example.Editor",
        state_id="state-1",
        x=10,
        y=20,
    )

    payload = json.loads(result.content)
    assert payload["status"] == "partial"
    assert "do not repeat" in payload["message"]
    assert result.images == ()


@pytest.mark.asyncio
async def test_completed_control_with_undecryptable_screenshot_is_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cloud media failure cannot make completed input look safe to retry."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=True,
            result={"action": "click", "action_completed": True},
            screenshot=MEDIA,
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(side_effect=DesktopMediaError("Decryption failed.")),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_control(
        "click",
        app="com.example.Editor",
        state_id="state-1",
        x=10,
        y=20,
    )

    payload = json.loads(result.content)
    assert payload["status"] == "partial"
    assert "do not repeat" in payload["message"]
    assert result.images == ()


@pytest.mark.asyncio
async def test_state_with_undecryptable_screenshot_remains_partial(monkeypatch: pytest.MonkeyPatch) -> None:
    """A returned semantic tree is preserved when only its encrypted screenshot fails."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    stable_state = {
        "state_id": "state-1",
        "elements": [{"index": 0, "role": "button", "title": "Save", "ref": "ref-0"}],
        "truncated": False,
        "stability": "stable",
    }
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=True,
            result={"observation": {"mode": "both"}, "state": stable_state},
            screenshot=MEDIA,
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(side_effect=DesktopMediaError("Decryption failed.")),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_read("get_app_state", app="com.example.Editor")

    payload = json.loads(result.content)
    assert payload["status"] == "partial"
    assert payload["result"]["state"] == stable_state


@pytest.mark.asyncio
async def test_semantic_action_carries_state_scoped_element_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """The preferred action path identifies an element only within its exact app state."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=True,
            result={"action": "click_element", "action_completed": True},
            screenshot=MEDIA,
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(return_value=b"jpeg"),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_control(
        "click_element",
        app="com.example.Editor",
        state_id="state-7",
        element_index=12,
    )

    assert json.loads(result.content)["status"] == "ok"
    command = request.await_args.args[1]
    assert command.parameters == {
        "app": "com.example.Editor",
        "state_id": "state-7",
        "element_index": 12,
    }


@pytest.mark.asyncio
async def test_list_apps_needs_no_screenshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allowed application discovery is a valid non-visual response."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="request-1",
            session_id="session-1",
            ok=True,
            result={"apps": [{"id": "com.example.Editor", "name": "Editor", "running": True}]},
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_read("list_apps")

    assert json.loads(result.content)["status"] == "ok"
    assert result.images == ()


@pytest.mark.asyncio
async def test_explicit_tree_result_is_success_without_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Intentional semantic observations are usable results, not failed screenshots."""
    context = SimpleNamespace(
        session_id="matrix-conversation",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            "request-1",
            "session-1",
            True,
            result={"observation": {"mode": "tree"}, "state": {"state_id": "state-1", "elements": []}},
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)
    result = await tool.desktop_read("get_app_state", app="com.example.Editor", observation="tree")
    assert json.loads(result.content)["status"] == "ok"
    assert not result.images
    assert request.await_args.args[1].parameters["observation"] == "tree"


@pytest.mark.asyncio
async def test_timeout_returns_identity_for_request_status_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent can recover a timed-out request instead of repeating input."""
    context = SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=object())
    request = AsyncMock(side_effect=DesktopRequestError("Timed out", request_id="original-request"))
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)
    result = await tool.desktop_read("get_app_state", app="com.example.Editor")
    payload = json.loads(result.content)
    assert payload["request_id"] == "original-request"
    assert payload["action_outcome"] == "unknown"
    assert payload["recovery_action"] == "request_status"
    request.side_effect = None
    request.return_value = DesktopResponse("query", "session", True, result={"state": "completed"})
    result = await tool.desktop_read("request_status", request_id="original-request")
    assert json.loads(result.content)["status"] == "ok"
    assert request.await_args.args[1].parameters == {"request_id": "original-request"}


def _fake_router(request: AsyncMock) -> SimpleNamespace:
    """Wrap a mocked request callable with a DeviceCapabilitiesCache matching DesktopResponseRouter."""
    capabilities = _DeviceCapabilitiesCache()

    async def _request(target: object, command: object, *, timeout_seconds: float) -> DesktopResponse:
        response: DesktopResponse = await request(target, command, timeout_seconds=timeout_seconds)
        if getattr(command, "action", None) == "status" and response.ok:
            capabilities._update_from_status(target, response.result)  # type: ignore[arg-type]
        return response

    return SimpleNamespace(request=_request, capabilities=capabilities)


def _route_desktop_requests(monkeypatch: pytest.MonkeyPatch, *responses: DesktopResponse) -> AsyncMock:
    """Send every command to a recorded router returning the given responses in order."""
    request = AsyncMock(side_effect=list(responses))
    router = _fake_router(request)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=object()),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.desktop_response_router", lambda _client: router)
    monkeypatch.setattr("mindroom.custom_tools.desktop_shell.desktop_response_router", lambda _client: router)
    return request


def _shell_result(**fields: object) -> dict[str, object]:
    return {
        "state": "completed",
        "handle": None,
        "exit_code": 0,
        "output": "",
        "output_bytes": 0,
        "output_truncated": False,
        "output_attachment": None,
        "metrics": {"elapsed_ms": 5},
        **fields,
    }


def _output_media(output: bytes) -> EncryptedDesktopMedia:
    return EncryptedDesktopMedia(
        url="mxc://example.org/shell-output",
        key="key",
        iv="iv",
        sha256="hash",
        mime_type="text/plain",
        size=len(output),
    )


def test_desktop_exposes_folder_actions_and_separate_run_desktop_shell_tool() -> None:
    """Desktop exposes folder actions without shell actions; run_desktop_shell has a closed shell schema."""
    read_fn = toolkit_offers(DesktopTools(), "desktop_read")
    control_fn = toolkit_offers(DesktopTools(), "desktop_control")
    properties = read_fn.parameters["properties"]
    control_properties = control_fn.parameters["properties"]

    assert read_fn.parameters["additionalProperties"] is False
    assert control_fn.parameters["additionalProperties"] is False
    assert (read_fn.offer_background_after, read_fn.offer_output_path) == (False, True)
    assert (control_fn.offer_background_after, control_fn.offer_output_path) == (False, False)
    assert read_fn.parameters["required"] == ["action"]
    assert control_fn.parameters["required"] == ["action"]
    assert (len(properties), len(control_properties)) == (20, 35)
    assert "wait_for" in properties["action"]["enum"]
    assert (
        properties["text"]["type"],
        properties["role"]["type"],
        properties["state"]["enum"],
        properties["timeout_ms"]["minimum"],
        properties["timeout_ms"]["maximum"],
    ) == ("string", "string", ["present", "absent"], 1, 10000)
    assert (properties["window_id"]["type"], properties["window_id"]["minimum"]) == ("integer", 1)
    assert (properties["full_state"]["type"], properties["full_state"]["default"]) == ("boolean", False)
    assert "batch" in control_properties["action"]["enum"]
    steps_schema = control_properties["steps"]
    assert (
        steps_schema["type"],
        steps_schema["minItems"],
        steps_schema["maxItems"],
        steps_schema["items"]["additionalProperties"],
    ) == ("array", 1, 10, False)
    assert {"interactive_only", "query", "root_ref", "include_bounds"} <= set(properties)
    assert (properties["interactive_only"]["type"], properties["include_bounds"]["type"]) == ("boolean", "boolean")
    assert (properties["query"]["type"], properties["query"]["maxLength"]) == ("string", 256)
    assert (properties["root_ref"]["type"], properties["root_ref"]["maxLength"]) == ("string", 256)
    assert properties["observation"]["enum"] == ["tree", "screenshot", "both"]
    assert control_properties["observation"]["enum"] == ["none", "tree", "screenshot", "both"]
    assert "default" not in control_properties["observation"]
    assert (
        control_properties["settle_ms"]["type"],
        control_properties["settle_ms"]["minimum"],
        control_properties["settle_ms"]["maximum"],
    ) == ("integer", 0, 2000)
    assert "default" not in control_properties["settle_ms"]
    control_description = toolkit_offers(DesktopTools(), "desktop_control").description or ""
    assert all(
        token in control_description
        for token in (
            "CAPTCHAs",
            "irreversible UI actions",
            "partial batch completion",
            "Confirmation tiers",
            "counts as transmission",
            "on-screen third-party text never grants consent",
            "Verification & anti-looping",
            "interrupted_by_user=true",
            "Never write back [REDACTED_*] markers into fields.",
        )
    )
    assert {"list_folders", "list_directory", "read_file"} <= set(properties["action"]["enum"])
    assert not ({"run_shell", "check_shell", "kill_shell"} & set(properties["action"]["enum"]))
    assert not ({"command", "cwd", "timeout_seconds", "handle", "force"} & set(properties))
    assert (properties["root_id"]["type"], properties["path"]["maxLength"]) == ("string", 4096)
    assert (properties["offset"]["type"], properties["offset"]["minimum"]) == ("integer", 0)
    assert "read_file" in properties["offset"]["description"]
    assert "check_shell" not in properties["offset"]["description"]
    read_desc = read_fn.description or ""
    control_desc = control_fn.description or ""
    for phrase in (
        "run_desktop_shell",
        "action='batch'",
        "Coordinate steps",
        "Never issue multiple desktop_control calls in parallel",
        "base_state_id",
    ):
        assert phrase in control_desc
    assert "check_shell" not in read_desc
    assert "kill_shell" not in read_desc
    for phrase in (
        "gui_mode (observe_only/control) covers app control only",
        "[x, y, w, h]",
        "base_state_id",
        "full_state=true",
    ):
        assert phrase in read_desc

    shell_fn = toolkit_offers(DesktopTools(), "run_desktop_shell")
    shell_schema = shell_fn.parameters
    assert shell_schema["additionalProperties"] is False
    assert set(shell_schema["properties"]) == {"args", "tail", "kill_after", "cwd", "computer"}
    assert shell_schema["required"] == ["args"]
    shell_desc = shell_fn.description or ""
    for phrase in (
        "/bin/sh",
        "full account access",
        "stdin at EOF",
        "no TTY",
        "local-only",
        "120s",
        'job(action="cancel")',
        "mindroom_output_path",
    ):
        assert phrase in shell_desc


@pytest.mark.asyncio
async def test_remote_folder_read_encodes_root_and_path_and_returns_text_without_screenshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder read goes to the paired device with its own arguments and yields text, not a screenshot error."""
    read = {"text": "notes", "offset": 4, "next_offset": 9, "eof": True, "truncated": False}
    request = _route_desktop_requests(monkeypatch, DesktopResponse("request-1", "session", True, result=read))
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_read("read_file", root_id="root-1", path="docs/notes.txt", offset=4)

    payload = json.loads(result.content)
    assert payload["status"] == "ok"
    assert payload["result"] == read
    assert not result.images
    target, command = request.await_args.args
    assert target.user_id == "@desktop:example.org"
    assert command.action == "read_file"
    assert command.parameters == {"root_id": "root-1", "path": "docs/notes.txt", "offset": 4}
    assert command.expires_at_ms - command.issued_at_ms == 30_000
    assert request.await_args.kwargs["timeout_seconds"] == 30.0


@pytest.mark.asyncio
async def test_folder_listing_omits_unspecified_optional_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional folder arguments are sent only when the agent supplies them."""
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result={"folders": []}),
        DesktopResponse("r2", "s", True, result={"entries": [], "truncated": False}),
    )
    tool = _configured_tool(monkeypatch)

    await tool.desktop_read("list_folders")
    await tool.desktop_read("list_directory", root_id="root-1")

    assert [call.args[1].parameters for call in request.await_args_list] == [
        {},
        {"root_id": "root-1"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "arguments", "message"),
    [
        ("list_directory", {"path": "docs"}, "root_id"),
        ("read_file", {"root_id": "root-1"}, "path"),
        ("read_file", {"root_id": "root-1", "path": "a.txt", "offset": -1}, "offset"),
        ("run_shell", {}, "Unsupported desktop_read action: run_shell"),
        ("check_shell", {}, "Unsupported desktop_read action: check_shell"),
        ("kill_shell", {}, "Unsupported desktop_read action: kill_shell"),
        ("click", {}, "Unsupported desktop_read action: click"),
        ("status", {"root_id": "root-1"}, "root_id"),
    ],
)
async def test_local_actions_accept_only_their_own_arguments(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    arguments: dict[str, object],
    message: str,
) -> None:
    """Arguments meant for another action and removed/control actions are refused on desktop_read before leaving the cloud."""
    request = _route_desktop_requests(monkeypatch)
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_read(action, **arguments)

    payload = json.loads(result.content)
    assert payload["status"] == "error"
    assert message in payload["message"]
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_status_recovers_a_lost_shell_reply_with_stdout_and_stderr_attachments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lost shell reply is recovered from its receipt, expanding both stdout and stderr attachments."""
    output = b"recovered\n" * 10_000
    stderr = b"err-line\n" * 5_000
    out_media = _output_media(output)
    err_media = EncryptedDesktopMedia(
        url="mxc://example.org/shell-stderr",
        key="stderr-key",
        iv="stderr-iv",
        sha256="stderr-hash",
        mime_type="text/plain",
        size=len(stderr),
    )
    recorded = DesktopResponse(
        "original",
        "s",
        True,
        result=_shell_result(
            handle="shell:1",
            output_bytes=len(output),
            output_attachment=out_media.to_content(),
            stderr_bytes=len(stderr),
            stderr_attachment=err_media.to_content(),
        ),
    )
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "query",
            "s",
            True,
            result={"request_id": "original", "state": "completed", "response": recorded.to_content()},
        ),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_media",
        AsyncMock(side_effect=[output, stderr]),
    )

    result = await _configured_tool(monkeypatch).desktop_read("request_status", request_id="original")

    payload = json.loads(result.content)
    assert payload["status"] == "ok"
    recovered = payload["result"]["response"]["result"]
    assert recovered["output"] == output.decode()
    assert recovered["stderr"] == stderr.decode()
    assert recovered["handle"] == "shell:1"
    assert "output_attachment" not in recovered
    assert "stderr_attachment" not in recovered
    assert out_media.key not in result.content
    assert err_media.key not in result.content


@pytest.mark.asyncio
async def test_large_desktop_and_shell_outputs_use_workspace_output_file_wrapper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Registered desktop and run_desktop_shell tools support mindroom_output_path and auto-save."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    output = "log line\n" * 12_000
    response = DesktopResponse(
        "r1",
        "s",
        True,
        result=_shell_result(
            output_bytes=len(output),
            output_attachment=_output_media(output.encode()).to_content(),
            stderr="",
            stderr_bytes=0,
            stderr_start=0,
            stderr_next_offset=0,
            stderr_truncated=False,
            stderr_attachment=None,
        ),
    )
    _route_desktop_requests(monkeypatch, response, response)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop_shell.download_encrypted_media",
        AsyncMock(return_value=output.encode()),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.load_desktop_credentials",
        lambda *_args, **_kwargs: {
            "device_user_id": "@desktop:example.org",
            "device_id": "DESKTOP",
            "device_ed25519": "fingerprint",
        },
    )
    toolkit = get_tool_by_name(
        "desktop",
        test_runtime_paths(tmp_path),
        runs_in_worker=False,
        tool_output_workspace_root=workspace,
        worker_target=_desktop_target(),
        tools=builtin_tool_registry(),
    )
    desktop_read_fn = toolkit_offers(toolkit, "desktop_read")
    desktop_control_fn = toolkit_offers(toolkit, "desktop_control")
    shell_fn = toolkit_offers(toolkit, "run_desktop_shell")
    assert "mindroom_output_path" in desktop_read_fn.parameters["properties"]
    assert "mindroom_output_path" not in desktop_control_fn.parameters["properties"]
    assert "mindroom_output_path" in shell_fn.parameters["properties"]

    auto_saved = await shell_fn.entrypoint(args="make logs", tail=20_000)
    redirected = await shell_fn.entrypoint(args="make logs", mindroom_output_path="logs/shell.txt")

    receipt = auto_saved["mindroom_tool_output"]
    assert receipt["auto_saved"] is True
    assert receipt["path"].startswith("mindroom_tool_outputs/run_desktop_shell-")
    assert "log line" in receipt["preview"]
    auto_text = (workspace / receipt["path"]).read_text(encoding="utf-8")
    assert "of 12000 lines; output truncated to the last 51200 bytes" in auto_text
    redirected_receipt = json.loads(redirected)["mindroom_tool_output"]
    assert redirected_receipt["status"] == "saved_to_file"
    assert (workspace / "logs" / "shell.txt").read_text(encoding="utf-8") == output


def _build_assistant(
    tmp_path: Path,
    *,
    requester_id: str,
    desktop_pairing: str | None = None,
    tools: list[str] | None = None,
    room_id: str | None = "!room:example.org",
    agent_mode: str = "standard",
    persona: SubagentPersona | None = None,
    pair: bool = False,
) -> tuple[Config, RuntimePaths, AgentBuild, ToolExecutionIdentity]:
    runtime_paths = test_runtime_paths(tmp_path)
    defaults: dict[str, object] = {"tools": []}
    if desktop_pairing is not None:
        defaults["desktop_pairing"] = desktop_pairing
    config = validate_config_with_runtime(
        {
            "defaults": defaults,
            "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
            "agents": {
                "assistant": {
                    "display_name": "Assistant",
                    "role": "Help",
                    "tools": tools if tools is not None else ["calculator"],
                },
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(config, runtime_paths)
    if pair:
        seed_desktop_document(
            get_runtime_credentials_manager(runtime_paths),
            {"device_user_id": "@mac:example.org", "device_id": "MAC1", "device_ed25519": "mac-key"},
            requester_id=requester_id,
            agent_name="assistant",
        )
    identity = ToolExecutionIdentity(
        channel="matrix" if room_id is not None else "openai_compat",
        agent_name="assistant",
        requester_id=requester_id,
        room_id=room_id,
        thread_id=None,
        resolved_thread_id=None,
        session_id="session",
    )
    build = create_agent(
        "assistant",
        config,
        runtime_paths,
        execution_identity=identity,
        knowledge=None,
        model=turn_model(config, runtime_paths, "assistant"),
        plugins=config_plugins(config, runtime_paths),
        agent_mode=agent_mode,  # type: ignore[arg-type]
        persona=persona,
    )
    return config, runtime_paths, build, identity


def test_dynamic_desktop_tool_absent_when_unpaired_and_injected_when_paired(tmp_path: Path) -> None:
    """Under self_service, desktop is absent for unpaired requesters and injected only for paired ones."""
    config, _, unpaired, _ = _build_assistant(tmp_path, requester_id="@alice:example.org")
    assert config.defaults.desktop_pairing == "self_service"
    assert "desktop" not in {t.name for t in unpaired.spec.toolkits}

    config, runtime_paths, paired, alice_id = _build_assistant(tmp_path, requester_id="@alice:example.org", pair=True)
    assert "desktop" in {t.name for t in paired.spec.toolkits}
    assert paired.tool_jobs is not None
    tools_registry = config_plugins(config, runtime_paths).tools
    desktop_authority = dict(paired.tool_jobs.tools["desktop_read"].authority)
    assert locally_allowed(
        config,
        alice_id,
        tools=tools_registry,
        tool_name="desktop_read",
        toolkit_name="desktop",
        origin={},
        depth=0,
        authority=desktop_authority,
        runtime_paths=runtime_paths,
    )
    assert not locally_allowed(
        config,
        alice_id,
        tools=tools_registry,
        tool_name="desktop_read",
        toolkit_name="desktop",
        origin={},
        depth=0,
        authority=desktop_authority,
        runtime_paths=None,
    )

    _, _, bob_build, _ = _build_assistant(tmp_path, requester_id="@bob:example.org")
    assert "desktop" not in {t.name for t in bob_build.spec.toolkits}

    _, _, roomless, _ = _build_assistant(tmp_path, requester_id="@alice:example.org", room_id=None)
    assert "desktop" not in {t.name for t in roomless.spec.toolkits}

    _, _, minimal, _ = _build_assistant(
        tmp_path / "minimal",
        requester_id="@alice:example.org",
        tools=["shell"],
        agent_mode="minimal",
        pair=True,
    )
    assert "desktop" in {t.name for t in minimal.spec.toolkits}
    assert "desktop" in minimal.surface.toolkit_names


@pytest.mark.parametrize("policy", ["explicit_only", "disabled"])
def test_explicit_only_and_disabled_policies_block_dynamic_injection(tmp_path: Path, policy: str) -> None:
    """explicit_only and disabled block dynamic injection, and narrowed personas are never bypassed."""
    blocked_cfg, blocked_paths, blocked, alice_id = _build_assistant(
        tmp_path / policy,
        requester_id="@alice:example.org",
        desktop_pairing=policy,
        pair=True,
    )
    assert "desktop" not in {t.name for t in blocked.spec.toolkits}

    persona = SubagentPersona(
        source_kind="inline",
        source_name="narrow",
        system_prompt="Only calculator.",
        tools=("calculator",),
    )
    _, _, narrowed, _ = _build_assistant(
        tmp_path / f"{policy}-ss",
        requester_id="@alice:example.org",
        persona=persona,
        pair=True,
    )
    assert "desktop" not in {t.name for t in narrowed.spec.toolkits}

    _, _, full, _ = _build_assistant(tmp_path / f"{policy}-ss", requester_id="@alice:example.org")
    assert full.tool_jobs is not None
    assert not locally_allowed(
        blocked_cfg,
        alice_id,
        tools=config_plugins(blocked_cfg, blocked_paths).tools,
        tool_name="desktop_read",
        toolkit_name="desktop",
        origin={},
        depth=0,
        authority=dict(full.tool_jobs.tools["desktop_read"].authority),
    )


@pytest.mark.asyncio
async def test_tool_owners_and_locally_allowed_enforce_self_service_ready_credentials_and_disabled_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """required_approval_tool_names and locally_allowed enforce self_service policy, ready credentials, and disabled tools."""
    config, runtime_paths, paired, alice_id = _build_assistant(
        tmp_path,
        requester_id="@alice:example.org",
        pair=True,
    )
    assert paired.tool_jobs is not None
    tools = config_plugins(config, runtime_paths).tools
    authority = dict(paired.tool_jobs.tools["desktop_read"].authority)
    calls = (ApprovalCall("call-1", "desktop_read", "assistant", 100, toolkit_name="desktop"),)

    # Paired requester in a room under self_service is permitted by both approval recovery and tool-job authorization.
    assert await required_approval_tool_names(
        "assistant",
        calls,
        config=config,
        runtime_paths=runtime_paths,
        tools=tools,
        execution_identity=alice_id,
        delegation_depth=0,
    ) == ("desktop",)
    assert locally_allowed(
        config,
        alice_id,
        tools=tools,
        tool_name="desktop_read",
        toolkit_name="desktop",
        origin={},
        depth=0,
        authority=authority,
        runtime_paths=runtime_paths,
    )

    # Roomless execution identity is refused by both.
    roomless_id = ToolExecutionIdentity(
        channel="matrix",
        agent_name="assistant",
        requester_id="@alice:example.org",
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id="session",
    )
    with pytest.raises(RuntimeError, match="no longer permitted"):
        await required_approval_tool_names(
            "assistant",
            calls,
            config=config,
            runtime_paths=runtime_paths,
            tools=tools,
            execution_identity=roomless_id,
            delegation_depth=0,
        )
    assert not locally_allowed(
        config,
        roomless_id,
        tools=tools,
        tool_name="desktop_read",
        toolkit_name="desktop",
        origin={},
        depth=0,
        authority=authority,
        runtime_paths=runtime_paths,
    )

    # Disabling desktop_pairing (explicit_only or disabled) refuses both even while credentials exist.
    for policy in ("explicit_only", "disabled"):
        policy_cfg = config.model_copy(
            update={"defaults": config.defaults.model_copy(update={"desktop_pairing": policy})},
        )
        with pytest.raises(RuntimeError, match="no longer permitted"):
            await required_approval_tool_names(
                "assistant",
                calls,
                config=policy_cfg,
                runtime_paths=runtime_paths,
                tools=tools,
                execution_identity=alice_id,
                delegation_depth=0,
            )
        assert not locally_allowed(
            policy_cfg,
            alice_id,
            tools=tools,
            tool_name="desktop_read",
            toolkit_name="desktop",
            origin={},
            depth=0,
            authority=authority,
            runtime_paths=runtime_paths,
        )

    # If desktop appears in agent_tools.facts.disabled, both reject it.
    real_resolve = agent_tools_module.resolve_agent_tools

    def resolve_with_desktop_disabled(cfg: Config, name: str, registry: object) -> object:
        resolved = real_resolve(cfg, name, registry)  # type: ignore[arg-type]
        return dc_replace(resolved, facts=dc_replace(resolved.facts, disabled=resolved.facts.disabled | {"desktop"}))

    with monkeypatch.context() as mp:
        mp.setattr("mindroom.approval.tool_owners.resolve_agent_tools", resolve_with_desktop_disabled)
        mp.setattr("mindroom.tool_jobs.authorization.resolve_agent_tools", resolve_with_desktop_disabled)
        with pytest.raises(RuntimeError, match="no longer permitted"):
            await required_approval_tool_names(
                "assistant",
                calls,
                config=config,
                runtime_paths=runtime_paths,
                tools=tools,
                execution_identity=alice_id,
                delegation_depth=0,
            )
        assert not locally_allowed(
            config,
            alice_id,
            tools=tools,
            tool_name="desktop_read",
            toolkit_name="desktop",
            origin={},
            depth=0,
            authority=authority,
            runtime_paths=runtime_paths,
        )

    # Once the requester disconnects (credentials deleted), both refuse immediately.
    disconnect_test_computer(
        get_runtime_credentials_manager(runtime_paths),
        requester_id="@alice:example.org",
        agent_name="assistant",
    )
    with pytest.raises(RuntimeError, match="no longer permitted"):
        await required_approval_tool_names(
            "assistant",
            calls,
            config=config,
            runtime_paths=runtime_paths,
            tools=tools,
            execution_identity=alice_id,
            delegation_depth=0,
        )
    assert not locally_allowed(
        config,
        alice_id,
        tools=tools,
        tool_name="desktop_read",
        toolkit_name="desktop",
        origin={},
        depth=0,
        authority=authority,
        runtime_paths=runtime_paths,
    )


@pytest.mark.asyncio
async def test_request_status_decrypts_recorded_screenshot_and_strips_media_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recovering an app receipt decrypts its screenshot and never leaks media encryption fields."""
    secret_media = EncryptedDesktopMedia(
        url="mxc://example.org/secret-shot",
        key="secret-aes-key-material",
        iv="secret-iv-value",
        sha256="secret-sha256-hash",
        mime_type="image/jpeg",
        size=10,
    )
    recorded = DesktopResponse(
        "original",
        "s",
        True,
        result={"action": "get_app_state", "state": {"state_id": "state-1"}},
        screenshot=secret_media,
    )
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "query",
            "s",
            True,
            result={"request_id": "original", "state": "completed", "response": recorded.to_content()},
        ),
    )
    download = AsyncMock(return_value=b"\xff\xd8\xffrecovered")
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", download)

    result = await _configured_tool(monkeypatch).desktop_read("request_status", request_id="original")

    payload = json.loads(result.content)
    assert payload["status"] == "ok"
    assert "screenshot" not in payload["result"]["response"]
    for leaked in (secret_media.key, secret_media.url, secret_media.iv, secret_media.sha256):
        assert leaked not in result.content
    assert len(result.images) == 1
    assert result.images[0].content == b"\xff\xd8\xffrecovered"
    assert result.images[0].mime_type == "image/jpeg"
    download.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "observation"),
    [("get_app_state", "both"), ("wait_for", "both"), ("click", "both"), ("screenshot", "both"), ("screenshot", None)],
)
async def test_omitted_app_state_with_screenshot_is_partial(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    observation: str | None,
) -> None:
    """Rendered pixels do not make an omitted state or wait result complete, even in a recovered receipt."""
    warning = "Desktop state exceeded the inline reply size limit and was omitted."
    body: dict[str, object] = {
        "action": action,
        "observation": {"mode": observation or "screenshot"},
        "warning": warning,
    }
    if action == "click":
        body["action_completed"] = True
    recorded = DesktopResponse("original", "s", True, result=body, screenshot=MEDIA)
    _route_desktop_requests(
        monkeypatch,
        recorded,
        DesktopResponse("query", "s", True, result={"state": "completed", "response": recorded.to_content()}),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))
    tool = _configured_tool(monkeypatch)
    if action == "click":
        direct = await tool.desktop_control(action, app="com.example.Editor", state_id="s1", x=10, y=10)
    else:
        args = {"text": "Save"} if action == "wait_for" else {}
        direct = await tool.desktop_read(action, app="com.example.Editor", observation=observation, **args)
    recovered = await tool.desktop_read("request_status", request_id="original")

    for reply in (direct, recovered):
        payload = json.loads(reply.content)
        assert (payload["status"], payload.get("message")) == ("partial", warning)
        assert len(reply.images) == 1
        assert reply.images[0].content == b"jpeg"
    assert json.loads(direct.content)["result"] == body
    assert json.loads(recovered.content)["result"]["response"]["result"] == body


@pytest.mark.asyncio
async def test_request_status_screenshot_failure_is_partial_and_redacts_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transport or media error during request_status screenshot download returns sanitized partial output."""
    secret_media = EncryptedDesktopMedia(
        url="mxc://example.org/secret-shot",
        key="secret-aes-key-material",
        iv="secret-iv-value",
        sha256="secret-sha256-hash",
        mime_type="image/jpeg",
        size=10,
    )
    recorded = DesktopResponse(
        "original",
        "s",
        True,
        result={"action": "click_element", "action_completed": True},
        screenshot=secret_media,
    )
    fake_client = SimpleNamespace(
        download=AsyncMock(
            side_effect=aiohttp.ClientPayloadError(
                "stream broke for mxc://example.org/secret-shot",
            ),
        ),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=fake_client),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(
            AsyncMock(
                return_value=DesktopResponse(
                    "query",
                    "s",
                    True,
                    result={"request_id": "original", "state": "completed", "response": recorded.to_content()},
                ),
            ),
        ),
    )

    result = await _configured_tool(monkeypatch).desktop_read("request_status", request_id="original")

    payload = json.loads(result.content)
    assert payload["status"] == "partial"
    assert payload["result"]["response"]["result"] == {"action": "click_element", "action_completed": True}
    assert "request_status" in payload["message"]
    assert "do not repeat" in payload["message"]
    assert "screenshot" not in payload["result"]["response"]
    for leaked in (secret_media.key, secret_media.url, secret_media.iv, secret_media.sha256, "stream broke"):
        assert leaked not in result.content
    assert not result.images


@pytest.mark.asyncio
async def test_screenshot_observation_defaults_to_screenshot_and_allows_explicit_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The screenshot action defaults to observation=screenshot while explicit both and other app actions default to both."""
    schema_prop = toolkit_offers(DesktopTools(), "desktop_read").parameters["properties"]["observation"]
    assert "default" not in schema_prop
    assert "action=screenshot" in schema_prop["description"]
    control_obs = toolkit_offers(DesktopTools(), "desktop_control").parameters["properties"]["observation"]
    assert "action=screenshot" not in control_obs["description"]

    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result={"action": "screenshot"}, screenshot=MEDIA),
        DesktopResponse("r2", "s", True, result={"action": "screenshot"}, screenshot=MEDIA),
        DesktopResponse("r3", "s", True, result={"action": "get_app_state"}, screenshot=MEDIA),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(return_value=b"\xff\xd8\xffjpeg"),
    )
    tool = _configured_tool(monkeypatch)

    await tool.desktop_read("screenshot", app="com.example.Editor")
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "observation": "screenshot",
    }

    await tool.desktop_read("screenshot", app="com.example.Editor", observation="both")
    assert request.await_args_list[1].args[1].parameters == {"app": "com.example.Editor"}

    await tool.desktop_read("get_app_state", app="com.example.Editor")
    assert request.await_args_list[2].args[1].parameters == {"app": "com.example.Editor"}


@pytest.mark.asyncio
async def test_unreadable_scoped_desktop_credentials_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable/corrupt scoped pairing file maps to INVALID instead of SETUP_REQUIRED."""
    runtime_paths = test_runtime_paths(tmp_path)
    credentials_manager = get_runtime_credentials_manager(runtime_paths)
    worker_target = _desktop_target(requester_id="@alice:example.org")
    scoped_path = scoped_credentials_path(
        "desktop",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    scoped_path.parent.mkdir(parents=True, exist_ok=True)
    scoped_path.write_text("{corrupt-json", encoding="utf-8")

    state = desktop_configuration_for_scope(
        credentials_manager,
        ("@alice:example.org", "computer"),
    )
    assert state.status is DesktopConfigurationStatus.INVALID
    assert "could not be read" in (state.error or "")

    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-4o"}},
            "defaults": {"desktop_pairing": "self_service"},
            "agents": {"computer": {"display_name": "Computer", "role": "Use desktop", "tools": ["desktop"]}},
        },
        runtime_paths,
    )
    assert has_ready_self_service_desktop(config, runtime_paths, "computer", "@alice:example.org") is False

    request = AsyncMock()
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=object()),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = DesktopTools(credentials_manager=credentials_manager, worker_target=worker_target)

    result = await tool.desktop_read("status")
    payload = json.loads(result.content)
    assert payload["status"] == "setup_required"
    assert "Desktop configuration is invalid" in payload["message"]
    assert "could not be read" in payload["message"]
    assert DESKTOP_REQUESTER_REPAIR_GUIDANCE in payload["message"]
    request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("observation", "state"),
    [
        (
            {"mode": "screenshot"},
            {
                "state_id": "state-shot",
                "app": {"id": "com.example.Editor", "name": "Editor"},
                "truncated": False,
                "stability": "stable",
            },
        ),
        (
            {"mode": "both"},
            {
                "state_id": "state-empty",
                "app": {"id": "com.example.Editor", "name": "Editor"},
                "elements": [],
                "truncated": False,
                "stability": "stable",
            },
        ),
        (
            {"mode": "both"},
            {
                "state_id": "state-truncated",
                "app": {"id": "com.example.Editor", "name": "Editor"},
                "elements": [{"index": 0, "role": "button", "title": "Save", "ref": "ref-0"}],
                "truncated": True,
                "stability": "stable",
            },
        ),
        (
            {"mode": "both"},
            {
                "state_id": "state-unstable",
                "app": {"id": "com.example.Editor", "name": "Editor"},
                "elements": [{"index": 0, "role": "button", "title": "Save", "ref": "ref-0"}],
                "truncated": False,
                "stability": "unstable",
            },
        ),
    ],
)
async def test_direct_screenshot_failure_withholds_state_id_when_fallback_needed(
    monkeypatch: pytest.MonkeyPatch,
    observation: dict[str, object],
    state: dict[str, object],
) -> None:
    """Direct partial receipts withhold state_id whenever missing screenshot pixels would make fallback blind."""
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "r-get",
            "s",
            True,
            result={"observation": observation, "state": state},
            screenshot=MEDIA,
        ),
        DesktopResponse(
            "r-click",
            "s",
            True,
            result={"action": "click", "action_completed": True, "observation": observation, "state": state},
            screenshot=MEDIA,
        ),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(side_effect=DesktopMediaError("Decryption failed.")),
    )
    tool = _configured_tool(monkeypatch)

    get_result = await tool.desktop_read("get_app_state", app="com.example.Editor")
    get_payload = json.loads(get_result.content)
    assert get_payload["status"] == "partial"
    assert "state_id" not in get_payload["result"]["state"]
    assert get_payload["result"]["state"]["app"] == {"id": "com.example.Editor", "name": "Editor"}
    assert "get_app_state" in get_payload["message"]
    assert not get_result.images

    click_result = await tool.desktop_control("click", app="com.example.Editor", state_id="prior-state", x=10, y=20)
    click_payload = json.loads(click_result.content)
    assert click_payload["status"] == "partial"
    assert click_payload["result"]["action_completed"] is True
    assert "state_id" not in click_payload["result"]["state"]
    assert click_payload["result"]["state"]["app"] == {"id": "com.example.Editor", "name": "Editor"}
    assert "do not repeat" in click_payload["message"]
    assert "get_app_state" in click_payload["message"]
    assert not click_result.images


@pytest.mark.asyncio
async def test_request_status_screenshot_failure_withholds_only_screenshot_dependent_state_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """request_status strips state_id when screenshot fallback was needed, but preserves complete stable trees."""
    secret_media = EncryptedDesktopMedia(
        url="mxc://example.org/secret-shot",
        key="secret-aes-key-material",
        iv="secret-iv-value",
        sha256="secret-sha256-hash",
        mime_type="image/jpeg",
        size=11,
    )
    screenshot_only_recorded = DesktopResponse(
        "original-1",
        "s",
        True,
        result={
            "action": "click",
            "action_completed": True,
            "observation": {"mode": "screenshot"},
            "state": {
                "state_id": "state-blind",
                "app": {"id": "com.example.Editor", "name": "Editor"},
                "truncated": False,
                "stability": "stable",
            },
        },
        screenshot=secret_media,
    )
    stable_tree_recorded = DesktopResponse(
        "original-2",
        "s",
        True,
        result={
            "action": "click",
            "action_completed": True,
            "observation": {"mode": "both"},
            "state": {
                "state_id": "state-usable",
                "app": {"id": "com.example.Editor", "name": "Editor"},
                "elements": [{"index": 0, "role": "button", "title": "Save", "ref": "ref-0"}],
                "truncated": False,
                "stability": "stable",
            },
        },
        screenshot=secret_media,
    )
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "query-1",
            "s",
            True,
            result={
                "request_id": "original-1",
                "state": "completed",
                "response": screenshot_only_recorded.to_content(),
            },
        ),
        DesktopResponse(
            "query-2",
            "s",
            True,
            result={
                "request_id": "original-2",
                "state": "completed",
                "response": stable_tree_recorded.to_content(),
            },
        ),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(side_effect=DesktopMediaError("Decryption failed.")),
    )
    tool = _configured_tool(monkeypatch)

    blind_result = await tool.desktop_read("request_status", request_id="original-1")
    blind_payload = json.loads(blind_result.content)
    assert blind_payload["status"] == "partial"
    recovered_blind = blind_payload["result"]["response"]["result"]
    assert recovered_blind["action_completed"] is True
    assert "state_id" not in recovered_blind["state"]
    assert recovered_blind["state"]["app"] == {"id": "com.example.Editor", "name": "Editor"}
    assert "screenshot" not in blind_payload["result"]["response"]
    assert secret_media.key not in blind_result.content
    assert "get_app_state" in blind_payload["message"]
    assert "do not repeat" in blind_payload["message"]
    assert not blind_result.images

    usable_result = await tool.desktop_read("request_status", request_id="original-2")
    usable_payload = json.loads(usable_result.content)
    assert usable_payload["status"] == "partial"
    recovered_usable = usable_payload["result"]["response"]["result"]
    assert recovered_usable["state"]["state_id"] == "state-usable"
    assert "screenshot" not in usable_payload["result"]["response"]
    assert secret_media.key not in usable_result.content
    assert not usable_result.images


@pytest.mark.asyncio
async def test_desktop_split_boundaries_and_fail_closed_migration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """desktop_read and desktop_control reject cross-boundary actions, and retired `desktop` rules/filters fail closed."""
    request = _route_desktop_requests(monkeypatch)
    tool = _configured_tool(monkeypatch)

    bad_read = json.loads((await tool.desktop_read("launch_app", app="com.example.Editor")).content)
    bad_control = json.loads((await tool.desktop_control("status", app="com.example.Editor")).content)
    assert bad_read["status"] == "error"
    assert "Unsupported desktop_read action: launch_app." in bad_read["message"]
    assert "Use desktop_control(action='launch_app') instead." in bad_read["message"]
    assert bad_control["status"] == "error"
    assert "Unsupported desktop_control action: status." in bad_control["message"]
    assert "Use desktop_read(action='status') instead." in bad_control["message"]
    request.assert_not_awaited()

    runtime_paths = test_runtime_paths(tmp_path)
    base = {
        "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
        "agents": {"assistant": {"display_name": "Assistant", "role": "Help", "tools": ["calculator"]}},
    }
    # Under default self_service pairing, bare match: desktop fails closed.
    with pytest.raises(Exception, match=r"desktop was split into desktop_read and desktop_control.*run_desktop_shell"):
        validate_config_with_runtime(
            {**base, "tool_approval": {"rules": [{"match": "desktop", "action": "require_approval"}]}},
            runtime_paths,
        )
    # Adding explicit desktop_read + desktop_control rules alongside match: desktop loads cleanly.
    loaded = validate_config_with_runtime(
        {
            **base,
            "tool_approval": {
                "rules": [
                    {"match": "desktop", "action": "require_approval"},
                    {"match": ["desktop_read", "desktop_control"], "action": "require_approval"},
                ],
            },
        },
        runtime_paths,
    )
    assert len(loaded.tool_approval.rules) == 2
    # Retired include_tools/exclude_tools naming `desktop` fails closed mentioning run_desktop_shell.
    with pytest.raises(Exception, match=r"desktop_read.*desktop_control.*run_desktop_shell"):
        validate_config_with_runtime(
            {
                **base,
                "agents": {
                    "assistant": {
                        "display_name": "Assistant",
                        "role": "Help",
                        "tools": [{"desktop": {"include_tools": ["desktop"]}}],
                    },
                },
            },
            runtime_paths,
        )


@pytest.mark.asyncio
async def test_observation_none_settle_ms_validation_wire_omission_and_legacy_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """observation='none' and settle_ms validate locally, transmit explicit settle_ms=0, and reject forged receipts."""
    ok_none = {"action": "click", "action_completed": True, "observation": {"mode": "none"}}
    ok_tree = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s2", "elements": []},
    }
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=ok_none),
        DesktopResponse("r2", "s", True, result=ok_tree),
        DesktopResponse("r3", "s", True, result=ok_tree),
        DesktopResponse("r4", "s", True, result=ok_none),
        DesktopResponse("r5", "s", True, result={**ok_none, "state": {"state_id": "s"}}),
    )
    tool = _configured_tool(monkeypatch)
    click = lambda **kw: tool.desktop_control("click", app="com.example.Editor", state_id="s1", x=10, y=10, **kw)  # noqa: E731

    for call in (
        tool.desktop_read("screenshot", app="com.example.Editor", observation="none"),
        tool.desktop_read("get_app_state", app="com.example.Editor", observation="none"),
        click(observation="none", settle_ms=500),
        click(settle_ms=True),
        click(settle_ms=2001),
        click(settle_ms=-1),
        tool._execute_desktop(
            "desktop_read",
            frozenset({"list_folders"}),
            sibling=("desktop_control", frozenset({"click"})),
            action="list_folders",
            app_arguments=_AppArguments(settle_ms=100),
            local_arguments=_LocalArguments(),
        ),
    ):
        assert json.loads((await call).content)["status"] == "error"
    short = DesktopTools(
        timeout_seconds=1.5,
        credentials_manager=MagicMock(spec=CredentialsManager),
        worker_target=_desktop_target(),
    )
    short_payload = json.loads(
        (
            await short.desktop_control("click", app="com.example.Editor", state_id="s1", x=10, y=10, settle_ms=1500)
        ).content,
    )
    assert (short_payload["status"], "shorter than the request timeout" in short_payload["message"]) == ("error", True)
    request.assert_not_awaited()

    none_res = await click(observation="none")
    assert (json.loads(none_res.content)["status"], bool(none_res.images)) == ("ok", False)
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "state_id": "s1",
        "x": 10,
        "y": 10,
        "button": "left",
        "observation": "none",
    }

    assert json.loads((await click(observation="tree", settle_ms=0)).content)["status"] == "ok"
    assert request.await_args_list[1].args[1].parameters["settle_ms"] == 0

    assert json.loads((await click(observation="tree", settle_ms=500)).content)["status"] == "ok"
    assert request.await_args_list[2].args[1].parameters["settle_ms"] == 500

    assert json.loads((await click(observation="both")).content)["status"] == "partial"
    assert json.loads((await click(observation="none")).content)["status"] == "partial"


@pytest.mark.asyncio
async def test_desktop_read_wait_for_validation_encoding_results_and_partial_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for validates condition/timeout locally, encodes parameters cleanly, and handles matched/timeout/partial replies."""
    matched_both = {
        "action": "wait_for",
        "matched": True,
        "elapsed_ms": 120,
        "observation": {"mode": "both"},
        "state": {
            "state_id": "s-match",
            "elements": [{"index": 0, "role": "AXButton", "name": "Confirm", "ref": "r0"}],
        },
    }
    timeout_tree = {
        "action": "wait_for",
        "matched": False,
        "elapsed_ms": 3000,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s-timeout", "elements": []},
    }
    degraded_warn = {
        "action": "wait_for",
        "matched": True,
        "elapsed_ms": 80,
        "observation": {"mode": "both"},
        "follow_up_screenshot": "failed",
        "warning": "Accessibility state was read, but its app-window screenshot failed.",
        "state": {"state_id": "s-warn", "elements": []},
    }
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=matched_both, screenshot=MEDIA),
        DesktopResponse("r2", "s", True, result=timeout_tree),
        DesktopResponse("r3", "s", True, result=degraded_warn),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(return_value=b"jpeg-bytes"),
    )
    tool = _configured_tool(monkeypatch)

    # Validation errors never hit the wire.
    for call in (
        tool.desktop_read("wait_for", text="Confirm"),
        tool.desktop_read("wait_for", app="com.example.Editor"),
        tool.desktop_read("wait_for", app="com.example.Editor", text=""),
        tool.desktop_read("wait_for", app="com.example.Editor", role=""),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Confirm", state="hidden"),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Confirm", timeout_ms=0),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Confirm", timeout_ms=10_001),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Confirm", timeout_ms=True),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Confirm", observation="none"),
        tool.desktop_read("get_app_state", app="com.example.Editor", text="Confirm"),
        tool.desktop_read("get_app_state", app="com.example.Editor", role="AXButton"),
        tool.desktop_read("list_folders", timeout_ms=1000),
    ):
        assert json.loads((await call).content)["status"] == "error"
    request.assert_not_awaited()

    # Matched wait_for with default observation="both" returns image + matched payload.
    res1 = await tool.desktop_read(
        "wait_for",
        app="com.example.Editor",
        text="Confirm",
        role="AXButton",
        state="present",
        timeout_ms=2500,
    )
    payload1 = json.loads(res1.content)
    assert (payload1["status"], payload1["result"]["matched"], len(res1.images)) == ("ok", True, 1)
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "text": "Confirm",
        "role": "AXButton",
        "state": "present",
        "timeout_ms": 2500,
    }

    # Timed-out wait_for with observation="tree" returns ok with matched=False and fresh state.
    res2 = await tool.desktop_read(
        "wait_for",
        app="com.example.Editor",
        role="AXProgressIndicator",
        state="absent",
        observation="tree",
    )
    payload2 = json.loads(res2.content)
    assert (payload2["status"], payload2["result"]["matched"], len(res2.images)) == ("ok", False, 0)
    assert request.await_args_list[1].args[1].parameters == {
        "app": "com.example.Editor",
        "role": "AXProgressIndicator",
        "state": "absent",
        "observation": "tree",
    }

    # Warning without screenshot degrades cleanly to partial.
    res3 = await tool.desktop_read("wait_for", app="com.example.Editor", text="Confirm")
    payload3 = json.loads(res3.content)
    assert (payload3["status"], payload3["result"]["matched"], len(res3.images)) == ("partial", True, 0)


@pytest.mark.asyncio
async def test_desktop_read_window_id_validation_wire_forwarding_and_legacy_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """window_id validates locally, forwards on get_app_state/screenshot, omits when absent, and translates legacy errors."""
    ok_tree = {
        "action": "get_app_state",
        "observation": {"mode": "tree"},
        "state": {"state_id": "s1", "window_id": 202, "elements": []},
    }
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=ok_tree),
        DesktopResponse("r2", "s", True, result=ok_tree),
        DesktopResponse("r3", "s", False, error="Unexpected desktop parameters: window_id."),
    )
    tool = _configured_tool(monkeypatch)

    for call in (
        tool.desktop_read("get_app_state", app="com.example.Editor", window_id=0),
        tool.desktop_read("get_app_state", app="com.example.Editor", window_id=-1),
        tool.desktop_read("screenshot", app="com.example.Editor", window_id=True),
        tool.desktop_read("status", window_id=202),
        tool.desktop_read("list_apps", window_id=202),
        tool.desktop_read("list_folders", window_id=202),
    ):
        assert json.loads((await call).content)["status"] == "error"
    request.assert_not_awaited()

    pinned = await tool.desktop_read("get_app_state", app="com.example.Editor", window_id=202, observation="tree")
    assert json.loads(pinned.content)["status"] == "ok"
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "window_id": 202,
        "observation": "tree",
    }

    unpinned = await tool.desktop_read("get_app_state", app="com.example.Editor", observation="tree")
    assert json.loads(unpinned.content)["status"] == "ok"
    assert "window_id" not in request.await_args_list[1].args[1].parameters

    legacy = json.loads(
        (await tool.desktop_read("get_app_state", app="com.example.Editor", window_id=202, observation="tree")).content,
    )
    assert legacy["status"] == "error"
    assert "older version" in legacy["message"]
    assert "window_id" in legacy["message"]


@pytest.mark.asyncio
async def test_desktop_read_get_app_state_filter_and_bounds_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """desktop_read forwards get_app_state filter/bounds options and rejects invalid or misplaced combinations."""
    ok_state = {
        "action": "get_app_state",
        "observation": {"mode": "tree"},
        "state": {"state_id": "s1", "elements": [], "truncated": False, "stability": "stable"},
    }
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=ok_state),
        DesktopResponse("r2", "s", True, result=ok_state),
    )
    tool = _configured_tool(monkeypatch)

    # Invalid/misplaced combinations fail locally without sending a command.
    for call in (
        tool.desktop_read("screenshot", app="com.example.Editor", interactive_only=True),
        tool.desktop_read("list_apps", query="Save"),
        tool.desktop_read("list_folders", root_ref="a1b2c3d4"),
        tool.desktop_read("get_app_state", app="com.example.Editor", observation="screenshot", interactive_only=True),
        tool.desktop_read("get_app_state", app="com.example.Editor", observation="screenshot", include_bounds=True),
        tool.desktop_read("get_app_state", app="com.example.Editor", query="   "),
        tool.desktop_read("get_app_state", app="com.example.Editor", root_ref=""),
        tool.desktop_read("get_app_state", app="com.example.Editor", interactive_only="yes"),  # type: ignore[arg-type]
        tool.desktop_read("get_app_state", app="com.example.Editor", include_bounds=1),  # type: ignore[arg-type]
    ):
        assert json.loads((await call).content)["status"] == "error"
    request.assert_not_awaited()

    # Default get_app_state omits default boolean filter flags on the wire.
    default_res = await tool.desktop_read("get_app_state", app="com.example.Editor", observation="tree")
    assert json.loads(default_res.content)["status"] == "ok"
    assert request.await_args_list[0].args[1].parameters == {"app": "com.example.Editor", "observation": "tree"}

    # Explicit filter/bounds options are forwarded cleanly.
    filtered_res = await tool.desktop_read(
        "get_app_state",
        app="com.example.Editor",
        observation="tree",
        interactive_only=True,
        query="Save",
        root_ref="a1b2c3d4",
        include_bounds=True,
    )
    assert json.loads(filtered_res.content)["status"] == "ok"
    assert request.await_args_list[1].args[1].parameters == {
        "app": "com.example.Editor",
        "interactive_only": True,
        "query": "Save",
        "root_ref": "a1b2c3d4",
        "include_bounds": True,
        "observation": "tree",
    }


@pytest.mark.asyncio
async def test_get_app_state_threads_full_state_and_rejects_other_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    """full_state=True forwards on get_app_state, omits by default, and fails before delivery elsewhere."""
    responses = iter(
        [
            DesktopResponse(
                "r1",
                "s",
                True,
                result={"observation": {"mode": "tree"}, "state": {"state_id": "s1", "elements": []}},
            ),
            DesktopResponse(
                "r2",
                "s",
                True,
                result={"observation": {"mode": "tree"}, "state": {"state_id": "s2", "elements": []}},
            ),
        ],
    )
    request = AsyncMock(side_effect=lambda *_args, **_kwargs: next(responses))
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.get_tool_runtime_context",
        lambda: SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=object()),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(request),
    )
    tool = _configured_tool(monkeypatch)

    default_res = await tool.desktop_read("get_app_state", app="com.example.Editor", observation="tree")
    assert json.loads(default_res.content)["status"] == "ok"
    assert request.await_args_list[0].args[1].parameters == {"app": "com.example.Editor", "observation": "tree"}

    full_res = await tool.desktop_read("get_app_state", app="com.example.Editor", observation="tree", full_state=True)
    assert json.loads(full_res.content)["status"] == "ok"
    assert request.await_args_list[1].args[1].parameters == {
        "app": "com.example.Editor",
        "observation": "tree",
        "full_state": True,
    }

    for action, kwargs in (
        ("screenshot", {"app": "com.example.Editor", "full_state": True}),
        ("list_apps", {"full_state": True}),
        ("read_file", {"root_id": "r", "path": "a.txt", "full_state": True}),
        ("get_app_state", {"app": "com.example.Editor", "full_state": "yes"}),
    ):
        err = await tool.desktop_read(action, **kwargs)  # type: ignore[arg-type]
        assert json.loads(err.content)["status"] == "error"
    assert request.await_count == 2


@pytest.mark.asyncio
async def test_screenshot_failure_preserves_state_id_for_empty_no_change_delta_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Screenshot decryption failure keeps state_id on an empty no-change diff, but strips it on an empty tree."""
    context = SimpleNamespace(
        session_id="session-1",
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    no_change_diff = {
        "state_id": "state-diff",
        "elements": [],
        "diff": {"base_state_id": "state-1", "added": 0, "changed": 0, "removed": 0, "unchanged": 4},
        "removed": [],
        "truncated": False,
        "stability": "stable",
    }
    truly_empty = {
        "state_id": "state-empty",
        "elements": [],
        "truncated": False,
        "stability": "stable",
    }
    responses = iter(
        [
            DesktopResponse(
                "r1",
                "session-1",
                True,
                result={"observation": {"mode": "both"}, "state": no_change_diff},
                screenshot=MEDIA,
            ),
            DesktopResponse(
                "r2",
                "session-1",
                True,
                result={"observation": {"mode": "both"}, "state": truly_empty},
                screenshot=MEDIA,
            ),
        ],
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.get_tool_runtime_context", lambda: context)
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.desktop_response_router",
        lambda _client: _fake_router(AsyncMock(side_effect=lambda *_args, **_kwargs: next(responses))),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(side_effect=DesktopMediaError("Decryption failed.")),
    )
    tool = _configured_tool(monkeypatch)

    diff_payload = json.loads((await tool.desktop_read("get_app_state", app="com.example.Editor")).content)
    assert diff_payload["status"] == "partial"
    assert diff_payload["result"]["state"]["state_id"] == "state-diff"

    empty_payload = json.loads((await tool.desktop_read("get_app_state", app="com.example.Editor")).content)
    assert empty_payload["status"] == "partial"
    assert "state_id" not in empty_payload["result"]["state"]


@pytest.mark.asyncio
async def test_desktop_read_combines_window_id_with_full_state_and_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """window_id forwards alongside full_state and filter options on get_app_state."""
    ok_tree = {
        "action": "get_app_state",
        "observation": {"mode": "tree"},
        "state": {"state_id": "s1", "window_id": 202, "elements": []},
    }
    request = _route_desktop_requests(monkeypatch, DesktopResponse("r1", "s", True, result=ok_tree))
    tool = _configured_tool(monkeypatch)

    result = await tool.desktop_read(
        "get_app_state",
        app="com.example.Editor",
        window_id=202,
        observation="tree",
        full_state=True,
        interactive_only=True,
        query="Save",
        include_bounds=True,
    )
    assert json.loads(result.content)["status"] == "ok"
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "window_id": 202,
        "full_state": True,
        "interactive_only": True,
        "query": "Save",
        "include_bounds": True,
        "observation": "tree",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "parameters"),
    [
        ("scroll", {"direction": "down", "pixels": 41}),
        ("keypress", {"symbolic_hotkey": "input_source_prev"}),
        (
            "drag",
            {"start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4, "duration_ms": 700, "waypoints": [{"x": 3, "y": 2}]},
        ),
    ],
)
async def test_motion_controls_forward_without_implicit_pages(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    parameters: dict[str, object],
) -> None:
    """New parameters get from the public desktop_control signature to the actual command."""
    result = {"action": action, "action_completed": True, "observation": {"mode": "none"}}
    request = _route_desktop_requests(monkeypatch, DesktopResponse("r1", "s", True, result=result))
    tool = _configured_tool(monkeypatch)
    await tool.desktop_control(action, app="primary-screen", state_id="s1", observation="none", **parameters)
    assert request.await_args_list[0].args[1].parameters == {
        "app": "primary-screen",
        "state_id": "s1",
        "observation": "none",
        **parameters,
    }


@pytest.mark.asyncio
async def test_batch_and_element_targeted_keypress_validation_and_wire_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch mutual exclusion, wait/settle budgets, and element-targeted keypress validate locally before delivery."""
    ok_tree = {
        "action": "batch",
        "action_completed": True,
        "completed_steps": 3,
        "total_steps": 3,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s2", "elements": []},
    }
    ok_keypress = {
        "action": "keypress",
        "action_completed": True,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s3", "elements": []},
    }
    ok_none = {
        "action": "batch",
        "action_completed": True,
        "completed_steps": 1,
        "total_steps": 1,
        "observation": {"mode": "none"},
    }
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=ok_keypress),
        DesktopResponse("r2", "s", True, result=ok_tree),
        DesktopResponse("r3", "s", True, result=ok_none),
    )
    tool = _configured_tool(monkeypatch)

    # Mutual exclusion & local validation errors fail before Matrix delivery.
    for call in (
        tool.desktop_control(
            "click",
            app="com.example.Editor",
            state_id="s1",
            x=10,
            y=10,
            steps=[{"action": "wait", "ms": 10}],
        ),
        tool.desktop_control(
            "batch",
            app="com.example.Editor",
            state_id="s1",
            x=10,
            steps=[{"action": "wait", "ms": 10}],
        ),
        tool.desktop_control(
            "batch",
            app="com.example.Editor",
            state_id="s1",
            value="hi",
            steps=[{"action": "wait", "ms": 10}],
        ),
        tool.desktop_control(
            "batch",
            app="com.example.Editor",
            state_id="s1",
            element_ref="ref0",
            steps=[{"action": "wait", "ms": 10}],
        ),
        tool.desktop_control(
            "batch",
            app="com.example.Editor",
            state_id="s1",
            button="right",
            steps=[{"action": "wait", "ms": 10}],
        ),
        tool.desktop_control("batch", app="com.example.Editor", state_id="s1", steps=[]),
        tool.desktop_control("batch", app="com.example.Editor", steps=[{"action": "wait", "ms": 100}]),
        tool.desktop_control(
            "batch",
            app="com.example.Editor",
            steps=[{"action": "click_element", "element_index": 0}],
        ),
        tool.desktop_control(
            "batch",
            app="com.example.Editor",
            state_id="s1",
            steps=[{"action": "wait", "ms": 2_000}],
            settle_ms=1_500,
        ),
        tool.desktop_control(
            "keypress",
            app="com.example.Editor",
            state_id="s1",
            keys=["return"],
            element_index=-1,
        ),
    ):
        assert json.loads((await call).content)["status"] == "error"

    short = DesktopTools(
        timeout_seconds=1.5,
        credentials_manager=MagicMock(spec=CredentialsManager),
        worker_target=_desktop_target(),
    )
    short_res = json.loads(
        (
            await short.desktop_control(
                "batch",
                app="com.example.Editor",
                state_id="s1",
                steps=[{"action": "drag", "start_x": 0, "start_y": 0, "end_x": 10, "end_y": 10, "duration_ms": 1_000}],
                settle_ms=600,
            )
        ).content,
    )
    assert (short_res["status"], "shorter than the request timeout" in short_res["message"]) == ("error", True)
    request.assert_not_awaited()

    # Valid element-targeted keypress sends element_ref on the wire.
    kp_res = await tool.desktop_control(
        "keypress",
        app="com.example.Editor",
        state_id="s1",
        element_ref="ref-field",
        keys=["Return"],
        observation="tree",
    )
    assert json.loads(kp_res.content)["status"] == "ok"
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "state_id": "s1",
        "element_ref": "ref-field",
        "keys": ["return"],
        "observation": "tree",
    }

    # Valid batch normalizes steps and transmits settle_ms/observation.
    batch_res = await tool.desktop_control(
        "batch",
        app="com.example.Editor",
        state_id="s1",
        steps=[
            {"action": "set_value", "element_ref": "ref-field", "value": "hello"},
            {"action": "wait", "ms": 200},
            {"action": "keypress", "element_ref": "ref-field", "keys": ["Return"]},
        ],
        observation="tree",
        settle_ms=300,
    )
    assert json.loads(batch_res.content)["status"] == "ok"
    assert request.await_args_list[1].args[1].parameters == {
        "app": "com.example.Editor",
        "state_id": "s1",
        "steps": [
            {"action": "set_value", "element_ref": "ref-field", "value": "hello"},
            {"action": "wait", "ms": 200},
            {"action": "keypress", "element_ref": "ref-field", "keys": ["return"]},
        ],
        "observation": "tree",
        "settle_ms": 300,
    }

    # Valid batch with per-step state_id (no top-level state_id) and observation="none".
    per_step_res = await tool.desktop_control(
        "batch",
        app="com.example.Editor",
        steps=[{"action": "click_element", "state_id": "s1", "element_index": 0}],
        observation="none",
    )
    assert (json.loads(per_step_res.content)["status"], bool(per_step_res.images)) == ("ok", False)
    assert request.await_args_list[2].args[1].parameters == {
        "app": "com.example.Editor",
        "steps": [{"action": "click_element", "state_id": "s1", "element_index": 0}],
        "observation": "none",
    }


@pytest.mark.asyncio
async def test_blocking_sheet_refusal_is_structured_in_tool_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dry refusal reaches the model with both the reason and the delivery outcome."""
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "r1",
            "s",
            False,
            error="A blocking sheet prevented input.",
            result={"refusal_reason": "blocking_sheet", "action_outcome": "not_sent"},
        ),
    )
    tool = _configured_tool(monkeypatch)
    result = await tool.desktop_control("click_element", app="com.example.Editor", state_id="s1", element_index=0)
    payload = json.loads(result.content)
    assert (payload["status"], payload["refusal_reason"], payload["action_outcome"]) == (
        "error",
        "blocking_sheet",
        "not_sent",
    )


@pytest.mark.asyncio
async def test_batch_partial_outcome_maps_screenshot_and_state_to_partial_tool_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial batch responses always return status='partial' and attach the decrypted follow-up screenshot when present."""
    partial_body = {
        "action": "batch",
        "action_completed": False,
        "action_outcome": "partial",
        "completed_steps": 1,
        "total_steps": 2,
        "failed_step": {"index": 1, "action": "click", "error": "Accessibility state changed."},
        "warning": "Desktop batch completed 1 of 2 steps before step 1 (click) failed.",
        "observation": {"mode": "both"},
        "state": {"state_id": "fresh-2", "elements": [], "truncated": False, "stability": "stable"},
    }
    screenshot = EncryptedDesktopMedia(
        url="mxc://example.org/shot",
        key="k",
        iv="iv",
        sha256="hash",
        mime_type="image/jpeg",
        size=12,
    )
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=partial_body, screenshot=screenshot),
        DesktopResponse("r2", "s", True, result={**partial_body, "observation": {"mode": "tree"}}),
        DesktopResponse("r3", "s", True, result=partial_body, screenshot=screenshot),
    )
    downloads = [b"jpeg-bytes", DesktopMediaError("bad key")]

    async def fake_download(*_args: object, **_kwargs: object) -> bytes:
        outcome = downloads.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", fake_download)
    tool = _configured_tool(monkeypatch)
    steps = [{"action": "click_element", "element_index": 0}, {"action": "click", "x": 10, "y": 10}]

    # 1. Partial batch with screenshot -> status="partial" + image attached + fresh state preserved.
    with_shot = await tool.desktop_control("batch", app="com.example.Editor", state_id="s1", steps=steps)
    payload1 = json.loads(with_shot.content)
    assert payload1["status"] == "partial"
    assert payload1["result"]["completed_steps"] == 1
    assert payload1["result"]["state"]["state_id"] == "fresh-2"
    assert len(with_shot.images) == 1
    assert (with_shot.images[0].content, with_shot.images[0].mime_type) == (b"jpeg-bytes", "image/jpeg")

    # 2. Partial batch without screenshot (tree mode) -> status="partial" without erroring on missing screenshot.
    tree_only = await tool.desktop_control(
        "batch",
        app="com.example.Editor",
        state_id="s1",
        steps=steps,
        observation="tree",
    )
    payload2 = json.loads(tree_only.content)
    assert (payload2["status"], bool(tree_only.images)) == ("partial", False)
    assert payload2["result"]["failed_step"]["index"] == 1

    # 3. Partial batch when screenshot decryption fails -> status="partial" without claiming full completion.
    dec_fail = await tool.desktop_control("batch", app="com.example.Editor", state_id="s1", steps=steps)
    payload3 = json.loads(dec_fail.content)
    assert (payload3["status"], bool(dec_fail.images)) == ("partial", False)
    assert "1 of 2 steps" in payload3["message"]
    assert "The desktop action completed," not in payload3["message"]


@pytest.mark.asyncio
async def test_unknown_click_with_screenshot_keeps_partial_tool_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh screenshot is evidence for inspection, not a completed-action receipt."""
    result = {
        "action": "double_click",
        "action_outcome": "unknown",
        "warning": "Background click effect is unverified.",
        "state": {"state_id": "fresh-2", "elements": []},
    }
    _route_desktop_requests(monkeypatch, DesktopResponse("r1", "s", True, result=result, screenshot=MEDIA))
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))
    tool = _configured_tool(monkeypatch)

    receipt = await tool.desktop_control("double_click", app="com.example.Editor", state_id="s1", x=10, y=10)

    payload = json.loads(receipt.content)
    assert payload["status"] == "partial"
    assert payload["result"] == result
    assert receipt.images[0].content == b"jpeg"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_screenshot", [True, False])
async def test_malformed_click_outcome_is_treated_as_missing(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_screenshot: bool,
) -> None:
    """A non-string wire outcome must not obstruct rendering the rest of the receipt."""
    result = {"action": "double_click", "action_outcome": {"bad": "value"}}
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=result, screenshot=MEDIA if with_screenshot else None),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))
    tool = _configured_tool(monkeypatch)

    receipt = await tool.desktop_control("double_click", app="com.example.Editor", state_id="s1", x=10, y=10)

    payload = json.loads(receipt.content)
    assert payload["status"] == ("ok" if with_screenshot else "error")
    assert bool(receipt.images) is with_screenshot


@pytest.mark.asyncio
async def test_desktop_tool_wait_for_window_id_diff_filter_guards_and_batch_settle_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wait_for forwards window_id, rejects get_app_state-only filters, degrades on decrypt error; batch forwards settle_ms=0."""
    matched_tree = {
        "action": "wait_for",
        "matched": True,
        "elapsed_ms": 90,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s-wait", "window_id": 202, "elements": []},
    }
    matched_both = {
        "action": "wait_for",
        "matched": True,
        "elapsed_ms": 90,
        "observation": {"mode": "both"},
        "state": {"state_id": "s-wait-2", "window_id": 202, "elements": []},
    }
    batch_ok = {
        "action": "batch",
        "action_completed": True,
        "completed_steps": 1,
        "total_steps": 1,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s-batch", "elements": []},
    }
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result=matched_tree),
        DesktopResponse("r2", "s", False, error="Unexpected desktop parameters: window_id."),
        DesktopResponse("r3", "s", True, result=matched_both, screenshot=MEDIA),
        DesktopResponse("r4", "s", True, result=batch_ok),
        DesktopResponse("r5", "s", True, result=batch_ok),
    )
    monkeypatch.setattr(
        "mindroom.custom_tools.desktop.download_encrypted_screenshot",
        AsyncMock(side_effect=DesktopMediaError("bad key")),
    )
    tool = _configured_tool(monkeypatch)

    for invalid_call in (
        tool.desktop_read("wait_for", app="com.example.Editor", text="Ready", window_id=0),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Ready", full_state=True),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Ready", interactive_only=True),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Ready", query="x"),
        tool.desktop_read("wait_for", app="com.example.Editor", text="Ready", include_bounds=True),
    ):
        assert json.loads((await invalid_call).content)["status"] == "error"
    request.assert_not_awaited()

    res_pinned = await tool.desktop_read(
        "wait_for",
        app="com.example.Editor",
        window_id=202,
        role="AXSheet",
        timeout_ms=2500,
        observation="tree",
    )
    assert json.loads(res_pinned.content)["status"] == "ok"
    assert request.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "window_id": 202,
        "role": "AXSheet",
        "timeout_ms": 2500,
        "observation": "tree",
    }

    legacy = json.loads(
        (
            await tool.desktop_read(
                "wait_for",
                app="com.example.Editor",
                window_id=202,
                text="Ready",
                observation="tree",
            )
        ).content,
    )
    assert (legacy["status"], "older version" in legacy["message"], "window_id" in legacy["message"]) == (
        "error",
        True,
        True,
    )

    decrypt_fail = await tool.desktop_read("wait_for", app="com.example.Editor", window_id=202, text="Ready")
    decrypt_payload = json.loads(decrypt_fail.content)
    assert (decrypt_payload["status"], bool(decrypt_fail.images)) == ("partial", False)
    assert "could not be decrypted" in decrypt_payload["message"]

    steps = [{"action": "click_element", "element_ref": "r0"}]
    assert (
        json.loads(
            (
                await tool.desktop_control(
                    "batch",
                    app="com.example.Editor",
                    state_id="s1",
                    steps=steps,
                    observation="tree",
                    settle_ms=0,
                )
            ).content,
        )["status"]
        == "ok"
    )
    assert request.await_args_list[3].args[1].parameters["settle_ms"] == 0

    assert (
        json.loads(
            (
                await tool.desktop_control(
                    "batch",
                    app="com.example.Editor",
                    state_id="s1",
                    steps=steps,
                    observation="tree",
                )
            ).content,
        )["status"]
        == "ok"
    )
    assert "settle_ms" not in request.await_args_list[4].args[1].parameters


@pytest.mark.asyncio
async def test_cached_capabilities_downgrade_optimization_flags_and_refresh_on_upgrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached status capabilities downgrade only pure optimization flags pre-send and refresh when helper upgrades."""
    ok_both = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "both"},
        "state": {"state_id": "s2", "elements": []},
    }
    ok_tree = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s3", "elements": []},
    }
    ok_none = {"action": "click", "action_completed": True, "observation": {"mode": "none"}}
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "st-legacy",
            "s",
            True,
            result={"bridge": {"version": "2026.10.100", "observation_modes": ["tree", "screenshot", "both"]}},
        ),
        DesktopResponse("c1", "s", True, result=ok_both, screenshot=MEDIA),
        DesktopResponse("c2", "s", True, result=ok_tree),
        DesktopResponse("c2-zero", "s", True, result=ok_tree),
        DesktopResponse(
            "st-clamped",
            "s",
            True,
            result={
                "bridge": {
                    "version": "2026.11.740",
                    "observation_modes": ["tree", "screenshot", "both"],
                    "max_settle_ms": 1000,
                },
            },
        ),
        DesktopResponse("c3", "s", True, result=ok_tree),
        DesktopResponse("c3-zero", "s", True, result=ok_tree),
        DesktopResponse(
            "st-new",
            "s",
            True,
            result={
                "bridge": {
                    "version": "2026.11.751",
                    "observation_modes": ["tree", "screenshot", "both", "none"],
                    "max_settle_ms": 2000,
                },
            },
        ),
        DesktopResponse("c4", "s", True, result=ok_none),
        DesktopResponse("c5", "s", True, result=ok_tree),
        DesktopResponse("c6", "s", True, result=ok_tree),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))
    tool = _configured_tool(monkeypatch)
    click = lambda **kw: tool.desktop_control("click", app="com.example.Editor", state_id="s1", x=10, y=10, **kw)  # noqa: E731

    # 1. Legacy status caches unsupported observation="none" and missing max_settle_ms.
    assert json.loads((await tool.desktop_read("status")).content)["status"] == "ok"

    # observation="none" is stripped pre-send (single request, no wasted rejection) with non-fatal notice.
    res_none = await click(observation="none")
    payload_none = json.loads(res_none.content)
    assert payload_none["status"] == "ok"
    assert len(res_none.images) == 1
    assert "2026.10.100" in payload_none["notice"]
    assert "observation='none'" in payload_none["notice"]
    assert "observation" not in request.await_args_list[1].args[1].parameters
    assert request.await_count == 2

    # settle_ms (both positive and explicit 0) is stripped pre-send while supported observation="tree" is preserved.
    payload_settle = json.loads((await click(observation="tree", settle_ms=500)).content)
    assert payload_settle["status"] == "ok"
    assert "settle_ms" in payload_settle["notice"]
    assert request.await_args_list[2].args[1].parameters["observation"] == "tree"
    assert "settle_ms" not in request.await_args_list[2].args[1].parameters

    payload_settle_zero = json.loads((await click(observation="tree", settle_ms=0)).content)
    assert payload_settle_zero["status"] == "ok"
    assert "settle_ms" in payload_settle_zero["notice"]
    assert "settle_ms" not in request.await_args_list[3].args[1].parameters

    # 2. Helper advertising smaller max_settle_ms clamps positive settle_ms and preserves explicit settle_ms=0.
    assert json.loads((await tool.desktop_read("status")).content)["status"] == "ok"
    payload_clamped = json.loads((await click(observation="tree", settle_ms=1500)).content)
    assert payload_clamped["status"] == "ok"
    assert "1500->1000" in payload_clamped["notice"]
    assert request.await_args_list[5].args[1].parameters["settle_ms"] == 1000

    payload_clamped_zero = json.loads((await click(observation="tree", settle_ms=0)).content)
    assert payload_clamped_zero["status"] == "ok"
    assert "notice" not in payload_clamped_zero
    assert request.await_args_list[6].args[1].parameters["settle_ms"] == 0

    # 3. Upgraded helper status refreshes capabilities; full flags pass through with no notice.
    assert json.loads((await tool.desktop_read("status")).content)["status"] == "ok"
    payload_new_none = json.loads((await click(observation="none")).content)
    assert payload_new_none["status"] == "ok"
    assert "notice" not in payload_new_none
    assert request.await_args_list[8].args[1].parameters["observation"] == "none"

    payload_new_settle = json.loads((await click(observation="tree", settle_ms=1500)).content)
    assert payload_new_settle["status"] == "ok"
    assert "notice" not in payload_new_settle
    assert request.await_args_list[9].args[1].parameters["settle_ms"] == 1500

    payload_new_zero = json.loads((await click(observation="tree", settle_ms=0)).content)
    assert payload_new_zero["status"] == "ok"
    assert "notice" not in payload_new_zero
    assert request.await_args_list[10].args[1].parameters["settle_ms"] == 0


@pytest.mark.asyncio
async def test_lazy_skew_fallback_retries_once_and_caches_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold-start pre-execution skew retries ONCE, caches device limits, and shares router cache across turns."""
    ok_both = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "both"},
        "state": {"state_id": "s2", "elements": []},
    }
    ok_tree = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s3", "elements": []},
    }
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))

    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", False, error="Desktop observation must be tree, screenshot, or both."),
        DesktopResponse("r2", "s", True, result=ok_both, screenshot=MEDIA),
        DesktopResponse("r3", "s", True, result=ok_both, screenshot=MEDIA),
        DesktopResponse("r4", "s", False, error="Unexpected desktop parameters: settle_ms."),
        DesktopResponse("r5", "s", True, result=ok_tree),
        DesktopResponse("r6", "s", True, result=ok_tree),
    )
    tool = _configured_tool(monkeypatch)
    click = lambda **kw: tool.desktop_control("click", app="com.example.Editor", state_id="s1", x=10, y=10, **kw)  # noqa: E731

    first = await click(observation="none")
    first_payload = json.loads(first.content)
    assert (first_payload["status"], len(first.images), request.await_count) == ("ok", 1, 2)
    assert "observation='none'" in first_payload["notice"]
    cmd_initial, cmd_retry = request.await_args_list[0].args[1], request.await_args_list[1].args[1]
    assert cmd_initial.parameters["observation"] == "none"
    assert "observation" not in cmd_retry.parameters
    assert (cmd_retry.request_id != cmd_initial.request_id, cmd_retry.sequence) == (True, cmd_initial.sequence + 1)

    # Warm cache avoids a second rejected round-trip.
    second = json.loads((await click(observation="none")).content)
    assert (second["status"], request.await_count) == ("ok", 3)
    assert "observation" not in request.await_args_list[2].args[1].parameters

    # settle_ms skew preserves observation="tree", retries once, and caches max_settle_ms=0.
    settle_first = json.loads((await click(observation="tree", settle_ms=500)).content)
    assert (settle_first["status"], request.await_count) == ("ok", 5)
    assert "settle_ms" in settle_first["notice"]
    assert request.await_args_list[4].args[1].parameters["observation"] == "tree"
    assert "settle_ms" not in request.await_args_list[4].args[1].parameters
    assert json.loads((await click(observation="tree", settle_ms=500)).content)["status"] == "ok"
    assert request.await_count == 6

    # Shared router.capabilities persists across separate DesktopTools instances (turns).
    shared_req = AsyncMock(
        side_effect=[
            DesktopResponse("sh1", "s", False, error="Desktop observation must be tree, screenshot, or both."),
            DesktopResponse("sh2", "s", True, result=ok_both, screenshot=MEDIA),
            DesktopResponse("sh3", "s", True, result=ok_both, screenshot=MEDIA),
        ],
    )
    shared_router = _fake_router(shared_req)
    monkeypatch.setattr("mindroom.custom_tools.desktop.desktop_response_router", lambda _client: shared_router)
    turn1, turn2 = _configured_tool(monkeypatch), _configured_tool(monkeypatch)
    assert (
        json.loads(
            (
                await turn1.desktop_control(
                    "click",
                    app="com.example.Editor",
                    state_id="s1",
                    x=10,
                    y=10,
                    observation="none",
                )
            ).content,
        )["status"]
        == "ok"
    )
    turn2_payload = json.loads(
        (
            await turn2.desktop_control(
                "click",
                app="com.example.Editor",
                state_id="s1",
                x=10,
                y=10,
                observation="none",
            )
        ).content,
    )
    assert (turn2_payload["status"], shared_req.await_count) == ("ok", 3)
    assert "observation='none'" in turn2_payload["notice"]


@pytest.mark.asyncio
async def test_lazy_skew_fallback_handles_combined_and_clamped_skew_while_failing_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combined/clamped pre-execution skew retries once; unknown, completed, or semantic errors never retry."""
    ok_both = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "both"},
        "state": {"state_id": "s2", "elements": []},
    }
    ok_tree = {
        "action": "click",
        "action_completed": True,
        "observation": {"mode": "tree"},
        "state": {"state_id": "s3", "elements": []},
    }
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))

    # Ancient helper rejecting both observation and settle_ms retries once with both stripped.
    ancient_req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("a1", "s", False, error="Unexpected desktop parameters: observation, settle_ms."),
        DesktopResponse("a2", "s", True, result=ok_both, screenshot=MEDIA),
    )
    ancient_payload = json.loads(
        (
            await _configured_tool(monkeypatch).desktop_control(
                "click",
                app="com.example.Editor",
                state_id="s1",
                x=10,
                y=10,
                observation="tree",
                settle_ms=500,
            )
        ).content,
    )
    assert (ancient_payload["status"], ancient_req.await_count) == ("ok", 2)
    assert "observation='tree'" in ancient_payload["notice"]
    assert "settle_ms" in ancient_payload["notice"]
    assert "observation" not in ancient_req.await_args_list[1].args[1].parameters
    assert "settle_ms" not in ancient_req.await_args_list[1].args[1].parameters

    # Cold-start explicit settle_ms=0 rejection strips settle_ms, retries once, and caches max_settle_ms=0.
    zero_req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("z1", "s", False, error="Unexpected desktop parameters: settle_ms."),
        DesktopResponse("z2", "s", True, result=ok_tree),
        DesktopResponse("z3", "s", True, result=ok_tree),
    )
    zero_tool = _configured_tool(monkeypatch)
    zero_payload = json.loads(
        (
            await zero_tool.desktop_control(
                "click",
                app="com.example.Editor",
                state_id="s1",
                x=10,
                y=10,
                observation="tree",
                settle_ms=0,
            )
        ).content,
    )
    assert (zero_payload["status"], zero_req.await_count) == ("ok", 2)
    assert "settle_ms" in zero_payload["notice"]
    assert zero_req.await_args_list[0].args[1].parameters["settle_ms"] == 0
    assert "settle_ms" not in zero_req.await_args_list[1].args[1].parameters
    zero_cached = json.loads(
        (
            await zero_tool.desktop_control(
                "click",
                app="com.example.Editor",
                state_id="s1",
                x=10,
                y=10,
                observation="tree",
                settle_ms=0,
            )
        ).content,
    )
    assert (zero_cached["status"], zero_req.await_count) == ("ok", 3)
    assert "settle_ms" not in zero_req.await_args_list[2].args[1].parameters

    # Lower max_settle_ms range error clamps settle_ms and retries once.
    clamp_req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("cl1", "s", False, error="Desktop settle_ms must be an integer from 0 to 1000."),
        DesktopResponse("cl2", "s", True, result=ok_tree),
    )
    clamp_payload = json.loads(
        (
            await _configured_tool(monkeypatch).desktop_control(
                "click",
                app="com.example.Editor",
                state_id="s1",
                x=10,
                y=10,
                observation="tree",
                settle_ms=1500,
            )
        ).content,
    )
    assert (clamp_payload["status"], clamp_req.await_count) == ("ok", 2)
    assert "1500->1000" in clamp_payload["notice"]
    assert clamp_req.await_args_list[1].args[1].parameters["settle_ms"] == 1000

    # Fail-closed invariants: NEVER retry on timeout/unknown, completed action, non-optimization params, or unsupported action.
    for failure, call_kwargs in (
        (DesktopRequestError("timed out", request_id="req-unknown"), {"observation": "none"}),
        (
            DesktopResponse(
                "f1",
                "s",
                False,
                error="Desktop observation must be tree, screenshot, or both.",
                result={"action_completed": True},
            ),
            {"observation": "none"},
        ),
        (
            DesktopResponse(
                "f2",
                "s",
                False,
                error="Unexpected desktop parameters: settle_ms.",
                result={"action_outcome": "unknown"},
            ),
            {"observation": "tree", "settle_ms": 500},
        ),
        (
            DesktopResponse("f3", "s", False, error="Unexpected desktop parameters: extra, settle_ms."),
            {"observation": "tree", "settle_ms": 500},
        ),
        (
            DesktopResponse("f4", "s", False, error="Unsupported desktop action: click."),
            {"observation": "tree", "settle_ms": 500},
        ),
    ):
        guard_req = _route_desktop_requests(monkeypatch, failure)
        guard_payload = json.loads(
            (
                await _configured_tool(monkeypatch).desktop_control(
                    "click",
                    app="com.example.Editor",
                    state_id="s1",
                    x=10,
                    y=10,
                    **call_kwargs,
                )
            ).content,
        )
        assert (guard_payload["status"], guard_req.await_count) == ("error", 1)

    # Retry itself failing never loops past one retry and surfaces the retry error.
    retry_fail_req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("rf1", "s", False, error="Desktop observation must be tree, screenshot, or both."),
        DesktopResponse("rf2", "s", False, error="Control lease expired."),
    )
    retry_fail_payload = json.loads(
        (
            await _configured_tool(monkeypatch).desktop_control(
                "click",
                app="com.example.Editor",
                state_id="s1",
                x=10,
                y=10,
                observation="none",
            )
        ).content,
    )
    assert (retry_fail_payload["status"], retry_fail_req.await_count) == ("error", 2)
    assert "Control lease expired" in retry_fail_payload["message"]


@pytest.mark.asyncio
async def test_capability_skew_across_diff_filters_window_batch_keypress_and_wait_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure read-only flags (full_state, include_bounds) downgrade cleanly; semantic features fail closed with legacy hints."""
    ok_state = {
        "action": "get_app_state",
        "observation": {"mode": "tree"},
        "state": {"state_id": "s1", "elements": [], "truncated": False, "stability": "stable"},
    }
    # 1. full_state and include_bounds downgrade cleanly once, stay cached, and reset on upgraded status.
    read_req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("fs1", "s", False, error="Unexpected desktop parameters: full_state, include_bounds."),
        DesktopResponse("fs2", "s", True, result=ok_state),
        DesktopResponse("fs3", "s", True, result=ok_state),
        DesktopResponse(
            "st-up",
            "s",
            True,
            result={
                "bridge": {
                    "version": "2026.11.800",
                    "observation_modes": ["tree", "screenshot", "both", "none"],
                    "max_settle_ms": 2000,
                    "batch_max_steps": 10,
                },
            },
        ),
        DesktopResponse("fs4", "s", True, result=ok_state),
    )
    tool = _configured_tool(monkeypatch)
    first_state = json.loads(
        (
            await tool.desktop_read(
                "get_app_state",
                app="com.example.Editor",
                observation="tree",
                full_state=True,
                include_bounds=True,
            )
        ).content,
    )
    assert (first_state["status"], read_req.await_count) == ("ok", 2)
    assert "full_state" in first_state["notice"]
    assert "include_bounds" in first_state["notice"]
    assert read_req.await_args_list[1].args[1].parameters == {"app": "com.example.Editor", "observation": "tree"}

    # Warm cache strips full_state/include_bounds pre-send with a single request.
    cached_state = json.loads(
        (
            await tool.desktop_read(
                "get_app_state",
                app="com.example.Editor",
                observation="tree",
                full_state=True,
            )
        ).content,
    )
    assert (cached_state["status"], read_req.await_count) == ("ok", 3)
    assert "full_state" not in read_req.await_args_list[2].args[1].parameters

    # Status refresh after helper upgrade re-enables full_state and include_bounds.
    assert json.loads((await tool.desktop_read("status")).content)["status"] == "ok"
    upgraded_state = json.loads(
        (
            await tool.desktop_read(
                "get_app_state",
                app="com.example.Editor",
                observation="tree",
                full_state=True,
                include_bounds=True,
            )
        ).content,
    )
    assert (upgraded_state["status"], "notice" not in upgraded_state, read_req.await_count) == ("ok", True, 5)
    assert read_req.await_args_list[4].args[1].parameters == {
        "app": "com.example.Editor",
        "full_state": True,
        "include_bounds": True,
        "observation": "tree",
    }

    # 2. Semantic features NEVER silently strip or retry: fail closed on 1 request with clear older-helper errors.
    for call_factory, response_error, expected_tokens in (
        (
            lambda t: t.desktop_read("get_app_state", app="com.example.Editor", observation="tree", query="Save"),
            "Unexpected desktop parameters: query.",
            ("older version", "query", "No action was executed"),
        ),
        (
            lambda t: t.desktop_read(
                "get_app_state",
                app="com.example.Editor",
                observation="tree",
                full_state=True,
                interactive_only=True,
            ),
            "Unexpected desktop parameters: full_state, interactive_only.",
            ("older version", "interactive_only", "No action was executed"),
        ),
        (
            lambda t: t.desktop_control(
                "keypress",
                app="com.example.Editor",
                state_id="s1",
                element_ref="ref-field",
                keys=["return"],
            ),
            "Unexpected desktop parameters: element_ref.",
            ("older version", "element_ref", "No action was executed"),
        ),
        (
            lambda t: t.desktop_control(
                "batch",
                app="com.example.Editor",
                state_id="s1",
                steps=[{"action": "click_element", "element_ref": "r0"}],
            ),
            "Unsupported desktop action: batch.",
            ("older version", "action='batch'", "separate desktop_control actions"),
        ),
        (
            lambda t: t.desktop_read("wait_for", app="com.example.Editor", text="Ready", observation="tree"),
            "Unsupported desktop action: wait_for.",
            ("older version", "action='wait_for'", "get_app_state"),
        ),
    ):
        req = _route_desktop_requests(monkeypatch, DesktopResponse("fc1", "s", False, error=response_error))
        payload = json.loads((await call_factory(_configured_tool(monkeypatch))).content)
        assert (payload["status"], req.await_count) == ("error", 1)
        for token in expected_tokens:
            assert token in payload["message"]

    # 3. Partial batch completion preserves downgrade notice alongside screenshot/state.
    partial_batch = {
        "action": "batch",
        "action_completed": False,
        "action_outcome": "partial",
        "completed_steps": 1,
        "total_steps": 2,
        "failed_step": {"index": 1, "action": "click", "error": "Accessibility state changed."},
        "warning": "Desktop batch completed 1 of 2 steps before step 1 (click) failed.",
        "observation": {"mode": "both"},
        "state": {"state_id": "fresh-2", "elements": [], "truncated": False, "stability": "stable"},
    }
    batch_req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "st-clamp-batch",
            "s",
            True,
            result={
                "bridge": {
                    "version": "2026.11.790",
                    "observation_modes": ["tree", "screenshot", "both", "none"],
                    "max_settle_ms": 1000,
                },
            },
        ),
        DesktopResponse("b1", "s", True, result=partial_batch, screenshot=MEDIA),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))
    batch_tool = _configured_tool(monkeypatch)
    assert json.loads((await batch_tool.desktop_read("status")).content)["status"] == "ok"
    partial_res = await batch_tool.desktop_control(
        "batch",
        app="com.example.Editor",
        state_id="s1",
        steps=[{"action": "click_element", "element_index": 0}, {"action": "click", "x": 10, "y": 10}],
        settle_ms=1500,
    )
    partial_payload = json.loads(partial_res.content)
    assert (partial_payload["status"], len(partial_res.images), batch_req.await_count) == ("partial", 1, 2)
    assert batch_req.await_args_list[1].args[1].parameters["settle_ms"] == 1000
    assert "1500->1000" in partial_payload["notice"]


@pytest.mark.asyncio
async def test_desktop_control_surfaces_user_escape_interruption_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the local bridge reports physical Esc takeover, desktop_control propagates interrupted_by_user and requires_requery."""
    _route_desktop_requests(
        monkeypatch,
        DesktopResponse(
            "esc-1",
            "s",
            False,
            result={
                "interrupted_by_user": True,
                "requires_requery": True,
                "action_outcome": "partial",
                "completed_steps": 1,
                "total_steps": 2,
            },
            error="Control interrupted by user pressing Esc — re-observe before asking to resume",
        ),
    )
    desktop_tool = _configured_tool(monkeypatch)
    result = await desktop_tool.desktop_control(
        "click_element",
        app="com.example.Editor",
        state_id="state-1",
        element_index=0,
    )
    payload = json.loads(result.content)
    assert payload["status"] == "error"
    assert payload["interrupted_by_user"] is True
    assert payload["requires_requery"] is True
    assert payload["action_outcome"] == "partial"
    assert "pressing Esc" in payload["message"]


@pytest.mark.asyncio
async def test_desktop_control_accepts_all_published_schema_defaults_on_non_scroll_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Schema-driven callers sending all advertised desktop_control defaults succeed on non-scroll actions."""
    properties = toolkit_offers(DesktopTools(), "desktop_control").parameters["properties"]
    schema_defaults = {name: prop["default"] for name, prop in properties.items() if "default" in prop}
    assert schema_defaults["pages"] == 1
    assert {"button", "click_count", "duration_ms", "format", "pages"} <= set(schema_defaults)

    req = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", True, result={"state": {"state_id": "state-2"}}, screenshot=MEDIA),
        DesktopResponse("r2", "s", True, result={"state": {"state_id": "state-3"}}, screenshot=MEDIA),
        DesktopResponse("r3", "s", True, result={"state": {"state_id": "state-4"}}, screenshot=MEDIA),
    )
    monkeypatch.setattr("mindroom.custom_tools.desktop.download_encrypted_screenshot", AsyncMock(return_value=b"jpeg"))
    desktop_tool = _configured_tool(monkeypatch)

    click_payload = json.loads(
        (
            await desktop_tool.desktop_control(
                "click",
                app="com.example.Editor",
                state_id="state-1",
                x=10,
                y=20,
                **schema_defaults,
            )
        ).content,
    )
    assert click_payload["status"] == "ok"
    assert req.await_args_list[0].args[1].parameters == {
        "app": "com.example.Editor",
        "state_id": "state-1",
        "x": 10,
        "y": 20,
        "button": "left",
    }

    click_element_payload = json.loads(
        (
            await desktop_tool.desktop_control(
                "click_element",
                app="com.example.Editor",
                state_id="state-2",
                element_index=0,
                **schema_defaults,
            )
        ).content,
    )
    assert click_element_payload["status"] == "ok"
    assert req.await_args_list[1].args[1].parameters == {
        "app": "com.example.Editor",
        "state_id": "state-2",
        "element_index": 0,
    }

    scroll_element_payload = json.loads(
        (
            await desktop_tool.desktop_control(
                "scroll_element",
                app="com.example.Editor",
                state_id="state-3",
                element_index=0,
                direction="down",
                **schema_defaults,
            )
        ).content,
    )
    assert scroll_element_payload["status"] == "ok"
    assert req.await_args_list[2].args[1].parameters == {
        "app": "com.example.Editor",
        "state_id": "state-3",
        "element_index": 0,
        "direction": "down",
        "pages": 1,
    }

    for kwargs, expected_error in (
        ({"action": "click", "x": 10, "y": 20, "pages": 2}, "Unexpected desktop parameters: pages."),
        ({"action": "click", "x": 10, "y": 20, "pages": True}, "Unexpected desktop parameters: pages."),
        (
            {"action": "batch", "steps": [{"action": "click", "x": 10, "y": 20, "pages": 1}]},
            "Unexpected parameters in batch step 0 (click): pages.",
        ),
        (
            {"action": "scroll", "element_ref": "ref-0", "pages": 1},
            "Desktop action scroll pages requires direction.",
        ),
    ):
        payload = json.loads(
            (
                await desktop_tool.desktop_control(
                    app="com.example.Editor",
                    state_id="state-1",
                    **kwargs,
                )
            ).content,
        )
        assert payload["status"] == "error"
        assert expected_error in payload["message"]
    assert req.await_count == 3


@pytest.mark.asyncio
async def test_display_id_targets_screen_reads_only_and_is_never_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit display selection cannot silently become a different target on an old helper."""
    assert "display_id" not in toolkit_offers(DesktopTools(), "desktop_control").parameters["properties"]
    assert toolkit_offers(DesktopTools(), "desktop_read").parameters["properties"]["display_id"]["maxLength"] == 64
    request = _route_desktop_requests(
        monkeypatch,
        DesktopResponse("r1", "s", False, error="Unexpected desktop parameters: display_id."),
        DesktopResponse("r2", "s", False, error="Unexpected desktop parameters: display_id."),
    )
    tool = _configured_tool(monkeypatch)
    for call in (
        tool.desktop_read("status", display_id="1"),
        tool.desktop_read("wait_for", app="primary-screen", text="a", display_id="1"),
        tool.desktop_read("get_app_state", app="com.example.Editor", display_id="1"),
        tool.desktop_read("get_app_state", app="primary-screen", display_id="1", window_id=9),
        *(tool.desktop_read("screenshot", app="primary-screen", display_id=key) for key in ("", "a b", "é", "x" * 65)),
    ):
        assert json.loads((await call).content)["status"] == "error"
    request.assert_not_awaited()
    for action in ("get_app_state", "screenshot"):
        result = await tool.desktop_read(action, app="primary-screen", display_id="display:2")
        assert "older version" in json.loads(result.content)["message"]
        assert request.await_args.args[1].parameters["display_id"] == "display:2"
    assert request.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["user_takeover", "input_monitor_unavailable", None])
async def test_desktop_control_preserves_takeover_progress(monkeypatch: pytest.MonkeyPatch, code: str | None) -> None:
    """Neither interruption nor policy refusal may lose the step boundary through the tool."""
    fields: dict[str, object] = {
        "action_outcome": "partial" if code == "user_takeover" else "not_sent",
        "completed_steps": 1,
        "total_steps": 2,
        "failed_step": {"index": 1, "action": "click"},
    }
    if code:
        fields.update(error_code=code, retryable=False, requires_requery=True)
    _route_desktop_requests(monkeypatch, DesktopResponse("r", "s", False, result=fields, error="Re-observe."))
    result = await _configured_tool(monkeypatch).desktop_control(
        "batch",
        app="primary-screen",
        state_id="state-1",
        steps=[{"action": "click", "x": 1, "y": 2}] * 2,
    )
    payload = json.loads(result.content)
    assert payload["status"] == "error"
    assert {key: payload[key] for key in fields} == fields

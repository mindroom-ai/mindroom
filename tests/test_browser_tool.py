"""Tests for BrowserTools."""

from __future__ import annotations

import asyncio
import base64
import errno
import gc
import ipaddress
import json
import os
import shutil
import socket
import stat
import threading
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock
from urllib.parse import urlsplit

import pytest
import pytest_asyncio
from aiohttp import web
from playwright.async_api import Error as PlaywrightError
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom.browser import destination_proxy as browser_proxy
from mindroom.browser import fetch_guard as browser_fetch_guard
from mindroom.browser import page_controller as pc
from mindroom.browser import page_snapshot
from mindroom.browser.destination_proxy import BrowserEgress, _UpstreamProxy
from mindroom.browser.page_controller import goto_page as _goto
from mindroom.browser.page_snapshot import DEFAULT_AI_SNAPSHOT_MAX_CHARS as _DEFAULT_AI_SNAPSHOT_MAX_CHARS
from mindroom.browser.page_snapshot import BrowserTabState as _BrowserTabState
from mindroom.browser.page_snapshot import clean_str as _clean_str
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import RuntimePaths, resolve_primary_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager, scoped_credentials_path
from mindroom.custom_tools.browser import (
    _PROFILE_SESSIONS,
    BrowserTools,
    _BrowserProfileState,
    _desktop_browser_failure,
    _persistent_launch_kwargs,
    _profile_dir,
    _validate_desktop_browser_url,
)
from mindroom.desktop import DESKTOP_REQUESTER_REPAIR_GUIDANCE
from mindroom.desktop.client import desktop_response_router
from mindroom.desktop.protocol import (
    DesktopCommand,
    DesktopResponse,
    EncryptedDesktopMedia,
)
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.message_target import MessageTarget
from mindroom.outbound_http.server_fetch import ServerFetchUrlError, validated_connect_addresses
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.scheduling.scheduled_tool_calls import _invalid_arguments
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.declarations import ToolManagedInitArg
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.settings import ToolConfigOverrideError
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.tool_schema import closed_parameters
from mindroom.tool_system.toolkit_builder import build_agent_toolkit
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity
from mindroom.worker_computer.protocol import BrowserSession
from mindroom.worker_computer.runtime import WorkerComputerRuntime
from mindroom.worker_computer.worker_browser import WorkerBrowserRuntime
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import (
    make_test_tool_runtime_context,
)
from tests.browser_egress_helpers import (
    EGRESS_PROXY_CONNECT_PORTS,
    SQUID_DEFAULT_CONNECT_PORTS,
    SquidLikeUpstream,
    socks5_connect,
)
from tests.browser_lifecycle_helpers import UNCOMPARED_LAUNCH_SETTINGS, LifecycleBrowser, LifecyclePage
from tests.desktop_roster_helpers import seed_desktop_document
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup, test_runtime_paths
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.playwright_browser import (  # noqa: F401 - pytest fixtures
    playwright_driver_only,
    reuse_chromium_profiles,
    shared_chromium_fixture,
)
from tests.test_desktop_client import FakeClient
from tests.test_worker_computer_runtime import FakeDisplay

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from playwright.async_api import Download as PlaywrightDownload
    from playwright.async_api import Page

    from mindroom.browser.destination_proxy import BrowserDestinationProxy
    from tests.support.playwright_browser import SharedChromium

pytestmark = pytest.mark.usefixtures("playwright_driver_only")

TEST_RUNTIME_PATHS = resolve_primary_runtime_paths(config_path=Path("config.yaml"))
# A load the relay or egress proxy refuses keeps Chromium's error and says the destination may not be allowed.
_PROXY_FAILURE_HINTED = r"ERR_SOCKS_CONNECTION_FAILED[\s\S]*outbound access to its host or port may not be allowed"
DESKTOP_MEDIA = EncryptedDesktopMedia(
    url="mxc://example.org/browser",
    key="key",
    iv="iv",
    sha256="hash",
    mime_type="image/png",
    size=8,
)
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
)


def _is_public_address(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _offline_test_browsers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail TCP dials to public addresses as an offline host would, so no test browser reaches the internet.

    Chromium keeps making its own requests (account sign-in, device check-in, component updates) despite
    Playwright's ``--disable-background-networking``, and the destination relay dials them for a browser without an
    egress proxy. The pages these tests load come from local servers or through a local stand-in egress proxy.
    """
    connect = socket.socket.connect

    def offline_connect(sock: socket.socket, address: tuple[Any, ...]) -> None:
        inet = sock.type == socket.SOCK_STREAM and sock.family in {socket.AF_INET, socket.AF_INET6}
        if inet and _is_public_address(address[0]):
            raise OSError(errno.ENETUNREACH, f"network disabled in tests: {address[0]}")
        connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", offline_connect)


@pytest.fixture(autouse=True)
def _fresh_primary_browser_sessions() -> Iterator[None]:
    """Keep each test's primary browser sessions, and the event loop they belong to, out of every other test."""
    _PROFILE_SESSIONS.clear()
    yield
    _PROFILE_SESSIONS.clear()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("hello", "hello"),
        ("  hello  ", "hello"),
        ("", None),
        ("   ", None),
        (123, None),
        (None, None),
    ],
)
def test_clean_str_normalizes_values(value: object, expected: str | None) -> None:
    """_clean_str strips strings and rejects non-strings."""
    assert _clean_str(value) == expected


def test_profile_dir_distinct_names_yield_distinct_paths(tmp_path: Path) -> None:
    """Different profile names should map to different directories under browser-profiles."""
    profiles_root = tmp_path / "state" / "browser-profiles"

    mindroom_dir = _profile_dir(profiles_root, "mindroom")
    chrome_dir = _profile_dir(profiles_root, "chrome")

    assert mindroom_dir != chrome_dir
    assert mindroom_dir.parent == profiles_root.resolve()
    assert chrome_dir.parent == profiles_root.resolve()


@pytest.mark.parametrize("profile_name", ["..", ".", " .. ", "...", ".config", "../..", "/.."])
def test_profile_dir_rejects_names_that_leave_profiles_root(tmp_path: Path, profile_name: str) -> None:
    """Model-chosen profile names never select the profile root, its parent, or hidden entries."""
    profiles_root = tmp_path / "state" / "browser-profiles"

    with pytest.raises(ValueError, match="Browser profile names must not start with a dot"):
        _profile_dir(profiles_root, profile_name)

    assert not (tmp_path / "state").exists()


def test_profile_dir_clamps_existing_dir_to_0700(tmp_path: Path) -> None:
    """profile_dir() must clamp permissions even when the dir already exists with looser mode."""
    target = tmp_path / "browser-profiles" / "mindroom"
    target.mkdir(parents=True)
    target.chmod(0o755)

    result = _profile_dir(tmp_path / "browser-profiles", "mindroom")

    assert result == target.resolve()
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_persistent_launch_kwargs_runtime_env_wins_over_shell(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit runtime env should beat ambient shell env for browser executable resolution."""
    monkeypatch.setenv("BROWSER_EXECUTABLE_PATH", "/wrong")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": "/right"},
    )

    launch_kwargs = _persistent_launch_kwargs(runtime_paths, tmp_path / "profile", headless=True)

    assert launch_kwargs["executable_path"] == "/right"
    assert "chromium_sandbox" not in launch_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["sandbox", "node", "unknown", "Desktop", " host "])
async def test_browser_target_takes_only_host_or_desktop(target: str) -> None:
    """Call validation refuses any target besides host and desktop, spelled exactly."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValidationError, match="target"):
        await toolkit_offers(tool, "browser_read").entrypoint(action="status", target=target)


def test_resolve_selector_prefers_ref_mapping() -> None:
    """Refs resolve to selectors and missing refs pass through."""
    tab = _BrowserTabState(target_id="t1", page=SimpleNamespace(), refs={"e1": "#submit"})

    assert BrowserTools._resolve_selector(tab, None) is None
    assert BrowserTools._resolve_selector(tab, "e1") == "#submit"
    assert BrowserTools._resolve_selector(tab, "#explicit") == "#explicit"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({}, {"depth": 12, "interactiveOnly": True, "limit": 200, "selector": None}),
        ({"limit": 0, "depth": 0}, {"depth": 12, "interactiveOnly": True, "limit": 200, "selector": None}),
        (
            {"limit": 5, "depth": 3, "interactive": False},
            {"depth": 3, "interactiveOnly": False, "limit": 5, "selector": None},
        ),
    ],
)
async def test_host_snapshot_defaults_unset_or_non_positive_limits(
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
    expected: dict[str, object],
) -> None:
    """Snapshot limits the call leaves out, or sets to zero, take the host defaults."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    page = SimpleNamespace(evaluate=AsyncMock(return_value=[]), title=AsyncMock(return_value="Page"), url="about:blank")
    tab = _BrowserTabState(target_id="tab-1", page=page)
    monkeypatch.setattr(tool, "_running_profile", AsyncMock(return_value=SimpleNamespace(active_target_id=None)))
    monkeypatch.setattr(tool, "_resolve_read_tab", MagicMock(return_value=("tab-1", tab)))

    await tool.browser_read(action="snapshot", **arguments)

    assert page.evaluate.await_args.args[1] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("snapshot_format", "body"),
    [
        (
            "aria",
            {
                "elements": [
                    {"name": "Go", "ref": "e1", "role": "button", "selector": "#go", "tag": "button", "type": ""},
                ],
            },
        ),
        ("ai", {"snapshot": "URL: https://example.com/\nTitle: Page\nElements:\n[e1] button: Go"}),
    ],
)
async def test_host_snapshot_payload_by_format(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_format: str,
    body: dict[str, object],
) -> None:
    """Both snapshot formats share one result envelope; aria lists elements, ai renders text."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    row = {"selector": "#go", "role": "button", "name": "Go", "tag": "button", "type": ""}
    page = SimpleNamespace(
        evaluate=AsyncMock(return_value=[row]),
        title=AsyncMock(return_value="Page"),
        url="https://example.com/",
    )
    tab = _BrowserTabState(target_id="tab-1", page=page)
    monkeypatch.setattr(tool, "_running_profile", AsyncMock(return_value=SimpleNamespace(active_target_id=None)))
    monkeypatch.setattr(tool, "_resolve_read_tab", MagicMock(return_value=("tab-1", tab)))

    payload = json.loads(await tool.browser_read(action="snapshot", snapshotFormat=snapshot_format, mode="efficient"))

    assert payload == {
        "action": "snapshot",
        "count": 1,
        "diff": False,
        "format": snapshot_format,
        "interactive": True,
        "mode": "efficient",
        "profile": "mindroom",
        "refCount": 1,
        "refs": "role",
        "revision": 1,
        "status": "ok",
        "targetId": "tab-1",
        "title": "Page",
        "url": "https://example.com/",
        "warning": (
            "Accessibility snapshot unavailable (error). Frames, shadow DOM, and expanded/collapsed states "
            "may be missing. A re-read may return the full tree."
        ),
        **body,
    }


@pytest.mark.asyncio
async def test_host_act_requires_request() -> None:
    """An act call without its request is refused before it starts a browser."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValueError, match="request required for action=act"):
        await tool.browser_control(action="act")

    assert tool._session.profiles == {}


def test_resolve_max_chars_behavior() -> None:
    """Snapshot max char resolution handles explicit, efficient, and defaults."""
    assert page_snapshot._resolve_snapshot_max_chars(max_chars=128, mode=None) == 128
    assert page_snapshot._resolve_snapshot_max_chars(max_chars=0, mode=None) is None
    assert page_snapshot._resolve_snapshot_max_chars(max_chars=None, mode="efficient") is None
    assert page_snapshot._resolve_snapshot_max_chars(max_chars=None, mode=None) == _DEFAULT_AI_SNAPSHOT_MAX_CHARS


def test_resolve_output_dir_defaults_to_runtime_storage_root(tmp_path: Path) -> None:
    """Browser artifacts should default under the committed runtime storage root."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)

    output_dir = tool._resolve_output_dir()

    assert output_dir == (runtime_paths.storage_root / "browser").resolve()
    assert output_dir.is_dir()


@pytest.mark.parametrize("root_kind", ["absolute", "relative", "alias"])
def test_resolve_output_dir_prefers_tool_runtime_context_storage_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    root_kind: str,
) -> None:
    """Live tool context should override the runtime-root default for browser artifacts."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    context_storage_path = tmp_path / "context-storage"
    context_storage_path.mkdir()
    if root_kind == "relative":
        monkeypatch.chdir(tmp_path)
        context_storage_path = Path("context-storage")
    elif root_kind == "alias":
        alias = tmp_path / "storage-alias"
        alias.symlink_to(context_storage_path, target_is_directory=True)
        context_storage_path = alias
    context = make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id="!room:example.org",
            thread_id=None,
            reply_to_event_id=None,
        ),
        requester_id="@alice:example.org",
        client=MagicMock(),
        config=MagicMock(),
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        storage_path=context_storage_path,
    )

    with tool_runtime_context(context):
        output_dir = tool._resolve_output_dir()
        artifact = output_dir / "capture.png"
        tool._publish_browser_artifact(artifact, b"capture")

    assert output_dir == (context_storage_path / "browser").resolve()
    assert output_dir.is_dir()
    assert artifact.read_bytes() == b"capture"


def _storage_context(runtime_paths: RuntimePaths, storage_path: Path) -> ToolRuntimeContext:
    """A room-timeline tool context for Alice whose agent state lives at storage_path."""
    return make_test_tool_runtime_context(
        agent_name="general",
        target=MessageTarget.resolve(
            room_id="!room:example.org",
            thread_id=None,
            reply_to_event_id=None,
        ),
        requester_id="@alice:example.org",
        client=MagicMock(),
        config=MagicMock(),
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        storage_path=storage_path,
    )


def test_resolve_output_dir_does_not_reuse_previous_context_storage_path(tmp_path: Path) -> None:
    """Reusable browser tools should write artifacts under the active context."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)

    first_storage_path = tmp_path / "first-context"
    second_storage_path = tmp_path / "second-context"

    with tool_runtime_context(_storage_context(runtime_paths, first_storage_path)):
        assert tool._resolve_output_dir() == (first_storage_path / "browser").resolve()

    with tool_runtime_context(_storage_context(runtime_paths, second_storage_path)):
        assert tool._resolve_output_dir() == (second_storage_path / "browser").resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["nope", "click", "STATUS", " status ", "open", "act"])
async def test_browser_read_refuses_actions_outside_its_vocabulary(action: str) -> None:
    """browser_read validation refuses unknown, control, and case/space variants, naming valid read actions."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValidationError, match="'status', 'profiles'"):
        await toolkit_offers(tool, "browser_read").entrypoint(action=action)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["nope", "click", "OPEN", " open ", "status", "tabs", "actions"])
async def test_browser_control_refuses_actions_outside_its_vocabulary(action: str) -> None:
    """browser_control validation refuses unknown, read, and case/space variants, naming valid control actions."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValidationError, match="'start', 'stop'"):
        await toolkit_offers(tool, "browser_control").entrypoint(action=action)


@pytest.mark.asyncio
async def test_browser_discovery_distinguishes_host_and_desktop_semantics() -> None:
    """Discovery must not direct desktop agents toward rejected host-only arguments."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    payload = json.loads(await tool.browser_read(action="help", target="desktop"))
    descriptions = {entry["action"]: entry["description"] for entry in payload["actionTable"]}

    assert "scroll" in payload["actKinds"]
    assert "focus=true" in descriptions["open"]
    assert "observation='none'" in descriptions["open"]
    assert "diff=true" in descriptions["snapshot"]
    assert "scroll" in descriptions["act"]
    assert "evaluate defaults to 'none'" in descriptions["act"]
    assert "desktop removes its transient scratch file" in descriptions["screenshot"]


def test_browser_function_schema_documents_actions_and_act_request() -> None:
    """Offered schemas trim dead fields, hide desktop fields when host-only, and document read/control clearly."""
    read_always_hidden = {"node", "frame", "labels", "refs", "mode"}
    read_desktop_only = {"target", "returnAttachment", "element"}
    control_always_hidden = {"node", "inputRef", "element"}
    control_desktop_only = {"target", "focus"}

    host_tool = BrowserTools(TEST_RUNTIME_PATHS)
    host_read = toolkit_offers(host_tool, "browser_read")
    host_control = toolkit_offers(host_tool, "browser_control")
    host_read_props = host_read.parameters["properties"]
    host_control_props = host_control.parameters["properties"]

    assert read_always_hidden.isdisjoint(host_read_props)
    assert read_desktop_only.isdisjoint(host_read_props)
    assert control_always_hidden.isdisjoint(host_control_props)
    assert control_desktop_only.isdisjoint(host_control_props)

    assert "help" in host_read_props["action"]["enum"]
    assert "actions" in host_read_props["action"]["enum"]
    assert "act" not in host_read_props["action"]["enum"]
    assert "screenshot" in (host_read.description or "").lower()
    assert '{"action":"snapshot"}' in (host_read.description or "")
    assert host_read_props["ref"]["description"] == "Element ref or CSS selector (for element screenshot)."
    assert host_read_props["targetId"]["description"] == "Tab ID (defaults to active tab; omit for all-tab console)."
    assert host_read_props["maxChars"]["description"] == "Snapshot text char limit (0 = no limit)."
    for field_name in (
        "compact",
        "interactive",
        "limit",
        "maxChars",
        "profile",
        "saveOnly",
        "snapshotFormat",
        "targetId",
    ):
        assert "Host-target" not in host_read_props[field_name]["description"]
        assert "desktop" not in host_read_props[field_name]["description"].lower()

    assert "act" in host_control_props["action"]["enum"]
    assert "help" not in host_control_props["action"]["enum"]
    assert '{"action":"open","paths":["page.html"]}' in (host_control.description or "")
    assert '"target":"host"' not in (host_control.description or "")
    assert "action='act' with request.kind" in host_control_props["action"]["description"]
    assert host_control_props["targetId"]["description"] == "Tab ID (required for focus; defaults to active tab)."
    assert host_control_props["ref"]["description"] == "Element ref or CSS selector (required for upload)."
    assert "upload (requires ref):" in host_control_props["paths"]["description"]
    assert "relative links don't resolve" in host_control_props["paths"]["description"]
    assert set(host_control_props["request"]) == {"type", "description"}
    request_description = host_control_props["request"]["description"]
    assert "click" in request_description
    assert "evaluate" in request_description
    assert "no bare return" in request_description
    assert "browser_read(action='snapshot')" in request_description
    assert "batch" in request_description
    assert "observation" in host_control_props
    assert host_control_props["observation"]["enum"] == ["none", "snapshot"]
    assert "4 tiers" in (host_control.description or "")
    assert "BEFORE typing" in (host_control.description or "")
    assert "CAPTCHAs" in (host_control.description or "")
    assert "never grants consent" in (host_read.description or "")
    for field_name in ("profile", "targetId", "timeoutMs", "observation"):
        assert "Host-target" not in host_control_props[field_name]["description"]
        assert "desktop" not in host_control_props[field_name]["description"].lower()


def test_browser_desktop_schema_documents_desktop_fields_and_host_examples() -> None:
    """Desktop-capable schemas keep target/attachment fields and qualify host-only examples."""
    read_always_hidden = {"node", "frame", "labels", "refs", "mode"}
    read_desktop_only = {"target", "returnAttachment", "element"}
    control_always_hidden = {"node", "inputRef", "element"}
    control_desktop_only = {"target", "focus"}

    host_control_props = toolkit_offers(BrowserTools(TEST_RUNTIME_PATHS), "browser_control").parameters["properties"]
    desktop_tool = BrowserTools(
        TEST_RUNTIME_PATHS,
        device_user_id="@alice:example.org",
        device_id="DEVICE",
        device_ed25519="ed25519-key",
    )
    desktop_read = toolkit_offers(desktop_tool, "browser_read")
    desktop_control = toolkit_offers(desktop_tool, "browser_control")
    desktop_read_props = desktop_read.parameters["properties"]
    desktop_control_props = desktop_control.parameters["properties"]

    assert read_always_hidden.isdisjoint(desktop_read_props)
    assert read_desktop_only <= set(desktop_read_props)
    assert control_always_hidden.isdisjoint(desktop_control_props)
    assert control_desktop_only <= set(desktop_control_props)
    assert desktop_read_props["target"]["enum"] == ["host", "desktop"]
    assert desktop_control_props["target"]["enum"] == ["host", "desktop"]
    assert "omit for all-tab console" in desktop_read_props["targetId"]["description"]
    assert "default False" in desktop_read_props["diff"]["description"]
    assert (
        desktop_read_props["maxChars"]["description"]
        == "Snapshot text char limit (0: unlimited on host; desktop keeps its cap)."
    )
    assert "turn-scoped" in desktop_read_props["returnAttachment"]["description"]
    assert "required for focus" in desktop_control_props["targetId"]["description"]
    assert "background" in desktop_control_props["focus"]["description"]
    assert "open/navigate/act" in desktop_control_props["observation"]["description"]
    assert "scroll" in desktop_control_props["request"]["description"]
    assert '{"action":"open","target":"host","paths":["page.html"]}' in (desktop_control.description or "")
    assert '{"action":"act","target":"host","request":{"kind":"click","ref":"e1"}}' in (
        desktop_control.description or ""
    )
    assert "relative links don't resolve" in desktop_control_props["paths"]["description"]
    assert "extension, profile, and cdp" in desktop_control_props["target"]["description"]
    assert "stable targeting" in desktop_control_props["target"]["description"]
    assert desktop_control_props["request"]["description"] == host_control_props["request"]["description"]
    for field_name in ("compact", "interactive", "limit", "snapshotFormat", "targetId"):
        assert "desktop requires stable targeting" not in desktop_read_props[field_name]["description"]


def test_browser_offered_schema_follows_desktop_pairing_and_worker_binding(tmp_path: Path) -> None:
    """Desktop target fields appear only when paired, statically configured, or scope is unknown; never on workers."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    credentials_manager = get_runtime_credentials_manager(paths)
    worker_target = ResolvedWorkerTarget(
        worker_scope=None,
        routing_agent_name="code",
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="code",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id="session",
        ),
        tenant_id=None,
        account_id=None,
        worker_key=None,
    )

    # Unknown scope (e.g. offline catalog/golden capture) keeps desktop fields discoverable.
    unscoped = BrowserTools(paths, credentials_manager=credentials_manager)
    assert "target" in toolkit_offers(unscoped, "browser_read").parameters["properties"]
    assert "target" in toolkit_offers(unscoped, "browser_control").parameters["properties"]

    # Scoped requester without paired Desktop gets the leaner host-only schemas.
    scoped = BrowserTools(paths, credentials_manager=credentials_manager, worker_target=worker_target)
    assert {"target", "computer"}.isdisjoint(toolkit_offers(scoped, "browser_read").parameters["properties"])
    assert {"target", "computer"}.isdisjoint(toolkit_offers(scoped, "browser_control").parameters["properties"])

    # Pairing Desktop for that requester exposes desktop target fields immediately.
    seed_desktop_document(
        credentials_manager,
        {
            "device_user_id": "@desktop:example.org",
            "device_id": "DEV1",
            "device_ed25519": "ed25519-key",
        },
        requester_id="@alice:example.org",
        agent_name="code",
    )
    assert {"target", "computer"} <= toolkit_offers(scoped, "browser_read").parameters["properties"].keys()
    assert {"target", "computer"} <= toolkit_offers(scoped, "browser_control").parameters["properties"].keys()

    # Worker-bound browser instances never offer desktop routing, even with static desktop config or default_target.
    worker_cases = [
        BrowserTools(paths, credentials_manager=credentials_manager, worker_target=worker_target),
        BrowserTools(
            paths,
            device_user_id="@desktop:example.org",
            device_id="DEV1",
            device_ed25519="ed25519-key",
        ),
        BrowserTools(paths, default_target="desktop", credentials_manager=credentials_manager),
    ]
    for index, worker_browser in enumerate(worker_cases):
        worker_browser.bind_worker_headless(tmp_path / f"workspace-{index}", {})
        assert "target" not in toolkit_offers(worker_browser, "browser_read").parameters["properties"]
        assert "target" not in toolkit_offers(worker_browser, "browser_control").parameters["properties"]


@pytest.mark.asyncio
async def test_browser_open_upload_and_evaluate_actionable_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Common weak-model mistakes produce actionable ValueErrors instead of opaque failures."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "page.html").write_text("<p>hi</p>", encoding="utf-8")
    tool = BrowserTools(TEST_RUNTIME_PATHS, tool_output_workspace_root=workspace)

    with pytest.raises(ValueError, match=r"not both; omit targetUrl \(including about:blank\)"):
        await tool.browser_control(action="open", targetUrl="about:blank", paths=["page.html"])

    page = SimpleNamespace(
        evaluate=AsyncMock(side_effect=PlaywrightError("Page.evaluate: SyntaxError: Illegal return statement")),
        eval_on_selector=AsyncMock(side_effect=PlaywrightError("ElementHandle.eval: Illegal return statement")),
        is_closed=lambda: False,
    )
    tab = _BrowserTabState(target_id="tab-1", page=page, refs={"e1": "#btn"})
    state = SimpleNamespace(tabs={"tab-1": tab}, active_target_id="tab-1")
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=state))

    with pytest.raises(ValueError, match=r"upload requires ref \(snapshot ref or CSS selector\)"):
        await tool.browser_control(action="upload", paths=["page.html"])

    for req in (
        {"kind": "evaluate", "fn": "return document.title"},
        {"kind": "evaluate", "fn": "return 1", "ref": "e1"},
    ):
        with pytest.raises(ValueError, match="not a bare return statement"):
            await tool.browser_control(action="act", request=req)

    page.evaluate.side_effect = PlaywrightError("ReferenceError: missingVar is not defined")
    with pytest.raises(PlaywrightError, match="missingVar"):
        await tool.browser_control(action="act", request={"kind": "evaluate", "fn": "missingVar"})


@pytest.mark.asyncio
async def test_browser_offered_entrypoint_keeps_hidden_legacy_kwargs_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting compat/desktop kwargs from the offered schemas keeps runtime validation and errors intact."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    read_entrypoint = toolkit_offers(tool, "browser_read").entrypoint
    control_entrypoint = toolkit_offers(tool, "browser_control").entrypoint
    snapshot = AsyncMock(return_value={"action": "snapshot", "status": "ok"})
    upload = AsyncMock(return_value={"action": "upload", "status": "ok"})
    monkeypatch.setattr(tool, "_snapshot", snapshot)
    monkeypatch.setattr(tool, "_upload", upload)

    payload = json.loads(
        await read_entrypoint(action="snapshot", mode="efficient", frame="main", labels=True, refs="role"),
    )
    assert payload["status"] == "ok"
    assert snapshot.await_args.kwargs["mode"] == "efficient"

    upload_payload = json.loads(
        await control_entrypoint(action="upload", paths=["a.txt"], inputRef="e1", element="#file"),
    )
    assert upload_payload["status"] == "ok"
    assert upload.await_args.kwargs["input_ref"] == "e1"
    assert upload.await_args.kwargs["element"] == "#file"

    with pytest.raises(ValueError, match="node parameter is not supported"):
        await read_entrypoint(action="status", node="legacy")
    with pytest.raises(ValueError, match="node parameter is not supported"):
        await control_entrypoint(action="start", node="legacy")
    for result in (
        await read_entrypoint(action="tabs", target="desktop"),
        await control_entrypoint(action="open", targetUrl="https://example.org", target="desktop"),
    ):
        assert isinstance(result, ToolOutcome)
        error = json.loads(result.content)
        assert error["code"] == "setup_required"
        assert "/desktop setup" in error["error"]


def test_browser_scheduled_call_validation_accepts_hidden_compat_kwargs(tmp_path: Path) -> None:
    """Scheduled-call validation accepts declared hidden compat kwargs while rejecting invalid/closed/typo args."""
    context = _storage_context(test_runtime_paths(tmp_path), tmp_path)
    tool = BrowserTools(context.runtime_paths)
    host_read = toolkit_offers(tool, "browser_read")
    host_control = toolkit_offers(tool, "browser_control")
    assert {"inputRef", "target"} <= host_control.compat_parameters
    assert {"mode", "target"} <= host_read.compat_parameters

    for fn, valid_args in (
        (host_control, {"action": "upload", "paths": ["report.pdf"], "inputRef": "#file"}),
        (host_control, {"action": "upload", "paths": ["report.pdf"], "inputRef": None}),
        (host_control, {"action": "open", "target": "host", "targetUrl": "https://example.org"}),
        (host_read, {"action": "snapshot", "mode": "efficient", "target": "host", "element": None}),
    ):
        assert _invalid_arguments(fn, valid_args, context) is None

    closed_control = replace(host_control, parameters=closed_parameters(tool.browser_control, host_control.parameters))
    for fn, invalid_args in (
        (host_control, {"action": "open", "target": "bogus", "targetUrl": "https://example.org"}),
        (host_control, {"action": "upload", "paths": ["report.pdf"], "inputRef": 123}),
        (host_control, {"action": "open", "targetUrl": "https://example.org", "bogus": 1}),
        (host_read, {"action": "snapshot", "returnAttachment": None}),
        (closed_control, {"action": "upload", "paths": ["report.pdf"], "inputRef": "#file"}),
    ):
        assert _invalid_arguments(fn, invalid_args, context) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["help", "actions"])
async def test_browser_help_agrees_with_the_function_schema(action: str) -> None:
    """Both discovery actions list the read/control actions and act kinds from the schemas."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    read_props = toolkit_offers(tool, "browser_read").parameters["properties"]
    control_props = toolkit_offers(tool, "browser_control").parameters["properties"]

    payload = json.loads(await tool.browser_read(action=action))

    assert payload["action"] == action
    assert payload["status"] == "ok"
    assert payload["readActions"] == read_props["action"]["enum"]
    assert payload["controlActions"] == control_props["action"]["enum"]
    assert payload["actions"] == sorted([*read_props["action"]["enum"], *control_props["action"]["enum"]])
    assert "click" in payload["actKinds"]
    assert "evaluate" in payload["actKinds"]
    assert sorted(row["action"] for row in payload["actionTable"]) == sorted(payload["actions"])
    assert payload["actRequestDescription"] == control_props["request"]["description"]


def test_browser_metadata_documents_default_output_dir() -> None:
    """Dashboard metadata should mention where screenshots/PDFs land by default."""
    output_dir_field = next(
        field for field in builtin_tool_registry().entries["browser"].config_fields if field.name == "output_dir"
    )

    assert output_dir_field.description is not None
    assert "host target" in output_dir_field.description
    assert "browser/ directory in the agent's state root" in output_dir_field.description
    assert "desktop-browser" in output_dir_field.description


def test_browser_private_network_metadata_defaults_to_false() -> None:
    """Browser local-network opt-in should expose an explicit secure default."""
    fields = {field.name: field for field in builtin_tool_registry().entries["browser"].config_fields or []}

    assert fields["allow_private_networks"].default is False


def test_browser_docs_list_discovery_actions() -> None:
    """Tool docs should expose the callable discovery actions."""
    docs = Path("docs/tools/web-scraping-and-browser.md").read_text(encoding="utf-8")

    assert "`help`" in docs
    assert "`actions`" in docs


@pytest.mark.asyncio
async def test_browser_open_requires_target_url() -> None:
    """Open action requires targetUrl."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValueError, match="targetUrl required for action=open"):
        await tool.browser_control(action="open")


@pytest.mark.asyncio
async def test_browser_open_dispatches_to_open_tab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Open action routes to _open_tab with normalized profile and url."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    open_tab = AsyncMock(
        return_value={
            "action": "open",
            "profile": "mindroom",
            "status": "ok",
            "targetId": "tab-1",
            "title": "Example",
            "url": "https://example.com",
        },
    )
    monkeypatch.setattr(tool, "_open_tab", open_tab)

    raw = await tool.browser_control(action="open", targetUrl="https://example.com")
    payload = json.loads(raw)

    open_tab.assert_awaited_once_with("mindroom", "https://example.com", observation=None)
    assert payload["action"] == "open"
    assert payload["status"] == "ok"
    assert payload["targetId"] == "tab-1"


@pytest.mark.asyncio
async def test_browser_open_rejects_localhost_target_url_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Browser navigation should reject local dev servers before opening a tab by default."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    open_tab = AsyncMock()
    monkeypatch.setattr(tool, "_open_tab", open_tab)

    with pytest.raises(ServerFetchUrlError) as exc_info:
        await tool.browser_control(action="open", targetUrl="http://localhost:5173/")

    assert exc_info.value.reason == "private_hostname"
    open_tab.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"targetUrl": "https://example.com", "paths": ["page.html"]}, "targetUrl or one HTML file in paths"),
        ({"paths": ["a.html", "b.html"]}, "targetUrl or one HTML file in paths"),
        ({"paths": ["page.html"], "target": "desktop"}, "Opening a file requires target=host"),
        ({"paths": ["../secret.html"]}, "must be an existing file inside the agent workspace"),
    ],
)
async def test_browser_open_file_needs_one_workspace_file_on_the_host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    arguments: dict[str, object],
    message: str,
) -> None:
    """A file opens only alone, on the host browser, and only where the agent may read."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "page.html").write_text("<p>hi</p>", encoding="utf-8")
    (tmp_path / "secret.html").write_text("<p>secret</p>", encoding="utf-8")
    tool = BrowserTools(
        TEST_RUNTIME_PATHS,
        tool_output_workspace_root=workspace,
        device_user_id="@alice:example.org",
        device_id="DEVICE",
        device_ed25519="ed25519-key",
    )
    open_tab = AsyncMock()
    monkeypatch.setattr(tool, "_open_tab", open_tab)

    with pytest.raises(ValueError, match=message):
        await tool.browser_control(action="open", **arguments)

    open_tab.assert_not_called()


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.usefixtures("reuse_chromium_profiles")
async def test_browser_opens_a_workspace_html_file_without_reaching_local_files(tmp_path: Path) -> None:
    """An agent previews a page it wrote; the page cannot load or navigate to other local files."""
    executable = _chromium_executable()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    # A real image and page outside the workspace, so a failed load means it was blocked.
    secret_image = tmp_path / "secret.png"
    secret_image.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
        ),
    )
    secret_page = tmp_path / "secret.html"
    secret_page.write_text("<title>Secret</title>", encoding="utf-8")
    (workspace / "page.html").write_text(
        f"""<title>Plans</title><h1 id="state">Waiting</h1>
<img id="local" src="{secret_image.as_uri()}">
<script>document.getElementById('state').textContent = 'Rendered';</script>
<script>drawChart();</script>""",
        encoding="utf-8",
    )
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": executable},
    )
    tool = BrowserTools(paths, tool_output_workspace_root=workspace)

    async def page_state() -> list[object]:
        payload = json.loads(
            await tool.browser_control(
                action="act",
                request={
                    "kind": "evaluate",
                    "fn": "() => [document.title, document.getElementById('state').textContent, "
                    "location.protocol, self.origin, document.getElementById('local').naturalWidth]",
                },
            ),
        )
        return payload["result"]

    try:
        opened = json.loads(await tool.browser_control(action="open", paths=["page.html"]))
        assert (opened["title"], opened["path"]) == ("Plans", "page.html")
        assert await page_state() == ["Plans", "Rendered", "about:", "null", 0]
        # The page's own navigation to a local file is refused, so it stays on the agent's page.
        await tool.browser_control(
            action="act",
            request={"kind": "evaluate", "fn": f"() => {{ location.href = '{secret_page.as_uri()}'; }}"},
        )
        await asyncio.sleep(0.5)
        assert await page_state() == ["Plans", "Rendered", "about:", "null", 0]
        console = json.loads(await tool.browser_read(action="console"))
        assert {"level": "error", "text": "Uncaught ReferenceError: drawChart is not defined"} in console["entries"]
        screenshot = await tool.browser_read(action="screenshot")
        assert isinstance(screenshot, ToolValue)
    finally:
        await tool.aclose()


@pytest.mark.asyncio
async def test_host_call_that_never_settles_stops_at_its_time_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A page script that never settles fails its call at the time limit, and the shared browser keeps working.

    Closing the stopped call's tab afterwards logs no error, since the stop also dropped the call's pending request.
    """
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": _chromium_executable()},
    )
    tool, other_reply = BrowserTools(paths), BrowserTools(paths)
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    async def evaluate(toolkit: BrowserTools, fn: str) -> object:
        return json.loads(await toolkit.browser_control(action="act", request={"kind": "evaluate", "fn": fn}))["result"]

    try:
        await tool.browser_control(action="start")
        with monkeypatch.context() as patch:
            patch.setattr("mindroom.custom_tools.browser.HOST_CALL_TIMEOUT_SECONDS", 0.5)
            with pytest.raises(TimeoutError, match=r"^Browser action=act did not finish within 0\.5 seconds"):
                async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                    await evaluate(tool, "() => new Promise(() => {})")
        assert await evaluate(tool, "() => 1 + 1") == 2
        assert await evaluate(other_reply, "() => 2 + 2") == 4
        await tool.browser_control(action="close")
        await tool.browser_read(action="tabs")
        gc.collect()
        assert unhandled == []
    finally:
        loop.set_exception_handler(None)
        await tool.aclose()


@pytest.mark.asyncio
async def test_a_jobs_host_call_stops_at_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job's call stops at the time limit too, since the reply that started the job may wait for it."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    async def slow_act(**_kwargs: object) -> dict[str, str]:
        await asyncio.sleep(0.2)
        return {"status": "ok"}

    monkeypatch.setattr(tool, "_act", slow_act)
    monkeypatch.setattr("mindroom.custom_tools.browser.HOST_CALL_TIMEOUT_SECONDS", 0.01)

    with job_control_context(JobControl()), pytest.raises(TimeoutError, match=r"^Browser action=act did not finish"):
        await tool.browser_control(action="act", request={"kind": "wait", "timeMs": 200})


@pytest.mark.asyncio
async def test_host_call_timeout_of_its_own_is_not_the_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A timeout the call raises itself reaches the model unchanged, not as the call's time limit."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    monkeypatch.setattr(tool, "_act", AsyncMock(side_effect=TimeoutError("relay timed out")))

    with pytest.raises(TimeoutError, match=r"^relay timed out$"):
        await tool.browser_control(action="act", request={"kind": "click", "ref": "e1"})


@pytest.mark.asyncio
async def test_browser_open_allows_private_target_url_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Browser local-network opt-in should allow local dev server tabs."""
    tool = BrowserTools(TEST_RUNTIME_PATHS, allow_private_networks=True)
    open_tab = AsyncMock(
        return_value={
            "action": "open",
            "profile": "mindroom",
            "status": "ok",
            "targetId": "tab-1",
            "title": "Local",
            "url": "http://localhost:5173/",
        },
    )
    monkeypatch.setattr(tool, "_open_tab", open_tab)

    raw = await tool.browser_control(action="open", targetUrl="http://localhost:5173/")
    payload = json.loads(raw)

    open_tab.assert_awaited_once_with("mindroom", "http://localhost:5173/", observation=None)
    assert payload["status"] == "ok"


@pytest.mark.asyncio
async def test_browser_navigate_allows_private_target_url_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Browser local-network opt-in should allow navigating to a local dev server."""
    tool = BrowserTools(TEST_RUNTIME_PATHS, allow_private_networks=True)
    navigate = AsyncMock(
        return_value={
            "action": "navigate",
            "profile": "mindroom",
            "status": "ok",
            "targetId": "tab-1",
            "title": "Local",
            "url": "http://localhost:5173/",
        },
    )
    monkeypatch.setattr(tool, "_navigate", navigate)

    raw = await tool.browser_control(action="navigate", targetUrl="http://localhost:5173/")
    payload = json.loads(raw)

    navigate.assert_awaited_once_with("mindroom", "http://localhost:5173/", None, observation=None)
    assert payload["status"] == "ok"


@pytest.mark.asyncio
async def test_browser_navigate_rejects_unsupported_target_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Browser navigation should reject local-file and non-HTTP URL schemes."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    navigate = AsyncMock()
    monkeypatch.setattr(tool, "_navigate", navigate)

    with pytest.raises(ServerFetchUrlError) as exc_info:
        await tool.browser_control(action="navigate", targetUrl="file:///etc/passwd")

    assert exc_info.value.reason == "unsupported_scheme"
    navigate.assert_not_called()


@pytest.mark.asyncio
async def test_browser_rejects_unsupported_or_unconfigured_targets() -> None:
    """Desktop browser routing requires a pinned device and still rejects the node parameter."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    unpaired = await tool.browser_read(action="status", target="desktop")
    assert isinstance(unpaired, ToolOutcome)
    assert json.loads(unpaired.content)["code"] == "setup_required"

    with pytest.raises(ValueError, match="node parameter is not supported in MindRoom"):
        await tool.browser_read(action="status", target="host", node="node-1")

    configured_tool = BrowserTools(
        TEST_RUNTIME_PATHS,
        device_user_id="@desktop:example.org",
        device_id="DESKTOP",
        device_ed25519="fingerprint",
    )
    offline = await configured_tool.browser_read(action="status", target="desktop")
    assert isinstance(offline, ToolOutcome)
    assert "requires a live Matrix runtime context" in json.loads(offline.content)["error"]
    assert json.loads(offline.content)["computer"]["device_id"] == "DESKTOP"


def _mock_desktop_browser_request(monkeypatch: pytest.MonkeyPatch, request: AsyncMock) -> None:
    router = desktop_response_router(FakeClient())

    async def request_and_learn(
        target: PinnedMatrixDevice,
        command: DesktopCommand,
        *,
        timeout_seconds: float,
    ) -> DesktopResponse:
        response = await request(target, command, timeout_seconds=timeout_seconds)
        router._learn_capabilities(target, command, response)
        return response

    monkeypatch.setattr(router, "request", request_and_learn)
    monkeypatch.setattr("mindroom.custom_tools.browser.desktop_response_router", lambda _client: router)


def _desktop_browser(
    monkeypatch: pytest.MonkeyPatch,
    request: AsyncMock,
    *,
    context: object | None = None,
) -> BrowserTools:
    """A browser that defaults to the pinned desktop and sends its Matrix round trips to request."""
    runtime_context = context or SimpleNamespace(
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
    )
    monkeypatch.setattr("mindroom.custom_tools.browser.get_tool_runtime_context", lambda: runtime_context)
    _mock_desktop_browser_request(monkeypatch, request)
    return _new_desktop_browser()


def _new_desktop_browser() -> BrowserTools:
    return BrowserTools(
        TEST_RUNTIME_PATHS,
        default_target="desktop",
        device_user_id="@desktop:example.org",
        device_id="DESKTOP",
        device_ed25519="fingerprint",
    )


@pytest.mark.parametrize(
    ("case", "outcome", "progress", "detail"),
    [
        ("single", "unknown", False, "do not repeat the action automatically"),
        ("batch", "unknown", False, "outcome is unknown"),
        ("batch", "partial", True, "may already have taken effect"),
        ("batch", "not_sent", True, "requested input was not sent"),
        ("batch", None, True, "may already have taken effect"),
        ("wire-error", None, False, "Check desktop access and browser status"),
        ("escape", "not_sent", False, "Interrupted by Esc."),
    ],
)
def test_desktop_browser_failure_reports_only_safe_recovery_details(
    case: str,
    outcome: str | None,
    *,
    progress: bool,
    detail: str,
) -> None:
    """Failures never offer replay or expose helper diagnostics."""
    is_batch = case != "single"
    expected: dict[str, object] = {"action_outcome": outcome} if outcome is not None else {}
    if progress:
        completed = int(outcome == "partial")
        expected.update(completedSteps=completed, totalSteps=3, failedStep={"index": completed, "kind": "click"})
    if case == "escape":
        expected.update(interrupted_by_user=True, requires_requery=True)
    result: dict[str, object] = dict.fromkeys(("warning", "error", "steps", "snapshot", "targetId"), "private fixture")
    result.update(expected, status="error" if case == "batch" else "ok", kind="batch" if is_batch else "start")
    if progress:
        result["failedStep"] = {"index": completed, "kind": "click", "error": "private fixture"}
    computer = {"selector": "pair:ref", "device_id": "DESKTOP"}
    failure = _desktop_browser_failure(
        result,
        is_act_batch=is_batch,
        wire_ok=case not in {"wire-error", "escape"},
        computer=computer,
        selector="pair:ref",
    )
    assert failure is not None
    assert failure.is_error
    assert not failure.counts_as_tool_failure
    assert "private fixture" not in failure.content
    payload = json.loads(failure.content)
    warning = payload.pop("warning")
    assert detail in warning
    assert "snapshot" in warning
    assert warning.endswith('Use computer="pair:ref" for follow-up reads.')
    assert payload.pop("computer") == computer
    if is_batch:
        assert "Do not retry the batch" in warning
        assert "snapshot(diff=False) with the original targetId" in warning
        assert "list tabs or stop" in warning
        assert "not failure-time evidence" in warning
    assert payload == expected


@pytest.mark.parametrize(
    ("completed", "index", "kind", "safe"),
    [
        (1, 1, "click", {"index": 1, "kind": "click"}),
        (1, 1, "private fixture", {"index": 1}),
        (True, 1, "click", None),
        (1, 3, "click", None),
    ],
)
def test_desktop_browser_batch_failure_keeps_only_valid_progress(
    completed: int,
    index: int,
    kind: str,
    safe: dict[str, object] | None,
) -> None:
    """Report only valid step progress and known action kinds."""
    failure = _desktop_browser_failure(
        {
            "kind": "batch",
            "action_outcome": "unknown",
            "completedSteps": completed,
            "totalSteps": 3,
            "failedStep": {"index": index, "kind": kind, "error": "private fixture"},
        },
        is_act_batch=True,
        wire_ok=True,
        computer={"selector": "pair:ref"},
        selector="pair:ref",
    )
    assert failure is not None
    payload = json.loads(failure.content)
    assert payload.pop("action_outcome") == "unknown"
    assert payload.pop("warning")
    assert payload.pop("computer") == {"selector": "pair:ref"}
    assert payload == ({} if safe is None else {"completedSteps": 1, "totalSteps": 3, "failedStep": safe})


@pytest.mark.asyncio
@pytest.mark.parametrize("first_probe", ["status", "tabs"])
async def test_desktop_fresh_toolkits_share_caller_scoped_browser_preflight(
    monkeypatch: pytest.MonkeyPatch,
    first_probe: str,
) -> None:
    """Concurrent fresh toolkits share one caller's probe, not another caller's permissions."""
    client = FakeClient()
    context = SimpleNamespace(requester_id="@alice:example.org", agent_name="computer", client=client)
    entered, release = asyncio.Event(), asyncio.Event()
    sent: list[tuple[str, str]] = []

    async def request(_pin: PinnedMatrixDevice, command: DesktopCommand, **_kwargs: object) -> DesktopResponse:
        action = str(command.parameters["browser_action"])
        sent.append((command.requester_id, action))
        if len(sent) == 1 and first_probe == "status":
            entered.set()
            await release.wait()
        return DesktopResponse(command.request_id, command.session_id, True, result={"stable_targeting": True})

    a = _desktop_browser(monkeypatch, AsyncMock(side_effect=request), context=context)
    b = _new_desktop_browser()
    async with asyncio.timeout(3), asyncio.TaskGroup() as group:
        if first_probe == "tabs":
            await a.browser_read(action="tabs")
        group.create_task(a.browser_read(action="snapshot", targetId="a"))
        if first_probe == "status":
            await entered.wait()
        group.create_task(b.browser_read(action="snapshot", targetId="b"))
        await asyncio.sleep(0)  # Let the second caller reach a still-pending status probe.
        release.set()
    assert sent == [(context.requester_id, action) for action in (first_probe, "snapshot", "snapshot")]
    context.requester_id = "@bob:example.org"
    await a.browser_read(action="snapshot", targetId="b")
    assert sent[-2:] == [(context.requester_id, "status"), (context.requester_id, "snapshot")]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["requester is not allowed", "browser temporarily unavailable"])
async def test_desktop_stable_targeting_preflight_retries_after_error(
    monkeypatch: pytest.MonkeyPatch,
    error: str,
) -> None:
    """A failed preflight is not a capability observation for this caller's next attempt."""
    ok = DesktopResponse("ok", "session", True, result={"stable_targeting": True})
    request = AsyncMock(side_effect=[DesktopResponse("failure", "session", False, error=error), ok, ok])
    browser = _desktop_browser(monkeypatch, request)
    with pytest.raises(ValueError, match="does not support targetId"):
        await browser.browser_read(action="snapshot", targetId="a")
    await browser.browser_read(action="snapshot", targetId="a")
    assert [call.args[1].parameters["browser_action"] for call in request.await_args_list] == [
        "status",
        "status",
        "snapshot",
    ]


@pytest.mark.asyncio
async def test_desktop_target_routes_snapshot_and_control_over_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    """One browser surface selects the Matrix extension backend without changing agent vocabulary."""
    request = AsyncMock(
        side_effect=[
            DesktopResponse(
                request_id="observe",
                session_id="session",
                ok=True,
                result={
                    "action": "snapshot",
                    "provider": "local_playwright_extension",
                    "snapshot": "plain-tree",
                    "warning": "Accessibility snapshot unavailable (timeout).",
                },
            ),
            DesktopResponse(
                request_id="open",
                session_id="session",
                ok=True,
                result={"action": "open", "provider": "playwright_mcp_extension", "result": "opened"},
            ),
            DesktopResponse(
                request_id="tabs",
                session_id="session",
                ok=True,
                result={"action": "tabs", "provider": "playwright_mcp_extension", "result": "tab list"},
            ),
        ],
    )
    tool = _desktop_browser(monkeypatch, request)

    plain_snapshot = await tool.browser_read(action="snapshot", maxChars=1000)
    opened = await tool.browser_control(action="open", targetUrl="https://example.com")
    tabs = await tool.browser_read(action="tabs")

    assert isinstance(plain_snapshot, str)
    assert json.loads(plain_snapshot)["warning"] == "Accessibility snapshot unavailable (timeout)."
    assert isinstance(opened, str)
    assert json.loads(opened)["provider"] == "playwright_mcp_extension"
    assert json.loads(tabs)["result"] == "tab list"
    observe_command = request.await_args_list[0].args[1]
    open_command = request.await_args_list[1].args[1]
    tabs_command = request.await_args_list[2].args[1]
    assert observe_command.action == "browser_observe"
    assert observe_command.parameters == {
        "browser_action": "snapshot",
        "browser_parameters": {"maxChars": 1000},
    }
    assert open_command.action == "browser_control"
    assert open_command.parameters == {
        "browser_action": "open",
        "browser_parameters": {"targetUrl": "https://example.com"},
    }
    assert tabs_command.action == "browser_observe"
    assert tabs_command.parameters == {"browser_action": "tabs", "browser_parameters": {}}
    assert (observe_command.sequence, open_command.sequence, tabs_command.sequence) == (0, 1, 2)


@pytest.mark.asyncio
async def test_desktop_target_dispatches_full_stable_targeting_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Desktop target forwards targetId and all page-control actions cleanly when the bridge supports stable targeting."""
    monkeypatch.setattr("mindroom.custom_tools.browser.validate_server_fetch_url", lambda url, **_kwargs: url)
    responses = [
        DesktopResponse(
            request_id=f"req-{idx}",
            session_id="session",
            ok=True,
            result={"action": "ok", "mode": "profile", "stable_targeting": True, "status": "ok"},
        )
        for idx in range(9)
    ]
    request = AsyncMock(side_effect=responses)
    tool = _desktop_browser(monkeypatch, request)

    await tool.browser_read(action="status")
    await tool.browser_read(
        action="snapshot",
        targetId="tab-1",
        snapshotFormat="aria",
        limit=50,
        interactive=False,
        compact=True,
    )
    await tool.browser_control(action="focus", targetId="tab-1")
    await tool.browser_control(action="navigate", targetId="tab-1", targetUrl="https://example.org/app")
    await tool.browser_control(
        action="act",
        targetId="tab-1",
        request={"kind": "click", "ref": "e1"},
    )
    await tool.browser_control(action="dialog", targetId="tab-1", accept=True, promptText="ok", timeoutMs=5000)
    await tool.browser_control(action="pdf", targetId="tab-1")
    await tool.browser_control(
        action="upload",
        targetId="tab-1",
        paths=["/allowed/invoice.pdf"],
        ref="e2",
        timeoutMs=5000,
    )
    await tool.browser_control(action="close", targetId="tab-1")

    commands = [call.args[1] for call in request.await_args_list]
    assert [(cmd.action, cmd.parameters["browser_action"]) for cmd in commands] == [
        ("browser_observe", "status"),
        ("browser_observe", "snapshot"),
        ("browser_control", "focus"),
        ("browser_control", "navigate"),
        ("browser_control", "act"),
        ("browser_control", "dialog"),
        ("browser_control", "pdf"),
        ("browser_control", "upload"),
        ("browser_control", "close"),
    ]
    assert commands[1].parameters["browser_parameters"] == {
        "targetId": "tab-1",
        "limit": 50,
        "snapshotFormat": "aria",
        "interactive": False,
        "compact": True,
    }
    assert commands[2].parameters["browser_parameters"] == {"targetId": "tab-1"}
    assert commands[3].parameters["browser_parameters"] == {
        "targetId": "tab-1",
        "targetUrl": "https://example.org/app",
    }
    assert commands[4].parameters["browser_parameters"] == {
        "targetId": "tab-1",
        "request": {"kind": "click", "ref": "e1"},
    }
    assert commands[5].parameters["browser_parameters"] == {
        "accept": True,
        "promptText": "ok",
        "targetId": "tab-1",
        "timeoutMs": 5000,
    }
    assert commands[7].parameters["browser_parameters"] == {
        "paths": ["/allowed/invoice.pdf"],
        "ref": "e2",
        "targetId": "tab-1",
        "timeoutMs": 5000,
    }


@pytest.mark.asyncio
async def test_desktop_target_forwards_loopback_urls_while_blocking_private_and_host_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Desktop browser dispatches localhost/loopback to the Mac bridge while keeping host loopback and LAN/metadata blocked."""
    dns_queries: list[str] = []

    def fake_getaddrinfo(host: str, port: object, *_args: object, **_kwargs: object) -> list[Any]:
        dns_queries.append(host)
        if host == "rebind.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", int(port or 80)))]
        raise socket.gaierror

    monkeypatch.setattr("mindroom.outbound_http.server_fetch.socket.getaddrinfo", fake_getaddrinfo)
    forwarded_urls = [
        ("open", "http://localhost:3000/app"),
        ("open", "http://sub.localhost:5173/dev"),
        ("navigate", "http://127.0.0.1:5173/dashboard"),
        ("navigate", "http://[::1]:8000/api"),
    ]
    ok_resp = lambda rid, act: DesktopResponse(  # noqa: E731
        request_id=rid,
        session_id="session",
        ok=True,
        result={"action": act, "mode": "profile", "stable_targeting": True, "status": "ok"},
    )
    request = AsyncMock(
        side_effect=[ok_resp("status", "status"), *(ok_resp(f"req-{i}", a) for i, (a, _) in enumerate(forwarded_urls))],
    )
    tool = _desktop_browser(monkeypatch, request)
    await tool.browser_read(action="status")
    for action, url in forwarded_urls:
        await tool.browser_control(action=action, targetUrl=url)

    assert [call.args[1].parameters["browser_parameters"]["targetUrl"] for call in request.await_args_list[1:]] == [
        url for _action, url in forwarded_urls
    ]
    assert dns_queries == []

    # Server-side desktop validation still blocks file://, LANs, link-local, metadata, and DNS-rebound hosts up front.
    request.reset_mock()
    for blocked_url in (
        "file:///etc/passwd",
        "http://10.0.0.1/internal",
        "http://192.168.1.10/admin",
        "http://169.254.169.254/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[fe80::1]/",
        "http://rebind.example/steal",
    ):
        with pytest.raises(ServerFetchUrlError):
            await tool.browser_control(action="open", targetUrl=blocked_url)
    request.assert_not_awaited()
    assert dns_queries == ["rebind.example"]

    # Host browser target (without worker display) still blocks loopback on both open and navigate.
    host_tool = BrowserTools(TEST_RUNTIME_PATHS)
    open_tab, navigate = AsyncMock(), AsyncMock()
    monkeypatch.setattr(host_tool, "_open_tab", open_tab)
    monkeypatch.setattr(host_tool, "_navigate", navigate)
    for host_action, host_url in (
        ("open", "http://localhost:3000/"),
        ("open", "http://127.0.0.1:5173/"),
        ("navigate", "http://[::1]:8000/"),
    ):
        with pytest.raises(ServerFetchUrlError):
            await host_tool.browser_control(action=host_action, targetUrl=host_url)
    open_tab.assert_not_awaited()
    navigate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "loopback_url", "expected_error"),
    [
        ("open", "http://127.0.0.1:8080/", ServerFetchUrlError),
        ("open", "http://localhost:3000/", ServerFetchUrlError),
        ("open", "http://[::1]:8080/", ServerFetchUrlError),
        ("open", "http://[::ffff:127.0.0.1]:8080/", ServerFetchUrlError),
        ("navigate", "http://127.0.0.1:8080/", ValueError),
        ("navigate", "http://localhost:3000/", ValueError),
    ],
)
async def test_desktop_legacy_bridge_cold_cache_probes_once_and_rejects_loopback(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    loopback_url: str,
    expected_error: type[Exception],
) -> None:
    """Legacy bridges (stable_targeting=False) with cold cache probe once and block loopback server-side."""
    dns_queries: list[str] = []

    def fail_dns(host: str, *_args: object, **_kwargs: object) -> list[Any]:
        dns_queries.append(host)
        raise socket.gaierror

    monkeypatch.setattr("mindroom.outbound_http.server_fetch.socket.getaddrinfo", fail_dns)
    status_resp = DesktopResponse(
        request_id="probe-legacy",
        session_id="session",
        ok=True,
        result={"action": "status", "provider": "playwright_mcp_extension", "stable_targeting": False},
    )
    request = AsyncMock(return_value=status_resp)
    tool = _desktop_browser(monkeypatch, request)

    with pytest.raises(expected_error):
        await tool.browser_control(action=action, targetUrl=loopback_url)

    assert request.await_count == 1
    probe_cmd = request.await_args.args[1]
    assert probe_cmd.action == "browser_observe"
    assert probe_cmd.parameters == {"browser_action": "status", "browser_parameters": {}}

    # Repeat call within the negative-cache TTL fails closed locally with zero extra Matrix round trips.
    with pytest.raises(expected_error):
        await tool.browser_control(action=action, targetUrl=loopback_url)
    assert request.await_count == 1
    assert dns_queries == []

    # Direct URL validation never relaxes loopback when stable_targeting is False or uncached (None).
    for unverified_stable in (False, None):
        with pytest.raises(ServerFetchUrlError):
            _validate_desktop_browser_url(
                loopback_url,
                allow_private_networks=False,
                stable_targeting=unverified_stable,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first_url",
    [
        "http://localhost:3000/",
        "http://127.0.0.1:8080/",
        "http://[::1]:8080/",
        "http://[::ffff:127.0.0.1]:8080/",
    ],
)
async def test_desktop_modern_bridge_cold_cache_probes_once_and_forwards_loopback(
    monkeypatch: pytest.MonkeyPatch,
    first_url: str,
) -> None:
    """Modern bridges (stable_targeting=True) with cold cache probe once and forward loopback URLs without DNS."""
    dns_queries: list[str] = []

    def fail_dns(host: str, *_args: object, **_kwargs: object) -> list[Any]:
        dns_queries.append(host)
        raise socket.gaierror

    monkeypatch.setattr("mindroom.outbound_http.server_fetch.socket.getaddrinfo", fail_dns)
    request = AsyncMock(
        side_effect=[
            DesktopResponse(
                request_id="probe-modern",
                session_id="session",
                ok=True,
                result={"action": "status", "mode": "profile", "stable_targeting": True},
            ),
            DesktopResponse(
                request_id="open-1",
                session_id="session",
                ok=True,
                result={"action": "open", "mode": "profile", "stable_targeting": True, "status": "ok"},
            ),
            DesktopResponse(
                request_id="open-2",
                session_id="session",
                ok=True,
                result={"action": "open", "mode": "profile", "stable_targeting": True, "status": "ok"},
            ),
        ],
    )
    tool = _desktop_browser(monkeypatch, request)

    await tool.browser_control(action="open", targetUrl=first_url)
    # Second loopback call reuses the cached stable_targeting=True without re-probing.
    await tool.browser_control(action="open", targetUrl="http://127.0.0.1:8080/next")

    commands = [call.args[1] for call in request.await_args_list]
    assert [(cmd.action, cmd.parameters["browser_action"]) for cmd in commands] == [
        ("browser_observe", "status"),
        ("browser_control", "open"),
        ("browser_control", "open"),
    ]
    assert commands[1].parameters["browser_parameters"] == {"targetUrl": first_url}
    assert commands[2].parameters["browser_parameters"] == {"targetUrl": "http://127.0.0.1:8080/next"}
    assert dns_queries == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "arguments"),
    [
        ("navigate", {"targetUrl": "https://example.org"}),
        ("focus", {"targetId": "1"}),
        ("close", {}),
        ("pdf", {}),
        ("upload", {"paths": ["invoice.pdf"], "ref": "e1"}),
        ("dialog", {"accept": True}),
        ("act", {"request": {"kind": "click", "ref": "e1"}}),
    ],
)
async def test_desktop_target_extension_bridge_fails_closed_within_ttl(
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    arguments: dict[str, object],
) -> None:
    """Once status reports stable_targeting=False, unbound page control fails locally within the TTL with zero extra round trips."""
    monkeypatch.setattr("mindroom.custom_tools.browser.validate_server_fetch_url", lambda url, **_kwargs: url)
    status_resp = DesktopResponse(
        request_id="status",
        session_id="session",
        ok=True,
        result={"action": "status", "provider": "playwright_mcp_extension", "stable_targeting": False},
    )
    request = AsyncMock(return_value=status_resp)
    tool = _desktop_browser(monkeypatch, request)
    await tool.browser_read(action="status")
    request.reset_mock()

    with pytest.raises(ValueError, match=f"does not support action={action}") as exc_info:
        await tool.browser_control(action=action, **arguments)

    assert "stable targeting" in str(exc_info.value)
    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_desktop_target_first_call_probes_status_and_respects_false_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-call stable-targeting requests probe status once, cache False for the TTL, and refresh after TTL expiry."""
    now = [100.0]
    monkeypatch.setattr("mindroom.custom_tools.browser.time.monotonic", lambda: now[0])
    request = AsyncMock(
        side_effect=[
            DesktopResponse(
                request_id="probe-1",
                session_id="session",
                ok=True,
                result={"action": "status", "provider": "playwright_mcp_extension", "stable_targeting": False},
            ),
            DesktopResponse(
                request_id="probe-2",
                session_id="session",
                ok=True,
                result={"action": "status", "mode": "profile", "stable_targeting": True},
            ),
            DesktopResponse(
                request_id="act-1",
                session_id="session",
                ok=True,
                result={
                    "action": "act",
                    "kind": "click",
                    "targetId": "tab-1",
                    "stable_targeting": True,
                    "status": "ok",
                },
            ),
        ],
    )
    tool = _desktop_browser(monkeypatch, request)

    # First call probes status once and reports explicit stable-targeting error without dispatching act.
    with pytest.raises(ValueError, match="does not support action=act"):
        await tool.browser_control(action="act", request={"kind": "click", "ref": "e1"})
    assert request.await_count == 1
    assert request.await_args.args[1].action == "browser_observe"

    # Immediate second call within 30s TTL fails closed locally with zero extra round trips.
    now[0] = 110.0
    with pytest.raises(ValueError, match="does not support targetId in extension mode"):
        await tool.browser_read(action="snapshot", targetId="tab-1")
    assert request.await_count == 1

    # After 30s TTL expires and bridge switches to profile mode, next act re-probes and succeeds immediately.
    now[0] = 135.0
    clicked = json.loads(
        await tool.browser_control(action="act", targetId="tab-1", request={"kind": "click", "ref": "e1"}),
    )
    assert clicked["kind"] == "click"
    assert clicked["targetId"] == "tab-1"
    commands = [call.args[1] for call in request.await_args_list]
    assert [(cmd.action, cmd.parameters["browser_action"]) for cmd in commands] == [
        ("browser_observe", "status"),
        ("browser_observe", "status"),
        ("browser_control", "act"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "action", "arguments", "expected"),
    [
        ("browser_read", "status", {"profile": "chrome"}, "does not support: profile"),
        ("browser_read", "tabs", {"frame": "main"}, "does not support: frame"),
        ("browser_read", "tabs", {"targetId": "1"}, "does not support targetId for action=tabs"),
        ("browser_read", "snapshot", {"maxChars": -1}, "maxChars must be a non-negative integer"),
        ("browser_control", "open", {"timeoutMs": 1000}, "does not support: timeoutMs"),
        ("browser_control", "open", {}, "targetUrl required for action=open"),
        ("browser_control", "navigate", {"targetUrl": "file:///etc/passwd"}, "URL|scheme|http"),
        ("browser_control", "focus", {}, "targetId required for action=focus"),
        ("browser_control", "upload", {"paths": ["invoice.pdf"]}, "upload requires ref"),
        ("browser_control", "act", {}, "request required for action=act"),
    ],
)
async def test_desktop_target_rejects_unsupported_host_arguments(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    action: str,
    arguments: dict[str, object],
    expected: str,
) -> None:
    """Desktop routing fails closed, before a Matrix send, on invalid arguments or blocked URLs."""
    request = AsyncMock()
    tool = _desktop_browser(monkeypatch, request)

    with pytest.raises(ValueError, match=expected):
        await getattr(tool, method)(action=action, **arguments)

    request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"depth": 8, "maxChars": 1000}, {"depth": 8, "maxChars": 1000}),
        ({"depth": 0, "maxChars": 0}, {}),
        ({"interactive": False}, {}),
        ({"compact": False}, {}),
        ({"labels": False}, {}),
    ],
)
async def test_desktop_snapshot_forwards_only_what_the_extension_honors(
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
    expected: dict[str, object],
) -> None:
    """A zero depth or text limit leaves the extension's default, and false host-only hints change nothing."""
    response = DesktopResponse(
        request_id="snapshot",
        session_id="session",
        ok=True,
        result={"action": "snapshot", "provider": "playwright_mcp_extension"},
    )
    request = AsyncMock(return_value=response)
    tool = _desktop_browser(monkeypatch, request)

    result = await tool.browser_read(action="snapshot", **arguments)

    payload = json.loads(result)
    assert payload.pop("computer")["device_id"] == "DESKTOP"
    assert payload == {"action": "snapshot", "provider": "playwright_mcp_extension"}
    command = request.await_args.args[1]
    assert command.action == "browser_observe"
    assert command.parameters == {"browser_action": "snapshot", "browser_parameters": expected}


@pytest.mark.asyncio
async def test_desktop_first_snapshot_interactive_false_probes_and_respects_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First-call snapshot(interactive=False) probes capability, forwards it when stable, and degrades cleanly otherwise."""
    # 1. Fresh BrowserTools against a stable-targeting (profile/cdp) desktop backend forwards interactive=False.
    stable_request = AsyncMock(
        side_effect=[
            DesktopResponse(
                request_id="probe-stable",
                session_id="session",
                ok=True,
                result={"action": "status", "mode": "cdp", "stable_targeting": True},
            ),
            DesktopResponse(
                request_id="snap-1",
                session_id="session",
                ok=True,
                result={"action": "snapshot", "interactive": False, "stable_targeting": True},
            ),
            DesktopResponse(
                request_id="snap-2",
                session_id="session",
                ok=True,
                result={"action": "snapshot", "interactive": False, "stable_targeting": True},
            ),
        ],
    )
    stable_tool = _desktop_browser(monkeypatch, stable_request)

    first = json.loads(await stable_tool.browser_read(action="snapshot", target="desktop", interactive=False))
    second = json.loads(await stable_tool.browser_read(action="snapshot", target="desktop", interactive=False))
    assert first["interactive"] is False
    assert second["interactive"] is False
    stable_commands = [call.args[1] for call in stable_request.await_args_list]
    assert [
        (cmd.action, cmd.parameters["browser_action"], cmd.parameters["browser_parameters"]) for cmd in stable_commands
    ] == [
        ("browser_observe", "status", {}),
        ("browser_observe", "snapshot", {"interactive": False}),
        ("browser_observe", "snapshot", {"interactive": False}),
    ]

    # 2. Fresh BrowserTools against an extension-mode backend degrades cleanly without forwarding interactive=False.
    ext_request = AsyncMock(
        side_effect=[
            DesktopResponse(
                request_id="probe-ext",
                session_id="session",
                ok=True,
                result={"action": "status", "provider": "playwright_mcp_extension", "stable_targeting": False},
            ),
            DesktopResponse(
                request_id="ext-snap-1",
                session_id="session",
                ok=True,
                result={"action": "snapshot", "provider": "playwright_mcp_extension"},
            ),
            DesktopResponse(
                request_id="ext-snap-2",
                session_id="session",
                ok=True,
                result={"action": "snapshot", "provider": "playwright_mcp_extension"},
            ),
        ],
    )
    ext_tool = _desktop_browser(monkeypatch, ext_request)

    ext_first = json.loads(await ext_tool.browser_read(action="snapshot", target="desktop", interactive=False))
    ext_second = json.loads(await ext_tool.browser_read(action="snapshot", target="desktop", interactive=False))
    assert ext_first.pop("computer") == ext_second.pop("computer")
    assert ext_first == ext_second == {"action": "snapshot", "provider": "playwright_mcp_extension"}
    ext_commands = [call.args[1] for call in ext_request.await_args_list]
    assert [
        (cmd.action, cmd.parameters["browser_action"], cmd.parameters["browser_parameters"]) for cmd in ext_commands
    ] == [
        ("browser_observe", "status", {}),
        ("browser_observe", "snapshot", {}),
        ("browser_observe", "snapshot", {}),
    ]


@pytest.mark.asyncio
async def test_desktop_target_returns_decrypted_browser_screenshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The agent receives the real-profile page screenshot as model-visible image media."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={},
    )
    context = make_test_tool_runtime_context(
        agent_name="computer",
        target=MessageTarget.resolve(
            room_id="!room:example.org",
            thread_id=None,
            reply_to_event_id=None,
        ),
        requester_id="@alice:example.org",
        client=MagicMock(),
        config=MagicMock(),
        runtime_paths=runtime_paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        storage_path=tmp_path,
    )
    response = DesktopResponse(
        request_id="screenshot",
        session_id="session",
        ok=True,
        result={"action": "screenshot", "provider": "playwright_mcp_extension"},
        screenshot=DESKTOP_MEDIA,
    )
    tool = _desktop_browser(monkeypatch, AsyncMock(return_value=response), context=context)
    monkeypatch.setattr(
        "mindroom.custom_tools.browser.download_encrypted_screenshot",
        AsyncMock(return_value=PNG_BYTES),
    )

    with tool_runtime_context(context):
        result = await tool.browser_read(action="screenshot")

    assert not isinstance(result, str)
    assert result.images
    assert result.images[0].content == PNG_BYTES
    receipt = json.loads(result.content)
    assert receipt["view_status"] == "ready"
    assert receipt["attachment_id"].startswith("att_")


@pytest.mark.asyncio
async def test_desktop_browser_screenshot_can_return_sendable_attachment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real-profile screenshots can be resent from encrypted media without a local file."""
    context = SimpleNamespace(
        requester_id="@alice:example.org",
        agent_name="computer",
        client=object(),
        attachment_ids=(),
        runtime_attachment_ids=[],
        runtime_media_attachments={},
    )
    response = DesktopResponse(
        request_id="screenshot",
        session_id="session",
        ok=True,
        result={"action": "screenshot", "provider": "playwright_mcp_extension"},
        screenshot=DESKTOP_MEDIA,
    )
    tool = _desktop_browser(monkeypatch, AsyncMock(return_value=response), context=context)
    monkeypatch.setattr(
        "mindroom.custom_tools.browser.download_encrypted_screenshot",
        AsyncMock(return_value=PNG_BYTES),
    )

    result = await tool.browser_read(action="screenshot", returnAttachment=True)

    assert not isinstance(result, str)
    payload = json.loads(result.content)
    attachment_id = payload["attachment_id"]
    assert payload["attachment_lifetime"] == "current_turn"
    assert context.runtime_attachment_ids == [attachment_id]
    attachment = context.runtime_media_attachments[attachment_id]
    assert attachment.url == DESKTOP_MEDIA.url
    assert attachment.filename.endswith(".png")


@pytest.mark.asyncio
async def test_browser_return_attachment_requires_desktop_screenshot() -> None:
    """Host screenshots and non-screenshot actions reject the desktop-only attachment option."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValueError, match="requires target=desktop"):
        await tool.browser_read(action="screenshot", target="host", returnAttachment=True)
    with pytest.raises(ValueError, match="only supported for action=screenshot"):
        await tool.browser_read(action="tabs", target="desktop", returnAttachment=True)


@pytest.mark.asyncio
async def test_act_unknown_kind_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown act kind is rejected."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    mock_state = object()
    tab = _BrowserTabState(target_id="tab-1", page=SimpleNamespace())

    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=mock_state))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=("tab-1", tab)))

    with pytest.raises(ValueError, match="Unsupported act kind: unknown"):
        await tool._act(
            profile_name="mindroom",
            request={"kind": "unknown"},
            fallback_target_id=None,
        )


@pytest.mark.asyncio
async def test_act_click_uses_resolved_selector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Click act resolves refs and forwards click kwargs to Playwright."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    mock_state = object()

    click = AsyncMock()
    first = SimpleNamespace(click=click)
    locator_result = SimpleNamespace(first=first)
    locator = MagicMock(return_value=locator_result)
    page: Any = SimpleNamespace(locator=locator)
    tab = _BrowserTabState(target_id="tab-1", page=page, refs={"e1": "#submit"})

    ensure_profile = AsyncMock(return_value=mock_state)
    resolve_tab = AsyncMock(return_value=("tab-1", tab))
    monkeypatch.setattr(tool, "_ensure_profile", ensure_profile)
    monkeypatch.setattr(tool, "_resolve_tab", resolve_tab)

    payload = await tool._act(
        profile_name="mindroom",
        request={
            "kind": "click",
            "ref": "e1",
            "doubleClick": True,
            "button": "right",
            "modifiers": ["Alt"],
        },
        fallback_target_id="fallback-tab",
    )

    ensure_profile.assert_awaited_once_with("mindroom")
    resolve_tab.assert_awaited_once_with(mock_state, "fallback-tab")
    locator.assert_called_once_with("#submit")
    click.assert_awaited_once_with(button="right", click_count=2, modifiers=["Alt"])
    assert payload["action"] == "act"
    assert payload["kind"] == "click"
    assert payload["status"] == "ok"
    assert payload["targetId"] == "tab-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(("accept", "expired"), [(True, False), (False, False), (True, True)])
async def test_dialog_action_answers_only_the_next_dialog(
    monkeypatch: pytest.MonkeyPatch,
    *,
    accept: bool,
    expired: bool,
) -> None:
    """A dialog action pre-arms only the next dialog; later unarmed dialogs surface live without auto-dismiss."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    tab = _BrowserTabState(target_id="tab-1", page=SimpleNamespace(url="https://example.test/"))
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=object()))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=("tab-1", tab)))

    clock = Mock(return_value=10.0)
    monkeypatch.setattr(pc, "time", SimpleNamespace(monotonic=clock), raising=False)
    payload = json.loads(await tool.browser_control(action="dialog", accept=accept, promptText="yes", timeoutMs=500))

    assert payload == {
        "accept": accept,
        "action": "dialog",
        "armed": True,
        "profile": "mindroom",
        "promptText": "yes",
        "status": "ok",
        "targetId": "tab-1",
        "timeoutMs": 500,
    }
    first: Any = SimpleNamespace(
        type="prompt",
        message="First?",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    later: Any = SimpleNamespace(
        type="alert",
        message="Later!",
        default_value="",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    clock.return_value = 10.5 if expired else 10.499
    await pc._handle_dialog(tab, first)
    if expired:
        first.accept.assert_not_awaited()
        first.dismiss.assert_not_awaited()
        assert tab.active_dialog is not None
        assert tab.active_dialog.dialog is first
        assert tab.pending_dialog is None
        return
    await pc._handle_dialog(tab, later)
    if accept:
        first.accept.assert_awaited_once_with("yes")
        first.dismiss.assert_not_awaited()
    else:
        first.accept.assert_not_awaited()
        first.dismiss.assert_awaited_once_with()
    later.accept.assert_not_awaited()
    later.dismiss.assert_not_awaited()
    assert tab.active_dialog is not None
    assert tab.active_dialog.dialog is later
    assert tab.active_dialog.dialog_type == "alert"
    assert tab.dialog_opened_event.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_timeout", [0, -1, True, 1.5, "500"])
async def test_host_dialog_rejects_invalid_timeout(monkeypatch: pytest.MonkeyPatch, invalid_timeout: object) -> None:
    """Invalid arm lifetimes fail before launching a host browser or answering a dialog."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    ensure_profile = AsyncMock()
    monkeypatch.setattr(tool, "_ensure_profile", ensure_profile)
    with pytest.raises(ValueError, match="timeoutMs must be a positive integer"):
        await tool.browser_control(action="dialog", timeoutMs=cast("int", invalid_timeout))
    ensure_profile.assert_not_called()


@pytest.mark.asyncio
async def test_dialog_action_resolves_open_dialog_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling action='dialog' while a dialog is already open resolves it immediately instead of only arming."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    fake_page = SimpleNamespace(
        url="https://example.test/form",
        is_closed=lambda: False,
        title=AsyncMock(return_value="Form"),
        evaluate=AsyncMock(return_value=[]),
    )
    tab = _BrowserTabState(target_id="tab-1", page=cast("Any", fake_page))
    live_dialog: Any = SimpleNamespace(
        type="prompt",
        message="Enter code",
        default_value="000",
        accept=AsyncMock(),
        dismiss=AsyncMock(),
    )
    page_snapshot.record_active_dialog(tab, live_dialog)
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=object()))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=("tab-1", tab)))

    payload = json.loads(await tool.browser_control(action="dialog", accept=True, promptText="1234", timeoutMs=500))

    live_dialog.accept.assert_awaited_once_with("1234")
    live_dialog.dismiss.assert_not_awaited()
    assert tab.active_dialog is None
    assert payload["resolved"] is True
    assert payload["armed"] is False
    assert payload["dialogType"] == "prompt"
    assert "snapshot" in payload


@pytest.mark.asyncio
async def test_host_pdf_during_prompt_fails_the_tool_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Host PDF must raise the known refusal instead of returning a successful tool result with no file."""
    tool = BrowserTools(TEST_RUNTIME_PATHS, output_dir=tmp_path)
    page = SimpleNamespace(pdf=AsyncMock())
    tab = _BrowserTabState(target_id="tab-1", page=page)
    page_snapshot.record_active_dialog(tab, SimpleNamespace(type="prompt", message="Continue?", default_value=""))
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=object()))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=(tab.target_id, tab)))

    with pytest.raises(ValueError, match="active JavaScript prompt dialog") as failure:
        await tool.browser_control(action="pdf", target="host", targetId=tab.target_id)

    assert "may have completed" not in str(failure.value)
    page.pdf.assert_not_awaited()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_resolve_tab_refuses_a_closed_target_id_and_falls_back_only_without_one() -> None:
    """A closed or unknown targetId fails; without one, a closed active tab resolves to the first open tab, else a new page.

    The resolved tab becomes active.
    """
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    closed = _BrowserTabState(target_id="closed", page=cast("Any", SimpleNamespace(is_closed=lambda: True)))
    first_open = _BrowserTabState(target_id="first", page=cast("Any", SimpleNamespace(is_closed=lambda: False)))
    second_open = _BrowserTabState(target_id="second", page=cast("Any", SimpleNamespace(is_closed=lambda: False)))
    new_page = MagicMock()
    new_page.is_closed.return_value = False
    context = MagicMock(new_page=AsyncMock(return_value=new_page))
    state = _BrowserProfileState(
        playwright=MagicMock(),
        context=context,
        launch_settings=UNCOMPARED_LAUNCH_SETTINGS,
        tabs={"closed": closed, "first": first_open, "second": second_open},
        active_target_id="closed",
    )

    for stale in ("closed", "unknown"):
        with pytest.raises(ValueError, match=f"^tab not found: {stale}$"):
            await tool._resolve_tab(state, stale)
    assert state.active_target_id == "closed"
    assert await tool._resolve_tab(state, None) == ("first", first_open)
    assert state.active_target_id == "first"
    assert await tool._resolve_tab(state, "second") == ("second", second_open)
    assert state.active_target_id == "second"

    state.tabs = {"closed": closed}
    new_target_id, new_tab = await tool._resolve_tab(state, None)

    assert new_tab.page is new_page
    assert state.tabs[new_target_id] is new_tab
    assert state.active_target_id == new_target_id


def _install_upload_tab(tool: BrowserTools, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    set_input_files = AsyncMock()
    locator = MagicMock(return_value=SimpleNamespace(first=SimpleNamespace(set_input_files=set_input_files)))
    page: Any = SimpleNamespace(locator=locator, is_closed=lambda: False)
    tab = _BrowserTabState(target_id="tab-1", page=page, refs={"e1": "input[type=file]"})
    state = _BrowserProfileState(
        playwright=MagicMock(),
        context=MagicMock(),
        launch_settings=UNCOMPARED_LAUNCH_SETTINGS,
        tabs={"tab-1": tab},
    )
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=state))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=("tab-1", tab)))
    return set_input_files


@pytest.mark.asyncio
async def test_browser_upload_rejects_paths_outside_upload_roots(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser uploads should not read arbitrary local files outside upload roots."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")
    tool = BrowserTools(runtime_paths)
    set_input_files = _install_upload_tab(tool, monkeypatch)

    with pytest.raises(ValueError, match="requires an agent workspace"):
        await tool._upload(
            profile_name="mindroom",
            target_id=None,
            paths=[str(outside_file)],
            ref="e1",
            input_ref=None,
            element=None,
            timeout_ms=None,
        )

    set_input_files.assert_not_called()


@pytest.mark.asyncio
async def test_browser_upload_allows_paths_inside_tool_storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser uploads should allow files produced inside the browser artifact directory."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    allowed_file = runtime_paths.storage_root / "browser" / "upload.txt"
    allowed_file.parent.mkdir(parents=True)
    allowed_file.write_text("upload", encoding="utf-8")
    tool = BrowserTools(runtime_paths)
    set_input_files = _install_upload_tab(tool, monkeypatch)
    uploaded: list[tuple[str, bytes]] = []

    async def consume_upload(paths: list[str], *, timeout: int) -> None:  # noqa: ASYNC109
        assert timeout == 30_000
        uploaded.extend((Path(path).name, Path(path).read_bytes()) for path in paths)

    set_input_files.side_effect = consume_upload

    payload = await tool._upload(
        profile_name="mindroom",
        target_id=None,
        paths=[str(allowed_file)],
        ref="e1",
        input_ref=None,
        element=None,
        timeout_ms=None,
    )

    assert uploaded == [("upload.txt", b"upload")]
    assert payload["paths"] == [str(allowed_file)]


def test_browser_upload_roots_do_not_reuse_previous_context_output_dir(tmp_path: Path) -> None:
    """Reusable browser tools should not let later calls upload files from a prior context."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)

    first_storage_path = tmp_path / "first-context"
    second_storage_path = tmp_path / "second-context"
    first_file = first_storage_path / "browser" / "artifact.txt"
    first_file.parent.mkdir(parents=True)
    first_file.write_text("from first context", encoding="utf-8")

    with tool_runtime_context(_storage_context(runtime_paths, first_storage_path)):
        assert tool._resolve_output_dir() == first_file.parent.resolve()

    with (
        tool_runtime_context(_storage_context(runtime_paths, second_storage_path)),
        pytest.raises(ValueError, match="requires an agent workspace"),
    ):
        tool._resolve_upload_path(str(first_file))


@pytest.mark.asyncio
async def test_browser_upload_rejects_runtime_storage_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser uploads should only read browser artifacts, not all runtime state."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    secret_file = runtime_paths.storage_root / "credentials" / "secret.json"
    secret_file.parent.mkdir(parents=True)
    secret_file.write_text("secret", encoding="utf-8")
    tool = BrowserTools(runtime_paths)
    set_input_files = _install_upload_tab(tool, monkeypatch)

    with pytest.raises(ValueError, match="requires an agent workspace"):
        await tool._upload(
            profile_name="mindroom",
            target_id=None,
            paths=[str(secret_file)],
            ref="e1",
            input_ref=None,
            element=None,
            timeout_ms=None,
        )

    set_input_files.assert_not_called()


@pytest.mark.asyncio
async def test_act_fill_requires_at_least_one_valid_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fill act fails when no field resolves to a usable selector."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    mock_state = object()
    page: Any = SimpleNamespace(locator=MagicMock())
    tab = _BrowserTabState(target_id="tab-1", page=page, refs={})

    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=mock_state))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=("tab-1", tab)))

    with pytest.raises(ValueError, match="valid ref or selector"):
        await tool._act(
            profile_name="mindroom",
            request={"kind": "fill", "fields": [{"value": "hello"}]},
            fallback_target_id=None,
        )


@pytest.mark.asyncio
async def test_host_partial_batch_preserves_retry_warning_with_dom_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """A degraded recovery snapshot must not replace the warning about replaying a partial batch."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    page = SimpleNamespace(
        keyboard=SimpleNamespace(press=AsyncMock()),
        wait_for_selector=AsyncMock(side_effect=TimeoutError("Confirmation did not appear")),
        evaluate=AsyncMock(return_value=[{"selector": "#go", "role": "button", "name": "Go"}]),
        title=AsyncMock(return_value="Page"),
        url="https://example.com/",
    )
    tab = _BrowserTabState(target_id="tab-1", page=page)
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=object()))
    monkeypatch.setattr(tool, "_resolve_tab", AsyncMock(return_value=(tab.target_id, tab)))

    payload = json.loads(
        await tool.browser_control(
            action="act",
            target="host",
            request={
                "kind": "batch",
                "steps": [{"kind": "press", "key": "Enter"}, {"kind": "wait", "text": "Confirmed"}],
            },
        ),
    )

    assert (payload["status"], payload["action_outcome"], payload["completedSteps"]) == ("error", "partial", 1)
    assert payload["warning"] == "Do not retry the batch automatically. Inspect its effects first."
    assert "Accessibility snapshot unavailable (error)." in payload["snapshotWarning"]
    assert "[e1] button: Go" in payload["snapshot"]


class _FakePage:
    def is_closed(self) -> bool:
        return False

    def on(self, _event: str, _callback: object) -> None:
        return None


class _FakeContext:
    def __init__(self, *, pages: list[_FakePage] | None = None) -> None:
        self.pages = list(pages or [])
        self.fresh_page = _FakePage()
        self.new_page = AsyncMock(return_value=self.fresh_page)
        self.route = AsyncMock()
        self.close = AsyncMock()
        self.on = MagicMock()


@pytest_asyncio.fixture
async def local_preview_server() -> AsyncIterator[tuple[int, str, list[str]]]:
    """Serve a real loopback app and an observable forbidden redirect destination."""
    hits: list[str] = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))
        private_host = probe.getsockname()[0]
    address = ipaddress.ip_address(private_host)
    if not address.is_private or address.is_loopback:
        pytest.skip("A private interface is required for the redirect regression")

    async def serve(request: web.Request) -> web.Response:
        hits.append(request.path)
        if request.path == "/redirect":
            location = "/preview"
            raise web.HTTPFound(location)
        if request.path == "/private-redirect":
            location = f"http://{private_host}:{private_port}/blocked"
            raise web.HTTPFound(location)
        if request.path == "/alias-redirect":
            location = f"http://localhost.localdomain:{private_port}/blocked"
            raise web.HTTPFound(location)
        if request.path == "/metadata-redirect":
            location = "http://169.254.169.254/blocked"
            raise web.HTTPFound(location)
        if request.path == "/app.js":
            return web.Response(text="document.title = 'Preview loaded';", content_type="text/javascript")
        return web.Response(text='<script src="/app.js"></script><h1>Local preview</h1>', content_type="text/html")

    app = web.Application()
    app.router.add_get("/{path:.*}", serve)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    try:
        await site.start()
        assert site._server is not None
        port = site._server.sockets[0].getsockname()[1]
        private_site = web.TCPSite(runner, private_host, 0)
        await private_site.start()
        assert private_site._server is not None
        private_port = private_site._server.sockets[0].getsockname()[1]
        yield port, private_host, hits
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["computer", "headless", "unbound"])
@pytest.mark.parametrize(("host", "action"), [("127.0.0.1", "open"), ("localhost", "navigate")])
async def test_local_preview_requires_computer_binding(
    binding: str,
    host: str,
    action: str,
    local_preview_server: tuple[int, str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only a dedicated Computer browser opens local pages and their subresources."""
    executable = os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE") or shutil.which("chromium")
    if executable is None:
        pytest.skip("Chromium required for local preview integration")
    port, _private_host, hits = local_preview_server
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": executable},
    )
    tool = BrowserTools(paths)
    # Keep the real Computer binding and all network checks; only the display
    # launch changes so this browser test runs on hosts without Xvnc.
    original_launch = _persistent_launch_kwargs

    def headless_launch(
        runtime_paths: RuntimePaths,
        user_data_dir: Path,
        *,
        headless: bool,
        executable_override: str | None = None,
    ) -> dict[str, Any]:
        assert headless is (binding != "computer")
        return original_launch(runtime_paths, user_data_dir, headless=True, executable_override=executable_override)

    monkeypatch.setattr("mindroom.custom_tools.browser._persistent_launch_kwargs", headless_launch)
    if binding == "computer":
        tool.bind_worker_display(":99", tmp_path / "workspace")
    elif binding == "headless":
        tool.bind_worker_headless(tmp_path / "workspace", dict(os.environ))
    try:
        url = f"http://{host}:{port}/redirect"
        if binding != "computer":
            with pytest.raises(ServerFetchUrlError):
                await tool.browser_control(action=action, targetUrl=url)
            assert not hits
        else:
            result = json.loads(await tool.browser_control(action=action, targetUrl=url))
            assert result["title"] == "Preview loaded"
            assert result["url"] == f"http://{host}:{port}/preview"
            assert "/app.js" in hits
            with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
                await tool.browser_control(action="open", targetUrl=f"http://{host}:{port}/private-redirect")
            assert "/private-redirect" in hits
            assert "/blocked" not in hits
        for denied_host in ["10.0.0.1", "169.254.169.254"]:
            with pytest.raises(ServerFetchUrlError):
                await tool.browser_control(action="open", targetUrl=f"http://{denied_host}/")
    finally:
        await tool.aclose()


@pytest.mark.asyncio
async def test_computer_browser_upstream_preserves_http_and_local_preview(
    local_preview_server: tuple[int, str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The relay tunnels external destinations through the worker proxy by name and dials local previews itself."""
    tool = _headless_real_browser("computer", monkeypatch, tmp_path)
    squid = SquidLikeUpstream(allowed_hosts=frozenset({"8.8.8.8"}), title="Forwarded HTTP")
    monkeypatch.setenv("all_proxy", await squid.start())
    requests = squid.requests
    port, _private_host, hits = local_preview_server
    try:
        for host in ["localhost", "127.0.0.1", "[::ffff:127.0.0.1]", "localhost."]:
            result = json.loads(await tool.browser_control(action="open", targetUrl=f"http://{host}:{port}/redirect"))
            assert result["title"] == "Preview loaded"
        assert "/app.js" in hits
        assert not any(b"localhost" in request or b"127.0.0.1" in request for request in requests)
        result = json.loads(await tool.browser_control(action="open", targetUrl="http://8.8.8.8/preview"))
        assert result["title"] == "Forwarded HTTP"
        assert b"CONNECT 8.8.8.8:80 HTTP/1.1" in requests
        with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
            await tool.browser_control(action="open", targetUrl="https://9.9.9.9/denied")
        with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
            await tool.browser_control(action="navigate", targetUrl="https://9.9.9.9/denied")
        assert b"CONNECT 9.9.9.9:443 HTTP/1.1" in requests
        # Redirects the page route never sees are still refused at dial time, before any proxy.
        for redirect in ["metadata-redirect", "alias-redirect", "private-redirect"]:
            with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
                await tool.browser_control(action="open", targetUrl=f"http://localhost:{port}/{redirect}")
        assert not any(b"169.254.169.254" in request or b"localhost.localdomain" in request for request in requests)
        assert "/blocked" not in hits
        with pytest.raises(ServerFetchUrlError):
            await tool.browser_control(action="open", targetUrl=f"http://localhost.localdomain:{port}/preview")
    finally:
        await tool.aclose()
        await squid.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("connect_ports", "loads"),
    [(SQUID_DEFAULT_CONNECT_PORTS, False), (EGRESS_PROXY_CONNECT_PORTS, True)],
)
async def test_worker_browser_plain_http_needs_egress_proxy_connect_to_port_80(
    connect_ports: frozenset[int],
    loads: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Plain HTTP reaches an egress proxy as CONNECT to port 80, which Squid's default SSL_ports rule refuses."""
    squid = SquidLikeUpstream(connect_ports=connect_ports)
    tool = _headless_real_browser("headless", monkeypatch, tmp_path, {"HTTP_PROXY": await squid.start()})
    try:
        with capture_logs() as logs:
            if loads:
                result = json.loads(await tool.browser_control(action="open", targetUrl="http://8.8.8.8/plain"))
                assert result["title"] == "Via egress proxy"
            else:
                with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
                    await tool.browser_control(action="open", targetUrl="http://8.8.8.8/plain")
        assert b"CONNECT 8.8.8.8:80 HTTP/1.1" in squid.requests
        refusals = [entry for entry in logs if entry["event"] == "browser_egress_proxy_refused_tunnel"]
        assert bool(refusals) is not loads
        assert all("CONNECT to the allowed hostnames on ports 80 and 443" in entry["requirement"] for entry in refusals)
    finally:
        await tool.aclose()
        await squid.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("binding", "loads"), [("unbound", False), ("headless", True)])
async def test_hostname_allowlist_proxies_serve_worker_browsers_but_not_the_primary(
    binding: str,
    loads: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The primary tunnels to the validated IP, which a hostname-only proxy refuses; a runner tunnels by name."""
    squid = SquidLikeUpstream(allowed_hosts=frozenset({"allowed.example"}))
    tool = _headless_real_browser(binding, monkeypatch, tmp_path, {"HTTP_PROXY": await squid.start()})
    real_getaddrinfo = socket.getaddrinfo

    def public_getaddrinfo(
        host: str | bytes | None,
        service: str | bytes | int | None,
        *args: int,
        **kwargs: int,
    ) -> object:
        if host != "allowed.example":
            return real_getaddrinfo(host, service, *args, **kwargs)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", service))]

    monkeypatch.setattr(socket, "getaddrinfo", public_getaddrinfo)
    try:
        with capture_logs() as logs:
            if loads:
                result = json.loads(await tool.browser_control(action="open", targetUrl="http://allowed.example/page"))
                assert result["title"] == "Via egress proxy"
                assert b"CONNECT allowed.example:80 HTTP/1.1" in squid.requests
            else:
                with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
                    await tool.browser_control(action="open", targetUrl="http://allowed.example/page")
                assert b"CONNECT 93.184.216.34:80 HTTP/1.1" in squid.requests
        refusals = [entry for entry in logs if entry["event"] == "browser_egress_proxy_refused_tunnel"]
        if not loads:
            assert refusals
            assert (
                "proxies that allow only hostnames are unsupported for the primary browser"
                in (refusals[0]["requirement"])
            )
    finally:
        await tool.aclose()
        await squid.close()


@pytest.mark.asyncio
async def test_other_load_failures_keep_playwright_error_without_the_proxy_hint() -> None:
    """A timeout is not a refused destination, so it stays exactly as Playwright raised it."""
    timeout = PlaywrightError("Timeout 30000ms exceeded.")
    page = cast("Page", SimpleNamespace(goto=AsyncMock(side_effect=timeout)))
    with pytest.raises(PlaywrightError) as failure:
        await _goto(page, "https://public.example/")
    assert failure.value is timeout


def _install_fake_persistent_playwright(
    monkeypatch: pytest.MonkeyPatch,
    *,
    context: _FakeContext,
) -> tuple[dict[str, object], Any]:
    launch_kwargs: dict[str, object] = {}

    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: object) -> _FakeContext:
            launch_kwargs.update(kwargs)
            return context

    class _FakePlaywright:
        def __init__(self) -> None:
            self.chromium = _FakeChromium()
            self.stop = AsyncMock()

    playwright = _FakePlaywright()

    class _FakePlaywrightStarter:
        async def start(self) -> _FakePlaywright:
            return playwright

    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: _FakePlaywrightStarter())
    return launch_kwargs, playwright


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["close", "launch_failure", "cancel_launch", "close_failure"])
async def test_computer_browser_owns_destination_proxy_lifetime(
    outcome: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """No localhost proxy listener survives browser close or interrupted startup."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    tool = BrowserTools(paths)
    tool.bind_worker_display(":99", tmp_path / "workspace")
    adapter = LifecycleBrowser(pause_at="launch" if outcome == "cancel_launch" else None)
    endpoint = None
    original_launch = adapter.launch_persistent_context

    async def launch(**kwargs: object) -> LifecycleBrowser:
        nonlocal endpoint
        proxy = kwargs.get("proxy")
        assert isinstance(proxy, dict), "Computer browser must enforce TCP destinations"
        endpoint = urlsplit(proxy["server"])
        _reader, writer = await asyncio.open_connection(endpoint.hostname, endpoint.port)
        writer.close()
        await writer.wait_closed()
        if outcome == "launch_failure":
            msg = "fixture launch failed"
            raise RuntimeError(msg)
        return await original_launch(**kwargs)

    monkeypatch.setattr(adapter, "launch_persistent_context", launch)
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    opening = asyncio.create_task(tool.browser_control("start"))
    try:
        if outcome == "cancel_launch":
            await asyncio.wait_for(adapter.reached.wait(), SETTLE_TIMEOUT_SECONDS)
            opening.cancel()
            with pytest.raises(asyncio.CancelledError):
                await opening
        elif outcome == "launch_failure":
            with pytest.raises(RuntimeError, match="fixture launch failed"):
                await opening
        else:
            await opening
            if outcome == "close_failure":
                monkeypatch.setattr(
                    adapter,
                    "close",
                    AsyncMock(side_effect=[RuntimeError("fixture close failed"), None]),
                )
                with pytest.raises(ExceptionGroup, match="Failed to close browser profiles"):
                    await tool.aclose()
            else:
                await tool.aclose()
        assert endpoint is not None
        with pytest.raises(ConnectionRefusedError):
            await asyncio.open_connection(endpoint.hostname, endpoint.port)
    finally:
        opening.cancel()
        await asyncio.gather(opening, return_exceptions=True)
        await tool.aclose()


_PROXY_ENV_NAMES = ("all_proxy", "http_proxy", "https_proxy", "no_proxy", "auto_proxy", "socks_server")
_REBINDING_HOST = "rebind.test"
_WEBRTC_STUN_PROBE_JS = """
async () => {
  const connection = new RTCPeerConnection({ iceServers: [{ urls: "stun:127.0.0.1:%d" }] });
  connection.createDataChannel("probe");
  await connection.setLocalDescription(await connection.createOffer());
  await new Promise((resolve) => {
    if (connection.iceGatheringState === "complete") return resolve();
    connection.onicegatheringstatechange = () => connection.iceGatheringState === "complete" && resolve();
    setTimeout(resolve, 3000);
  });
  connection.close();
  return "gathered";
}
"""
_WEBSOCKET_PROBE_JS = """
() => new Promise((resolve) => {
  const socket = new WebSocket("ws://127.0.0.1:%d/socket");
  socket.onopen = () => { socket.close(); resolve("open"); };
  socket.onerror = () => resolve("error");
})
"""


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROXY_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


def _chromium_executable() -> str:
    executable = os.environ.get("MINDROOM_TEST_BROWSER_EXECUTABLE") or shutil.which("chromium")
    if executable is None:
        pytest.skip("Chromium required for browser egress integration")
    return executable


@pytest_asyncio.fixture(loop_scope="module")
async def loopback_service() -> AsyncIterator[tuple[int, list[str]]]:
    """Serve an observable loopback page and WebSocket endpoint standing in for an internal service."""
    hits: list[str] = []

    async def serve(request: web.Request) -> web.StreamResponse:
        hits.append(request.path)
        if request.path == "/socket":
            socket_response = web.WebSocketResponse()
            await socket_response.prepare(request)
            await socket_response.close()
            return socket_response
        return web.Response(text="<title>Internal service</title>", content_type="text/html")

    app = web.Application()
    app.router.add_get("/{path:.*}", serve)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    try:
        await site.start()
        assert site._server is not None
        yield site._server.sockets[0].getsockname()[1], hits
    finally:
        await runner.cleanup()


@pytest.mark.asyncio(loop_scope="module")
async def test_shared_chromium_keeps_browser_proxy_fail_closed(
    loopback_service: tuple[int, list[str]],
    shared_chromium: SharedChromium,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the per-test context can use its proxy; unproxied tests still get a direct browser."""
    _clear_proxy_env(monkeypatch)
    executable = _chromium_executable()
    port, hits = loopback_service
    origin = f"http://127.0.0.1:{port}"
    args = ("--host-resolver-rules=MAP * ~NOTFOUND,EXCLUDE 127.0.0.1",)
    async with shared_chromium.context(executable, args=args, proxy={"server": origin}) as context:
        assert context.browser is not None
        # A context without an override inherits the process proxy, as does Chromium's background traffic.
        async with await context.browser.new_context() as default_context:
            page = await default_context.new_page()
            with pytest.raises(PlaywrightError, match="ERR_PROXY_CONNECTION_FAILED"):
                await page.goto(f"{origin}/blocked")
        assert hits == []

        page = await context.new_page()
        # The origin cannot resolve, so the request can only succeed via the proxy.
        await page.goto("http://proxy-check.invalid/through-proxy")
        assert await page.title() == "Internal service"
        assert "/through-proxy" in hits

    async with shared_chromium.context(executable, args=args) as context:
        page = await context.new_page()
        await page.goto(f"{origin}/direct")
        assert await page.title() == "Internal service"
        assert "/direct" in hits


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.usefixtures("reuse_chromium_profiles")
async def test_headless_host_browser_dials_only_validated_addresses(
    loopback_service: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A hostname that answers public to validation but loopback to the dialer never reaches the loopback service."""
    executable = _chromium_executable()
    _clear_proxy_env(monkeypatch)
    port, hits = loopback_service
    real_getaddrinfo = socket.getaddrinfo
    real_connect_addresses = validated_connect_addresses
    dialing = threading.local()

    def connect_time_addresses(
        host: str,
        *,
        port: int,
        allow_private_networks: bool,
        allow_loopback: bool = False,
    ) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
        dialing.active = True
        try:
            return real_connect_addresses(
                host,
                port=port,
                allow_private_networks=allow_private_networks,
                allow_loopback=allow_loopback,
            )
        finally:
            dialing.active = False

    def rebinding_getaddrinfo(
        host: str | bytes | None,
        service: str | bytes | int | None,
        *args: int,
        **kwargs: int,
    ) -> object:
        if host != _REBINDING_HOST:
            return real_getaddrinfo(host, service, *args, **kwargs)
        # The attacker's DNS answers the open pre-check and page route with a public address.
        address = "127.0.0.1" if getattr(dialing, "active", False) else "93.184.216.34"
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (address, service))]

    monkeypatch.setattr(browser_proxy, "validated_connect_addresses", connect_time_addresses)
    monkeypatch.setattr(socket, "getaddrinfo", rebinding_getaddrinfo)
    original_launch = _persistent_launch_kwargs

    def rebinding_launch(
        runtime_paths: RuntimePaths,
        user_data_dir: Path,
        *,
        headless: bool,
        executable_override: str | None = None,
    ) -> dict[str, Any]:
        options = original_launch(
            runtime_paths,
            user_data_dir,
            headless=headless,
            executable_override=executable_override,
        )
        # Chromium's own resolver sees the rebound answer whenever it resolves the hostname itself.
        options.setdefault("args", []).append(f"--host-resolver-rules=MAP {_REBINDING_HOST} 127.0.0.1")
        return options

    monkeypatch.setattr("mindroom.custom_tools.browser._persistent_launch_kwargs", rebinding_launch)
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": executable},
    )
    tool = BrowserTools(paths)
    try:
        with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
            await tool.browser_control(action="open", targetUrl=f"http://{_REBINDING_HOST}:{port}/secret")
        assert hits == []
    finally:
        await tool.aclose()


def _headless_real_browser(
    binding: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    proxy_env: dict[str, str] | None = None,
) -> BrowserTools:
    """Return a real-Chromium toolkit with the given binding; only the Computer display launch becomes headless."""
    executable = _chromium_executable()
    _clear_proxy_env(monkeypatch)
    for name, value in (proxy_env or {}).items():
        monkeypatch.setenv(name, value)
    original_launch = _persistent_launch_kwargs

    def headless_launch(
        runtime_paths: RuntimePaths,
        user_data_dir: Path,
        *,
        headless: bool,
        executable_override: str | None = None,
    ) -> dict[str, Any]:
        del headless
        return original_launch(runtime_paths, user_data_dir, headless=True, executable_override=executable_override)

    monkeypatch.setattr("mindroom.custom_tools.browser._persistent_launch_kwargs", headless_launch)
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": executable},
    )
    tool = BrowserTools(paths)
    if binding == "computer":
        tool.bind_worker_display(":99", tmp_path / "workspace")
    elif binding == "headless":
        tool.bind_worker_headless(tmp_path / "workspace", dict(os.environ))
    return tool


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize(("binding", "expected"), [("unbound", "error"), ("headless", "error"), ("computer", "open")])
async def test_page_websockets_follow_browser_destination_policy(
    binding: str,
    expected: str,
    loopback_service: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Page WebSockets reach loopback only from a Computer browser, like its HTTP requests."""
    port, hits = loopback_service
    tool = _headless_real_browser(binding, monkeypatch, tmp_path)
    try:
        await tool.browser_control(action="start")
        result = json.loads(
            await tool.browser_control(action="act", request={"kind": "evaluate", "fn": _WEBSOCKET_PROBE_JS % port}),
        )
        assert result["result"] == expected
        assert ("/socket" in hits) is (expected == "open")
    finally:
        await tool.aclose()


@pytest.mark.asyncio
async def test_computer_browser_opens_ipv6_loopback_preview(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The relay accepts the unbracketed IPv6 host Chromium sends for an http://[v6]/ URL."""
    app = web.Application()
    app.router.add_get("/", lambda _request: web.Response(text="<title>IPv6 preview</title>", content_type="text/html"))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "::1", 0)
    try:
        await site.start()
    except OSError:
        await runner.cleanup()
        pytest.skip("IPv6 loopback is unavailable")
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]
    tool = _headless_real_browser("computer", monkeypatch, tmp_path)
    try:
        result = json.loads(await tool.browser_control(action="open", targetUrl=f"http://[::1]:{port}/"))
        assert result["title"] == "IPv6 preview"
    finally:
        await tool.aclose()
        await runner.cleanup()


class _DatagramRecorder(asyncio.DatagramProtocol):
    """Record every datagram a page manages to send to a loopback UDP service."""

    def __init__(self) -> None:
        self.datagrams: list[bytes] = []

    def datagram_received(self, data: bytes, addr: tuple[str | Any, int]) -> None:
        del addr
        self.datagrams.append(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["unbound", "headless", "computer"])
async def test_page_webrtc_sends_no_udp_around_the_destination_relay(
    binding: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ICE gathering cannot send STUN datagrams to loopback, because UDP never passes the relay."""
    tool = _headless_real_browser(binding, monkeypatch, tmp_path)
    transport, recorder = await asyncio.get_running_loop().create_datagram_endpoint(
        _DatagramRecorder,
        local_addr=("127.0.0.1", 0),
    )
    try:
        await tool.browser_control(action="start")
        result = json.loads(
            await tool.browser_control(
                action="act",
                request={"kind": "evaluate", "fn": _WEBRTC_STUN_PROBE_JS % transport.get_extra_info("sockname")[1]},
            ),
        )
        assert result["result"] == "gathered"
        assert recorder.datagrams == []
    finally:
        transport.close()
        await tool.aclose()


async def _socks_connect_status(proxy: BrowserDestinationProxy, host: str, port: int) -> int:
    """Return the SOCKS5 reply code for one CONNECT through a browser destination relay."""
    _reader, writer, status = await socks5_connect(proxy.endpoint, host, port, literal=True)
    writer.close()
    await writer.wait_closed()
    return status


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.parametrize("allow_private_networks", [False, True])
async def test_host_browser_launches_through_connect_time_destination_proxy(
    allow_private_networks: bool,
    loopback_service: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Primary Chromium dials every TCP destination through the relay that applies the tool's policy."""
    _clear_proxy_env(monkeypatch)
    port, _hits = loopback_service
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths, allow_private_networks=allow_private_networks)
    launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext(pages=[]))

    state = await tool._ensure_profile("mindroom")
    try:
        proxy = state.destination_proxy
        assert proxy is not None
        assert launch_kwargs["proxy"] == {"server": proxy.endpoint, "bypass": "<-loopback>"}
        assert (await _socks_connect_status(proxy, "127.0.0.1", port) == 0) is allow_private_networks
        assert await _socks_connect_status(proxy, "169.254.169.254", 80) != 0
    finally:
        await tool.aclose()
    with pytest.raises(ConnectionRefusedError):
        await asyncio.open_connection("127.0.0.1", urlsplit(proxy.endpoint).port)


@pytest.mark.asyncio
async def test_host_browser_keeps_configured_upstream_proxy_for_every_destination(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An operator egress proxy sits behind the relay, which stays Chromium's only proxy, loopback included."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:3128")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext(pages=[]))

    state = await tool._ensure_profile("mindroom")
    try:
        relay = state.destination_proxy
        assert relay is not None
        assert launch_kwargs["proxy"] == {"server": relay.endpoint, "bypass": "<-loopback>"}
        upstream = _UpstreamProxy(host="127.0.0.1", port=3128, tls=False)
        assert relay._egress == BrowserEgress(http=upstream, https=upstream)
    finally:
        await tool.aclose()


class _LocalForwardingProxy:
    """An upstream HTTP proxy that resolves names itself, the way a local forwarding proxy reaches internal services.

    It forwards CONNECT tunnels and absolute-form requests for ``internal_names`` to the loopback service and
    refuses everything else.
    """

    def __init__(self, loopback_port: int, internal_names: frozenset[str]) -> None:
        self.requests: list[bytes] = []
        self._loopback_port = loopback_port
        self._internal_names = internal_names
        self._server: asyncio.Server | None = None

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def close(self) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with suppress(ConnectionError, asyncio.IncompleteReadError, OSError):
            head = await reader.readuntil(b"\r\n\r\n")
            request_line = head.split(b"\r\n", 1)[0]
            self.requests.append(request_line)
            method, target, _version = request_line.decode("ascii").split(" ", 2)
            authority = target if method == "CONNECT" else urlsplit(target).netloc
            host = authority.rsplit(":", 1)[0].strip("[]")
            if host in self._internal_names:
                remote_reader, remote_writer = await asyncio.open_connection("127.0.0.1", self._loopback_port)
                if method == "CONNECT":
                    writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                else:
                    path = urlsplit(target).path or "/"
                    remote_writer.write(head.replace(target.encode(), path.encode(), 1))
                await asyncio.gather(_pipe(reader, remote_writer), _pipe(remote_reader, writer))
            else:
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                await writer.drain()
        writer.close()


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    with suppress(ConnectionError, OSError):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        writer.write_eof()


@pytest.mark.asyncio(loop_scope="module")
async def test_egress_proxy_cannot_rebind_a_validated_hostname_to_loopback(
    loopback_service: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The primary tunnels to the address it validated, so a proxy resolving the name itself reaches nothing internal."""
    tool = _headless_real_browser("unbound", monkeypatch, tmp_path)
    port, hits = loopback_service
    real_getaddrinfo = socket.getaddrinfo

    def public_getaddrinfo(
        host: str | bytes | None,
        service: str | bytes | int | None,
        *args: int,
        **kwargs: int,
    ) -> object:
        if host != _REBINDING_HOST:
            return real_getaddrinfo(host, service, *args, **kwargs)
        # MindRoom's lookups see a public answer; only the forwarding proxy's own lookup would see loopback.
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", service))]

    monkeypatch.setattr(socket, "getaddrinfo", public_getaddrinfo)
    forwarder = _LocalForwardingProxy(port, frozenset({_REBINDING_HOST}))
    monkeypatch.setenv("ALL_PROXY", await forwarder.start())
    try:
        with pytest.raises(RuntimeError, match=_PROXY_FAILURE_HINTED):
            await tool.browser_control(action="open", targetUrl=f"http://{_REBINDING_HOST}:{port}/secret")
        assert hits == []
        # Chromium's own background connections share the proxy; the page's tunnels name only the pinned address.
        page_requests = [request for request in forwarder.requests if f":{port} ".encode() in request]
        assert page_requests
        assert all(request.startswith(f"CONNECT 93.184.216.34:{port} ".encode()) for request in page_requests)
        assert not any(_REBINDING_HOST.encode() in request for request in forwarder.requests)
    finally:
        await tool.aclose()
        await forwarder.close()


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.usefixtures("reuse_chromium_profiles")
async def test_page_websocket_to_loopback_is_refused_beside_an_egress_proxy(
    loopback_service: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Loopback goes through the relay, so an egress proxy never tunnels a page's WebSocket to its own loopback."""
    tool = _headless_real_browser("unbound", monkeypatch, tmp_path)
    port, hits = loopback_service
    forwarder = _LocalForwardingProxy(port, frozenset({"127.0.0.1", "localhost"}))
    monkeypatch.setenv("ALL_PROXY", await forwarder.start())
    try:
        await tool.browser_control(action="start")
        result = json.loads(
            await tool.browser_control(action="act", request={"kind": "evaluate", "fn": _WEBSOCKET_PROBE_JS % port}),
        )
        assert result["result"] == "error"
        assert hits == []
        assert not any(b"127.0.0.1" in request for request in forwarder.requests)
    finally:
        await tool.aclose()
        await forwarder.close()


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.usefixtures("reuse_chromium_profiles")
async def test_primary_browser_uses_scheme_proxies_beside_an_unused_socks_all_proxy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Proxy clients such as Clash export http(s)_proxy plus a SOCKS all_proxy; curl precedence never uses the latter."""
    tool = _headless_real_browser("unbound", monkeypatch, tmp_path)
    clash = SquidLikeUpstream()
    upstream = await clash.start()
    monkeypatch.setenv("http_proxy", upstream)
    monkeypatch.setenv("https_proxy", upstream)
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:7891")
    try:
        result = json.loads(await tool.browser_control(action="open", targetUrl="http://8.8.8.8/clash"))
        assert result["title"] == "Via egress proxy"
        assert b"CONNECT 8.8.8.8:80 HTTP/1.1" in clash.requests
    finally:
        await tool.aclose()
        await clash.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("binding", ["unbound", "runner"])
async def test_per_scheme_proxies_are_chained_only_outside_sandbox_runners(
    binding: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The primary chains each scheme's proxy behind the relay, while a runner refuses to guess its egress route."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTP_PROXY", "http://one:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://two:3128")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"} if binding == "runner" else {},
    )
    tool = BrowserTools(runtime_paths)
    launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext(pages=[]))
    try:
        if binding == "runner":
            with pytest.raises(ValueError, match="cannot choose one egress proxy"):
                await tool._ensure_profile("mindroom")
            assert not launch_kwargs
        else:
            state = await tool._ensure_profile("mindroom")
            relay = state.destination_proxy
            assert relay is not None
            assert launch_kwargs["proxy"] == {"server": relay.endpoint, "bypass": "<-loopback>"}
            assert relay._egress == BrowserEgress(
                http=_UpstreamProxy(host="one", port=3128, tls=False),
                https=_UpstreamProxy(host="two", port=3128, tls=False),
            )
    finally:
        await tool.aclose()


@pytest.mark.asyncio(loop_scope="module")
@pytest.mark.usefixtures("reuse_chromium_profiles")
async def test_private_network_browser_reaches_loopback_directly_beside_an_egress_proxy(
    loopback_service: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A trusted private-network browser keeps loopback and NO_PROXY hosts off the operator's egress proxy."""
    executable = _chromium_executable()
    _clear_proxy_env(monkeypatch)
    port, hits = loopback_service
    proxied: list[bytes] = []

    async def upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        with suppress(ConnectionError, asyncio.IncompleteReadError):
            proxied.append(await reader.readuntil(b"\r\n\r\n"))
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
        writer.close()

    proxy = await asyncio.start_server(upstream, "127.0.0.1", 0)
    monkeypatch.setenv("ALL_PROXY", f"http://127.0.0.1:{proxy.sockets[0].getsockname()[1]}")
    monkeypatch.setenv("NO_PROXY", "internal.example")
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": executable},
    )
    tool = BrowserTools(paths, allow_private_networks=True)
    try:
        result = json.loads(await tool.browser_control(action="open", targetUrl=f"http://127.0.0.1:{port}/app"))
        assert result["title"] == "Internal service"
        assert hits == ["/app"]
        # Chromium's own background requests still use the proxy; the loopback page never does.
        assert not any(b"127.0.0.1" in request or b"/app" in request for request in proxied)
    finally:
        await tool.aclose()
        proxy.close()
        await proxy.wait_closed()


def _recording_validation(threads: list[str]) -> Callable[..., str]:
    def validate(url: str, **_kwargs: object) -> str:
        threads.append(threading.current_thread().name)
        return url

    return validate


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["open", "navigate"])
async def test_host_url_validation_resolves_hostnames_off_event_loop(
    action: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Requester-chosen hostnames resolve in a worker thread, never on the shared event loop."""
    threads: list[str] = []
    monkeypatch.setattr(
        "mindroom.custom_tools.browser.validate_server_fetch_url",
        _recording_validation(threads),
    )
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    monkeypatch.setattr(tool, "_open_tab", AsyncMock(return_value={"status": "ok"}))
    monkeypatch.setattr(tool, "_navigate", AsyncMock(return_value={"status": "ok"}))

    await tool.browser_control(action=action, targetUrl="https://slow-dns.example")

    # Requester-chosen hostnames resolve on threads page traffic cannot occupy, never on the loop.
    assert len(threads) == 1
    assert threads[0].startswith("mindroom-browser-url")


@pytest.mark.asyncio
async def test_desktop_url_validation_resolves_hostnames_off_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Desktop open validation also resolves requester-chosen hostnames off the event loop."""
    threads: list[str] = []
    monkeypatch.setattr(
        "mindroom.custom_tools.browser.validate_server_fetch_url",
        _recording_validation(threads),
    )
    request = AsyncMock(
        return_value=DesktopResponse(request_id="open", session_id="session", ok=True, result={"action": "open"}),
    )
    tool = _desktop_browser(monkeypatch, request)

    await tool.browser_control(action="open", targetUrl="https://slow-dns.example")

    # Requester-chosen hostnames resolve on threads page traffic cannot occupy, never on the loop.
    assert len(threads) == 1
    assert threads[0].startswith("mindroom-browser-url")
    assert request.await_args.args[1].parameters["browser_parameters"] == {"targetUrl": "https://slow-dns.example"}


@pytest.mark.asyncio
async def test_ensure_profile_clears_dead_lock_before_launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The action browser retains conservative recovery at its launch boundary."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    profile = runtime_paths.storage_root / "browser-profiles" / "mindroom"
    profile.mkdir(parents=True)
    lock = profile / "SingletonLock"
    lock.symlink_to("old-worker-999999999")
    cookies = profile / "Cookies"
    cookies.write_bytes(b"saved-login")
    context = _FakeContext(pages=[])
    _launch_kwargs, playwright = _install_fake_persistent_playwright(monkeypatch, context=context)

    async def launch(**kwargs: object) -> _FakeContext:
        assert kwargs["user_data_dir"] == str(profile)
        assert not lock.is_symlink()
        assert cookies.read_bytes() == b"saved-login"
        return context

    monkeypatch.setattr(playwright.chromium, "launch_persistent_context", launch)
    tool = BrowserTools(runtime_paths)
    await tool._ensure_profile("mindroom")
    assert cookies.read_bytes() == b"saved-login"


@pytest.mark.asyncio
async def test_ensure_profile_uses_runtime_browser_executable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser startup should honor the executable configured in the explicit runtime."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": "/opt/custom-browser"},
    )
    tool = BrowserTools(runtime_paths)
    context = _FakeContext(pages=[])
    launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=context)

    state = await tool._ensure_profile("mindroom")

    assert launch_kwargs["headless"] is True
    assert launch_kwargs["service_workers"] == "block"
    assert launch_kwargs["user_data_dir"] == str(runtime_paths.storage_root / "browser-profiles" / "mindroom")
    assert launch_kwargs["viewport"] == {"height": 720, "width": 1280}
    assert launch_kwargs["executable_path"] == "/opt/custom-browser"
    context.new_page.assert_awaited_once_with()
    assert state.active_target_id is not None


@pytest.mark.asyncio
async def test_ensure_profile_installs_server_fetch_route(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser contexts should validate every routed network request URL."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    context = _FakeContext(pages=[])
    _install_fake_persistent_playwright(monkeypatch, context=context)

    await tool._ensure_profile("mindroom")

    context.route.assert_awaited_once()
    route_pattern, route_handler = context.route.await_args.args
    assert route_pattern == "**/*"
    lookups: list[bool] = []
    original_validate = browser_fetch_guard.validate_browser_fetch_url

    def validate(url: str, **kwargs: bool) -> str:
        lookups.append(kwargs["resolve_hostnames"])
        return original_validate(url, **kwargs)

    monkeypatch.setattr(browser_fetch_guard, "validate_browser_fetch_url", validate)

    unsafe_route = SimpleNamespace(
        request=SimpleNamespace(url="http://127.0.0.1/admin"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(unsafe_route)

    unsafe_route.abort.assert_awaited_once_with("blockedbyclient")
    unsafe_route.continue_.assert_not_called()
    assert lookups == [False]

    malformed_route = SimpleNamespace(
        request=SimpleNamespace(url="http://[::1"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(malformed_route)

    malformed_route.abort.assert_awaited_once_with("blockedbyclient")
    malformed_route.continue_.assert_not_called()
    # The relay validates every dialed address, so page requests never wait on a DNS lookup here.
    assert lookups == [False, False]


@pytest.mark.asyncio
async def test_ensure_profile_route_allows_browser_internal_urls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser routing should not block browser-internal non-network URLs."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    context = _FakeContext(pages=[])
    _install_fake_persistent_playwright(monkeypatch, context=context)

    await tool._ensure_profile("mindroom")

    route_handler = context.route.await_args.args[1]
    for internal_url in ("about:blank", "blob:https://example.com/blob-id", "data:text/html,hello"):
        route = SimpleNamespace(
            request=SimpleNamespace(url=internal_url),
            abort=AsyncMock(),
            continue_=AsyncMock(),
        )
        await route_handler(route)

        route.continue_.assert_awaited_once_with()
        route.abort.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_profile_route_allows_private_urls_when_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Browser route guard should apply the local-network opt-in to subresources."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths, allow_private_networks=True)
    context = _FakeContext(pages=[])
    _install_fake_persistent_playwright(monkeypatch, context=context)

    await tool._ensure_profile("mindroom")

    route_handler = context.route.await_args.args[1]
    local_route = SimpleNamespace(
        request=SimpleNamespace(url="http://localhost:5173/assets/app.js"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(local_route)

    local_route.continue_.assert_awaited_once_with()
    local_route.abort.assert_not_called()

    metadata_route = SimpleNamespace(
        request=SimpleNamespace(url="http://169.254.169.254/latest/meta-data/"),
        abort=AsyncMock(),
        continue_=AsyncMock(),
    )
    await route_handler(metadata_route)

    metadata_route.abort.assert_awaited_once_with("blockedbyclient")
    metadata_route.continue_.assert_not_called()


@pytest.mark.asyncio
async def test_ensure_profile_creates_user_data_dir_on_disk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Profile startup should create the persistent user-data directory eagerly."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    context = _FakeContext(pages=[])
    launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=context)

    await tool._ensure_profile("mindroom")

    user_data_dir = Path(str(launch_kwargs["user_data_dir"]))
    assert user_data_dir.is_dir()
    assert stat.S_IMODE(user_data_dir.stat().st_mode) == 0o700


@pytest.mark.asyncio
async def test_ensure_profile_rewrites_playwright_browser_revision_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Playwright binary revision mismatches should produce actionable MindRoom guidance."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    playwright_message = (
        "Executable doesn't exist at "
        "/home/alice/.cache/ms-playwright/chromium_headless_shell-1208/chrome-linux/headless_shell\n"
        "╔════════════════════════════════════════════════════════════╗\n"
        "║ Looks like Playwright was just installed or updated.       ║\n"
        "║ Please run the following command to download new browsers: ║\n"
        "║                                                            ║\n"
        "║     playwright install                                     ║\n"
        "╚════════════════════════════════════════════════════════════╝"
    )

    _launch_kwargs, playwright = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext())
    monkeypatch.setattr(
        playwright.chromium,
        "launch_persistent_context",
        AsyncMock(side_effect=PlaywrightError(playwright_message)),
    )

    with pytest.raises(RuntimeError) as exc_info:
        await tool._ensure_profile("mindroom")

    message = str(exc_info.value)
    assert "chromium_headless_shell-1208" in message
    assert "uv run playwright install chromium" in message
    assert "Looks like Playwright was just installed or updated" not in message
    playwright.stop.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_ensure_profile_uses_storage_root_browser_profiles_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Persistent profiles should live under the runtime storage root."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "custom-storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    context = _FakeContext(pages=[])
    launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=context)

    await tool._ensure_profile("chrome")

    assert launch_kwargs["user_data_dir"] == str(runtime_paths.storage_root / "browser-profiles" / "chrome")


def _matrix_identity(agent_name: str, requester_id: str) -> ToolExecutionIdentity:
    return ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="!room:example.org",
    )


@pytest.mark.asyncio
async def test_agent_browser_profiles_live_in_each_agent_state_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Signed-in host browser state never crosses agents or the requesters of a private agent."""
    _clear_proxy_env(monkeypatch)
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "research": {"display_name": "Research", "role": "Browse", "tools": ["browser"]},
                "writer": {"display_name": "Writer", "role": "Browse", "tools": ["browser"]},
                "assistant": {
                    "display_name": "Assistant",
                    "role": "Browse",
                    "tools": ["browser"],
                    "private": {"per": "user"},
                },
            },
        },
        runtime_paths,
    )
    profile_dirs: set[Path] = set()
    for agent_name, requester_id in [
        ("research", "@alice:example.org"),
        ("writer", "@alice:example.org"),
        ("assistant", "@alice:example.org"),
        ("assistant", "@bob:example.org"),
    ]:
        identity = _matrix_identity(agent_name, requester_id)
        agent_runtime = resolve_agent_runtime(
            agent_name,
            config,
            runtime_paths,
            execution_identity=identity,
            create=True,
        )
        toolkit = build_agent_toolkit(
            "browser",
            agent_tools=resolve_agent_tools(config, agent_name, builtin_tool_registry()),
            placement=tool_placement(runtime_paths, builtin_tool_registry()),
            runtime_paths=runtime_paths,
            agent_runtime=agent_runtime,
            execution_identity=identity,
        )
        assert isinstance(toolkit, BrowserTools)
        launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext(pages=[]))
        await toolkit._ensure_profile("mindroom")
        await toolkit.aclose()
        profile_dir = Path(str(launch_kwargs["user_data_dir"]))
        assert profile_dir == agent_runtime.state_root / "browser-profiles" / "mindroom"
        profile_dirs.add(profile_dir)

    assert len(profile_dirs) == 4
    assert not (runtime_paths.storage_root / "browser-profiles").exists()


def test_agent_browser_artifacts_are_uploadable_only_by_their_agent(tmp_path: Path) -> None:
    """Screenshots and PDFs stay in the agent state root, so other agents and private requesters cannot upload them."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "research": {"display_name": "Research", "role": "Browse", "tools": ["browser"]},
                "writer": {"display_name": "Writer", "role": "Browse", "tools": ["browser"]},
                "assistant": {
                    "display_name": "Assistant",
                    "role": "Browse",
                    "tools": ["browser"],
                    "private": {"per": "user"},
                },
            },
        },
        runtime_paths,
    )
    artifacts: list[tuple[BrowserTools, Path]] = []
    for agent_name, requester_id in [
        ("research", "@alice:example.org"),
        ("writer", "@alice:example.org"),
        ("assistant", "@alice:example.org"),
        ("assistant", "@bob:example.org"),
    ]:
        identity = _matrix_identity(agent_name, requester_id)
        agent_runtime = resolve_agent_runtime(
            agent_name,
            config,
            runtime_paths,
            execution_identity=identity,
            create=True,
        )
        toolkit = build_agent_toolkit(
            "browser",
            agent_tools=resolve_agent_tools(config, agent_name, builtin_tool_registry()),
            placement=tool_placement(runtime_paths, builtin_tool_registry()),
            runtime_paths=runtime_paths,
            agent_runtime=agent_runtime,
            execution_identity=identity,
        )
        assert isinstance(toolkit, BrowserTools)
        artifact = toolkit._next_output_path("png")
        toolkit._publish_browser_artifact(artifact, PNG_BYTES)
        assert artifact.parent == agent_runtime.state_root / "browser"
        artifacts.append((toolkit, artifact))

    for owner, artifact in artifacts:
        for toolkit, _own_artifact in artifacts:
            if toolkit is owner:
                assert toolkit._resolve_upload_path(str(artifact)).display_path == str(artifact)
            else:
                with pytest.raises(ValueError, match="agent workspace"):
                    toolkit._resolve_upload_path(str(artifact))
    assert not (runtime_paths.storage_root / "browser").exists()


@pytest.mark.asyncio
async def test_invalid_profile_name_is_rejected_before_browser_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A profile name that would escape the profile root never starts Playwright or Chromium."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    monkeypatch.setattr(
        "mindroom.custom_tools.browser.async_playwright",
        MagicMock(side_effect=AssertionError("Playwright must not start")),
    )

    with pytest.raises(ValueError, match="must not start with a dot"):
        await tool.browser_control(action="start", profile="..")

    assert not (runtime_paths.storage_root / "browser-profiles").exists()
    assert not (runtime_paths.storage_root / "Default").exists()


@pytest.mark.asyncio
async def test_ensure_profile_rehydrates_existing_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Persistent startup should register all restored pages and focus the first one."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    page_one = _FakePage()
    page_two = _FakePage()
    context = _FakeContext(pages=[page_one, page_two])
    _launch_kwargs, _playwright = _install_fake_persistent_playwright(monkeypatch, context=context)
    register_tab = MagicMock(side_effect=["tab-1", "tab-2"])
    monkeypatch.setattr(tool, "_register_tab", register_tab)

    state = await tool._ensure_profile("mindroom")

    assert register_tab.call_args_list == [
        ((state, page_one),),
        ((state, page_two),),
    ]
    context.new_page.assert_not_awaited()
    assert state.active_target_id == "tab-1"


@pytest.mark.asyncio
async def test_stop_profile_closes_context_only() -> None:
    """Stopping one profile should close the context and Playwright runtime only."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    context = SimpleNamespace(close=AsyncMock())
    playwright = SimpleNamespace(stop=AsyncMock())
    tool._session.profiles["mindroom"] = _BrowserProfileState(
        playwright=playwright,
        context=context,
        launch_settings=UNCOMPARED_LAUNCH_SETTINGS,
    )

    await tool._stop_profile("mindroom")

    context.close.assert_awaited_once_with()
    playwright.stop.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_stop_profile_holds_lock_through_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Restarting a profile should wait for shutdown to finish before relaunching Chromium."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = BrowserTools(runtime_paths)
    shutdown_started = asyncio.Event()
    allow_shutdown = asyncio.Event()
    launch_started = asyncio.Event()
    events: list[str] = []

    async def close_context() -> None:
        events.append("close-start")
        shutdown_started.set()
        await allow_shutdown.wait()
        events.append("close-end")

    async def stop_playwright() -> None:
        events.append("stop")

    old_context = _FakeContext(pages=[_FakePage()])
    old_context.close = AsyncMock(side_effect=close_context)
    old_playwright = SimpleNamespace(stop=AsyncMock(side_effect=stop_playwright))
    tool._session.profiles["mindroom"] = _BrowserProfileState(
        playwright=old_playwright,
        context=old_context,
        launch_settings=UNCOMPARED_LAUNCH_SETTINGS,
    )

    new_context = _FakeContext(pages=[_FakePage()])

    class _FakeChromium:
        async def launch_persistent_context(self, **_kwargs: object) -> _FakeContext:
            events.append("launch")
            launch_started.set()
            return new_context

    class _FakePlaywright:
        def __init__(self) -> None:
            self.chromium = _FakeChromium()
            self.stop = AsyncMock()

    class _FakePlaywrightStarter:
        async def start(self) -> _FakePlaywright:
            return _FakePlaywright()

    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: _FakePlaywrightStarter())

    stop_task = asyncio.create_task(tool._stop_profile("mindroom"))
    await shutdown_started.wait()

    ensure_task = asyncio.create_task(tool._ensure_profile("mindroom"))
    await asyncio.sleep(0)

    assert not launch_started.is_set()
    assert not ensure_task.done()
    assert events == ["close-start"]

    allow_shutdown.set()
    await stop_task
    await ensure_task

    assert events == ["close-start", "close-end", "stop", "launch"]


@pytest.mark.asyncio
async def test_screenshot_selector_uses_locator_screenshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Selector screenshots should keep using Playwright locator captures."""
    tool = BrowserTools(TEST_RUNTIME_PATHS, output_dir=tmp_path)
    mock_state = object()
    page_screenshot = AsyncMock(return_value=PNG_BYTES)
    element_screenshot = AsyncMock(return_value=PNG_BYTES)
    locator = MagicMock(return_value=SimpleNamespace(first=SimpleNamespace(screenshot=element_screenshot)))
    page: Any = SimpleNamespace(locator=locator, screenshot=page_screenshot)
    tab = _BrowserTabState(target_id="tab-1", page=page, refs={"e1": "#timeline"})

    monkeypatch.setattr(tool, "_running_profile", AsyncMock(return_value=mock_state))
    monkeypatch.setattr(tool, "_resolve_read_tab", MagicMock(return_value=("tab-1", tab)))

    payload, image_bytes = await tool._screenshot(
        profile_name="mindroom",
        target_id=None,
        full_page=True,
        ref="e1",
        element=None,
        image_type=None,
    )

    locator.assert_called_once_with("#timeline")
    element_screenshot.assert_awaited_once()
    page_screenshot.assert_not_awaited()
    assert payload["selector"] == "#timeline"
    assert image_bytes == PNG_BYTES


@pytest.mark.asyncio
async def test_host_screenshot_returns_inline_image_and_retains_saved_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A normal host capture is visible to the model and remains available by path."""
    tool = BrowserTools(TEST_RUNTIME_PATHS, output_dir=tmp_path)
    mock_state = object()

    async def capture(**kwargs: object) -> bytes:
        assert "path" not in kwargs
        return PNG_BYTES

    page = SimpleNamespace(screenshot=AsyncMock(side_effect=capture))
    tab = _BrowserTabState(target_id="tab-1", page=page)
    read_saved_bytes = Path.read_bytes
    monkeypatch.setattr(tool, "_running_profile", AsyncMock(return_value=mock_state))
    monkeypatch.setattr(tool, "_resolve_read_tab", MagicMock(return_value=("tab-1", tab)))
    monkeypatch.setattr(Path, "read_bytes", MagicMock(side_effect=AssertionError("screenshot path was reread")))

    result = await tool.browser_read(action="screenshot")

    assert not isinstance(result, str)
    assert result.images
    assert result.images[0].content == PNG_BYTES
    receipt = json.loads(result.content)
    assert receipt["action"] == "screenshot"
    assert receipt["view_status"] == "ready"
    saved_path = Path(receipt["path"])
    assert saved_path.parent == tmp_path
    assert await asyncio.to_thread(read_saved_bytes, saved_path) == PNG_BYTES


@pytest.mark.asyncio
async def test_host_screenshot_save_only_returns_existing_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An explicit save-only capture keeps the prior path-only result contract."""
    tool = BrowserTools(TEST_RUNTIME_PATHS, output_dir=tmp_path)
    mock_state = object()

    async def capture(**kwargs: object) -> bytes:
        assert "path" not in kwargs
        return PNG_BYTES

    page = SimpleNamespace(screenshot=AsyncMock(side_effect=capture))
    tab = _BrowserTabState(target_id="tab-1", page=page)
    monkeypatch.setattr(tool, "_running_profile", AsyncMock(return_value=mock_state))
    monkeypatch.setattr(tool, "_resolve_read_tab", MagicMock(return_value=("tab-1", tab)))

    result = await tool.browser_read(action="screenshot", saveOnly=True)

    assert isinstance(result, str)
    receipt = json.loads(result)
    assert receipt["action"] == "screenshot"
    assert Path(receipt["path"]).read_bytes() == PNG_BYTES
    assert "view_status" not in receipt


@pytest.mark.asyncio
async def test_browser_save_only_is_boolean_and_screenshot_specific() -> None:
    """The opt-out cannot silently affect other actions or accept a value that is not a boolean."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)

    with pytest.raises(ValidationError, match="saveOnly"):
        await toolkit_offers(tool, "browser_read").entrypoint(action="screenshot", saveOnly="maybe")
    with pytest.raises(ValueError, match="only supported for action=screenshot"):
        await tool.browser_read(action="tabs", saveOnly=True)


@pytest.mark.asyncio
async def test_browser_save_only_rejects_transient_desktop_capture() -> None:
    """Desktop save-only cannot claim a retained artifact when no local path exists."""
    tool = BrowserTools(
        TEST_RUNTIME_PATHS,
        device_user_id="@desktop:example.org",
        device_id="DESKTOP",
        device_ed25519="fingerprint",
    )

    with pytest.raises(ValueError, match="saveOnly requires target=host"):
        await tool.browser_read(action="screenshot", target="desktop", saveOnly=True)


@pytest.mark.asyncio
async def test_worker_display_rejects_desktop_routing_and_binds_outputs(tmp_path: Path) -> None:
    """A managed computer must never escape to another browser target or workspace."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    workspace = tmp_path / "workspace"
    browser.bind_worker_display(":99", workspace)
    with pytest.raises(ValueError, match="desktop"):
        await browser.browser_read("tabs", target="desktop")
    assert browser._resolve_output_dir() == workspace / "browser"
    await browser.aclose()


def test_worker_display_rejects_output_outside_prepared_workspace(tmp_path: Path) -> None:
    """Authored output paths cannot escape the prepared worker workspace."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths, output_dir=tmp_path / "other")
    with pytest.raises(ValueError, match="workspace"):
        browser.bind_worker_display(":99", tmp_path / "workspace")


@pytest.mark.asyncio
async def test_worker_download_survives_browser_stop(tmp_path: Path) -> None:
    """Download copies live in the prepared workspace after browser context cleanup."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    workspace = tmp_path / "workspace"
    browser.bind_worker_display(":99", workspace)

    staging = tmp_path / "playwright-staging"
    staging.write_bytes(b"download bytes")

    class Download:
        """Expose a completed file owned by Playwright until context cleanup."""

        suggested_filename = "../../document.txt"

        async def path(self) -> Path:
            """Return Playwright's completed private download."""
            return staging

    await browser._save_worker_download(cast("PlaywrightDownload", Download()))
    await browser.aclose()
    saved = list((workspace / "browser").iterdir())
    assert len(saved) == 1
    assert saved[0].name.endswith("-document.txt")
    assert saved[0].read_text() == "download bytes"


@pytest.mark.asyncio
@pytest.mark.parametrize("executable", [None, "/opt/operator-browser"])
async def test_worker_browser_launch_uses_private_display_and_persistent_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    executable: str | None,
) -> None:
    """Managed launches use headed Chromium without mutating the parent display environment."""
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "state",
        process_env={"BROWSER_EXECUTABLE_PATH": executable} if executable else {},
    )
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", tmp_path / "workspace")
    monkeypatch.setenv("DISPLAY", ":42")
    launch, _ = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext())
    await browser._ensure_profile("mindroom")
    assert launch["headless"] is False
    assert launch["executable_path"] == (executable or "/opt/mindroom-browser-mcp/chromium")
    assert launch["chromium_sandbox"] is True
    assert launch["env"]["DISPLAY"] == ":99"
    assert os.environ["DISPLAY"] == ":42"
    assert Path(str(launch["user_data_dir"])) == tmp_path / "state" / "browser-profiles" / "mindroom"
    assert "downloads_path" not in launch
    await browser.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [True, False])
async def test_browser_launch_gives_chromium_a_temp_dir_its_singleton_socket_fits_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    managed: bool,
) -> None:
    """Chromium's singleton socket path must fit the 107-byte Unix socket limit."""
    long_tmpdir = "/state/workers/v1_default_user_agent_@someone_example.org_mind-0123456789abcdef/cache/tmp"
    monkeypatch.setenv("TMPDIR", long_tmpdir)
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    if managed:
        browser.bind_worker_display(":99", tmp_path / "workspace")
    launch, _ = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext())

    await browser._ensure_profile("mindroom")

    assert launch["env"]["TMPDIR"] == "/tmp"  # noqa: S108
    assert os.environ["TMPDIR"] == long_tmpdir
    await browser.aclose()


@pytest.mark.asyncio
async def test_browser_launch_keeps_a_temp_dir_that_already_fits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short inherited TMPDIR is left to Chromium as it is."""
    monkeypatch.setenv("TMPDIR", "/var/tmp")  # noqa: S108
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    launch, _ = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext())

    await browser._ensure_profile("mindroom")

    assert "env" not in launch
    await browser.aclose()


@pytest.mark.asyncio
async def test_worker_browser_sandbox_failure_does_not_retry_without_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker browser launch must fail closed after one sandboxed attempt."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", tmp_path / "workspace")
    sandbox_error = "No usable sandbox"
    _launch_kwargs, playwright = _install_fake_persistent_playwright(monkeypatch, context=_FakeContext())
    launch = AsyncMock(side_effect=PlaywrightError(sandbox_error))
    monkeypatch.setattr(playwright.chromium, "launch_persistent_context", launch)

    with pytest.raises(PlaywrightError, match=sandbox_error):
        await browser._ensure_profile("mindroom")

    launch.assert_awaited_once()
    assert launch.await_args.kwargs["chromium_sandbox"] is True
    playwright.stop.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("action", ["focus", "navigate"])
async def test_selected_worker_tab_is_visible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    managed: bool,
    action: str,
) -> None:
    """Selecting an existing headed tab must change the visible native page."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    if managed:
        browser.bind_worker_display(":99", tmp_path / "workspace")
    adapter = LifecycleBrowser()
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    try:
        opened = json.loads(await browser.browser_control("open", targetUrl="https://example.org"))
        fixture_page = adapter.pages[-1]
        fixture_page.foreground = False
        adapter.add_native_page("chrome://newtab")

        selected = json.loads(
            await browser.browser_control(
                action,
                targetId=opened["targetId"],
                targetUrl="https://example.org/selected",
            ),
        )

        assert selected["targetId"] == opened["targetId"]
        assert fixture_page.foreground is managed
    finally:
        await browser.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["driver_start", "launch", "route", "new_page"])
async def test_worker_cancelled_startup_releases_partial_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Cancellation cannot leave a driver/context outside the persistent owner's cleanup."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", tmp_path / "workspace")
    adapter = LifecycleBrowser(pause_at=phase)
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    runtime = WorkerComputerRuntime(FakeDisplay())

    async def execute() -> object:
        return await browser.browser_control("start")

    task = asyncio.create_task(
        runtime.run_browser_call("binding", lambda _: BrowserSession(execute, browser.aclose), [], {}),
    )
    await asyncio.wait_for(adapter.reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    task.cancel()
    if phase == "driver_start":
        await asyncio.sleep(0)
        adapter.proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await runtime.close()
    assert adapter.live_resources == set()
    assert json.loads(await browser.browser_read("status"))["running"] is False


@pytest.mark.asyncio
async def test_native_tabs_and_tool_tabs_share_targets_and_persistent_download_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tabs opened during takeover become usable agent targets without duplicated event hooks."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    workspace = tmp_path / "workspace"
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", workspace)
    adapter = LifecycleBrowser(initial_pages=True)
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    runtime = WorkerComputerRuntime(FakeDisplay())

    async def execute(**kwargs: object) -> object:
        fn = (
            browser.browser_read
            if kwargs.get("action")
            in {"status", "profiles", "tabs", "snapshot", "screenshot", "console", "help", "actions"}
            else browser.browser_control
        )
        return await fn(**kwargs)

    def factory(_display: str) -> BrowserSession:
        return BrowserSession(execute, browser.aclose)

    await runtime.run_browser_call("binding", factory, [], {"action": "start"})
    generation = runtime.status()["generation"]
    await runtime.attach_stream("viewer", generation)
    await runtime.take_control("viewer")
    native = adapter.add_native_page("https://example.org/native")
    await runtime.release_control("viewer")
    tabs = json.loads(await runtime.run_browser_call("binding", factory, [], {"action": "tabs"}))["tabs"]
    assert len(tabs) == 2
    target = next(tab["targetId"] for tab in tabs if tab["url"] == native.url)
    await runtime.run_browser_call(
        "binding",
        factory,
        [],
        {"action": "navigate", "targetId": target, "targetUrl": "https://example.org/resumed"},
    )
    assert native.url == "https://example.org/resumed"
    opened = json.loads(
        await runtime.run_browser_call(
            "binding",
            factory,
            [],
            {"action": "open", "targetUrl": "https://example.org/tool"},
        ),
    )
    tabs = json.loads(await runtime.run_browser_call("binding", factory, [], {"action": "tabs"}))["tabs"]
    assert len(tabs) == 3
    assert sum(tab["targetId"] == opened["targetId"] for tab in tabs) == 1

    class Download:
        """Native download with an observable file result."""

        suggested_filename = "native.txt"

        async def path(self) -> Path:
            """Return Playwright's private completed download."""
            source = tmp_path / "native-download-staging"
            source.write_text("native download")
            return source

    await native.emit("download", Download())
    await adapter.pages[-1].emit("download", Download())
    await runtime.close()
    saved = list((workspace / "browser").iterdir())
    assert len(saved) == 2
    assert all(path.read_text() == "native download" for path in saved)


@pytest.mark.asyncio
async def test_native_page_creation_during_tab_listing_preserves_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native page events during title reads cannot invalidate an in-flight tab iterator."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", tmp_path / "workspace")
    adapter = LifecycleBrowser(initial_pages=True)
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    await browser.browser_control("start")

    async def title() -> str:
        if len(adapter.pages) == 1:
            adapter.add_native_page("https://example.org/new")
        return "initial page"

    monkeypatch.setattr(adapter.pages[0], "title", title)
    first = json.loads(await browser.browser_read("tabs"))
    second = json.loads(await browser.browser_read("tabs"))
    assert len(first["tabs"]) == 1
    assert len(second["tabs"]) == 2
    await browser.aclose()


@pytest.mark.asyncio
async def test_status_reading_a_frozen_tab_does_not_hold_up_other_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Other calls on the browser go on while status waits for a tab's title."""
    # The title answers only when the test lets it, so its bound must outlast the test's own waits.
    monkeypatch.setattr("mindroom.custom_tools.browser._TAB_TITLE_TIMEOUT_SECONDS", 2 * SETTLE_TIMEOUT_SECONDS)
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    browser = BrowserTools(paths)
    await browser.browser_control("start")
    reading, answer = asyncio.Event(), asyncio.Event()

    async def slow_title() -> str:
        reading.set()
        await answer.wait()
        return "Busy page"

    monkeypatch.setattr(adapters[0].pages[0], "title", slow_title)
    status = asyncio.create_task(browser.browser_read("status"))
    await reading.wait()

    profiles = json.loads(await asyncio.wait_for(browser.browser_read("profiles"), SETTLE_TIMEOUT_SECONDS))

    assert profiles["running_profiles"] == ["mindroom"]
    assert not status.done()
    answer.set()
    assert [tab["title"] for tab in json.loads(await status)["tabs"]] == ["Busy page"]
    await browser.aclose()


@pytest.mark.asyncio
async def test_tab_listings_report_a_crashed_tab_instead_of_failing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tab whose renderer crashed shows as unresponsive, so the model can still list the tabs and close it."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    browser = BrowserTools(paths)
    crashed_id = json.loads(await browser.browser_control("start"))["activeTargetId"]

    async def crashed_title() -> str:
        msg = "Page.title: Target crashed"
        raise PlaywrightError(msg)

    monkeypatch.setattr(adapters[0].pages[0], "title", crashed_title)

    for action in ("status", "tabs"):
        tabs = json.loads(await browser.browser_read(action))["tabs"]
        assert [(tab["targetId"], tab["title"], tab.get("unresponsive")) for tab in tabs] == [(crashed_id, None, True)]
    await browser.aclose()


@pytest.mark.asyncio
async def test_a_tab_frozen_by_its_script_lists_as_unresponsive_and_closes_cleanly(tmp_path: Path) -> None:
    """In a real browser, other tabs keep working beside a frozen one, and closing it logs no error."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "page.html").write_text("<title>Healthy</title>", encoding="utf-8")
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"BROWSER_EXECUTABLE_PATH": _chromium_executable()},
    )
    tool = BrowserTools(paths, tool_output_workspace_root=workspace)
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    async def call(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            fn = (
                tool.browser_read
                if kwargs.get("action")
                in {"status", "profiles", "tabs", "snapshot", "screenshot", "console", "help", "actions"}
                else tool.browser_control
            )
            return json.loads(await fn(**kwargs))

    try:
        frozen_id = (await call(action="start"))["activeTargetId"]
        await call(action="act", request={"kind": "evaluate", "fn": "() => { setTimeout(() => { while (true) {} }); }"})
        healthy_id = (await call(action="open", paths=["page.html"]))["targetId"]

        for action in ("status", "tabs"):
            listed = {
                tab["targetId"]: (tab["title"], tab.get("unresponsive")) for tab in (await call(action=action))["tabs"]
            }
            assert listed == {frozen_id: (None, True), healthy_id: ("Healthy", None)}
        evaluated = await call(action="act", targetId=healthy_id, request={"kind": "evaluate", "fn": "() => 6 * 7"})
        assert evaluated["result"] == 42
        await call(action="close", targetId=frozen_id)
        assert [tab["targetId"] for tab in (await call(action="tabs"))["tabs"]] == [healthy_id]
        gc.collect()
        assert unhandled == []
    finally:
        loop.set_exception_handler(None)
        await tool.aclose()


@pytest.mark.asyncio
async def test_a_tab_whose_open_fails_is_the_current_tab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A tab that failed to load stays current, so close without targetId closes it and not the earlier tab."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    browser = BrowserTools(paths, allow_private_networks=True)
    earlier_id = json.loads(await browser.browser_control("start"))["activeTargetId"]

    async def refused(_page: LifecyclePage, url: str, **_kwargs: object) -> None:
        msg = f"net::ERR_CONNECTION_REFUSED at {url}"
        raise PlaywrightError(msg)

    monkeypatch.setattr(LifecyclePage, "goto", refused)
    with pytest.raises(PlaywrightError, match="ERR_CONNECTION_REFUSED"):
        await browser.browser_control("open", targetUrl="http://127.0.0.1:9/")
    failed_id = json.loads(await browser.browser_read("status"))["activeTargetId"]
    closed = json.loads(await browser.browser_control("close"))

    assert closed["targetId"] == failed_id != earlier_id
    tabs = json.loads(await browser.browser_read("tabs"))
    assert [tab["targetId"] for tab in tabs["tabs"]] == [earlier_id]
    assert not adapters[0].pages[0].closed
    await browser.aclose()


@pytest.mark.asyncio
async def test_a_closed_target_id_is_refused_without_touching_the_open_tab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing a tab again by its ID, or acting on it, fails and leaves the tab still open as it was."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    browser = BrowserTools(paths, allow_private_networks=True)
    kept_id = json.loads(await browser.browser_control("start"))["activeTargetId"]
    closed_id = json.loads(await browser.browser_control("open", targetUrl="http://127.0.0.1:9/"))["targetId"]
    await browser.browser_control("close", targetId=closed_id)

    for action, arguments in (
        ("close", {}),
        ("focus", {}),
        ("navigate", {"targetUrl": "http://127.0.0.1:9/elsewhere"}),
    ):
        with pytest.raises(ValueError, match=f"^tab not found: {closed_id}$"):
            await browser.browser_control(action, targetId=closed_id, **arguments)

    tabs = json.loads(await browser.browser_read("tabs"))
    assert [tab["targetId"] for tab in tabs["tabs"]] == [kept_id]
    kept_page = adapters[0].pages[0]
    assert not kept_page.closed
    assert kept_page.url == "about:blank"
    await browser.aclose()


@pytest.mark.asyncio
async def test_failed_driver_acquisition_closes_manager_owned_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An initial start failure still closes resources acquired by the manager."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    adapter = LifecycleBrowser(fail_start=True)
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    with pytest.raises(RuntimeError, match="Driver startup failed"):
        await browser.browser_control("start")
    await browser.aclose()
    assert adapter.live_resources == set()


@pytest.mark.asyncio
async def test_repeated_start_cancellation_keeps_cleanup_owned_until_runtime_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime close waits for acquisition cleanup even after repeated request cancellation."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", tmp_path / "workspace")
    adapter = LifecycleBrowser(pause_at="driver_start")
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapter)
    runtime = WorkerComputerRuntime(FakeDisplay())

    closing_browser = asyncio.Event()

    async def close_browser() -> None:
        closing_browser.set()
        await browser.aclose()

    async def execute() -> object:
        return await browser.browser_control("start")

    task = asyncio.create_task(
        runtime.run_browser_call("binding", lambda _: BrowserSession(execute, close_browser), [], {}),
    )
    await asyncio.wait_for(adapter.reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    await asyncio.wait_for(closing_browser.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    task.cancel()
    closing = asyncio.create_task(runtime.close())
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(asyncio.shield(closing), timeout=0.05)
    assert not adapter.start_cancelled
    adapter.proceed.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(closing, timeout=SETTLE_TIMEOUT_SECONDS)
    assert adapter.live_resources == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["context_close", "driver_stop"])
@pytest.mark.parametrize("profiles", [1, 2])
@pytest.mark.parametrize("entry", ["aclose", "profile_stop", "runtime_stop", "replacement"])
async def test_established_browser_teardown_survives_repeated_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    profiles: int,
    entry: str,
) -> None:
    """Cancelled teardown drains every owned resource before a later restart."""
    initial_tasks = asyncio.all_tasks()
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    adapters = [LifecycleBrowser() for _ in range(profiles)]
    pending = iter(adapters)
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: next(pending))
    runtime = WorkerComputerRuntime(FakeDisplay())

    async def execute(**kwargs: object) -> object:
        fn = (
            browser.browser_read
            if kwargs.get("action")
            in {"status", "profiles", "tabs", "snapshot", "screenshot", "console", "help", "actions"}
            else browser.browser_control
        )
        return await fn(**kwargs)

    def factory(_display: str) -> BrowserSession:
        return BrowserSession(execute, browser.aclose)

    for index in range(profiles):
        await runtime.run_browser_call("original", factory, [], {"action": "start", "profile": f"p{index}"})
    adapters[0].pause_at = phase
    if entry == "aclose":
        operation = browser.aclose()
    elif entry == "profile_stop":
        operation = browser.browser_control("stop", profile="p0")
    elif entry == "runtime_stop":
        operation = runtime.stop()
    else:
        operation = runtime.run_browser_call("replacement", factory, [], {"action": "status"})
    task = asyncio.create_task(operation)
    await asyncio.wait_for(adapters[0].reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    try:
        for _ in range(3):
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done(), "Caller escaped before owned teardown completed"
        assert adapters[0].live_resources
    finally:
        adapters[0].proceed.set()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.close()
    assert task.cancelled()
    assert all(not adapter.live_resources for adapter in adapters)
    assert not browser._session.profiles
    assert not browser._session.startup_cleanup_tasks
    await runtime.ensure_started()
    await runtime.close()
    assert not runtime.display.healthy()
    assert not (asyncio.all_tasks() - initial_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["context_close", "driver_stop"])
async def test_cancelled_profile_stop_blocks_replacement_until_resources_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A cancelled ordinary stop cannot unlock an occupied persistent profile."""
    initial_tasks = asyncio.all_tasks()
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    old, new = LifecycleBrowser(), LifecycleBrowser()
    pending = iter([old, new])
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: next(pending))
    await browser.browser_control("start")
    old.pause_at = phase
    stopping = asyncio.create_task(browser.browser_control("stop"))
    await asyncio.wait_for(old.reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    restarting = asyncio.create_task(browser.browser_control("start"))
    try:
        for _ in range(3):
            stopping.cancel()
            await asyncio.sleep(0)
        assert not restarting.done()
        assert not new.live_resources, "Replacement acquired resources before old teardown drained"
    finally:
        old.proceed.set()
        await asyncio.gather(stopping, restarting, return_exceptions=True)
        await browser.aclose()
    assert stopping.cancelled()
    assert not old.live_resources
    assert not new.live_resources
    assert not (asyncio.all_tasks() - initial_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["context_close", "driver_stop"])
async def test_browser_cleanup_error_still_drains_other_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """One failing cleanup cannot strand other profiles or forget retry ownership."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    first, second = LifecycleBrowser(), LifecycleBrowser()
    pending = iter([first, second])
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: next(pending))
    for profile in ["first", "second"]:
        await browser.browser_control("start", profile=profile)

    async def fail_cleanup(at: str) -> None:
        if at == phase:
            msg = "cleanup failed"
            raise RuntimeError(msg)

    monkeypatch.setattr(first, "checkpoint", fail_cleanup)
    try:
        with pytest.raises(ExceptionGroup, match="browser profiles"):
            await browser.aclose()
        assert not second.live_resources
        assert "first" in browser._session.profiles
    finally:
        monkeypatch.undo()
        await browser.aclose()
    assert not first.live_resources
    assert not browser._session.profiles


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["context_close", "driver_stop"])
async def test_failed_profile_teardown_blocks_reuse_and_retries_before_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Ordinary operations never reuse an invalid context or overlap retained cleanup ownership."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    old, new = LifecycleBrowser(), LifecycleBrowser()
    pending = iter([old, new])
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: next(pending))
    await browser.browser_control("start")
    checkpoint = old.checkpoint

    async def fail_cleanup(at: str) -> None:
        if at == phase:
            message = "cleanup failed"
            raise RuntimeError(message)

    old.checkpoint = fail_cleanup
    try:
        with pytest.raises(RuntimeError, match="cleanup failed"):
            await browser.browser_control("stop")
        assert old.live_resources
        with pytest.raises(RuntimeError, match="cleanup failed"):
            await browser.browser_control("start")
        assert not new.live_resources
        assert json.loads(await browser.browser_read("status"))["running"] is False
        assert json.loads(await browser.browser_read("profiles"))["running_profiles"] == []
        old.checkpoint = checkpoint
        old.pause_at = phase
        restarting = asyncio.create_task(browser.browser_control("start"))
        await asyncio.wait_for(old.reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        replacement = asyncio.create_task(browser.browser_control("start"))
        try:
            for _ in range(3):
                restarting.cancel()
                await asyncio.sleep(0)
            assert not restarting.done()
            assert not replacement.done()
            assert not new.live_resources
        finally:
            old.proceed.set()
            await asyncio.gather(restarting, replacement, return_exceptions=True)
        assert restarting.cancelled()
        assert not old.live_resources
        assert new.live_resources == {"driver", "context"}
        assert json.loads(await browser.browser_read("status"))["running"] is True
    finally:
        old.checkpoint = checkpoint
        old.proceed.set()
        await browser.aclose()
    assert not old.live_resources
    assert not new.live_resources


def _browser_per_start(monkeypatch: pytest.MonkeyPatch) -> list[LifecycleBrowser]:
    """Give each browser start its own Playwright adapter and return the adapters in start order."""
    adapters: list[LifecycleBrowser] = []

    def start() -> LifecycleBrowser:
        adapters.append(LifecycleBrowser())
        return adapters[-1]

    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", start)
    return adapters


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["same", "linked"])
async def test_primary_toolkits_on_one_profile_root_share_its_running_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spelling: str,
) -> None:
    """A later reply's fresh toolkit reaches the browser and the tabs an earlier reply started."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    agent_state = tmp_path / "state" / "agent"
    agent_state.mkdir(parents=True)
    linked_state = tmp_path / "linked-agent"
    linked_state.symlink_to(agent_state, target_is_directory=True)
    adapters = _browser_per_start(monkeypatch)
    first = BrowserTools(paths, agent_state_root=agent_state)
    second = BrowserTools(paths, agent_state_root=agent_state if spelling == "same" else linked_state)
    started = json.loads(await first.browser_control("start"))
    native = adapters[0].add_native_page("https://example.org/opened-earlier")

    restarted = json.loads(await second.browser_control("start"))
    tabs = json.loads(await second.browser_read("tabs"))["tabs"]

    assert len(adapters) == 1
    assert restarted["activeTargetId"] == started["activeTargetId"]
    assert [tab["url"] for tab in tabs] == ["about:blank", native.url]
    assert tabs[0]["targetId"] == started["activeTargetId"]
    await second.aclose()
    assert not adapters[0].live_resources
    assert json.loads(await first.browser_read("status"))["running"] is False


@pytest.mark.asyncio
async def test_stopping_a_shared_profile_through_any_toolkit_lets_the_next_start_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop reaches the browser another toolkit started, and the next start launches a fresh one."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    first, second = BrowserTools(paths), BrowserTools(paths)
    await first.browser_control("start")

    await second.browser_control("stop")

    assert not adapters[0].live_resources
    assert json.loads(await first.browser_read("status"))["running"] is False
    await first.browser_control("start")
    assert len(adapters) == 2
    assert json.loads(await second.browser_read("status"))["running"] is True
    await first.aclose()
    assert not adapters[1].live_resources


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["allow_private_networks", "executable", "egress"])
async def test_a_toolkit_with_other_launch_settings_restarts_the_shared_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    """A policy change reaches the running browser: a toolkit launched differently restarts it instead of reusing it."""
    _clear_proxy_env(monkeypatch)
    changed_env = {
        "executable": {"BROWSER_EXECUTABLE_PATH": "/opt/other-browser"},
        "egress": {"https_proxy": "http://127.0.0.1:3128"},
    }.get(setting, {})
    paths, changed_paths = (
        resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "state",
            process_env=process_env,
        )
        for process_env in ({}, changed_env)
    )
    adapters = _browser_per_start(monkeypatch)
    current = BrowserTools(paths)
    changed = BrowserTools(changed_paths, allow_private_networks=setting == "allow_private_networks")
    await current.browser_control("start")

    with pytest.raises(RuntimeError, match=r'browser_control\(action="start"\)'):
        await changed.browser_read("tabs")
    assert len(adapters) == 1

    await changed.browser_control("start")

    assert len(adapters) == 2
    assert not adapters[0].live_resources
    assert adapters[1].live_resources == {"driver", "context"}
    await current.browser_control("start")
    assert len(adapters) == 3
    assert not adapters[1].live_resources
    await current.browser_read("tabs")
    assert len(adapters) == 3
    await current.aclose()
    assert not adapters[2].live_resources


@pytest.mark.asyncio
async def test_a_toolkit_reads_its_launch_settings_once_however_many_calls_it_makes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ignored proxy variable is reported once for the toolkit, not again on every browser call."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("auto_proxy", "http://proxy.example/wpad.dat")
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    tool = BrowserTools(paths)

    with capture_logs() as logs:
        await tool.browser_control("start")
        await tool.browser_read("tabs")
        await tool.browser_read("tabs")

    assert [entry["variable"] for entry in logs if entry["event"] == "browser_proxy_variable_ignored"] == [
        "auto_proxy",
    ]
    assert len(adapters) == 1
    await tool.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("headed", [False, True])
async def test_worker_bound_toolkits_keep_their_own_browser_beside_the_shared_primary_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headed: bool,
) -> None:
    """A worker-bound toolkit never joins the primary process's session for its profile root."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    primary, other_primary, worker = BrowserTools(paths), BrowserTools(paths), BrowserTools(paths)
    if headed:
        worker.bind_worker_display(":99", tmp_path / "workspace")
    else:
        worker.bind_worker_headless(tmp_path / "workspace", {})
    await primary.browser_control("start")
    await worker.browser_control("start")
    assert len(adapters) == 2

    await worker.browser_control("stop")

    assert not adapters[1].live_resources
    assert adapters[0].live_resources == {"driver", "context"}
    assert json.loads(await other_primary.browser_read("status"))["running"] is True
    assert json.loads(await worker.browser_read("status"))["running"] is False
    await other_primary.aclose()
    assert not adapters[0].live_resources


@pytest.mark.asyncio
async def test_headless_worker_runtime_hands_its_browser_to_each_fresh_toolkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each worker call's freshly bound toolkit takes over the running browser, which no other toolkit then holds."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    runtime = WorkerBrowserRuntime()
    toolkits: list[BrowserTools] = []

    async def call(action: str) -> dict[str, Any]:
        toolkit = BrowserTools(paths)
        binding = toolkit.bind_worker_headless(tmp_path / "workspace", {})
        toolkits.append(toolkit)
        fn = (
            toolkit.browser_read
            if action in {"status", "profiles", "tabs", "snapshot", "screenshot", "console", "help", "actions"}
            else toolkit.browser_control
        )
        return json.loads(await runtime.run(toolkit, (binding, ()), lambda: fn(action)))

    started = await call("start")
    tabs = await call("tabs")

    assert len(adapters) == 1
    assert [tab["targetId"] for tab in tabs["tabs"]] == [started["activeTargetId"]]
    assert json.loads(await toolkits[0].browser_read("status"))["running"] is False
    with pytest.raises(ValueError, match="Only a fresh browser toolkit"):
        toolkits[1].take_worker_session(toolkits[0])
    with pytest.raises(ValueError, match="Bind the worker display before starting"):
        toolkits[1].bind_worker_headless(tmp_path / "workspace", {})
    await runtime.close()
    assert not adapters[0].live_resources


@pytest.mark.asyncio
async def test_headless_worker_runtime_closes_its_browser_when_another_timeout_stops_a_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call stopped by a timeout other than its own limit, such as the runner's, leaves no browser behind."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    runtime = WorkerBrowserRuntime()
    toolkit = BrowserTools(paths)
    binding = toolkit.bind_worker_headless(tmp_path / "workspace", {})

    async def stalled() -> None:
        await toolkit.browser_control("start")
        async with asyncio.timeout(0.01):
            await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        await runtime.run(toolkit, (binding, ()), stalled)
    assert len(adapters) == 1
    assert not adapters[0].live_resources
    await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime_kind", ["headless", "computer"])
async def test_worker_runtimes_keep_their_browser_after_a_call_stops_at_its_time_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime_kind: str,
) -> None:
    """A call the toolkit stops at its time limit leaves the worker's browser, its tabs, and its Computer running."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    headless, computer = WorkerBrowserRuntime(), WorkerComputerRuntime(FakeDisplay())
    computer_toolkit = BrowserTools(paths)
    computer_toolkit.bind_worker_display(":99", tmp_path / "workspace")

    async def _computer_dispatch(action: str, **arguments: object) -> object:
        fn = (
            computer_toolkit.browser_read
            if action in {"status", "profiles", "tabs", "snapshot", "screenshot", "console", "help", "actions"}
            else computer_toolkit.browser_control
        )
        return await fn(action, **arguments)

    session = BrowserSession(_computer_dispatch, computer_toolkit.aclose)

    async def call(action: str, **arguments: object) -> dict[str, Any]:
        if runtime_kind == "computer":
            return json.loads(await computer.run_browser_call("binding", lambda _display: session, [action], arguments))
        toolkit = BrowserTools(paths)
        binding = toolkit.bind_worker_headless(tmp_path / "workspace", {})
        fn = (
            toolkit.browser_read
            if action in {"status", "profiles", "tabs", "snapshot", "screenshot", "console", "help", "actions"}
            else toolkit.browser_control
        )
        return json.loads(await headless.run(toolkit, (binding, ()), lambda: fn(action, **arguments)))

    tab_id = (await call("start"))["activeTargetId"]
    generation = computer.status()["generation"]

    async def frozen_title(_page: LifecyclePage) -> str:
        await asyncio.Event().wait()
        raise AssertionError

    with monkeypatch.context() as patch:
        patch.setattr("mindroom.custom_tools.browser.HOST_CALL_TIMEOUT_SECONDS", 0.05)
        patch.setattr(LifecyclePage, "title", frozen_title)
        with pytest.raises(TimeoutError, match=r"^Browser action=focus did not finish within 0\.05 seconds"):
            await call("focus", targetId=tab_id)

    assert [tab["targetId"] for tab in (await call("tabs"))["tabs"]] == [tab_id]
    assert len(adapters) == 1
    assert adapters[0].live_resources == {"driver", "context"}
    if runtime_kind == "computer":
        assert computer.status()["state"] == "ready"
        assert computer.status()["generation"] == generation
    await headless.close()
    await computer.close()
    assert not adapters[0].live_resources


@pytest.mark.asyncio
async def test_concurrent_starts_from_two_primary_toolkits_launch_one_browser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replies starting the browser at the same time wait for one launch and share it."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    launching, second_launch = LifecycleBrowser(pause_at="launch"), LifecycleBrowser()
    pending = iter([launching, second_launch])
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: next(pending))
    first, second = BrowserTools(paths), BrowserTools(paths)
    starting = asyncio.create_task(first.browser_control("start"))
    await asyncio.wait_for(launching.reached.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    joining = asyncio.create_task(second.browser_control("start"))
    for _ in range(3):
        await asyncio.sleep(0)

    assert not second_launch.live_resources
    assert not joining.done()
    launching.proceed.set()
    started, joined = (json.loads(result) for result in await asyncio.gather(starting, joining))
    assert not second_launch.live_resources
    assert joined["activeTargetId"] == started["activeTargetId"]
    await first.aclose()
    assert not launching.live_resources


def test_worker_default_output_rejects_symlink_escape(tmp_path: Path) -> None:
    """Default screenshot directory has the same containment policy as configured outputs."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "browser").symlink_to(outside, target_is_directory=True)
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    with pytest.raises(ValueError, match="output_dir must stay inside"):
        browser.bind_worker_display(":99", workspace)
    assert not list(outside.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("headed", [False, True])
async def test_worker_browser_accepts_host_override_of_desktop_default(tmp_path: Path, headed: bool) -> None:
    """Both worker owners bind desktop-default config while rejecting resolved desktop calls."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(
        paths,
        default_target="desktop",
        device_user_id="@desktop:example.org",
        device_id="DESKTOP",
        device_ed25519="fingerprint",
    )
    workspace = tmp_path / "workspace"
    if headed:
        browser.bind_worker_display(":99", workspace)
    else:
        browser.bind_worker_headless(workspace, {})
    try:
        status = json.loads(await browser.browser_read("status", target="host"))
        assert status["running"] is False
        assert browser._resolve_output_dir() == workspace / "browser"
        for target in (None, "desktop"):
            with pytest.raises(ValueError, match="Worker browser does not support desktop routing"):
                await browser.browser_read("status", target=target)
    finally:
        await browser.aclose()


@pytest.mark.asyncio
async def test_worker_shown_page_is_the_active_tab_of_the_profile_the_agent_last_brought_to_the_front(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The agent's browser bridge shows the active tab of the profile the agent last brought to the front, while open."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    browser = BrowserTools(paths)
    browser.bind_worker_display(":99", tmp_path / "workspace")
    adapters = [LifecycleBrowser(), LifecycleBrowser()]
    monkeypatch.setattr("mindroom.custom_tools.browser.async_playwright", lambda: adapters.pop(0))

    def shown_url() -> str | None:
        page = browser.worker_shown_page()
        return None if page is None else page.url

    assert shown_url() is None
    first = json.loads(await browser.browser_control("open", targetUrl="https://example.org/first"))
    await browser.browser_control("open", targetUrl="https://example.org/second")
    assert shown_url() == "https://example.org/second"
    await browser.browser_control("focus", targetId=first["targetId"])
    assert shown_url() == "https://example.org/first"
    await browser.browser_control("open", profile="work", targetUrl="https://example.org/work")
    assert shown_url() == "https://example.org/work"
    await browser.browser_control("stop", profile="work")
    assert shown_url() is None
    await browser.browser_control("focus", targetId=first["targetId"])
    assert shown_url() == "https://example.org/first"
    await browser.browser_control("close", targetId=first["targetId"])
    # Closing the shown tab leaves its profile's next tab active, and that is what the agent works on next.
    assert shown_url() == "about:blank"
    await browser.browser_control("stop")
    assert shown_url() is None


@pytest.mark.asyncio
async def test_desktop_target_resolves_paired_credentials_with_precedence_and_worker_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paired Desktop credentials take precedence over static config, fail closed when invalid, and honor worker scope."""
    metadata = builtin_tool_registry().entries["browser"]
    assert ToolManagedInitArg.CREDENTIALS_MANAGER in metadata.managed_init_args
    assert ToolManagedInitArg.WORKER_TARGET in metadata.managed_init_args

    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    credentials_manager = get_runtime_credentials_manager(paths)

    # Partial static triples are still rejected even when credentials_manager is supplied.
    with pytest.raises(ValueError, match="together"):
        BrowserTools(paths, device_user_id="@static:example.org", credentials_manager=credentials_manager)

    # default_target=desktop without static device_* is allowed when credentials_manager is supplied.
    worker_target = ResolvedWorkerTarget(
        worker_scope=None,
        routing_agent_name="routed_agent",
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="routed_agent",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id="session",
        ),
        tenant_id=None,
        account_id=None,
        worker_key=None,
    )
    runtime_context = SimpleNamespace(
        requester_id="@alice:example.org",
        agent_name="context_agent",
        client=object(),
    )
    request = AsyncMock(
        return_value=DesktopResponse(
            request_id="req",
            session_id="session",
            ok=True,
            result={"action": "tabs", "provider": "playwright_mcp_extension", "result": "ok"},
        ),
    )
    monkeypatch.setattr("mindroom.custom_tools.browser.get_tool_runtime_context", lambda: runtime_context)
    _mock_desktop_browser_request(monkeypatch, request)

    paired_only = BrowserTools(
        paths,
        default_target="desktop",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    # 1. No paired credentials and no static pin -> clear setup error.
    error = await paired_only.browser_read(action="tabs")
    assert isinstance(error, ToolOutcome)
    assert json.loads(error.content)["code"] == "setup_required"

    with_static = BrowserTools(
        paths,
        default_target="desktop",
        device_user_id="@static:example.org",
        device_id="STATICDEV",
        device_ed25519="static-key",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    # Without a scoped document, the standalone pin still works in a normal runtime turn.
    result = await with_static.browser_read(action="tabs")
    assert isinstance(result, str)
    assert json.loads(result)["computer"]["device_id"] == "STATICDEV"
    assert request.await_args.args[0] == PinnedMatrixDevice("@static:example.org", "STATICDEV", "static-key")

    # A pre-upgrade dashboard timeout setting does not mean a pairing was made or revoked.
    seed_desktop_document(
        credentials_manager,
        {"timeout_seconds": 42, "_source": "ui"},
        requester_id="@alice:example.org",
        agent_name="routed_agent",
    )
    request.reset_mock()
    result = await with_static.browser_read(action="tabs")
    assert isinstance(result, str)
    assert json.loads(result)["computer"]["device_id"] == "STATICDEV"
    request.assert_awaited_once()

    # 2. Paired READY beats stale static YAML pin and preserves BrowserTools's own 90s timeout + routing_agent_name.
    seed_desktop_document(
        credentials_manager,
        {
            "device_user_id": "@paired:example.org",
            "device_id": "PAIREDDEV",
            "device_ed25519": "paired-key",
            "timeout_seconds": 30,
        },
        requester_id="@alice:example.org",
        agent_name="routed_agent",
    )
    await with_static.browser_read(action="tabs")
    sent_target, sent_command = request.await_args.args
    assert sent_target == PinnedMatrixDevice("@paired:example.org", "PAIREDDEV", "paired-key")
    assert (sent_command.requester_id, sent_command.agent_name) == ("@alice:example.org", "routed_agent")
    assert request.await_args.kwargs["timeout_seconds"] == 90.0

    # A static pin cannot satisfy an explicit miss against the requester's saved roster.
    request.reset_mock()
    error = await with_static.browser_read(action="tabs", computer="STATICDEV")
    assert isinstance(error, ToolOutcome)
    assert json.loads(error.content)["code"] == "computer_not_found"
    request.assert_not_awaited()

    # 3. Paired INVALID fails closed and does NOT fall back to static config.
    seed_desktop_document(
        credentials_manager,
        {
            "device_user_id": "@paired:example.org",
            "device_id": "PAIREDDEV",
            "device_ed25519": "paired-key",
            "timeout_seconds": "invalid",
        },
        requester_id="@alice:example.org",
        agent_name="routed_agent",
    )
    error = await with_static.browser_read(action="tabs")
    assert isinstance(error, ToolOutcome)
    assert "timeout_seconds must be a number" in json.loads(error.content)["error"]
    assert DESKTOP_REQUESTER_REPAIR_GUIDANCE in json.loads(error.content)["error"]

    # 4. Revocation leaves a tombstone; a stale static pin must not silently restore access.
    seed_desktop_document(
        credentials_manager,
        {"v": 2, "legacy_untargeted_ok": False, "devices": []},
        requester_id="@alice:example.org",
        agent_name="routed_agent",
    )
    request.reset_mock()
    error = await with_static.browser_read(action="tabs")
    assert isinstance(error, ToolOutcome)
    assert json.loads(error.content)["code"] == "setup_required"
    request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("static_pin", [False, True], ids=["scoped-only", "static-pin"])
async def test_desktop_target_corrupt_paired_credentials_fails_closed_without_static_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    static_pin: bool,
) -> None:
    """A corrupt/unreadable scoped Desktop pairing file fails closed and never falls back to a static pin."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    credentials_manager = get_runtime_credentials_manager(paths)
    worker_target = ResolvedWorkerTarget(
        worker_scope=None,
        routing_agent_name="routed_agent",
        execution_identity=ToolExecutionIdentity(
            channel="matrix",
            agent_name="routed_agent",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id="session",
        ),
        tenant_id=None,
        account_id=None,
        worker_key=None,
    )
    scoped_path = scoped_credentials_path(
        "desktop",
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    scoped_path.parent.mkdir(parents=True, exist_ok=True)
    scoped_path.write_text("{corrupt-json", encoding="utf-8")

    runtime_context = SimpleNamespace(
        requester_id="@alice:example.org",
        agent_name="routed_agent",
        client=object(),
    )
    request = AsyncMock()
    monkeypatch.setattr("mindroom.custom_tools.browser.get_tool_runtime_context", lambda: runtime_context)
    _mock_desktop_browser_request(monkeypatch, request)

    browser = BrowserTools(
        paths,
        device_user_id="@static:example.org" if static_pin else None,
        device_id="STATICDEV" if static_pin else None,
        device_ed25519="static-key" if static_pin else None,
        credentials_manager=credentials_manager,
        worker_target=worker_target,
    )
    for name in ("browser_read", "browser_control"):
        assert {"target", "computer"} <= toolkit_offers(browser, name).parameters["properties"].keys()
    error = await browser.browser_read(action="tabs", target="desktop")
    assert isinstance(error, ToolOutcome)
    assert "could not be read" in json.loads(error.content)["error"]
    assert DESKTOP_REQUESTER_REPAIR_GUIDANCE in json.loads(error.content)["error"]

    request.assert_not_awaited()


@pytest.mark.asyncio
async def test_browser_read_and_control_enforce_runtime_action_boundaries(tmp_path: Path) -> None:
    """Direct Python calls still enforce read vs control action boundaries at runtime."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    tool = BrowserTools(paths)

    with pytest.raises(
        ValueError,
        match=r"Unsupported browser_read action: open\. Use browser_control\(action='open'\) instead\.",
    ):
        await tool.browser_read(action="open")  # type: ignore[arg-type]
    with pytest.raises(
        ValueError,
        match=r"Unsupported browser_control action: tabs\. Use browser_read\(action='tabs'\) instead\.",
    ):
        await tool.browser_control(action="tabs")  # type: ignore[arg-type]
    with pytest.raises(
        ValueError,
        match=r"Unsupported browser_control action: actions\. Use browser_read\(action='actions'\) instead\.",
    ):
        await tool.browser_control(action="actions")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_host_tabs_does_not_launch_chromium_when_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling browser_read(action='tabs') when no profile is running returns empty tabs without launching."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state")
    adapters = _browser_per_start(monkeypatch)
    tool = BrowserTools(paths)

    payload = json.loads(await tool.browser_read(action="tabs"))

    assert payload == {
        "action": "tabs",
        "activeTargetId": None,
        "profile": "mindroom",
        "running": False,
        "status": "ok",
        "tabs": [],
    }
    assert adapters == []


def test_browser_runs_on_primary_and_offer_boundaries() -> None:
    """Desktop routing runs on primary (except help/actions) and offer flags match read vs control."""
    tool = BrowserTools(TEST_RUNTIME_PATHS)
    desktop_default = BrowserTools(
        TEST_RUNTIME_PATHS,
        default_target="desktop",
        device_user_id="@desktop:example.org",
        device_id="DESKTOP",
        device_ed25519="fingerprint",
    )
    read_fn = toolkit_offers(tool, "browser_read")
    control_fn = toolkit_offers(tool, "browser_control")

    assert read_fn.offer_background_after is False
    assert read_fn.offer_output_path is True
    assert control_fn.offer_background_after is True
    assert control_fn.offer_output_path is True
    assert desktop_default.runs_on_primary("browser_read", {"action": "help"}) is False
    assert desktop_default.runs_on_primary("browser_read", {"action": "actions"}) is False
    assert desktop_default.runs_on_primary("browser_read", {"action": "tabs"}) is True
    assert tool.runs_on_primary("browser_read", {"action": "tabs"}) is False
    assert tool.runs_on_primary("browser_read", {"action": "tabs", "target": "desktop"}) is True
    assert tool.runs_on_primary("browser_control", {"action": "open", "target": "desktop"}) is True
    assert tool.runs_on_primary("browser_control", {"action": "open", "target": "host"}) is False


def test_browser_split_approval_rule_fails_closed_while_include_tools_remains_valid() -> None:
    """browser_control in approval rules fails closed to prevent silent unapproved reads, while include_tools stays valid."""
    from mindroom.config.main import ConfigRuntimeValidationError  # noqa: PLC0415

    models = {"default": {"provider": "openai", "id": "gpt-4o-mini"}}
    valid = validate_config_with_runtime(
        {
            "models": models,
            "agents": {
                "assistant": {
                    "display_name": "Assistant",
                    "tools": [{"browser": {"include_tools": ["browser_control"]}}],
                },
            },
        },
        TEST_RUNTIME_PATHS,
    )
    assert valid.agents["assistant"].tools

    with pytest.raises(ConfigRuntimeValidationError, match="read actions from browser_control moved to browser_read"):
        validate_config_with_runtime(
            {
                "models": models,
                "agents": {
                    "assistant": {
                        "display_name": "Assistant",
                        "tools": ["browser"],
                    },
                },
                "tool_approval": {
                    "default": "auto_approve",
                    "rules": [{"match": ["browser_control"], "action": "require_approval"}],
                },
            },
            TEST_RUNTIME_PATHS,
        )

    explicit = validate_config_with_runtime(
        {
            "models": models,
            "agents": {
                "assistant": {
                    "display_name": "Assistant",
                    "tools": ["browser"],
                },
            },
            "tool_approval": {
                "default": "auto_approve",
                "rules": [
                    {"match": ["browser_control"], "action": "require_approval"},
                    {"match": ["browser_read"], "action": "auto_approve"},
                ],
            },
        },
        TEST_RUNTIME_PATHS,
    )
    assert len(explicit.tool_approval.rules) == 2

    # Control-only or broad non-read action filters never create a browser_control -> browser_read mismatch.
    for valid_rule in (
        {"match": ["browser_control"], "arguments": {"action": "open"}, "action": "require_approval"},
        {"match": ["browser_control"], "arguments": {"action": ["open", "act"]}, "action": "require_approval"},
        {"match": "*", "arguments": {"action": "delete"}, "action": "require_approval"},
        {"match": "browser_*", "arguments": {"action": "open"}, "action": "require_approval"},
        {"match": "*", "arguments": {"action": "snapshot"}, "action": "require_approval"},
    ):
        loaded = validate_config_with_runtime(
            {
                "models": models,
                "agents": {"assistant": {"display_name": "Assistant", "tools": ["browser"]}},
                "tool_approval": {
                    "default": "auto_approve",
                    "rules": [valid_rule],
                },
            },
            TEST_RUNTIME_PATHS,
        )
        assert len(loaded.tool_approval.rules) == 1

    # Rules that match moved read actions, omit an action filter, or run a script still fail closed.
    for fail_closed_rule in (
        {"match": ["browser_control"], "arguments": {"action": "snapshot"}, "action": "require_approval"},
        {"match": ["browser_control"], "arguments": {"action": ["open", "snapshot"]}, "action": "require_approval"},
        {"match": ["browser_control"], "arguments": {"target": "desktop"}, "action": "require_approval"},
        {"match": ["browser_control"], "arguments": {"action": "open"}, "script": "approve.py"},
    ):
        with pytest.raises(
            ConfigRuntimeValidationError,
            match="read actions from browser_control moved to browser_read",
        ):
            validate_config_with_runtime(
                {
                    "models": models,
                    "agents": {"assistant": {"display_name": "Assistant", "tools": ["browser"]}},
                    "tool_approval": {"default": "auto_approve", "rules": [fail_closed_rule]},
                },
                TEST_RUNTIME_PATHS,
            )

    # Keep browser moved-action metadata synchronized with browser_read's actual actions.
    from mindroom.config.retired_tool_renames import SPLIT_APPROVAL_ONLY_FUNCTIONS  # noqa: PLC0415
    from mindroom.custom_tools.browser import _READ_ACTIONS  # noqa: PLC0415

    assert SPLIT_APPROVAL_ONLY_FUNCTIONS["browser"]["browser_control"]["browser_read"] == _READ_ACTIONS


@pytest.mark.asyncio
async def test_browser_read_never_launches_chromium_or_activates_tabs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """browser_read console/snapshot/screenshot never start Playwright, open tabs, or switch active tabs."""
    from mindroom.custom_tools.browser import _BrowserProfileState  # noqa: PLC0415

    tool = BrowserTools(TEST_RUNTIME_PATHS, output_dir=tmp_path)
    ensure_profile = AsyncMock(side_effect=AssertionError("browser_read must not launch Chromium"))
    monkeypatch.setattr(tool, "_ensure_profile", ensure_profile)
    monkeypatch.setattr(
        "mindroom.custom_tools.browser.async_playwright",
        MagicMock(side_effect=AssertionError("browser_read must not start Playwright")),
    )

    # 1. Stopped profile: console returns empty entries; snapshot/screenshot fail clearly without starting Chromium.
    stopped_console = json.loads(await tool.browser_read(action="console"))
    assert stopped_console["status"] == "ok"
    assert stopped_console["entries"] == []

    for action in ("snapshot", "screenshot"):
        with pytest.raises(ValueError, match=r'not running.*browser_control\(action="open", targetUrl=\.\.\.\)'):
            await tool.browser_read(action=action)
    ensure_profile.assert_not_awaited()

    # 2. Running profile with zero open tabs: snapshot/screenshot fail clearly without calling context.new_page().
    new_page = AsyncMock(side_effect=AssertionError("browser_read must not open a new page"))
    empty_state = _BrowserProfileState(
        playwright=cast("Any", object()),
        context=cast("Any", SimpleNamespace(new_page=new_page)),
        launch_settings=tool._launch_settings("mindroom"),
        tabs={},
        active_target_id=None,
    )
    try:
        tool._session.profiles["mindroom"] = empty_state
        for action in ("snapshot", "screenshot"):
            with pytest.raises(ValueError, match=r'No open tab.*browser_control\(action="open"\)'):
                await tool.browser_read(action=action)
        new_page.assert_not_awaited()

        # 3. Running profile with tab-a active and tab-b inactive: reading tab-b preserves active_target_id and focus.
        bring_to_front_a = AsyncMock()
        bring_to_front_b = AsyncMock()
        page_a: Any = SimpleNamespace(
            is_closed=lambda: False,
            bring_to_front=bring_to_front_a,
            title=AsyncMock(return_value="Tab A"),
            url="https://a.example/",
            evaluate=AsyncMock(return_value=[]),
            screenshot=AsyncMock(return_value=PNG_BYTES),
        )
        page_b: Any = SimpleNamespace(
            is_closed=lambda: False,
            bring_to_front=bring_to_front_b,
            title=AsyncMock(return_value="Tab B"),
            url="https://b.example/",
            evaluate=AsyncMock(
                return_value=[{"selector": "#btn", "role": "button", "name": "Submit", "tag": "button", "type": ""}],
            ),
            screenshot=AsyncMock(return_value=PNG_BYTES),
        )
        tab_a = _BrowserTabState(target_id="tab-a", page=page_a, console=[{"level": "log", "text": "from-a"}])
        tab_b = _BrowserTabState(target_id="tab-b", page=page_b, console=[{"level": "error", "text": "from-b"}])
        running_state = _BrowserProfileState(
            playwright=cast("Any", object()),
            context=cast("Any", SimpleNamespace(new_page=new_page)),
            launch_settings=tool._launch_settings("mindroom"),
            tabs={"tab-a": tab_a, "tab-b": tab_b},
            active_target_id="tab-a",
        )
        tool._session.profiles["mindroom"] = running_state

        console_b = json.loads(await tool.browser_read(action="console", targetId="tab-b"))
        assert console_b["entries"] == [{"level": "error", "text": "from-b"}]
        snap_b = json.loads(await tool.browser_read(action="snapshot", targetId="tab-b"))
        assert snap_b["targetId"] == "tab-b"
        assert snap_b["title"] == "Tab B"
        shot_b = json.loads(await tool.browser_read(action="screenshot", targetId="tab-b", saveOnly=True))
        assert shot_b["targetId"] == "tab-b"

        assert running_state.active_target_id == "tab-a"
        bring_to_front_a.assert_not_awaited()
        bring_to_front_b.assert_not_awaited()
        new_page.assert_not_awaited()

        # 4. Changed launch settings refuse reads without restarting Chromium.
        different_tool = BrowserTools(TEST_RUNTIME_PATHS, output_dir=tmp_path, allow_private_networks=True)
        for action in ("console", "snapshot", "screenshot"):
            with pytest.raises(
                RuntimeError,
                match=r'different launch or egress settings.*browser_control\(action="start"\)',
            ):
                await different_tool.browser_read(action=action)
    finally:
        tool._session.profiles.pop("mindroom", None)


@pytest.mark.parametrize(
    ("overrides", "should_fail"),
    [
        ({"exclude_tools": ["browser_control"]}, True),
        ({"include_tools": ["browser_control"]}, False),
        ({"include_tools": ["browser_read"]}, False),
        ({"exclude_tools": ["browser_read"]}, False),
        ({"exclude_tools": ["browser_control", "browser_read"]}, False),
        ({"include_tools": ["browser_read"], "exclude_tools": ["browser_control"]}, False),
    ],
)
def test_browser_exclude_browser_control_alone_fails_closed(
    tmp_path: Path,
    overrides: dict[str, list[str]],
    should_fail: bool,
) -> None:
    """Excluding browser_control without browser_read fails closed in authored overrides and stored settings."""
    from mindroom.config.main import ConfigRuntimeValidationError  # noqa: PLC0415
    from mindroom.credentials.manager import get_runtime_credentials_manager  # noqa: PLC0415
    from mindroom.tool_system.metadata import get_tool_by_name  # noqa: PLC0415
    from tests.runtime_fixture_helpers import test_runtime_paths  # noqa: PLC0415

    runtime_paths = test_runtime_paths(tmp_path)
    config_data: dict[str, object] = {
        "models": {"default": {"provider": "openai", "id": "gpt-4o-mini"}},
        "agents": {
            "a": {
                "display_name": "A",
                "tools": [{"browser": overrides}],
                "include_default_tools": False,
            },
        },
    }
    manager = get_runtime_credentials_manager(runtime_paths)
    manager.save_credentials("browser", {"_source": "ui", **overrides})

    if should_fail:
        pattern = r"exclude_tools: browser_control.*browser_read.*\['browser_control', 'browser_read'\].*include_tools: \['browser_read'\]"
        with pytest.raises(ConfigRuntimeValidationError, match=pattern):
            validate_config_with_runtime(config_data, runtime_paths)
        with pytest.raises(ToolConfigOverrideError, match=pattern):
            get_tool_by_name(
                "browser",
                runtime_paths,
                tools=builtin_tool_registry(),
                credentials_manager=manager,
                worker_target=None,
            )
    else:
        validate_config_with_runtime(config_data, runtime_paths)
        get_tool_by_name(
            "browser",
            runtime_paths,
            tools=builtin_tool_registry(),
            credentials_manager=manager,
            worker_target=None,
        )


@pytest.mark.asyncio
async def test_browser_control_observation_and_batch_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    """observation='snapshot' and batch act requests validate and forward cleanly on host and desktop targets."""
    monkeypatch.setattr("mindroom.custom_tools.browser.validate_server_fetch_url", lambda url, **_kwargs: url)

    host_tool = BrowserTools(TEST_RUNTIME_PATHS)
    host_nav = AsyncMock(
        return_value={
            "action": "navigate",
            "profile": "mindroom",
            "status": "ok",
            "targetId": "tab-1",
            "title": "Next",
            "url": "https://example.org/next",
            "snapshot": "URL: https://example.org/next\nTitle: Next\nElements:\n[e1] button: Go",
            "refCount": 1,
        },
    )
    host_act = AsyncMock(
        return_value={
            "action": "act",
            "kind": "batch",
            "profile": "mindroom",
            "status": "ok",
            "targetId": "tab-1",
            "completedSteps": 2,
            "totalSteps": 2,
            "snapshot": "URL: https://example.org/next\nTitle: Next\nElements:\n[e1] button: Done",
            "refCount": 1,
        },
    )
    monkeypatch.setattr(host_tool, "_navigate", host_nav)
    monkeypatch.setattr(host_tool, "_act", host_act)

    nav_payload = json.loads(
        await host_tool.browser_control(
            action="navigate",
            targetUrl="https://example.org/next",
            observation="snapshot",
        ),
    )
    host_nav.assert_awaited_once_with("mindroom", "https://example.org/next", None, observation="snapshot")
    assert nav_payload["refCount"] == 1

    batch_req = {"kind": "batch", "steps": [{"kind": "click", "ref": "e1"}, {"kind": "wait", "timeMs": 10}]}
    act_payload = json.loads(await host_tool.browser_control(action="act", request=batch_req, observation="snapshot"))
    host_act.assert_awaited_once_with(
        profile_name="mindroom",
        request=batch_req,
        fallback_target_id=None,
        observation="snapshot",
    )
    assert act_payload["completedSteps"] == 2

    host_open = AsyncMock(
        return_value={
            "action": "open",
            "profile": "mindroom",
            "status": "ok",
            "targetId": "tab-2",
            "url": "https://example.org",
        },
    )
    monkeypatch.setattr(host_tool, "_open_tab", host_open)
    await host_tool.browser_control(action="open", targetUrl="https://example.org", observation="none")
    host_open.assert_awaited_once_with("mindroom", "https://example.org", observation="none")

    with pytest.raises(
        ValueError,
        match="observation is only supported for action=act, action=navigate, and action=open",
    ):
        await host_tool.browser_control(action="close", observation="snapshot")

    with pytest.raises(ValueError, match="focus is only supported for action=open"):
        await host_tool.browser_control(action="navigate", targetUrl="https://example.org", focus=True)

    with pytest.raises(ValueError, match="focus requires target=desktop"):
        await host_tool.browser_control(action="open", targetUrl="https://example.org", focus=True)

    with pytest.raises(ValueError, match="observation must be 'none' or 'snapshot'"):
        await host_tool.browser_control(
            action="act",
            request={"kind": "press", "key": "Enter"},
            observation="invalid",  # type: ignore[arg-type]
        )

    # Desktop stable-targeted forwarding includes open(focus, observation), snapshot(diff=False), navigate, and batch cleanly.
    responses = [
        DesktopResponse(
            request_id=f"obs-{idx}",
            session_id="session",
            ok=True,
            result={"action": "ok", "mode": "profile", "stable_targeting": True, "status": "ok"},
        )
        for idx in range(4)
    ]
    completed_batch = {
        **host_act.return_value,
        "stable_targeting": True,
        "steps": [{"index": 0, "kind": "click"}, {"index": 1, "kind": "wait"}],
    }
    responses.append(DesktopResponse("obs-batch", "session", True, result=completed_batch))
    desktop_request = AsyncMock(side_effect=responses)
    desktop_tool = _desktop_browser(monkeypatch, desktop_request)
    # Cold capability probe triggers automatically for action=open(focus=True, observation='none') and action=snapshot(diff=True).
    await desktop_tool.browser_control(
        action="open",
        target="desktop",
        targetUrl="https://example.org/new",
        focus=True,
        observation="none",
    )
    await desktop_tool.browser_read(action="snapshot", target="desktop", diff=True)
    await desktop_tool.browser_control(
        action="navigate",
        target="desktop",
        targetId="tab-1",
        targetUrl="https://example.org/page",
        observation="snapshot",
    )
    desktop_batch = await desktop_tool.browser_control(
        action="act",
        target="desktop",
        targetId="tab-1",
        observation="snapshot",
        request=batch_req,
    )
    batch_payload = json.loads(desktop_batch)
    assert batch_payload.pop("computer")["selector"].startswith("pair:")
    assert batch_payload == completed_batch
    cmds = [call.args[1] for call in desktop_request.await_args_list]
    assert cmds[0].parameters["browser_action"] == "status"
    assert cmds[1].parameters["browser_parameters"] == {
        "targetUrl": "https://example.org/new",
        "observation": "none",
        "focus": True,
    }
    assert cmds[2].parameters["browser_parameters"] == {"diff": True}
    assert cmds[3].parameters["browser_parameters"] == {
        "targetId": "tab-1",
        "targetUrl": "https://example.org/page",
        "observation": "snapshot",
    }
    assert cmds[4].parameters["browser_parameters"] == {
        "targetId": "tab-1",
        "observation": "snapshot",
        "request": batch_req,
    }

    with pytest.raises(ValueError, match="Conflicting observation values"):
        await desktop_tool.browser_control(
            action="act",
            targetId="tab-1",
            observation="snapshot",
            request={"kind": "batch", "observation": "none", "steps": [{"kind": "wait", "timeMs": 5}]},
        )


@pytest.mark.asyncio
async def test_browser_desktop_legacy_bridge_strips_open_focus_and_rejects_diff_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy desktop bridge (stable_targeting=False) strips open focus/observation, ignores diff=False, and rejects diff=True."""
    monkeypatch.setattr("mindroom.custom_tools.browser.validate_server_fetch_url", lambda url, **_kwargs: url)
    legacy_responses = [
        DesktopResponse(
            request_id=f"leg-{idx}",
            session_id="session",
            ok=True,
            result={"action": "ok", "mode": "extension", "stable_targeting": False, "status": "ok"},
        )
        for idx in range(3)
    ]
    legacy_request = AsyncMock(side_effect=legacy_responses)
    legacy_tool = _desktop_browser(monkeypatch, legacy_request)
    await legacy_tool.browser_control(
        action="open",
        target="desktop",
        targetUrl="https://example.org/legacy",
        focus=True,
        observation="none",
    )
    await legacy_tool.browser_read(action="snapshot", target="desktop", diff=False)
    legacy_cmds = [call.args[1] for call in legacy_request.await_args_list]
    assert legacy_cmds[0].parameters["browser_action"] == "status"
    assert legacy_cmds[1].parameters["browser_parameters"] == {"targetUrl": "https://example.org/legacy"}
    assert legacy_cmds[2].parameters["browser_parameters"] == {}
    with pytest.raises(ValueError, match="diff"):
        await legacy_tool.browser_read(action="snapshot", target="desktop", diff=True)


@pytest.mark.asyncio
async def test_host_browser_close_tab_and_stop_profile_close_warm_cdp_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Host BrowserTools._close_tab and _stop_profile cleanly close and detach tab warm CDP sessions."""
    from mindroom.browser.page_snapshot import BrowserTabState  # noqa: PLC0415
    from mindroom.custom_tools.browser import _BrowserProfileState  # noqa: PLC0415

    tool = BrowserTools(TEST_RUNTIME_PATHS)
    detach_a = AsyncMock()
    detach_b = AsyncMock()
    page_a = SimpleNamespace(close=AsyncMock(), is_closed=lambda: False)
    page_b = SimpleNamespace(close=AsyncMock(), is_closed=lambda: False)
    tab_a = BrowserTabState(target_id="t-a", page=page_a)  # type: ignore[arg-type]
    tab_b = BrowserTabState(target_id="t-b", page=page_b)  # type: ignore[arg-type]
    tab_a.cdp_session._session = SimpleNamespace(detach=detach_a)  # type: ignore[assignment]
    tab_b.cdp_session._session = SimpleNamespace(detach=detach_b)  # type: ignore[assignment]

    state = _BrowserProfileState(
        playwright=SimpleNamespace(stop=AsyncMock()),  # type: ignore[arg-type]
        context=SimpleNamespace(close=AsyncMock()),  # type: ignore[arg-type]
        launch_settings=SimpleNamespace(),  # type: ignore[arg-type]
        tabs={"t-a": tab_a, "t-b": tab_b},
        active_target_id="t-a",
    )
    tool._session.profiles["mindroom"] = state
    monkeypatch.setattr(tool, "_ensure_profile", AsyncMock(return_value=state))

    await tool._close_tab("mindroom", "t-a")
    detach_a.assert_awaited_once()
    assert tab_a.cdp_session._session is None
    assert tab_a.cdp_session._closed is True
    assert "t-a" not in state.tabs

    await tool._stop_profile("mindroom")
    detach_b.assert_awaited_once()
    assert tab_b.cdp_session._session is None
    assert tab_b.cdp_session._closed is True
    assert "mindroom" not in tool._session.profiles

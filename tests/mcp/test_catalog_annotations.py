"""MCP annotations survive real SDK parsing and only healthy scoped caches are trusted."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from mcp import types
from pydantic import ValidationError

from mindroom.approval.tool_approval import evaluate_tool_approval
from mindroom.constants import resolve_runtime_paths
from mindroom.mcp.errors import MCPConnectionError
from mindroom.mcp.manager import _STRICT_TOOL_LIST, MCPServerManager, _AnnotationSafeClientSession
from mindroom.mcp.toolkit import MindRoomMCPToolkit, mcp_server_manager_scope
from mindroom.oauth.credential_lifecycle import load_oauth_credentials_snapshot
from mindroom.oauth.providers import OAuthProvider
from tests.mcp.catalog_helpers import catalog_config, warm_catalog
from tests.test_mcp_manager import _FakeClientSession, _patch_manager

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.mcp.types import MCPServerCatalog
    from mindroom.oauth.credential_lifecycle import OAuthCredentialContext, OAuthCredentialsSnapshot
    from mindroom.oauth.providers import OAuthClientConfig


@pytest.mark.asyncio
async def test_catalog_keeps_only_boolean_wire_hints(tmp_path: Path) -> None:
    """The SDK must not turn strings or integers on the wire into approval hints."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    server = catalog_config(paths).mcp_servers["demo"]
    manager = MCPServerManager(paths)
    plain = {"name": "inspect", "title": "Inspect records", "inputSchema": {"type": "object"}}
    send_raw = AsyncMock()
    session = _AnnotationSafeClientSession(dispatcher=SimpleNamespace(send_raw_request=send_raw))
    initialized = types.InitializeResult(
        protocol_version="2025-11-25",
        capabilities=types.ServerCapabilities(),
        server_info=types.Implementation(name="demo", version="1"),
    )

    async def discover(raw: dict[str, object]) -> MCPServerCatalog:
        send_raw.return_value = {"tools": [raw]}
        return await manager._discover_catalog("demo", server, session, initialized)

    unannotated = await discover(plain)
    annotations = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": None, "openWorldHint": True}
    catalog = await discover({**plain, "annotations": annotations.copy()})
    assert catalog.tools == (
        replace(
            unannotated.tools[0],
            read_only_hint=True,
            destructive_hint=False,
            open_world_hint=True,
        ),
    )
    assert unannotated.tools[0].read_only_hint is None
    assert catalog.catalog_hash != unannotated.catalog_hash
    for hint, changed in {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": True,
        "openWorldHint": False,
    }.items():
        refreshed = await discover({**plain, "annotations": {**annotations, hint: changed}})
        assert refreshed.catalog_hash != catalog.catalog_hash
    retitled = await discover({**plain, "title": "Inspect history", "annotations": annotations.copy()})
    assert retitled.catalog_hash != catalog.catalog_hash
    spoofed = await discover({**plain, "annotations": {"readOnlyHint": "true", "destructiveHint": 1}})
    assert spoofed.tools == unannotated.tools
    assert spoofed.catalog_hash == unannotated.catalog_hash

    toolkit = MindRoomMCPToolkit(server_id="demo", manager=None, catalog=catalog)
    payload = json.loads(json.dumps(toolkit._catalog_payload(catalog)))["tools"][0]
    assert {k: v for k, v in payload.items() if k.endswith("_hint")} == {
        "read_only_hint": True,
        "destructive_hint": False,
        "idempotent_hint": None,
        "open_world_hint": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wire_hint", "expected_hint"),
    [("true", None), (1, None), (True, True), (False, False)],
    ids=["string", "integer", "true", "false"],
)
async def test_snake_case_hints_require_real_booleans_for_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wire_hint: object,
    expected_hint: bool | None,
) -> None:
    """Only literal true may match the read-only rule when SDK parsing accepts field names."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = catalog_config(paths)
    hints = ("read_only_hint", "destructive_hint", "idempotent_hint", "open_world_hint")
    raw_tool = {"name": "inspect", "inputSchema": {"type": "object"}, "annotations": dict.fromkeys(hints, wire_hint)}
    # Use the SDK model's default populate_by_name behavior, not the current client's by_name=False override.
    page = _STRICT_TOOL_LIST.validate_python({"tools": [raw_tool]})
    _patch_manager(monkeypatch)
    monkeypatch.setattr(_FakeClientSession, "planned_tool_pages", [page])
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    try:
        catalog = await manager.get_request_catalog("demo", credentials_manager=None, worker_target=None)
        (tool,) = catalog.tools
        with mcp_server_manager_scope(manager):
            required, _ = await evaluate_tool_approval(
                config,
                paths,
                "demo_inspect",
                {},
                "code",
                None,
                toolkit_name="mcp_demo",
            )
        assert required is (expected_hint is not True)
        for hint in hints:
            assert getattr(tool, hint) is expected_hint
    finally:
        await manager.shutdown()


@pytest.mark.parametrize("raw", [None, {"tools": None}, {"tools": [None]}], ids=["result", "tools", "tool"])
def test_malformed_tool_list_gets_sdk_validation_error(raw: object) -> None:
    """The annotation validator leaves malformed list responses to SDK validation."""
    with pytest.raises(ValidationError, match="ListToolsResult"):
        _STRICT_TOOL_LIST.validate_python(raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth", [False, True], ids=["direct", "credential-scoped"])
async def test_trusted_catalog_uses_only_healthy_current_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    oauth: bool,
) -> None:
    """Approval reads only a healthy catalog and only opens a store with existing credentials."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = catalog_config(paths, oauth=oauth)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    try:
        catalog, target = await warm_catalog(manager, monkeypatch, requester_id="@alice:example.org" if oauth else None)
        snapshot = AsyncMock(wraps=load_oauth_credentials_snapshot)
        monkeypatch.setattr("mindroom.mcp.manager.load_oauth_credentials_snapshot", snapshot)
        refresh = AsyncMock(side_effect=AssertionError("must not refresh"))
        monkeypatch.setattr(manager, "get_request_catalog", refresh)

        async def trusted() -> MCPServerCatalog | None:
            return await manager.trusted_catalog_for_approval("demo", expected_config=config, worker_target=target)

        assert await trusted() is catalog
        assert (
            await manager.trusted_catalog_for_approval("unknown", expected_config=config, worker_target=target) is None
        )
        assert snapshot.await_count == int(oauth)
        snapshot.reset_mock()
        base = manager._states["demo"]
        state = next(iter(manager._scoped_states.values())) if oauth else base
        async with state.lock:
            assert await trusted() is None  # A refresh may be publishing.
        for obj, field, value in (
            (state, "stale", True),
            (state, "last_error", MCPConnectionError("demo", "failed")),
            (state, "catalog", None),
            (state, "retired", True),
            (base, "retired", True),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(obj, field, value)
                assert await trusted() is None
        if target is not None:
            assert await manager.trusted_catalog_for_approval("demo", expected_config=config) is None
            assert (
                await manager.trusted_catalog_for_approval(
                    "demo",
                    expected_config=config,
                    worker_target=replace(target, worker_key="other-scope"),
                )
                is None
            )
            (key,) = manager._scoped_states
            manager._retired_scope_keys.add(key.oauth_scope_key)
            assert await trusted() is None
            manager._retired_scope_keys.remove(key.oauth_scope_key)
            with monkeypatch.context() as patch:
                patch.setattr("mindroom.mcp.manager.oauth_credentials_may_exist", Mock(return_value=False))
                assert await trusted() is None
        config.mcp_servers["demo"] = base.config.model_copy(update={"enabled": False})
        assert await trusted() is None
        snapshot.assert_not_awaited()
        refresh.assert_not_awaited()
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("check_client_config", [False, True], ids=["credential-snapshot", "client-config"])
async def test_oauth_catalog_rechecks_lease_after_credential_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    check_client_config: bool,
) -> None:
    """Approval reads client config off the event loop and rejects leases changed during I/O."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = catalog_config(paths, oauth=True)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    try:
        _, target = await warm_catalog(manager, monkeypatch, requester_id="@alice:example.org")
        (state,) = manager._scoped_states.values()

        def invalidate_lease() -> None:
            state.oauth_lease_version = None

        if check_client_config:
            loop = asyncio.get_running_loop()
            loop_thread_id = threading.get_ident()
            original_client_config = OAuthProvider.client_config

            def read_client_config(provider: OAuthProvider, paths: RuntimePaths) -> OAuthClientConfig | None:
                assert threading.get_ident() != loop_thread_id
                loop.call_soon_threadsafe(invalidate_lease)
                return original_client_config(provider, paths)

            monkeypatch.setattr(OAuthProvider, "client_config", read_client_config)
        else:

            async def read_snapshot(context: OAuthCredentialContext) -> OAuthCredentialsSnapshot:
                result = await load_oauth_credentials_snapshot(context)
                invalidate_lease()
                return result

            monkeypatch.setattr("mindroom.mcp.manager.load_oauth_credentials_snapshot", read_snapshot)
        assert await manager.trusted_catalog_for_approval("demo", expected_config=config, worker_target=target) is None
    finally:
        await manager.shutdown()

"""MCP annotations survive real SDK parsing and only healthy scoped caches are trusted."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from mcp import types

from mindroom.constants import resolve_runtime_paths
from mindroom.mcp.errors import MCPConnectionError
from mindroom.mcp.manager import MCPServerManager, _AnnotationSafeClientSession
from mindroom.mcp.toolkit import MindRoomMCPToolkit
from tests.mcp.catalog_helpers import catalog_config, warm_catalog

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.mcp.types import MCPServerCatalog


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
@pytest.mark.parametrize("oauth", [False, True], ids=["direct", "credential-scoped"])
async def test_trusted_catalog_uses_only_healthy_current_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    oauth: bool,
) -> None:
    """An approval lookup must not refresh or read credentials, even on a cache miss."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path, process_env={})
    config = catalog_config(paths, oauth=oauth)
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    try:
        catalog, target = await warm_catalog(manager, monkeypatch, requester_id="@alice:example.org" if oauth else None)
        get_credentials = Mock(side_effect=AssertionError("must not read credentials"))
        monkeypatch.setattr("mindroom.mcp.manager.get_runtime_credentials_manager", get_credentials)
        refresh = AsyncMock(side_effect=AssertionError("must not refresh"))
        monkeypatch.setattr(manager, "get_request_catalog", refresh)

        def trusted() -> object:
            return manager.cached_trusted_catalog("demo", expected_config=config, worker_target=target)

        assert trusted() is catalog
        assert manager.cached_trusted_catalog("unknown", expected_config=config, worker_target=target) is None
        wrong_config = config.model_copy(deep=True)
        wrong_config.tool_approval.default = "auto_approve"
        assert manager.cached_trusted_catalog("demo", expected_config=wrong_config, worker_target=target) is None
        base = manager._states["demo"]
        state = next(iter(manager._scoped_states.values())) if oauth else base
        async with state.lock:
            assert trusted() is None  # A refresh may be publishing.
        for obj, field, value in (
            (state, "stale", True),
            (state, "last_error", MCPConnectionError("demo", "failed")),
            (state, "catalog", None),
            (state, "retired", True),
            (base, "retired", True),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(obj, field, value)
                assert trusted() is None
        if target is not None:
            assert manager.cached_trusted_catalog("demo", expected_config=config) is None
            assert (
                manager.cached_trusted_catalog(
                    "demo",
                    expected_config=config,
                    worker_target=replace(target, worker_key="other-scope"),
                )
                is None
            )
            (key,) = manager._scoped_states
            manager._retired_scope_keys.add(key.oauth_scope_key)
            assert trusted() is None
            manager._retired_scope_keys.remove(key.oauth_scope_key)
        config.mcp_servers["demo"] = base.config.model_copy(update={"enabled": False})
        assert trusted() is None
        get_credentials.assert_not_called()
        refresh.assert_not_awaited()
    finally:
        await manager.shutdown()

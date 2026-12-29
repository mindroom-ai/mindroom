"""Existing approval grants and retired-name checks survive new rule predicates."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.tool_approval_grants import approval_binding
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path


def test_default_mcp_fields_preserve_existing_grant_binding() -> None:
    """Configs serialized before the two fields existed produce the same timed grant hash."""
    config = Config.model_validate(
        {
            "mcp_servers": {
                "demo": {"transport": "streamable-http", "url": "https://example.org/mcp", "auth": {"type": "oauth"}},
            },
            "tool_approval": {"rules": [{"match": "demo_*", "action": "require_approval"}]},
        },
    )
    legacy = json.loads(config.model_dump_json(exclude={"recall"}))
    legacy["tool_approval"]["rules"][0].pop("mcp_read_only", None)
    legacy["mcp_servers"]["demo"]["auth"].pop("client_registration", None)
    old_binding = hashlib.sha256(json.dumps(legacy, separators=(",", ":")).encode()).hexdigest()
    assert approval_binding(config) == old_binding

    rule = config.tool_approval.rules[0]
    server = config.mcp_servers["demo"]
    auth = server.auth
    assert auth is not None
    rule.mcp_read_only = False
    assert approval_binding(config) != old_binding
    rule.mcp_read_only = None
    cimd = auth.model_copy(update={"client_registration": "cimd"})
    config.mcp_servers["demo"] = server.model_copy(update={"auth": cimd})
    assert approval_binding(config) != old_binding


def test_disabled_thread_workers_preserve_existing_grant_binding() -> None:
    """A pre-upgrade timed grant still matches unless thread workers are enabled."""
    agent: dict[str, str | bool] = {"display_name": "Helper"}
    data = {"agents": {"helper": agent}}
    config = Config.model_validate(data)
    legacy = json.loads(config.model_dump_json(exclude={"recall"}))
    legacy["agents"]["helper"].pop("thread_workers", None)
    old_binding = hashlib.sha256(json.dumps(legacy, separators=(",", ":")).encode()).hexdigest()
    assert approval_binding(config) == old_binding

    agent["thread_workers"] = False
    assert approval_binding(Config.model_validate(data)) == old_binding
    agent["thread_workers"] = True
    assert approval_binding(Config.model_validate(data)) != old_binding


def test_disabled_recall_preserves_existing_grant_binding() -> None:
    """Stored timed grants and offers still match the config that created them unless recall is enabled."""
    data = {"agents": {"helper": {"display_name": "Helper"}}}
    config = Config.model_validate(data)
    old_binding = hashlib.sha256(config.model_dump_json(exclude={"recall"}).encode()).hexdigest()
    assert approval_binding(config) == old_binding
    assert approval_binding(Config.model_validate({**data, "recall": {"enabled": False}})) == old_binding

    enabled = Config.model_validate({**data, "recall": {"enabled": True}})
    assert approval_binding(enabled) == hashlib.sha256(enabled.model_dump_json().encode()).hexdigest()
    assert approval_binding(enabled) != old_binding


def test_read_only_wildcard_does_not_mask_retired_builtin_rule(tmp_path: Path) -> None:
    """A predicate that cannot match built-ins must not hide a later retired-name rule."""
    with pytest.raises(ConfigRuntimeValidationError, match="shared_directories_write"):
        validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "test-model"}},
                "agents": {
                    "helper": {
                        "display_name": "Helper",
                        "tools": ["shared_directories"],
                        "include_default_tools": False,
                    },
                },
                "tool_approval": {
                    "rules": [
                        {"match": "*", "mcp_read_only": True, "action": "auto_approve"},
                        {"match": "delete_shared_directory", "action": "require_approval"},
                    ],
                },
            },
            test_runtime_paths(tmp_path),
        )


@pytest.mark.parametrize(
    ("toolkit", "action", "pattern"),
    [
        ("matrix_room", "room-info", "*"),
        ("matrix_user", "mark_read", "*"),
        # A glob covering both Matrix user tools already permits the move to matrix_user_write.
        ("matrix_user", "mark_read", "matrix_user_r*"),
    ],
)
def test_read_only_wildcard_ignores_retired_matrix_action(
    tmp_path: Path,
    toolkit: str,
    action: str,
    pattern: str,
) -> None:
    """An MCP-only rule cannot target a retired action on a built-in Matrix tool."""
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"helper": {"display_name": "Helper", "tools": [toolkit], "include_default_tools": False}},
            "tool_approval": {
                "rules": [
                    {
                        "match": [pattern],
                        "mcp_read_only": True,
                        "arguments": {"action": action},
                        "action": "require_approval",
                    },
                ],
            },
        },
        test_runtime_paths(tmp_path),
    )
    [rule] = config.tool_approval.rules
    assert rule.mcp_read_only is True

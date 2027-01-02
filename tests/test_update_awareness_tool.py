"""Tests for daily-cached MindRoom update awareness."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError
from typing import TYPE_CHECKING
from unittest.mock import patch

import httpx

from mindroom.constants import resolve_runtime_paths
from mindroom.custom_tools import update_awareness
from mindroom.custom_tools.update_awareness import (
    _RELEASE_CACHE_TTL_SECONDS,
    UpdateAwarenessTools,
    _current_mindroom_version,
    _mindroom_release_status,
    _MindRoomReleaseStatus,
)
from mindroom.tool_system.toolkits import adapt_toolkit

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "mindroom_data",
        process_env={},
    )


def test_current_version_is_unknown_when_distribution_metadata_is_missing() -> None:
    """A missing installed distribution should not prevent agent startup."""
    with patch(
        "mindroom.custom_tools.update_awareness.installed_distribution_version",
        side_effect=PackageNotFoundError("mindroom"),
    ):
        assert _current_mindroom_version() == "unknown"


def _pypi_response(version: str) -> httpx.Response:
    return httpx.Response(200, json={"info": {"version": version}}, request=httpx.Request("GET", "https://pypi.org"))


def test_release_status_uses_persistent_cache_within_daily_ttl(tmp_path: Path) -> None:
    """A successful lookup should be reused until the daily TTL expires."""
    runtime_paths = _runtime_paths(tmp_path)

    with (
        patch.object(update_awareness, "installed_distribution_version", return_value="1.0.0"),
        patch.object(update_awareness, "time") as clock,
        patch.object(httpx, "get", return_value=_pypi_response("  v2.0.0  ")) as fetch,
    ):
        clock.time.side_effect = [1000, 2000]
        first = _mindroom_release_status(runtime_paths)
        with patch.dict(update_awareness._MEMORY_CACHE, clear=True):
            second = _mindroom_release_status(runtime_paths)

    assert (
        first
        == second
        == _MindRoomReleaseStatus(
            current_version="1.0.0",
            latest_version="2.0.0",
            update_available=True,
            release_check_succeeded=True,
        )
    )
    fetch.assert_called_once()
    cache_payload = json.loads((runtime_paths.storage_root / "cache" / "update_awareness.json").read_text())
    assert cache_payload == {
        "checked_at": 1000,
        "latest_version": "2.0.0",
        "refresh_succeeded": True,
    }


def test_release_status_refreshes_after_daily_ttl(tmp_path: Path) -> None:
    """An expired cached release should trigger one new lookup."""
    runtime_paths = _runtime_paths(tmp_path)

    with (
        patch.object(update_awareness, "installed_distribution_version", return_value="1.0.0"),
        patch.object(update_awareness, "time") as clock,
        patch.object(httpx, "get", side_effect=[_pypi_response("1.0.0"), _pypi_response("1.1.0")]) as fetch,
    ):
        clock.time.side_effect = [1000, 1000 + _RELEASE_CACHE_TTL_SECONDS + 1]
        first = _mindroom_release_status(runtime_paths)
        refreshed = _mindroom_release_status(runtime_paths)

    assert fetch.call_count == 2
    assert first.update_available is False
    assert refreshed.latest_version == "1.1.0"
    assert refreshed.update_available is True


def test_failed_refresh_is_cached_and_preserves_last_known_release(tmp_path: Path) -> None:
    """A failed daily lookup should retain stale data without retrying every turn."""
    runtime_paths = _runtime_paths(tmp_path)

    with (
        patch.object(update_awareness, "installed_distribution_version", return_value="1.0.0"),
        patch.object(update_awareness, "time") as clock,
        patch.object(httpx, "get", side_effect=[_pypi_response("2.0.0"), httpx.ConnectError("offline")]) as fetch,
    ):
        clock.time.side_effect = [1000, 1000 + _RELEASE_CACHE_TTL_SECONDS + 1, 1000 + _RELEASE_CACHE_TTL_SECONDS + 2]
        _mindroom_release_status(runtime_paths)
        failed = _mindroom_release_status(runtime_paths)
        cached_failure = _mindroom_release_status(runtime_paths)

    assert (
        failed
        == cached_failure
        == _MindRoomReleaseStatus(
            current_version="1.0.0",
            latest_version="2.0.0",
            update_available=True,
            release_check_succeeded=False,
        )
    )
    assert fetch.call_count == 2


def test_tool_adds_release_awareness_to_system_prompt(tmp_path: Path) -> None:
    """The toolkit should render cached release status into the instructions the system prompt carries."""
    status = _MindRoomReleaseStatus(
        current_version="1.0.0",
        latest_version="2.0.0",
        update_available=True,
        release_check_succeeded=True,
    )
    with patch("mindroom.custom_tools.update_awareness._mindroom_release_status", return_value=status):
        toolkit = UpdateAwarenessTools(runtime_paths=_runtime_paths(tmp_path))

    instructions = adapt_toolkit(toolkit).instructions

    assert instructions is not None
    assert "This runtime is running MindRoom 1.0.0." in instructions
    assert "The latest published MindRoom release on PyPI is 2.0.0." in instructions
    assert "A newer MindRoom release is available." in instructions
    assert json.loads(toolkit.get_mindroom_update_status()) == {
        "current_version": "1.0.0",
        "latest_version": "2.0.0",
        "release_check_succeeded": True,
        "update_available": True,
    }


def test_tool_omits_instructions_when_known_up_to_date(tmp_path: Path) -> None:
    """When PyPI confirms this runtime is up to date, omit system-prompt instructions while keeping the tool."""
    status = _MindRoomReleaseStatus(
        current_version="2.0.0",
        latest_version="2.0.0",
        update_available=False,
        release_check_succeeded=True,
    )
    with patch("mindroom.custom_tools.update_awareness._mindroom_release_status", return_value=status):
        toolkit = UpdateAwarenessTools(runtime_paths=_runtime_paths(tmp_path))

    assert adapt_toolkit(toolkit).instructions is None
    assert json.loads(toolkit.get_mindroom_update_status())["update_available"] is False


def test_tool_keeps_instructions_when_release_check_failed(tmp_path: Path) -> None:
    """When PyPI lookup failed, keep the instructions warning not to claim the runtime is up to date."""
    status = _MindRoomReleaseStatus(
        current_version="2.0.0",
        latest_version=None,
        update_available=None,
        release_check_succeeded=False,
    )
    with patch("mindroom.custom_tools.update_awareness._mindroom_release_status", return_value=status):
        toolkit = UpdateAwarenessTools(runtime_paths=_runtime_paths(tmp_path))

    instructions = adapt_toolkit(toolkit).instructions
    assert instructions is not None
    assert "Today's PyPI check failed" in instructions

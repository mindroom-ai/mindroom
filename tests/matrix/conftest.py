"""Fixtures for the Matrix wire and receiver tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.constants import resolve_runtime_paths
from mindroom.matrix import http_receiver
from tests.matrix.http_receiver_support import NOW

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RuntimePaths:
    """Use the frozen fixture clock and local Matrix domain."""
    monkeypatch.setattr(http_receiver, "now_ms", lambda: NOW)
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={"MATRIX_HOMESERVER": "https://example.org"},
    )

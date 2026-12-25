"""Setup shared by the usage and budget tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.constants import resolve_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


def usage_paths(tmp_path: Path) -> RuntimePaths:
    """Return runtime paths under ``tmp_path`` that take nothing from the process environment."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )

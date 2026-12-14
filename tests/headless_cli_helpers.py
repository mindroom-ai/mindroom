"""Isolated CLI fixtures for scripted headless SDK turns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from typer.testing import CliRunner

from mindroom import logging_config
from mindroom.cli.main import app
from tests.budget_helpers import priced_model

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import Result


@dataclass(frozen=True)
class Cli:
    """An empty directory with a default config path and isolated headless storage."""

    home: Path

    @property
    def root(self) -> Path:
        """Return default storage under this test's home."""
        return self.home / ".mindroom" / "headless"

    def invoke(self, *args: str, input_: str | None = None) -> Result:
        """Invoke the real app with captured streams."""
        return CliRunner().invoke(app, ["headless", *args], input=input_)

    def config(self, data: dict[str, Any]) -> Path:
        """Write the config discovered in the working directory."""
        path = self.home / "config.yaml"
        path.write_text(yaml.safe_dump(data))
        return path

    def directory(self, run: dict[str, Any]) -> Path:
        """Locate the persistent session from public state."""
        return self.root / "sessions" / run["session_id"].removeprefix("headless:")


@pytest.fixture(name="cli")
def cli_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    """No discovery from the developer's cwd, home or runtime storage."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MINDROOM_CONFIG_PATH", raising=False)
    monkeypatch.delenv("MINDROOM_HEADLESS_STORAGE_PATH", raising=False)
    monkeypatch.setattr(logging_config, "_library_logging", False)
    return Cli(tmp_path)


def configured_agent(**agent: object) -> dict[str, Any]:
    """Build a roomless scripted-agent config with optional agent overrides."""
    return {
        "administrators": ["@local:localhost"],
        "memory": "none",
        "models": {"default": priced_model()},
        "agents": {"coder": {"display_name": "Coder", "include_default_tools": False, **agent}},
    }


def run_state(result: Result, code: int = 0) -> dict[str, Any]:
    """Assert the command outcome and parse its JSON run snapshot."""
    assert result.exit_code == code, (result.stdout, result.stderr, result.exception)
    run = json.loads(result.stdout)
    assert run["schema"] == "mindroom.headless/v1"
    return run

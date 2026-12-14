"""Launch the authored fake executable and read the wire it observed."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from tests.providers.github_copilot.fake_copilot import MODEL_ID

if TYPE_CHECKING:
    from mindroom.providers.github_copilot.adapter import GitHubCopilotProvider
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


@dataclass(frozen=True)
class FakeCli:
    """A fake runtime, and a log of the requests and events from every process it spawned."""

    root: Path

    @property
    def storage(self) -> Path:
        """Private provider storage, distinct from the fake runtime's own log and script."""
        return self.root / "mindroom_data"

    def entries(self, kind: str | None = None) -> list[dict[str, Any]]:
        """Return the matching records in append order, including the process that saw them."""
        log = self.root / "wire.jsonl"
        if not log.exists():
            return []
        entries = map(json.loads, log.read_text().splitlines())
        return [entry for entry in entries if kind is None or entry["kind"] == kind]

    def rpc(self, method: str) -> list[dict[str, Any]]:
        """Return the requests sent for one JSON-RPC method."""
        return [entry["params"] for entry in self.entries("rpc") if entry["method"] == method]

    def provider(
        self,
        *,
        model: str = MODEL_ID,
        api_key: str | None = None,
        execution_identity: ToolExecutionIdentity | None = None,
        **settings: object,
    ) -> GitHubCopilotProvider:
        """Build the bare adapter with a local executable and no SDK runtime downloads."""
        # Process-level tests use the executable without importing the adapter.
        from mindroom.providers.github_copilot.builder import build_provider  # noqa: PLC0415

        config = ModelConfig(
            provider="github_copilot",
            id=model,
            api_key=api_key,
            extra_kwargs={"cli_path": str(self.root / "copilot"), **settings},
        )
        paths = resolve_runtime_paths(config_path=self.root / "config.yaml", storage_path=self.storage, process_env={})
        return build_provider(config, paths, execution_identity=execution_identity, auto_install=False)


def fake_cli(tmp_path: Path, *turns: dict[str, Any], **scenario: object) -> FakeCli:
    """Author a script with an absolute Python shebang (no reliance on /bin/sh or /usr/bin/env)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "scenario.json").write_text(json.dumps({"turns": turns, **scenario}))
    path = tmp_path / "copilot"
    source = Path(__file__).with_name("fake_copilot.py").read_text()
    path.write_text(f"#!{sys.executable}\n{source}")
    path.chmod(0o755)
    return FakeCli(tmp_path)

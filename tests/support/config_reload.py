"""Orchestrator and configuration reload test helpers."""

import json
from collections.abc import (
    Callable,
    Mapping,
)
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from mindroom.bot import AgentBot
from mindroom.config import runtime as config_runtime
from mindroom.config.load_attempt import ConfigLoad
from mindroom.config.main import Config
from mindroom.config.runtime import load_config
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.orchestration.config_lifecycle import ConfigReloadLifecycle, load_published_config, load_startup_config
from mindroom.response_admission import ResponseAdmissionGate

if TYPE_CHECKING:
    from mindroom.orchestrator import _MultiAgentOrchestrator


class FakeCredentialsManager:
    """Stub credentials manager for tests that need credential lookup."""

    def __init__(
        self,
        credentials_by_service: dict[str, dict[str, object]],
        worker_managers: dict[str, "FakeCredentialsManager"] | None = None,
        *,
        storage_root: Path | None = None,
        current_worker_key: str | None = None,
        current_worker_root: Path | None = None,
    ) -> None:
        self._credentials_by_service = credentials_by_service
        self._worker_managers = worker_managers or {}
        self.storage_root = storage_root or Path("/var/empty/mindroom-fake-storage")
        self.base_path = self.storage_root / "credentials"
        self.shared_base_path = self.base_path
        self.current_worker_key = current_worker_key
        self.current_worker_root = current_worker_root

    def load_credentials(self, service: str) -> dict[str, object]:
        """Return stored credentials for *service*, or empty dict."""
        return self._credentials_by_service.get(service, {})

    def for_worker(self, worker_key: str) -> "FakeCredentialsManager":
        """Return a worker-scoped credentials manager."""
        return self._worker_managers.get(
            worker_key,
            FakeCredentialsManager(
                {},
                storage_root=self.storage_root / "workers" / worker_key,
                current_worker_key=worker_key,
                current_worker_root=self.storage_root / "workers" / worker_key,
            ),
        )

    def shared_manager(self) -> "FakeCredentialsManager":
        """Return the shared credential layer for this fake manager."""
        return self

    def for_primary_runtime_agent_scope(self, agent_name: str) -> "FakeCredentialsManager":
        """Return an empty primary agent-scoped store."""
        return FakeCredentialsManager({}, storage_root=self.storage_root / "primary" / agent_name)

    def for_primary_runtime_scope(self, requester_id: str, agent_name: str | None) -> "FakeCredentialsManager":
        """Return an empty primary requester-scoped store."""
        return FakeCredentialsManager(
            {},
            storage_root=self.storage_root / "primary" / requester_id / (agent_name or ""),
        )


def install_bots(orchestrator: "_MultiAgentOrchestrator", bots: Mapping[str, object]) -> None:
    """Register test bots with a real orchestrator's entity fleet, which owns every managed bot."""
    for entity_name, bot in bots.items():
        orchestrator.fleet.add(entity_name, cast("AgentBot", bot))


def swap_fleet_bot(orchestrator: "_MultiAgentOrchestrator", entity_name: str, bot: object | None) -> None:
    """Swap or drop one fleet bot in place, as a finished replacement or removal leaves it, without its lifecycle."""
    slots = orchestrator.fleet._slots
    if bot is None:
        del slots[entity_name]
    else:
        slots[entity_name].bot = cast("AgentBot", bot)


def orchestrator_runtime_paths(
    storage_path: Path,
    *,
    config_path: Path | None = None,
) -> RuntimePaths:
    """Build an explicit runtime context for orchestrator tests.

    Default the config path to an isolated file under the provided test root so
    callers never fall back to the tracked repo-root config.yaml.
    """
    if config_path is None:
        config_path = storage_path / "config.yaml"
    return resolve_runtime_paths(
        config_path=config_path,
        storage_path=storage_path,
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_NAMESPACE": "",
        },
    )


def load_config_yaml(config_path: Path) -> Config:
    """Load a config YAML file through the production runtime-aware loader."""
    return load_config(resolve_runtime_paths(config_path=Path(config_path).expanduser().resolve()))


def published_config_load(config: Config) -> ConfigLoad:
    """Return a successful load of ``config`` that no newer API commit superseded."""
    return ConfigLoad(
        config=config,
        source_fingerprint=config.source_fingerprint,
        source_files=config.source_files,
        uses_includes=config.uses_includes,
    )


async def initialize_from_config_file(runtime_paths: RuntimePaths) -> "_MultiAgentOrchestrator":
    """Load the config file the way `mindroom run` startup does, then build and initialize the runtime from that load."""
    from mindroom.orchestrator import _MultiAgentOrchestrator  # noqa: PLC0415

    config = await load_startup_config(runtime_paths, api_enabled=True)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config)
    await orchestrator.initialize()
    return orchestrator


def make_config_reload_lifecycle(
    runtime_paths: RuntimePaths,
    *,
    current_config: Config | None = None,
    agent_bots: Mapping[str, AgentBot] | None = None,
    response_admission_gate: ResponseAdmissionGate | None = None,
    load_config: Callable[[], ConfigLoad] | None = None,
    preempt_idle_work: Callable[[], None] = lambda: None,
) -> ConfigReloadLifecycle:
    """Return a running reload lifecycle with stubbed runtime hooks; it loads the config file unless told otherwise."""
    runtime_config = current_config if current_config is not None else Config()
    return ConfigReloadLifecycle(
        runtime_paths=runtime_paths,
        is_running=lambda: True,
        current_config=lambda: runtime_config,
        agent_bots=lambda: agent_bots if agent_bots is not None else {},
        load_config=load_config or partial(load_published_config, runtime_paths, api_enabled=False),
        apply_update_plan=AsyncMock(return_value=True),
        response_admission_gate=response_admission_gate or ResponseAdmissionGate(),
        before_runtime_replacement=AsyncMock(),
        preempt_idle_work=preempt_idle_work,
        rebind_published_config_consumers=MagicMock(),
        finish_reload=AsyncMock(),
        after_reload=AsyncMock(),
    )


def write_concurrent_edit_while_validating(monkeypatch: pytest.MonkeyPatch, config_path: Path, agent_name: str) -> str:
    """Rename ``agent_name`` on disk, as a dashboard save would, while a candidate carrying "Agent change" validates.

    Returns the concurrently written source.
    """
    concurrent = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    concurrent["agents"][agent_name]["display_name"] = "Saved from the dashboard"
    concurrent_source = yaml.safe_dump(concurrent, sort_keys=True)
    validate = config_runtime.validate_config_with_runtime

    def validate_after_concurrent_edit(data: object, runtime_paths: RuntimePaths, **kwargs: object) -> Config:
        if (
            "Agent change" in json.dumps(data, default=str)
            and config_path.read_text(encoding="utf-8") != concurrent_source
        ):
            config_path.write_text(concurrent_source, encoding="utf-8")
        return validate(data, runtime_paths, **kwargs)

    monkeypatch.setattr(config_runtime, "validate_config_with_runtime", validate_after_concurrent_edit)
    return concurrent_source


def assert_refused_for_concurrent_edit(result: str, config_path: Path, concurrent_source: str) -> None:
    """Assert a change was refused because the file changed, keeping the concurrent edit on disk."""
    assert "configuration file changed" in result
    assert "NOT applied" in result
    assert "Invalid configuration" not in result
    assert config_path.read_text(encoding="utf-8") == concurrent_source

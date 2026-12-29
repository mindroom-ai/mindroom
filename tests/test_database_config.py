"""Database defaults, effective configuration, and startup pinning."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from uuid import UUID

import pytest
from pydantic import ValidationError

from mindroom.commands.config_commands import apply_config_change
from mindroom.config.commit import ConfigCommit
from mindroom.config.database import (
    DatabaseDefaultsConfig,
    PostgresPoolConfig,
    ResolvedStoreDatabase,
    StoreDatabaseConfig,
    resolve_store_database,
)
from mindroom.config.main import Config
from mindroom.constants import RuntimePaths
from mindroom.database_runtime import (
    clear_pinned_database_settings,
    get_pinned_database_settings,
    pending_database_restart,
    pin_database_settings,
)
from mindroom.orchestrator import main
from mindroom.postgres_utils import PostgresPoolSettings
from mindroom.runtime_env_policy import (
    is_trusted_tool_runtime_env_file_name,
    is_trusted_tool_runtime_process_env_name,
    isolated_worker_runtime_env,
    public_worker_startup_env,
)
from mindroom.startup_errors import PermanentStartupError
from mindroom.startup_pinned_settings import has_pending_restart

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_SHARED_ENV = "MINDROOM_DATABASE_URL"
_SESSION_ENV = "MINDROOM_SESSION_STORAGE_DATABASE_URL"
_WORKFLOW_ENV = "MINDROOM_WORKFLOW_RUNS_DATABASE_URL"
_SHARED_URL = "postgresql://test.invalid/shared"
_SESSION_URL = "postgresql://test.invalid/sessions"
_GENERATION = "fe04dc42-cd70-48cd-ab0c-a17acc292d12"


@pytest.fixture
def paths(tmp_path: Path) -> Iterator[RuntimePaths]:
    """Give tests an isolated root and both layers of runtime env."""
    paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        process_env={_SHARED_ENV: _SHARED_URL, _SESSION_ENV: _SESSION_URL},
        env_file_values={_SHARED_ENV: "postgresql://test.invalid/env-file-default", _WORKFLOW_ENV: _SHARED_URL},
    )
    yield paths
    clear_pinned_database_settings(paths)


def test_default_config_stays_on_sqlite_without_reading_env(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero-config instance does not read even a set PostgreSQL env var."""
    config = Config()
    assert config.database.database_url_env == _SHARED_ENV
    assert config.database.postgres_schema is None
    assert config.database.pool.to_settings() == PostgresPoolSettings()
    monkeypatch.setattr(RuntimePaths, "env_value", lambda *_: pytest.fail("SQLite read the runtime env"))
    sqlite = ResolvedStoreDatabase(backend="sqlite")
    assert resolve_store_database(config, paths, "session_storage") == sqlite
    assert resolve_store_database(config, paths, "workflow_runs") == sqlite
    assert config.event_journal.backend == "sqlite"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("database", {"backend": "postgres"}),
        ("database", {"database_url": _SHARED_URL}),
        ("session_storage", {"database_url": _SESSION_URL}),
        ("workflow_runs", {"database_url": _SHARED_URL}),
        ("database", {"pool": {"unrecognized_option": 1}}),
    ],
)
def test_database_config_forbids_extra_fields(field: str, value: dict[str, object]) -> None:
    """There is no global backend choice and inline connection secrets are not accepted."""
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Config.model_validate({field: value})


@pytest.mark.parametrize("schema", ["pg_catalog", "pg_custom", "information_schema", "UPPER", "a-b", "x.y", "a\n"])
def test_config_validates_schemas_at_both_levels(schema: str) -> None:
    """Shared defaults and store overrides both reject invalid or reserved names."""
    for model in (DatabaseDefaultsConfig, StoreDatabaseConfig):
        with pytest.raises(ValidationError, match="postgres_schema"):
            model(postgres_schema=schema)


@pytest.mark.parametrize(
    "name",
    ["PG_DSN", "lower_DATABASE_URL", "1_DATABASE_URL", "A-B_DATABASE_URL", " DATABASE_URL", ""],
)
def test_config_requires_secret_filtered_env_identifiers(name: str) -> None:
    """Require conventional DSN names and strict env var syntax."""
    for model in (DatabaseDefaultsConfig, StoreDatabaseConfig):
        with pytest.raises(ValidationError, match="database_url_env"):
            model(database_url_env=name)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_size": -1},
        {"max_size": 0},
        {"min_size": 3, "max_size": 2},
        {"connect_timeout_seconds": 0},
        {"acquire_timeout_seconds": -1},
        {"max_idle_seconds": 0},
        {"max_lifetime_seconds": float("inf")},
        {"statement_timeout_ms": -1},
    ],
)
def test_pool_config_rejects_invalid_limits(kwargs: dict[str, float]) -> None:
    """Fail on invalid pool limits at config validation, before importing the driver."""
    with pytest.raises(ValidationError):
        PostgresPoolConfig.model_validate(kwargs)


def test_resolve_store_inheritance_and_overrides(paths: RuntimePaths) -> None:
    """Resolve store overrides independently; a pool override replaces the shared pool settings."""
    config = Config.model_validate(
        {
            "database": {"postgres_schema": "_shared", "pool": {"max_size": 3}},
            "session_storage": {
                "backend": "postgres",
                "database_url_env": _SESSION_ENV,
                "postgres_schema": "sessions_2",
                "pool": {"statement_timeout_ms": 0, "prepared_statements": False},
                "expected_generation": _GENERATION,
            },
            "workflow_runs": {"backend": "postgres"},
        },
    )
    session = resolve_store_database(config, paths, "session_storage")
    assert session == ResolvedStoreDatabase(
        backend="postgres",
        database_url_env=_SESSION_ENV,
        database_url=_SESSION_URL,
        postgres_schema="sessions_2",
        pool=PostgresPoolSettings(statement_timeout_ms=0, prepared_statements=False),
        expected_generation=UUID(_GENERATION),
    )
    assert _SESSION_URL not in repr(session)
    assert resolve_store_database(config, paths, "workflow_runs") == ResolvedStoreDatabase(
        backend="postgres",
        database_url_env=_SHARED_ENV,
        database_url=_SHARED_URL,
        postgres_schema="_shared",
        pool=PostgresPoolSettings(max_size=3),
    )


def test_structured_save_round_trips_expected_generation(paths: RuntimePaths) -> None:
    """Saving an unrelated edit preserves UUIDs in YAML that the next startup can load."""
    original = ConfigCommit.from_source(
        f"session_storage:\n  expected_generation: {_GENERATION}\nworkflow_runs:\n  expected_generation: {_GENERATION}\n",
        paths,
    )
    payload = original.config.authored_model_dump()
    payload["timezone"] = "Europe/Amsterdam"

    saved = ConfigCommit.from_payload(payload, paths)
    loaded = ConfigCommit.from_source(saved.source, paths).config

    assert loaded.timezone == "Europe/Amsterdam"
    assert loaded.session_storage.expected_generation == UUID(_GENERATION)
    assert loaded.workflow_runs.expected_generation == UUID(_GENERATION)


@pytest.mark.parametrize("explicit_value", [None, "", " \t "])
def test_missing_explicit_env_never_falls_back(paths: RuntimePaths, explicit_value: str | None) -> None:
    """An explicit but unset store DSN must not open the shared database."""
    process_env = {_SHARED_ENV: _SHARED_URL}
    if explicit_value is not None:
        process_env[_SESSION_ENV] = explicit_value
    paths = replace(paths, process_env=process_env)
    config = Config(workflow_runs=StoreDatabaseConfig(backend="postgres", database_url_env=_SESSION_ENV))
    with pytest.raises(ValueError, match=rf"workflow_runs requires {_SESSION_ENV}\b"):
        pin_database_settings(config, paths)
    assert get_pinned_database_settings(paths) is None


def test_store_dsn_env_vars_stay_out_of_worker_and_tool_env() -> None:
    """Built-in and custom DSN keys are withheld from worker manifests and tools."""
    dsns = dict.fromkeys(
        (_SHARED_ENV, _SESSION_ENV, _WORKFLOW_ENV, "DATABASE_URL", "MINDROOM_CUSTOM_DATABASE_URL"),
        _SHARED_URL,
    )
    assert not public_worker_startup_env(dsns)
    assert not isolated_worker_runtime_env(dsns)
    assert not any(is_trusted_tool_runtime_process_env_name(key) for key in dsns)
    assert not any(is_trusted_tool_runtime_env_file_name(key) for key in dsns)


def test_pin_matches_normalized_storage_root_and_ignores_inert_edits(paths: RuntimePaths) -> None:
    """Pins follow the physical storage root, not config filenames or environment identity."""
    pinned = pin_database_settings(Config(), paths)
    alias = replace(
        paths,
        config_path=paths.config_dir / "other.yaml",
        storage_root=paths.storage_root / ".." / "storage",
    )
    other = replace(paths, storage_root=paths.storage_root.with_name("other"))
    edited = Config.model_validate(
        {
            "database": {"database_url_env": "MISSING_DATABASE_URL", "postgres_schema": "new_default"},
            "session_storage": {"database_url_env": "ALSO_MISSING_DATABASE_URL", "postgres_schema": "new_session"},
            "workflow_runs": {"pool": {"max_size": 10}, "expected_generation": _GENERATION},
        },
    )
    assert get_pinned_database_settings(alias) is pinned
    assert get_pinned_database_settings(other) is None
    assert not pending_database_restart(edited, alias)
    assert not has_pending_restart(edited, alias)
    clear_pinned_database_settings(alias)
    assert get_pinned_database_settings(paths) is None


@pytest.mark.parametrize("store", ["session_storage", "workflow_runs"])
@pytest.mark.parametrize(
    "edit",
    [
        {"backend": "sqlite"},
        {"postgres_schema": "different"},
        {"database_url_env": _WORKFLOW_ENV},  # Same URL, different environment source.
        {"database_url_env": "MISSING_DATABASE_URL"},
        {"pool": {"prepared_statements": False}},
        {"expected_generation": _GENERATION},
    ],
)
def test_active_postgres_edits_are_pending(
    paths: RuntimePaths,
    store: Literal["session_storage", "workflow_runs"],
    edit: dict[str, object],
) -> None:
    """Detect changed effective settings in either store without replacing the startup pin."""
    authored = {"backend": "postgres"}
    config = Config.model_validate({store: authored})
    edited = Config.model_validate({store: {**authored, **edit}})
    assert not pending_database_restart(edited, paths)
    pinned = pin_database_settings(config, paths)
    assert not pending_database_restart(config, paths)
    assert pending_database_restart(edited, paths)
    assert has_pending_restart(edited, paths)
    assert get_pinned_database_settings(paths) is pinned
    assert getattr(pinned, store).database_url == _SHARED_URL


def test_edits_compare_effective_defaults_and_runtime_dsn(paths: RuntimePaths) -> None:
    """Changing a shared setting only matters when an active store inherits it."""
    config = Config(workflow_runs=StoreDatabaseConfig(backend="postgres", postgres_schema="fixed"))
    pin_database_settings(config, paths)
    config.database.postgres_schema = "ignored_default"
    assert not pending_database_restart(config, paths)
    changed_env = replace(paths, process_env={_SHARED_ENV: _SESSION_URL})
    assert pending_database_restart(config, changed_env)
    config.database.pool.max_size = 4
    assert pending_database_restart(config, paths)


@pytest.mark.asyncio
async def test_sqlite_to_postgres_reports_restart_on_saved_command(paths: RuntimePaths) -> None:
    """Save the new backend, warn about restart, and leave both startup settings in force."""
    paths.config_path.write_text("{}\n", encoding="utf-8")
    pinned = pin_database_settings(Config(), paths)
    response = await apply_config_change("session_storage.backend", "postgres", paths)
    assert "Configuration updated successfully" in response
    assert "database changes apply after MindRoom restarts" in response
    assert "will affect new agent interactions" not in response
    assert "backend: postgres" in paths.config_path.read_text(encoding="utf-8")
    edited = Config(session_storage=StoreDatabaseConfig(backend="postgres"))
    assert pending_database_restart(edited, paths)
    assert has_pending_restart(edited, paths)
    assert get_pinned_database_settings(paths) is pinned


@pytest.mark.asyncio
async def test_runtime_refuses_start_when_store_database_url_is_missing(paths: RuntimePaths) -> None:
    """A missing startup DSN reaches the CLI as a permanent configuration error."""
    paths.config_path.write_text(
        "workflow_runs:\n  backend: postgres\n  database_url_env: MISSING_DATABASE_URL\n",
        encoding="utf-8",
    )
    with pytest.raises(PermanentStartupError, match="workflow_runs requires MISSING_DATABASE_URL"):
        await main(log_level="ERROR", runtime_paths=paths, api=False)
    assert get_pinned_database_settings(paths) is None


@pytest.mark.asyncio
async def test_runtime_pins_at_startup_and_clears_on_failed_start(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real startup path publishes both settings before preparing configured storage."""
    paths.config_path.write_text("workflow_runs:\n  backend: postgres\n", encoding="utf-8")

    async def inspect_pin(runtime_paths: RuntimePaths, startup: Config, **_kwargs: object) -> tuple[str, ...]:
        pinned = get_pinned_database_settings(runtime_paths)
        assert pinned is not None
        assert pinned.session_storage.backend == "sqlite"
        assert pinned.workflow_runs == resolve_store_database(startup, runtime_paths, "workflow_runs")
        assert pinned.workflow_runs.database_url == _SHARED_URL
        msg = "stop before storage preparation"
        raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.orchestrator.prepare_configured_storage", inspect_pin)
    with pytest.raises(RuntimeError, match="stop before storage preparation"):
        await main(log_level="ERROR", runtime_paths=paths, api=False)
    assert get_pinned_database_settings(paths) is None

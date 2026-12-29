"""The one-time startup cleanups of tool settings saved with former insecure defaults or placements."""

from __future__ import annotations

import base64
import os
import stat
from typing import TYPE_CHECKING

import pytest

from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.legacy_tool_credentials import migrate_tool_credential_defaults
from mindroom.credentials.manager import (
    CredentialsManager,
    _reset_credentials_manager_cache,
    get_runtime_credentials_manager,
)
from mindroom.orchestration import storage_preparation
from mindroom.runtime_env_policy import CREDENTIALS_ENCRYPTION_KEY_ENV
from mindroom.storage_format import finalize_storage_format

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths


@pytest.fixture(autouse=True)
def _fresh_credentials_managers() -> Iterator[None]:
    _reset_credentials_manager_cache()
    yield
    _reset_credentials_manager_cache()


def _runtime(tmp_path: Path, env: dict[str, str] | None = None) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    return resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env=env or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
async def test_startup_drops_saved_daytona_verify_ssl_false_once(tmp_path: Path, *, encrypted: bool) -> None:
    """Every stored Daytona `verify_ssl: false` is dropped once; other settings and later choices are kept."""
    env = {CREDENTIALS_ENCRYPTION_KEY_ENV: base64.urlsafe_b64encode(b"k" * 32).decode()} if encrypted else {}
    runtime_paths = _runtime(tmp_path, env)
    primary = get_runtime_credentials_manager(runtime_paths)
    worker_credentials = primary.for_worker("v1:tenant:user:@alice:example.org")
    worker_shared = worker_credentials.shared_manager()
    legacy = {"api_key": "dt-secret", "api_url": "https://api.daytona.io", "verify_ssl": False, "persistent": True}
    primary.save_credentials("daytona", legacy)
    worker_credentials.save_credentials("daytona", legacy)
    worker_shared.save_credentials("daytona", legacy)
    primary.save_credentials("custom_api", {"api_key": "sk", "verify_ssl": False})

    await migrate_tool_credential_defaults(runtime_paths)

    migrated = {"api_key": "dt-secret", "api_url": "https://api.daytona.io", "persistent": True}
    assert primary.load_credentials("daytona") == migrated
    # Daytona only runs in the primary, so the worker's own copy is deleted rather than migrated.
    assert worker_credentials.load_credentials("daytona") is None
    assert worker_shared.load_credentials("daytona") == migrated
    assert primary.load_credentials("custom_api") == {"api_key": "sk", "verify_ssl": False}
    if encrypted:
        assert b"dt-secret" not in primary.get_credentials_path("daytona").read_bytes()

    # A false saved deliberately after the upgrade survives later restarts.
    primary.save_credentials("daytona", {**migrated, "verify_ssl": False})
    await migrate_tool_credential_defaults(runtime_paths)

    assert primary.load_credentials("daytona") == {**migrated, "verify_ssl": False}


@pytest.mark.asyncio
async def test_existing_tool_cleanup_receipts_do_not_open_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unconverged boots still write private receipts; converged boots check them without store hardening."""
    paths = _runtime(tmp_path)
    await migrate_tool_credential_defaults(paths)
    directory = paths.storage_root / "credentials"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    receipts = list(directory.glob(".*.json"))
    assert len(receipts) == 2
    assert all(stat.S_IMODE(receipt.stat().st_mode) == 0o600 for receipt in receipts)
    _reset_credentials_manager_cache()

    def unexpected_open(*_args: object, **_kwargs: object) -> None:
        pytest.fail("receipt check opened the credentials manager")

    monkeypatch.setattr(CredentialsManager, "__init__", unexpected_open)
    await migrate_tool_credential_defaults(paths)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
@pytest.mark.asyncio
async def test_existing_tool_cleanup_receipts_survive_credentials_directory_repair(tmp_path: Path) -> None:
    """Repair a restored directory with no search bit and honor its existing receipts."""
    paths = _runtime(tmp_path)
    await migrate_tool_credential_defaults(paths)
    directory = paths.storage_root / "credentials"
    receipts = {path: path.stat().st_ino for path in directory.glob(".*.json")}
    assert len(receipts) == 2
    _reset_credentials_manager_cache()

    directory.chmod(0o600)
    try:
        await migrate_tool_credential_defaults(paths)
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700
        assert {path: path.stat().st_ino for path in receipts} == receipts
    finally:
        directory.chmod(0o700)


@pytest.mark.asyncio
async def test_current_startup_fails_if_credentials_cannot_be_secured_after_probes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readable receipts do not permit an insecure credential directory on an already-current volume."""
    paths = _runtime(tmp_path)
    await migrate_tool_credential_defaults(paths)
    statuses = finalize_storage_format(paths)
    assert statuses[0].v2_converged
    _reset_credentials_manager_cache()
    probes_started = False

    def start_probes() -> None:
        nonlocal probes_started
        probes_started = True

    def fail_to_harden(*_args: object, **_kwargs: object) -> None:
        assert probes_started
        msg = "Cannot secure credential path"
        raise PermissionError(msg)

    monkeypatch.setattr(CredentialsManager, "__init__", fail_to_harden)
    with pytest.raises(PermissionError, match="Cannot secure credential path"):
        await storage_preparation.prepare_runtime_storage(paths, start_probes=start_probes, initial_statuses=statuses)


@pytest.mark.asyncio
async def test_startup_deletes_worker_copies_of_primary_only_tool_settings_once(tmp_path: Path) -> None:
    """Worker copies of settings for tools that never run in a worker are deleted once; every other store is kept."""
    runtime_paths = _runtime(tmp_path)
    primary = get_runtime_credentials_manager(runtime_paths)
    shared_worker = primary.for_worker("v1:default:shared:general")
    user_worker = primary.for_worker("v1:default:user:@alice:example.org")
    slack = {"token": "xoxb-secret"}
    shared_worker.save_credentials("slack", slack)
    user_worker.save_credentials("sql", {"password": "db-secret"})
    user_worker.save_credentials("matrix_voice_message", {"api_key": "room-only-secret"})
    shared_worker.save_credentials("shell", {"extra_env_passthrough": "PATH"})
    shared_worker.save_credentials("custom_api", {"api_key": "worker-key"})
    shared_worker.shared_manager().save_credentials("slack", slack)
    primary.save_credentials("slack", slack)
    primary.for_primary_runtime_agent_scope("general").save_credentials("slack", slack)

    await migrate_tool_credential_defaults(runtime_paths)

    assert shared_worker.list_services() == ["custom_api", "shell"]
    assert user_worker.list_services() == []
    assert shared_worker.shared_manager().load_credentials("slack") == slack
    assert primary.load_credentials("slack") == slack
    assert primary.for_primary_runtime_agent_scope("general").load_credentials("slack") == slack

    # The cleanup runs once; a later document is not the former dashboard placement.
    shared_worker.save_credentials("slack", slack)
    await migrate_tool_credential_defaults(runtime_paths)

    assert shared_worker.load_credentials("slack") == slack


@pytest.mark.asyncio
async def test_a_worker_store_that_cannot_be_cleaned_keeps_the_cleanup_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker store whose copy cannot be deleted is retried at the next start instead of being forgotten."""
    runtime_paths = _runtime(tmp_path)
    worker = get_runtime_credentials_manager(runtime_paths).for_worker("v1:default:shared:general")
    worker.save_credentials("slack", {"token": "xoxb-secret"})
    real_unlink = os.unlink

    def refuse_unlink(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "unlink", refuse_unlink)
    await migrate_tool_credential_defaults(runtime_paths)
    assert worker.load_credentials("slack") == {"token": "xoxb-secret"}

    monkeypatch.setattr(os, "unlink", real_unlink)
    await migrate_tool_credential_defaults(runtime_paths)
    assert worker.load_credentials("slack") is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
@pytest.mark.asyncio
async def test_a_worker_store_hidden_from_discovery_keeps_the_cleanup_pending(tmp_path: Path) -> None:
    """A worker root that worker code made unsearchable hides its store only until the next start."""
    runtime_paths = _runtime(tmp_path)
    worker = get_runtime_credentials_manager(runtime_paths).for_worker("v1:default:shared:general")
    worker.save_credentials("slack", {"token": "xoxb-secret"})
    worker_root = worker.base_path.parent
    worker_root.chmod(0)
    try:
        await migrate_tool_credential_defaults(runtime_paths)
    finally:
        worker_root.chmod(0o700)
    assert worker.load_credentials("slack") == {"token": "xoxb-secret"}

    await migrate_tool_credential_defaults(runtime_paths)
    assert worker.load_credentials("slack") is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
@pytest.mark.asyncio
async def test_a_worker_copy_that_cannot_be_inspected_keeps_the_cleanup_pending(tmp_path: Path) -> None:
    """A worker store that can be listed but whose entries cannot be inspected is retried at the next start."""
    runtime_paths = _runtime(tmp_path)
    worker = get_runtime_credentials_manager(runtime_paths).for_worker("v1:default:shared:general")
    worker.save_credentials("slack", {"token": "xoxb-secret"})
    # Without search permission the store can still be opened and listed, but none of its entries can be inspected.
    worker.base_path.chmod(0o400)
    try:
        await migrate_tool_credential_defaults(runtime_paths)
    finally:
        worker.base_path.chmod(0o700)
    assert worker.load_credentials("slack") == {"token": "xoxb-secret"}

    await migrate_tool_credential_defaults(runtime_paths)
    assert worker.load_credentials("slack") is None


@pytest.mark.asyncio
async def test_startup_keeps_daytona_settings_that_already_verify(tmp_path: Path) -> None:
    """Settings that verify, or never saved the field, are left byte-for-byte alone."""
    runtime_paths = _runtime(tmp_path)
    primary = get_runtime_credentials_manager(runtime_paths)
    primary.save_credentials("daytona", {"api_key": "dt-secret", "verify_ssl": True})
    before = primary.get_credentials_path("daytona").read_bytes()

    await migrate_tool_credential_defaults(runtime_paths)

    assert primary.get_credentials_path("daytona").read_bytes() == before


class _CleanupRanError(Exception):
    """Raised by the stand-in cleanup to stop startup right after it runs."""


@pytest.mark.asyncio
async def test_startup_cleans_up_before_credentials_are_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup runs the cleanup before any credential work."""
    runtime_paths = _runtime(tmp_path)

    async def cleanup(paths: RuntimePaths, **_kwargs: object) -> None:
        assert paths == runtime_paths
        raise _CleanupRanError

    monkeypatch.setattr(storage_preparation, "migrate_tool_credential_defaults", cleanup)
    with pytest.raises(_CleanupRanError):
        await storage_preparation.prepare_runtime_storage(runtime_paths)


@pytest.mark.asyncio
async def test_unreadable_documents_keep_the_cleanup_pending(tmp_path: Path) -> None:
    """A document encrypted under another key is counted, and the receipt waits until it can be cleaned too."""
    right_key = base64.urlsafe_b64encode(b"r" * 32).decode()
    wrong_key = base64.urlsafe_b64encode(b"w" * 32).decode()
    right = _runtime(tmp_path, {CREDENTIALS_ENCRYPTION_KEY_ENV: right_key})
    get_runtime_credentials_manager(right).save_credentials("daytona", {"api_key": "dt-secret", "verify_ssl": False})
    stored = get_runtime_credentials_manager(right).get_credentials_path("daytona").read_bytes()
    receipt = get_runtime_credentials_manager(right).base_path / ".daytona-verify-ssl-default-dropped.json"

    await migrate_tool_credential_defaults(_runtime(tmp_path, {CREDENTIALS_ENCRYPTION_KEY_ENV: wrong_key}))

    assert get_runtime_credentials_manager(right).get_credentials_path("daytona").read_bytes() == stored
    assert not receipt.exists()

    await migrate_tool_credential_defaults(right)

    assert get_runtime_credentials_manager(right).load_credentials("daytona") == {"api_key": "dt-secret"}
    assert receipt.exists()

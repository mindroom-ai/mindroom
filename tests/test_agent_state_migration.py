"""The v2 bridge moves bytes before opening stores and never trusts worker state again."""

from __future__ import annotations

import json
import os
import socket
import stat
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest

from mindroom import storage_format
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.constants import primary_records_dir, resolve_runtime_paths
from mindroom.custom_tools.browser import BrowserTools, _profile_dir
from mindroom.headless import _prepare_persistent_storage
from mindroom.history.session_context import create_scope_session_storage
from mindroom.history.types import HistoryScope
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix_rtc.transcript import CallTranscript
from mindroom.memory.vector_store import open_vector_memory, vector_memory_path
from mindroom.orchestration import agent_state_migration
from mindroom.orchestration.config_lifecycle import load_startup_config
from mindroom.orchestration.storage_preparation import prepare_configured_storage, prepare_runtime_storage
from mindroom.path_confinement import LinuxMount
from mindroom.private_storage.private_instance_identity_store import (
    PRIVATE_INSTANCE_RECORD_FILENAME,
    load_private_instance_identity,
    private_instance_record_path,
    scan_private_instances_for_agent,
)
from mindroom.runtime_resolution import resolve_agent_runtime, resolve_agent_storage
from mindroom.session_storage import legacy_agno3_conversion, preflight
from mindroom.session_storage.agent_storage import create_agent_state_storage, create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.storage_format import StorageFormatError, check_storage_format, finalize_storage_format
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.support.sessions import seed_session

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.session_storage.schema import TableNames
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


def _setup(tmp_path: Path) -> tuple[RuntimePaths, Config]:
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "store", process_env={})
    config = Config.model_validate(
        {
            "memory": {"backend": "none"},
            "agents": {
                "shared": {"display_name": "Shared", "role": "Test"},
                "private": {"display_name": "Private", "role": "Test", "private": {"per": "user", "root": "data/old"}},
            },
        },
    )
    return paths, config


def _identity(paths: RuntimePaths) -> ToolExecutionIdentity:
    return build_requester_execution_identity(
        agent_name="private",
        runtime_paths=paths,
        requester_id="@alice:example.org",
    )


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _owner(worker_key: str, requester: str = "@alice:example.org") -> bytes:
    return json.dumps(
        {
            "format": "mindroom-private-instance",
            "version": 1,
            "worker_key": worker_key,
            "requester_id": requester,
        },
    ).encode()


@pytest.mark.asyncio
async def test_upgrade_moves_bytes_before_open_and_seals_worker_trees(  # noqa: PLR0915 - two startups against the same volume
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use real startup, a real SQLite file, an old unprotected owner, and nested workspace content."""
    paths, config = _setup(tmp_path)
    root = paths.storage_root
    _write(root / "tracking/storage_format.json", b'{"format_version": 1}')
    private = resolve_agent_storage("private", config, paths, _identity(paths))
    private_legacy = root / private.scope_path
    worker_key = private.execution.worker_key
    assert worker_key is not None
    worker_owner = _write(private_legacy.parent / PRIVATE_INSTANCE_RECORD_FILENAME, _owner(worker_key))
    namespace_files = [
        _write(root / "agents/README.md", b"bookkeeping"),
        _write(root / "private_instances/README.md", b"bookkeeping"),
        _write(private_legacy.parent / ".mindroom-private-instance.lock", b"bookkeeping"),
    ]
    old_workspace = resolve_agent_runtime("private", config, paths, _identity(paths)).workspace.root
    workspace_note = _write(old_workspace / "note.md", b"workspace")
    private_config = config.agents["private"].private
    assert private_config is not None
    private_config.root = "data/new"
    assert (
        resolve_agent_runtime("private", config, paths, _identity(paths)).workspace.root == private_legacy / "data/new"
    )
    unknown = _write(private_legacy / "data/archive", b"unknown path")
    symlink = old_workspace / "note-link"
    symlink.symlink_to(workspace_note.name)
    unconfigured = private_legacy.parent / "no_longer_configured"
    retained = _write(unconfigured / "home/file", b"unknown workspace")
    unconfigured_state = _write(unconfigured / "chroma/retained", b"old state")
    _write(private_legacy / "sessions/backup", b"old bytes")
    preflight._archive_sessions(private_legacy / "sessions", frozenset())
    [archive_dir] = private_legacy.glob("sessions.incompatible-*")
    old_archive = archive_dir / "backup"
    hardlink = workspace_note.with_name("archive-link")
    hardlink.hardlink_to(old_archive)
    old_inode = old_archive.stat().st_ino
    old_store = create_agent_state_storage("shared", root / "agents/shared")
    original_prepare = legacy_agno3_conversion._prepare_at_startup
    opened: list[Path] = []

    def prepare(
        path: Path,
        names: TableNames,
        owner: HistoryScope | None,
        pending: list[str] | None,
        *,
        defer: bool,
    ) -> bool:
        assert path.is_relative_to(root / "agent_state")
        opened.append(path)
        return original_prepare(path, names, owner, pending, defer=defer)

    monkeypatch.setattr(legacy_agno3_conversion, "_prepare_at_startup", prepare)

    async def before_conversion() -> None:
        assert not old_store.path.exists()
        assert not old_archive.exists()
        assert unknown.exists()
        assert worker_owner.read_bytes() == _owner(worker_key)
        assert not unconfigured_state.exists()
        assert load_private_instance_identity(root, private_legacy.parent) is None
        assert agent_state_migration._agent_state_migration_complete(root)

    blockers = await prepare_runtime_storage(paths, before_conversion=before_conversion)
    assert opened == [root / "agent_state/agents/shared/sessions/shared.db"]
    blockers += await prepare_configured_storage(paths, config)
    assert not blockers
    assert finalize_storage_format(paths, blockers=blockers)[0].format_version == 2
    archive = private.state_root / old_archive.relative_to(private_legacy)
    assert archive.read_bytes() == b"old bytes"
    assert archive.stat().st_ino != old_inode
    assert archive.stat().st_nlink == 1
    hardlink.write_bytes(b"changed by worker")
    assert archive.read_bytes() == b"old bytes"
    assert unknown.read_bytes() == b"unknown path"
    assert not (private.state_root / "data").exists()
    assert all(path.read_bytes() == b"bookkeeping" for path in namespace_files)
    assert workspace_note.read_bytes() == b"workspace"
    assert symlink.is_symlink()
    assert symlink.read_bytes() == b"workspace"
    assert retained.read_bytes() == b"unknown workspace"
    assert (private.state_root.parent / "no_longer_configured/chroma/retained").read_bytes() == b"old state"

    planted = [
        _write(old_store.path, b"not a database"),
        _write(private_legacy / "sessions/forged.db", b"not another database"),
        _write(worker_owner, _owner(worker_key, "@other:example.org")),
        _write(root / "agents/shared/invited_rooms.json", b'["!planted:example.org"]'),
    ]
    # Even if a previous bridge receipt was lost, v2 must not run that older import again.
    (root / "tracking/state_root_records_moved.json").unlink()
    assert not await prepare_runtime_storage(paths)
    assert not await prepare_configured_storage(paths, config)
    assert all(path.is_file() for path in planted)
    assert not (private.state_root / "sessions/forged.db").exists()
    assert not (root / "tracking/agents/shared/invited_rooms.json").exists()
    [instance] = scan_private_instances_for_agent(root, "private", "user").instances
    assert instance.requester_id is None


@pytest.mark.asyncio
async def test_upgrade_keeps_authored_workspace_with_session_archive_prefix(tmp_path: Path) -> None:
    """A valid v1 workspace still exists and can be loaded by the startup config reader after migration."""
    paths, previous_config = _setup(tmp_path)
    root = paths.storage_root
    _write(root / "tracking/storage_format.json", b'{"format_version": 1}')
    private = resolve_agent_storage("private", previous_config, paths, _identity(paths))
    legacy_agent = root / private.scope_path
    workspace = legacy_agent / "sessions.incompatible-project"
    note = _write(workspace / "note.md", b"kept on the workspace mount")
    archive_lookalike = _write(legacy_agent / f"sessions.incompatible-{'0' * 32}", b"not a directory")
    paths.config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: test-model\n"
        "agents:\n  private:\n    display_name: Private\n"
        "    private:\n      per: user\n      root: sessions.incompatible-project\n",
        encoding="utf-8",
    )

    async def load_config() -> None:
        config = await load_startup_config(paths, api_enabled=False)
        assert resolve_agent_runtime("private", config, paths, _identity(paths)).workspace.root == workspace
        assert note.read_bytes() == b"kept on the workspace mount"

    assert not await prepare_runtime_storage(paths, before_conversion=load_config)
    assert archive_lookalike.read_bytes() == b"not a directory"
    assert not (private.state_root / workspace.name).exists()


@pytest.mark.parametrize("kind", ["symlink", "fifo", "socket"])
def test_bridge_refuses_non_regular_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """None of the three entry types is safe to copy, even if its apparent target stays within storage."""
    entry = tmp_path / "agents/shared/sessions/blocked"
    entry.parent.mkdir(parents=True)
    target = _write(tmp_path / "sentinel", b"untouched")
    with socket.socket(socket.AF_UNIX) as listener:
        if kind == "symlink":
            entry.symlink_to(target)
        elif kind == "fifo":
            os.mkfifo(entry)
        else:
            monkeypatch.chdir(entry.parent)
            listener.bind(entry.name)
        with pytest.raises(StorageFormatError, match=r"blocked: .*blocked: .*symlink or special file"):
            agent_state_migration.migrate_agent_state(tmp_path)
    assert not (tmp_path / "agent_state/agents/shared/sessions/blocked").exists()
    assert target.read_bytes() == b"untouched"
    assert not agent_state_migration._agent_state_migration_complete(tmp_path)


@pytest.mark.parametrize(
    "relative",
    ["agents/example", "private_instances", "private_instances/unverified", "private_instances/user/example"],
)
def test_bridge_refuses_unverified_namespace_symlinks(tmp_path: Path, relative: str) -> None:
    """Skipping regular bookkeeping files does not permit redirected namespaces or scope directories."""
    target = tmp_path / "elsewhere"
    target.mkdir()
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=True)
    with pytest.raises(StorageFormatError, match="Agent state v2 migration blocked"):
        agent_state_migration.migrate_agent_state(tmp_path)
    assert path.is_symlink()
    assert not (tmp_path / "agent_state").exists()


@pytest.mark.parametrize(
    "target_kind",
    [
        "missing",
        "file",
        "primary",
        "primary-parent",
        "primary-state",
        "tracking",
        "private",
        "linked-agent",
        "linked-sessions",
    ],
)
def test_bridge_refuses_unsafe_linked_agents_namespace(tmp_path: Path, target_kind: str) -> None:
    """A link must name a disjoint directory, and only the operator can redirect the namespace itself."""
    root = tmp_path / "store"
    root.mkdir()
    target = tmp_path / "linked"
    if target_kind in {"linked-agent", "linked-sessions"}:
        link = target / ("code" if target_kind == "linked-agent" else "code/sessions")
        link.parent.mkdir(parents=True)
        link.symlink_to(tmp_path, target_is_directory=True)
    elif target_kind == "file":
        _write(target, b"not a directory")
    elif target_kind == "primary":
        target = root
    elif target_kind == "primary-parent":
        target = root.parent
    elif target_kind == "primary-state":
        target = root / "agent_state"
        target.mkdir()
    elif target_kind in {"tracking", "private"}:
        target = root / ("tracking/staging" if target_kind == "tracking" else "private_instances")
        target.mkdir(parents=True)
    (root / "agents").symlink_to(target, target_is_directory=True)

    with pytest.raises(StorageFormatError, match="Agent state v2 migration blocked"):
        agent_state_migration.migrate_agent_state(root)
    assert not agent_state_migration._agent_state_migration_complete(root)


@pytest.mark.parametrize("target_name", ["workspace-volume", "teams"])
def test_bridge_refuses_linked_agents_inside_storage_before_moving_state(tmp_path: Path, target_name: str) -> None:
    """Neither legacy agent history nor team history may move through a same-volume agents link."""
    paths, config = _setup(tmp_path)
    root = paths.storage_root
    agent_store = create_agent_state_storage("shared", root / "workspace-volume/shared")
    team_store = create_scope_session_storage(
        scope=HistoryScope(kind="team", scope_id="crew"),
        config=config,
        runtime_paths=paths,
        execution_identity=None,
    )
    seed_session(agent_store, ConversationSession(kind="agent", owner_id="shared", session_id="agent-history"))
    seed_session(team_store, ConversationSession(kind="team", owner_id="crew", session_id="team-history"))
    original = {store.path: store.path.read_bytes() for store in (agent_store, team_store)}
    target = root / target_name
    link = root / "agents"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(StorageFormatError, match="agents: linked agents directory overlaps the primary storage root"):
        agent_state_migration.migrate_agent_state(root)

    assert link.readlink() == target
    assert not (root / "agent_state").exists()
    assert not agent_state_migration._agent_state_migration_complete(root)
    for path, contents in original.items():
        assert path.read_bytes() == contents


def _mock_primary_bind_mount(monkeypatch: pytest.MonkeyPatch, root: Path, alias: Path) -> None:
    read_text = Path.read_text

    def read(path: Path, encoding: str | None = None, errors: str | None = None, newline: str | None = None) -> str:
        if str(path) == "/proc/self/mountinfo":
            return (
                "1 0 8:1 / / rw - ext4 /dev/root rw\n"
                f"2 1 8:2 /pvc {root} rw - ext4 /dev/pvc rw\n"
                f"3 1 8:2 /pvc {alias} rw - ext4 /dev/pvc rw\n"
            )
        return read_text(path, encoding, errors, newline)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", read)


def _mock_mountpoints(monkeypatch: pytest.MonkeyPatch, *points: Path) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(agent_state_migration, "linux_mounts", lambda: [LinuxMount("8:1", p, p) for p in points])


def test_bridge_refuses_bind_mounted_teams_before_moving_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinct endpoint inodes cannot hide overlap through a second mount of the primary PVC."""
    paths, config = _setup(tmp_path)
    root = paths.storage_root
    store = create_scope_session_storage(
        scope=HistoryScope(kind="team", scope_id="crew"),
        config=config,
        runtime_paths=paths,
        execution_identity=None,
    )
    seed_session(store, ConversationSession(kind="team", owner_id="crew", session_id="team-history"))
    original = store.path.read_bytes()
    alias = tmp_path / "other-mount-of-pvc"
    alias_database = _write(alias / store.path.relative_to(root), original)
    link = root / "agents"
    link.symlink_to(alias / "teams", target_is_directory=True)
    _mock_primary_bind_mount(monkeypatch, root, alias)

    with pytest.raises(StorageFormatError, match="linked agents directory overlaps the primary storage root"):
        agent_state_migration.migrate_agent_state(root)

    assert store.path.read_bytes() == alias_database.read_bytes() == original
    assert not (root / "agent_state").exists()


def test_v2_agent_state_relocation_stays_closed_at_future_format_versions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later format bump must not reopen the legacy agent-state namespace, even without a receipt."""
    paths, _ = _setup(tmp_path)
    _write(paths.storage_root / "tracking/storage_format.json", b'{"format_version": 2}')
    monkeypatch.setattr(storage_format, "CURRENT_STORAGE_FORMAT_VERSION", 3)
    assert check_storage_format(paths)[0].status == "older_supported"
    assert not agent_state_migration.needs_agent_state_migration(paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", ["agents", "bind-mounted-agents", "private_instances"])
async def test_current_storage_refuses_redirected_workspace_namespaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    redirect: str,
) -> None:
    """The workspace boundary stays in force after relocation and the v2 stamp."""
    paths, config = _setup(tmp_path)
    root = paths.storage_root
    agent_state_migration.migrate_agent_state(root)
    [volume] = finalize_storage_format(paths, blockers=())
    assert volume.status == "current"
    namespace = "private_instances" if redirect == "private_instances" else "agents"
    base = root
    if redirect == "bind-mounted-agents":
        base = tmp_path / "other-mount-of-pvc"
        _mock_primary_bind_mount(monkeypatch, root, base)
    target = base / "agent_state" / namespace
    target.mkdir(parents=True)
    (root / namespace).symlink_to(target, target_is_directory=True)
    reason = "private_instances.*without symlinks" if namespace == "private_instances" else "overlaps the primary"

    with pytest.raises(StorageFormatError, match=reason):
        await prepare_runtime_storage(paths)
    with pytest.raises(StorageFormatError, match=reason):
        await _prepare_persistent_storage(paths, config)
    if namespace == "agents":
        with pytest.raises(ValueError, match=reason):
            resolve_agent_runtime("shared", config, paths, None, create=True)
    assert not list(target.iterdir())


@pytest.mark.parametrize("mounted", ["nested-source", "destination", "destination-agents"])
def test_bridge_checks_mounts_when_agents_is_linked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mounted: str,
) -> None:
    """Only the linked source root itself may be a mount, not its legacy state or destination."""
    root = tmp_path / "store"
    target = tmp_path / "agents-volume"
    source = _write(target / "shared/sessions/shared.db", b"legacy data")
    root.mkdir()
    (root / "agents").symlink_to(target, target_is_directory=True)
    destination = root / "agent_state/agents"
    destination.mkdir(parents=True)
    mounted_path = {
        "nested-source": source.parent,
        "destination": destination.parent,
        "destination-agents": destination,
    }[mounted]
    _mock_mountpoints(monkeypatch, target, mounted_path)

    with pytest.raises(StorageFormatError, match="nested mount in agent state migration"):
        agent_state_migration.migrate_agent_state(root)
    assert source.read_bytes() == b"legacy data"
    assert not (root / "agent_state/.migration-v2").exists()


@pytest.mark.parametrize("unsafe_symlink", [False, True])
def test_bridge_skips_only_chromium_singleton_symlinks(tmp_path: Path, unsafe_symlink: bool) -> None:
    """Stale singleton links are disposable; all other profile content must pass the ordinary checks."""
    profile = tmp_path / "agents/example/browser-profiles/default"
    data = _write(profile / "Preferences", b"settings")
    target = _write(tmp_path / "outside", b"leave the target alone")
    locks = [profile / name for name in ("SingletonLock", "SingletonCookie", "SingletonSocket")]
    for lock in locks:
        lock.symlink_to(target)
    if unsafe_symlink:
        (profile / "History").symlink_to(target)
        with pytest.raises(StorageFormatError, match=r"History: .*symlink"):
            agent_state_migration.migrate_agent_state(tmp_path)
        assert all(lock.is_symlink() for lock in locks)
        assert data.is_file()
    else:
        agent_state_migration.migrate_agent_state(tmp_path)
        relocated = tmp_path / "agent_state" / profile.relative_to(tmp_path)
        assert not profile.exists()
        assert sorted(entry.name for entry in relocated.iterdir()) == ["Preferences"]
        assert (relocated / data.name).read_bytes() == b"settings"
    assert target.read_bytes() == b"leave the target alone"


@pytest.mark.parametrize("mount_type", ["different-device", "bind"])
def test_bridge_checks_all_mounts_before_any_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mount_type: str,
) -> None:
    """Even state earlier in the scan and files within a nested mount survive the refusal."""
    early = _write(tmp_path / "agents/alpha/chroma/index", b"untouched")
    nested = _write(tmp_path / "agents/zulu/sessions/deep-mount/saved.db", b"untouched")
    if mount_type == "bind":
        _mock_mountpoints(monkeypatch, tmp_path, nested.parent)
    else:
        original = agent_state_migration._entry

        def on_another_device(directory: int, name: str) -> os.stat_result | None:
            info = original(directory, name)
            if info is not None and name == nested.parent.name:
                fields = list(info)
                fields[2] = info.st_dev + 1
                return os.stat_result(fields)
            return info

        monkeypatch.setattr(agent_state_migration, "_entry", on_another_device)
    with pytest.raises(StorageFormatError, match="deep-mount: nested mount"):
        agent_state_migration.migrate_agent_state(tmp_path)
    assert early.read_bytes() == nested.read_bytes() == b"untouched"
    assert not (tmp_path / "agent_state").exists()


@pytest.mark.parametrize("mount", ["agents", "agents/code", "agents/code/sessions"])
@pytest.mark.parametrize("has_state", [False, True], ids=["workspace-only", "legacy-state"])
def test_bridge_rejects_mounts_only_when_selected_state_would_move(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mount: str,
    has_state: bool,
) -> None:
    """A workspace mount is untouched, but the same boundary around legacy state blocks all changes."""
    workspace = _write(tmp_path / "agents/code/workspace/notes.txt", b"workspace")
    _mock_mountpoints(monkeypatch, tmp_path, tmp_path / mount)
    if has_state:
        session_file = _write(tmp_path / "agents/code/sessions/code.db", b"legacy")
        with pytest.raises(StorageFormatError, match=f"{mount}: nested mount"):
            agent_state_migration.migrate_agent_state(tmp_path)
        assert session_file.read_bytes() == b"legacy"
        assert not (tmp_path / "agent_state").exists()
    else:
        agent_state_migration.migrate_agent_state(tmp_path)
        assert agent_state_migration._agent_state_migration_complete(tmp_path)
    assert workspace.read_bytes() == b"workspace"


@pytest.mark.parametrize(
    "mount",
    ["agent_state", "agent_state/.migration-v2", "agent_state/agents", "agent_state/agents/zulu/sessions/published"],
)
def test_bridge_checks_destination_mounts_before_any_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mount: str,
) -> None:
    """Same-device bind mounts anywhere in a selected destination tree block even the first copy."""
    early = _write(tmp_path / "agents/alpha/chroma/index", b"legacy")
    late = _write(tmp_path / "agents/zulu/sessions/code.db", b"legacy")
    staged = _write(tmp_path / "agent_state/.migration-v2/payload", b"partial copy")
    published = _write(tmp_path / "agent_state/agents/zulu/sessions/published", b"primary data")
    _mock_mountpoints(monkeypatch, tmp_path / mount)

    with pytest.raises(StorageFormatError, match="nested mount in agent state migration"):
        agent_state_migration.migrate_agent_state(tmp_path)
    assert early.read_bytes() == late.read_bytes() == b"legacy"
    assert staged.read_bytes() == b"partial copy"
    assert published.read_bytes() == b"primary data"
    assert not (tmp_path / "agent_state/agents/alpha").exists()


@pytest.mark.parametrize("link", [".migration-v2", "agents/code", "agents/code/sessions/code.db"])
def test_bridge_refuses_destination_symlinks_before_any_mutation(tmp_path: Path, link: str) -> None:
    """Neither the staging path nor any part of a selected destination may redirect migration."""
    source = _write(tmp_path / "agents/code/sessions/code.db", b"legacy")
    target = tmp_path / "outside"
    target.mkdir()
    planted = tmp_path / "agent_state" / link
    planted.parent.mkdir(parents=True)
    planted.symlink_to(target, target_is_directory=True)

    with pytest.raises(StorageFormatError, match="Agent state v2 migration blocked"):
        agent_state_migration.migrate_agent_state(tmp_path)
    assert source.read_bytes() == b"legacy"
    assert planted.is_symlink()
    assert not list(target.iterdir())


def test_bridge_rejects_an_existing_destination_pointing_at_the_source_inode(tmp_path: Path) -> None:
    """An inode alias is never an independently published copy."""
    source = _write(tmp_path / "agents/code/sessions/code.db", b"legacy")
    target = tmp_path / "agent_state" / source.relative_to(tmp_path)
    target.parent.mkdir(parents=True)
    target.hardlink_to(source)

    with pytest.raises(StorageFormatError, match="legacy source and primary destination refer to the same file"):
        agent_state_migration.migrate_agent_state(tmp_path)
    assert source.samefile(target)
    assert source.read_bytes() == target.read_bytes() == b"legacy"


def test_bridge_resumes_after_publication_before_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupted unlink leaves two complete files; the restart retains the published inode."""
    source = _write(tmp_path / "agents/shared/chroma/store", b"persisted data")
    destination = tmp_path / "agent_state/agents/shared/chroma/store"
    with monkeypatch.context() as fault:

        def interrupt(*_: object) -> None:
            assert destination.read_bytes() == b"persisted data"
            msg = "interrupted before unlink"
            raise OSError(msg)

        fault.setattr(agent_state_migration, "_unlink_copied", interrupt)
        with pytest.raises(StorageFormatError, match="interrupted before unlink"):
            agent_state_migration.migrate_agent_state(tmp_path)
    inode = destination.stat().st_ino
    assert source.read_bytes() == b"persisted data"
    agent_state_migration.migrate_agent_state(tmp_path)
    assert not source.exists()
    assert destination.read_bytes() == b"persisted data"
    assert destination.stat().st_ino == inode
    assert agent_state_migration._agent_state_migration_complete(tmp_path)


@pytest.mark.parametrize(
    "relative",
    [".", "agents/shared/sessions", "private_instances", "shared_directories/child", "sandbox-runner", "workers/job"],
)
def test_session_volume_rejects_worker_mounts_even_through_aliases(tmp_path: Path, relative: str) -> None:
    """Reject the static-runner and dedicated Docker mounts, including aliases into them."""
    paths, _ = _setup(tmp_path)
    candidate = paths.storage_root / relative
    candidate.mkdir(parents=True)
    alias = tmp_path / "session-volume"
    alias.symlink_to(candidate, target_is_directory=True)
    for path in (candidate, alias):
        paths = replace(paths, process_env={"MINDROOM_SESSION_STORAGE_PATH": str(path)})
        with pytest.raises(StorageFormatError, match="MINDROOM_SESSION_STORAGE_PATH must not be"):
            check_storage_format(paths)


@pytest.mark.parametrize("layer", ["process_env", "env_file_values"])
def test_session_volume_rejects_custom_kubernetes_worker_scratch(tmp_path: Path, layer: str) -> None:
    """Read the effective prefix from either runtime input; neither symlink direction makes it safe."""
    paths, _ = _setup(tmp_path)
    # This prefix could also occupy the agents/ namespace of a proposed session volume one level up.
    prefix = "scratch/agents"
    mount = paths.storage_root / prefix
    mount.mkdir(parents=True)
    candidate = mount / "worker"
    candidate.mkdir()
    alias = tmp_path / "session-volume"
    alias.symlink_to(candidate, target_is_directory=True)
    paths = replace(paths, **{layer: {"MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": prefix}})

    def rejects(path: Path) -> None:
        runtime = replace(paths, process_env={**paths.process_env, "MINDROOM_SESSION_STORAGE_PATH": str(path)})
        with pytest.raises(StorageFormatError, match="MINDROOM_SESSION_STORAGE_PATH must not be"):
            check_storage_format(runtime)

    for path in (candidate, alias, mount.parent):
        rejects(path)

    # A path lexically below the mount still fails when a symlink takes it outside the mount.
    outside = tmp_path / "outside"
    outside.mkdir()
    leaf = mount / "elsewhere"
    leaf.symlink_to(outside, target_is_directory=True)
    rejects(leaf)

    # Conversely, a session path at the canonical target of the mount is unsafe too.
    mount.rename(mount.with_name("original"))
    mount.symlink_to(outside, target_is_directory=True)
    rejects(outside)


@pytest.mark.parametrize(
    "link",
    ["agents", "agents/shared", "agents/shared/workspace", "linked-agents/shared", "linked-agents/shared/workspace"],
)
def test_primary_workspace_resolution_refuses_every_link_component(tmp_path: Path, link: str) -> None:
    """A dangling mountpoint or any worker-controlled workspace link is refused."""
    paths, config = _setup(tmp_path)
    target = tmp_path / "destination"
    if link != "agents":
        target.mkdir()
    planted = paths.storage_root / link
    if link.startswith("linked-"):
        paths.storage_root.mkdir()
        linked = tmp_path / "agents-volume"
        linked.mkdir()
        (paths.storage_root / "agents").symlink_to(linked, target_is_directory=True)
        planted = linked / link.removeprefix("linked-agents/")
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.symlink_to(target, target_is_directory=True)
    # The session path no longer needs the workspace path, even when declaring a read-only store.
    assert create_session_storage("shared", config, paths, None).path.is_relative_to(paths.storage_root / "agent_state")
    with pytest.raises(ValueError, match=r"agent workspace root.*without symlinks"):
        resolve_agent_runtime("shared", config, paths, None, create=True)
    if link == "agents":
        assert not target.exists()
    else:
        assert not list(target.iterdir())


def test_new_private_workspace_scope_is_owner_only_under_default_umask(tmp_path: Path) -> None:
    """Creating the workspace before recording its owner must not expose the requester scope."""
    paths, config = _setup(tmp_path)
    previous_umask = os.umask(0o022)
    try:
        runtime = resolve_agent_runtime("private", config, paths, _identity(paths), create=True)
    finally:
        os.umask(previous_umask)
    scope = paths.storage_root / runtime.scope_path.parent
    assert runtime.workspace.root.is_relative_to(scope)
    assert stat.S_IMODE(scope.stat().st_mode) == 0o700


@pytest.mark.asyncio
@pytest.mark.parametrize("has_history", [False, True], ids=["workspace-only", "v1-history"])
async def test_operator_linked_agents_keeps_workspaces_and_primary_sessions_separate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    has_history: bool,
) -> None:
    """The v2 upgrade keeps linked workspaces in place and reopens history at its relocated path."""
    paths, config = _setup(tmp_path)
    target = tmp_path / "workspace-volume"
    note = _write(target / "shared/workspace/notes.txt", b"workspace")
    _write(paths.storage_root / "tracking/storage_format.json", b'{"format_version": 1}')
    link = paths.storage_root / "agents"
    link.symlink_to(target, target_is_directory=True)
    legacy_database = target / "shared/sessions/shared.db"
    if has_history:
        store = create_agent_state_storage("shared", target / "shared")
        seed_session(
            store,
            ConversationSession(
                kind="agent",
                owner_id="shared",
                session_id="saved",
                runs=[RunRecord(run_id="saved-run", status=RunStatus.completed, metadata={"note": "persisted"})],
            ),
        )
        assert store.path == legacy_database
        assert legacy_database.is_file()
    _mock_mountpoints(monkeypatch, target)

    assert not await prepare_runtime_storage(paths)
    assert agent_state_migration._agent_state_migration_complete(paths.storage_root)
    assert resolve_agent_runtime("shared", config, paths, None, create=True).workspace.root == note.parent
    assert note.read_bytes() == b"workspace"
    assert link.readlink() == target
    assert not legacy_database.exists()
    reopened = create_session_storage("shared", config, paths, None)
    assert reopened.path == paths.storage_root / "agent_state/agents/shared/sessions/shared.db"
    if has_history:
        session = reopened.load_session("saved")
        assert session is not None
        assert [(run.run_id, run.metadata) for run in session.runs] == [("saved-run", {"note": "persisted"})]


@pytest.mark.parametrize("dedicated", [False, True])
def test_sandbox_runner_resolves_private_workspace_without_claiming_an_owner(tmp_path: Path, dedicated: bool) -> None:
    """Runner-only workspace scaffolding never creates primary tracking or state."""
    paths, config = _setup(tmp_path)
    runner_env = {"MINDROOM_SANDBOX_RUNNER_MODE": "true"}
    if dedicated:
        runner_env["MINDROOM_SANDBOX_DEDICATED_WORKER_KEY"] = "v1:default:user:~%40alice%3Aexample.org"
    paths = replace(paths, process_env=MappingProxyType(runner_env))
    runtime = resolve_agent_runtime("private", config, paths, _identity(paths), create=True)
    assert runtime.workspace.root.is_dir()
    assert not (paths.storage_root / "tracking").exists()
    assert not (paths.storage_root / "agent_state").exists()


def test_primary_agent_and_browser_keep_only_workspaces_on_the_mount(tmp_path: Path) -> None:
    """Sessions and primary browser data stay off the workspace mount; routed browser files remain usable."""
    paths, config = _setup(tmp_path)
    root = paths.storage_root
    runtime = resolve_agent_runtime("shared", config, paths, None, create=True)
    store = create_session_storage("shared", config, paths, None)
    assert store.path.is_file()
    assert store.path.parent.parent == runtime.state_root
    memory_db = vector_memory_path(runtime.state_root)
    with open_vector_memory(memory_db, write=True):
        pass
    assert memory_db.is_file()
    tracked = _write(primary_records_dir(runtime.state_root, paths) / "agent_modes.json", b"{}")
    assert tracked.parent == root / "tracking/agents/shared"
    primary = BrowserTools(runtime_paths=paths, agent_state_root=runtime.state_root)
    assert _profile_dir(primary._profiles_root, "default").parent == runtime.state_root / "browser-profiles"
    artifact = primary._next_output_path("png")
    primary._publish_browser_artifact(artifact, b"capture")
    assert artifact.parent == runtime.state_root / "browser"
    runner_path = replace(paths, storage_root=root / "runner")
    runner = BrowserTools(runtime_paths=runner_path)
    runner.bind_worker_headless(runtime.workspace.root, {})
    assert runner._resolve_output_dir() == runtime.workspace.root / "browser"
    assert _profile_dir(runner._profiles_root, "default").is_relative_to(runner_path.storage_root)
    assert list((root / "agents/shared").iterdir()) == [runtime.workspace.root]


def test_private_state_shares_logical_scope_without_sharing_its_workspace(tmp_path: Path) -> None:
    """A workspace named vector_memory is valid and separate from primary state, archives, and sessions."""
    paths, config = _setup(tmp_path)
    root = paths.storage_root
    identity = _identity(paths)
    config.agents["private"].private = AgentPrivateConfig(per="user", root="vector_memory")
    private = resolve_agent_runtime("private", config, paths, identity, create=True)
    logical = root / private.scope_path
    owner = private_instance_record_path(root, logical.parent)
    assert owner.is_file()
    assert list(logical.parent.iterdir()) == [logical]
    assert list(logical.iterdir()) == [logical / "vector_memory"]
    assert private.workspace.root == logical / "vector_memory"
    assert private.state_root == root / "agent_state" / private.scope_path
    note = _write(private.workspace.root / "note.md", b"workspace")
    memory_db = vector_memory_path(private.state_root)
    with open_vector_memory(memory_db, write=True):
        pass
    assert memory_db.is_file()
    assert list(private.workspace.root.iterdir()) == [note]
    assert note.read_bytes() == b"workspace"
    transcript = CallTranscript.start(
        agent_name="private",
        config=config,
        runtime_paths=paths,
        execution_identity=identity,
        room_id="!voice:example.org",
        room_display_name="Voice",
    )
    assert transcript.path.parent == private.state_root / "calls"
    dedicated = replace(
        paths,
        process_env=MappingProxyType({"MINDROOM_SESSION_STORAGE_PATH": str(tmp_path / "separate")}),
    )
    assert (
        resolve_agent_storage("private", config, dedicated, identity).session_state_root
        == tmp_path / "separate" / private.scope_path
    )

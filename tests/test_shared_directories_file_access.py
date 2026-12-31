"""Tests for reaching an agent's shared directories through the filesystem tool."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest

from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.main import Config
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.shared_directories.paths import shared_directory_roots
from mindroom.shared_directories.store import add_shared_directory_member, create_shared_directory
from mindroom.shared_directories.tool_roots import SharedDirectoryRoot
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.toolkits import toolkit_functions
from mindroom.tool_system.worker_routing import resolve_worker_target, worker_dir_name
from tests.runtime_fixture_helpers import bind_runtime_paths, test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Callable

_WORKER_KEY = "v1:tenant:shared:bob"


def _layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    share = tmp_path / "shared_directories" / "alice" / "report"
    share.mkdir(parents=True)
    (share / "summary.md").write_text("hello\nshared world\n", encoding="utf-8")
    other = tmp_path / "shared_directories" / "carl" / "secret"
    other.mkdir(parents=True)
    (other / "secret.md").write_text("secret\n", encoding="utf-8")
    return workspace, share, other


def _root(path: Path, *, writable: bool) -> SharedDirectoryRoot:
    return SharedDirectoryRoot(path=path, writable=writable)


_SUMMARY = "1| hello\n2| shared world"


def _file_tool(workspace: Path, *roots: SharedDirectoryRoot) -> FilesystemTools:
    return FilesystemTools(
        base_dir=workspace,
        file_access="workspace",
        enable_delete_file=True,
        shared_directory_roots=lambda: roots,
    )


def test_file_tool_reads_a_member_share_and_refuses_writes(tmp_path: Path) -> None:
    """A joined share is readable, never writable, and other shares stay out of reach."""
    workspace, share, other = _layout(tmp_path)
    tool = _file_tool(workspace, _root(share, writable=False))

    assert tool.read_file(str(share / "summary.md")) == _SUMMARY
    assert tool.read_file(str(share / "summary.md"), offset=2, limit=1).startswith("2| shared world")
    assert (
        tool.write_file(str(share / "new.md"), "x")
        == f"Error: {share / 'new.md'} is in a shared directory you can only read."
    )
    assert "only read" in tool.delete_file(str(share / "summary.md"))
    assert not (share / "new.md").exists()
    assert (share / "summary.md").exists()
    assert tool.read_file(str(other / "secret.md")).startswith("Error")


def test_file_tool_writes_an_owned_share(tmp_path: Path) -> None:
    """The owner writes its own share and is told the absolute path."""
    workspace, share, _other = _layout(tmp_path)
    tool = _file_tool(workspace, _root(share, writable=True))

    written = tool.write_file(str(share / "notes" / "draft.md"), "draft")

    assert written == f"Wrote 5 bytes (1 lines) to {share / 'notes' / 'draft.md'}"
    assert (share / "notes" / "draft.md").read_text(encoding="utf-8") == "draft"
    assert tool.delete_file(str(share / "notes" / "draft.md")) == f"Deleted {share / 'notes' / 'draft.md'}"


def test_file_tool_resolves_relative_paths_that_lead_into_a_share(tmp_path: Path) -> None:
    """A relative path that walks into a share reaches it like the absolute path."""
    workspace, share, _other = _layout(tmp_path)
    tool = _file_tool(workspace, _root(share, writable=False))

    assert tool.read_file("../shared_directories/alice/report/summary.md") == _SUMMARY


def test_workspace_mode_does_not_expand_tilde_into_shared_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workspace-mode tools keep ~ literal instead of routing ~/... into a shared directory under HOME."""
    workspace, share, _other = _layout(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    tool = _file_tool(workspace, _root(share, writable=True))

    assert tool.read_file(str(share / "summary.md")) == _SUMMARY
    assert tool.write_file(str(share / "abs.md"), "abs").startswith("Wrote")
    assert (share / "abs.md").read_text(encoding="utf-8") == "abs"

    assert tool.read_file("~/shared_directories/alice/report/summary.md").startswith("Error:")
    tool.write_file("~/shared_directories/alice/report/from_tilde.md", "confined")
    assert not (share / "from_tilde.md").exists()
    assert (workspace / "~" / "shared_directories" / "alice" / "report" / "from_tilde.md").read_text(
        encoding="utf-8",
    ) == "confined"


def test_file_tool_refuses_links_out_of_a_share(tmp_path: Path) -> None:
    """A link planted inside a share cannot lead the tool outside it."""
    workspace, share, _other = _layout(tmp_path)
    (tmp_path / "outside.md").write_text("outside\n", encoding="utf-8")
    (share / "escape.md").symlink_to(tmp_path / "outside.md")
    tool = _file_tool(workspace, _root(share, writable=False))

    assert tool.read_file(str(share / "escape.md")).startswith("Error")


def test_shares_created_after_the_toolkit_are_reachable(tmp_path: Path) -> None:
    """Share roots are looked up on each call, so a share created during a response is usable at once."""
    workspace, share, _other = _layout(tmp_path)
    roots: list[SharedDirectoryRoot] = []
    tool = FilesystemTools(base_dir=workspace, file_access="workspace", shared_directory_roots=lambda: tuple(roots))
    assert tool.read_file(str(share / "summary.md")).startswith("Error")

    roots.append(_root(share, writable=True))

    assert tool.read_file(str(share / "summary.md")) == _SUMMARY


def test_filesystem_tool_reads_greps_and_lists_a_share(tmp_path: Path) -> None:
    """The tool reads, searches, and lists a joined share by absolute path and refuses to edit it."""
    workspace, share, other = _layout(tmp_path)
    tool = FilesystemTools(
        base_dir=str(workspace),
        file_access="workspace",
        shared_directory_roots=lambda: (_root(share, writable=False),),
    )

    assert "shared world" in tool.read_file(str(share / "summary.md"))
    assert f"{share / 'summary.md'}:2:" in tool.grep("shared", str(share))
    assert str(share / "summary.md") in tool.find_files("*.md", str(share))
    assert tool.ls(str(share)) == str(share / "summary.md")
    assert "only read" in tool.write_file(str(share / "new.md"), "x")
    assert "only read" in tool.edit_file(str(share / "summary.md"), [{"old_text": "hello", "new_text": "bye"}])
    assert (share / "summary.md").read_text(encoding="utf-8").startswith("hello")
    assert tool.read_file(str(other / "secret.md")).startswith("Error")


_RUN_DIRECTORY_TEXT = "run directory secret\n"


def _run_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, share_below: bool) -> tuple[Path, Path]:
    """Make the working directory of toolkits built without a workspace, holding a secret, and a share they reach.

    Starting MindRoom beside its config puts the default shared directories below the working directory.
    """
    run = tmp_path / "run"
    run.mkdir()
    (run / "secret.md").write_text(_RUN_DIRECTORY_TEXT, encoding="utf-8")
    share = (run if share_below else tmp_path) / "mindroom_data" / "shared_directories" / "alice" / "report"
    share.mkdir(parents=True)
    (share / "summary.md").write_text("hello\nshared world\n", encoding="utf-8")
    monkeypatch.chdir(run)
    return run, share


def _toolkit_without_a_workspace(share: Path) -> FilesystemTools:
    roots = (_root(share, writable=True),)
    return FilesystemTools(file_access="workspace", enable_delete_file=True, shared_directory_roots=lambda: roots)


@pytest.mark.parametrize("share_below", [True, False], ids=["share-below-working-directory", "share-beside-it"])
@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_tools_without_a_workspace_reach_their_shares(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    share_below: bool,
    absolute: bool,
) -> None:
    """Without a workspace, the tool reaches a share by either spelling, even one below the working directory."""
    run, share = _run_directory(tmp_path, monkeypatch, share_below=share_below)
    tool = _toolkit_without_a_workspace(share)

    def spell(path: Path) -> str:
        return str(path) if absolute else os.path.relpath(path, run)

    assert tool.read_file(spell(share / "summary.md")) == _SUMMARY
    assert tool.write_file(spell(share / "draft.md"), "draft").startswith("Wrote")
    edits = [{"old_text": "shared world", "new_text": "edited"}]
    assert not tool.edit_file(spell(share / "summary.md"), edits).startswith("Error")
    assert "edited" in tool.read_file(spell(share / "summary.md"))
    assert tool.write_file(spell(share / "new.md"), "x").startswith("Wrote")
    assert tool.delete_file(spell(share / "new.md")).startswith("Deleted")
    assert tool.ls(spell(share)) == "\n".join(str(share / name) for name in ("draft.md", "summary.md"))
    assert (share / "summary.md").read_text(encoding="utf-8") == "hello\nedited\n"
    assert (share / "draft.md").read_text(encoding="utf-8") == "draft"


@dataclass(frozen=True, slots=True)
class _PathCall:
    """One path method of the filesystem toolkit, called on a file or a directory."""

    method: str
    target: Literal["file", "directory"]
    call: Callable[[Any, str], str]


_PATH_CALLS = (
    _PathCall("read_file", "file", lambda tool, path: tool.read_file(path)),
    _PathCall("edit_file", "file", lambda tool, path: tool.edit_file(path, [{"old_text": "secret", "new_text": "x"}])),
    _PathCall("write_file", "file", lambda tool, path: tool.write_file(path, "planted")),
    _PathCall("delete_file", "file", lambda tool, path: tool.delete_file(path)),
    _PathCall("grep", "directory", lambda tool, path: tool.grep("secret", path)),
    _PathCall("find_files", "directory", lambda tool, path: tool.find_files("*.md", path)),
    _PathCall("ls", "directory", lambda tool, path: tool.ls(path)),
)


def _tree(root: Path) -> dict[str, bytes | None]:
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in sorted(root.rglob("*"))
    }


def test_path_calls_cover_every_filesystem_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every function the toolkit gives the model is a path method the refusal test below calls."""
    _run, share = _run_directory(tmp_path, monkeypatch, share_below=True)
    registered = {function.__name__ for function in toolkit_functions(_toolkit_without_a_workspace(share)).values()}

    assert {call.method for call in _PATH_CALLS} == registered


_TARGETS = {
    True: {"file": "secret.md", "directory": "."},
    False: {"file": "missing.md", "directory": "missing"},
}


@pytest.mark.parametrize("path_call", _PATH_CALLS, ids=lambda call: call.method)
@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "missing"])
def test_tools_without_a_workspace_refuse_the_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_call: _PathCall,
    absolute: bool,
    existing: bool,
) -> None:
    """Without a workspace, every path method refuses working directory paths alike, existing or not, unchanged."""
    run, share = _run_directory(tmp_path, monkeypatch, share_below=True)
    toolkit = _toolkit_without_a_workspace(share)
    relative = _TARGETS[existing][path_call.target]
    before = _tree(run)

    spelled = str(run / relative) if absolute else relative

    result = path_call.call(toolkit, spelled)

    assert result.startswith(f"Error: Path '{spelled}' requires an agent workspace; file_access is 'workspace'.")
    assert _RUN_DIRECTORY_TEXT.strip() not in result
    assert _tree(run) == before


def test_refusal_says_shares_stay_reachable_only_when_the_agent_has_some(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Beside workers, or with no shares, primary-run tools reach no share, so the refusal does not offer one."""
    _run, share = _run_directory(tmp_path, monkeypatch, share_below=False)
    with_share = _toolkit_without_a_workspace(share)
    without_shares = FilesystemTools(file_access="workspace")

    assert with_share.read_file("secret.md") == (
        "Error: Path 'secret.md' requires an agent workspace; file_access is 'workspace'. "
        "This toolkit was built without an agent or a base_dir, so only its shared directories are reachable; "
        "use it as an agent's tool or build it with a base_dir."
    )
    assert without_shares.read_file("secret.md") == (
        "Error: Path 'secret.md' requires an agent workspace; file_access is 'workspace'. "
        "This toolkit was built without an agent or a base_dir; use it as an agent's tool or build it with a base_dir."
    )


def test_unrestricted_tools_ignore_share_roots(tmp_path: Path) -> None:
    """Unrestricted file access already reaches shares by path, so writes are not narrowed."""
    workspace, share, _other = _layout(tmp_path)
    tool = FilesystemTools(
        base_dir=workspace,
        file_access="unrestricted",
        shared_directory_roots=lambda: (_root(share, writable=False),),
    )

    tool.write_file(str(share / "new.md"), "x")

    assert (share / "new.md").read_text(encoding="utf-8") == "x"


def _ledger_config(runtime_paths: RuntimePaths) -> Config:
    config = bind_runtime_paths(
        Config(
            agents={
                "alice": AgentConfig(display_name="Alice"),
                "bob": AgentConfig(display_name="Bob"),
                "dave": AgentConfig(display_name="Dave"),
                "carol": AgentConfig(display_name="Carol", private=AgentPrivateConfig(per="user")),
            },
        ),
        runtime_paths,
    )
    create_shared_directory(runtime_paths, owner="alice", name="report")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="carol")
    return config


def test_primary_roots_follow_the_ledger(tmp_path: Path) -> None:
    """In the primary, an agent reaches what it owns read-write and what it joined read-only."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ledger_config(runtime_paths)
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"

    assert shared_directory_roots(config, runtime_paths, "alice") == (_root(share, writable=True),)
    assert shared_directory_roots(config, runtime_paths, "bob") == (_root(share, writable=False),)
    assert shared_directory_roots(config, runtime_paths, "dave") == ()
    assert shared_directory_roots(config, runtime_paths, "carol") == ()
    assert shared_directory_roots(None, runtime_paths, "alice") == ()


def test_primary_tools_never_reach_shares_beside_dedicated_workers(tmp_path: Path) -> None:
    """Workers write shares, so primary-process path tools must not search anything there."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={"MINDROOM_WORKER_BACKEND": "docker", "MINDROOM_DOCKER_WORKER_IMAGE": "worker:test"},
    )
    config = _ledger_config(runtime_paths)

    assert shared_directory_roots(config, runtime_paths, "bob") == ()


def test_primary_tools_never_reach_shares_beside_the_static_runner_sidecar(tmp_path: Path) -> None:
    """The sidecar writes shared_directories/, so primary-process path tools must not follow anything there."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={SANDBOX_RUNTIME_ENV_BY_KEY["proxy_url"]: "http://sandbox:8766"},
    )
    config = _ledger_config(runtime_paths)

    assert shared_directory_roots(config, runtime_paths, "alice") == ()


def _mount_shares(root: Path) -> tuple[Path, Path]:
    report = root / "shared_directories" / "alice" / "report"
    notes = root / "shared_directories" / "carl" / "notes"
    report.mkdir(parents=True)
    notes.mkdir(parents=True)
    (root / "shared_directories" / "carl" / "escape").symlink_to(root)
    (root / "shared_directories" / "carl" / "stray.txt").write_text("x", encoding="utf-8")
    return report, notes


def test_docker_worker_roots_are_its_mounted_shares(tmp_path: Path) -> None:
    """A Docker worker finds its shares below the shared storage root it is told, skipping links and files."""
    report, notes = _mount_shares(tmp_path / "worker")
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "dedicated",
        process_env={
            SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]: "true",
            SANDBOX_RUNTIME_ENV_BY_KEY["shared_storage_root"]: str(tmp_path / "worker"),
        },
    )

    assert shared_directory_roots(None, runtime_paths, None) == (
        _root(report, writable=True),
        _root(notes, writable=True),
    )


def test_kubernetes_worker_roots_are_its_mounted_shares(tmp_path: Path) -> None:
    """A Kubernetes worker has no shared-root variable, so its shares are found above its own worker root."""
    mount = tmp_path / "mount"
    report, notes = _mount_shares(mount)
    dedicated_root = mount / "workers" / worker_dir_name(_WORKER_KEY)
    dedicated_root.mkdir(parents=True)
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=dedicated_root,
        process_env={
            SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]: "true",
            SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_key"]: _WORKER_KEY,
            SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_root"]: str(dedicated_root),
        },
    )

    assert shared_directory_roots(None, runtime_paths, None) == (
        _root(report, writable=True),
        _root(notes, writable=True),
    )


def test_static_runner_roots_are_below_its_storage_root(tmp_path: Path) -> None:
    """The shared sidecar mounts shared directories below its own storage root and sets no shared root."""
    report, notes = _mount_shares(tmp_path / "storage")
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]: "true"},
    )

    assert shared_directory_roots(None, runtime_paths, None) == (
        _root(report, writable=True),
        _root(notes, writable=True),
    )


def test_worker_roots_mounted_read_only_refuse_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A share a worker mounts read-only is reported as read-only, so writes get the same refusal as elsewhere."""
    report, notes = _mount_shares(tmp_path / "worker")
    real_statvfs = os.statvfs

    def statvfs(path: os.PathLike[str] | str) -> os.statvfs_result:
        result = real_statvfs(path)
        if Path(path) != notes:
            return result
        fields = list(result)
        fields[8] |= os.ST_RDONLY
        return os.statvfs_result(fields)

    monkeypatch.setattr(os, "statvfs", statvfs)
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "dedicated",
        process_env={
            SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]: "true",
            SANDBOX_RUNTIME_ENV_BY_KEY["shared_storage_root"]: str(tmp_path / "worker"),
        },
    )

    assert shared_directory_roots(None, runtime_paths, None) == (
        _root(report, writable=True),
        _root(notes, writable=False),
    )


def test_worker_without_shared_directories_has_no_roots(tmp_path: Path) -> None:
    """A worker that mounts no shared directory reaches none."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "dedicated",
        process_env={
            SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]: "true",
            SANDBOX_RUNTIME_ENV_BY_KEY["shared_storage_root"]: str(tmp_path / "worker"),
        },
    )

    assert shared_directory_roots(None, runtime_paths, None) == ()


def test_built_filesystem_tools_reach_the_calling_agents_shares(tmp_path: Path) -> None:
    """Toolkits built for an agent get its shared directories, so writers edit and other members only read."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _ledger_config(runtime_paths)
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    def build(tool_name: str, agent_name: str) -> object:
        return get_tool_by_name(
            tool_name,
            runtime_paths,
            runs_in_worker=False,
            runtime_config=config,
            tool_init_overrides={"base_dir": workspace},
            worker_target=resolve_worker_target(None, agent_name, None),
            tools=builtin_tool_registry(),
        )

    assert build("coding", "alice").write_file(str(share / "summary.md"), "shared\n").startswith("Wrote")
    assert build("filesystem", "bob").read_file(str(share / "summary.md")) == "1| shared"
    assert "only read" in build("file", "bob").write_file(str(share / "summary.md"), "x")
    assert "only read" in build("coding", "bob").write_file(str(share / "summary.md"), "x")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob", access="write")
    edits = [{"old_text": "shared", "new_text": "edited by bob"}]
    assert not build("filesystem", "bob").edit_file(str(share / "summary.md"), edits).startswith("Error")
    assert build("filesystem", "alice").read_file(str(share / "summary.md")) == "1| edited by bob"
    assert build("filesystem", "dave").read_file(str(share / "summary.md")).startswith("Error")

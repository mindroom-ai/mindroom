"""Workspace resolution and scaffolding helpers for agents."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import threading
from dataclasses import dataclass
from errno import EACCES, EBADF, EINVAL, ELOOP, ENODATA, ENOENT, ENOTDIR, ENOTSUP, EPERM
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.atomic_file import atomic_write_file_at
from mindroom.config.resolution import memory_backend
from mindroom.constants import RuntimePaths, config_relative_path
from mindroom.path_confinement import (
    linux_mounts,
    mount_backings_overlap,
    mount_tree_backings,
    open_directory_within_root,
    open_regular_file_within_root,
    resolve_path_within_root,
    resolve_relative_path_within_root_preserving_leaf,
)
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system.worker_routing import private_root_name

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.path_confinement import LinuxMount

__all__ = [
    "MIND_TEMPLATE_CONTEXT_FILES",
    "MIND_WORKSPACE_TEMPLATE",
    "ResolvedAgentWorkspace",
    "confined_directory_path",
    "ensure_workspace_knowledge_links",
    "ensure_workspace_template",
    "iter_local_copy_source_entries",
    "linked_agents_directory",
    "resolve_agent_workspace_from_scope",
    "resolve_workspace_relative_path",
    "runs_in_sandbox_runner",
    "validate_local_copy_source_dir",
    "validate_local_copy_source_path",
    "validate_workspace_template_dir",
]

_MIND_TEMPLATE_DIR = Path(__file__).resolve().parent / "cli" / "templates" / "mind_data"
MIND_WORKSPACE_TEMPLATE = "mind"
# The built-in starter files an agent loads as context, in prompt order; MEMORY.md is file memory's own.
MIND_TEMPLATE_CONTEXT_FILES = ("SOUL.md", "AGENTS.md", "USER.md", "IDENTITY.md", "TOOLS.md", "HEARTBEAT.md")

# Agent builds now run on worker threads (#1260), so concurrent scaffolding of
# the same workspace must not interleave template copies or link reconciliation.
_WORKSPACE_MUTATION_LOCK = threading.Lock()


def _copy_xattrs(source_fd: int, destination_fd: int) -> None:
    """Best-effort copy extended attributes with the same exclusions as copy2."""
    list_xattrs = getattr(os, "listxattr", None)
    get_xattr = getattr(os, "getxattr", None)
    set_xattr = getattr(os, "setxattr", None)
    if list_xattrs is None or get_xattr is None or set_xattr is None:
        return
    try:
        names = list_xattrs(source_fd)
    except OSError as exc:
        if exc.errno in {ENOTSUP, ENODATA, EINVAL}:
            return
        raise
    for name in names:
        try:
            value = get_xattr(source_fd, name)
            set_xattr(destination_fd, name, value)
        except OSError as exc:
            if exc.errno not in {EACCES, EPERM, ENOTSUP, ENODATA, EINVAL}:
                raise


@dataclass(frozen=True)
class ResolvedAgentWorkspace:
    """Resolved workspace paths for one agent in one execution scope."""

    root: Path
    context_files: tuple[Path, ...]
    file_memory_path: Path | None


def validate_local_copy_source_path(
    source_path: Path,
    *,
    field_name: str,
) -> Path:
    """Resolve one existing local copy-source path and reject symlink traversal."""
    lexical_source_path = source_path.expanduser()
    absolute_source_path = (
        lexical_source_path if lexical_source_path.is_absolute() else (Path.cwd() / lexical_source_path)
    )
    current = Path(absolute_source_path.anchor) if absolute_source_path.anchor else Path()
    for part in absolute_source_path.parts[1:] if absolute_source_path.anchor else absolute_source_path.parts:
        current = current / part
        if current.is_symlink():
            msg = f"{field_name} must not contain symlinks: {current}"
            raise ValueError(msg)
    resolved_source_path = absolute_source_path.resolve()
    if not resolved_source_path.exists():
        msg = f"{field_name} does not exist: {resolved_source_path}"
        raise ValueError(msg)
    return resolved_source_path


def _local_copy_entry_mode(source_path: str) -> int | None:
    try:
        return os.stat(source_path, follow_symlinks=False).st_mode  # noqa: PTH116 - source names are strings
    except OSError as exc:
        # Match POSIX Path type predicates: 3.13 propagates unexpected stat errors, 3.14 suppresses them.
        if sys.version_info < (3, 14) and exc.errno not in {ENOENT, ENOTDIR, EBADF, ELOOP}:
            raise
    except ValueError:
        pass  # As with Path.is_symlink, an unencodable name cannot be classified.
    return None


def iter_local_copy_source_entries(source_dir: Path) -> list[tuple[str, str]]:
    """List (source, relative) names in lexical preorder without following symlinks."""
    entries: list[tuple[str, str]] = []

    def _walk(current_dir: str, relative_prefix: str) -> None:
        for name in sorted(os.listdir(current_dir)):  # noqa: PTH208 - keep basenames as strings
            source_path = os.path.join(current_dir, name)  # noqa: PTH118 - avoid a Path per source entry
            relative_path = relative_prefix + name
            entries.append((source_path, relative_path))
            mode = _local_copy_entry_mode(source_path)
            if mode is not None and stat.S_ISDIR(mode):
                _walk(source_path, relative_path + "/")

    _walk(str(source_dir), "")
    return entries


def validate_local_copy_source_dir(
    source_dir: Path,
    *,
    field_name: str,
) -> Path:
    """Resolve one local copy-source directory and reject symlinked content."""
    resolved_source_dir = validate_local_copy_source_path(
        source_dir,
        field_name=field_name,
    )
    if not resolved_source_dir.is_dir():
        msg = f"{field_name} is not a directory: {resolved_source_dir}"
        raise ValueError(msg)
    for source_path, _ in iter_local_copy_source_entries(resolved_source_dir):
        mode = _local_copy_entry_mode(source_path)
        if mode is None:
            # A suppressed symlink probe used to fall through to these type predicates.
            path = Path(source_path)
            is_copyable = path.is_dir() or path.is_file()
        else:
            if stat.S_ISLNK(mode):
                msg = f"{field_name} must not contain symlinks: {source_path}"
                raise ValueError(msg)
            is_copyable = stat.S_ISDIR(mode) or stat.S_ISREG(mode)
        if not is_copyable:
            msg = f"{field_name} must contain only regular files and directories: {source_path}"
            raise ValueError(msg)
    return resolved_source_dir


def resolve_workspace_relative_path(
    root: Path,
    relative_path: str | Path,
    *,
    field_name: str,
) -> Path:
    """Resolve one workspace-relative path and reject symlink escapes."""
    try:
        return resolve_path_within_root(root.expanduser(), relative_path, symlinks="reject")
    except ValueError:
        msg = f"{field_name} must stay within the workspace root: {root.expanduser().resolve()}"
        raise ValueError(msg) from None


def validate_workspace_template_dir(template_dir: Path) -> Path:
    """Resolve one workspace template directory and ensure it exists."""
    return validate_local_copy_source_dir(
        template_dir,
        field_name="Workspace template directory",
    )


def _copy_workspace_template(
    workspace_path: Path,
    *,
    template_dir: Path,
    force: bool = False,
) -> None:
    """Copy a local template directory into a workspace root."""
    workspace_path.mkdir(parents=True, exist_ok=True)
    resolved_template_dir = validate_workspace_template_dir(template_dir)

    with (
        _WORKSPACE_MUTATION_LOCK,
        open_directory_within_root(workspace_path) as workspace_fd,
        open_directory_within_root(resolved_template_dir) as template_fd,
    ):
        for source_path, relative_name in iter_local_copy_source_entries(resolved_template_dir):
            relative_path = Path(relative_name)
            resolve_workspace_relative_path(
                workspace_path,
                relative_path,
                field_name="workspace template destination",
            )
            if Path(source_path).is_dir():
                with open_directory_within_root(workspace_fd, relative_path, create=True):
                    pass
                continue
            with open_directory_within_root(workspace_fd, relative_path.parent, create=True) as parent_fd:
                if not force:
                    try:
                        os.stat(relative_path.name, dir_fd=parent_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        pass
                    else:
                        continue
                with open_regular_file_within_root(template_fd, relative_path) as source_fd:
                    source_file = os.fdopen(os.dup(source_fd), "rb")
                    with source_file:
                        source_stat = os.fstat(source_file.fileno())
                        with atomic_write_file_at(
                            parent_fd,
                            relative_path.name,
                            file_mode=stat.S_IMODE(source_stat.st_mode),
                        ) as output_file:
                            shutil.copyfileobj(source_file, output_file)
                            output_file.flush()
                            os.utime(
                                output_file.fileno(),
                                ns=(source_stat.st_atime_ns, source_stat.st_mtime_ns),
                            )
                            _copy_xattrs(source_file.fileno(), output_file.fileno())


def ensure_workspace_template(
    workspace_path: Path,
    *,
    template: str | Path,
    force: bool = False,
) -> None:
    """Copy a template directory into a workspace, or the built-in Mind starter files config init uses."""
    if isinstance(template, Path):
        _copy_workspace_template(workspace_path, template_dir=template, force=force)
        return
    if template != MIND_WORKSPACE_TEMPLATE:
        msg = f"Unsupported workspace template: {template}"
        raise ValueError(msg)
    _copy_workspace_template(workspace_path, template_dir=_MIND_TEMPLATE_DIR, force=force)
    (workspace_path / "memory").mkdir(parents=True, exist_ok=True)


def _build_workspace_knowledge_links(
    *,
    workspace_root: Path,
    knowledge_root: Path,
    knowledge_paths: Mapping[str, Path],
) -> dict[Path, Path]:
    desired_links: dict[Path, Path] = {}
    for base_id, target_path in knowledge_paths.items():
        link_path = resolve_relative_path_within_root_preserving_leaf(
            knowledge_root,
            base_id,
            field_name="workspace knowledge link",
        )
        resolved_target = target_path.expanduser().resolve()
        if not resolved_target.is_relative_to(workspace_root):
            continue
        if resolved_target == link_path or resolved_target.is_relative_to(link_path):
            continue
        if link_path.is_relative_to(resolved_target):
            continue
        desired_links[link_path] = resolved_target
    return desired_links


def _remove_stale_workspace_knowledge_links(
    knowledge_fd: int,
    knowledge_root: Path,
    *,
    protected_paths: Collection[Path],
    workspace_root: Path,
    desired_links: Mapping[Path, Path],
) -> None:
    """Remove stale links into the workspace by reading, never following, each link."""
    for entry in list(os.scandir(knowledge_fd)):
        existing_path = knowledge_root / entry.name
        if not entry.is_symlink() or existing_path in desired_links or existing_path in protected_paths:
            continue
        target = Path(os.path.normpath(knowledge_root / os.readlink(entry.name, dir_fd=knowledge_fd)))
        if target.is_relative_to(workspace_root):
            os.unlink(entry.name, dir_fd=knowledge_fd)


def _apply_workspace_knowledge_links(
    knowledge_fd: int,
    knowledge_root: Path,
    desired_links: Mapping[Path, Path],
) -> None:
    """Point each desired link at its target through descriptors pinned below the knowledge root."""
    for link_path, resolved_target in desired_links.items():
        relative_link = link_path.relative_to(knowledge_root)
        with open_directory_within_root(knowledge_fd, relative_link.parent, create=True) as parent_fd:
            try:
                existing = os.stat(relative_link.name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                existing = None
            if existing is not None and stat.S_ISLNK(existing.st_mode):
                if os.readlink(relative_link.name, dir_fd=parent_fd) == str(resolved_target):
                    continue
                os.unlink(relative_link.name, dir_fd=parent_fd)
            elif existing is not None:
                msg = f"Workspace knowledge link path already exists and is not a symlink: {link_path}"
                raise ValueError(msg)
            os.symlink(resolved_target, relative_link.name, target_is_directory=True, dir_fd=parent_fd)


def ensure_workspace_knowledge_links(
    workspace_path: Path,
    *,
    knowledge_paths: Mapping[str, Path],
    protected_paths: Collection[Path] = (),
) -> None:
    """Expose canonical workspace-local paths for bound knowledge rooted inside the workspace.

    Each knowledge base becomes visible under ``<workspace>/knowledge/<base_id>``.
    Targets outside the workspace are intentionally excluded because the default
    file-aware tools enforce workspace containment after resolving symlinks.
    The knowledge directory is pinned by a no-follow walk from the workspace as spelled, so a workspace
    replaced by a link is refused, and existing links are read, never followed.
    """
    workspace_path.mkdir(parents=True, exist_ok=True)
    workspace_root = workspace_path.resolve()
    knowledge_root = resolve_workspace_relative_path(
        workspace_path,
        "knowledge",
        field_name="workspace knowledge root",
    )
    if not knowledge_paths and not knowledge_root.exists():
        return
    with (
        _WORKSPACE_MUTATION_LOCK,
        open_directory_within_root(
            workspace_path,
            knowledge_root.relative_to(workspace_root),
            create=True,
        ) as knowledge_fd,
    ):
        desired_links = _build_workspace_knowledge_links(
            workspace_root=workspace_root,
            knowledge_root=knowledge_root,
            knowledge_paths=knowledge_paths,
        )
        _remove_stale_workspace_knowledge_links(
            knowledge_fd,
            knowledge_root,
            protected_paths=protected_paths,
            workspace_root=workspace_root,
            desired_links=desired_links,
        )
        _apply_workspace_knowledge_links(knowledge_fd, knowledge_root, desired_links)


def runs_in_sandbox_runner(runtime_paths: RuntimePaths) -> bool:
    """Return whether this process serves sandbox runner requests, dedicated or static."""
    return runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])


def _template_unavailable_in_sandbox_runner(template_dir: Path, runtime_paths: RuntimePaths) -> bool:
    """Return whether a sandbox runner should rely on the control plane's existing scaffold."""
    return runs_in_sandbox_runner(runtime_paths) and not template_dir.expanduser().is_dir()


def confined_directory_path(
    root: Path,
    relative: Path,
    *,
    field_name: str,
    create: bool = False,
    mode: int = 0o777,
) -> Path:
    """Check (or create) a directory below an already canonical root without following descendant links."""
    if create:
        root.mkdir(parents=True, exist_ok=True)
    try:
        with open_directory_within_root(root, relative, create=create, mode=mode):
            pass
    except FileNotFoundError:
        if create:
            raise
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and exc.errno not in {ENOTDIR, ELOOP}:
            raise
        msg = f"{field_name} must stay within the workspace or state namespace without symlinks: {root / relative}"
        raise ValueError(msg) from exc
    return root / relative


def linked_agents_directory(storage_root: Path, *, mounts: Sequence[LinuxMount] | None = None) -> Path | None:
    """Resolve the operator-owned agents link only if its target is disjoint from primary storage."""
    agents = storage_root / "agents"
    if not agents.is_symlink():
        return None
    msg = f"agent workspace root must stay within the workspace or state namespace without symlinks: {agents}"
    try:
        target = agents.resolve(strict=True)
        target_info = target.stat()
    except (OSError, RuntimeError) as exc:
        raise ValueError(msg) from exc
    if not stat.S_ISDIR(target_info.st_mode):
        raise ValueError(msg)
    if _linked_target_overlaps_storage(storage_root, target, target_info, mounts):
        msg = f"agents: linked agents directory overlaps the primary storage root: {target}"
        raise ValueError(msg)
    return target


def _linked_target_overlaps_storage(
    storage_root: Path,
    target: Path,
    target_info: os.stat_result,
    mounts: Sequence[LinuxMount] | None,
) -> bool:
    if target.is_relative_to(storage_root) or storage_root.is_relative_to(target):
        return True
    root_info = storage_root.stat()
    if (
        os.path.samestat(target_info, root_info)
        or any(os.path.samestat(target_info, ancestor.stat()) for ancestor in storage_root.parents)
        or any(os.path.samestat(root_info, ancestor.stat()) for ancestor in target.parents)
    ):
        return True
    if mounts is None and sys.platform == "linux":
        mounts = linux_mounts()
    return mounts is not None and mount_backings_overlap(
        mount_tree_backings(target, mounts),
        mount_tree_backings(storage_root, mounts),
    )


def resolve_agent_workspace_from_scope(
    agent_name: str,
    config: Config,
    *,
    runtime_paths: RuntimePaths,
    scope_root: Path,
    use_private_scope: bool,
    create: bool = False,
) -> ResolvedAgentWorkspace:
    """Resolve one agent's workspace without following links inside the workspace namespace."""
    private_config = config.get_agent(agent_name).private
    file_memory = memory_backend(config, agent_name) == "file"

    storage_root = runtime_paths.storage_root.expanduser().resolve()
    relative_parent = scope_root.expanduser().relative_to(storage_root)
    if private_config is None:
        workspace_base = linked_agents_directory(storage_root)
        if workspace_base is not None:
            relative_parent = relative_parent.relative_to("agents")
        root = confined_directory_path(
            workspace_base or storage_root,
            relative_parent / "workspace",
            field_name="agent workspace root",
            create=create,
        )
        return ResolvedAgentWorkspace(
            root=root,
            context_files=(),
            file_memory_path=root if file_memory else None,
        )

    root_path = private_root_name(agent_name, private_config.root)
    template_dir = (
        config_relative_path(private_config.template_dir, runtime_paths)
        if private_config.template_dir is not None
        else None
    )

    if not use_private_scope:
        msg = f"Private agent '{agent_name}' requires an active execution identity to resolve requester-local state"
        raise ValueError(msg)

    root = confined_directory_path(
        storage_root,
        relative_parent / root_path,
        field_name="private.root",
        create=create,
        mode=0o700,
    )
    if create and template_dir is not None and not _template_unavailable_in_sandbox_runner(template_dir, runtime_paths):
        _copy_workspace_template(root, template_dir=template_dir)

    context_files = tuple(
        resolve_workspace_relative_path(
            root,
            relative_path,
            field_name="private.context_files",
        )
        for relative_path in private_config.context_files or ()
    )
    return ResolvedAgentWorkspace(
        root=root,
        context_files=context_files,
        file_memory_path=root if file_memory else None,
    )

"""Workspace skill mutations with ownership, read-before-write, history, and archival.

Every operation goes through no-follow descriptors below the resolved workspace, because worker code shares it.
Like Hermes' ``created_by: agent`` usage records, ownership lives outside SKILL.md: a skill the learner created stays
learner-owned when anyone later rewrites the file, and a skill created in chat belongs to its human owner. Adding
``metadata.mindroom.learned: true`` hands a skill to the learner, and ``metadata.mindroom.pinned: true`` takes any skill
away from the learner and the curator. The learner changes only learner-owned skills; chat changes any workspace skill.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import quote

from mindroom.atomic_file import atomic_write_bytes_at, existing_file_mode
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root
from mindroom.skill_learning.tree import inventory_skill_tree
from mindroom.skill_learning.validation import (
    PRUNE_GUIDANCE,
    SkillEditError,
    learner_owns,
    mindroom_flags,
    validate_skill_content,
    validate_skill_file_content,
    validate_workspace_markdown,
)
from mindroom.tool_system.skill_usage import (
    SkillUsage,
    forget_missing_skill_usage,
    load_skill_usage,
    update_skill_usages,
)
from mindroom.tool_system.skills import (
    MAX_WORKSPACE_SKILL_FILE_BYTES,
    SKILL_FILENAME,
    SkillMarkdownError,
    list_skill_files,
    normalize_skill_path,
    parse_skill_markdown,
    skill_frontmatter_name,
    workspace_entry_names,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

__all__ = [
    "MAX_LEARNED_SKILLS_PER_WORKSPACE",
    "MAX_LEARNED_SKILL_MD_CHARS",
    "MAX_LEARNED_SKILL_TOTAL_BYTES",
    "MAX_LEARNED_SUPPORT_FILES",
    "MAX_LEARNED_SUPPORT_FILE_CHARS",
    "NEW_SKILL_FILE_MODE",
    "SkillFile",
    "archive_unused_skills",
    "content_digest",
    "create_skill",
    "learned_skill_directories",
    "read_skill_file",
    "read_skill_file_at",
    "remove_skill_file",
    "skill_read_call",
    "skill_tree_stats",
    "support_file_paths",
    "write_skill_file",
]

logger = get_logger(__name__)

MAX_LEARNED_SKILL_MD_CHARS = 12_000
MAX_LEARNED_SUPPORT_FILE_CHARS = 16_000
MAX_LEARNED_SUPPORT_FILES = 6
MAX_LEARNED_SKILL_TOTAL_BYTES = 64_000
MAX_LEARNED_SKILLS_PER_WORKSPACE = 32
_HISTORY_DIRNAME = ".history"
_ARCHIVE_DIRNAME = ".archive"
_HISTORY_KEEP = 10
# New skill files and history snapshots are readable like a hand-written skill, not left at the temp file's 0o600.
NEW_SKILL_FILE_MODE = 0o644


@dataclass(frozen=True)
class SkillFile:
    """One workspace skill file as a write saw it."""

    content: str
    digest: str
    learned: bool
    name: str
    pinned: bool = False


def content_digest(content: str) -> str:
    """Return the revision identity used by read-before-write checks."""
    return hashlib.sha256(content.encode()).hexdigest()


def skill_read_call(name: str, relative_path: str) -> str:
    """Show how to reread the file a change is based on."""
    path_argument = "" if relative_path == SKILL_FILENAME else f", path={relative_path!r}"
    return f"skill(name={name!r}{path_argument})"


@contextmanager
def _open_skills_root(skills_root: Path, *, create: bool = False) -> Iterator[int]:
    """Pin ``<workspace>/skills`` below its workspace without following links."""
    with open_directory_within_root(skills_root.parent, skills_root.name, create=create) as root_fd:
        yield root_fd


def _read_text(directory_fd: int, relative_path: str) -> str | None:
    """Return one bounded UTF-8 regular file without following links, or None when it is absent."""
    try:
        data = read_regular_file_within_root(directory_fd, relative_path, max_bytes=MAX_WORKSPACE_SKILL_FILE_BYTES)
    except FileNotFoundError:
        return None
    if b"\x00" in data:
        msg = f"{relative_path} is binary; skill editing requires UTF-8 text."
        raise SkillEditError(msg)
    return data.decode("utf-8")


def read_skill_file(skills_root: Path, name: str, relative_path: str = SKILL_FILENAME) -> SkillFile | None:
    """Return one workspace skill file and whether its skill is learner-owned, or None when absent."""
    relative_path = normalize_skill_path(relative_path)
    try:
        with _open_skills_root(skills_root) as root_fd, open_directory_within_root(root_fd, name) as skill_fd:
            return read_skill_file_at(skill_fd, name, relative_path, load_skill_usage(root_fd).get(name, SkillUsage()))
    except FileNotFoundError:
        return None


def read_skill_file_at(skill_fd: int, name: str, relative_path: str, usage: SkillUsage) -> SkillFile | None:
    """Read a normalized file path and its ownership from a pinned skill directory."""
    markdown = _read_text(skill_fd, SKILL_FILENAME)
    content = markdown if relative_path == SKILL_FILENAME else _read_text(skill_fd, relative_path)
    if content is None:
        return None
    try:
        frontmatter = parse_skill_markdown(markdown)[0] if markdown is not None else {}
    except SkillMarkdownError:
        # A pin in frontmatter that cannot be parsed must still hold, so such a skill is never the learner's.
        return SkillFile(content=content, digest=content_digest(content), learned=False, name=name)
    flags = mindroom_flags(frontmatter, path=name)
    return SkillFile(
        content=content,
        digest=content_digest(content),
        learned=learner_owns(flags, usage),
        pinned=flags.get("pinned") is True,
        # An edit keeps the name the skill loads under, which may differ from its directory for an adopted skill.
        name=skill_frontmatter_name(frontmatter, folder_name=name) or name,
    )


def learned_skill_directories(skills_root: Path, directories: Iterable[str]) -> frozenset[str]:
    """Return which of the given workspace skill directories the learner owns, reading the usage file once."""
    directories = list(directories)
    if not directories:
        return frozenset()
    try:
        with _open_skills_root(skills_root) as root_fd:
            return _learned_directories(root_fd, directories)
    except OSError:
        # Skill loading already warned about a skills directory it could not open.
        return frozenset()


def _learned_directories(root_fd: int, directories: Iterable[str]) -> frozenset[str]:
    learned: set[str] = set()
    usage = load_skill_usage(root_fd)
    for directory in directories:
        try:
            with open_directory_within_root(root_fd, directory) as skill_fd:
                markdown = read_skill_file_at(skill_fd, directory, SKILL_FILENAME, usage.get(directory, SkillUsage()))
        except (OSError, ValueError):
            continue
        if markdown is not None and markdown.learned:
            learned.add(directory)
    return frozenset(learned)


def skill_tree_stats(skills_root: Path, directory: str) -> tuple[int, int, int]:
    """Return SKILL.md characters, support file count, and bytes across the active skill tree."""
    with _open_skills_root(skills_root) as root_fd, open_directory_within_root(root_fd, directory) as skill_fd:
        return _skill_tree_stats(skill_fd)


def _skill_tree_stats(skill_fd: int) -> tuple[int, int, int]:
    markdown_chars = len(_read_text(skill_fd, SKILL_FILENAME) or "")
    tree = inventory_skill_tree(skill_fd)
    return markdown_chars, tree.support_files, tree.total_bytes


def _check_learner_budget(skill_fd: int, path: str, current: SkillFile | None, content: str) -> None:
    file_cap = MAX_LEARNED_SKILL_MD_CHARS if path == SKILL_FILENAME else MAX_LEARNED_SUPPORT_FILE_CHARS
    before = current.content if current is not None else ""
    if len(content) > (limit := max(file_cap, len(before))):
        msg = f"{path} cannot exceed {limit} characters. {PRUNE_GUIDANCE}"
        raise SkillEditError(msg)
    _, support_files, total_bytes = _skill_tree_stats(skill_fd)
    if current is None and (support_files >= MAX_LEARNED_SUPPORT_FILES or total_bytes > MAX_LEARNED_SKILL_TOTAL_BYTES):
        msg = f"Cannot add a support file: the skill is at its support file limit or over its byte budget. {PRUNE_GUIDANCE}"
        raise SkillEditError(msg)
    after_bytes = total_bytes - len(before.encode()) + len(content.encode())
    if after_bytes > (limit := max(MAX_LEARNED_SKILL_TOTAL_BYTES, total_bytes)):
        msg = f"The skill tree cannot exceed {limit} bytes. {PRUNE_GUIDANCE}"
        raise SkillEditError(msg)


def support_file_paths(skills_root: Path, name: str) -> tuple[tuple[str, ...], bool]:
    """Return the same bounded support file listing as the chat skill reader."""
    with _open_skills_root(skills_root) as root_fd:
        return list_skill_files(root_fd, name)


def create_skill(skills_root: Path, name: str, content: str, *, reserved_names: frozenset[str], learner: bool) -> None:
    """Create a skill, learner-owned when the learner writes it, whose name no configured or workspace skill uses."""
    validate_skill_content(name, content, new=True, learner=learner)
    data = content.encode()
    if learner and (len(content) > MAX_LEARNED_SKILL_MD_CHARS or len(data) > MAX_LEARNED_SKILL_TOTAL_BYTES):
        msg = f"New SKILL.md must fit {MAX_LEARNED_SKILL_MD_CHARS} characters and {MAX_LEARNED_SKILL_TOTAL_BYTES} bytes. {PRUNE_GUIDANCE}"
        raise SkillEditError(msg)
    if name in reserved_names:
        msg = f"A skill named {name!r} already exists; update it or choose a class-level name."
        raise SkillEditError(msg)
    now = datetime.now(UTC)
    # A workspace resolved without creating it may not exist yet.
    skills_root.parent.mkdir(parents=True, exist_ok=True)
    with _open_skills_root(skills_root, create=True) as root_fd:
        directories = workspace_entry_names(root_fd, directories=True)
        if learner and (
            not directories.complete
            or len(_learned_directories(root_fd, directories.names)) >= MAX_LEARNED_SKILLS_PER_WORKSPACE
        ):
            msg = f"Cannot create a skill within the {MAX_LEARNED_SKILLS_PER_WORKSPACE}-skill workspace cap; update an existing skill instead."
            raise SkillEditError(msg)
        if name in {entry.lower() for entry in directories.names}:
            msg = f"A workspace skill directory named {name!r} already exists."
            raise SkillEditError(msg)
        os.mkdir(name, dir_fd=root_fd)
        with open_directory_within_root(root_fd, name) as skill_fd:
            atomic_write_bytes_at(skill_fd, SKILL_FILENAME, data, file_mode=NEW_SKILL_FILE_MODE)
        # Like Hermes' record of a create, a new skill never inherits the record of a deleted one of the same name.
        update_skill_usages(
            root_fd,
            {name: lambda _usage: SkillUsage(created_by="learner" if learner else None, created_at=now)},
        )


def write_skill_file(
    skills_root: Path,
    name: str,
    relative_path: str,
    content: str,
    *,
    expected_digest: str | None,
    learner: bool,
) -> None:
    """Replace or add one file of a skill whose current version the write is based on."""
    relative_path = normalize_skill_path(relative_path)
    directory, _, filename = relative_path.rpartition("/")
    if relative_path != SKILL_FILENAME:
        validate_skill_file_content(relative_path, content)
    with _open_skills_root(skills_root) as root_fd, open_directory_within_root(root_fd, name) as skill_fd:
        current = _require_writable(root_fd, skill_fd, name, relative_path, expected_digest, learner=learner)
        if relative_path == SKILL_FILENAME:
            assert current is not None  # _require_writable already read SKILL.md.
            validate_workspace_markdown(current.name, content, learner=learner)
        if learner:
            _check_learner_budget(skill_fd, relative_path, current, content)
        if current is not None and current.content == content:
            # Like Hermes, an unchanged file is refused, so it never reads as an update.
            msg = f"No change was made because the new {relative_path} is identical to the current one."
            raise SkillEditError(msg)
        if current is not None:
            _save_history(root_fd, name, relative_path, current.content)
        with open_directory_within_root(skill_fd, directory, create=True) as support_fd:
            _write_keeping_mode(support_fd, filename, content)
        _record_patch(root_fd, name)


def remove_skill_file(
    skills_root: Path,
    name: str,
    relative_path: str,
    *,
    expected_digest: str | None,
    learner: bool,
) -> None:
    """Remove one support file of a skill whose current version the removal is based on."""
    relative_path = normalize_skill_path(relative_path)
    directory, _, filename = relative_path.rpartition("/")
    if relative_path == SKILL_FILENAME:
        msg = "SKILL.md cannot be removed; only support files can."
        raise SkillEditError(msg)
    with _open_skills_root(skills_root) as root_fd, open_directory_within_root(root_fd, name) as skill_fd:
        current = _require_writable(root_fd, skill_fd, name, relative_path, expected_digest, learner=learner)
        if current is None:
            msg = f"{relative_path} does not exist."
            raise SkillEditError(msg)
        _save_history(root_fd, name, relative_path, current.content)
        with open_directory_within_root(skill_fd, directory) as support_fd:
            os.unlink(filename, dir_fd=support_fd)
        _record_patch(root_fd, name)


def _require_writable(
    root_fd: int,
    skill_fd: int,
    name: str,
    relative_path: str,
    expected_digest: str | None,
    *,
    learner: bool,
) -> SkillFile | None:
    """Check ownership and return the current target, which must be the version the write is based on."""
    usage = load_skill_usage(root_fd).get(name, SkillUsage())
    markdown = read_skill_file_at(skill_fd, name, SKILL_FILENAME, usage)
    if markdown is None:
        msg = f"Skill {name!r} has no SKILL.md."
        raise SkillEditError(msg)
    if learner and not markdown.learned:
        msg = (
            f"Skill {name!r} is not learner-owned. It belongs to its human owner; mention the needed change in "
            "your reply instead of editing it."
        )
        raise SkillEditError(msg)
    current = markdown if relative_path == SKILL_FILENAME else read_skill_file_at(skill_fd, name, relative_path, usage)
    if (current.digest if current is not None else None) != expected_digest:
        msg = (
            f"The current {relative_path} of {name!r} is not the version this change is based on. Load it with "
            f"{skill_read_call(markdown.name, relative_path)}, then retry using the content just returned."
        )
        raise SkillEditError(msg)
    return current


def _write_keeping_mode(directory_fd: int, filename: str, content: str) -> None:
    """Replace a file atomically; an existing file keeps the permissions its owner gave it."""
    file_mode = existing_file_mode(directory_fd, filename)
    atomic_write_bytes_at(
        directory_fd,
        filename,
        content.encode(),
        file_mode=NEW_SKILL_FILE_MODE if file_mode is None else file_mode,
    )


def _record_patch(root_fd: int, name: str) -> None:
    now = datetime.now(UTC)
    update_skill_usages(
        root_fd,
        {name: lambda usage: usage.model_copy(update={"last_patched_at": now})},
    )


def _save_history(root_fd: int, name: str, relative_path: str, content: str) -> None:
    """Keep the replaced file as plain text so a person can restore it by copying it back."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    # Escape separators and literal percent signs rather than flattening distinct paths to the same name.
    escaped = quote(relative_path, safe="")
    if len(escaped) > 180:
        escaped = f"{escaped[:110]}--{content_digest(relative_path)}"
    with open_directory_within_root(root_fd, f"{_HISTORY_DIRNAME}/{name}", create=True) as history_fd:
        atomic_write_bytes_at(
            history_fd,
            f"{stamp}--{escaped}",
            content.encode(),
            file_mode=NEW_SKILL_FILE_MODE,
        )
        for stale in workspace_entry_names(history_fd, directories=False).names[:-_HISTORY_KEEP]:
            os.unlink(stale, dir_fd=history_fd)


def archive_unused_skills(skills_root: Path, *, archive_after_days: int, now: datetime) -> list[str]:
    """Move learner-owned skills without recent activity into ``skills/.archive``; never delete them.

    Like Hermes forgetting deleted skills, records of archived or deleted directories are dropped here, before each
    review, so a name restored or reused after that starts over instead of inheriting the old ownership and
    inactivity; a skill recreated with skill_manage starts over at once, and one recreated with other tools before this
    pass keeps the old record.
    """
    if not skills_root.is_dir():
        return []
    with _open_skills_root(skills_root) as root_fd:
        directories = workspace_entry_names(root_fd, directories=True)
        archived = _archive_inactive(root_fd, directories.names, archive_after_days=archive_after_days, now=now)
        # A scan that stopped at its limit cannot tell which records belong to directories that are gone.
        if directories.complete:
            forget_missing_skill_usage(root_fd, set(directories.names) - set(archived))
    return archived


def _archive_inactive(root_fd: int, directories: list[str], *, archive_after_days: int, now: datetime) -> list[str]:
    if archive_after_days <= 0:
        return []
    archived: list[str] = []
    first_seen: list[str] = []
    usage = load_skill_usage(root_fd)
    for name in directories:
        try:
            with open_directory_within_root(root_fd, name) as skill_fd:
                markdown = read_skill_file_at(skill_fd, name, SKILL_FILENAME, usage.get(name, SkillUsage()))
        except (OSError, ValueError) as exc:
            # One unreadable user skill must not block archival, and with it every review of the workspace.
            logger.warning("Skipping unreadable workspace skill during archival", skill=name, error=str(exc))
            continue
        if markdown is None or not markdown.learned:
            continue
        last_activity = usage.get(name, SkillUsage()).last_activity_at()
        if last_activity is None:
            # First sight of an adopted or restored skill starts its inactivity clock, like Hermes' seeded records.
            first_seen.append(name)
            continue
        if (now - last_activity).days < archive_after_days:
            continue
        with open_directory_within_root(root_fd, _ARCHIVE_DIRNAME, create=True) as archive_fd:
            os.rename(
                name,
                f"{name}--{now.strftime('%Y%m%dT%H%M%SZ')}",
                src_dir_fd=root_fd,
                dst_dir_fd=archive_fd,
            )
        archived.append(name)
    # One write for every first-seen skill, instead of rewriting the usage file for each.
    update_skill_usages(
        root_fd,
        dict.fromkeys(first_seen, lambda record: record.model_copy(update={"created_at": now})),
    )
    return archived

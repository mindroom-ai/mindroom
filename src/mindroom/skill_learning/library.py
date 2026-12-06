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
import re
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

import json5

from mindroom.atomic_file import atomic_write_bytes_at, existing_file_mode
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root
from mindroom.tool_system.skill_usage import (
    SkillUsage,
    forget_missing_skill_usage,
    load_skill_usage,
    update_skill_usages,
)
from mindroom.tool_system.skills import (
    MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS,
    MAX_WORKSPACE_SKILL_FILE_BYTES,
    MAX_WORKSPACE_SKILL_NAME_CHARS,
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
    "MAX_SKILL_FILE_CHARS",
    "NEW_SKILL_FILE_MODE",
    "SkillEditError",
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
    "validate_installed_skill_update",
    "validate_skill_content",
    "validate_skill_file_content",
    "walk_skill_tree",
    "write_skill_file",
]

logger = get_logger(__name__)

# Bound skill text written as instructions or loaded inline during a review.
MAX_SKILL_FILE_CHARS = 100_000
MAX_LEARNED_SKILL_MD_CHARS = 12_000
MAX_LEARNED_SUPPORT_FILE_CHARS = 16_000
MAX_LEARNED_SUPPORT_FILES = 6
MAX_LEARNED_SKILL_TOTAL_BYTES = 64_000
MAX_LEARNED_SKILLS_PER_WORKSPACE = 32
# A worker can fill the tree; fail closed rather than calculating a partial budget.
_MAX_TREE_ENTRIES = 4096
_PRUNE = "Prune stale or redundant lines in place."
# Hermes SKILL_PROMPT_DESC_LIMIT: new skills must fit the one-line skill index every prompt carries.
_NEW_DESCRIPTION_CHARS = 60
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HISTORY_DIRNAME = ".history"
_ARCHIVE_DIRNAME = ".archive"
_HISTORY_KEEP = 10
# New skill files and history snapshots are readable like a hand-written skill, not left at the temp file's 0o600.
NEW_SKILL_FILE_MODE = 0o644
# Hermes Agent's skill guard patterns for credentials written into skill content (tools/skills_guard.py, MIT).
_CREDENTIAL_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:api[_-]?key|token|secret|password)\s*[=:]\s*[\"'](?!(?-i:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)[\"'])"
        r"[A-Za-z0-9+/=_-]{20,}",
        r"-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----",
        r"ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{80,}",
        r"sk-[A-Za-z0-9]{20,}",
        r"sk-ant-[A-Za-z0-9_-]{90,}",
        r"AKIA[0-9A-Z]{16}",
        r"glpat-[A-Za-z0-9_\-]{20,}",
    )
)


class SkillEditError(ValueError):
    """A refused skill edit, worded for the model that asked for it."""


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


def _parse_skill_metadata(raw: object, *, path: str) -> dict[str, Any] | None:
    """Return skill metadata as a mapping, accepting OpenClaw JSON5 strings, or warn and return None."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return cast("dict[str, Any]", raw)
    if isinstance(raw, str):
        try:
            parsed = json5.loads(raw)
        except Exception as exc:
            logger.warning("Failed to parse skill metadata JSON5", path=path, error=str(exc))
            return None
        if isinstance(parsed, dict):
            return parsed
        logger.warning("Skill metadata JSON5 must be an object", path=path)
        return None

    logger.warning("Skill metadata must be a mapping or JSON5 string", path=path)
    return None


def _mindroom_flags(frontmatter: dict[str, object], *, path: str) -> dict[str, object]:
    mindroom = (_parse_skill_metadata(frontmatter.get("metadata"), path=path) or {}).get("mindroom")
    return mindroom if isinstance(mindroom, dict) else {}


def _learner_owns(flags: dict[str, object], usage: SkillUsage) -> bool:
    """Return whether the learner created or was handed this skill and nobody pinned it."""
    return flags.get("pinned") is not True and (usage.created_by == "learner" or flags.get("learned") is True)


def _validate_skill_name(name: str) -> None:
    """Accept only lowercase hyphenated directory names."""
    if len(name) > MAX_WORKSPACE_SKILL_NAME_CHARS or not _NAME.fullmatch(name):
        msg = (
            f"Invalid skill name {name!r}: use lowercase letters, digits and single hyphens, "
            f"at most {MAX_WORKSPACE_SKILL_NAME_CHARS} characters."
        )
        raise SkillEditError(msg)


def _parsed_markdown(content: str, *, operator_owned: bool = False) -> tuple[dict[str, Any], str]:
    """Return an edited SKILL.md's frontmatter and body or a refusal suitable for the caller."""
    try:
        return parse_skill_markdown(content, require_frontmatter=not operator_owned, operator_owned=operator_owned)
    except SkillMarkdownError as exc:
        msg = f"SKILL.md frontmatter is not a valid YAML mapping: {exc}"
        raise SkillEditError(msg) from exc


def _validate_markdown_write_safety(content: str, *, learner: bool = False) -> None:
    validate_skill_file_content(SKILL_FILENAME, content)
    if not learner and len(content) > MAX_SKILL_FILE_CHARS:
        msg = f"SKILL.md is {len(content)} characters; the limit is {MAX_SKILL_FILE_CHARS}. {_PRUNE}"
        raise SkillEditError(msg)


def validate_installed_skill_update(name: str, content: str, *, folder_name: str) -> None:
    """Allow plain Markdown and frontmatter fallbacks while preserving the installed skill's identity."""
    _validate_markdown_write_safety(content)
    frontmatter, _ = _parsed_markdown(content, operator_owned=True)
    if skill_frontmatter_name(frontmatter, folder_name=folder_name) != name:
        msg = f"The skill's name must stay {name!r}."
        raise SkillEditError(msg)


def validate_skill_content(name: str, content: str, *, new: bool = False, learner: bool = False) -> None:
    """Require a writable SKILL.md, explicitly marked learned when validating for the learner."""
    _validate_skill_name(name)
    _validate_workspace_markdown(name, content, new=new, learner=learner, require_learned=learner)


def _validate_workspace_markdown(
    name: str,
    content: str,
    *,
    new: bool,
    learner: bool,
    require_learned: bool = False,
) -> None:
    """Validate the workspace format without imposing new-skill naming rules on adopted identities."""
    _validate_markdown_write_safety(content, learner=learner)
    frontmatter, body = _parsed_markdown(content)
    description = frontmatter.get("description")
    frontmatter_name = frontmatter.get("name")
    if (
        not isinstance(frontmatter_name, str)
        or (frontmatter_name if new or require_learned else frontmatter_name.strip()) != name
    ):
        msg = f"Frontmatter name must be exactly {name!r}."
        raise SkillEditError(msg)
    if _parse_skill_metadata(frontmatter.get("metadata"), path=name) is None:
        msg = "Frontmatter metadata must be a mapping or a JSON5 object string."
        raise SkillEditError(msg)
    if not isinstance(description, str) or not description.strip():
        msg = "Frontmatter must include a non-empty description."
        raise SkillEditError(msg)
    if len(description) > MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS or (
        new and len(description.strip()) > _NEW_DESCRIPTION_CHARS
    ):
        limit = _NEW_DESCRIPTION_CHARS if new else MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS
        msg = f"Description exceeds {limit} characters; keep one trigger-first sentence and move detail into the body."
        raise SkillEditError(msg)
    if not body:
        msg = "SKILL.md must contain instructions after the frontmatter."
        raise SkillEditError(msg)
    if require_learned and not _learner_owns(_mindroom_flags(frontmatter, path=name), SkillUsage()):
        msg = "A learned skill needs `metadata: {mindroom: {learned: true}}` in its frontmatter."
        raise SkillEditError(msg)


def validate_skill_file_content(relative_path: str, content: str) -> None:
    """Refuse binary, oversized, or likely credential-bearing skill text."""
    if "\x00" in content:
        msg = f"{relative_path} is binary; skill editing requires UTF-8 text."
        raise SkillEditError(msg)
    if len(content.encode()) > MAX_WORKSPACE_SKILL_FILE_BYTES:
        msg = f"{relative_path} exceeds {MAX_WORKSPACE_SKILL_FILE_BYTES} bytes."
        raise SkillEditError(msg)
    if match := next(filter(None, (pattern.search(content) for pattern in _CREDENTIAL_PATTERNS)), None):
        line = content.count("\n", 0, match.start()) + 1
        msg = (
            f"Line {line} of {relative_path} looks like a literal credential; replace it with a placeholder such as "
            "<your token> and describe how to obtain it."
        )
        raise SkillEditError(msg)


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
    flags = _mindroom_flags(frontmatter, path=name)
    return SkillFile(
        content=content,
        digest=content_digest(content),
        learned=_learner_owns(flags, usage),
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
    support_files = total_bytes = 0
    for path, status in walk_skill_tree(skill_fd):
        if stat.S_ISREG(status.st_mode):
            total_bytes += status.st_size
            support_files += path != SKILL_FILENAME
    return markdown_chars, support_files, total_bytes


def walk_skill_tree(skill_fd: int, *, include_hidden: bool = False) -> Iterator[tuple[str, os.stat_result]]:
    """Walk a bounded skill tree from a pinned directory; report links without following them."""
    scanned = 0
    pending = [""]
    while pending:
        parent = pending.pop()
        with open_directory_within_root(skill_fd, parent) as directory_fd, os.scandir(directory_fd) as entries:
            for entry in entries:
                scanned += 1
                if scanned > _MAX_TREE_ENTRIES:
                    msg = f"Skill tree has too many entries to verify its budget. {_PRUNE}"
                    raise SkillEditError(msg)
                if not include_hidden and entry.name.startswith("."):
                    continue
                path = f"{parent}/{entry.name}" if parent else entry.name
                status = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(status.st_mode):
                    pending.append(path)
                yield path, status


def _check_learner_budget(skill_fd: int, path: str, current: SkillFile | None, content: str) -> None:
    file_cap = MAX_LEARNED_SKILL_MD_CHARS if path == SKILL_FILENAME else MAX_LEARNED_SUPPORT_FILE_CHARS
    before = current.content if current is not None else ""
    if len(content) > (limit := max(file_cap, len(before))):
        msg = f"{path} cannot exceed {limit} characters. {_PRUNE}"
        raise SkillEditError(msg)
    _, support_files, total_bytes = _skill_tree_stats(skill_fd)
    if current is None and (support_files >= MAX_LEARNED_SUPPORT_FILES or total_bytes > MAX_LEARNED_SKILL_TOTAL_BYTES):
        msg = f"Cannot add a support file: the skill is at its support file limit or over its byte budget. {_PRUNE}"
        raise SkillEditError(msg)
    after_bytes = total_bytes - len(before.encode()) + len(content.encode())
    if after_bytes > (limit := max(MAX_LEARNED_SKILL_TOTAL_BYTES, total_bytes)):
        msg = f"The skill tree cannot exceed {limit} bytes. {_PRUNE}"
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
        msg = f"New SKILL.md must fit {MAX_LEARNED_SKILL_MD_CHARS} characters and {MAX_LEARNED_SKILL_TOTAL_BYTES} bytes. {_PRUNE}"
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
            _validate_workspace_markdown(current.name, content, new=False, learner=learner)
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

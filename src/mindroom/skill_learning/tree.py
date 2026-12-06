"""Shared no-follow inventory and classification for workspace skill files."""

from __future__ import annotations

import codecs
import os
import stat
from dataclasses import dataclass

from mindroom.path_confinement import MAX_READ_BYTES, open_directory_within_root, open_regular_file_within_root
from mindroom.skill_learning.validation import PRUNE_GUIDANCE, SkillEditError
from mindroom.tool_system.skills import SKILL_FILENAME

__all__ = ["SkillTree", "inventory_skill_tree"]

# A worker can fill the tree; fail closed rather than calculating a partial budget.
_MAX_TREE_ENTRIES = 4096


def _hidden(path: str) -> bool:
    return any(part.startswith(".") for part in path.split("/"))


@dataclass(frozen=True)
class SkillTree:
    """A bounded inventory, with active regular files counted regardless of their encoding."""

    entries: dict[str, os.stat_result]
    active_files: dict[str, os.stat_result]
    protected: frozenset[str]
    special: frozenset[str]

    @property
    def support_files(self) -> int:
        """Count the active regular files other than SKILL.md."""
        return len(self.active_files) - (SKILL_FILENAME in self.active_files)

    @property
    def total_bytes(self) -> int:
        """Count the bytes in active regular files."""
        return sum(entry.st_size for entry in self.active_files.values())

    def opaque_files(self, skill_fd: int) -> frozenset[str]:
        """Find non-UTF-8 or NUL-containing support files; refuse an unbounded content scan."""
        if self.total_bytes > MAX_READ_BYTES:
            msg = "Skill is too large to classify its files (64 MiB limit)."
            raise SkillEditError(msg)
        return frozenset(
            path
            for path, info in self.active_files.items()
            if path != SKILL_FILENAME and not _is_text(skill_fd, path, info.st_size)
        )


def _is_text(skill_fd: int, path: str, size: int) -> bool:
    decoder = codecs.getincrementaldecoder("utf-8")()
    with open_regular_file_within_root(skill_fd, path) as file_fd:
        try:
            while data := os.read(file_fd, min(65_536, size + 1)):
                size -= len(data)
                if size < 0:
                    msg = f"Skill file {path!r} grew during classification; retry with its current contents."
                    raise SkillEditError(msg)
                if b"\0" in data:
                    return False
                decoder.decode(data)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            return False
    return True


def inventory_skill_tree(skill_fd: int, *, include_hidden: bool = False) -> SkillTree:
    """Scan a pinned directory without following links; include hidden subtrees only when copying a skill."""
    entries: dict[str, os.stat_result] = {}
    scanned = 0
    pending = [""]
    while pending:
        parent = pending.pop()
        with (
            open_directory_within_root(skill_fd, parent) as directory_fd,
            os.scandir(directory_fd) as children,
        ):
            for entry in children:
                scanned += 1
                if scanned > _MAX_TREE_ENTRIES:
                    msg = f"Skill tree has too many entries to verify its budget. {PRUNE_GUIDANCE}"
                    raise SkillEditError(msg)
                if not include_hidden and entry.name.startswith("."):
                    continue
                path = f"{parent}/{entry.name}" if parent else entry.name
                status = entries[path] = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(status.st_mode):
                    pending.append(path)
    special = frozenset(
        path for path, entry in entries.items() if not (stat.S_ISDIR(entry.st_mode) or stat.S_ISREG(entry.st_mode))
    )
    protected = special | {path for path in entries if _hidden(path)}
    active_files = {
        path: entry for path, entry in entries.items() if path not in protected and stat.S_ISREG(entry.st_mode)
    }
    return SkillTree(entries, active_files, protected, special)

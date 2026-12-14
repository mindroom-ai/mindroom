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


@dataclass(frozen=True)
class SkillTree:
    """A bounded inventory, with active regular files counted regardless of their encoding."""

    entries: dict[str, os.stat_result]
    active_files: dict[str, os.stat_result]
    protected: frozenset[str]

    @property
    def support_files(self) -> int:
        """Count the active regular files other than SKILL.md."""
        return len(self.active_files) - (SKILL_FILENAME in self.active_files)

    @property
    def total_bytes(self) -> int:
        """Count the bytes in active regular files."""
        return sum(entry.st_size for entry in self.active_files.values())

    def text_support_sizes(self, skill_fd: int) -> dict[str, int]:
        """Count decoded characters in UTF-8 support files, excluding opaque files."""
        if self.total_bytes > MAX_READ_BYTES:
            msg = "Skill is too large to classify its files (64 MiB limit)."
            raise SkillEditError(msg)
        return {
            path: size
            for path, info in self.active_files.items()
            if path != SKILL_FILENAME and (size := _text_size(skill_fd, path, info.st_size)) is not None
        }


def _text_size(skill_fd: int, path: str, size: int) -> int | None:
    decoder = codecs.getincrementaldecoder("utf-8")()
    chars = 0
    with open_regular_file_within_root(skill_fd, path) as file_fd:
        try:
            while data := os.read(file_fd, min(65_536, size + 1)):
                size -= len(data)
                if size < 0:
                    msg = f"Skill file {path!r} grew during classification; retry with its current contents."
                    raise SkillEditError(msg)
                if b"\0" in data:
                    return None
                chars += len(decoder.decode(data))
            return chars + len(decoder.decode(b"", final=True))
        except UnicodeDecodeError:
            return None


def inventory_skill_tree(skill_fd: int) -> SkillTree:
    """Scan visible entries in a pinned directory without following links."""
    entries: dict[str, os.stat_result] = {}
    active_files: dict[str, os.stat_result] = {}
    protected: set[str] = set()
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
                if entry.name.startswith("."):
                    continue
                path = f"{parent}/{entry.name}" if parent else entry.name
                status = entries[path] = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(status.st_mode):
                    pending.append(path)
                elif stat.S_ISREG(status.st_mode):
                    active_files[path] = status
                else:
                    protected.add(path)
    return SkillTree(entries, active_files, frozenset(protected))

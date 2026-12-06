"""Skill tools shared by chat and the learner's review, with Hermes' ownership and read-before-write guards.

In chat, ``skill_manage`` changes any workspace skill and the skills it creates belong to their human owner, like
Hermes' foreground ``skill_manage``. In a review, the learner changes only learner-owned skills, must load a file in the
same review before changing it, and records each change as it lands, like Hermes' background-review guards. The review's
read tools take the names and arguments of the agent's skill tools, so a review can serve the same schemas.
"""

from __future__ import annotations

import asyncio
import json
import weakref
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Literal, assert_never

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.skill_learning.library import (
    MAX_LEARNED_SKILL_MD_CHARS,
    MAX_LEARNED_SKILL_TOTAL_BYTES,
    MAX_LEARNED_SUPPORT_FILE_CHARS,
    MAX_LEARNED_SUPPORT_FILES,
    SkillFile,
    content_digest,
    create_skill,
    learned_skill_directories,
    read_skill_file,
    remove_skill_file,
    skill_read_call,
    skill_tree_stats,
    support_file_paths,
    write_skill_file,
)
from mindroom.skill_learning.validation import MAX_SKILL_FILE_CHARS, SkillEditError
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.skills import (
    SKILL_FILENAME,
    build_skills_toolkit,
    normalize_skill_path,
    parse_skill_markdown,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.skills import SkillsToolkit

__all__ = [
    "ReviewFile",
    "ReviewProgress",
    "SkillAction",
    "SkillCatalog",
    "SkillChange",
    "SkillTools",
    "library_turn",
    "load_skill_catalog",
    "manage_skill_in_chat",
]

# A plain alias: tool_schema unwraps Literal directly when building the provider schema.
SkillAction = Literal["create", "patch", "edit", "write_file", "remove_file"]
# The tool calls of one reply run concurrently, and chat, a review, and archival may change one library at once,
# while each change builds on the last read of its file; like Hermes, which never runs skill_manage in parallel, they
# take turns.
_LIBRARY_TURNS: weakref.WeakValueDictionary[Path, asyncio.Lock] = weakref.WeakValueDictionary()


def library_turn(skills_root: Path) -> asyncio.Lock:
    """Return the lock every skill tool of one skills directory in this process takes turns with."""
    return _LIBRARY_TURNS.setdefault(skills_root, asyncio.Lock())


@dataclass(frozen=True)
class SkillChange:
    """One ``skill_manage`` call."""

    action: SkillAction
    name: str
    content: str | None = None
    old_string: str | None = None
    new_string: str | None = None
    file_path: str | None = None
    file_content: str | None = None
    replace_all: bool = False


@dataclass(frozen=True)
class _CatalogEntry:
    """One skill the agent can use."""

    name: str
    description: str
    directory: str | None
    learned: bool

    @property
    def owner(self) -> str:
        """Return who may change the skill: the learner, its human owner, or nobody for configured skills."""
        if self.directory is None:
            return "configured"
        return "learner" if self.learned else "user"


@dataclass(frozen=True)
class SkillCatalog:
    """The agent's effective skills and every name a new skill must not shadow."""

    skills: SkillsToolkit | None
    entries: dict[str, _CatalogEntry]
    reserved_names: frozenset[str]


def load_skill_catalog(config: Config, runtime_paths: RuntimePaths, agent_name: str, skills_root: Path) -> SkillCatalog:
    """Return the skills the agent loads now, with the strict ownership check that edits use."""
    plugin_skill_roots = config_plugins(config, runtime_paths).skill_roots
    skills = build_skills_toolkit(
        agent_name,
        config,
        workspace_root=skills_root.parent,
        plugin_skill_roots=plugin_skill_roots,
    )
    loaded = skills.skills if skills is not None else ()
    workspace_directories = (
        {skill.name: directory for skill in loaded if (directory := skills.workspace_directory(skill.name)) is not None}
        if skills is not None
        else {}
    )
    learned = learned_skill_directories(skills_root, workspace_directories.values())
    entries = {
        skill.name: _CatalogEntry(
            name=skill.name,
            description=skill.description,
            directory=workspace_directories.get(skill.name),
            learned=workspace_directories.get(skill.name) in learned,
        )
        for skill in loaded
    }
    reserved = {name.lower() for name in entries} | {name.lower() for name in config.get_agent(agent_name).skills}
    return SkillCatalog(skills, entries, frozenset(reserved))


@dataclass
class ReviewFile:
    """One file a review changed: its content before the review's first change and after its last, None when absent."""

    skill: str
    before: str | None
    after: str | None = None


@dataclass
class ReviewProgress:
    """The skills and files a review changed, recorded as each write lands; ``files`` keeps the order of first change."""

    changes: dict[str, str] = field(default_factory=dict)
    files: dict[tuple[str, str], ReviewFile] = field(default_factory=dict)
    failed: bool = False


async def manage_skill_in_chat(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    skills_root: Path,
    change: SkillChange,
) -> str:
    """Apply one chat-time change to the library as it is once this call's turn comes."""
    async with library_turn(skills_root):
        catalog = await asyncio.to_thread(load_skill_catalog, config, runtime_paths, agent_name, skills_root)
        return await SkillTools(skills_root, catalog.entries, catalog.reserved_names)._apply(change)


@dataclass
class SkillTools:
    """One agent's workspace skill tools, acting for the learner when ``progress`` records a review."""

    skills_root: Path
    catalog: dict[str, _CatalogEntry]
    reserved_names: frozenset[str]
    progress: ReviewProgress | None = None
    configured: SkillsToolkit | None = None
    _reads: dict[tuple[str, str], SkillFile] = field(default_factory=dict, init=False)
    _turn: asyncio.Lock = field(init=False)

    def __post_init__(self) -> None:
        """Share one turn lock with every other user of the same skills directory in this process."""
        self._turn = library_turn(self.skills_root)

    @property
    def learner(self) -> bool:
        """Return whether these tools act for the learner's review."""
        return self.progress is not None

    async def skill(
        self,
        name: str,
        path: str | None = None,
        mindroom_output_path: str | None = None,
    ) -> str:
        """Load SKILL.md and list its files, or read one supporting file by its skill-relative POSIX path."""
        if mindroom_output_path is not None:
            return _refusal("mindroom_output_path is not available during a skill review.")
        async with self._turn:
            entry = self.catalog.get(name)
            if entry is None:
                return _refusal(f"Unknown skill {name!r}.")
            try:
                relative_path = normalize_skill_path(path) if path else SKILL_FILENAME
                payload = await self._load(entry, relative_path)
            except (OSError, ValueError) as exc:
                return _refusal(str(exc))
            return _reply(payload)

    async def _load(self, entry: _CatalogEntry, relative_path: str) -> dict[str, object]:
        if entry.directory is None:
            assert self.configured is not None
            result = await asyncio.to_thread(self.configured.skill, entry.name, relative_path)
            payload: dict[str, object] = json.loads(result) if isinstance(result, str) else result
            if isinstance(error := payload.get("error"), str):
                raise SkillEditError(error)
            if isinstance(content := payload.get("content"), str) and len(content) > MAX_SKILL_FILE_CHARS:
                msg = f"{relative_path} is too large to load inline during skill review ({MAX_SKILL_FILE_CHARS} chars max)."
                raise SkillEditError(msg)
            return {**payload, "owner": entry.owner}
        loaded = await asyncio.to_thread(read_skill_file, self.skills_root, entry.directory, relative_path)
        if loaded is None:
            msg = f"{relative_path} does not exist in {entry.name!r}."
            raise SkillEditError(msg)
        self._reads[entry.directory, relative_path] = loaded
        payload: dict[str, object] = {
            "skill_name": entry.name,
            "owner": "learner" if loaded.learned else "user",
            "content": loaded.content,
        }
        if self.learner:
            with suppress(SkillEditError, OSError):
                support_files, total_bytes = await asyncio.to_thread(
                    skill_tree_stats,
                    self.skills_root,
                    entry.directory,
                )
                file_cap = (
                    MAX_LEARNED_SKILL_MD_CHARS if relative_path == SKILL_FILENAME else MAX_LEARNED_SUPPORT_FILE_CHARS
                )
                budget = {
                    "file_chars": len(loaded.content),
                    "file_char_cap": file_cap,
                    "skill_total_bytes": total_bytes,
                    "skill_total_byte_cap": MAX_LEARNED_SKILL_TOTAL_BYTES,
                    "support_files": support_files,
                    "support_file_cap": MAX_LEARNED_SUPPORT_FILES,
                }
                if (
                    len(loaded.content) > file_cap
                    or total_bytes > MAX_LEARNED_SKILL_TOTAL_BYTES
                    or support_files > MAX_LEARNED_SUPPORT_FILES
                ):
                    budget["over_cap_non_growth"] = True
                payload["budget"] = budget
        if relative_path == SKILL_FILENAME:
            files, truncated = await asyncio.to_thread(support_file_paths, self.skills_root, entry.directory)
            payload.update(description=entry.description, files=files)
            if truncated:
                payload["files_truncated"] = True
        else:
            payload["path"] = relative_path
        return payload

    async def skill_manage(
        self,
        action: SkillAction,
        name: str,
        content: str | None = None,
        old_string: str | None = None,
        new_string: str | None = None,
        file_path: str | None = None,
        file_content: str | None = None,
        replace_all: bool = False,
    ) -> str:
        """Apply one skill change; the agent-facing schema is ``SkillManageTools.skill_manage``."""
        change = SkillChange(action, name, content, old_string, new_string, file_path, file_content, replace_all)
        async with self._turn:
            return await self._apply(change)

    async def _apply(self, change: SkillChange) -> str:
        entry = self.catalog.get(change.name)
        if change.action != "create" and (refusal := self._edit_refusal(change.name, entry)) is not None:
            return refusal
        # An adopted skill may live in a directory named differently from its frontmatter name.
        directory = change.name if entry is None or entry.directory is None else entry.directory
        try:
            relative_path = await self._change(change, directory)
        except (OSError, ValueError) as exc:
            return _refusal(str(exc))
        return _reply({"success": True, "action": change.action, "name": change.name, "file_path": relative_path})

    async def _change(self, change: SkillChange, directory: str) -> str:
        """Apply a validated change and return the file it changed."""
        name = change.name
        if change.action == "create":
            await self._create(name, _required(change.content, "content"))
            return SKILL_FILENAME
        if change.action == "edit":
            await self._write(
                name,
                directory,
                SKILL_FILENAME,
                _required(change.content, "content"),
                await self._current(directory, SKILL_FILENAME),
            )
            return SKILL_FILENAME
        if change.action == "patch":
            target = SKILL_FILENAME if change.file_path is None else normalize_skill_path(change.file_path)
            read = await self._current(directory, target)
            if read is None and not self.learner:
                msg = f"{target} does not exist."
                raise SkillEditError(msg)
            patched = _patched(read, name, target, change.old_string, change.new_string, change.replace_all)
            await self._write(name, directory, target, patched, read)
            return target
        target = normalize_skill_path(_required(change.file_path, "file_path"))
        if change.action == "write_file":
            if target == SKILL_FILENAME:
                msg = "Use edit or patch to change SKILL.md."
                raise SkillEditError(msg)
            content = _required(change.file_content, "file_content")
            await self._write(name, directory, target, content, await self._current(directory, target))
        elif change.action == "remove_file":
            await self._remove(name, directory, target, await self._current(directory, target))
        else:
            assert_never(change.action)
        return target

    def _edit_refusal(self, name: str, entry: _CatalogEntry | None) -> str | None:
        if entry is None:
            return _refusal(f"Unknown skill {name!r}; create it or check the skill name.")
        if entry.directory is None:
            return _refusal(f"Skill {name!r} is not in its own workspace skill directory and is read-only.")
        if self.learner and not entry.learned:
            return _refusal(f"Skill {name!r} is {entry.owner}-owned and read-only; mention the needed change instead.")
        return None

    async def _file(
        self,
        operation: Callable[[], None],
        *,
        name: str,
        action: str,
        path: tuple[str, str],
        before: SkillFile | None,
        after: str | None,
    ) -> None:
        """Run one file change in a thread that lands before a cancellation goes through, keeping this turn held.

        A review records the change when the write lands, so a notice after a timeout or a stop still names it.
        """

        async def change() -> None:
            await asyncio.to_thread(operation)
            if self.progress is not None:
                self.progress.changes.setdefault(name, action)
                previous = before.content if before is not None else None
                self.progress.files.setdefault(path, ReviewFile(name, previous)).after = after

        await run_coroutine_until_complete(change())

    async def _current(self, directory: str, relative_path: str) -> SkillFile | None:
        """Return the version a write builds on: the review's last read of it, or in chat the file as it is now."""
        if self.learner:
            return self._reads.get((directory, relative_path))
        return await asyncio.to_thread(read_skill_file, self.skills_root, directory, relative_path)

    async def _create(self, name: str, content: str) -> None:
        await self._file(
            partial(
                create_skill,
                self.skills_root,
                name,
                content,
                reserved_names=self.reserved_names,
                learner=self.learner,
            ),
            name=name,
            action="created",
            path=(name, SKILL_FILENAME),
            before=None,
            after=content,
        )
        frontmatter, _ = parse_skill_markdown(content)
        self.catalog[name] = _CatalogEntry(
            name,
            frontmatter["description"],
            name,
            learned=self.learner,
        )
        self.reserved_names |= {name}
        self._reads[name, SKILL_FILENAME] = SkillFile(content, content_digest(content), learned=self.learner, name=name)

    async def _remove(self, name: str, directory: str, relative_path: str, read: SkillFile | None) -> None:
        await self._file(
            partial(
                remove_skill_file,
                self.skills_root,
                directory,
                relative_path,
                expected_digest=read.digest if read else None,
                learner=self.learner,
            ),
            name=name,
            action="updated",
            path=(directory, relative_path),
            before=read,
            after=None,
        )
        self._reads.pop((directory, relative_path), None)

    async def _write(
        self,
        name: str,
        directory: str,
        relative_path: str,
        content: str,
        read: SkillFile | None,
    ) -> None:
        await self._file(
            partial(
                write_skill_file,
                self.skills_root,
                directory,
                relative_path,
                content,
                expected_digest=read.digest if read else None,
                learner=self.learner,
            ),
            name=name,
            action="updated",
            path=(directory, relative_path),
            before=read,
            after=content,
        )
        self._reads[directory, relative_path] = SkillFile(
            content,
            content_digest(content),
            learned=self.learner,
            name=name,
        )


def _patched(
    read: SkillFile | None,
    name: str,
    relative_path: str,
    old_string: str | None,
    new_string: str | None,
    replace_all: bool,
) -> str:
    if read is None:
        msg = f"Load {relative_path} of {name!r} with {skill_read_call(name, relative_path)} before patching it."
        raise SkillEditError(msg)
    content = read.content
    old = _required(old_string, "old_string")
    new = _required(new_string, "new_string")
    matches = content.count(old) if old else 0
    if matches == 0 or (matches > 1 and not replace_all):
        problem = "was not found" if matches == 0 else f"occurs {matches} times; add context or set replace_all"
        msg = f"old_string {problem}. Current start of {relative_path}: {content[:500]!r}"
        raise SkillEditError(msg)
    return content.replace(old, new, -1 if replace_all else 1)


def _reply(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _refusal(error: str) -> str:
    return _reply({"success": False, "error": error})


def _required(value: str | None, argument: str) -> str:
    if value is None:
        msg = f"{argument} is required for this action."
        raise SkillEditError(msg)
    return value

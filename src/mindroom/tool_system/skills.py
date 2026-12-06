# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""Discover skills in operator roots and workspaces and serve their files on demand."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import re
import stat
import unicodedata
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
from ntpath import isreserved
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast

import json5

from mindroom import yaml_io
from mindroom.background_tasks import create_background_task
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.output_files import (
    finalize_tool_output_file,
    output_error_receipt,
    prepare_tool_output_file,
    saved_tool_output_receipt,
    with_optional_output_path,
    write_bytes_to_output_path,
)
from mindroom.tool_system.skill_usage import record_skill_use
from mindroom.tool_system.tool_function import OUTPUT_PATH_ARGUMENT, normalize_output_path_argument

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.tool_system.output_files import ToolOutputFilePolicy
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = [
    "MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS",
    "MAX_WORKSPACE_SKILL_FILE_BYTES",
    "MAX_WORKSPACE_SKILL_NAME_CHARS",
    "SKILL_FILENAME",
    "SKILL_FUNCTION_NAMES",
    "RefusedWorkspaceSkill",
    "Skill",
    "SkillListing",
    "SkillMarkdownError",
    "SkillsToolkit",
    "agent_workspace_skills_root",
    "build_skills_toolkit",
    "clear_skill_cache",
    "default_skill_roots",
    "get_skill_snapshot",
    "get_user_skills_dir",
    "list_skill_files",
    "list_skill_listings",
    "normalize_skill_path",
    "parse_skill_markdown",
    "parse_skill_metadata",
    "read_operator_skill_markdown",
    "resolve_skill_listing",
    "skill_can_edit",
    "skill_frontmatter_name",
    "workspace_entry_names",
]

logger = get_logger(__name__)

SKILL_FILENAME = "SKILL.md"
# The function of an agent's skills toolkit; it has no owning toolkit and only reads skills.
SKILL_FUNCTION_NAMES = frozenset({"skill"})
_WORKSPACE_SKILLS_DIRNAME = "skills"
_MAX_WORKSPACE_SKILLS = 256
MAX_WORKSPACE_SKILL_FILE_BYTES = 1 << 20
_MAX_WORKSPACE_SKILLS_BYTES = 8 << 20
# Names and descriptions reach every system prompt, not only the skills a model opens.
MAX_WORKSPACE_SKILL_NAME_CHARS = 64
MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS = 1024
_MAX_OPERATOR_SKILL_FILE_BYTES = 8 << 20
_MAX_SKILL_LISTING_ENTRIES = 256
_MAX_SKILL_LISTING_DEPTH = 8
# Worker code can plant any number of entries, so a workspace skill listing examines only this many.
_MAX_SKILL_SCANNED_ENTRIES = 1024
_PROMPT_HEADER = (
    "<skills_system>",
    "Available skills (load via skill tool, not callable directly):",
)
_FRONTMATTER_PATTERN = re.compile(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*\r?$(.*)\Z", re.MULTILINE | re.DOTALL)

# One SKILL.md path with its mtime and size. Support files never affect discovery or prompt caches.
_SkillFilesEntry = tuple[str, int, int]
_SkillSnapshot = tuple[_SkillFilesEntry, ...]
_SKILL_CACHE: dict[Path, tuple[_SkillSnapshot, list[Skill]]] = {}
_THIS_DIR = Path(__file__).resolve().parent
_BUNDLED_SKILLS_DEV_DIR = _THIS_DIR.parents[2] / "skills"
_BUNDLED_SKILLS_PACKAGE_DIR = _THIS_DIR.parent / "_bundled_skills"


@dataclass(frozen=True, slots=True)
class Skill:
    """A discovered skill and the raw text of its SKILL.md."""

    name: str
    description: str
    content: str
    source_path: Path
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RefusedWorkspaceSkill:
    """A workspace ``SKILL.md`` that did not load, by its path in the workspace, and why."""

    path: str
    reason: str


class _SkillInstructions(TypedDict):
    skill_name: str
    description: str
    content: str
    files: tuple[str, ...]
    files_truncated: NotRequired[bool]
    directory: NotRequired[str]


class SkillsToolkit(Toolkit):
    """One agent's skills: a single read-only ``skill`` tool, and the skills section of the system prompt.

    Workspace skills, which worker code can write, are read through no-follow descriptors, and loading one records
    its use for the skill learner's inactivity clock. Operator skills allow a linked skill root, but no links below it.
    """

    def __init__(
        self,
        skills: Mapping[str, Skill],
        *,
        workspace_roots: Mapping[str, Path],
        output_file_policy: ToolOutputFilePolicy | None = None,
        worker_isolated: bool = False,
    ) -> None:
        super().__init__(name="skills")
        self._skills = dict(skills)
        # The workspace root of each skill that came from an agent workspace.
        self._workspace_roots = dict(workspace_roots)
        self._output_file_policy = output_file_policy
        self._worker_isolated = worker_isolated

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Expose the reserved output argument only when this toolkit can honor it."""
        if (policy := self._output_file_policy) is not None:
            parameters = with_optional_output_path(function.parameters, tools_use_workdir=policy.tools_use_workdir)
            return replace(function, parameters=parameters, strict=False)
        parameters = dict(function.parameters)
        parameters["properties"] = {
            name: schema for name, schema in parameters["properties"].items() if name != OUTPUT_PATH_ARGUMENT
        }
        return replace(function, parameters=parameters, offer_output_path=False)

    def workspace_directory(self, name: str) -> str | None:
        """Return the workspace directory name of a loaded workspace skill, if any."""
        return self._skills[name].source_path.name if name in self._workspace_roots else None

    @property
    def skills(self) -> tuple[Skill, ...]:
        """The loaded skills, in the order the prompt lists them."""
        return tuple(self._skills.values())

    def prompt_block(self) -> str:
        """Return the skills section of the system prompt, or ``""`` when no skill loaded.

        It names no support file, which ``skill(name=...)`` lists, so a new file in a skill
        leaves the system prompt, and with it every open conversation's prompt cache, unchanged.
        """
        if not self._skills:
            return ""
        lines = list(_PROMPT_HEADER)
        for skill in self._skills.values():
            lines.append("<skill>")
            lines.append(f"  <name>{skill.name}</name>")
            lines.append(f"  <description>{skill.description}</description>")
            lines.append("</skill>")
        lines.append("</skills_system>")
        return "\n".join(lines)

    @tool
    def skill(
        self,
        name: str,
        path: str | None = None,
        mindroom_output_path: str | None = None,
    ) -> str | dict[str, object]:
        """Load SKILL.md and list its files, or read one supporting file. Run scripts with shell if available.

        Args:
            name: Skill name.
            path: Skill-relative POSIX path (e.g. checklist.md, references/api.md, scripts/check.sh or
                assets/template.json). Omit or pass SKILL.md to load the instructions.
            mindroom_output_path: Save the result to a file (raw bytes for binary files).

        """
        policy = self._output_file_policy
        request = None
        if policy is not None:
            request = prepare_tool_output_file(policy, tool_name="skill", output_path=mindroom_output_path)
            if isinstance(request, dict):
                return request
        elif mindroom_output_path is not None:
            return json.dumps({"error": "mindroom_output_path is unavailable without an output workspace."})
        if (skill := self._skills.get(name)) is None:
            return json.dumps({"error": f"Skill '{name}' not found", "available_skills": ", ".join(self._skills)})

        try:
            relative_path = normalize_skill_path(path) if path else SKILL_FILENAME
            if relative_path == SKILL_FILENAME:
                payload = self.instructions_payload(name)
            else:
                payload, binary = self._read_support_file(skill, relative_path)
                if binary is not None and policy is not None and request is not None and request.path is not None:
                    return _export_skill_bytes(policy, mindroom_output_path, binary)
        except (OSError, ValueError) as exc:
            return json.dumps(
                {
                    "skill_name": name,
                    "error": f"Cannot read skill file: {exc.strerror if isinstance(exc, OSError) else exc}",
                },
            )
        result = finalize_tool_output_file(request, payload) if request is not None else payload
        return json.dumps(payload, ensure_ascii=False) if result is payload else cast("dict[str, object]", result)

    def instructions_payload(self, name: str) -> _SkillInstructions:
        """Load the turn's SKILL.md plus a live listing, and record use for a workspace skill."""
        skill = self._skills[name]
        root, folder = self._read_location(skill)
        try:
            files, truncated = list_skill_files(root, folder)
        except OSError:
            # The skill folder may have disappeared since discovery; the turn still has its instructions.
            files, truncated = (), False
        payload: _SkillInstructions = {
            "skill_name": skill.name,
            "description": skill.description,
            "content": skill.content,
            "files": files,
        }
        if truncated:
            payload["files_truncated"] = True
        if (directory := self._runnable_directory(skill)) is not None:
            payload["directory"] = directory
        self._record_use(name)
        return payload

    def _read_location(self, skill: Skill) -> tuple[Path, Path]:
        if (workspace := self._workspace_roots.get(skill.name)) is not None:
            return workspace, skill.source_path.relative_to(workspace)
        return skill.source_path.resolve(), Path()

    def _runnable_directory(self, skill: Skill) -> str | None:
        if not self._worker_isolated:
            return skill.source_path.as_posix()
        if (workspace := self._workspace_roots.get(skill.name)) is not None:
            return skill.source_path.relative_to(workspace).as_posix()
        return None

    def _read_support_file(self, skill: Skill, relative_path: str) -> tuple[dict[str, object], bytes | None]:
        root, folder = self._read_location(skill)
        workspace = skill.name in self._workspace_roots
        limit = MAX_WORKSPACE_SKILL_FILE_BYTES if workspace else _MAX_OPERATOR_SKILL_FILE_BYTES
        raw = read_regular_file_within_root(root, folder / relative_path, max_bytes=limit)
        self._record_use(skill.name)
        payload: dict[str, object] = {"skill_name": skill.name, "path": relative_path}
        if b"\x00" not in raw:
            try:
                payload["content"] = raw.decode("utf-8")
            except UnicodeDecodeError:
                pass
            else:
                return payload, None
        payload.update(
            binary=True,
            mime_type=mimetypes.guess_type(relative_path)[0] or "application/octet-stream",
            size_bytes=len(raw),
        )
        if (directory := self._runnable_directory(skill)) is not None:
            payload["runnable_path"] = f"{directory}/{relative_path}"
        if self._output_file_policy is not None:
            payload["hint"] = "Pass mindroom_output_path to export the raw bytes."
        return payload, raw

    def _record_use(self, skill_name: str) -> None:
        """Record one agent load of a workspace skill directory; configured skills are not recorded.

        Skill functions can run on the event loop, so there the usage write runs in a thread.
        """
        workspace_root = self._workspace_roots.get(skill_name)
        skill = self._skills.get(skill_name)
        if (
            workspace_root is None
            or skill is None
            or skill.source_path.parent != workspace_root / _WORKSPACE_SKILLS_DIRNAME
        ):
            return
        record = partial(record_skill_use, skill.source_path)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            record()
            return
        create_background_task(asyncio.to_thread(record), name="record_skill_use")


def _export_skill_bytes(policy: ToolOutputFilePolicy, output_path: str | None, data: bytes) -> dict[str, object]:
    path = normalize_output_path_argument(output_path)
    assert isinstance(path, str)
    result = write_bytes_to_output_path(policy, path, data)
    if isinstance(result, str):
        return output_error_receipt(result)
    return {
        "mindroom_tool_output": saved_tool_output_receipt(
            path=str(result.absolute_path) if policy.tools_use_workdir else path,
            byte_count=result.byte_count,
            output_format="binary",
            overwritten=result.overwritten,
        ),
    }


def _safe_skill_segment(segment: str) -> bool:
    return (
        bool(segment)
        and not segment.startswith(".")
        and segment != "__pycache__"
        and "\\" not in segment
        and ":" not in segment
        and not isreserved(segment)
        and not any(unicodedata.category(character) in {"Cc", "Cs"} for character in segment)
    )


def normalize_skill_path(path: str) -> str:
    """Return a safe skill-relative POSIX file path, accepting a leading ``./``."""
    while path.startswith("./"):
        path = path[2:]
    # Case-insensitive volumes can otherwise treat a supporting path as the real SKILL.md.
    if path != SKILL_FILENAME and path.casefold() == SKILL_FILENAME.casefold():
        msg = f"Use the exact spelling {SKILL_FILENAME} for the skill instructions."
        raise ValueError(msg)
    if not all(_safe_skill_segment(segment) for segment in path.split("/")):
        msg = "Path must name a visible file relative to the skill, with safe POSIX path segments."
        raise ValueError(msg)
    return path


def list_skill_files(root: Path | int, folder: str | Path = Path()) -> tuple[tuple[str, ...], bool]:
    """List safe support paths through no-follow descriptors, under shared scan, depth and result bounds."""
    files: list[str] = []
    scanned = 0
    truncated = False

    def walk(directory_fd: int, parents: tuple[str, ...]) -> None:
        nonlocal scanned, truncated
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                scanned += 1
                if _safe_skill_segment(entry.name) and (parents or entry.name.casefold() != SKILL_FILENAME.casefold()):
                    parts = (*parents, entry.name)
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if len(parts) == _MAX_SKILL_LISTING_DEPTH:
                                truncated = True
                            elif scanned < _MAX_SKILL_SCANNED_ENTRIES:
                                with open_directory_within_root(directory_fd, entry.name) as child_fd:
                                    walk(child_fd, parts)
                        elif entry.is_file(follow_symlinks=False):
                            files.append("/".join(parts))
                    except OSError:
                        # Entries may be inaccessible or change under us; never follow a replacement link.
                        pass
                if scanned >= _MAX_SKILL_SCANNED_ENTRIES or len(files) == _MAX_SKILL_LISTING_ENTRIES:
                    truncated = True
                    return

    with open_directory_within_root(root, folder) as directory_fd:
        walk(directory_fd, ())
    return tuple(sorted(files)), truncated


def build_skills_toolkit(
    agent_name: str,
    config: Config,
    *,
    workspace_root: Path,
    plugin_skill_roots: Sequence[Path],
    output_file_policy: ToolOutputFilePolicy | None = None,
    worker_isolated: bool = False,
    only: Collection[str] | None = None,
    refused: list[RefusedWorkspaceSkill] | None = None,
) -> SkillsToolkit | None:
    """Build a turn's skills, giving installed, allowlisted operator skills precedence over workspace skills."""
    if only is not None and not only:
        return None
    allowlist = config.get_agent(agent_name).skills
    installed = {
        skill.name: skill
        for root in (default_skill_roots(plugin_skill_roots) if allowlist else ())
        for skill in _load_root_skills(root)
        if skill.name in allowlist
    }
    skills = {name: installed[name] for name in allowlist if name in installed}
    workspace_roots: dict[str, Path] = {}
    refused = [] if refused is None else refused
    for skill in _load_workspace_skills(workspace_root, refused):
        if skill.name in installed:
            path = (skill.source_path / SKILL_FILENAME).relative_to(workspace_root).as_posix()
            refused.append(RefusedWorkspaceSkill(path, f"Conflicts with configured skill '{skill.name}'"))
            continue
        skills[skill.name] = skill
        workspace_roots[skill.name] = workspace_root
    if only is not None:
        skills = {name: skill for name, skill in skills.items() if name in only}
        workspace_roots = {name: root for name, root in workspace_roots.items() if name in skills}
    if not skills and not (allowlist and only is None):
        return None
    return SkillsToolkit(
        skills,
        workspace_roots=workspace_roots,
        output_file_policy=output_file_policy,
        worker_isolated=worker_isolated,
    )


@dataclass(frozen=True)
class SkillListing:
    """Summary information for a discoverable skill."""

    name: str
    description: str
    path: Path
    origin: str


def get_user_skills_dir() -> Path:
    """Return the user-managed skills directory."""
    return Path.home() / ".mindroom" / "skills"


def _get_bundled_skills_dir() -> Path:
    """Return the bundled skills directory from repo checkout or installed package."""
    if _BUNDLED_SKILLS_DEV_DIR.exists():
        return _BUNDLED_SKILLS_DEV_DIR
    if _BUNDLED_SKILLS_PACKAGE_DIR.exists():
        return _BUNDLED_SKILLS_PACKAGE_DIR
    return _BUNDLED_SKILLS_DEV_DIR


def default_skill_roots(plugin_skill_roots: Sequence[Path]) -> list[Path]:
    """Return the default skill search roots in precedence order: bundled, the plugins', then the user's."""
    return _unique_paths([_get_bundled_skills_dir(), *plugin_skill_roots, get_user_skills_dir()])


def agent_workspace_skills_root(workspace_root: Path) -> Path:
    """Return the ``skills`` directory of an agent's workspace."""
    return workspace_root / _WORKSPACE_SKILLS_DIRNAME


def list_skill_listings(plugin_skill_roots: Sequence[Path]) -> list[SkillListing]:
    """Return the skill listings of the default skill roots with precedence rules applied, the plugins' labeled plugin.

    Each root is read as agents load it, so the listings name every skill an agent can be given.
    """
    bundled_root = _get_bundled_skills_dir().expanduser().resolve()
    user_root = get_user_skills_dir().expanduser().resolve()
    plugin_roots = {root.expanduser().resolve() for root in plugin_skill_roots}

    skills_by_name: dict[str, SkillListing] = {}
    for root in default_skill_roots(plugin_skill_roots):
        origin = _root_origin(root, bundled_root, user_root, plugin_roots)
        for skill in _load_root_skills(root):
            skills_by_name[skill.name] = SkillListing(
                skill.name,
                skill.description,
                skill.source_path / SKILL_FILENAME,
                origin,
            )

    return sorted(skills_by_name.values(), key=lambda item: item.name.lower())


def resolve_skill_listing(skill_name: str, plugin_skill_roots: Sequence[Path]) -> SkillListing | None:
    """Resolve a skill listing by name, honoring precedence rules."""
    normalized = skill_name.strip().lower()
    if not normalized:
        return None
    for listing in list_skill_listings(plugin_skill_roots):
        if listing.name.lower() == normalized:
            return listing
    return None


def skill_can_edit(skill_path: Path) -> bool:
    """Return True if a skill file is editable by users."""
    user_root = get_user_skills_dir().expanduser().resolve()
    try:
        resolved = skill_path.expanduser().resolve()
    except OSError:
        return False
    if resolved != user_root and user_root not in resolved.parents:
        return False
    return os.access(resolved, os.W_OK)


def clear_skill_cache() -> None:
    """Clear cached skill loads."""
    _SKILL_CACHE.clear()


def get_skill_snapshot(roots: Sequence[Path]) -> _SkillSnapshot:
    """Return a snapshot of SKILL.md files under the provided roots."""
    entries: list[_SkillFilesEntry] = []
    for root in _unique_paths(roots):
        entries.extend(_snapshot_skill_files(root))
    entries.sort()
    return tuple(entries)


def _snapshot_skill_files(root: Path) -> list[_SkillFilesEntry]:
    """Return the state of each skill folder ``_read_skill_root`` reads, so a linked folder changes the snapshot too."""
    if not root.exists() or not root.is_dir():
        return []
    try:
        folders = _skill_folders(root)
    except OSError:
        return []

    entries: list[_SkillFilesEntry] = []
    for folder in folders:
        skill_file = folder / SKILL_FILENAME
        try:
            st = skill_file.lstat()
            if stat.S_ISREG(st.st_mode):
                entries.append((str(skill_file), st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    entries.sort()
    return entries


def _skill_folders(root: Path) -> list[Path]:
    """Return ``root`` when it is one skill folder, otherwise each visible skill folder below it, in directory order."""
    if (root / SKILL_FILENAME).exists():
        return [root]
    return [path for path in root.iterdir() if not path.name.startswith(".") and (path / SKILL_FILENAME).exists()]


class SkillMarkdownError(ValueError):
    """A ``SKILL.md`` whose frontmatter skill loading cannot read."""


def _match_skill_frontmatter(content: str) -> re.Match[str] | None:
    # With no closing fence the pattern backtracks quadratically before failing, so skip it when it cannot match.
    return _FRONTMATTER_PATTERN.match(content) if "\n---" in content else None


def _frontmatter_yaml(content: str, match: re.Match[str]) -> str:
    """Return the frontmatter of ``match``, led by line breaks so YAML errors name lines of ``SKILL.md``."""
    return "\n" * content.count("\n", 0, match.start(1)) + match.group(1)


def parse_skill_markdown(
    content: str,
    *,
    require_frontmatter: bool = True,
    operator_owned: bool = False,
) -> tuple[dict[str, Any], str]:
    """Split ``SKILL.md`` into instructions and YAML; aliases are only allowed for operator-owned skills."""
    match = _match_skill_frontmatter(content)
    if match is None:
        if not require_frontmatter:
            return {}, content.strip()
        msg = "Skill missing frontmatter"
        raise SkillMarkdownError(msg)
    preamble = _frontmatter_yaml(content, match)
    try:
        frontmatter = yaml_io.safe_load(preamble) if operator_owned else yaml_io.safe_load_without_aliases(preamble)
    except Exception as exc:
        msg = f"Failed to parse skill frontmatter: {exc}"
        raise SkillMarkdownError(msg) from exc
    # YAML returns None for both an empty document and a null scalar; only the former means no fields.
    if frontmatter is None and all(not line.strip() or line.lstrip().startswith("#") for line in preamble.splitlines()):
        frontmatter = {}
    if not isinstance(frontmatter, dict):
        msg = "Skill frontmatter must be a mapping"
        raise SkillMarkdownError(msg)
    return cast("dict[str, Any]", frontmatter), match.group(2).strip()


def skill_frontmatter_name(frontmatter: Mapping[str, object], *, folder_name: str) -> str | None:
    """Use the directory name only when the frontmatter omits the name, as discovery does."""
    name = frontmatter.get("name", folder_name)
    return (name.strip() or None) if isinstance(name, str) else None


def _make_skill(folder: Path, frontmatter: dict[str, Any], content: str) -> Skill | None:
    name = skill_frontmatter_name(frontmatter, folder_name=folder.name)
    if name is None:
        logger.warning("Skill missing name", path=str(folder))
        return None
    description = frontmatter.get("description")
    metadata = parse_skill_metadata(frontmatter.get("metadata"), path=str(folder))
    return Skill(
        name=name,
        description=description.strip() if isinstance(description, str) and description.strip() else name,
        content=content,
        source_path=folder,
        metadata=metadata,
    )


def _load_root_skills(root: Path) -> list[Skill]:
    if not root.exists() or not root.is_dir():
        return []

    resolved_root = root.expanduser().resolve()
    snapshot = tuple(_snapshot_skill_files(resolved_root))
    cached = _SKILL_CACHE.get(resolved_root)
    if cached and cached[0] == snapshot:
        return cached[1]

    try:
        skills = _read_skill_root(resolved_root)
    except Exception as exc:
        logger.warning("Failed to load skills", path=str(resolved_root), error=str(exc))
        if cached:
            return cached[1]
        return []

    _SKILL_CACHE[resolved_root] = (snapshot, skills)
    return skills


def _read_skill_root(root: Path) -> list[Skill]:
    """Read one skill folder, or every skill folder directly below ``root``, in directory order."""
    return [skill for folder in _skill_folders(root) if (skill := _read_skill_folder(folder)) is not None]


def read_operator_skill_markdown(folder: Path) -> str:
    """Allow a symlink to the skill directory, but read only a regular SKILL.md inside it."""
    return read_regular_file_within_root(
        folder.resolve(),
        SKILL_FILENAME,
        max_bytes=_MAX_OPERATOR_SKILL_FILE_BYTES,
    ).decode("utf-8")


def _read_skill_folder(folder: Path) -> Skill | None:
    try:
        content = read_operator_skill_markdown(folder)
        return _make_skill(folder, _parse_operator_frontmatter(content, folder / SKILL_FILENAME), content)
    except (OSError, ValueError) as exc:
        logger.warning("Error loading skill", path=str(folder), error=str(exc))
        return None


def _parse_operator_frontmatter(content: str, path: Path) -> dict[str, Any]:
    """Read trusted operator YAML; fall back to key-value lines for hand-written, non-YAML frontmatter."""
    match = _match_skill_frontmatter(content)
    if match is None:
        return {}
    try:
        frontmatter = yaml_io.safe_load(_frontmatter_yaml(content, match))
    except Exception as exc:
        logger.warning("Error parsing skill frontmatter as YAML", path=str(path), error=str(exc))
        return _simple_frontmatter(match.group(1))
    return frontmatter if isinstance(frontmatter, dict) else {}


def _simple_frontmatter(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.strip().split("\n"):
        if ":" in line:
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip().strip('"').strip("'")
    return result


@dataclass(frozen=True)
class _WorkspaceEntryNames:
    """Sorted visible real directories or regular files from one bounded scan of a workspace directory."""

    names: list[str]
    # False when the scan stopped at its limit, so the directory may hold entries it did not see.
    complete: bool


def workspace_entry_names(directory_fd: int, *, directories: bool) -> _WorkspaceEntryNames:
    """Scan only the first entries of a directory worker code can fill, never following links."""
    with os.scandir(directory_fd) as entries:
        scanned = list(islice(entries, _MAX_SKILL_SCANNED_ENTRIES))
        names = sorted(
            entry.name
            for entry in scanned
            if not entry.name.startswith(".")
            and (entry.is_dir(follow_symlinks=False) if directories else entry.is_file(follow_symlinks=False))
        )
    return _WorkspaceEntryNames(names=names, complete=len(scanned) < _MAX_SKILL_SCANNED_ENTRIES)


def _read_workspace_skill_markdown(skill_fd: int, source_path: Path) -> str | None:
    """Return one workspace ``SKILL.md`` read below its pinned directory, or None when it is absent or refused."""
    try:
        return read_regular_file_within_root(
            skill_fd,
            SKILL_FILENAME,
            max_bytes=MAX_WORKSPACE_SKILL_FILE_BYTES,
        ).decode("utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("Refused a workspace skill file", path=str(source_path / SKILL_FILENAME), error=str(exc))
        return None


def _load_workspace_skill(source_path: Path, content: str) -> Skill | str:
    """Build one workspace skill from SKILL.md, or return why it could not be loaded."""
    try:
        frontmatter = parse_skill_markdown(content)[0] if _match_skill_frontmatter(content) else {}
    except SkillMarkdownError as exc:
        logger.warning("Refused skill frontmatter", path=str(source_path), error=str(exc))
        # The reason reaches the agent's prompt, and a parse error can quote planted frontmatter.
        return " ".join(str(exc).split())[:MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS]
    name = frontmatter.get("name", source_path.name)
    if isinstance(name, str) and len(name) > MAX_WORKSPACE_SKILL_NAME_CHARS:
        logger.warning("Refused a workspace skill whose name is too long", path=str(source_path / SKILL_FILENAME))
        return f"Skill name exceeds {MAX_WORKSPACE_SKILL_NAME_CHARS} characters"
    description = frontmatter.get("description", "")
    if isinstance(description, str) and len(description) > MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS:
        logger.warning("Truncated a workspace skill description", path=str(source_path / SKILL_FILENAME))
        frontmatter["description"] = description[:MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS]
    return _make_skill(source_path, frontmatter, content) or "Skill missing name"


def _load_workspace_skills(workspace_root: Path, refused: list[RefusedWorkspaceSkill]) -> list[Skill]:
    """Read one workspace's skills through no-follow descriptors, adding those that do not load to ``refused``.

    Skill files are reread the same way on use.
    """
    skills_root = workspace_root / _WORKSPACE_SKILLS_DIRNAME
    try:
        with open_directory_within_root(workspace_root, _WORKSPACE_SKILLS_DIRNAME) as skills_fd:
            try:
                os.stat(SKILL_FILENAME, dir_fd=skills_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                refused.append(
                    RefusedWorkspaceSkill("skills/SKILL.md", "Place workspace skills in skills/<name>/SKILL.md"),
                )
            skill_names = workspace_entry_names(skills_fd, directories=True).names
            if len(skill_names) > _MAX_WORKSPACE_SKILLS:
                logger.warning(
                    "Loading only the first workspace skills",
                    path=str(skills_root),
                    limit=_MAX_WORKSPACE_SKILLS,
                    found=len(skill_names),
                )
                skill_names = skill_names[:_MAX_WORKSPACE_SKILLS]
            return _load_workspace_skill_directories(skills_fd, skills_root, skill_names, refused)
    except FileNotFoundError:
        return []
    except OSError as exc:
        logger.warning("Refused workspace skills", path=str(skills_root), error=type(exc).__name__)
        return []


def _load_workspace_skill_directories(
    skills_fd: int,
    skills_root: Path,
    skill_names: list[str],
    refused: list[RefusedWorkspaceSkill],
) -> list[Skill]:
    """Load the named skill directories in order until their ``SKILL.md`` files exceed the budget."""
    skills: list[Skill] = []
    loaded_bytes = 0
    for skill_name in skill_names:
        try:
            with open_directory_within_root(skills_fd, skill_name) as skill_fd:
                content = _read_workspace_skill_markdown(skill_fd, skills_root / skill_name)
                if content is None:
                    continue
                # Each file is charged before it is parsed, so skills that fail to load spend the budget too.
                loaded_bytes += len(content.encode())
                if loaded_bytes > _MAX_WORKSPACE_SKILLS_BYTES:
                    break
                skill = _load_workspace_skill(skills_root / skill_name, content)
        except OSError as exc:
            logger.warning("Refused a workspace skill", path=str(skills_root / skill_name), error=type(exc).__name__)
            continue
        if isinstance(skill, str):
            refused.append(RefusedWorkspaceSkill(f"{_WORKSPACE_SKILLS_DIRNAME}/{skill_name}/{SKILL_FILENAME}", skill))
            continue
        skills.append(skill)
    else:
        return skills
    logger.warning("Workspace skills exceed their budget; skipping the rest", path=str(skills_root))
    return skills


def parse_skill_metadata(raw: object, *, path: str) -> dict[str, Any] | None:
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


def _unique_paths(paths: Sequence[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique_paths: list[Path] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_paths.append(resolved)
    return unique_paths


def _root_origin(root: Path, bundled_root: Path, user_root: Path, plugin_roots: set[Path]) -> str:
    if root == bundled_root:
        return "bundled"
    if root == user_root:
        return "user"
    if root in plugin_roots:
        return "plugin"
    return "custom"

"""Workspace skill frontmatter, ownership, and write-safety validation."""

from __future__ import annotations

import re
from typing import Any, cast

import json5

from mindroom.logging_config import get_logger
from mindroom.tool_system.skill_usage import SkillUsage
from mindroom.tool_system.skills import (
    MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS,
    MAX_WORKSPACE_SKILL_FILE_BYTES,
    MAX_WORKSPACE_SKILL_NAME_CHARS,
    SKILL_FILENAME,
    SkillMarkdownError,
    parse_skill_markdown,
    skill_frontmatter_name,
)

__all__ = [
    "MAX_SKILL_FILE_CHARS",
    "PRUNE_GUIDANCE",
    "SkillEditError",
    "find_literal_credential",
    "learner_owns",
    "mindroom_flags",
    "validate_installed_skill_update",
    "validate_skill_content",
    "validate_skill_file_content",
    "validate_workspace_markdown",
]

logger = get_logger(__name__)
MAX_SKILL_FILE_CHARS = 100_000
PRUNE_GUIDANCE = "Prune stale or redundant lines in place."
# Hermes SKILL_PROMPT_DESC_LIMIT: new skills must fit the one-line skill index every prompt carries.
_NEW_DESCRIPTION_CHARS = 60
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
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


def mindroom_flags(frontmatter: dict[str, object], *, path: str) -> dict[str, object]:
    """Return the MindRoom flags from workspace frontmatter."""
    mindroom = (_parse_skill_metadata(frontmatter.get("metadata"), path=path) or {}).get("mindroom")
    return mindroom if isinstance(mindroom, dict) else {}


def learner_owns(flags: dict[str, object], usage: SkillUsage) -> bool:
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
        msg = f"SKILL.md is {len(content)} characters; the limit is {MAX_SKILL_FILE_CHARS}. {PRUNE_GUIDANCE}"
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
    validate_workspace_markdown(name, content, new=new, learner=learner, require_learned=learner)


def validate_workspace_markdown(
    name: str,
    content: str,
    *,
    new: bool = False,
    learner: bool = False,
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
    if require_learned and not learner_owns(mindroom_flags(frontmatter, path=name), SkillUsage()):
        msg = "A learned skill needs `metadata: {mindroom: {learned: true}}` in its frontmatter."
        raise SkillEditError(msg)


def find_literal_credential(content: str) -> re.Match[str] | None:
    """Find a likely literal credential using the skill write guard's formats."""
    return next(filter(None, (pattern.search(content) for pattern in _CREDENTIAL_PATTERNS)), None)


def validate_skill_file_content(relative_path: str, content: str) -> None:
    """Refuse binary, oversized, or likely credential-bearing skill text."""
    if "\x00" in content:
        msg = f"{relative_path} is binary; skill editing requires UTF-8 text."
        raise SkillEditError(msg)
    if len(content.encode()) > MAX_WORKSPACE_SKILL_FILE_BYTES:
        msg = f"{relative_path} exceeds {MAX_WORKSPACE_SKILL_FILE_BYTES} bytes."
        raise SkillEditError(msg)
    if match := find_literal_credential(content):
        line = content.count("\n", 0, match.start()) + 1
        msg = (
            f"Line {line} of {relative_path} looks like a literal credential; replace it with a placeholder such as "
            "<your token> and describe how to obtain it."
        )
        raise SkillEditError(msg)

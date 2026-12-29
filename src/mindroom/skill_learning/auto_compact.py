"""Compact recently used oversized workspace skills after successful reviews."""

from __future__ import annotations

import errno
import os
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from sqlite3 import Error as SQLiteError
from typing import TYPE_CHECKING, Literal

from mindroom.ai_policy import AIPolicyError, with_agent_ai_policy_scope
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    TLS_CERTIFICATE_ERROR,
    AuthenticationFailed,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root
from mindroom.redaction import redact_sensitive_text
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.skill_learning import compact
from mindroom.skill_learning.library import read_skill_file_at
from mindroom.skill_learning.tools import library_turn
from mindroom.skill_learning.tree import inventory_skill_tree
from mindroom.skill_learning.validation import SkillEditError
from mindroom.tool_system.skill_usage import load_skill_usage
from mindroom.tool_system.skills import SKILL_FILENAME, workspace_entry_names

if TYPE_CHECKING:
    from collections.abc import Callable, Collection
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.skill_learning.library import SkillFile
    from mindroom.skill_learning.tree import SkillTree
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["AUTO_COMPACTION_COOLDOWN_SECONDS", "AutoCompactionOutcome", "compact_recent_oversized_skill"]

logger = get_logger(__name__)
AUTO_COMPACTION_COOLDOWN_SECONDS = 86_400


@dataclass
class AutoCompactionOutcome:
    """The result of one automatic compaction attempt."""

    status: Literal["none", "applied", "changed", "cancelled", "error"]
    name: str | None = None
    directory: str | None = None
    before: compact.SkillSize | None = None
    after: compact.SkillSize | None = None
    backup_path: Path | None = None
    summary: str = ""
    error: str | None = None
    # A skill-specific planning failure only affects retries with this editor alias.
    retry_model: str | None = None


@dataclass(frozen=True)
class _PreparedSkill:
    directory: str
    markdown: SkillFile
    tree: SkillTree
    opaque: frozenset[str]
    opaque_bytes: int
    before: compact.SkillSize
    dir_stat: os.stat_result
    prompt: str


def _has_recent_auto_backup(root_fd: int, now: datetime) -> bool:
    """Use auto backup timestamps as the workspace's durable cooldown marker."""
    cutoff = now - timedelta(seconds=AUTO_COMPACTION_COOLDOWN_SECONDS)
    with suppress(FileNotFoundError), open_directory_within_root(root_fd, compact.AUTO_BACKUP_DIR) as auto_fd:
        skills = workspace_entry_names(auto_fd, directories=True)
        if not skills.complete:
            logger.warning("Cannot verify automatic skill compaction cooldown: too many backup directories")
            return True
        for directory in skills.names:
            with suppress(FileNotFoundError), open_directory_within_root(auto_fd, directory) as backups_fd:
                stamps = workspace_entry_names(backups_fd, directories=True)
                if not stamps.complete:
                    logger.warning("Cannot verify auto compaction cooldown: too many backups", directory=directory)
                    return True
                for name in stamps.names:
                    if (stamp := compact.parse_backup_stamp(name)) is not None and cutoff < stamp <= now:
                        return True
    return False


def _apply_auto_replacement(
    skills_root: Path,
    skill: _PreparedSkill,
    files: dict[str, bytes],
    *,
    now: datetime | None,
) -> Path:
    with ExitStack() as stack:
        try:
            root_fd = stack.enter_context(open_directory_within_root(skills_root.parent, skills_root.name))
            live_fd = stack.enter_context(open_directory_within_root(root_fd, skill.directory))
        except OSError as exc:
            if exc.errno in {errno.ENOENT, errno.ENOTDIR, errno.ELOOP}:
                raise compact.SkillChangedError from exc
            raise
        if not os.path.samestat(os.fstat(live_fd), skill.dir_stat):
            raise compact.SkillChangedError
        backup = compact.replace_skill_files(
            root_fd,
            live_fd,
            skill.directory,
            skill.tree,
            skill.opaque,
            files,
            skill.markdown,
            auto=True,
            now=now,
        )
        return skills_root / backup


def _prepare_auto_compaction(
    config: Config,
    agent_name: str,
    skills_root: Path,
    budget: int,
    now: datetime,
    excluded_directories: Collection[str] = (),
    retry_order: tuple[str, ...] = (),
) -> _PreparedSkill | None:
    standing: str | None = None
    with suppress(FileNotFoundError), open_directory_within_root(skills_root.parent, skills_root.name) as root_fd:
        if _has_recent_auto_backup(root_fd, now):
            return None
        entries = workspace_entry_names(root_fd, directories=True)
        if not entries.complete:
            logger.warning("Too many workspace skill entries to select an automatic compaction candidate")
            return None
        usage = load_skill_usage(root_fd)
        cutoff = now - timedelta(days=14)
        retry_rank = {directory: index for index, directory in enumerate(retry_order, 1)}
        recent = sorted(
            (retry_rank.get(directory, 0), now - last_used, directory)
            for directory in entries.names
            if directory not in excluded_directories
            and (record := usage.get(directory)) is not None
            and (last_used := record.last_used_at) is not None
            and last_used >= cutoff
        )
        for _, _, directory in recent:
            with suppress(OSError, ValueError), open_directory_within_root(root_fd, directory) as skill_fd:
                markdown = read_skill_file_at(skill_fd, directory, SKILL_FILENAME, usage[directory])
                if markdown is None or not markdown.learned:
                    continue
                tree = inventory_skill_tree(skill_fd)
                before = compact.SkillSize(len(markdown.content), tree.total_bytes, tree.support_files)
                if compact.within_learner_caps(before, skill_fd, tree):
                    continue
                try:
                    opaque, opaque_bytes, text_sizes = compact.preflight_skill(skill_fd, tree, before.markdown_chars)
                except SkillEditError as exc:
                    logger.info("Skipping automatic skill compaction", directory=directory, error=str(exc))
                    continue
                if standing is None:
                    standing = compact.standing_context(config, skills_root.parent, agent_name, budget)
                available = budget - len(standing)
                evidence, truncated = compact.prepare_skill_evidence(
                    skill_fd,
                    text_sizes,
                    opaque,
                    opaque_bytes,
                    available,
                )
                if truncated:
                    logger.info(
                        "Automatic skill compaction evidence is incomplete",
                        directory=directory,
                        total_bytes=tree.total_bytes,
                        budget=budget,
                    )
                    continue
                prompt = compact.compaction_prompt(markdown.name, standing, evidence)
                dir_stat = os.fstat(skill_fd)
                return _PreparedSkill(directory, markdown, tree, opaque, opaque_bytes, before, dir_stat, prompt)
    return None


def _require_current_compaction(can_apply: Callable[[], bool]) -> None:
    if not can_apply():
        raise compact.CompactionCancelledError


@with_agent_ai_policy_scope
async def compact_recent_oversized_skill(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    *,
    skills_root: Path,
    model_name: str,
    session_id: str,
    identity: ToolExecutionIdentity | None,
    can_apply: Callable[[], bool],
    timeout_seconds: float,
    now: datetime | None = None,
    on_applied: Callable[[AutoCompactionOutcome], None] | None = None,
    excluded_directories: Collection[str] = (),
    retry_order: tuple[str, ...] = (),
    logging_config_provider: Callable[[], Config | None] | None = None,
) -> AutoCompactionOutcome:
    """Prepare and rewrite at most one recently used skill without locking the library during inference."""
    outcome = AutoCompactionOutcome("none")
    if (model := config.models.get(model_name)) is None:
        outcome.status, outcome.error = "error", f"Unknown model alias {model_name!r}."
        return outcome
    try:
        budget = compact.evidence_budget(model.context_window)
        requested_at = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        prepared = await run_blocking_until_complete(
            partial(
                _prepare_auto_compaction,
                config,
                agent_name,
                skills_root,
                budget,
                requested_at,
                excluded_directories,
                retry_order,
            ),
        )
        if prepared is None:
            return outcome
        _require_current_compaction(can_apply)
        outcome.name, outcome.directory, outcome.before = prepared.markdown.name, prepared.directory, prepared.before
        on_usage = partial(
            record_helper_usage,
            owner=HelperUsageOwner(
                storage_factory=partial(
                    create_session_storage,
                    agent_name,
                    config,
                    runtime_paths,
                    execution_identity=identity,
                ),
                session_id=session_id,
            ),
            kind="skill_learning",
            requester_id=identity.requester_id if identity is not None else None,
        )
        plan, files, outcome.after = await compact.plan_compaction(
            config,
            runtime_paths,
            model_name,
            prepared.prompt,
            prepared.markdown.name,
            prepared.tree,
            prepared.opaque,
            prepared.opaque_bytes,
            identity=identity,
            timeout_seconds=timeout_seconds,
            may_dispatch=can_apply,
            on_usage=on_usage,
            logging_config_provider=logging_config_provider,
        )
        outcome.summary = redact_sensitive_text(plan.summary, max_length=500)

        async def apply() -> None:
            outcome.backup_path = await run_blocking_until_complete(
                partial(_apply_auto_replacement, skills_root, prepared, files, now=now),
            )
            outcome.status = "applied"
            if on_applied is not None:
                on_applied(outcome)

        async with library_turn(skills_root):
            _require_current_compaction(can_apply)
            await run_coroutine_until_complete(apply())
    except compact.CompactionCancelledError:
        outcome.status = "cancelled"
    except (AIPolicyError, ProviderError, OSError, ValueError, SQLiteError) as exc:
        # TimeoutError is an OSError; SkillEditError is a ValueError.
        outcome.status = "changed" if isinstance(exc, compact.SkillChangedError) else "error"
        # Publication wraps the original OSError in a message pointing to the recovery backup.
        storage_error = exc.__cause__ if isinstance(exc, SkillEditError) else exc
        if (
            isinstance(exc, AIPolicyError | AuthenticationFailed | ProviderUnavailable | RateLimited | SQLiteError)
            or (isinstance(exc, ProviderError) and exc.code in {QUOTA_EXHAUSTED, TLS_CERTIFICATE_ERROR})
            or (isinstance(storage_error, OSError) and storage_error.errno in {errno.ENOSPC, errno.EDQUOT, errno.EROFS})
        ):
            # Trying a different skill won't resolve a workspace, storage, or provider failure.
            outcome.directory = None
        elif outcome.directory is not None and outcome.after is None:
            # A completed plan sets `after` before publication starts.
            outcome.retry_model = model_name
        outcome.error = redact_sensitive_text(str(exc) or type(exc).__name__, max_length=500)
    return outcome

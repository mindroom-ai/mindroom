"""Shared constants and runtime path helpers for the mindroom package."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from collections import ChainMap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeGuard, cast, overload

from dotenv.main import DotEnv
from dotenv.variables import parse_variables

from mindroom import runtime_env_policy
from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY
from mindroom.path_confinement import LinuxMount, linux_mounts
from mindroom.providers.names import provider_route
from mindroom.runtime_env_policy import CONTROL_STATE_PATH_ENV

__all__ = [
    "ABSENT_MENTIONED_ENTITIES_ENRICHMENT_KEY",
    "ACTING_REQUESTER_KEY",
    "AGENT_AUTHORED_KEY",
    "AGENT_NAME_PATTERN",
    "AGENT_STATE_MIGRATION_RECEIPT",
    "AGENT_STATE_MIGRATION_STAGING",
    "AI_RUN_METADATA_KEY",
    "AI_RUN_METADATA_VERSION",
    "ATTACHMENT_IDS_KEY",
    "AUTOMATION_ORIGIN_KEY",
    "AUTOMATION_ORIGIN_RUN_METADATA_KEY",
    "CALL_CONTENT_KEY",
    "CALL_TRANSCRIPT_CONTENT_KEY",
    "CLASSIC_SYNC_TIMELINE_LIMIT",
    "CLAUDE_CODE_PARKED_TTL_SECONDS",
    "COMPACTIONS_CONTENT_KEY",
    "COMPACTION_NOTICE_CONTENT_KEY",
    "CONFIG_CONFIRMATION_REACTION_KEY",
    "CONTINUED_RUNS_METADATA_KEY",
    "CONVERSATION_CONTENT_KEY",
    "COPIED_MENTIONS_KEY",
    "DEFAULT_COMPACTION_TIMEOUT_SECONDS",
    "DEFAULT_KNOWLEDGE_REFRESH_SUBPROCESS_TIMEOUT_SECONDS",
    "DEFAULT_MATRIX_HOMESERVER",
    "DEFAULT_MAX_CONCURRENT_KNOWLEDGE_FILE_INDEXES",
    "DEFAULT_MAX_TOOL_ARGS_PREVIEW_CHARS",
    "DEFAULT_MAX_TOOL_ARG_VALUE_PREVIEW_CHARS",
    "DEFAULT_MAX_TOOL_RESULT_DISPLAY_CHARS",
    "DEFAULT_MINDROOM_URL",
    "DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES",
    "DEFAULT_TOOL_OUTPUT_MAX_BYTES",
    "DEFAULT_TOOL_TRACE_PREVIEW_LIMITS",
    "DEFAULT_WORKER_GRANTABLE_CREDENTIALS",
    "DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX",
    "DIRECT_CHILD_RUNS_KEY",
    "DURABLE_DELIVERY_ID_KEY",
    "EDIT_REPLACEMENT_ONLY_CONTENT_KEYS",
    "EXACT_MENTIONS_KEY",
    "EXECUTION_ENV_TOOL_NAMES",
    "FORK_CONTENT_KEY",
    "GOAL_START_INVOCATION_METADATA_KEY",
    "HOOK_MESSAGE_RECEIVED_DEPTH_KEY",
    "HOOK_SOURCE_KEY",
    "HOOK_SOURCE_RUN_METADATA_KEY",
    "INLINE_MEDIA_CONTENT_KEY",
    "JOB_ACKNOWLEDGED_BY_KEY",
    "KNOWLEDGE_FILE_INDEX_CONCURRENCY_ENV",
    "KNOWLEDGE_REFRESH_SUBPROCESS_TIMEOUT_ENV",
    "LEGACY_COST_ID",
    "MATRIX_EVENT_ID_METADATA_KEY",
    "MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY",
    "MATRIX_RESPONSE_EVENT_ID_METADATA_KEY",
    "MATRIX_SEEN_EVENT_IDS_METADATA_KEY",
    "MATRIX_SOURCE_EVENT_IDS_METADATA_KEY",
    "MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY",
    "MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY",
    "MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY",
    "MAX_ALLOWED_CONCURRENT_KNOWLEDGE_FILE_INDEXES",
    "MAX_DELEGATION_DEPTH",
    "MAX_TOOL_TRACE_PREVIEW_CHARS",
    "MID_TURN_MODE_KEY",
    "MINDROOM_HISTORY_METADATA_KEY",
    "NONTERMINAL_STREAM_STATUSES",
    "NON_TURN_META_NOTICE_CONTENT_KEYS",
    "ORIGINAL_SENDER_KEY",
    "OWNER_MATRIX_USER_ID_ENV",
    "OWNER_MATRIX_USER_ID_PLACEHOLDER",
    "OWNER_RUN_METADATA_KEY",
    "PER_FIRE_THREAD_ROOT_EVENT_ID_KEY",
    "PER_FIRE_THREAD_ROOT_KEY",
    "PRIMARY_STORAGE_DIRS",
    "PRIOR_USAGE_BY_RUN_METADATA_KEY",
    "PRIOR_USAGE_RUN_METADATA_KEY",
    "PROMPT_CACHE_IDLE_SECONDS",
    "PROVIDER_ENV_KEYS",
    "REASONING_CONTENT_KEY",
    "RECEIVED_DELEGATIONS_KEY",
    "REDACTION_LOOKAHEAD_CHARS",
    "REDACTION_MAX_TEXT_INPUT_CHARS",
    "RESERVED_ENTITY_NAMES",
    "RESOLVED_IN_TURN_KEY",
    "RETAINED_MEDIA_MAX_BYTES",
    "ROOM_THREAD_MODE_EVENT_TYPE",
    "ROUTER_AGENT_NAME",
    "ROUTER_DISPLAY_NAME",
    "ROUTE_DISPOSITION_KEY",
    "ROUTE_EVENT_TYPE",
    "ROUTE_HAS_MEDIA_KEY",
    "ROUTE_PROMPT_FILE_KEY",
    "ROUTE_PROMPT_STRUCTURED_KEY",
    "ROUTE_REVISION_KEY",
    "ROUTE_TEAM_OWNER_KEY",
    "ROUTE_TOO_LARGE_KEY",
    "ROUTE_TOO_LARGE_NOTICE",
    "ROUTE_VOICE_TRANSCRIPTS_KEY",
    "ROUTE_VOICE_TRANSCRIPTS_LIMIT",
    "SCHEDULED_HISTORY_LIMIT_KEY",
    "SCHEDULED_MODEL_KEY",
    "SCHEDULED_TASK_EVENT_TYPE",
    "SILENT_SCHEDULE_CLEARTEXT_KEY",
    "SILENT_SCHEDULE_EVENT_TYPE",
    "SILENT_SCHEDULE_NO_REPLY_TOKEN",
    "SILENT_SCHEDULE_RUN_CONTENT_KEY",
    "SILENT_SCHEDULE_RUN_EVENT_TYPE",
    "SKILL_REVIEW_NOTICE_CONTENT_KEY",
    "SKIP_MENTIONS_KEY",
    "SOURCE_KIND_KEY",
    "STARTUP_MANIFEST_EAGER_SETUP_PLUGINS",
    "STARTUP_MANIFEST_SANDBOX_MOUNT",
    "STREAM_STATUS_APPROVAL_PENDING",
    "STREAM_STATUS_CANCELLED",
    "STREAM_STATUS_COMPLETED",
    "STREAM_STATUS_ERROR",
    "STREAM_STATUS_INTERRUPTED",
    "STREAM_STATUS_KEY",
    "STREAM_STATUS_PENDING",
    "STREAM_STATUS_STREAMING",
    "STREAM_VISIBLE_BODY_KEY",
    "STREAM_WARMUP_SUFFIX_KEY",
    "SUBAGENT_COST_RUN_METADATA_KEY",
    "SUBAGENT_RECEIPTS_RUN_METADATA_KEY",
    "SUBMISSION_CONTENT_KEY",
    "SUPPRESS_PUSH_KEY",
    "TEAM_MEMBERS_CONTENT_KEY",
    "THREAD_SUMMARY_CONTENT_KEY",
    "TODO_POKE_CONTENT_KEY",
    "TOOL_TRACE_CONTENT_KEY",
    "TRIGGER_HEALTH_KEY",
    "TRIGGER_HEALTH_SOURCE_KIND",
    "TURN_INTENT_RUN_METADATA_KEY",
    "TURN_RESTRICTIONS_KEY",
    "UI_ACTION_CONTENT_KEY",
    "UNFINISHED_REPLY_STATUSES",
    "UNREADABLE_EDIT_NOTICE",
    "UNREADABLE_SIDECAR_NOTICE",
    "VISIBLE_ROUTER_VOICE_ECHO_KEY",
    "VOICE_PREFIX",
    "VOICE_RAW_AUDIO_FALLBACK_KEY",
    "VOICE_SOURCE_EVENT_ID_KEY",
    "VOICE_STT_POLICY_BLOCKED_MESSAGE",
    "VOICE_TRANSCRIPT_KEY",
    "WAKE_MENTIONED_KEY",
    "WORKER_RUNTIME_PATH_ENV_NAMES",
    "WORKFLOW_PEER_ACK_SEQS",
    "WORKFLOW_PEER_CONTINUED",
    "WORKFLOW_PEER_CONTINUED_ANSWER",
    "WORKFLOW_RECEIPT_PREFIX",
    "WORKFLOW_SCOPE_RECEIPT_PREFIX",
    "WORKSPACE_ENV_OVERLAY_TRANSIENT_NAMES",
    "WORKSPACE_HOME_CONTRACT_ENV_NAMES",
    "EnvValueSource",
    "RuntimeEnvFileError",
    "RuntimePaths",
    "ToolTracePreviewLimits",
    "agent_session_namespace",
    "agent_session_namespace_for_roots",
    "build_execution_tool_env",
    "config_relative_path",
    "config_search_locations",
    "configured_kubernetes_worker_storage_subpath_prefix",
    "deserialize_runtime_paths",
    "deserialize_startup_manifest",
    "encryption_keys_dir",
    "ensure_writable_config_path",
    "env_key_for_provider",
    "exported_process_env",
    "find_config_path",
    "is_hosted_matrix_homeserver",
    "is_silent_schedule_no_report_response",
    "is_workspace_env_overlay_name_allowed",
    "isolated_runtime_paths",
    "kubernetes_worker_storage_subpath_prefix",
    "llm_request_log_dir",
    "matrix_state_file",
    "normalize_worker_dir_part",
    "primary_records_dir",
    "read_secret_file",
    "resolve_avatar_path",
    "resolve_config_relative_path",
    "resolve_config_relative_path_preserving_leaf",
    "resolve_primary_runtime_paths",
    "resolve_runtime_paths",
    "resolve_session_state_root",
    "runtime_env_path",
    "runtime_env_values",
    "runtime_matrix_homeserver",
    "runtime_matrix_server_name",
    "runtime_matrix_ssl_verify",
    "runtime_mindroom_namespace",
    "runtime_paths_with_config_path",
    "runtime_paths_with_storage_root",
    "safe_replace",
    "sandbox_startup_manifest_path",
    "secret_from_env_or_file",
    "secret_path_env_names",
    "serialize_public_runtime_paths",
    "serialize_runtime_paths",
    "shell_execution_runtime_env_values",
    "shell_extra_env_values",
    "startup_manifest_sha256",
    "subagent_sessions_dir",
    "subprocess_path_with_prepends",
    "tracking_dir",
    "trusted_tool_runtime_env_values",
    "without_no_report_lines",
    "workspace_avatar_path",
    "workspace_home_identity_env",
    "write_startup_manifest",
]

# Agent names
ROUTER_AGENT_NAME = "router"
ROUTER_DISPLAY_NAME = "MindRoom"
AGENT_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]+$")
# "_shared" is the requester-store directory part for `user` scope in CredentialsManager.for_primary_runtime_scope.
RESERVED_ENTITY_NAMES = frozenset({ROUTER_AGENT_NAME, "user", "_shared"})
VISIBLE_ROUTER_VOICE_ECHO_KEY = "com.mindroom.visible_router_voice_echo"
# Event ID of the voice message a transcript echo transcribes, so clients can fold the echo into it.
VOICE_SOURCE_EVENT_ID_KEY = "com.mindroom.voice_source_event_id"
CONFIG_CONFIRMATION_REACTION_KEY = "com.mindroom.config_confirmation_reaction"
DEFAULT_MINDROOM_URL = "http://127.0.0.1:8765"
DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX = "workers"
AGENT_STATE_MIGRATION_RECEIPT = Path("tracking/agent_state_migrated.json")
AGENT_STATE_MIGRATION_STAGING = Path("agent_state/.migration-v2")
_KUBERNETES_SCRATCH_PREFIX_ENV = runtime_env_policy.KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY[
    "storage_subpath_prefix"
]
_WORKER_MOUNT_NAMES = ("agents", "private_instances", "shared_directories", "sandbox-runner")
PRIMARY_STORAGE_DIRS = (
    "agent_state",
    "private_instances",
    "teams",
    "system",
    "team_memory",
    "encryption_keys",
    "sync_continuity",
    "knowledge_db",
    "knowledge_git",
    "knowledge_graph",
    "subagent_sessions",
    "credentials",
    "private_oauth",
    "oauth_state",
    "temporary_secrets",
    "plugins",
    "primary_runtime_scoped_credentials",
    "accounts",
    "workers",
    "control_state",
    "egress_broker",
    "mcp_gateway",
    "attachments",
    "incoming_media",
    "budgets",
    "todo",
    "call_transcripts",
    "report_publishing",
    "thread_exports",
    "desktop_bridge",
    "tool_jobs",
)
_RESERVED_KUBERNETES_SCRATCH_ROOTS = frozenset(
    {*PRIMARY_STORAGE_DIRS, *_WORKER_MOUNT_NAMES, "browser-profiles", "logs", "sessions", "tracking"}
    - {DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX},
)
DEFAULT_MATRIX_HOMESERVER = "https://mindroom.chat"
# Raise the per-room Classic Sync timeline limit above the homeserver default
# (~10) so a room has to flood much harder before the server truncates its
# timeline and forces a limited-sync gap backfill.
CLASSIC_SYNC_TIMELINE_LIMIT = 5000
MAX_DELEGATION_DEPTH = 3
DEFAULT_COMPACTION_TIMEOUT_SECONDS = 600.0
# Idle time after which a thread's provider prompt cache counts as cold; most provider prompt caches expire
# within an hour idle.
PROMPT_CACHE_IDLE_SECONDS = 3600
# Longest a Claude Code process can remain parked between requests.
CLAUDE_CODE_PARKED_TTL_SECONDS = 30 * 60.0
DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES = 50 * 1024
DEFAULT_TOOL_OUTPUT_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_TOOL_ARG_VALUE_PREVIEW_CHARS = 2000
DEFAULT_MAX_TOOL_ARGS_PREVIEW_CHARS = 2500
DEFAULT_MAX_TOOL_RESULT_DISPLAY_CHARS = 2000
REDACTION_MAX_TEXT_INPUT_CHARS = 64 * 1024
REDACTION_LOOKAHEAD_CHARS = 512
MAX_TOOL_TRACE_PREVIEW_CHARS = REDACTION_MAX_TEXT_INPUT_CHARS - REDACTION_LOOKAHEAD_CHARS


@dataclass(frozen=True, slots=True)
class ToolTracePreviewLimits:
    """Character budgets for the previews of one tool call."""

    max_arg_value_chars: int = DEFAULT_MAX_TOOL_ARG_VALUE_PREVIEW_CHARS
    max_args_chars: int = DEFAULT_MAX_TOOL_ARGS_PREVIEW_CHARS
    max_result_chars: int = DEFAULT_MAX_TOOL_RESULT_DISPLAY_CHARS


DEFAULT_TOOL_TRACE_PREVIEW_LIMITS = ToolTracePreviewLimits()


# Largest attachment MindRoom retains, received from Matrix or registered by a tool;
# also the default inline primary-to-worker save cap, so every retained attachment can reach a worker.
RETAINED_MEDIA_MAX_BYTES = 64 * 1024 * 1024
KNOWLEDGE_FILE_INDEX_CONCURRENCY_ENV = "MINDROOM_KNOWLEDGE_FILE_INDEX_CONCURRENCY"
DEFAULT_MAX_CONCURRENT_KNOWLEDGE_FILE_INDEXES = 4
MAX_ALLOWED_CONCURRENT_KNOWLEDGE_FILE_INDEXES = 128
KNOWLEDGE_REFRESH_SUBPROCESS_TIMEOUT_ENV = "MINDROOM_KNOWLEDGE_REFRESH_SUBPROCESS_TIMEOUT_SECONDS"
# Generous enough for a cold full index of a large corpus, short enough that a
# wedged child cannot outlive the day.
DEFAULT_KNOWLEDGE_REFRESH_SUBPROCESS_TIMEOUT_SECONDS = 3600.0

# Search order for existing files: env var > ./config.yaml > ~/.mindroom/config.yaml
_CONFIG_SEARCH_PATHS = [Path("config.yaml"), Path.home() / ".mindroom" / "config.yaml"]
_SANDBOX_STARTUP_MANIFEST_RELATIVE_PATH = Path(".runtime") / "startup_manifest.json"
STARTUP_MANIFEST_EAGER_SETUP_PLUGINS = "eager_setup_plugins"
STARTUP_MANIFEST_SANDBOX_MOUNT = "sandbox_mount"
_CONFIG_PATH_PLACEHOLDER_PATTERN = re.compile(r"\$(?:\{(?P<braced>[A-Z0-9_]+)\}|(?P<bare>[A-Z0-9_]+))")

# Bash bookkeeping vars that change every time printenv runs and are never
# meaningful overlay output from `.mindroom/worker-env.sh`.
WORKSPACE_ENV_OVERLAY_TRANSIENT_NAMES = frozenset({"PWD", "OLDPWD", "SHLVL", "_", "PIPESTATUS"})
_WORKSPACE_HOME_IDENTITY_ENV_NAMES = frozenset(
    {
        "HOME",
        "MINDROOM_AGENT_WORKSPACE",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
    },
)
WORKER_RUNTIME_PATH_ENV_NAMES = frozenset(
    {
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "UV_CACHE_DIR",
        "PYTHONPYCACHEPREFIX",
        "TMPDIR",
        "VIRTUAL_ENV",
    },
)
WORKSPACE_HOME_CONTRACT_ENV_NAMES = _WORKSPACE_HOME_IDENTITY_ENV_NAMES | WORKER_RUNTIME_PATH_ENV_NAMES


def normalize_worker_dir_part(value: str) -> str:
    """Normalize a worker key or agent name for the directory naming scheme."""
    normalized = re.sub(r"[^a-zA-Z0-9._@+-]+", "_", value.strip()).strip("_")
    return normalized or "worker"


def workspace_home_identity_env(workspace: Path | str) -> dict[str, str]:
    """Build the workspace HOME identity env fragment."""
    workspace_text = str(workspace)
    workspace_path = Path(workspace_text)
    return {
        "HOME": workspace_text,
        "MINDROOM_AGENT_WORKSPACE": workspace_text,
        "XDG_CONFIG_HOME": str(workspace_path / ".config"),
        "XDG_DATA_HOME": str(workspace_path / ".local" / "share"),
        "XDG_STATE_HOME": str(workspace_path / ".local" / "state"),
    }


def subprocess_path_with_prepends(
    current_path: str | None,
    *,
    prepend_entries: tuple[str, ...] = (),
) -> str | None:
    """Return a PATH value with prepended entries first and duplicate entries removed."""
    if current_path is None and not prepend_entries:
        return current_path

    path_entries = [entry for entry in prepend_entries if entry]
    if current_path:
        path_entries.extend(entry for entry in current_path.split(os.pathsep) if entry)

    if not path_entries:
        return current_path

    deduped_entries: list[str] = []
    seen_entries: set[str] = set()
    for entry in path_entries:
        if entry in seen_entries:
            continue
        seen_entries.add(entry)
        deduped_entries.append(entry)
    return os.pathsep.join(deduped_entries)


def is_workspace_env_overlay_name_allowed(name: str) -> bool:
    """Return whether one env var name may be returned from `.mindroom/worker-env.sh`.

    The agent-editable overlay only protects runner control-plane names.
    Other explicitly exported values are user intent and pass through.
    """
    if not name:
        return False
    return runtime_env_policy.is_shell_passthrough_allowed_env_name(name)


EnvValueSource = Literal["process_env", "env_file"]


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved runtime context shared across the process.

    `RuntimePaths` is the source of truth for:
    - active config path and config dir
    - config-adjacent `.env`
    - shared storage root
    - the true exported process env seen during resolution
    - the sibling `.env` values seen during resolution

    Runtime env precedence is:
    1. Explicit runtime arguments passed to `resolve_runtime_paths()`
    2. Exported process env values
    3. The config-adjacent `.env`
    4. Code defaults in the caller
    """

    config_path: Path
    config_dir: Path
    env_path: Path
    storage_root: Path
    control_state_root: Path | None = None
    process_env: Mapping[str, str] = field(default_factory=dict, repr=False)
    env_file_values: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Snapshot both layers, including mapping proxies backed by a caller's mutable dict."""
        object.__setattr__(self, "process_env", MappingProxyType(dict(self.process_env)))
        object.__setattr__(self, "env_file_values", MappingProxyType(dict(self.env_file_values)))

    def __reduce__(
        self,
    ) -> tuple[type[RuntimePaths], tuple[Path, Path, Path, Path, Path | None, dict[str, str], dict[str, str]]]:
        """Pickle and copy via the constructor, restoring read-only env layers without the cached digest."""
        return type(self), (
            self.config_path,
            self.config_dir,
            self.env_path,
            self.storage_root,
            self.control_state_root,
            dict(self.process_env),
            dict(self.env_file_values),
        )

    @overload
    def env_value(self, name: str, *, default: str) -> str: ...

    @overload
    def env_value(self, name: str, *, default: None = None) -> str | None: ...

    def env_value(self, name: str, *, default: str | None = None) -> str | None:
        """Resolve one env value against this runtime context, read as ``plain_env_value`` reads it, else ``default``.

        The runtime's own config, storage, and control-state paths answer for their variables.
        """
        if name == "MINDROOM_CONFIG_PATH":
            return str(self.config_path)
        if name == "MINDROOM_STORAGE_PATH":
            return str(self.storage_root)
        if name == CONTROL_STATE_PATH_ENV:
            return str(self.control_state_root) if self.control_state_root is not None else default
        plain = self.plain_env_value((name,))
        return default if plain is None else plain[0]

    def plain_env_value_with_source(self, names: Sequence[str]) -> tuple[str, str, EnvValueSource] | None:
        """Return the first usable value of ``names``, the variable that set it, and which layer supplied it.

        Searches the process env before the `.env` file. A blank or unedited starter-template placeholder value counts
        as unset, so an exported one does not hide a `.env` value.
        """
        layers: tuple[tuple[EnvValueSource, Mapping[str, str]], ...] = (
            ("process_env", self.process_env),
            ("env_file", self.env_file_values),
        )
        for source, layer in layers:
            for name in names:
                value = layer.get(name, "")
                if not runtime_env_policy.is_unset_env_value(name, value):
                    return value, name, source
        return None

    def plain_env_value(self, names: Sequence[str]) -> tuple[str, str] | None:
        """Return the first usable value of ``names`` in the process env, then the `.env`, and the variable that set it.

        A blank or unedited starter-template placeholder value counts as unset, so an exported one does not hide a
        `.env` value.
        """
        resolved = self.plain_env_value_with_source(names)
        return None if resolved is None else (resolved[0], resolved[1])

    def first_env_value(self, names: Sequence[str]) -> tuple[str, str] | None:
        """Return the first usable value of ``names`` and the variable that supplied it.

        Tries ``plain_env_value``, then the stripped contents of the file each name's `<NAME>_FILE` names, so an
        earlier value never resolves a file path; a file's blank or placeholder contents count as unset too.
        """
        if (plain := self.plain_env_value(names)) is not None:
            return plain
        for name in names:
            path = runtime_env_path(self, f"{name}_FILE")
            try:
                value = "" if path is None else read_secret_file(path)
            except (OSError, UnicodeDecodeError):
                value = ""
            if not runtime_env_policy.is_unset_env_value(name, value):
                return value, f"{name}_FILE"
        return None

    def env_flag(self, name: str, *, default: bool = False) -> bool:
        """Resolve one boolean env value against this runtime context."""
        value = self.env_value(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @cached_property
    def env_digest(self) -> str:
        """Return a digest of every env input this snapshot resolves against, computed once per snapshot."""
        inputs = {
            "config_dir": str(self.config_dir),
            "process_env": sorted(self.process_env.items()),
            "env_file_values": sorted(self.env_file_values.items()),
        }
        return hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode("utf-8")).hexdigest()


def _storage_volume_path(path: Path, *, base_dir: Path | None = None) -> Path:
    """Canonicalize a healthy volume, but preserve broken roots for startup diagnostics."""
    try:
        path = path.expanduser()
        if base_dir is not None:
            path = base_dir / path
        return path if path.is_symlink() and not path.exists() else path.resolve()
    except (OSError, RuntimeError, ValueError):
        return path


def _agent_scope_path(storage_relative_path: Path) -> Path:
    """Recover the stable logical scope from a storage-relative physical state path."""
    if storage_relative_path.parts[:2] in {("agent_state", "agents"), ("agent_state", "private_instances")}:
        return storage_relative_path.relative_to("agent_state")
    return storage_relative_path


def _reject_worker_session_path(path: Path, storage_root: Path, worker_mounts: tuple[Path, ...]) -> None:
    if path == storage_root or any(path.is_relative_to(mount) or mount.is_relative_to(path) for mount in worker_mounts):
        msg = "MINDROOM_SESSION_STORAGE_PATH must not be the storage root or overlap a worker-mounted directory"
        raise ValueError(msg)


def _filesystem_identity(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino


def _mount_backing(path: Path, mounts: list[LinuxMount]) -> tuple[str, Path] | None:
    # max() keeps the first equal key; reverse mountinfo order so a later stacked mount wins.
    mount = max(
        (mount for mount in reversed(mounts) if path.is_relative_to(mount.mountpoint)),
        key=lambda entry: len(entry.mountpoint.parts),
        default=None,
    )
    return (mount.device, mount.root / path.relative_to(mount.mountpoint)) if mount else None


def _visible_tree_backings(root: Path, mounts: list[LinuxMount]) -> list[tuple[str, Path]]:
    points = {root, *(mount.mountpoint for mount in mounts if mount.mountpoint.is_relative_to(root))}
    return [backing for point in points if (backing := _mount_backing(point, mounts)) is not None]


def _overlaps_worker_mount_backing(
    path: Path,
    storage_root: Path,
    worker_mounts: tuple[Path, ...],
    mounts: list[LinuxMount],
) -> bool:
    session_backings = _visible_tree_backings(path.resolve(), mounts)
    primary_backing = _mount_backing(storage_root, mounts)
    if primary_backing is not None and primary_backing in session_backings:
        return True
    worker_backings = [backing for mount in worker_mounts for backing in _visible_tree_backings(mount, mounts)]
    return any(
        session_device == worker_device
        and (session_path.is_relative_to(worker_path) or worker_path.is_relative_to(session_path))
        for session_device, session_path in session_backings
        for worker_device, worker_path in worker_backings
    )


def _reject_worker_session_alias(
    path: Path,
    storage_root: Path,
    worker_mounts: tuple[Path, ...],
    mounts: list[LinuxMount],
) -> None:
    identities = {ancestor: _filesystem_identity(ancestor) for ancestor in (path, *path.parents)}
    primary = _filesystem_identity(storage_root)
    if primary is not None:
        for ancestor, identity in identities.items():
            if identity == primary:
                # Project alternate mounts of the PVC back onto its primary path, even for absent subdirectories.
                _reject_worker_session_path(storage_root / path.relative_to(ancestor), storage_root, worker_mounts)
    identity = identities[path]
    ancestors = set(identities.values()) - {None}
    inode_overlap = any(
        _filesystem_identity(mount) in ancestors
        or (identity is not None and any(_filesystem_identity(parent) == identity for parent in mount.parents))
        for mount in worker_mounts
    )
    if inode_overlap or (mounts and _overlaps_worker_mount_backing(path, storage_root, worker_mounts, mounts)):
        msg = "MINDROOM_SESSION_STORAGE_PATH must not overlap a worker mount by filesystem identity"
        raise ValueError(msg)


def kubernetes_worker_storage_subpath_prefix(value: str | None) -> str:
    """Normalize the Kubernetes scratch prefix and keep it out of reserved storage trees."""
    prefix = (value or "").strip() or DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX
    parts = prefix.split("/")
    if any(part in {"", ".", ".."} for part in parts) or "\x00" in prefix:
        msg = f"{_KUBERNETES_SCRATCH_PREFIX_ENV} must be a relative path without traversal segments."
        raise ValueError(msg)
    if parts[0] in _RESERVED_KUBERNETES_SCRATCH_ROOTS:
        msg = f"{_KUBERNETES_SCRATCH_PREFIX_ENV} overlaps the reserved storage namespace {parts[0]!r}."
        raise ValueError(msg)
    return prefix


def configured_kubernetes_worker_storage_subpath_prefix(runtime_paths: RuntimePaths) -> str:
    """Read and validate the effective Kubernetes scratch prefix."""
    return kubernetes_worker_storage_subpath_prefix(runtime_paths.env_value(_KUBERNETES_SCRATCH_PREFIX_ENV))


def resolve_session_state_root(
    state_root: Path,
    runtime_paths: RuntimePaths,
    *,
    mounts: list[LinuxMount] | None = None,
) -> Path:
    """Map primary state into optional dedicated session storage using its unchanged logical scope."""
    configured_root = runtime_paths.env_value(runtime_env_policy.SESSION_STORAGE_PATH_ENV)
    if configured_root is None:
        return state_root

    storage_root = runtime_paths.storage_root.expanduser().resolve()
    kubernetes_scratch = configured_kubernetes_worker_storage_subpath_prefix(runtime_paths)
    # Both charts mount the sidecar scratch directory and workspace trees. Docker always uses workers/;
    # Kubernetes can mount its scratch space below a different prefix on the same volume.
    worker_mounts = tuple(
        storage_root / mount
        for mount in dict.fromkeys((*_WORKER_MOUNT_NAMES, DEFAULT_WORKER_STORAGE_SUBPATH_PREFIX, kubernetes_scratch))
    )
    configured_path = runtime_paths.config_dir / Path(configured_root).expanduser()
    _reject_worker_session_path(Path(os.path.normpath(configured_path)), storage_root, worker_mounts)
    session_storage_root = _storage_volume_path(configured_path)
    canonical_mounts = tuple(mount.resolve() for mount in worker_mounts)
    _reject_worker_session_path(session_storage_root.resolve(), storage_root, canonical_mounts)
    if mounts is None:
        mounts = linux_mounts() if sys.platform == "linux" else []
    _reject_worker_session_alias(session_storage_root, storage_root, canonical_mounts, mounts)
    if state_root in {runtime_paths.storage_root, storage_root}:
        return session_storage_root
    try:
        relative_state_root = state_root.expanduser().absolute().relative_to(storage_root)
    except ValueError as exc:
        msg = "Session state root must originate inside the canonical storage root"
        raise ValueError(msg) from exc
    resolved_session_state_root = (session_storage_root / _agent_scope_path(relative_state_root)).resolve()
    if not resolved_session_state_root.is_relative_to(session_storage_root.resolve()):
        msg = "Session state root must stay within the session storage root"
        raise ValueError(msg)
    _reject_worker_session_path(resolved_session_state_root, storage_root, canonical_mounts)
    _reject_worker_session_alias(resolved_session_state_root, storage_root, canonical_mounts, mounts)
    return resolved_session_state_root


def agent_session_namespace(runtime_paths: RuntimePaths) -> Path:
    """Return the parent of the logical agent session namespaces, not the separate team/system stores."""
    root = resolve_session_state_root(runtime_paths.storage_root, runtime_paths)
    return agent_session_namespace_for_roots(runtime_paths.storage_root, root)


def agent_session_namespace_for_roots(storage_root: Path, session_root: Path) -> Path:
    """Map resolved volume roots to the parent of the agent session trees."""
    return session_root / "agent_state" if session_root == storage_root else session_root


def llm_request_log_dir(configured: str | None, storage_root: Path) -> Path:
    """Return the LLM request-log directory: the configured one as given, else ``<storage_root>/logs/llm_requests``."""
    return Path(configured) if configured else storage_root / "logs" / "llm_requests"


def _copy_process_env(process_env: dict[str, str] | None = None) -> dict[str, str]:
    if process_env is not None:
        return dict(process_env)
    return dict(os.environ)


class RuntimeEnvFileError(ValueError):
    """The `.env` beside `config.yaml` cannot be read; its message names the file and the fix."""


def _runtime_env_file_values_for_path(env_path: Path, process_env: Mapping[str, str]) -> dict[str, str]:
    """Read a runtime `.env`, expanding references against its own entries and process env snapshot."""
    if not env_path.is_file():
        return {}
    values: dict[str, str | None] = {}
    # Match dotenv_values' precedence: earlier .env lines win over exported variables during interpolation.
    expansion_env = ChainMap(values, dict[str, str | None](process_env))
    try:
        for key, value in DotEnv(env_path, encoding="utf-8-sig").parse():
            values[key] = (
                None if value is None else "".join(part.resolve(expansion_env) for part in parse_variables(value))
            )
    except UnicodeDecodeError as exc:
        msg = f"{env_path} is not UTF-8 text ({exc.reason} at byte {exc.start}); save it as UTF-8."
        raise RuntimeEnvFileError(msg) from exc
    return {key: value for key, value in values.items() if isinstance(value, str)}


def _resolve_runtime_relative_path(raw_value: str, *, base_dir: Path, home_dir: str | None = None) -> Path:
    """Resolve one runtime-owned path value relative to its config directory."""
    if home_dir and (raw_value == "~" or raw_value.startswith(("~/", f"~{os.sep}"))):
        path = Path(home_dir) / raw_value[2:].lstrip(f"/{os.sep}")
    else:
        path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _configured_config_path(process_env: Mapping[str, str]) -> Path | None:
    configured_path = process_env.get("MINDROOM_CONFIG_PATH", "").strip()
    if not configured_path:
        return None
    return Path(configured_path).expanduser()


def config_search_locations(process_env: Mapping[str, str]) -> list[Path]:
    """Return the resolved config locations in search order, without duplicates.

    A set `MINDROOM_CONFIG_PATH` comes first.
    This list owns the search order; `find_config_path` picks from it.
    """
    seen: set[Path] = set()
    locations: list[Path] = []
    if configured_path := _configured_config_path(process_env):
        resolved = configured_path.resolve()
        seen.add(resolved)
        locations.append(resolved)
    for p in _CONFIG_SEARCH_PATHS:
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            locations.append(resolved)
    return locations


def _storage_root_from_env_values(env_file_values: dict[str, str], *, config_dir: Path) -> Path | None:
    value = env_file_values.get("MINDROOM_STORAGE_PATH")
    if value is None or not value.strip():
        return None
    return _storage_volume_path(Path(value), base_dir=config_dir)


def _control_state_root_from_env_values(env_values: Mapping[str, str], *, config_dir: Path) -> Path | None:
    value = env_values.get(CONTROL_STATE_PATH_ENV)
    if value is None or not value.strip():
        return None
    return _resolve_runtime_relative_path(value, base_dir=config_dir)


def _default_control_state_root(storage_root: Path) -> Path:
    path = storage_root / "control_state"
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return path  # The startup gate diagnoses the malformed storage root before using this path.


def resolve_runtime_paths(
    *,
    config_path: Path | None = None,
    config_dir: Path | None = None,
    storage_path: Path | None = None,
    process_env: dict[str, str] | None = None,
    env_file_source: Path | None = None,
) -> RuntimePaths:
    """Resolve the runtime config/env/storage paths for one execution context.

    An explicit ``config_dir`` anchors relative paths and ``.env`` independently of the resolved config file.
    ``env_file_source`` reads a staged .env as if installed beside the target config.
    This is a pure resolver. It does not mutate `os.environ` or any module globals.
    """
    resolved_config_arg = Path(config_path).expanduser().resolve() if config_path is not None else None
    resolved_process_env = _copy_process_env(process_env)
    resolved_config_path = resolved_config_arg or find_config_path(process_env=resolved_process_env)
    config_dir = config_dir.expanduser().resolve() if config_dir is not None else resolved_config_path.parent
    env_path = config_dir / ".env"
    env_file_values = _runtime_env_file_values_for_path(env_file_source or env_path, resolved_process_env)

    configured_storage_root = resolved_process_env.get("MINDROOM_STORAGE_PATH", "").strip()
    configured_storage_path = _storage_volume_path(Path(configured_storage_root)) if configured_storage_root else None

    if storage_path is not None:
        resolved_storage_root = _storage_volume_path(Path(storage_path))
    elif configured_storage_path is not None:
        resolved_storage_root = configured_storage_path
    elif env_storage_root := _storage_root_from_env_values(env_file_values, config_dir=config_dir):
        resolved_storage_root = env_storage_root
    else:
        resolved_storage_root = _storage_volume_path(config_dir / "mindroom_data")
    resolved_control_state_root = _control_state_root_from_env_values(
        resolved_process_env,
        config_dir=config_dir,
    )
    if resolved_control_state_root is None:
        resolved_control_state_root = _control_state_root_from_env_values(
            env_file_values,
            config_dir=config_dir,
        )
    if resolved_control_state_root is None:
        resolved_control_state_root = _default_control_state_root(resolved_storage_root)

    return RuntimePaths(
        config_path=resolved_config_path,
        config_dir=config_dir,
        env_path=env_path,
        storage_root=resolved_storage_root,
        control_state_root=resolved_control_state_root,
        process_env=resolved_process_env,
        env_file_values=env_file_values,
    )


def _with_primary_runtime_env(paths: RuntimePaths) -> RuntimePaths:
    """Return one runtime context whose process env snapshot carries its path contract."""
    normalized_process_env = dict(paths.process_env)
    normalized_process_env["MINDROOM_CONFIG_PATH"] = str(paths.config_path)
    normalized_process_env["MINDROOM_STORAGE_PATH"] = str(paths.storage_root)
    if normalized_process_env == dict(paths.process_env):
        return paths
    return RuntimePaths(
        config_path=paths.config_path,
        config_dir=paths.config_dir,
        env_path=paths.env_path,
        storage_root=paths.storage_root,
        control_state_root=paths.control_state_root,
        process_env=normalized_process_env,
        env_file_values=paths.env_file_values,
    )


def resolve_primary_runtime_paths(
    *,
    config_path: Path | None = None,
    storage_path: Path | None = None,
    process_env: dict[str, str] | None = None,
) -> RuntimePaths:
    """Resolve the primary runtime context for one top-level execution boundary."""
    return _with_primary_runtime_env(
        resolve_runtime_paths(
            config_path=config_path,
            storage_path=storage_path,
            process_env=process_env,
        ),
    )


def serialize_runtime_paths(runtime_paths: RuntimePaths) -> dict[str, object]:
    """Return a JSON-compatible payload for explicit cross-process runtime handoff."""
    return {
        "config_path": str(runtime_paths.config_path),
        "storage_root": str(runtime_paths.storage_root),
        "process_env": dict(runtime_paths.process_env),
        "env_file_values": dict(runtime_paths.env_file_values),
    }


def serialize_public_runtime_paths(runtime_paths: RuntimePaths) -> dict[str, object]:
    """Return a JSON payload for pod-visible worker startup without secrets."""
    process_env = runtime_env_policy.public_worker_startup_env(runtime_paths.process_env)
    env_file_values = runtime_env_policy.public_worker_startup_env(runtime_paths.env_file_values)
    return {
        "config_path": str(runtime_paths.config_path),
        "storage_root": str(runtime_paths.storage_root),
        "process_env": process_env,
        "env_file_values": env_file_values,
    }


def _serialize_startup_manifest(
    runtime_paths: RuntimePaths,
    *,
    tool_validation_snapshot: Mapping[str, object] | None = None,
    public_runtime: bool = False,
    eager_setup_plugins: Sequence[str] | None = None,
    sandbox_mount: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return one JSON-compatible startup manifest for sandbox runners.

    ``eager_setup_plugins`` asks the runner to prepare itself when its container starts, and lists the enabled plugin
    paths it may then import once for all its calls; None leaves the runner preparing itself on its first request.
    ``sandbox_mount`` pins a sandboxed worker's mounted workspace path and inode; omitted when None so non-sandboxed
    manifests and hashes remain byte-identical.
    """
    return {
        "runtime_paths": serialize_public_runtime_paths(runtime_paths)
        if public_runtime
        else serialize_runtime_paths(runtime_paths),
        "tool_validation_snapshot": dict(tool_validation_snapshot or {}),
        **({} if eager_setup_plugins is None else {STARTUP_MANIFEST_EAGER_SETUP_PLUGINS: list(eager_setup_plugins)}),
        **({} if sandbox_mount is None else {STARTUP_MANIFEST_SANDBOX_MOUNT: dict(sandbox_mount)}),
    }


def _startup_manifest_json(
    runtime_paths: RuntimePaths,
    *,
    tool_validation_snapshot: Mapping[str, object] | None = None,
    public_runtime: bool = False,
    eager_setup_plugins: Sequence[str] | None = None,
    sandbox_mount: Mapping[str, object] | None = None,
) -> str:
    """Return one deterministic JSON string for sandbox-runner startup state."""
    return json.dumps(
        _serialize_startup_manifest(
            runtime_paths,
            tool_validation_snapshot=tool_validation_snapshot,
            public_runtime=public_runtime,
            eager_setup_plugins=eager_setup_plugins,
            sandbox_mount=sandbox_mount,
        ),
        separators=(",", ":"),
        sort_keys=True,
    )


def startup_manifest_sha256(
    runtime_paths: RuntimePaths,
    *,
    tool_validation_snapshot: Mapping[str, object] | None = None,
    public_runtime: bool = False,
    eager_setup_plugins: Sequence[str] | None = None,
    sandbox_mount: Mapping[str, object] | None = None,
) -> str:
    """Return one stable content hash for sandbox-runner startup state."""
    payload = _startup_manifest_json(
        runtime_paths,
        tool_validation_snapshot=tool_validation_snapshot,
        public_runtime=public_runtime,
        eager_setup_plugins=eager_setup_plugins,
        sandbox_mount=sandbox_mount,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sandbox_startup_manifest_path(storage_root: Path) -> Path:
    """Return the canonical startup manifest path under one runtime root."""
    return storage_root / _SANDBOX_STARTUP_MANIFEST_RELATIVE_PATH


def write_startup_manifest(
    storage_root: Path,
    runtime_paths: RuntimePaths,
    *,
    tool_validation_snapshot: Mapping[str, object] | None = None,
    public_runtime: bool = False,
    eager_setup_plugins: Sequence[str] | None = None,
    sandbox_mount: Mapping[str, object] | None = None,
) -> Path:
    """Write one sandbox-runner startup manifest and return its path."""
    manifest_path = sandbox_startup_manifest_path(storage_root)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _write_manifest_without_following_symlinks(
        manifest_path,
        _startup_manifest_json(
            runtime_paths,
            tool_validation_snapshot=tool_validation_snapshot,
            public_runtime=public_runtime,
            eager_setup_plugins=eager_setup_plugins,
            sandbox_mount=sandbox_mount,
        ),
    )
    return manifest_path


def _write_manifest_without_following_symlinks(manifest_path: Path, payload: str) -> None:
    """Atomically replace the manifest without following symlinks planted in the worker's own root.

    The manifest directory sits inside the runtime root a dedicated worker mounts
    read-write, so a symlink left there would otherwise redirect this write onto
    any file the primary can reach. Publishing through a rename replaces a planted
    file symlink instead of following it, and a worker never observes a partial manifest.
    """
    try:
        directory_fd = os.open(manifest_path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        msg = f"Sandbox startup manifest directory must be a real directory: {manifest_path.parent}"
        raise OSError(msg) from exc
    try:
        atomic_write_bytes_at(directory_fd, manifest_path.name, payload.encode("utf-8"), file_mode=0o644)
    finally:
        os.close(directory_fd)


def _is_json_object(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def deserialize_runtime_paths(payload: object) -> RuntimePaths:
    """Build one RuntimePaths object from an explicit serialized payload."""
    if not _is_json_object(payload):
        msg = "Serialized runtime payload must be a JSON object"
        raise TypeError(msg)
    raw_config_path = payload.get("config_path")
    raw_storage_root = payload.get("storage_root")
    raw_process_env = payload.get("process_env")
    raw_env_file_values = payload.get("env_file_values")
    if not isinstance(raw_config_path, str) or not raw_config_path.strip():
        msg = "Serialized runtime payload is missing config_path"
        raise TypeError(msg)
    if not isinstance(raw_storage_root, str) or not raw_storage_root.strip():
        msg = "Serialized runtime payload is missing storage_root"
        raise TypeError(msg)
    if not isinstance(raw_process_env, Mapping):
        msg = "Serialized runtime payload is missing process_env"
        raise TypeError(msg)
    if not isinstance(raw_env_file_values, Mapping):
        msg = "Serialized runtime payload is missing env_file_values"
        raise TypeError(msg)

    process_env = {
        key: value for key, value in raw_process_env.items() if isinstance(key, str) and isinstance(value, str)
    }
    env_file_values = {
        key: value for key, value in raw_env_file_values.items() if isinstance(key, str) and isinstance(value, str)
    }
    config_path = Path(raw_config_path).expanduser().resolve()
    storage_root = Path(raw_storage_root).expanduser().resolve()
    return RuntimePaths(
        config_path=config_path,
        config_dir=config_path.parent,
        env_path=config_path.parent / ".env",
        storage_root=storage_root,
        process_env=process_env,
        env_file_values=env_file_values,
    )


def deserialize_startup_manifest(payload: object) -> tuple[RuntimePaths, object]:
    """Build one startup manifest from explicit serialized payload."""
    if not _is_json_object(payload):
        msg = "Serialized startup manifest must be a JSON object"
        raise TypeError(msg)
    raw_runtime_paths = payload.get("runtime_paths")
    if raw_runtime_paths is None:
        msg = "Serialized startup manifest is missing runtime_paths"
        raise TypeError(msg)
    return deserialize_runtime_paths(raw_runtime_paths), payload.get("tool_validation_snapshot", {})


def _expand_runtime_path_vars(value: str, paths: RuntimePaths) -> str:
    """Expand the allowed config-path placeholders for one runtime context."""

    def _replace(match: re.Match[str]) -> str:
        name = match.group("braced") or match.group("bare") or ""
        if name == "MINDROOM_CONFIG_PATH":
            return str(paths.config_path)
        if name == "MINDROOM_STORAGE_PATH":
            return str(paths.storage_root)
        msg = (
            "Config-relative paths only support ${MINDROOM_CONFIG_PATH} and "
            f"${{MINDROOM_STORAGE_PATH}} placeholders (got: {name})"
        )
        raise ValueError(msg)

    return _CONFIG_PATH_PLACEHOLDER_PATTERN.sub(_replace, value)


def exported_process_env() -> dict[str, str]:
    """Return the current exported env snapshot."""
    return _copy_process_env()


def _merged_env_layers(process_env: Mapping[str, str], env_file_values: Mapping[str, str]) -> dict[str, str]:
    """Merge the process env over the `.env` as ``RuntimePaths.env_value`` reads them.

    A usable exported value wins. A blank one lands only when neither layer has a usable value, for the readers that
    give an empty value its own meaning, and a starter-template placeholder never lands.
    """
    merged_env: dict[str, str] = {}
    for layer in (env_file_values, process_env):
        for name, value in layer.items():
            if not runtime_env_policy.is_unset_env_value(name, value) or (name not in merged_env and not value.strip()):
                merged_env[name] = value
    return merged_env


def runtime_env_values(runtime_paths: RuntimePaths) -> Mapping[str, str]:
    """Return the effective runtime env mapping for one explicit runtime context."""
    merged_env = _merged_env_layers(runtime_paths.process_env, runtime_paths.env_file_values)
    merged_env["MINDROOM_CONFIG_PATH"] = str(runtime_paths.config_path)
    merged_env["MINDROOM_STORAGE_PATH"] = str(runtime_paths.storage_root)
    return cast("Mapping[str, str]", MappingProxyType(merged_env))


def runtime_paths_with_config_path(runtime_paths: RuntimePaths, config_path: Path) -> RuntimePaths:
    """Return a primary-runtime context rebased to one explicit config path."""
    resolved_config_path = Path(config_path).expanduser().resolve()
    if resolved_config_path == runtime_paths.config_path:
        return _with_primary_runtime_env(runtime_paths)
    return resolve_primary_runtime_paths(
        config_path=resolved_config_path,
        storage_path=runtime_paths.storage_root,
        process_env=dict(runtime_paths.process_env),
    )


def runtime_paths_with_storage_root(runtime_paths: RuntimePaths, storage_root: Path) -> RuntimePaths:
    """Return a runtime context rebased to one explicit storage root."""
    resolved_storage_root = Path(storage_root).expanduser().resolve()
    normalized_process_env = dict(runtime_paths.process_env)
    normalized_process_env["MINDROOM_CONFIG_PATH"] = str(runtime_paths.config_path)
    normalized_process_env["MINDROOM_STORAGE_PATH"] = str(resolved_storage_root)
    old_default_control_state_root = _default_control_state_root(runtime_paths.storage_root)
    current_control_state_root = runtime_paths.control_state_root
    if current_control_state_root is None or current_control_state_root == old_default_control_state_root:
        resolved_control_state_root = _default_control_state_root(resolved_storage_root)
    else:
        resolved_control_state_root = current_control_state_root
    if resolved_storage_root == runtime_paths.storage_root and normalized_process_env == dict(
        runtime_paths.process_env,
    ):
        return runtime_paths
    return RuntimePaths(
        config_path=runtime_paths.config_path,
        config_dir=runtime_paths.config_dir,
        env_path=runtime_paths.env_path,
        storage_root=resolved_storage_root,
        control_state_root=resolved_control_state_root,
        process_env=normalized_process_env,
        env_file_values=runtime_paths.env_file_values,
    )


def _trusted_tool_runtime_env_layers(
    runtime_paths: RuntimePaths,
) -> tuple[dict[str, str], dict[str, str]]:
    env_file_values = {
        key: value
        for key, value in runtime_paths.env_file_values.items()
        if runtime_env_policy.is_trusted_tool_runtime_env_file_name(key)
    }
    process_env = {
        key: value
        for key, value in runtime_paths.process_env.items()
        if runtime_env_policy.is_trusted_tool_runtime_process_env_name(key)
    }
    return process_env, env_file_values


def _shell_extra_env_patterns(extra_env_passthrough: str | None) -> tuple[str, ...]:
    if extra_env_passthrough is None:
        return ()
    return tuple(part for part in re.split(r"[\s,]+", extra_env_passthrough.strip()) if part)


def shell_extra_env_values(
    *,
    extra_env_passthrough: str | None = None,
    process_env: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    """Return explicit extra env values that shell execution may inherit."""
    patterns = _shell_extra_env_patterns(extra_env_passthrough)
    if not patterns:
        return cast("Mapping[str, str]", MappingProxyType({}))

    source_env = os.environ if process_env is None else process_env
    selected_env = runtime_env_policy.shell_passthrough_env(source_env, patterns=patterns)
    return cast("Mapping[str, str]", MappingProxyType(selected_env))


def _sandbox_shell_system_env_values(
    *,
    process_env: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    """Return the non-secret system env shell commands may receive by default."""
    source_env = os.environ if process_env is None else process_env
    return runtime_env_policy.sandbox_shell_system_env(source_env)


def trusted_tool_runtime_env_values(
    runtime_paths: RuntimePaths,
    *,
    home_dir: str | None = None,
) -> Mapping[str, str]:
    """Return the runtime env available while trusted code rebuilds tool instances.

    This intentionally differs from ``runtime_env_values()``:
    - config-adjacent ``.env`` values remain visible to trusted tool construction
    - exported process env is filtered to the committed runtime contract
    - internal control env such as sandbox auth tokens stay excluded
    """
    merged_env = _merged_env_layers(*_trusted_tool_runtime_env_layers(runtime_paths))
    for name in tuple(merged_env):
        if name != "GOOGLE_APPLICATION_CREDENTIALS" and not name.endswith("_FILE"):
            continue
        source_path = runtime_env_path(runtime_paths, name, home_dir=home_dir)
        if source_path is None:
            continue
        merged_env[name] = str(source_path)
    merged_env["MINDROOM_CONFIG_PATH"] = str(runtime_paths.config_path)
    merged_env["MINDROOM_STORAGE_PATH"] = str(runtime_paths.storage_root)
    return cast("Mapping[str, str]", MappingProxyType(merged_env))


def isolated_runtime_paths(runtime_paths: RuntimePaths) -> RuntimePaths:
    """Return one runtime view filtered for isolated worker execution."""
    return RuntimePaths(
        config_path=runtime_paths.config_path,
        config_dir=runtime_paths.config_dir,
        env_path=runtime_paths.env_path,
        storage_root=runtime_paths.storage_root,
        control_state_root=None,
        process_env=runtime_env_policy.isolated_worker_runtime_env(runtime_paths.process_env),
        env_file_values=runtime_env_policy.isolated_worker_runtime_env(runtime_paths.env_file_values),
    )


def shell_execution_runtime_env_values(
    runtime_paths: RuntimePaths,
    *,
    extra_env_passthrough: str | None = None,
    process_env: Mapping[str, str] | None = None,
    home_dir: str | None = None,
) -> Mapping[str, str]:
    """Return the env visible to shell execution after explicit passthrough is applied."""
    merged_env = dict(
        shell_extra_env_values(
            extra_env_passthrough=extra_env_passthrough,
            process_env=process_env,
        ),
    )
    merged_env.update(trusted_tool_runtime_env_values(runtime_paths, home_dir=home_dir))
    return cast("Mapping[str, str]", MappingProxyType(merged_env))


def _sandbox_shell_execution_runtime_env_values(
    *,
    extra_env_passthrough: str | None = None,
    process_env: Mapping[str, str] | None = None,
) -> Mapping[str, str]:
    """Return the stricter env visible to sandbox-proxied shell execution."""
    merged_env = dict(_sandbox_shell_system_env_values(process_env=process_env))
    merged_env.update(
        shell_extra_env_values(
            extra_env_passthrough=extra_env_passthrough,
            process_env=process_env,
        ),
    )
    cleaned_env = runtime_env_policy.scrub_active_service_venv_env(merged_env, process_env=process_env)
    return cast("Mapping[str, str]", MappingProxyType(cleaned_env))


# Keep the retired "python" name for compatibility with sandbox execution requests.
EXECUTION_ENV_TOOL_NAMES = frozenset({"python", "shell"})


def build_execution_tool_env(
    tool_name: str,
    runtime_paths: RuntimePaths,
    *,
    extra_env_passthrough: str | None = None,
    shell_process_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the from-scratch execution env for an execution tool (shell or python).

    Callers gate on :data:`EXECUTION_ENV_TOOL_NAMES` first. The shell
    ``process_env`` source differs between the client proxy (which only trusts
    the runtime paths) and the worker runner (which may merge ``os.environ``),
    so it is supplied by the caller.
    """
    if tool_name == "shell":
        return dict(
            _sandbox_shell_execution_runtime_env_values(
                extra_env_passthrough=extra_env_passthrough,
                process_env=shell_process_env,
            ),
        )
    return dict(runtime_env_values(isolated_runtime_paths(runtime_paths)))


def read_secret_file(path: Path) -> str:
    """Return a secret file's text without a UTF-8 byte order mark or surrounding whitespace, as the `.env` reads."""
    return path.read_text(encoding="utf-8-sig").strip()


def runtime_env_path(runtime_paths: RuntimePaths, name: str, *, home_dir: str | None = None) -> Path | None:
    """Resolve one runtime env var, read as ``RuntimePaths.env_value`` reads it, as a filesystem path.

    Relative paths are interpreted relative to the runtime config directory.
    """
    if (value := runtime_paths.env_value(name)) is None:
        return None
    return _resolve_runtime_relative_path(value, base_dir=runtime_paths.config_dir, home_dir=home_dir)


def secret_from_env_or_file(runtime_paths: RuntimePaths, value_env: str, file_env: str) -> str | None:
    """Return a secret set in ``value_env`` or read from the file ``file_env`` names, or None when neither is set.

    Raises ValueError, never showing the secret, when both are set or the file is unreadable or empty.
    """
    value = (runtime_paths.env_value(value_env) or "").strip()
    file_path = runtime_env_path(runtime_paths, file_env)
    if value and file_path is not None:
        msg = f"Set only one of {value_env} or {file_env}"
        raise ValueError(msg)
    if file_path is None:
        return value or None
    try:
        file_value = read_secret_file(file_path)
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"{file_env} is not readable: {file_path}"
        raise ValueError(msg) from exc
    if not file_value:
        msg = f"{file_env} points to an empty file: {file_path}"
        raise ValueError(msg)
    return file_value


def secret_path_env_names(runtime_paths: RuntimePaths) -> frozenset[str]:
    """Return the variables naming the primary's secret files: every `<NAME>_FILE`, and a set credentials path."""
    names = {name for name in {*runtime_paths.process_env, *runtime_paths.env_file_values} if name.endswith("_FILE")}
    if runtime_env_path(runtime_paths, "GOOGLE_APPLICATION_CREDENTIALS") is not None:
        names.add("GOOGLE_APPLICATION_CREDENTIALS")
    return frozenset(names)


def is_hosted_matrix_homeserver(homeserver: str) -> bool:
    """Return whether a homeserver matches the hosted provisioning service's configured URL."""
    # The service binds registration to its exact homeserver URL, allowing only
    # surrounding whitespace and trailing slashes (_normalize_homeserver_url in
    # scripts/local_mindroom_provisioning_service.py).
    return homeserver.strip().rstrip("/") == DEFAULT_MATRIX_HOMESERVER


def runtime_matrix_homeserver(runtime_paths: RuntimePaths) -> str:
    """Return the effective Matrix homeserver for one runtime context."""
    homeserver = runtime_paths.env_value("MATRIX_HOMESERVER", default=DEFAULT_MATRIX_HOMESERVER)
    if is_hosted_matrix_homeserver(homeserver):
        return DEFAULT_MATRIX_HOMESERVER
    return homeserver


def runtime_matrix_ssl_verify(runtime_paths: RuntimePaths) -> bool:
    """Return whether Matrix HTTPS requests should verify certificates."""
    return runtime_paths.env_flag("MATRIX_SSL_VERIFY", default=True)


def runtime_matrix_server_name(runtime_paths: RuntimePaths) -> str | None:
    """Return the optional Matrix server-name override for one runtime context."""
    return runtime_paths.env_value("MATRIX_SERVER_NAME")


def runtime_mindroom_namespace(runtime_paths: RuntimePaths) -> str | None:
    """Return the optional installation namespace for one runtime context."""
    value = runtime_paths.env_value("MINDROOM_NAMESPACE")
    return None if value is None else value.strip().lower()


def matrix_state_file(runtime_paths: RuntimePaths) -> Path:
    """Return the matrix-state file for one runtime context."""
    return runtime_paths.storage_root / "matrix_state.yaml"


def tracking_dir(runtime_paths: RuntimePaths) -> Path:
    """Return the tracking directory for one runtime context."""
    return runtime_paths.storage_root / "tracking"


def primary_records_dir(state_root: Path, runtime_paths: RuntimePaths) -> Path:
    """Keep primary authority records under tracking at the original logical scope path."""
    relative = state_root.relative_to(runtime_paths.storage_root.expanduser().resolve())
    return tracking_dir(runtime_paths) / _agent_scope_path(relative)


def encryption_keys_dir(runtime_paths: RuntimePaths) -> Path:
    """Return the encryption-keys directory for one runtime context."""
    return runtime_paths.storage_root / "encryption_keys"


def subagent_sessions_dir(runtime_paths: RuntimePaths) -> Path:
    """Return the primary-only directory that holds each subagent's session file, ``<subagent_id>.json``."""
    return runtime_paths.storage_root / "subagent_sessions"


def config_relative_path(
    raw_path: str | Path,
    runtime_paths: RuntimePaths,
) -> Path:
    """Return one configured path relative to the runtime config directory without resolving symlinks.

    Config-relative paths may use `${MINDROOM_STORAGE_PATH}` or
    `${MINDROOM_CONFIG_PATH}` placeholders only.
    """
    unresolved = Path(_expand_runtime_path_vars(os.fspath(raw_path), runtime_paths)).expanduser()
    if unresolved.is_absolute():
        return unresolved
    return runtime_paths.config_dir / unresolved


def resolve_config_relative_path(
    raw_path: str | Path,
    runtime_paths: RuntimePaths,
) -> Path:
    """Resolve a configured path, treating relative values as config-directory-relative."""
    return config_relative_path(raw_path, runtime_paths).resolve()


def resolve_config_relative_path_preserving_leaf(
    raw_path: str | Path,
    runtime_paths: RuntimePaths,
) -> Path:
    """Resolve a configured path lexically without following the final component."""
    unresolved = Path(_expand_runtime_path_vars(os.fspath(raw_path), runtime_paths)).expanduser()
    if unresolved.is_absolute():
        return unresolved
    return runtime_paths.config_dir / unresolved


def _docker_container_enabled(runtime_paths: RuntimePaths) -> bool:
    """Return whether MindRoom is running from the packaged container image."""
    return runtime_paths.env_flag("DOCKER_CONTAINER")


def _use_storage_path_for_workspace_assets(runtime_paths: RuntimePaths) -> bool:
    """Return whether writable workspace assets should live under persistent storage."""
    if not _docker_container_enabled(runtime_paths):
        return False
    configured_config_path = runtime_paths.process_env.get("MINDROOM_CONFIG_PATH")
    configured_storage_path = runtime_paths.process_env.get("MINDROOM_STORAGE_PATH")
    if configured_config_path is None or configured_storage_path is None:
        return False
    return (
        Path(configured_config_path).expanduser().resolve() == runtime_paths.config_path
        and Path(configured_storage_path).expanduser().resolve() == runtime_paths.storage_root
    )


def _avatars_dir(runtime_paths: RuntimePaths) -> Path:
    """Return the writable avatars directory for the active workspace.

    Source checkouts keep avatars next to the active config file so generated
    assets can be committed with the workspace.
    Containerized deployments usually mount `config.yaml` as a single file, so
    config-adjacent writes would be ephemeral; in that case, store writable
    overrides under the persistent MindRoom storage root instead.
    """
    if _use_storage_path_for_workspace_assets(runtime_paths):
        return runtime_paths.storage_root / "avatars"
    return runtime_paths.config_dir / "avatars"


def _bundled_avatars_dir() -> Path:
    """Return the bundled avatar directory shipped with a source checkout or runtime image."""
    return Path(__file__).resolve().parents[2] / "avatars"


def workspace_avatar_path(
    entity_type: str,
    entity_name: str,
    runtime_paths: RuntimePaths,
) -> Path:
    """Return the writable workspace avatar path for a managed entity."""
    return _avatars_dir(runtime_paths) / entity_type / f"{entity_name}.png"


def resolve_avatar_path(
    entity_type: str,
    entity_name: str,
    runtime_paths: RuntimePaths,
) -> Path:
    """Return the best available avatar path for a managed entity.

    Prefer a writable workspace override.
    Fall back to the bundled runtime assets when no workspace file exists yet.
    If neither exists, return the intended workspace path so callers that write
    new avatars know where to place them.
    """
    workspace_path = workspace_avatar_path(
        entity_type,
        entity_name,
        runtime_paths,
    )
    if workspace_path.exists():
        return workspace_path

    bundled_path = _bundled_avatars_dir() / entity_type / f"{entity_name}.png"
    if bundled_path.exists():
        return bundled_path

    return workspace_path


def find_config_path(*, process_env: Mapping[str, str]) -> Path:
    """Return the resolved config path without reading any `.env`.

    A set `MINDROOM_CONFIG_PATH` wins even when the file is missing.
    Otherwise the first existing search location wins, falling back to ~/.mindroom/config.yaml.
    """
    locations = config_search_locations(process_env)
    if _configured_config_path(process_env) is not None:
        return locations[0]
    return next((path for path in locations if path.exists()), locations[-1])


# Other constants
VOICE_PREFIX = "🎤 "
VOICE_STT_POLICY_BLOCKED_MESSAGE = "voice.stt is blocked by AI policy (speech)."
ORIGINAL_SENDER_KEY = "com.mindroom.original_sender"
# Says an agent wrote this event, whoever's account sent it: from an account MindRoom does not manage, a message,
# reaction, approval or job cancel never acts as its sender, and a message stays conversation history. Only the key's
# presence counts, never its value.
AGENT_AUTHORED_KEY = "io.mindroom.agent_authored"
# The human or configured bot account an entity's reply was written for; entities it mentions act for that requester.
ACTING_REQUESTER_KEY = "com.mindroom.acting_requester"
SOURCE_KIND_KEY = "com.mindroom.source_kind"
# Outbound notice metadata, not an inbound turn source.
TRIGGER_HEALTH_SOURCE_KIND = "trigger_health"
TRIGGER_HEALTH_KEY = "io.mindroom.trigger_health"
# Preserves a trusted automation source kind across router relays whose SOURCE_KIND_KEY is "trusted_internal_relay".
AUTOMATION_ORIGIN_KEY = "com.mindroom.automation_origin"
PER_FIRE_THREAD_ROOT_KEY = "com.mindroom.per_fire_thread_root"
PER_FIRE_THREAD_ROOT_EVENT_ID_KEY = "com.mindroom.per_fire_thread_root_event_id"
SCHEDULED_HISTORY_LIMIT_KEY = "com.mindroom.history_limit"
SCHEDULED_MODEL_KEY = "com.mindroom.scheduled_model"
SILENT_SCHEDULE_EVENT_TYPE = "io.mindroom.scheduled.trigger"
SILENT_SCHEDULE_RUN_EVENT_TYPE = "io.mindroom.scheduled.run"
SILENT_SCHEDULE_RUN_CONTENT_KEY = "io.mindroom.scheduled_run"
SILENT_SCHEDULE_CLEARTEXT_KEY = "io.mindroom.silent_scheduled"
# The hidden event a room's steward sends to the responder it selected for a message that names nobody.
# Its content holds, under this same key, the responder's Matrix ID as `entity`, optional team member IDs as `entities`, the person's events as
# `event_ids` (the answer replies to the last), and the thread the answer belongs in as `thread_id`.
ROUTE_EVENT_TYPE = "io.mindroom.route"
# On the normalized turn source: whether the steward routed original media, even if registration failed.
ROUTE_HAS_MEDIA_KEY = "io.mindroom.route_has_media"
# Journal-only field outside the normalized message content: which bot may execute a team route.
ROUTE_TEAM_OWNER_KEY = "io.mindroom.route_team_owner"
# In a route's content: whether its `body`, the steward's prompt for the turn, holds the steward's own message tags.
ROUTE_PROMPT_STRUCTURED_KEY = "io.mindroom.route_prompt_structured"
# In a route handed to its responder: the long-text file of a route whose prompt is too long for one event.
ROUTE_PROMPT_FILE_KEY = "io.mindroom.route_prompt_file"
# In a route's content: the turn is too long to read, and its responder posts ROUTE_TOO_LARGE_NOTICE instead of a reply.
ROUTE_TOO_LARGE_KEY = "io.mindroom.route_too_large"
ROUTE_TOO_LARGE_NOTICE = "Your message is too long for me to read."
# In a waiting message's content and its route's: the sender's edit its text is, as [origin_server_ts, event ID].
ROUTE_REVISION_KEY = "io.mindroom.route_revision"
ROUTE_DISPOSITION_KEY = "io.mindroom.route_disposition"
# What a read appends to the body of a message whose long-text file, or later edit, it could not read.
UNREADABLE_SIDECAR_NOTICE = "[The rest of this message could not be loaded.]"
UNREADABLE_EDIT_NOTICE = "[A later edit of this message could not be read.]"
# In a route's content: the steward's transcript of each voice message it routes, by event ID.
ROUTE_VOICE_TRANSCRIPTS_KEY = "io.mindroom.voice_transcripts"
# Transcripts over this many encoded bytes are left to the responder's own checkpoint.
ROUTE_VOICE_TRANSCRIPTS_LIMIT = 16 * 1024
# Room state holding one scheduled task, keyed by its task ID.
SCHEDULED_TASK_EVENT_TYPE = "com.mindroom.scheduled.task"
SILENT_SCHEDULE_NO_REPLY_TOKEN = "NO_REPLY"  # noqa: S105 - Public no-report marker, not a credential.
HOOK_SOURCE_KEY = "com.mindroom.hook_source"
TURN_RESTRICTIONS_KEY = "com.mindroom.turn_restrictions"
HOOK_MESSAGE_RECEIVED_DEPTH_KEY = "com.mindroom.message_received_depth"
SKIP_MENTIONS_KEY = "com.mindroom.skip_mentions"
# On a thread-move copy, which is skip-marked: the user IDs its original counted as mentioning earlier in its thread,
# which the copy keeps counting while waking nobody.
COPIED_MENTIONS_KEY = "io.mindroom.copied_mentions"
# On each event of one composer submission with attachments: {"id": <per submission>, "more": <bool>}, where
# ``more`` says the client sends another event of that submission without the person doing anything.
SUBMISSION_CONTENT_KEY = "io.mindroom.submission"
# Composer-chosen mid-turn behavior ("steer", "queue", or "auto") on an inbound message.
MID_TURN_MODE_KEY = "io.mindroom.mid_turn"
# On a forked thread's root: the parent thread and the last parent message the fork includes.
FORK_CONTENT_KEY = "io.mindroom.fork"
# Marks a message's ``m.mentions`` as every mention it makes, so receivers do not look for more in its text.
EXACT_MENTIONS_KEY = "io.mindroom.exact_mentions"
# False on a message whose mentions must not wake the agents among them.
WAKE_MENTIONED_KEY = "io.mindroom.wake_mentioned"
VOICE_RAW_AUDIO_FALLBACK_KEY = "com.mindroom.voice_raw_audio_fallback"
VOICE_TRANSCRIPT_KEY = "com.mindroom.voice_transcript"
ATTACHMENT_IDS_KEY = "com.mindroom.attachment_ids"
AI_RUN_METADATA_VERSION = 1
AI_RUN_METADATA_KEY = "io.mindroom.ai_run"
# Agent names on a managed account's ad hoc team reply.
TEAM_MEMBERS_CONTENT_KEY = "io.mindroom.team_members"
MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY = "matrix_turn_discovery_event_ids"
MATRIX_EVENT_ID_METADATA_KEY = "matrix_event_id"
# Run metadata key holding the trusted hook source of the message that started the run, such as an automation prompt.
HOOK_SOURCE_RUN_METADATA_KEY = "hook_source"
# Run metadata key holding trusted automation provenance, even when the router relayed the turn for a person.
AUTOMATION_ORIGIN_RUN_METADATA_KEY = "automation_origin"
# Run metadata key holding the intent of the message that started the run, such as a background job follow-up.
TURN_INTENT_RUN_METADATA_KEY = "turn_intent"
OWNER_RUN_METADATA_KEY = "mindroom_owner_run"
# Exact delivery and revision on which the goal proposal was offered.
GOAL_START_INVOCATION_METADATA_KEY = "goal_start_invocation"
# Run metadata key holding the usage of the attempts the run's turn spent before it, summed, as run metrics are stored.
PRIOR_USAGE_RUN_METADATA_KEY = "mindroom_prior_usage"
# Run metadata key holding that usage by the run id of each attempt, so two runs' views of one turn merge by attempt.
PRIOR_USAGE_BY_RUN_METADATA_KEY = "mindroom_prior_usage_by_run"
# Run metadata key holding what the subagent turns whose results the run's turn received cost so far, in USD.
SUBAGENT_COST_RUN_METADATA_KEY = "mindroom_subagent_cost_usd"
# Run metadata key holding that cost by the delegation id of each received turn, which the sum above totals.
SUBAGENT_RECEIPTS_RUN_METADATA_KEY = "mindroom_subagent_receipts"
RECEIVED_DELEGATIONS_KEY = "mindroom_received_delegations"
DIRECT_CHILD_RUNS_KEY = "mindroom_direct_child_runs"
WORKFLOW_RECEIPT_PREFIX = "wf:"
WORKFLOW_SCOPE_RECEIPT_PREFIX = "workflow:"
JOB_ACKNOWLEDGED_BY_KEY = "acknowledged_by_run"
WORKFLOW_PEER_ACK_SEQS = "workflow_peer_ack_seqs"
WORKFLOW_PEER_CONTINUED = "workflow_peer_continued"
WORKFLOW_PEER_CONTINUED_ANSWER = "workflow_peer_continued_answer"
# The id a turn's carried cost is kept under when it was stored as one sum, without the ids above.
LEGACY_COST_ID = "legacy"
ABSENT_MENTIONED_ENTITIES_ENRICHMENT_KEY = "absent_mentioned_entities"
MATRIX_MESSAGE_TARGET_ENRICHMENT_KEY = "matrix_message_target"
MATRIX_RESPONSE_EVENT_ID_METADATA_KEY = "matrix_response_event_id"
# The recovered runs a turn's replay continued, which its answer's message is linked to as well.
CONTINUED_RUNS_METADATA_KEY = "mindroom_continued_runs"
MATRIX_SEEN_EVENT_IDS_METADATA_KEY = "matrix_seen_event_ids"
MATRIX_SOURCE_EVENT_IDS_METADATA_KEY = "matrix_source_event_ids"
MATRIX_SOURCE_EVENT_PROMPTS_METADATA_KEY = "matrix_source_event_prompts"
MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY = "matrix_source_event_revisions"
# Session metadata key holding the database owner's history state: its force-compaction flag.
MINDROOM_HISTORY_METADATA_KEY = "mindroom_history"
COMPACTION_NOTICE_CONTENT_KEY = "io.mindroom.compaction"
# The automatic history compactions a reply ran, in start order, recorded on the reply itself.
COMPACTIONS_CONTENT_KEY = "io.mindroom.compactions"
SKILL_REVIEW_NOTICE_CONTENT_KEY = "io.mindroom.skill_review"
TODO_POKE_CONTENT_KEY = "io.mindroom.todo_poke"
UI_ACTION_CONTENT_KEY = "io.mindroom.ui_action"
# MindRoom runtime meta notices that are never conversation turns (excludes thread summaries).
NON_TURN_META_NOTICE_CONTENT_KEYS = (
    COMPACTION_NOTICE_CONTENT_KEY,
    SKILL_REVIEW_NOTICE_CONTENT_KEY,
    UI_ACTION_CONTENT_KEY,
)
# Per-message map of encrypted inline <img src="mxc://..."> URIs to their Matrix EncryptedFile descriptors.
INLINE_MEDIA_CONTENT_KEY = "io.mindroom.inline_media"
THREAD_SUMMARY_CONTENT_KEY = "io.mindroom.thread_summary"
# Marks a notice that asks its reader to reply in its thread, so clients show it as a conversation, not a status.
CONVERSATION_CONTENT_KEY = "io.mindroom.conversation"
# The row names its call in its content, and so does the transcript message.
CALL_CONTENT_KEY = "io.mindroom.call"
ROOM_THREAD_MODE_EVENT_TYPE = "io.mindroom.thread_mode"
# A finished call's duration and spoken turns by sender ID, on its transcript message.
CALL_TRANSCRIPT_CONTENT_KEY = "io.mindroom.call_transcript"
STREAM_STATUS_KEY = "io.mindroom.stream_status"
# Marks a finalized reply or handoff that should not trigger push while work continues.
SUPPRESS_PUSH_KEY = "io.mindroom.suppress_push"
# Marks a managed reply sent by a turn that resolved its thread (or continuing a segmented reply), so it never auto-reopens it.
RESOLVED_IN_TURN_KEY = "io.mindroom.resolved_in_turn"
# The model reasoning a streamed reply showed, with how long it was observed, on the reply's terminal update.
REASONING_CONTENT_KEY = "io.mindroom.reasoning"
STREAM_VISIBLE_BODY_KEY = "io.mindroom.visible_body"
STREAM_WARMUP_SUFFIX_KEY = "io.mindroom.warmup_suffix"
TOOL_TRACE_CONTENT_KEY = "io.mindroom.tool_trace"
# Rich payloads that belong to a Matrix edit's replacement, not its fallback.
EDIT_REPLACEMENT_ONLY_CONTENT_KEYS = frozenset(
    (INLINE_MEDIA_CONTENT_KEY, TOOL_TRACE_CONTENT_KEY, WORKFLOW_RUN_CONTENT_KEY),
)
# The identity of the outbox row a payload was frozen for; a write sent outside the outbox carries none.
DURABLE_DELIVERY_ID_KEY = "io.mindroom.delivery_id"
STREAM_STATUS_PENDING = "pending"
STREAM_STATUS_STREAMING = "streaming"
STREAM_STATUS_APPROVAL_PENDING = "approval_pending"
STREAM_STATUS_COMPLETED = "completed"
STREAM_STATUS_CANCELLED = "cancelled"
STREAM_STATUS_INTERRUPTED = "interrupted"
STREAM_STATUS_ERROR = "error"
# A reply with one of these statuses is still being streamed.
NONTERMINAL_STREAM_STATUSES = frozenset({STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING})
# A reply with one of these statuses is still being written or waits for a tool approval.
UNFINISHED_REPLY_STATUSES = frozenset(
    {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING, STREAM_STATUS_APPROVAL_PENDING},
)

# Placeholder used in starter config templates. `mindroom connect` can
# automatically replace this token with the owner Matrix user ID returned
# by the provisioning service.
OWNER_MATRIX_USER_ID_PLACEHOLDER = "__MINDROOM_OWNER_USER_ID_FROM_PAIRING__"
OWNER_MATRIX_USER_ID_ENV = "MINDROOM_OWNER_USER_ID"


def _is_no_report_line(line: str) -> bool:
    """Return whether one line holds only the no-report token, in any case."""
    return line.strip().casefold() == SILENT_SCHEDULE_NO_REPLY_TOKEN.casefold()


def is_silent_schedule_no_report_response(response_text: str) -> bool:
    """Return whether one silent-schedule final text reports nothing: it is blank, or its last non-blank line is the token.

    The token matches in any case, and the line holds nothing else, so a report must not end with it.
    """
    lines = response_text.strip().splitlines()
    return not lines or _is_no_report_line(lines[-1])


def without_no_report_lines(text: str) -> str:
    """Return ``text`` without the lines that hold only the no-report token, which a reply never shows."""
    return "\n".join(line for line in text.splitlines() if not _is_no_report_line(line)).rstrip()


# Canonical mapping from provider name to the environment variable it requires.
# Other modules derive their own views from this single source of truth.
PROVIDER_ENV_KEYS: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "azure": runtime_env_policy.AZURE_OPENAI_ENV_BY_KEY["api_key"],
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "cerebras": "CEREBRAS_API_KEY",
    "groq": "GROQ_API_KEY",
    "zai": "ZAI_API_KEY",
    "ollama": "OLLAMA_HOST",
}
# Dedicated workers start with no mirrored/shared credentials by default.
# Any service exposure into an isolated worker runtime must be explicitly authored.
DEFAULT_WORKER_GRANTABLE_CREDENTIALS = frozenset()


def env_key_for_provider(provider: str) -> str | None:
    """Get the environment variable name for a provider's API key, resolving provider aliases such as ``gemini``."""
    return PROVIDER_ENV_KEYS.get(provider_route(provider))


def safe_replace(tmp_path: Path, target_path: Path) -> None:
    """Replace *target_path* with *tmp_path*, with a fallback for bind mounts.

    ``Path.replace`` performs an atomic rename which fails on some filesystems
    (e.g. Docker bind mounts) with ``OSError: [Errno 16] Device or resource
    busy``.  When that happens we fall back to a non-atomic copy of the content
    only, which keeps the target's owner and mode and needs no ownership of it.
    """
    try:
        tmp_path.replace(target_path)
    except OSError:
        shutil.copyfile(tmp_path, target_path)
        target_fd = os.open(target_path, os.O_RDONLY)
        try:
            os.fsync(target_fd)
        finally:
            os.close(target_fd)
        tmp_path.unlink(missing_ok=True)


def ensure_writable_config_path(*, runtime_paths: RuntimePaths) -> bool:
    """Ensure the writable config path exists when running from a managed template.

    Returns whether a config file exists after the call.
    """
    config_path = runtime_paths.config_path
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if config_path.exists():
        return True

    template_path = runtime_env_path(runtime_paths, "MINDROOM_CONFIG_TEMPLATE") or config_path
    if template_path != config_path and template_path.exists():
        shutil.copyfile(template_path, config_path)
        config_path.chmod(0o600)
        print(f"Seeded config from template {template_path} -> {config_path}")
        return True

    return False

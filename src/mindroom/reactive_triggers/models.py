"""Pydantic data models for reactive triggers."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal
from uuid import uuid4

import regex
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold, reject_disabled_judgment

__all__ = [
    "FAILURE_NOTICE_THRESHOLD",
    "TRIGGER_ID_PATTERN",
    "DisabledReason",
    "ExternalEventSourceSpec",
    "FiringRecord",
    "FiringStatus",
    "GitHubPRCheckpoint",
    "GitHubPREventType",
    "GitHubPRSourceSpec",
    "ReactiveTriggerRecord",
    "RoomCursor",
    "RoomMessageSourceSpec",
    "ScriptCheckCheckpoint",
    "ScriptCheckRuntime",
    "ScriptCheckSourceSpec",
    "SourceType",
    "ThreadCheckpoint",
    "ThreadTagSourceSpec",
    "TriageSpec",
    "TriggerEvent",
    "TriggerHealthNoticeRecord",
    "TriggerSourceSpec",
    "TriggerTargetSpec",
    "generate_trigger_id",
]

FAILURE_NOTICE_THRESHOLD = 2
TRIGGER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_GITHUB_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")

ScriptCheckRuntime = Literal["monty", "worker"]
SourceType = Literal["room_message", "thread_tag", "external_event", "github_pr", "script_check"]
FiringStatus = Literal["pending", "triaged_no", "claimed", "delivered", "failed", "skipped"]
DisabledReason = Literal["manual", "once_consumed", "pr_closed"]
GitHubPREventType = Literal["activity", "ci", "merge", "close"]
_DEFAULT_GH_PR_EVENTS: tuple[GitHubPREventType, ...] = ("activity", "ci", "merge", "close")


def generate_trigger_id() -> str:
    """Return a newly generated route-safe reactive trigger identifier."""
    return f"tr_{uuid4().hex[:12]}"


def _strip_non_empty(value: str, *, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        msg = f"{field_name} must be a non-empty string"
        raise ValueError(msg)
    return stripped


def _strip_optional_non_empty(value: str | None, *, field_name: str) -> str | None:
    if value is None:
        return None
    return _strip_non_empty(value, field_name=field_name)


class RoomMessageSourceSpec(BaseModel):
    """Watch new visible messages in one resolved Matrix room."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["room_message"] = "room_message"
    room_id: str
    thread_id: str | None = None
    senders: list[str] = Field(default_factory=list)
    pattern: str | None = Field(default=None, max_length=256)
    include_bots: bool = False

    @field_validator("room_id")
    @classmethod
    def validate_room_id(cls, value: str) -> str:
        """Require a non-empty resolved room ID."""
        return _strip_non_empty(value, field_name="room_id")

    @field_validator("thread_id")
    @classmethod
    def validate_thread_id(cls, value: str | None) -> str | None:
        """Reject empty thread IDs."""
        return _strip_optional_non_empty(value, field_name="thread_id")

    @field_validator("senders")
    @classmethod
    def validate_senders(cls, values: list[str]) -> list[str]:
        """Reject empty sender entries."""
        return [_strip_non_empty(sender, field_name="senders entry") for sender in values]

    @field_validator("pattern")
    @classmethod
    def validate_pattern(cls, value: str | None) -> str | None:
        """Validate that an optional regex pattern is non-empty and compiles."""
        if value is None:
            return None
        if not value:
            msg = "pattern must not be empty"
            raise ValueError(msg)
        try:
            regex.compile(value, regex.IGNORECASE)
        except regex.error as exc:
            msg = f"Invalid regular expression pattern: {exc}"
            raise ValueError(msg) from exc
        return value


class ThreadTagSourceSpec(BaseModel):
    """Watch a Matrix thread tag state transition."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["thread_tag"] = "thread_tag"
    room_id: str
    thread_id: str
    tag: str = "resolved"
    transition: Literal["added", "removed"] = "added"

    @field_validator("room_id", "thread_id", "tag")
    @classmethod
    def validate_non_empty_fields(cls, value: str, info: ValidationInfo) -> str:
        """Require non-empty room_id, thread_id, and tag values."""
        return _strip_non_empty(value, field_name=str(info.field_name))


class ExternalEventSourceSpec(BaseModel):
    """Subscribe to one named external event source and kind."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["external_event"] = "external_event"
    source_id: str
    kind: str
    match: dict[str, str | bool | int | list[str]] = Field(default_factory=dict)
    binding: dict[str, str | bool | int] = Field(default_factory=dict)
    source_origin: Literal["yaml", "registered"] = "yaml"
    private_room_only: bool = False

    @property
    def is_registered(self) -> bool:
        """Return whether this spec targets a registered EventSource rather than a YAML webhook source."""
        return self.source_origin == "registered"

    @model_validator(mode="after")
    def _validate_spec(self) -> ExternalEventSourceSpec:
        if self.binding and self.source_origin != "registered":
            msg = "binding is only allowed when source_origin='registered'"
            raise ValueError(msg)
        return self

    @field_validator("source_id", "kind")
    @classmethod
    def validate_non_empty_fields(cls, value: str, info: ValidationInfo) -> str:
        """Require non-empty source_id and kind values."""
        return _strip_non_empty(value, field_name=str(info.field_name))

    @field_validator("match")
    @classmethod
    def validate_match(
        cls,
        values: dict[str, str | bool | int | list[str]],
    ) -> dict[str, str | bool | int | list[str]]:
        """Validate list match filters are non-empty lists of non-empty strings."""
        validated: dict[str, str | bool | int | list[str]] = {}
        for key, value in values.items():
            if isinstance(value, list):
                if not value:
                    msg = f"match[{key!r}] list must not be empty"
                    raise ValueError(msg)
                validated[key] = [_strip_non_empty(item, field_name=f"match[{key!r}] entry") for item in value]
            else:
                validated[key] = value
        return validated


class GitHubPRSourceSpec(BaseModel):
    """Watch one GitHub pull request via ETag REST polling (with optional webhook nudge)."""

    model_config = ConfigDict(extra="forbid")
    source_type: Literal["github_pr"] = "github_pr"
    repo: str
    number: StrictInt = Field(ge=1)
    events: list[GitHubPREventType] = Field(default_factory=lambda: list(_DEFAULT_GH_PR_EVENTS))
    webhook_source_id: str | None = None
    ignore_actors: list[str] = Field(default_factory=list)
    ignore_bots: bool = True
    auto_disable_on_close: bool = True
    poll_interval_seconds: StrictInt = Field(default=300, ge=30, le=86400)

    @model_validator(mode="after")
    def _validate_spec(self) -> GitHubPRSourceSpec:
        self.repo = _strip_non_empty(self.repo, field_name="repo")
        owner, _, name = self.repo.partition("/")
        if _GITHUB_REPO_PATTERN.fullmatch(self.repo) is None or owner in {".", ".."} or name in {".", ".."}:
            msg = f"Invalid GitHub repository specification: {self.repo!r}"
            raise ValueError(msg)
        if not self.events:
            msg = "events must not be empty"
            raise ValueError(msg)
        self.events = list(dict.fromkeys(self.events))
        self.webhook_source_id = _strip_optional_non_empty(self.webhook_source_id, field_name="webhook_source_id")
        self.ignore_actors = [_strip_non_empty(a, field_name="ignore_actors entry") for a in self.ignore_actors]
        return self


class ScriptCheckSourceSpec(BaseModel):
    """Run a snapshotted Python check() function on a schedule."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["script_check"] = "script_check"
    # LEGACY_COMPAT: Older watch_script rules did not record a runtime.
    # Legacy format: A script_check source without runtime.
    # Last legacy release: v2026.11.739 at this base; new authors record a resolved runtime.
    # Handling: Keep running existing checks on the process backend.
    # Coverage: tests/test_script_check_execution.py (worker runner tests).
    runtime: ScriptCheckRuntime = "worker"
    agent: str
    room_id: str
    source_digest: str
    poll_interval_seconds: StrictInt = Field(default=300, ge=30, le=86400)

    @property
    def requires_placement(self) -> bool:
        """Whether this watch needs a supported CPython process placement."""
        return self.runtime == "worker"

    @field_validator("agent", "room_id")
    @classmethod
    def validate_non_empty_fields(cls, value: str, info: ValidationInfo) -> str:
        """Require non-empty agent and room_id values."""
        return _strip_non_empty(value, field_name=str(info.field_name))

    @field_validator("source_digest")
    @classmethod
    def validate_source_digest(cls, value: str) -> str:
        """Require a 64-character lowercase hexadecimal SHA-256 digest."""
        if _SHA256_HEX_PATTERN.fullmatch(value) is None:
            msg = "source_digest must be a 64-character lowercase hex SHA-256 digest"
            raise ValueError(msg)
        return value


TriggerSourceSpec = Annotated[
    RoomMessageSourceSpec | ThreadTagSourceSpec | ExternalEventSourceSpec | GitHubPRSourceSpec | ScriptCheckSourceSpec,
    Field(discriminator="source_type"),
]


class TriageSpec(BaseModel):
    """Optional tool-less cheap triage specification."""

    model_config = ConfigDict(extra="forbid")

    instructions: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    judgment: JudgmentAlias | None = None
    threshold: JudgmentThreshold = 0.8

    @field_validator("judgment")
    @classmethod
    def validate_judgment(cls, value: str | None) -> str | None:
        """Triage must evaluate a judgment whenever it is configured."""
        alias = None if value is None else value.strip()
        return reject_disabled_judgment(alias, message="Triage judgment cannot be 'disabled'.")


class TriggerTargetSpec(BaseModel):
    """Wake-agent delivery target for a reactive trigger."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    room_id: str
    thread_id: str | None = None
    new_thread: bool = False
    thread_key: str | None = Field(default=None, max_length=256)
    thread_key_from_event: bool = False
    reopen_on_fire: bool = False
    silent: bool = False
    draft_only: bool = False
    prompt: str = Field(min_length=1, max_length=4000)

    @field_validator("agent", "room_id", "prompt")
    @classmethod
    def validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        """Require non-empty agent, room_id, and prompt values."""
        return _strip_non_empty(value, field_name=str(info.field_name))

    @field_validator("thread_id", "thread_key")
    @classmethod
    def validate_optional_text(cls, value: str | None, info: ValidationInfo) -> str | None:
        """Reject empty optional thread fields."""
        return _strip_optional_non_empty(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def validate_thread_placement(self) -> TriggerTargetSpec:
        """Reject conflicting thread placement options."""
        if self.draft_only and (self.silent or not self.reopen_on_fire):
            msg = "Draft-only triggers require silent=False and reopen_on_fire=True."
            raise ValueError(msg)
        if self.silent and self.new_thread:
            msg = "Silent triggers cannot use new_thread=True; target a fixed thread or the room timeline instead."
            raise ValueError(msg)
        if self.new_thread and self.thread_id is not None:
            msg = "thread_id and new_thread are mutually exclusive"
            raise ValueError(msg)
        if self.thread_key is not None and not self.new_thread:
            msg = "thread_key requires new_thread=True"
            raise ValueError(msg)
        if self.thread_key_from_event and not self.new_thread:
            msg = "thread_key_from_event requires new_thread=True"
            raise ValueError(msg)
        if self.thread_key_from_event and self.thread_key is not None:
            msg = "thread_key_from_event and thread_key are mutually exclusive"
            raise ValueError(msg)
        return self


class ReactiveTriggerRecord(BaseModel):
    """Durable reactive trigger rule owned by one Matrix user."""

    model_config = ConfigDict(extra="forbid")

    trigger_id: str
    rule_uid: str = Field(default_factory=lambda: uuid4().hex)
    owner_user_id: str
    description: str = ""
    source: TriggerSourceSpec
    triage: TriageSpec | None = None
    target: TriggerTargetSpec
    enabled: bool = True
    disabled_reason: DisabledReason | None = None
    once: bool = False
    max_fires_per_hour: int = Field(default=10, ge=1, le=600)
    cooldown_seconds: int = Field(default=0, ge=0, le=86400)
    expires_at: float | None = Field(default=None, allow_inf_nan=False)
    fire_count: int = Field(default=0, ge=0)
    last_fired_at: float | None = Field(default=None, allow_inf_nan=False)
    created_at: float = Field(allow_inf_nan=False)
    updated_at: float = Field(allow_inf_nan=False)

    @field_validator("trigger_id")
    @classmethod
    def validate_trigger_id(cls, value: str) -> str:
        """Require a route-safe trigger_id matching TRIGGER_ID_PATTERN."""
        stripped = _strip_non_empty(value, field_name="trigger_id")
        if TRIGGER_ID_PATTERN.fullmatch(stripped) is None:
            msg = "trigger_id must match ^[A-Za-z0-9_-]{1,64}$"
            raise ValueError(msg)
        return stripped

    @field_validator("rule_uid")
    @classmethod
    def validate_rule_uid(cls, value: str) -> str:
        """Require a non-empty immutable rule UID."""
        return _strip_non_empty(value, field_name="rule_uid")

    @field_validator("owner_user_id")
    @classmethod
    def validate_owner_user_id(cls, value: str) -> str:
        """Require a non-empty owner Matrix user ID."""
        return _strip_non_empty(value, field_name="owner_user_id")

    @model_validator(mode="after")
    def validate_origin_target(self) -> ReactiveTriggerRecord:
        """Allow target.thread_id == 'origin' only for same-room room_message triggers."""
        if self.target.thread_id == "origin":
            if self.source.source_type != "room_message":
                msg = "target.thread_id='origin' is only allowed for room_message triggers"
                raise ValueError(msg)
            if self.source.room_id != self.target.room_id:
                msg = "target.thread_id='origin' requires target.room_id to match source.room_id"
                raise ValueError(msg)
        return self


class TriggerEvent(BaseModel):
    """Normalized event snapshot flowing through the reactive trigger pipeline."""

    model_config = ConfigDict(extra="forbid")

    source_type: SourceType
    source_id: str
    kind: str
    event_id: str
    timestamp: float = Field(allow_inf_nan=False)
    room_id: str | None = None
    thread_id: str | None = None
    thread_key: str | None = None
    actor: str | None = None
    title: str | None = None
    summary: str | None = None
    text: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    # Server-owned proof of the YAML verifier used before the event was queued, not a payload field.
    verified_source_kind: Literal["github", "hmac", "ed25519"] | None = None
    # Only denials cross the queue, never a GitHub scope from an observed message.
    denied_capabilities: tuple[str, ...] = ()
    no_tools: bool = False

    @field_validator("thread_key")
    @classmethod
    def validate_thread_key(cls, value: str | None) -> str | None:
        """Normalize blank external thread keys to None."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None


class RoomCursor(BaseModel):
    """Durable journal cursor for a room_message reactive trigger."""

    model_config = ConfigDict(extra="forbid")

    created_ts: int
    logical_event_id: str


class ThreadCheckpoint(BaseModel):
    """Durable state checkpoint for a thread_tag reactive trigger."""

    model_config = ConfigDict(extra="forbid")

    tag_present: bool
    state_event_id: str | None = None
    updated_at: float = Field(allow_inf_nan=False)


class GitHubPRCheckpoint(BaseModel):
    """Durable state checkpoint for a github_pr reactive trigger."""

    model_config = ConfigDict(extra="forbid")
    head_sha: str | None = None
    pr_state: Literal["open", "closed", "merged"] = "open"
    seeded: bool = False
    next_poll_at: float | None = Field(default=None, allow_inf_nan=False)
    consecutive_errors: int = Field(default=0, ge=0)
    active_error_streak_id: str | None = None
    state: dict[str, Any] = Field(default_factory=dict)
    updated_at: float = Field(allow_inf_nan=False)


class ScriptCheckCheckpoint(BaseModel):
    """Durable private checkpoint for a script_check reactive trigger."""

    model_config = ConfigDict(extra="forbid")

    revision: int = Field(default=1, ge=1)
    source_utf8: str
    identity_json: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)
    next_poll_at: float | None = Field(default=None, allow_inf_nan=False)
    consecutive_errors: int = Field(default=0, ge=0)
    auto_wake_count: int = Field(default=0, ge=0)
    last_error_code: str | None = None
    last_error_message: str | None = None
    active_error_streak_id: str | None = None
    last_run_at: float | None = Field(default=None, allow_inf_nan=False)
    updated_at: float = Field(allow_inf_nan=False)


class TriggerHealthNoticeRecord(BaseModel):
    """Durable failure and recovery notices for one polling error streak."""

    model_config = ConfigDict(extra="forbid")

    id: int
    trigger_id: str
    rule_uid: str
    streak_id: str
    error_code: str
    error_message: str | None
    delivery_mode: Literal["passive", "auto_wake", "passive_capped"] = "passive"
    failure_sent_at: float | None
    recovered_at: float | None
    attempt_count: int
    next_retry_at: float | None
    created_at: float
    updated_at: float


class FiringRecord(BaseModel):
    """One durable firing ledger row for a reactive trigger."""

    model_config = ConfigDict(extra="forbid")

    id: int
    trigger_id: str
    rule_uid: str
    dedupe_key: str
    status: FiringStatus
    event: TriggerEvent
    triage_reason: str | None
    matrix_event_id: str | None
    attempt_count: int
    next_retry_at: float | None
    error_message: str | None
    created_at: float
    updated_at: float

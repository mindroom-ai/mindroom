"""Shared model provider and defaults configuration models."""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import PurePath, PureWindowsPath
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictInt,
    field_validator,
    model_serializer,
    model_validator,
)

from mindroom.config.access import InviteAcceptancePolicy, ResponderAccessConfig  # noqa: TC001
from mindroom.config.ai_policy import AITags  # noqa: TC001 - Pydantic needs the runtime type
from mindroom.config.automations import AutomationList  # noqa: TC001
from mindroom.config.cold_cache import ColdCacheConfig  # noqa: TC001
from mindroom.config.judgment import JudgmentAlias, JudgmentThreshold  # noqa: TC001
from mindroom.config.legacy_fields import (
    RETIRED_DEFAULTS_FIELDS,
    RETIRED_IDLE_SWEEP_FIELDS,
    drop_retired_fields,
    reject_legacy_defaults_fields,
    retired_tool_message,
)
from mindroom.config.mid_turn import MidTurnConfig  # noqa: TC001
from mindroom.config.participation import ParticipationConfig  # noqa: TC001
from mindroom.config.room_activity import RoomActivityConfig
from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.tool_aliases import ToolNames, canonical_tool_name
from mindroom.config.validation import (
    CredentialServiceName,
    OptionalNonBlankStr,
    non_empty_stripped,
    validate_history_limit_choice,
    validate_unique_entries,
)
from mindroom.constants import (
    DEFAULT_COMPACTION_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOOL_ARG_VALUE_PREVIEW_CHARS,
    DEFAULT_MAX_TOOL_ARGS_PREVIEW_CHARS,
    DEFAULT_MAX_TOOL_RESULT_DISPLAY_CHARS,
    DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES,
    MAX_TOOL_TRACE_PREVIEW_CHARS,
    ToolTracePreviewLimits,
)
from mindroom.credentials.policy import credential_service_policy
from mindroom.credentials.service_names import validate_service_name
from mindroom.matrix_identifiers import valid_matrix_server_name
from mindroom.model_defaults import OPENAI_EMBEDDING_SMALL, uses_official_codex_endpoint
from mindroom.providers.names import PROVIDER_ROUTES, provider_route
from mindroom.tool_system.worker_routing import WorkerScope  # noqa: TC001

if TYPE_CHECKING:
    from mindroom.config.main import Config

__all__ = [
    "TOOL_PRESETS",
    "BackgroundToolJobsConfig",
    "CoalescingConfig",
    "CompactionConfig",
    "CompactionOverrideConfig",
    "DebugConfig",
    "DefaultsConfig",
    "EffectiveToolConfig",
    "EmbedderConfig",
    "FileAccess",
    "IdleCompactionConfig",
    "IdleCompactionOverrideConfig",
    "ModelConfig",
    "ModelPricing",
    "ModelPricingTier",
    "ModelTable",
    "PromptCacheKeepWarmConfig",
    "PromptCacheKeepWarmOverrideConfig",
    "ReasoningConfig",
    "RouterConfig",
    "StreamingConfig",
    "ToolConfigEntry",
    "ToolDeferMode",
    "ToolTracePreviewConfig",
    "allows_connection_fallback",
    "effective_model_reference",
    "fallback_references",
    "lazy_loading_prohibited_reason",
    "normalize_api_key_setting",
    "reject_unmergeable_spellings",
    "resolve_prompt_cache_keep_warm",
    "split_model_reference",
    "unsupported_level_message",
    "valid_codex_connection",
    "validate_unique_tool_entries",
]

FileAccess = Literal["workspace", "unrestricted"]
ToolDeferMode = Literal["code_mode"] | bool


@dataclass(frozen=True)
class EffectiveToolConfig:
    """Effective authored tool config after defaults and per-agent overrides merge."""

    name: str
    tool_config_overrides: dict[str, object]
    defer: ToolDeferMode = False
    initial: bool = False
    authored_order: int = 0
    authored_name: str | None = None


_LargeMessageStrategy = Literal["sidecar", "split"]
_DEFAULT_DEFAULT_TOOLS = ("scheduler",)
_TOOL_CONFIG_CONTROL_KEYS = frozenset({"defer", "initial"})
# Config-only tool names that expand to their member tools wherever they are authored.
TOOL_PRESETS: dict[str, tuple[str, ...]] = {
    "openclaw_compat": ("shell", "filesystem", "duckduckgo", "website", "browser", "scheduler", "matrix_message"),
}
# Tools that runtime policy injects, so they are never lazy-loading units.
_DEFER_PROHIBITED_CONTROL_TOOLS = frozenset(
    {
        "agent_manager",
        "contacts",
        "delegate",
        "dynamic_tools",
        "self_config",
    },
)


def lazy_loading_prohibited_reason(tool_name: str) -> str | None:
    """Return why an entry for ``tool_name`` may not set defer or initial, or None when it may."""
    if tool_name in TOOL_PRESETS:
        return f"'{tool_name}' is a preset and cannot be deferred; defer/initial are only valid on individual tools."
    if canonical_tool_name(tool_name) in _DEFER_PROHIBITED_CONTROL_TOOLS:
        return (
            f"'{tool_name}' is a control-plane tool and cannot be deferred; "
            "defer/initial are only valid on runtime tools."
        )
    return None


class StreamingConfig(BaseModel):
    """Timing parameters for streaming response edits."""

    model_config = ConfigDict(extra="forbid")

    update_interval: float = Field(
        default=5.0,
        gt=0,
        description="Steady-state seconds between message edits during LLM streaming",
    )
    min_update_interval: float = Field(default=0.5, gt=0, description="Fast edit interval at stream start")
    interval_ramp_seconds: float = Field(
        default=15.0,
        ge=0,
        description="Seconds to ramp from min to steady-state interval (0 disables ramp)",
    )
    max_idle: float = Field(
        default=2.0,
        gt=0,
        description=(
            "Flush buffered streaming text on the next streaming event when no new "
            "deltas have arrived for at least this many seconds (event-driven, not "
            "a background timer)."
        ),
    )
    live_frames: bool = Field(
        default=True,
        description=(
            "Stream live updates as ephemeral frames when the homeserver relays them, "
            "editing the message only every update_interval"
        ),
    )


class CoalescingConfig(BaseModel):
    """Live dispatch coalescing configuration."""

    model_config = ConfigDict(extra="forbid")

    debounce_ms: int = Field(
        default=1000,
        ge=0,
        description=(
            "Sliding window in milliseconds that a live batch ending in unmarked media waits for more "
            "attachments or a trailing caption; batches ending in text dispatch immediately, and events "
            "marked as part of a composer submission wait for its last event instead"
        ),
    )


class ToolTracePreviewConfig(BaseModel):
    """Character limits for redacted tool trace previews, not for tool execution."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    max_arg_value_chars: int = Field(
        default=DEFAULT_MAX_TOOL_ARG_VALUE_PREVIEW_CHARS,
        ge=1,
        # Leave room for the redactor's lookahead when scanning oversized text.
        le=MAX_TOOL_TRACE_PREVIEW_CHARS,
        description="Maximum characters per argument value before fitting the whole argument preview",
    )
    max_args_chars: int = Field(
        default=DEFAULT_MAX_TOOL_ARGS_PREVIEW_CHARS,
        ge=1,
        le=MAX_TOOL_TRACE_PREVIEW_CHARS,
        description="Maximum characters in the whole argument preview per tool call",
    )
    max_result_chars: int = Field(
        default=DEFAULT_MAX_TOOL_RESULT_DISPLAY_CHARS,
        ge=1,
        le=MAX_TOOL_TRACE_PREVIEW_CHARS,
        description="Maximum characters in the result preview per tool call",
    )

    def to_limits(self) -> ToolTracePreviewLimits:
        """Take an immutable snapshot for the trace formatter."""
        return ToolTracePreviewLimits(self.max_arg_value_chars, self.max_args_chars, self.max_result_chars)


class BackgroundToolJobsConfig(BaseModel):
    """Generic execution policy for registered toolkits; its feature switch and exclusions are pinned at startup."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Enable managed tool waits and durable jobs; requires restart.")
    exclude_toolkits: ToolNames = Field(
        default_factory=list,
        description="Registered toolkit names that keep their own waiting behavior; requires restart.",
        json_schema_extra=dashboard_hint(reference="tool"),
    )
    approval_wait_timeout: float | None = Field(
        default=300,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Seconds a reply waits for the approval of a gated call that runs as a job before continuing while the job "
            "waits; null waits until the decision or a newer message."
        ),
    )

    @field_validator("exclude_toolkits")
    @classmethod
    def reject_retired_toolkit_exclusions(cls, names: list[str]) -> list[str]:
        """Reject retired toolkits rather than silently dropping their exclusions."""
        for name in names:
            if name.partition(".")[0] == "dynamic_workflow":
                msg = "'dynamic_workflow' was removed; use 'workflow' to preserve the exclusion or remove the entry."
                raise ValueError(msg)
            if guidance := retired_tool_message(name):
                raise ValueError(guidance)
        return names


_DEBUG_POLICY_GENERATIONS = itertools.count(1)


class DebugConfig(BaseModel):
    """Debug and diagnostic settings."""

    model_config = ConfigDict(extra="forbid")

    log_llm_requests: bool = Field(
        default=False,
        description="Write best-effort JSONL records of provider requests for troubleshooting",
    )
    llm_request_log_dir: str | None = Field(
        default=None,
        description="Directory for LLM request logs; defaults to mindroom_data/logs/llm_requests",
    )
    llm_request_log_retention_days: int = Field(
        default=14,
        ge=0,
        strict=True,
        description=(
            "Days of closed daily LLM request logs to keep; past days are zstd-compressed (.jsonl.zst) "
            "and files older than this many days are deleted (0 keeps compressed closed days indefinitely)"
        ),
    )

    @cached_property
    def llm_request_log_policy_generation(self) -> int:
        """Monotonic generation of this debug config snapshot for request-log retention ordering."""
        return next(_DEBUG_POLICY_GENERATIONS)

    def model_post_init(self, _context: object, /) -> None:
        """Assign the generation at config construction, even when a provider is built later."""
        _ = self.llm_request_log_policy_generation


def _normalize_tool_entry_overrides(
    overrides: object,
    *,
    error_message: str,
) -> dict[str, object]:
    """Normalize one inline tool override mapping."""
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise ValueError(error_message)  # noqa: TRY004 - keep Pydantic validation errors structured
    return dict(overrides)


def _coerce_named_tool_entry(data: dict[object, object]) -> dict[str, object]:
    """Normalize the explicit ``{name: ..., overrides: ...}`` form."""
    normalized = cast("dict[str, object]", dict(data))
    extra_keys = set(normalized) - {"name", "overrides", *_TOOL_CONFIG_CONTROL_KEYS}
    if extra_keys:
        msg = "Tool entries with a name key may only include name, overrides, defer, and initial"
        raise ValueError(msg)
    overrides = _normalize_tool_entry_overrides(
        normalized.get("overrides"),
        error_message="Tool entry overrides must be a mapping",
    )
    misplaced_flags = sorted(set(overrides) & _TOOL_CONFIG_CONTROL_KEYS)
    if misplaced_flags:
        msg = "Tool control flags must be declared at the tool-entry level, not inside overrides: " + ", ".join(
            misplaced_flags,
        )
        raise ValueError(msg)
    normalized["overrides"] = overrides
    return normalized


def _coerce_single_key_tool_entry(data: dict[object, object]) -> dict[str, object]:
    """Normalize the compact single-key YAML form."""
    if len(data) != 1:
        msg = (
            "Tool entries must be either a string name or a single-key mapping like "
            "{shell: {extra_env_passthrough: 'DAWARICH_*'}}"
        )
        raise ValueError(msg)

    name, overrides = next(iter(data.items()))
    if not isinstance(name, str):
        msg = "Tool entry names must be strings"
        raise ValueError(msg)  # noqa: TRY004 - keep Pydantic validation errors structured

    normalized_overrides = _normalize_tool_entry_overrides(
        overrides,
        error_message=f"Tool '{name}' overrides must be a mapping",
    )
    control_flags = {
        key: normalized_overrides.pop(key) for key in tuple(_TOOL_CONFIG_CONTROL_KEYS) if key in normalized_overrides
    }
    return {
        "name": name,
        "overrides": normalized_overrides,
        **control_flags,
    }


class ToolConfigEntry(BaseModel):
    """One authored tool entry with optional inline overrides."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(description="Registered tool name")
    overrides: dict[str, object] = Field(
        default_factory=dict,
        description="Values for the tool's override fields; defaults.tools entries apply them to every agent",
    )
    defer: ToolDeferMode = Field(
        default=False,
        description='Use true for tool search, or "code_mode" to offer the tool only through Code Mode or mindroom-agent',
    )
    initial: bool = Field(
        default=False,
        description="Send a deferred tool as an ordinary tool on every request; requires defer=true",
    )
    # Every name this entry's layer authored it under when one is an alias, so no spelling is read as another's layer.
    _spellings: tuple[str, ...] = PrivateAttr(default=())

    @property
    def spellings(self) -> tuple[str, ...]:
        """Return every name this entry's layer authored it under, which may be aliases of ``name``."""
        return self._spellings or (self.name,)

    @model_validator(mode="before")
    @classmethod
    def coerce_entry(cls, data: object) -> object:
        """Normalize string and single-key YAML forms into the model shape."""
        if isinstance(data, cls):
            return data
        if isinstance(data, str):
            return {"name": data}
        if isinstance(data, dict):
            entry_dict = cast("dict[object, object]", data)
            return (
                _coerce_named_tool_entry(entry_dict)
                if "name" in entry_dict or "overrides" in entry_dict
                else _coerce_single_key_tool_entry(entry_dict)
            )
        msg = "Tool entries must be strings or single-key mappings"
        raise ValueError(msg)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Strip surrounding whitespace and reject empty tool names."""
        return non_empty_stripped(value, field_name="Tool name")

    @model_validator(mode="after")
    def validate_lazy_flags(self) -> Self:
        """Reject flags on non-deferable tools, self-deferral through Code Mode, and initial without defer=true."""
        if self.model_fields_set & _TOOL_CONFIG_CONTROL_KEYS and (reason := lazy_loading_prohibited_reason(self.name)):
            raise ValueError(reason)
        if self.defer == "code_mode" and canonical_tool_name(self.name) == "code_mode":
            msg = "'code_mode' cannot use defer='code_mode'"
            raise ValueError(msg)
        if self.initial and self.defer is not True:
            msg = "Tool entry initial=true requires defer=true"
            raise ValueError(msg)
        return self

    @model_serializer(mode="plain")
    def serialize(self) -> object:
        """Preserve the compact YAML form when no overrides are set."""
        if not self.overrides and not self.defer and not self.initial:
            return self.name
        data = dict(self.overrides)
        if self.defer:
            data["defer"] = self.defer
        if self.initial:
            data["initial"] = self.initial
        return {self.name: data}


def validate_unique_tool_entries(
    tools: list[ToolConfigEntry],
    *,
    scope_name: str,
) -> list[ToolConfigEntry]:
    """Ensure each tool appears once within one scope, with a toolkit's other names read as its registered name."""
    validate_unique_entries([entry.name for entry in tools], field_name=f"{scope_name} tools")
    kept: dict[str, ToolConfigEntry] = {}
    for entry in tools:
        name = canonical_tool_name(entry.name)
        first = kept.get(name)
        if first is not None:
            reject_unmergeable_spellings(first, entry, scope=f"{scope_name} tools")
        spellings = tuple(dict.fromkeys((*(first.spellings if first is not None else ()), *entry.spellings)))
        if spellings == (name,):
            kept[name] = entry
        else:
            merged = (first or entry).model_copy(update={"name": name})
            merged._spellings = spellings
            kept[name] = merged
    return list(kept.values())


def reject_unmergeable_spellings(first: ToolConfigEntry, other: ToolConfigEntry, *, scope: str) -> None:
    """Fail unless two entries naming one toolkit by different names are plain and agree on lazy loading."""
    if first.overrides or other.overrides or (first.defer, first.initial) != (other.defer, other.initial):
        mine, theirs = next((a, b) for a in first.spellings for b in other.spellings if a != b)
        msg = (
            f"{scope} '{mine}' and '{theirs}' both select {first.name}; "
            f"keep one entry named {first.name} and put its settings and lazy-loading flags there"
        )
        raise ValueError(msg)


def _validate_compaction_threshold_choice(
    *,
    threshold_tokens: int | None,
    threshold_percent: float | None,
) -> None:
    if threshold_tokens is not None and threshold_percent is not None:
        msg = "threshold_tokens and threshold_percent are mutually exclusive"
        raise ValueError(msg)


class IdleCompactionOverrideConfig(BaseModel):
    """Optional per-scope overrides for idle compaction."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = Field(default=None, description="Override for idle compaction; explicit null disables it")
    idle_seconds: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Quiet time override in seconds; explicit null schedules before expiry only on routes "
            "with a fixed prompt-cache TTL"
        ),
    )
    threshold_tokens: int | None = Field(default=None, ge=1, description="Idle compaction threshold in tokens")
    threshold_percent: float | None = Field(default=None, gt=0, lt=1, description="Idle threshold as a replay fraction")

    @model_validator(mode="after")
    def validate_threshold_choice(self) -> Self:
        """Ensure only one idle compaction threshold is authored at a time."""
        _validate_compaction_threshold_choice(
            threshold_tokens=self.threshold_tokens,
            threshold_percent=self.threshold_percent,
        )
        return self


class IdleCompactionConfig(BaseModel):
    """Warm-cache idle compaction settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Whether to compact large idle conversations while their prompt cache is still warm",
    )
    idle_seconds: int | None = Field(
        default=None,
        ge=1,
        description="Quiet time in seconds; null schedules before expiry only on routes with a fixed prompt-cache TTL",
    )
    threshold_tokens: int | None = Field(default=None, ge=1, description="Idle compaction threshold in tokens")
    threshold_percent: float | None = Field(default=None, gt=0, lt=1, description="Idle threshold as a replay fraction")

    @model_validator(mode="before")
    @classmethod
    def drop_retired_sweep_fields(cls, data: object) -> object:
        """Accept existing configurations without exposing removed sweep settings."""
        return drop_retired_fields(data, RETIRED_IDLE_SWEEP_FIELDS)

    @model_validator(mode="after")
    def validate_threshold_choice(self) -> Self:
        """Ensure only one idle compaction threshold is authored at a time."""
        _validate_compaction_threshold_choice(
            threshold_tokens=self.threshold_tokens,
            threshold_percent=self.threshold_percent,
        )
        return self


class CompactionOverrideConfig(BaseModel):
    """Optional per-scope overrides for text compaction.

    An authored null clears the value inherited from defaults, except for ``enabled``, where it turns compaction off.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = Field(
        default=None,
        description="Whether to allow automatic text compaction for this history scope",
    )
    threshold_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Soft replay trigger budget in tokens",
    )
    threshold_percent: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Soft replay trigger budget as a fraction of the effective replay window",
    )
    replay_window_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional operational cap for persisted replay and required-compaction planning; compaction summary "
            "input is instead budgeted from the selected compaction model's context window"
        ),
    )
    reserve_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Reserved headroom for output and tool definitions",
    )
    model: str | None = Field(
        default=None,
        description="Optional model config name to use for summary generation",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    timeout_seconds: float | None = Field(
        default=None,
        gt=0,
        description="Maximum seconds allowed for each compaction summary request",
    )
    idle: IdleCompactionOverrideConfig | None = Field(
        default=None,
        description="Idle compaction overrides for this scope; explicit null disables idle compaction",
    )

    @model_validator(mode="after")
    def validate_threshold_choice(self) -> Self:
        """Ensure only one compaction threshold knob is authored at a time."""
        _validate_compaction_threshold_choice(
            threshold_tokens=self.threshold_tokens,
            threshold_percent=self.threshold_percent,
        )
        return self


class CompactionConfig(BaseModel):
    """Concrete text compaction configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description="Whether to allow automatic text compaction for this history scope",
    )
    threshold_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Soft replay trigger budget in tokens "
            "(defaults to 80% of the effective replay window when both thresholds are None)"
        ),
    )
    threshold_percent: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="Soft replay trigger budget as a fraction of the effective replay window",
    )
    replay_window_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional operational cap for persisted replay and required-compaction planning; compaction summary "
            "input is instead budgeted from the selected compaction model's context window"
        ),
    )
    reserve_tokens: int = Field(
        default=16384,
        ge=0,
        description="Reserved headroom for output and tool definitions",
    )
    model: str | None = Field(
        default=None,
        description="Optional model config name to use for summary generation",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    timeout_seconds: float = Field(
        default=DEFAULT_COMPACTION_TIMEOUT_SECONDS,
        gt=0,
        description="Maximum seconds allowed for each compaction summary request",
    )
    idle: IdleCompactionConfig | None = Field(
        default_factory=IdleCompactionConfig,
        description="Idle compaction settings; null disables idle compaction by default",
    )

    @model_validator(mode="after")
    def validate_threshold_choice(self) -> Self:
        """Ensure only one compaction threshold knob is authored at a time."""
        _validate_compaction_threshold_choice(
            threshold_tokens=self.threshold_tokens,
            threshold_percent=self.threshold_percent,
        )
        return self


_KeepWarmMinTokens = Annotated[int, Field(ge=1)]
_KeepWarmMaxPings = Annotated[int, Field(ge=0)]


class PromptCacheKeepWarmConfig(BaseModel):
    """Cost and size limits for refreshing a warm prompt cache in an idle thread."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(default=True, description="Refresh proven warm prompt caches on eligible idle threads")
    min_tokens: _KeepWarmMinTokens = Field(
        default=50_000,
        description="Minimum cached input tokens reported by the last reply",
    )
    max_pings: _KeepWarmMaxPings = Field(
        default=1,
        description="Maximum refresh requests after a reply; zero disables them",
    )


class PromptCacheKeepWarmOverrideConfig(BaseModel):
    """Per-agent or team keep-warm settings; null fields inherit the defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool | None = Field(default=None, description="Override whether to refresh eligible idle prompt caches")
    min_tokens: _KeepWarmMinTokens | None = Field(default=None, description="Override the minimum cached input tokens")
    max_pings: _KeepWarmMaxPings | None = Field(
        default=None,
        description="Override the maximum refresh requests per reply",
    )


def resolve_prompt_cache_keep_warm(config: Config, entity_name: str) -> PromptCacheKeepWarmConfig:
    """Apply only the fields authored on the agent or team over the default keep-warm policy."""
    defaults = config.defaults.prompt_cache_keep_warm
    entity = config.agents.get(entity_name) or config.teams.get(entity_name)
    override = entity.prompt_cache_keep_warm if entity is not None else None
    return defaults if override is None else defaults.model_copy(update=override.model_dump(exclude_none=True))


class DefaultsConfig(BaseModel):
    """Default configuration values for agents."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    tools: list[ToolConfigEntry] = Field(
        default_factory=lambda: [ToolConfigEntry(name=name) for name in _DEFAULT_DEFAULT_TOOLS],
        description="Tool entries automatically added to every agent, with optional inline overrides",
        json_schema_extra=dashboard_hint(reference="tool"),
    )
    markdown: bool = Field(
        default=True,
        description="Default for whether system prompts tell agents and team leaders their replies are shown as Markdown",
    )
    enable_streaming: bool = Field(
        default=True,
        description="Enable streaming responses via progressive message edits",
    )
    large_message_strategy: _LargeMessageStrategy = Field(
        default="sidecar",
        description=(
            "How to deliver oversized text responses: 'sidecar' uploads the full content as an "
            "attachment behind a preview event; 'split' sends the full text as lossless segmented messages"
        ),
    )
    coalescing: CoalescingConfig = Field(
        default_factory=CoalescingConfig,
        description="Live message coalescing settings for rapid same-sender turns",
    )
    show_stop_button: bool = Field(default=True, description="Whether to automatically show stop button on messages")
    room_activity: RoomActivityConfig = Field(
        default_factory=RoomActivityConfig,
        description="Opt-in note in thread replies listing the room's other threads with new messages",
    )
    max_consecutive_agent_replies: int = Field(
        default=50,
        ge=1,
        description=(
            "Most consecutive agent or team messages in one conversation before mentions in them stop waking "
            "other agents and teams; a message from a person resets the count"
        ),
    )
    knowledge_graph: bool = Field(default=False, description="Default knowledge graph setting")
    knowledge_graph_edits: bool = Field(default=True, description="Default knowledge graph edits setting")
    participation: ParticipationConfig | None = Field(
        default=None,
        description="Default adaptive participation settings for all agents",
    )
    mid_turn: MidTurnConfig | None = Field(
        default=None,
        description="Default judgments for messages queued during any agent response",
    )
    prompt_cache_keep_warm: PromptCacheKeepWarmConfig = Field(
        default_factory=PromptCacheKeepWarmConfig,
        description="Refresh large prompt caches on supported idle threads",
    )
    cold_cache: ColdCacheConfig | None = Field(
        default=None,
        description="Default cold-cache switches for agents with a compatible cheap model",
    )
    cheap_model: str | None = Field(
        default=None,
        description="Cheaper model key for agents without their own cheap_model, used by cold_cache",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    compaction: CompactionConfig | None = Field(
        default_factory=CompactionConfig,
        description="Default text compaction policy; null or enabled=false disables automatic compaction",
    )
    num_history_runs: int | None = Field(
        default=None,
        ge=1,
        description="Default number of prior runs to include as history context (None = all)",
    )
    num_history_messages: int | None = Field(
        default=None,
        ge=1,
        description="Default max messages from history (mutually exclusive with num_history_runs)",
    )
    max_tool_calls_from_history: int | None = Field(
        default=None,
        ge=0,
        description="Max tool call messages replayed from history (None = no limit)",
    )
    max_tool_calls_per_turn: int = Field(
        default=1000,
        ge=1,
        description=(
            "Maximum tool calls one agent or team turn may execute; further calls return a tool error, "
            "and the turn ends with its text so far after this many plus two model requests"
        ),
    )
    max_automatic_wakes: int = Field(
        default=10,
        ge=0,
        strict=True,
        description="Automatic goal wakes allowed per explicit start or resume",
    )
    max_model_calls_per_turn: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description="Maximum logical model requests started by one agent or team leader per turn (None = unlimited)",
    )
    show_tool_calls: bool = Field(
        default=True,
        description="Whether to show tool call details inline in responses",
    )
    tool_trace_preview: ToolTracePreviewConfig = Field(
        default_factory=ToolTracePreviewConfig,
        description="Character limits for redacted tool call previews in responses",
    )
    show_reasoning: bool = Field(
        default=True,
        description="Whether streamed replies show the model's reasoning to the room",
    )
    file_access: FileAccess = Field(
        default="workspace",
        description=(
            "Where in-process path-taking tools (filesystem, attachments, matrix_message, gmail, google_drive, browser) "
            "may read and write files: workspace confines them to the agent workspace and its attachments, "
            "unrestricted allows any path their process can reach. Code-execution tools such as shell "
            "are always unrestricted; isolate them with worker_tools"
        ),
    )
    worker_tools: ToolNames | None = Field(
        default=None,
        description="Tool names to route through scoped workers by default (None = use the built-in default routing policy)",
        json_schema_extra=dashboard_hint(reference="tool"),
    )
    worker_scope: WorkerScope | None = Field(
        default=None,
        description="Default worker runtime reuse mode for routed tools: shared, user, or user_agent. user reuses one runtime per requester across agents and is not an agent-level filesystem isolation boundary",
    )
    allow_shell_without_worker: bool = Field(
        default=False,
        description=(
            "Whether the shell tool may run commands in MindRoom's own process when an agent's shell calls "
            "do not run in a worker; off refuses each such call"
        ),
    )
    worker_grantable_credentials: list[str] | None = Field(
        default=None,
        description=(
            "Credential service names to make available inside isolated workers "
            "(None = deny by default). Use built-in names such as openai, anthropic, "
            "google, github_private, and ollama, or custom shared "
            "credential service names saved through the dashboard or API. This setting "
            "only affects tools that actually run inside isolated workers. It never "
            "injects provider env vars such as OPENAI_API_KEY. For worker-routed tools, "
            "it only controls which shared credentials MindRoom may load inside isolated "
            "workers, and it does "
            "not affect local shared-only integrations such as homeassistant because "
            "those stay in the main runtime. "
            "Google OAuth client config, Google OAuth tokens, and google_vertex_adc are "
            "intentionally unsupported in isolated workers and must stay in the main runtime."
        ),
    )
    allow_self_config: bool = Field(
        default=False,
        description="Default setting for allowing agents to modify their own configuration",
    )
    desktop_pairing: Literal["self_service", "explicit_only", "disabled"] = Field(
        default="self_service",
        description=(
            "Desktop pairing policy for agents: 'self_service' lets requesters pair any concrete agent and "
            "activates the desktop tool only for paired requesters, 'explicit_only' requires agents to declare "
            "the desktop tool, and 'disabled' disables desktop pairing for all agents"
        ),
    )
    max_preload_file_chars: int = Field(
        default=30000,
        ge=1,
        # The limit's next character must fit the 1 MiB read of a file even at 4 bytes a character.
        le=200_000,
        description=(
            "Characters of each file inlined into the system prompt, context files and MEMORY.md alike; "
            "a longer file keeps its first whole lines within this limit"
        ),
    )
    automations: AutomationList = Field(
        default_factory=list,
        description="Automations, built-in such as prompt_curation or from a plugin, for agents that do not list their own",
    )
    tool_output_auto_save_threshold_bytes: int = Field(
        default=DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES,
        ge=1,
        description=(
            "Supported tool outputs larger than this many bytes are automatically saved to the agent workspace "
            "and replaced with a compact receipt in the model-visible tool result"
        ),
    )
    streaming: StreamingConfig = Field(
        default_factory=StreamingConfig,
        description="Streaming response timing parameters",
    )
    thread_summary_passive: bool = Field(
        default=False,
        description=(
            "Automatically title Matrix threads (m.thread) in joined rooms even when no agent responds, "
            "handled by the room steward."
        ),
    )
    thread_summary_model: str | None = Field(
        default=None,
        description="Model config name for generating thread summaries (e.g., 'haiku'). Uses 'default' if not set.",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    composer_edit_model: str | None = Field(
        default=None,
        description="Model alias for in-composer AI text fixes and quick rewrites (falls back to 'default')",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    thread_summary_temperature: float | None = Field(
        default=0.2,
        description=(
            "Temperature override for automatic thread summaries. "
            "Set to null to omit temperature and use provider defaults. "
            "MindRoom always uses provider temperature defaults for OpenAI GPT-5 and later, Vertex Claude, "
            "Claude Opus 4.7 and later, Mythos Preview, Claude 5 and later, and direct Gemini 3.6 and later, "
            "plus Gemini 3.5 Flash-Lite."
        ),
    )
    thread_summary_first_threshold: int = Field(
        default=1,
        ge=1,
        description="Message count required before the first automatic thread summary is generated.",
    )
    thread_summary_subsequent_interval: int = Field(
        default=4,
        ge=1,
        description=(
            "Additional messages required after the first automatic thread summary before the final "
            "automatic title check and initial tagging pass."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def reject_legacy_defaults_fields(cls, data: object) -> object:
        """Drop retired fields that changed nothing, and reject removed legacy fields to prevent silent misconfiguration."""
        return reject_legacy_defaults_fields(drop_retired_fields(data, RETIRED_DEFAULTS_FIELDS))

    @model_validator(mode="after")
    def _check_history_config(self) -> Self:
        validate_history_limit_choice(
            num_history_runs=self.num_history_runs,
            num_history_messages=self.num_history_messages,
        )
        return self

    @property
    def tool_names(self) -> list[str]:
        """Return default tool names without inline override details."""
        return [entry.name for entry in self.tools]

    @field_validator("tools")
    @classmethod
    def validate_unique_tools(cls, tools: list[ToolConfigEntry]) -> list[ToolConfigEntry]:
        """Ensure each default tool appears at most once."""
        validated = validate_unique_tool_entries(tools, scope_name="default")
        lazy_entries = [entry.name for entry in validated if entry.model_fields_set & _TOOL_CONFIG_CONTROL_KEYS]
        if lazy_entries:
            msg = "defaults.tools does not support defer or initial flags: " + ", ".join(lazy_entries)
            raise ValueError(msg)
        return validated

    @field_validator("worker_grantable_credentials")
    @classmethod
    def validate_worker_grantable_credentials(
        cls,
        services: list[str] | None,
    ) -> list[str] | None:
        """Normalize configured worker-grantable credential service names."""
        if services is None:
            return None
        normalized_services = [validate_service_name(service) for service in services]
        unsupported_services = sorted(
            {service for service in normalized_services if not credential_service_policy(service, None).grantable},
        )
        if unsupported_services:
            msg = (
                "worker_grantable_credentials does not support "
                f"{', '.join(unsupported_services)}. These credentials must stay in the main runtime, "
                "not isolated workers."
            )
            raise ValueError(msg)
        return normalized_services


class EmbedderConfig(BaseModel):
    """Configuration for memory embedder."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default=OPENAI_EMBEDDING_SMALL, description="Model name for embeddings")
    credentials_service: CredentialServiceName | None = Field(
        default=None,
        description=(
            "Optional credential service used only by this embedder, for the openai provider. When omitted, legacy "
            "resolution checks the dedicated 'embedder' service and then the provider credential"
        ),
    )
    api_key: str | None = Field(
        default=None,
        description=(
            "Explicit embedder API key for the openai provider. Highest priority, above credentials_service and the "
            "legacy dedicated embedder-to-openai fallback"
        ),
        json_schema_extra=dashboard_hint(secret=True),
    )
    host: OptionalNonBlankStr = Field(
        default=None,
        description="Host URL for self-hosted models (Ollama, llama.cpp, etc.)",
    )
    dimensions: int | None = Field(
        default=None,
        ge=1,
        description="Optional embedding dimension override for OpenAI-compatible providers and vertex_ai",
    )
    query_prefix: str | None = Field(
        default=None,
        description=(
            "Text prepended to search queries for OpenAI-compatible providers and vertex_ai, for models that expect a "
            "query prompt (EmbeddingGemma 2: 'task: search result | query: ')"
        ),
    )
    document_prefix: str | None = Field(
        default=None,
        description=(
            "Text prepended to indexed documents for OpenAI-compatible providers and vertex_ai, for models that expect "
            "a document prompt (EmbeddingGemma 2: 'title: none | text: ')"
        ),
    )


def normalize_api_key_setting(settings: dict[str, Any], field_name: str) -> dict[str, Any]:
    """Return settings with a trimmed string ``api_key``, dropped when null or blank; reject non-strings."""
    if "api_key" not in settings:
        return settings
    normalized = dict(settings)
    api_key = normalized.pop("api_key")
    if api_key is not None and not isinstance(api_key, str):
        msg = f"{field_name} must be a string"
        raise ValueError(msg)
    if api_key and api_key.strip():
        normalized["api_key"] = api_key.strip()
    return normalized


def _is_blank(value: object) -> bool:
    """Return whether ``value`` is null or a string of only whitespace."""
    return value is None or (isinstance(value, str) and not value.strip())


def _endpoint_settings(settings: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    """Return ``settings`` without a null or blank endpoint, project, or region key; reject a non-string ``base_url``."""
    endpoint = settings.get("base_url")
    if endpoint is not None and not isinstance(endpoint, str):
        msg = f"{field_name}.base_url must be a string, not {type(endpoint).__name__}"
        raise ValueError(msg)
    return {
        key: item
        for key, item in settings.items()
        if key not in {"base_url", "project_id", "region", "location", "aws_region"} or not _is_blank(item)
    }


class _TokenRates(BaseModel):
    """Provider prices in USD per million tokens."""

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0, allow_inf_nan=False, description="USD per million uncached input tokens")
    output: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="USD per million output tokens, including reasoning tokens",
    )
    cache_read: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="USD per million cache-read input tokens; unset uses the input price",
    )
    cache_write: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="USD per million cache-write input tokens; unset uses the input price",
    )

    @property
    def cache_read_price(self) -> float:
        """Return the cache-read price, charging the input price when none is set."""
        return self.input if self.cache_read is None else self.cache_read

    @property
    def cache_write_price(self) -> float:
        """Return the cache-write price, charging the input price when none is set."""
        return self.input if self.cache_write is None else self.cache_write


class ModelPricingTier(_TokenRates):
    """Whole-request rates above an exclusive prompt token threshold."""

    above_input_tokens: StrictInt = Field(
        gt=0,
        description="Apply above this many prompt tokens, including cached input",
    )


class ModelPricing(_TokenRates):
    """Provider prices in USD per million tokens."""

    tiers: list[ModelPricingTier] = Field(
        default_factory=list,
        description="Optional whole-request long-context prices",
    )

    @model_validator(mode="after")
    def _validate_tiers(self) -> Self:
        if len({tier.above_input_tokens for tier in self.tiers}) != len(self.tiers):
            msg = "pricing.tiers must not repeat an above_input_tokens threshold"
            raise ValueError(msg)
        for tier in self.tiers:
            for field in ("cache_read", "cache_write"):
                if getattr(self, field) is not None and getattr(tier, field) is None:
                    msg = f"pricing tier above {tier.above_input_tokens} must set {field} when base pricing sets it"
                    raise ValueError(msg)
        self.tiers = sorted(self.tiers, key=lambda tier: tier.above_input_tokens)
        return self

    def active_tier_for_input_tokens(self, total_input_tokens: int) -> ModelPricingTier | None:
        """Return the tier with the highest threshold strictly exceeded, if any."""
        return next((tier for tier in reversed(self.tiers) if total_input_tokens > tier.above_input_tokens), None)

    def rates_for_input_tokens(self, total_input_tokens: int) -> _TokenRates:
        """Return rates for the entire request, using base rates when no tier applies."""
        return self.active_tier_for_input_tokens(total_input_tokens) or self

    @property
    def first_tier_tokens(self) -> int | None:
        """Return the highest prompt size that is still charged at base rates, if tiered."""
        return self.tiers[0].above_input_tokens if self.tiers else None


_ReasoningLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]


class ReasoningConfig(BaseModel):
    """The reasoning levels one model offers and the level its plain name runs at."""

    model_config = ConfigDict(extra="forbid")

    levels: list[_ReasoningLevel] = Field(
        min_length=1,
        description="Levels clients offer for this model, in order; `name@level` runs the model at one of them",
    )
    default: _ReasoningLevel = Field(description="Level the plain model name runs at; one of levels")

    @field_validator("levels", "default", mode="before")
    @classmethod
    def _reject_bare_yaml_off(cls, value: object) -> object:
        """Explain the ``false`` YAML reads from a bare ``off``, which the level words would only call invalid."""
        if value is False or (isinstance(value, list) and any(level is False for level in value)):
            msg = 'YAML reads a bare off as false; write "off" in quotes'
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_levels(self) -> Self:
        if len(set(self.levels)) != len(self.levels):
            msg = "reasoning.levels must not repeat a level"
            raise ValueError(msg)
        if self.default not in self.levels:
            msg = f"reasoning.default {self.default!r} must be one of reasoning.levels"
            raise ValueError(msg)
        return self

    def describe(self) -> str:
        """Return the levels and the default for model listings."""
        return f"levels: {', '.join(self.levels)}; default {self.default}"


class ModelConfig(BaseModel):
    """Configuration for an AI model."""

    model_config = ConfigDict(extra="forbid")

    tags: AITags = Field(default_factory=list, description="AI policy tags for this model destination")
    provider: str = Field(
        description="Model provider (openai, anthropic, vertexai_claude, ollama, etc)",
    )
    id: str = Field(description="Model ID specific to the provider")
    display_name: OptionalNonBlankStr = Field(default=None, description="Friendly model name shown in clients")
    icon: str | None = Field(default=None, description="Config-relative image path or Matrix mxc URI")
    api: Literal["responses", "chat_completions"] | None = Field(
        default=None,
        description=(
            "API transport for openai or openrouter; unset selects automatically for openai and uses "
            "Chat Completions for openrouter"
        ),
    )
    host: str | None = Field(default=None, description="Optional host URL (e.g., for Ollama)")
    api_key: OptionalNonBlankStr = Field(
        default=None,
        description="Optional model-specific API key used instead of the provider's shared key",
        json_schema_extra=dashboard_hint(secret=True),
    )
    extra_kwargs: dict[str, Any] | None = Field(
        default=None,
        description="Additional provider-specific parameters the model's provider accepts; config load rejects any other key; may include api_key",
        json_schema_extra=dashboard_hint(secret=True),
    )
    context_window: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Actual provider context window size in tokens. MindRoom uses it for compaction summary input and as "
            "the default replay-planning window unless compaction.replay_window_tokens sets a smaller replay cap. "
            "An explicit compaction.model also needs its own context_window for "
            "summary generation. "
            "With compaction enabled, every model request of a reply is also checked against it, and the reply "
            "compacts when its next request would not fit"
        ),
    )
    stream_idle_timeout_seconds: float | None = Field(
        default=None,
        ge=0,
        description=(
            "Seconds a streamed model request may go without a provider event before MindRoom treats it as "
            "stalled and retries once if nothing was streamed yet; unset uses 300 for hosted providers on their "
            "built-in endpoint and no limit for ollama, llama_cpp, or a configured endpoint; 0 disables the limit"
        ),
    )
    pricing: ModelPricing | None = Field(
        default=None,
        description="Provider prices in USD per million tokens, used to measure spend against budgets",
    )
    reasoning: ReasoningConfig | None = Field(
        default=None,
        description=(
            "Reasoning levels this model offers; its provider's reasoning key in extra_kwargs then follows the level"
        ),
    )
    fallbacks: list[str] = Field(
        default_factory=list,
        description=(
            "Names of other configured models to answer with, in order, when this model's provider cannot serve a "
            "request: a safeguard refusal, a quota or usage limit, an outage after automatic retries, or missing or rejected credentials"
        ),
    )

    @field_validator("provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        """Reject a provider no route serves, so a misspelling fails config load instead of the model's first build."""
        if provider_route(value) not in PROVIDER_ROUTES:
            msg = f"Unknown provider '{value}': use one of {', '.join(sorted(PROVIDER_ROUTES))}"
            raise ValueError(msg)
        return value

    @field_validator("extra_kwargs")
    @classmethod
    def _normalize_extra_kwargs_api_key(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Trim ``extra_kwargs.api_key`` like ``api_key`` and drop it when null or blank."""
        return None if value is None else normalize_api_key_setting(value, "extra_kwargs.api_key")

    @field_validator("extra_kwargs")
    @classmethod
    def _validate_client_settings(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Drop a null or blank endpoint, project, or region key; reject a wrongly typed ``client_params`` or ``base_url``.

        The providers that accept these keys pass ``client_params`` to their API client.
        A dropped key sets nothing on any route, so the runtime env fills it where a route reads one.
        """
        if value is None:
            return None
        client_params = value.get("client_params")
        if client_params is not None and not isinstance(client_params, Mapping):
            msg = f"extra_kwargs.client_params must be a mapping, not {type(client_params).__name__}"
            raise ValueError(msg)
        endpoint_params = _endpoint_settings(client_params or {}, "extra_kwargs.client_params")
        settings = _endpoint_settings(value, "extra_kwargs")
        if client_params:
            settings["client_params"] = endpoint_params
        return settings

    @field_validator("icon")
    @classmethod
    def _normalize_icon(cls, value: str | None) -> str | None:
        """Accept config-relative paths and complete Matrix content URIs."""
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            return None

        try:
            parsed = urlsplit(normalized)
            parsed_port = parsed.port
        except ValueError as exc:
            msg = "Model icon must be a config-relative path or Matrix mxc URI"
            raise ValueError(msg) from exc

        if parsed.scheme:
            valid_mxc = (
                parsed.scheme.lower() == "mxc"
                and bool(parsed.netloc)
                and bool(parsed.hostname)
                and parsed.username is None
                and parsed.password is None
                and not (parsed_port is None and ":" in parsed.netloc.rsplit("]", maxsplit=1)[-1])
                and valid_matrix_server_name(parsed.netloc)
                and parsed.path.startswith("/")
                and parsed.path.count("/") == 1
                and len(parsed.path) > 1
                and not parsed.query
                and not parsed.fragment
                and not any(character.isspace() for character in normalized)
            )
            if not valid_mxc:
                msg = "Model icon must be a config-relative path or Matrix mxc URI"
                raise ValueError(msg)
            return f"mxc{normalized[3:]}"

        windows_path = PureWindowsPath(normalized)
        if PurePath(normalized).is_absolute() or windows_path.is_absolute() or bool(windows_path.root):
            msg = "Model icon filesystem path must be relative to the config file"
            raise ValueError(msg)
        return normalized

    @model_validator(mode="after")
    def _validate_api_provider(self) -> Self:
        if self.api is not None and provider_route(self.provider) not in {"openai", "openrouter"}:
            msg = "Model api is only supported for providers: openai, openrouter"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_single_api_key(self) -> Self:
        if self.api_key is not None and "api_key" in (self.extra_kwargs or {}):
            msg = "Set the model API key in either api_key or extra_kwargs.api_key, not both"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_codex_connection(self) -> Self:
        extra = self.extra_kwargs or {}
        if "connection" not in extra:
            return self
        if not valid_codex_connection(extra["connection"]):
            msg = (
                "extra_kwargs.connection must be a lowercase slug (1 to 32 characters; default and shared are reserved)"
            )
            raise ValueError(msg)
        if provider_route(self.provider) != "codex" or extra.get("auth_scope") != "user":
            msg = 'extra_kwargs.connection requires Codex auth_scope "user"'
            raise ValueError(msg)
        if (
            self.host is not None
            or self.configured_api_key() is not None
            or (extra.get("client_params") or {}).get("api_key") is not None
        ):
            msg = "A named Codex connection cannot be combined with a host or API key"
            raise ValueError(msg)
        return self

    @property
    def codex_connection(self) -> str | None:
        """The named personal slot, or None for the unnamed credential route."""
        return (self.extra_kwargs or {}).get("connection")

    @model_validator(mode="after")
    def _validate_included_usage_guard(self) -> Self:
        extra = self.extra_kwargs or {}
        if "require_included_usage" not in extra:
            return self
        guard = extra["require_included_usage"]
        if not isinstance(guard, bool):
            msg = "extra_kwargs.require_included_usage must be a boolean"
            raise ValueError(msg)  # noqa: TRY004 - Pydantic reports ValueError as a validation error.
        if provider_route(self.provider) != "codex":
            msg = "extra_kwargs.require_included_usage is only supported for Codex models"
            raise ValueError(msg)
        if not guard:
            return self
        if (
            self.codex_connection is None
            or not uses_official_codex_endpoint(extra)
            or extra.get("codex_home") is not None
        ):
            msg = "extra_kwargs.require_included_usage requires a named Codex connection on the official endpoint without codex_home"
            raise ValueError(msg)
        if self.fallbacks:
            msg = "A Codex model that requires included usage cannot configure fallbacks"
            raise ValueError(msg)
        return self

    @property
    def requires_included_usage(self) -> bool:
        """Whether this Codex model may send only when its included allowance is verified."""
        return (self.extra_kwargs or {}).get("require_included_usage") is True

    def configured_destination(self) -> tuple[object, ...]:
        """Return the settings that identify this provider destination, excluding metadata and fallbacks."""
        return self.provider, self.id, self.api, self.host, self.api_key, self.extra_kwargs

    def configured_api_key(self) -> str | None:
        """Return the key set through ``api_key`` or ``extra_kwargs.api_key``, if any."""
        return self.api_key or (self.extra_kwargs or {}).get("api_key")

    def at_level(self, level: _ReasoningLevel) -> ModelConfig:
        """Return this model running at ``level``, named ``"<display name> (<level>)"``."""
        assert self.reasoning is not None
        return self.model_copy(
            update={
                "reasoning": self.reasoning.model_copy(update={"default": level}),
                "display_name": f"{self.display_name} ({level})" if self.display_name else None,
            },
        )


def split_model_reference(reference: str) -> tuple[str, str | None]:
    """Split a model reference ``name@level`` into the model name and the level, which is None without ``@``."""
    name, separator, level = reference.partition("@")
    return name, level if separator else None


def effective_model_reference(models: Mapping[str, ModelConfig], reference: str) -> tuple[str, str | None]:
    """Treat a bare alias as that alias at its default reasoning level."""
    name, level = split_model_reference(reference)
    if level is None and (model := models.get(name)) is not None and model.reasoning is not None:
        level = model.reasoning.default
    return name, level


def valid_codex_connection(value: object) -> bool:
    """Recognize a filesystem-safe named slot, excluding the implicit and shared slots."""
    return (
        isinstance(value, str)
        and value not in {"default", "shared"}
        and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", value) is not None
    )


def allows_connection_fallback(primary: ModelConfig, candidate: ModelConfig) -> bool:
    """Keep named login routes scoped to their connection, with no substitution for guarded models."""
    if primary.requires_included_usage:
        return False
    if provider_route(candidate.provider) != "codex":
        return True
    return primary.codex_connection == candidate.codex_connection


def _fallback_order(models: Mapping[str, ModelConfig], name: str) -> list[str]:
    """Return the models ``name`` falls back to, in order: each fallback followed by its own chain, once each."""
    order: list[str] = []

    def visit(current: str) -> None:
        for fallback in models[current].fallbacks:
            if (
                fallback != name
                and fallback not in order
                and allows_connection_fallback(models[name], models[fallback])
            ):
                order.append(fallback)
                visit(fallback)

    visit(name)
    return order


def fallback_references(models: Mapping[str, ModelConfig], reference: str) -> list[str]:
    """Use the primary's reasoning level on each fallback that offers it."""
    name, level = split_model_reference(reference)
    fallbacks = _fallback_order(models, name)
    if level is None:
        return fallbacks
    return [ref if (ref := f"{fallback}@{level}") in models else fallback for fallback in fallbacks]


def unsupported_level_message(models: Mapping[str, ModelConfig], reference: object) -> str | None:
    """Describe why ``name@level`` is rejected when ``name`` exists but ``level`` is not one of its levels."""
    if not isinstance(reference, str):
        return None
    name, level = split_model_reference(reference)
    if level is None or (model := models.get(name)) is None:
        return None
    if model.reasoning is not None and level in model.reasoning.levels:
        return None
    supported = ", ".join(model.reasoning.levels) if model.reasoning else "none"
    return f"unsupported level {level!r} for {name}; supported: {supported}"


class ModelTable(dict[str, ModelConfig]):
    """The configured models by name; a reference ``name@level`` also finds the model at one of its levels.

    Iteration, ``len``, and serialization see only the configured names, so listings and saved config never show
    a level.
    """

    def _at_level(self, reference: object) -> ModelConfig | None:
        """Return the model a ``name@level`` reference names, or None for any other key."""
        if not isinstance(reference, str):
            return None
        name, level = split_model_reference(reference)
        model = super().get(name)
        if level is None or model is None or model.reasoning is None or level not in model.reasoning.levels:
            return None
        return model if level == model.reasoning.default else model.at_level(level)

    def __contains__(self, reference: object) -> bool:
        """Return whether ``reference`` names a configured model or one of its levels."""
        return super().__contains__(reference) or self._at_level(reference) is not None

    def __getitem__(self, reference: str) -> ModelConfig:
        """Return the model ``reference`` names, at its level for ``name@level``."""
        model = self._at_level(reference)
        return super().__getitem__(reference) if model is None else model

    def get(self, reference: str, default: ModelConfig | None = None) -> ModelConfig | None:  # ty: ignore[incompatible-method-override]
        """Return the model ``reference`` names, at its level for ``name@level``, or ``default``."""
        model = self._at_level(reference)
        return super().get(reference, default) if model is None else model


class RouterConfig(BaseModel):
    """Configuration for routing and for the MindRoom owner account."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(
        default="default",
        description="Model to use for routing decisions",
        json_schema_extra=dashboard_hint(reference="model"),
    )
    judgment: JudgmentAlias | None = Field(
        default=None,
        description="Judgment alias for responder and team-mode selection; unset inherits judgments.default",
        json_schema_extra=dashboard_hint(reference="judgment_or_disabled"),
    )
    threshold: JudgmentThreshold = Field(
        default=0.65,
        description="Minimum probability to accept the routing judgment (ignored by LLM judgments)",
    )
    # LEGACY_COMPAT: `router.accept_invites` in a config file.
    # Legacy format: `accept_invites: true|false|[patterns]` under `router:`, which chose the invites the router took.
    # Last legacy release: every release before the router-free change ships, v2026.11.459 the newest when written,
    #   honors it; replacement: unreleased, the owner account accepts no invites, so nothing replaces the field.
    # Handling: the field still validates so such configs load; a set value logs one deprecation warning at load
    #   and on reload (`orchestration/config_warnings.py`) and changes nothing.
    # Coverage: tests/test_access_schema.py::test_accept_invites_loads_with_deprecation_warning
    accept_invites: InviteAcceptancePolicy | None = Field(
        default=None,
        description="Deprecated and ignored: the MindRoom owner account accepts no room invites",
    )
    access: ResponderAccessConfig | None = Field(
        default=None,
        description="Optional membership-based conversation access policy",
    )

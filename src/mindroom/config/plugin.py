"""Plugin configuration models."""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mindroom.config.schema_hints import dashboard_hint
from mindroom.config.validation import non_empty_stripped

if TYPE_CHECKING:
    from collections.abc import Hashable

__all__ = ["HookOverrideConfig", "PluginEntryConfig"]


def _settings_key(value: object) -> tuple[type, Hashable]:
    """Freeze config values by type, ignoring mapping order but not sequence order."""
    kind = type(value)
    if type(value) is dict:
        return kind, frozenset((_settings_key(key), _settings_key(item)) for key, item in value.items())
    if type(value) is list or type(value) is tuple:
        return kind, tuple(_settings_key(item) for item in value)
    if type(value) is set or type(value) is frozenset:
        return kind, frozenset(_settings_key(item) for item in value)
    if type(value) is float:
        # Unlike float equality, this preserves signed zero and keys repeated YAML NaNs consistently.
        return kind, value.hex()
    if type(value) is datetime:
        # Equal instants may have different local times or time zones.
        return kind, (value.isoformat(), value.fold, value.tzname())
    if value is None or type(value) in {bool, int, str, bytes, date}:
        return kind, cast("Hashable", value)
    msg = "Plugin settings contain a value outside the supported config types"
    raise TypeError(msg)


class HookOverrideConfig(BaseModel):
    """Per-hook deployer override configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True, description="Run this hook; false disables it without removing the plugin")
    priority: int | None = Field(default=None, description="Override the hook's default execution priority")
    timeout_ms: int | None = Field(default=None, description="Override the hook's default timeout in milliseconds")


class PluginEntryConfig(BaseModel):
    """Normalized plugin entry from the root config."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Plugin directory, config-relative path, or Python package spec")
    enabled: bool = Field(default=True, description="Load the plugin; false disables it without removing the entry")
    required: bool = Field(
        default=False,
        description="Fail startup, and refuse a reload, when this plugin does not load, instead of running without it",
    )
    settings: dict[str, Any] = Field(
        default_factory=dict,
        description="Free-form settings passed to the plugin at load time; may include credentials",
        json_schema_extra=dashboard_hint(secret=True),
    )
    hooks: dict[str, HookOverrideConfig] = Field(
        default_factory=dict,
        description="Per-hook overrides keyed by hook function name",
    )

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        """Reject empty plugin paths after trimming whitespace."""
        return non_empty_stripped(value, field_name="Plugin path")

    def hook_inputs_key(self) -> Hashable | None:
        """Return a type-preserving key for hook inputs, or None for unsupported in-process settings."""
        try:
            overrides = {name: override.model_dump() for name, override in self.hooks.items()}
            return _settings_key((self.settings, overrides))
        except (TypeError, RecursionError):
            return None

    def reload_state(self) -> tuple[str, bool, bool, object]:
        """Compare the full entry during reload using the same typed inputs the hook cache uses."""
        key = self.hook_inputs_key()
        return self.path, self.enabled, self.required, key if key is not None else (self.settings, self.hooks)

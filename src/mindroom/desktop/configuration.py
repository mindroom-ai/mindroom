"""Validation helpers for one cloud-side Desktop target configuration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from mindroom.config.personal_agents import PersonalAgentRoster, read_personal_agent_roster_file
from mindroom.desktop.protocol import MAX_COMMAND_TTL_MS
from mindroom.matrix.device_identity import PinnedMatrixDevice

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

DESKTOP_IDENTITY_FIELDS = frozenset({"device_user_id", "device_id", "device_ed25519"})


class DesktopConfigurationStatus(str, Enum):
    """Runtime readiness for one scoped Desktop configuration document."""

    READY = "ready"
    SETUP_REQUIRED = "setup_required"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class DesktopConfigurationState:
    """Validated Desktop target state without exposing stored values in errors."""

    status: DesktopConfigurationStatus
    missing_fields: tuple[str, ...] = ()
    error: str | None = None
    target: PinnedMatrixDevice | None = None
    timeout_seconds: float = 30.0


def desktop_configuration_state(credentials: dict[str, Any] | None) -> DesktopConfigurationState:
    """Return a fail-closed readiness state for one stored Desktop document."""
    values = credentials or {}
    timeout_value = values.get("timeout_seconds", 30.0)
    if isinstance(timeout_value, bool) or not isinstance(timeout_value, int | float):
        return DesktopConfigurationState(
            status=DesktopConfigurationStatus.INVALID,
            error="Desktop timeout_seconds must be a number.",
        )
    if not 1 <= timeout_value <= MAX_COMMAND_TTL_MS / 1000:
        return DesktopConfigurationState(
            status=DesktopConfigurationStatus.INVALID,
            error=f"Desktop timeout_seconds must be between 1 and {MAX_COMMAND_TTL_MS // 1000}.",
        )
    timeout_seconds = float(timeout_value)

    missing_fields = tuple(sorted(field for field in DESKTOP_IDENTITY_FIELDS if not values.get(field)))
    if missing_fields:
        return DesktopConfigurationState(
            status=DesktopConfigurationStatus.SETUP_REQUIRED,
            missing_fields=missing_fields,
            timeout_seconds=timeout_seconds,
        )

    identity_values = {field: values[field] for field in DESKTOP_IDENTITY_FIELDS}
    if any(not isinstance(value, str) for value in identity_values.values()):
        return DesktopConfigurationState(
            status=DesktopConfigurationStatus.INVALID,
            error="Desktop device identity fields must be strings.",
            timeout_seconds=timeout_seconds,
        )

    try:
        target = PinnedMatrixDevice(
            user_id=identity_values["device_user_id"],
            device_id=identity_values["device_id"],
            ed25519=identity_values["device_ed25519"],
        )
    except ValueError as exc:
        return DesktopConfigurationState(
            status=DesktopConfigurationStatus.INVALID,
            error=str(exc),
        )
    return DesktopConfigurationState(
        status=DesktopConfigurationStatus.READY,
        target=target,
        timeout_seconds=timeout_seconds,
    )


def desktop_disconnect_error(config: Config, agent_name: str) -> str | None:
    """Return why an agent cannot own requester-scoped Desktop disconnect, or None when eligible."""
    if agent_name not in config.agents:
        return "Run this command while talking directly to a configured agent."
    return None


def desktop_pairing_error(config: Config, agent_name: str) -> str | None:
    """Return why an agent cannot own requester-scoped Desktop pairing, or None when eligible."""
    if (error := desktop_disconnect_error(config, agent_name)) is not None:
        return error
    policy = config.defaults.desktop_pairing
    if policy == "disabled":
        return "Desktop pairing is disabled by configuration."
    if policy == "explicit_only" and "desktop" not in config.resolve_agent(agent_name).tools.tool_names:
        return f"Agent '{agent_name}' does not declare the Desktop tool."
    return None


def read_desktop_pairing_roster(runtime_paths: RuntimePaths) -> PersonalAgentRoster:
    """Read the live roster, failing closed if it cannot be loaded."""
    try:
        return read_personal_agent_roster_file(runtime_paths)
    except (OSError, ValueError):
        return PersonalAgentRoster()


def desktop_pairing_owners(
    config: Config,
    agent_name: str,
    runtime_paths: RuntimePaths,
    *,
    roster: PersonalAgentRoster | None = None,
) -> tuple[str, ...] | None:
    """Return generated-agent owners authorized by both the applied config and the live roster."""
    applied = config.generated_agent_owners(agent_name)
    if applied is None:
        return None
    if roster is None:
        roster = read_desktop_pairing_roster(runtime_paths)
    for entry in (*roster.entries, *roster.created):
        if entry.agent_name == agent_name:
            live = entry.owners if not entry.pending else []
            return tuple(owner for owner in applied if owner in live)
    return ()


__all__ = [
    "DESKTOP_IDENTITY_FIELDS",
    "DesktopConfigurationState",
    "DesktopConfigurationStatus",
    "desktop_configuration_state",
    "desktop_disconnect_error",
    "desktop_pairing_error",
    "desktop_pairing_owners",
    "read_desktop_pairing_roster",
]

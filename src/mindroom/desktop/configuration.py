"""Validation helpers for requester-scoped Desktop computer rosters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from mindroom.config.personal_agents import PersonalAgentRoster, read_personal_agent_roster_file
from mindroom.constants import (
    DEFAULT_MATRIX_HOMESERVER,
    OWNER_MATRIX_USER_ID_ENV,
    runtime_matrix_homeserver,
)
from mindroom.desktop.protocol import MAX_COMMAND_TTL_MS, DesktopComputerSummary
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.identity import parse_current_matrix_user_id
from mindroom.matrix.provisioning_env import local_provisioning_client_credentials_from_env
from mindroom.matrix_identifiers import has_agent_username
from mindroom.requester_identity import is_human_requester_id, runtime_matrix_domain

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.config.personal_agents import CreatedAgentEntry, PersonalAgentRosterEntry
    from mindroom.constants import RuntimePaths

_PUBLIC_MATRIX_DOMAIN = DEFAULT_MATRIX_HOMESERVER.removeprefix("https://")
_IDENTITY_FIELDS = frozenset({"device_user_id", "device_id", "device_ed25519"})
DESKTOP_PAIRING_LINK_REQUIRED = "This install is not linked. Ask its operator to run `mindroom connect`."
COMPUTER_SELECTOR_DESCRIPTION = (
    "Computer from desktop_read(action='list_computers'): pair:<ref>, exact device ID, label, or hostname. "
    "Required when multiple computers are paired. Use the canonical selector from receipts for follow-ups."
)


class DesktopConfigurationStatus(str, Enum):
    """Readiness for one scoped Desktop roster."""

    READY = "ready"
    SETUP_REQUIRED = "setup_required"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class DesktopComputer:
    """One exact Matrix pin with public pairing metadata and an optional timeout override."""

    pin: PinnedMatrixDevice
    summary: DesktopComputerSummary
    timeout_seconds: float | None = None

    @property
    def identity(self) -> tuple[str, str]:
        """Return the case-sensitive roster key, independent of the fingerprint."""
        return self.pin.user_id, self.pin.device_id

    def to_document(self) -> dict[str, object]:
        """Serialize a validated private roster row."""
        return {
            **self.summary.to_content(),
            "device_ed25519": self.pin.ed25519,
            "timeout_seconds": self.timeout_seconds,
        }

    def receipt(self) -> dict[str, object]:
        """Identify the selected computer in tool results without exposing its key."""
        return {
            "selector": self.summary.selector,
            "label": self.summary.label,
            "hostname": self.summary.hostname,
            "device_id": self.pin.device_id,
        }

    def recovery_call(self, request_id: object) -> str:
        """Pin a recovery poll to the original pairing generation."""
        return f'desktop_read(action="request_status", request_id={request_id!r}, computer="{self.summary.selector}")'

    @classmethod
    def from_legacy_pin(cls, pin: PinnedMatrixDevice, timeout: float | None = None) -> DesktopComputer:
        """Give a flat or statically configured pin a stable selector, independent of its fingerprint."""
        identity = json.dumps([pin.user_id, pin.device_id], separators=(",", ":"))
        ref = hashlib.sha256(identity.encode()).hexdigest()[:24]
        return cls(pin, DesktopComputerSummary(ref, pin.user_id, pin.device_id, 0, 0), timeout)


@dataclass(frozen=True, slots=True)
class DesktopConfigurationState:
    """Validated Desktop roster without exposing stored values in errors."""

    status: DesktopConfigurationStatus
    devices: tuple[DesktopComputer, ...] = ()
    legacy_untargeted_ok: bool = False
    error: str | None = None
    legacy_timeout_seconds: float | None = None
    never_paired: bool = False

    def require_valid(self) -> None:
        """Reject invalid data before resolving, listing, or modifying any device."""
        if self.status is DesktopConfigurationStatus.INVALID:
            message = self.error or "Desktop configuration is invalid."
            code = "invalid_configuration"
            raise DesktopComputerError(code, message)


class DesktopComputerError(ValueError):
    """Fail-closed selection or exact-target failure with public choices for callers."""

    def __init__(self, code: str, message: str, choices: tuple[DesktopComputer, ...] = ()) -> None:
        self.code = code
        self.choices = [choice.receipt() for choice in choices]
        super().__init__(message)


def desktop_timeout_seconds(value: object) -> float | None:
    """Validate an optional per-computer timeout."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = "Desktop timeout_seconds must be a number."
        raise ValueError(msg)  # noqa: TRY004 - invalid stored value
    if not 1 <= value <= MAX_COMMAND_TTL_MS / 1000:
        msg = f"Desktop timeout_seconds must be between 1 and {MAX_COMMAND_TTL_MS // 1000}."
        raise ValueError(msg)
    return float(value)


def _parse_computer(row: object, *, legacy: bool = False) -> DesktopComputer:
    if not isinstance(row, dict):
        msg = "Desktop device rows must be objects."
        raise ValueError(msg)  # noqa: TRY004 - invalid stored value
    user_id, device_id, key = (row.get(field) for field in ("device_user_id", "device_id", "device_ed25519"))
    if not isinstance(user_id, str) or not isinstance(device_id, str) or not isinstance(key, str):
        msg = "Desktop device identity fields must be strings."
        raise ValueError(msg)  # noqa: TRY004 - invalid stored value
    pin = PinnedMatrixDevice(user_id, device_id, key)
    timeout = desktop_timeout_seconds(row.get("timeout_seconds"))
    if legacy:
        return DesktopComputer.from_legacy_pin(pin, timeout)
    return DesktopComputer(pin, DesktopComputerSummary.from_content(row), timeout)


def desktop_configuration_state(credentials: object) -> DesktopConfigurationState:
    """Parse legacy flat pins and v2 documents, rejecting malformed or conflicting rows."""
    if credentials is None:
        return DesktopConfigurationState(DesktopConfigurationStatus.SETUP_REQUIRED, never_paired=True)
    if not isinstance(credentials, dict):
        return DesktopConfigurationState(
            DesktopConfigurationStatus.INVALID,
            error="Desktop credentials must be an object.",
        )
    try:
        return _parse_roster(credentials)
    except ValueError as exc:
        return DesktopConfigurationState(DesktopConfigurationStatus.INVALID, error=str(exc))


def _parse_roster(credentials: dict[str, object]) -> DesktopConfigurationState:
    if not {"v", "devices", "legacy_untargeted_ok"} & credentials.keys():
        if credentials.keys() - (_IDENTITY_FIELDS | {"timeout_seconds", "_source"}):
            msg = "Unexpected fields in the flat Desktop configuration."
            raise ValueError(msg)
        # LEGACY_COMPAT: The dashboard could save Desktop settings without a complete device pin.
        # Legacy format: a flat document with missing or empty pin fields, optionally with a timeout and source.
        # Last legacy release: v2026.12.390 used flat documents; the replacement v2 roster is unreleased.
        # Handling: leave it unpaired and carry the validated timeout into the first v2 row.
        # Coverage: tests/test_desktop_roster.py::test_first_pairing_upgrades_incomplete_legacy_document.
        if any(not credentials.get(field) for field in _IDENTITY_FIELDS):
            return DesktopConfigurationState(
                DesktopConfigurationStatus.SETUP_REQUIRED,
                legacy_timeout_seconds=desktop_timeout_seconds(credentials.get("timeout_seconds")),
                never_paired=True,
            )
        return DesktopConfigurationState(
            DesktopConfigurationStatus.READY,
            (_parse_computer(credentials, legacy=True),),
            legacy_untargeted_ok=True,
        )
    version, rows, legacy = (credentials.get(field) for field in ("v", "devices", "legacy_untargeted_ok"))
    if (
        type(version) is not int
        or version != 2
        or not isinstance(rows, list)
        or not isinstance(legacy, bool)
        or (_IDENTITY_FIELDS | {"timeout_seconds"}) & credentials.keys()
        or (legacy and len(rows) != 1)
    ):
        msg = "Malformed or unsupported Desktop roster document."
        raise ValueError(msg)
    devices = tuple(_parse_computer(row) for row in rows)
    if len({computer.identity for computer in devices}) != len(devices) or len(
        {computer.summary.pairing_ref for computer in devices},
    ) != len(devices):
        msg = "Desktop roster contains duplicate devices or pairing references."
        raise ValueError(msg)
    status = DesktopConfigurationStatus.READY if devices else DesktopConfigurationStatus.SETUP_REQUIRED
    return DesktopConfigurationState(status, devices, legacy)


def resolve_desktop_computer(state: DesktopConfigurationState, computer: str | None) -> DesktopComputer:
    """Resolve exactly one computer, never falling back on explicit misses or ambiguity."""
    state.require_valid()
    devices = state.devices
    if not devices:
        msg = "Desktop setup is required for this requester and agent."
        raise DesktopComputerError(DesktopConfigurationStatus.SETUP_REQUIRED.value, msg)
    if computer is None and len(devices) == 1:
        return devices[0]
    selector = computer.strip() if isinstance(computer, str) else ""
    matches: tuple[DesktopComputer, ...] = ()
    if selector.startswith("pair:"):
        matches = tuple(row for row in devices if row.summary.selector == selector)
    elif selector:
        folded = selector.casefold()
        matches = tuple(
            row
            for row in devices
            if row.pin.device_id == selector
            or folded
            in {
                (row.summary.label or "").casefold(),
                (row.summary.hostname or "").casefold(),
                (row.summary.hostname or "").partition(".")[0].casefold(),
            }
        )
    if len(matches) == 1:
        return matches[0]
    if computer is None:
        code, message = "computer_required", "Multiple computers are paired; specify computer."
    elif matches:
        code, message = "computer_ambiguous", "Computer selector is ambiguous; use an exact pair:<ref> selector."
    else:
        code, message = "computer_not_found", "No paired computer matches; use an exact computer selector."
    raise DesktopComputerError(code, message, matches or devices)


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
    entries: tuple[PersonalAgentRosterEntry | CreatedAgentEntry, ...] = (*roster.entries, *roster.created)
    for entry in entries:
        if entry.agent_name == agent_name:
            live = entry.owners if not entry.pending else []
            return tuple(owner for owner in applied if owner in live)
    return ()


def uses_public_desktop_pairing(runtime_paths: RuntimePaths) -> bool:
    """Use public pairing policy for the hosted service, including internal Matrix transport."""
    return (
        runtime_matrix_homeserver(runtime_paths) == DEFAULT_MATRIX_HOMESERVER
        or runtime_matrix_domain(runtime_paths) == _PUBLIC_MATRIX_DOMAIN
    )


def public_desktop_share_config(
    live_config: Config,
    agent_name: str,
    paths: RuntimePaths,
    get_applied_config: Callable[[], Config] | None,
) -> Config | None:
    """Read the applied snapshot only for the public share policy of a live, ordinary agent."""
    if (
        agent_name not in live_config.agents
        or not uses_public_desktop_pairing(paths)
        or live_config.generated_agent_owners(agent_name) is not None
    ):
        return None
    return get_applied_config() if get_applied_config is not None else live_config


def public_desktop_pairing_requesters(config: Config, agent_name: str, paths: RuntimePaths) -> tuple[str, ...] | None:
    """Return the linked owner first and exact eligible guests, or None for agents outside this policy."""
    if not uses_public_desktop_pairing(paths) or config.generated_agent_owners(agent_name) is not None:
        return None

    def is_local_human(user_id: str) -> bool:
        return (
            user_id.partition(":")[2] == _PUBLIC_MATRIX_DOMAIN
            and not has_agent_username(user_id)
            and is_human_requester_id(user_id, config, paths)
        )

    owner = paths.env_value(OWNER_MATRIX_USER_ID_ENV)
    try:
        if (
            local_provisioning_client_credentials_from_env(paths) is None
            or owner is None
            or parse_current_matrix_user_id(owner) != owner
            or not is_local_human(owner)
        ):
            return ()
        guests = config.agents[agent_name].desktop_pairing_users
        return (owner, *(user for user in guests if user != owner and is_local_human(user)))
    except ValueError:
        return ()


__all__ = [
    "COMPUTER_SELECTOR_DESCRIPTION",
    "DESKTOP_PAIRING_LINK_REQUIRED",
    "DesktopComputer",
    "DesktopComputerError",
    "DesktopConfigurationState",
    "DesktopConfigurationStatus",
    "desktop_configuration_state",
    "desktop_disconnect_error",
    "desktop_pairing_error",
    "desktop_pairing_owners",
    "desktop_timeout_seconds",
    "public_desktop_pairing_requesters",
    "public_desktop_share_config",
    "read_desktop_pairing_roster",
    "resolve_desktop_computer",
    "uses_public_desktop_pairing",
]

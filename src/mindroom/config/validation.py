"""Small shared helpers for config validators."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AfterValidator

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

__all__ = [
    "CredentialServiceName",
    "OptionalNonBlankStr",
    "TimezoneName",
    "duplicate_items",
    "non_empty_stripped",
    "validate_assigned_call_profiles",
    "validate_history_limit_choice",
    "validate_matrix_localpart",
    "validate_timezone_name",
    "validate_unique_entries",
]


def duplicate_items(values: list[str]) -> list[str]:
    """Return duplicate items while preserving first duplicate order."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return duplicates


def validate_unique_entries(values: list[str], *, field_name: str) -> list[str]:
    """Return ``values``, rejecting duplicates with a field-specific message."""
    duplicates = duplicate_items(values)
    if duplicates:
        msg = f"Duplicate {field_name} are not allowed: {', '.join(duplicates)}"
        raise ValueError(msg)
    return values


def validate_assigned_call_profiles(assigned: Iterable[str], profiles: Collection[str]) -> None:
    """Reject call assignments that name profiles not in the catalog."""
    if missing := sorted(set(assigned).difference(profiles)):
        msg = f"calls.agents references unknown profile(s): {', '.join(missing)}"
        raise ValueError(msg)


def validate_history_limit_choice(
    *,
    num_history_runs: int | None,
    num_history_messages: int | None,
) -> None:
    """Reject ambiguous history replay limit settings."""
    if num_history_runs is not None and num_history_messages is not None:
        msg = "num_history_runs and num_history_messages are mutually exclusive"
        raise ValueError(msg)


def non_empty_stripped(value: str, *, field_name: str) -> str:
    """Return a stripped string, rejecting empty values with a field-specific message."""
    stripped = value.strip()
    if not stripped:
        msg = f"{field_name} must not be empty"
        raise ValueError(msg)
    return stripped


_MATRIX_LOCALPART_PATTERN = re.compile(r"[a-z0-9._=/-]+")


def validate_matrix_localpart(value: str, *, field_name: str) -> str:
    """Return ``value`` when it is a localpart MindRoom may request for a Matrix account it creates."""
    if not _MATRIX_LOCALPART_PATTERN.fullmatch(value):
        msg = f"{field_name} must be a Matrix localpart of lowercase letters, digits, and ._=/-"
        raise ValueError(msg)
    return value


def _blank_as_none(value: str | None) -> str | None:
    """Trim an optional string and treat blank input as unset."""
    return None if value is None else value.strip() or None


OptionalNonBlankStr = Annotated[str | None, AfterValidator(_blank_as_none)]


def _validate_credential_service_name(value: str) -> str:
    # why-lazy: credentials.manager loads cryptography, which slim entry points that import this module must not.
    from mindroom.credentials.service_names import validate_service_name  # noqa: PLC0415

    return validate_service_name(value)


CredentialServiceName = Annotated[str, AfterValidator(_validate_credential_service_name)]


def validate_timezone_name(value: str) -> str:
    """Return ``value`` when it names an IANA timezone, such as ``Europe/Amsterdam``."""
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError):
        msg = f"Unknown timezone {value!r}; use an IANA name such as 'America/New_York'"
        raise ValueError(msg) from None
    return value


TimezoneName = Annotated[str, AfterValidator(validate_timezone_name)]

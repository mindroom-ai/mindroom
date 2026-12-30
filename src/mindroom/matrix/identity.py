"""Unified Matrix ID handling system."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.matrix_identifiers import split_matrix_user_id, validate_matrix_user_id

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.state import MatrixAccount

__all__ = [
    "MatrixID",
    "managed_account_key",
    "managed_account_user_id",
    "matrix_account_user_id",
    "matrix_user_id_from_email",
    "parse_current_matrix_user_id",
    "parse_historical_matrix_user_id",
    "try_parse_historical_matrix_user_id",
    "validate_email_to_matrix_mapping",
]


@dataclass(frozen=True)
class MatrixID:
    """Immutable Matrix ID representation with parsing and validation."""

    username: str
    domain: str

    @classmethod
    def parse(cls, matrix_id: str) -> MatrixID:
        """Parse a Matrix ID like @alice:example.com."""
        return _parse_matrix_id(matrix_id)

    @classmethod
    def from_username(cls, username: str, domain: str) -> MatrixID:
        """Create a MatrixID from a username (without @ prefix)."""
        return cls(username=username, domain=domain)

    @property
    def full_id(self) -> str:
        """Get the full Matrix ID like @alice:example.com."""
        return f"@{self.username}:{self.domain}"

    def __str__(self) -> str:
        """Return the full Matrix ID string representation."""
        return self.full_id


@dataclass(frozen=True)
class _ThreadStateKey:
    """Represents a thread state key like 'thread_id:agent_name'."""

    thread_id: str
    agent_name: str

    @classmethod
    def parse(cls, state_key: str) -> _ThreadStateKey:
        """Parse a state key."""
        parts = state_key.split(":", 1)
        if len(parts) != 2:
            msg = f"Invalid state key: {state_key}"
            raise ValueError(msg)
        return cls(thread_id=parts[0], agent_name=parts[1])

    @property
    def key(self) -> str:
        """Get the full state key."""
        return f"{self.thread_id}:{self.agent_name}"

    def __str__(self) -> str:
        """Return the state key string representation."""
        return self.key


@lru_cache(maxsize=512)
def _parse_matrix_id(matrix_id: str) -> MatrixID:
    """Cached structural Matrix user ID parser.

    Matrix-originated event and member data can contain historical user IDs whose
    localparts do not match the current creation grammar, so this parser stays
    tolerant and leaves strict validation to explicit auth-boundary helpers.
    """
    return MatrixID(*split_matrix_user_id(matrix_id))


def parse_current_matrix_user_id(matrix_id: str) -> str:
    """Return a canonical current-grammar Matrix user ID, or raise ValueError."""
    validate_matrix_user_id(matrix_id)
    return matrix_id


def parse_historical_matrix_user_id(matrix_id: str) -> str:
    """Return a canonical Matrix user ID while accepting historical localparts."""
    validate_matrix_user_id(matrix_id, allow_historical_localpart=True)
    return matrix_id


def try_parse_historical_matrix_user_id(value: str | None) -> str | None:
    """Return a canonical Matrix user ID when a nullable value parses."""
    if value is None:
        return None
    try:
        return parse_historical_matrix_user_id(value)
    except ValueError:
        return None


def validate_email_to_matrix_mapping(template: str, email_domain: str | None) -> None:
    """Require an explicit email domain and an unambiguous Matrix identity template."""
    if (
        template.count("{localpart}") != 1
        or "{" in template.replace("{localpart}", "")
        or "}" in template.replace("{localpart}", "")
        or try_parse_historical_matrix_user_id(template.replace("{localpart}", "example")) is None
        or email_domain is None
        or re.fullmatch(r"[A-Za-z0-9.-]+", email_domain) is None
    ):
        msg = "Email mapping requires a valid Matrix template and explicit email domain"
        raise ValueError(msg)


def matrix_user_id_from_email(email: str, template: str, email_domain: str | None) -> str:
    """Map an email from the configured domain to its canonical Matrix identity."""
    localpart, separator, domain = email.partition("@")
    if (
        not separator
        or not localpart
        or any(char.isspace() for char in email)
        or email_domain is None
        or domain.lower() != email_domain.lower()
    ):
        msg = "Email does not match the configured identity domain"
        raise ValueError(msg)
    return parse_historical_matrix_user_id(template.replace("{localpart}", localpart))


def managed_account_key(entity_name: str) -> str:
    """Return the Matrix state account key for a managed agent-like entity."""
    return f"agent_{entity_name}"


def managed_account_user_id(account_key: str, domain: str, runtime_paths: RuntimePaths) -> str | None:
    """Return a persisted managed account's full Matrix user ID."""
    account = matrix_state_for_runtime(runtime_paths).get_account(account_key)
    if account is None:
        return None
    return matrix_account_user_id(account, domain)


def matrix_account_user_id(account: MatrixAccount, domain: str) -> str:
    """Return a persisted account's full Matrix user ID, using ``domain`` when the account saved none.

    Loops over many entities read Matrix state once and call this per account,
    instead of calling ``managed_account_user_id`` per entity.
    """
    return MatrixID.from_username(account.username, account.domain or domain).full_id

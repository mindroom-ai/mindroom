#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "fastapi==0.136.3",
#   "httpx==0.28.1",
#   "uvicorn==0.40.0",
# ]
#
# [tool.uv]
# # Resolve transitive packages only from releases published before this date.
# exclude-newer = "2026-10-01T00:00:00Z"
# ///
"""Standalone local MindRoom provisioning service.

This service is designed for hosted Matrix + chat deployments where users run
MindRoom locally. Paired local MindRoom installs receive client credentials
that can request registration tokens for agent account creation.

Authentication: browser users prove their identity with a Matrix OpenID token
in the ``X-Matrix-OpenID-Token`` header. The chat client requests it from the
user's homeserver (``/_matrix/client/v3/user/{userId}/openid/request_token``),
and the service resolves it through its configured homeserver's
``/_matrix/federation/v1/openid/userinfo`` endpoint, accepting only non-agent
users on ``MATRIX_SERVER_NAME`` (managed ``mindroom_*`` agent accounts are
rejected with 403). An OpenID token grants no account access, so the
service never needs Matrix access tokens. It is still a short-lived bearer
credential: until it expires, any OpenID relying party that validates tokens
with the same homeserver (for example the MatrixRTC lk-jwt-service or an
identity server) accepts it as proof of the user's identity.

Pairing is device-initiated: the CLI starts at
``/v1/local-mindroom/pair/device/start``, the signed-in browser user reads
``/v1/local-mindroom/pair/device/inspect``, which names the client and the
address that started the session, before approving the code at
``/v1/local-mindroom/pair/device/approve``, and the CLI then polls
``/v1/local-mindroom/pair/device/poll`` for its credentials.

Rate limits: every OpenID token that the service must resolve through the
homeserver's userinfo endpoint first counts against a per-client-address limit
of 300 per minute, so invalid tokens cannot make the service flood the
homeserver while many users behind one NAT still reach their per-user limits,
which apply after verification. Polls for a known device secret are limited to
30 per minute per secret, so one client cannot starve the others; unknown
secrets get no per-secret state. All device polls then count against 300 per
minute per client address, leaving room for many CLIs behind one NAT. The
service refuses to start with a MINDROOM_PROVISIONING_POLL_INTERVAL_SECONDS
short enough for the per-secret limit to throttle clients that follow it.

Retention: pair sessions that expired or were claimed stay one more code
lifetime after expiry or completion, so old codes and replayed polls still
report expired or already claimed, and are then pruned. Each account keeps at
most 20 paired installs, revoked ones included; pairing another at the limit
removes one, preferring a revoked install and otherwise the one seen least
recently. Namespaces stay claimed after a connection is revoked or removed.

Last seen: paired installs authenticate with their client credentials. Agent
registration, Google OAuth client fetches, and
``/v1/local-mindroom/heartbeat`` all refresh the connection's ``last_seen_at``,
which the chat client shows for each install. Running installs send a heartbeat
at startup and every few hours; the service records ``last_seen_at`` at most
once per connection every ten minutes so it does not write the state database
on every call.

State: pair sessions and connections live in a SQLite database at
``MINDROOM_PROVISIONING_STATE_PATH`` (default
``/var/lib/mindroom-local-provisioning/state.sqlite3``), one row per record, so
a change writes only the records it touches. The service loads every row at
startup and serves from memory. On the first start with a new database it
imports the ``.json`` file of the same name beside it (``state.json`` for the
default path), where earlier versions kept the whole state; later starts never
read that file again, so it can be deleted after that start. A state path that
still names the ``.json`` file opens the ``.sqlite3`` database beside it, which
imports that file the same way.

Agent passwords: register-agent creates each agent account with a random
one-time password and returns it once, only when the account was created. The
client logs in with it and immediately changes it to a password of its own, so
the service never learns the password the client keeps. Older clients that
still send their own password get it registered unchanged and receive no
password back.

Namespace exemption: pairing always assigns each new connection a random
namespace, and register-agent only accepts usernames shaped like
``mindroom_<entity>_<namespace>``. The operator's own installs are the
deliberate exception: they keep the plain ``mindroom_<entity>`` names. To mark
such a trusted connection namespace-exempt, the operator stops the service,
sets that connection's namespace to an empty string in the state database, for
example ``sqlite3 /var/lib/mindroom-local-provisioning/state.sqlite3
"UPDATE connections SET namespace = '' WHERE id = '<client id>'"``, and starts
the service again. The paired install must also unset ``MINDROOM_NAMESPACE`` in
its local ``.env`` (``mindroom connect`` writes one during pairing) so the
client builds plain usernames, and the exemption is per-connection, so
re-pairing requires editing the state database again. The value must be exactly
``''``: ``NULL`` or a whitespace-only string fails closed to a derived namespace
that will not match the connection's original pairing namespace. An exempt
connection skips only the namespace suffix check — usernames must still be
valid Matrix localparts starting with ``mindroom_``. Exemption trusts that
connection to register anywhere in the ``mindroom_*`` username space, so exempt
only installs you fully control. The OpenID-authenticated ownership check is
narrower: only an active namespaced connection confers ownership of names in
its claimed namespace, and the bare ``mindroom_router`` is never reported.

Deprecated desktop pairing discovery grants: optionally set ``MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE``
(``desktopPairingGrantsFile`` on NixOS) to a private JSON file such as
``{"@alice:example.org": ["@mindroom_lark:example.org"]}``.
Keep the file in an operator-controlled directory outside the Nix store, readable only by the service and trusted operators.
List only same-server human accounts and exact plain agent accounts you control and approve for them.
The grants are visible only to the named human in ``GET /v1/local-mindroom/connections``, even without a paired install.
Names ending in claimed or generated-looking namespace suffixes are not offered.
They do not confer agent ownership or change registration or runtime access policy.
An unset path disables the legacy input; an invalid file prevents startup.
Remove a migrated entry and restart the service after checking the new ``desktop_pairing_shares`` response.
A linked runtime publishes those renewable shares with an exact-agent OpenID proof per agent.
Neither discovery input grants runtime permission or affects an already paired desktop.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import quote, urlencode

import httpx
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


PAIR_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
DEFAULT_PAIR_CODE_TTL_SECONDS = 10 * 60
DEFAULT_PAIR_POLL_INTERVAL_SECONDS = 3
APPROVED_CLAIM_GRACE_SECONDS = 60
DEFAULT_STATE_PATH = "/var/lib/mindroom-local-provisioning/state.sqlite3"
DEFAULT_CORS_ORIGINS = "https://chat.mindroom.chat,capacitor://localhost"
DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 8776
DEFAULT_FORWARDED_ALLOW_IPS = ("127.0.0.1", "::1")
DEFAULT_APPROVE_URL = "https://chat.mindroom.chat/connect"
OPENID_TOKEN_HEADER = "X-Matrix-OpenID-Token"  # noqa: S105
RATE_LIMIT_CLEANUP_INTERVAL_SECONDS = 300
RATE_LIMIT_STALE_SECONDS = 3600
NAMESPACE_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"
NAMESPACE_LENGTH = 8
# The runtime mirrors this shape when filtering locally detectable ambiguous plain shares.
_PROVISIONED_NAMESPACE_RE = re.compile(rf"(?:[{re.escape(NAMESPACE_ALPHABET)}]{{{NAMESPACE_LENGTH}}}|[0-9a-f]{{8}})")
MANAGED_AGENT_USERNAME_PREFIX = "mindroom_"
MATRIX_LOCALPART_RE = re.compile(r"\A[-a-z0-9._=/+]+\Z")
_DESKTOP_PAIRING_GRANTS_FILE_ENV = "MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE"
_DESKTOP_PAIRING_AGENT_RE = re.compile(rf"{MANAGED_AGENT_USERNAME_PREFIX}[a-z0-9_]{{1,128}}")
_DESKTOP_SHARE_AUDIENCE = "https://mindroom.chat/local-mindroom/desktop-pairing-shares"
_DESKTOP_SHARE_LEASE = timedelta(minutes=6)  # Three 2-minute refresh intervals.
_DESKTOP_SHARE_MAX_BYTES = 192 * 1024
# The local MindRoom client (src/mindroom/matrix/provisioning.py) classifies
# register-agent and heartbeat errors by these exact strings; a contract test keeps the two sides in sync.
CONNECTION_REVOKED_DETAIL = "Connection revoked"
NAMESPACE_MISMATCH_DETAIL = "Requested username is outside this local connection namespace"
# `mindroom connect` and `run` (src/mindroom/cli/connect.py) recognize a lost approval by this exact 410 detail.
PAIR_SESSION_ALREADY_CLAIMED_DETAIL = "Pair session already claimed"
LAST_SEEN_RESOLUTION = timedelta(minutes=10)
MAX_CONNECTIONS_PER_USER = 20
# Browser tokens are resolved by the homeserver, so this per-address limit runs before that lookup.
# It leaves room for several users behind one NAT to reach their per-user limits of 60 per minute.
HOMESERVER_TOKEN_LOOKUP_LIMIT_PER_MINUTE = 300
# Many CLIs polling every few seconds may share one NAT address; each device secret is limited separately.
DEVICE_POLL_LIMIT_PER_ADDRESS_PER_MINUTE = 300
DEVICE_POLL_LIMIT_PER_SECRET_PER_MINUTE = 30
# The rate-limit window includes both ends, so a client polling exactly every 60 / limit seconds sends one poll
# too many per window; the advertised interval must be strictly longer to stay within the per-device limit.
MIN_PAIR_POLL_INTERVAL_SECONDS = 60 // DEVICE_POLL_LIMIT_PER_SECRET_PER_MINUTE + 1
# Append-only ledgers used by both new and existing databases.
_OWNERSHIP_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS claimed_namespaces (namespace TEXT PRIMARY KEY, user_id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS exempt_owners (user_id TEXT PRIMARY KEY)",
)
_DESKTOP_SHARE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS desktop_pairing_shares (
        connection_id TEXT NOT NULL,
        namespace TEXT NOT NULL,
        user_id TEXT NOT NULL,
        recipient_id TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        PRIMARY KEY (connection_id, recipient_id, user_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS desktop_pairing_shares_recipient ON desktop_pairing_shares (recipient_id, expires_at)",
    "CREATE INDEX IF NOT EXISTS desktop_pairing_shares_expiry ON desktop_pairing_shares (expires_at)",
)
# One row per record, so each change writes only the rows it touches.
STATE_SCHEMA = (
    """
    CREATE TABLE pair_sessions (
        id TEXT PRIMARY KEY,
        user_id TEXT,
        pair_code_hash TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        completed_at TEXT,
        connection_id TEXT,
        device_secret_hash TEXT,
        client_name TEXT,
        fingerprint TEXT,
        approved_at TEXT,
        client_ip TEXT
    )
    """,
    """
    CREATE TABLE connections (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        client_name TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        namespace TEXT,
        client_secret_hash TEXT NOT NULL,
        created_at TEXT NOT NULL,
        last_seen_at TEXT NOT NULL,
        revoked_at TEXT
    )
    """,
    *_OWNERSHIP_SCHEMA,
)


@dataclass(slots=True)
class ServiceConfig:
    """Runtime configuration for the provisioning service."""

    matrix_homeserver: str
    matrix_server_name: str
    matrix_ssl_verify: bool
    matrix_registration_token: str
    state_path: Path
    pair_code_ttl_seconds: int
    pair_poll_interval_seconds: int
    cors_origins: list[str]
    listen_host: str
    listen_port: int
    google_oauth_client_id: str | None = None
    google_oauth_client_secret: str | None = None
    approve_url: str = DEFAULT_APPROVE_URL
    forwarded_allow_ips: tuple[str, ...] = DEFAULT_FORWARDED_ALLOW_IPS
    required_room: str | None = None
    matrix_homeserver_api_url: str | None = None
    desktop_pairing_grants: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def homeserver_api_url(self) -> str:
        """Return the base URL used for server-to-homeserver Matrix HTTP calls."""
        return (self.matrix_homeserver_api_url or self.matrix_homeserver).rstrip("/")


@dataclass(slots=True)
class PairSession:
    """Device pair code lifecycle state; the approving user is learned on approval."""

    id: str
    user_id: str | None
    pair_code_hash: str
    status: Literal["pending", "approved", "connected", "expired"]
    created_at: datetime
    expires_at: datetime
    device_secret_hash: str
    client_name: str
    fingerprint: str
    completed_at: datetime | None = None
    connection_id: str | None = None
    approved_at: datetime | None = None
    client_ip: str | None = None


@dataclass(slots=True)
class LocalConnection:
    """A linked local MindRoom installation."""

    id: str
    user_id: str
    client_name: str
    fingerprint: str
    namespace: str
    client_secret_hash: str
    created_at: datetime
    last_seen_at: datetime
    revoked_at: datetime | None = None


@dataclass(slots=True)
class ProvisioningState:
    """Runtime state for one app instance, with sessions, connections, and ownership ledgers mirrored in ``db``."""

    db: sqlite3.Connection
    lock: asyncio.Lock
    pair_sessions: dict[str, PairSession]
    pair_session_by_hash: dict[str, str]
    pair_session_by_device_secret_hash: dict[str, str]
    connections: dict[str, LocalConnection]
    claimed_namespaces: set[str]
    exempt_owners: set[str]
    rate_limit_buckets: dict[str, list[float]]
    last_rate_limit_cleanup: float


class LocalConnectionOut(BaseModel):
    """Public shape for linked local installations."""

    id: str
    client_name: str
    fingerprint: str
    namespace: str
    created_at: datetime
    last_seen_at: datetime
    revoked_at: datetime | None = None


class DesktopPairingShareOut(BaseModel):
    """One exact agent offered to the authenticated recipient, never an ownership claim."""

    user_id: str
    agent_name: str
    namespace: str


class _DesktopShareIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    user_id: str = Field(max_length=255)
    openid_token: str = Field(min_length=1, max_length=1024, repr=False)
    recipients: list[Annotated[str, Field(max_length=255)]] = Field(min_length=1, max_length=32)


class _DesktopSharesIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    shares: list[_DesktopShareIn] = Field(max_length=16)


class ConnectionsResponse(BaseModel):
    """User-owned local connections and desktop pairing shares for this recipient."""

    connections: list[LocalConnectionOut]
    desktop_pairing_grants: list[str] = Field(default_factory=list)
    desktop_pairing_shares: list[DesktopPairingShareOut] = Field(default_factory=list)


class CheckAgentsRequest(BaseModel):
    """Localparts to check against the authenticated user's paired installs."""

    usernames: list[Annotated[str, Field(max_length=255)]] = Field(..., max_length=64)


class CheckAgentsResponse(BaseModel):
    """Owned localparts in request order, normalized to lowercase and deduplicated."""

    owned_usernames: list[str]


class RevokeConnectionResponse(BaseModel):
    """Response after revoking a local connection."""

    revoked: bool
    connection_id: str


class RegisterAgentRequest(BaseModel):
    """Request payload for registering an agent account via provisioning service."""

    homeserver: str = Field(min_length=1, max_length=512)
    username: str = Field(min_length=1, max_length=255)
    # LEGACY_COMPAT: register-agent requests carrying the agent's own password
    # Legacy format: released MindRoom clients send the agent's chosen `password`, which the service registers unchanged.
    # Last legacy release: v2026.9.368; replacement: v2026.9.369 (#2428), which omits password and replaces the returned one-time password.
    # Handling: a supplied password is registered as before and never returned; remove this field once no paired installs run a release older than v2026.9.369.
    # Coverage: tests/test_local_mindroom_provisioning_service.py::test_register_agent_with_client_password_registers_it_unchanged.
    password: str | None = Field(default=None, min_length=1, max_length=1024)
    display_name: str = Field(min_length=1, max_length=255)


class RegisterAgentResponse(BaseModel):
    """Result of a server-side agent registration attempt."""

    status: Literal["created", "user_in_use"]
    user_id: str
    # One-time password generated for a created account; the client replaces it immediately.
    password: str | None = None


class HeartbeatResponse(BaseModel):
    """Acknowledgement of a local install heartbeat."""

    status: Literal["ok"]


class GoogleOAuthClientResponse(BaseModel):
    """Installed-app OAuth client returned only to an authenticated local install."""

    client_id: str
    client_secret: str


class DevicePairStartRequest(BaseModel):
    """Local client request to begin device pairing."""

    client_name: str = Field(min_length=1, max_length=120)
    client_pubkey_or_fingerprint: str = Field(min_length=1, max_length=512)


class DevicePairStartResponse(BaseModel):
    """Pair code for the user and polling secret for the local client."""

    pair_code: str
    device_secret: str
    approve_url: str
    expires_at: datetime
    poll_interval_seconds: int


class DevicePairCodeRequest(BaseModel):
    """Browser request naming a device pair code."""

    pair_code: str = Field(min_length=9, max_length=9)


class DevicePairSessionOut(BaseModel):
    """What the approving browser user sees about the waiting machine."""

    client_name: str
    client_ip: str | None
    created_at: datetime
    expires_at: datetime
    status: Literal["pending", "approved"]


class DevicePairPollRequest(BaseModel):
    """Local client poll using its device secret."""

    device_secret: str = Field(min_length=1, max_length=256)


class DevicePairPollResponse(BaseModel):
    """Poll result; credentials appear exactly once, with status connected."""

    status: Literal["pending", "expired", "connected"]
    expires_at: datetime | None = None
    client_id: str | None = None
    client_secret: str | None = None
    namespace: str | None = None
    owner_user_id: str | None = None
    connection: LocalConnectionOut | None = None


def _new_runtime_state(db: sqlite3.Connection) -> ProvisioningState:
    return ProvisioningState(
        db=db,
        lock=asyncio.Lock(),
        pair_sessions={},
        pair_session_by_hash={},
        pair_session_by_device_secret_hash={},
        connections={},
        claimed_namespaces=set(),
        exempt_owners=set(),
        rate_limit_buckets={},
        last_rate_limit_cleanup=0.0,
    )


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _hash_token(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _derive_namespace(seed: str) -> str:
    """Derive a compact namespace from an identifier."""
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:NAMESPACE_LENGTH]


def _generate_connection_namespace(state: ProvisioningState) -> str:
    """Generate a namespace not in the claim ledger."""
    while True:
        candidate = "".join(secrets.choice(NAMESPACE_ALPHABET) for _ in range(NAMESPACE_LENGTH))
        if candidate not in state.claimed_namespaces:
            return candidate


def _as_utc_iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(UTC).isoformat()


def _from_utc_iso(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _env_bool(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no"}


def _env_int(name: str, *, default: int, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = int(raw)
    if value < minimum:
        msg = f"{name} must be >= {minimum}, got {value}"
        raise ValueError(msg)
    return value


def _read_secret(*, env_name: str, file_env_name: str) -> str | None:
    direct = os.getenv(env_name, "").strip()
    if direct:
        return direct

    file_path = os.getenv(file_env_name, "").strip()
    if not file_path:
        return None

    value = Path(file_path).read_text(encoding="utf-8").strip()
    return value or None


def _parse_forwarded_allow_ips(raw: str | None, *, env_name: str) -> tuple[str, ...]:
    """Parse trusted reverse-proxy IPs/CIDRs; unset defaults to loopback and empty disables proxy headers."""
    if raw is None:
        return DEFAULT_FORWARDED_ALLOW_IPS
    entries = [entry.strip() for entry in raw.split(",") if entry.strip()]
    for entry in entries:
        try:
            # Match uvicorn's strict network parsing so malformed CIDRs fail at startup instead of turning into literals.
            ipaddress.ip_network(entry) if "/" in entry else ipaddress.ip_address(entry)
        except ValueError as exc:
            msg = f"{env_name} contains invalid IP or CIDR: {entry!r}"
            raise ValueError(msg) from exc
    return tuple(entries)


def _parse_http_url(raw: str, *, env_name: str) -> str:
    """Validate an http(s) base URL and strip any trailing slash."""
    value = raw.strip()
    try:
        parsed = httpx.URL(value)
    except httpx.InvalidURL as exc:
        msg = f"{env_name} must be a valid http(s) URL: {raw!r}"
        raise ValueError(msg) from exc
    if parsed.scheme not in {"http", "https"} or not parsed.host:
        msg = f"{env_name} must be an http(s) URL with a host: {raw!r}"
        raise ValueError(msg)
    return value.rstrip("/")


def _parse_required_room(raw: str | None, *, matrix_server_name: str) -> str | None:
    """Parse an optional required Matrix room ID (!...) or local room alias (#local:server)."""
    if raw is None or not raw.strip():
        return None
    value = raw.strip()
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        msg = f"MINDROOM_PROVISIONING_REQUIRED_ROOM contains whitespace or control characters: {value!r}"
        raise ValueError(msg)
    if value.startswith("!") and len(value) > 1:
        return value
    if value.startswith("#"):
        localpart, sep, server = value[1:].partition(":")
        if sep == ":" and localpart and server == matrix_server_name:
            return value
    msg = f"MINDROOM_PROVISIONING_REQUIRED_ROOM must be a room ID or local alias on {matrix_server_name!r}: {value!r}"
    raise ValueError(msg)


def _canonical_localpart(user_id: object, matrix_server_name: str) -> str | None:
    """Read an exact canonical MXID on the configured server, without normalizing it."""
    if isinstance(user_id, str) and user_id.startswith("@"):
        localpart, sep, server = user_id[1:].partition(":")
        if sep and server == matrix_server_name and MATRIX_LOCALPART_RE.fullmatch(localpart) and len(user_id) <= 255:
            return localpart
    return None


def _grant_localpart(user_id: object, matrix_server_name: str) -> str:
    if (localpart := _canonical_localpart(user_id, matrix_server_name)) is not None:
        return localpart
    msg = f"{_DESKTOP_PAIRING_GRANTS_FILE_ENV} requires canonical Matrix user IDs on the configured server"
    raise ValueError(msg)


def _unique_desktop_grant_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    grants = dict(pairs)
    if len(grants) != len(pairs):
        msg = f"{_DESKTOP_PAIRING_GRANTS_FILE_ENV} must not contain duplicate human keys"
        raise ValueError(msg)
    return grants


def _read_desktop_pairing_grants(raw: str | None, *, matrix_server_name: str) -> dict[str, tuple[str, ...]]:
    """Load and validate the operator's private mapping of human to agent MXIDs."""
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(
            Path(raw.strip()).expanduser().read_text(encoding="utf-8"),
            object_pairs_hook=_unique_desktop_grant_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        msg = f"{_DESKTOP_PAIRING_GRANTS_FILE_ENV} must point to a readable JSON file"
        raise ValueError(msg) from None

    human_mapping_error = f"{_DESKTOP_PAIRING_GRANTS_FILE_ENV} must map human MXIDs to arrays of agent MXIDs"
    if not isinstance(data, dict):
        raise ValueError(human_mapping_error)  # noqa: TRY004 - malformed file contents, not an argument type error
    grants: dict[str, tuple[str, ...]] = {}
    for human_id, agent_ids in data.items():
        human = _grant_localpart(human_id, matrix_server_name)
        if human.startswith(MANAGED_AGENT_USERNAME_PREFIX) or not isinstance(agent_ids, list):
            raise ValueError(human_mapping_error)
        for agent_id in agent_ids:
            localpart = _grant_localpart(agent_id, matrix_server_name)
            if localpart == f"{MANAGED_AGENT_USERNAME_PREFIX}router" or not _DESKTOP_PAIRING_AGENT_RE.fullmatch(
                localpart,
            ):
                msg = f"{_DESKTOP_PAIRING_GRANTS_FILE_ENV} requires managed agent MXIDs other than the router"
                raise ValueError(msg)
        grants[human_id] = tuple(dict.fromkeys(agent_ids))
    return grants


def _load_service_config_from_env() -> ServiceConfig:
    raw_matrix_homeserver = os.getenv("MATRIX_HOMESERVER", "https://mindroom.chat").strip()
    if not raw_matrix_homeserver:
        msg = "MATRIX_HOMESERVER must be set."
        raise ValueError(msg)
    matrix_homeserver = _parse_http_url(raw_matrix_homeserver, env_name="MATRIX_HOMESERVER")
    raw_homeserver_api_url = os.getenv("MINDROOM_PROVISIONING_HOMESERVER_API_URL", "").strip()
    matrix_homeserver_api_url = (
        _parse_http_url(raw_homeserver_api_url, env_name="MINDROOM_PROVISIONING_HOMESERVER_API_URL")
        if raw_homeserver_api_url
        else None
    )
    matrix_server_name = os.getenv("MATRIX_SERVER_NAME", "").strip() or httpx.URL(matrix_homeserver).host
    required_room = _parse_required_room(
        os.getenv("MINDROOM_PROVISIONING_REQUIRED_ROOM"),
        matrix_server_name=matrix_server_name,
    )

    registration_token = _read_secret(
        env_name="MATRIX_REGISTRATION_TOKEN",
        file_env_name="MATRIX_REGISTRATION_TOKEN_FILE",
    )
    if not registration_token:
        msg = "Set MATRIX_REGISTRATION_TOKEN (or MATRIX_REGISTRATION_TOKEN_FILE)."
        raise ValueError(msg)

    state_path = Path(os.getenv("MINDROOM_PROVISIONING_STATE_PATH", DEFAULT_STATE_PATH)).expanduser()
    pair_ttl = _env_int(
        "MINDROOM_PROVISIONING_PAIR_TTL_SECONDS",
        default=DEFAULT_PAIR_CODE_TTL_SECONDS,
        minimum=30,
    )
    poll_interval = _env_int(
        "MINDROOM_PROVISIONING_POLL_INTERVAL_SECONDS",
        default=DEFAULT_PAIR_POLL_INTERVAL_SECONDS,
        minimum=MIN_PAIR_POLL_INTERVAL_SECONDS,
    )

    raw_origins = os.getenv("MINDROOM_PROVISIONING_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    cors_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    if not cors_origins:
        cors_origins = DEFAULT_CORS_ORIGINS.split(",")

    google_oauth_client_id = os.getenv("MINDROOM_GOOGLE_OAUTH_CLIENT_ID", "").strip() or None
    google_oauth_client_secret = _read_secret(
        env_name="MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET",
        file_env_name="MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET_FILE",
    )
    if (google_oauth_client_id is None) != (google_oauth_client_secret is None):
        msg = "MINDROOM_GOOGLE_OAUTH_CLIENT_ID and its client secret must be configured together."
        raise ValueError(msg)

    approve_url = (
        os.getenv("MINDROOM_PROVISIONING_APPROVE_URL", DEFAULT_APPROVE_URL).strip().rstrip("/") or DEFAULT_APPROVE_URL
    )
    raw_forwarded = os.getenv("MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS")
    forwarded_env_name = "MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS"
    if raw_forwarded is None:
        raw_forwarded = os.getenv("FORWARDED_ALLOW_IPS")
        forwarded_env_name = "FORWARDED_ALLOW_IPS"
    forwarded_allow_ips = _parse_forwarded_allow_ips(raw_forwarded, env_name=forwarded_env_name)

    return ServiceConfig(
        matrix_homeserver=matrix_homeserver,
        matrix_server_name=matrix_server_name,
        matrix_ssl_verify=_env_bool("MATRIX_SSL_VERIFY", default=True),
        matrix_registration_token=registration_token,
        state_path=state_path,
        pair_code_ttl_seconds=pair_ttl,
        pair_poll_interval_seconds=poll_interval,
        cors_origins=cors_origins,
        listen_host=os.getenv("MINDROOM_PROVISIONING_HOST", DEFAULT_LISTEN_HOST).strip(),
        listen_port=_env_int("MINDROOM_PROVISIONING_PORT", default=DEFAULT_LISTEN_PORT, minimum=1),
        google_oauth_client_id=google_oauth_client_id,
        google_oauth_client_secret=google_oauth_client_secret,
        approve_url=approve_url,
        forwarded_allow_ips=forwarded_allow_ips,
        required_room=required_room,
        matrix_homeserver_api_url=matrix_homeserver_api_url,
        desktop_pairing_grants=_read_desktop_pairing_grants(
            os.getenv(_DESKTOP_PAIRING_GRANTS_FILE_ENV),
            matrix_server_name=matrix_server_name,
        ),
    )


def _serialize_connection(connection: LocalConnection) -> LocalConnectionOut:
    return LocalConnectionOut(
        id=connection.id,
        client_name=connection.client_name,
        fingerprint=connection.fingerprint,
        namespace=connection.namespace,
        created_at=connection.created_at,
        last_seen_at=connection.last_seen_at,
        revoked_at=connection.revoked_at,
    )


def _upsert_row(
    db: sqlite3.Connection,
    table: Literal["pair_sessions", "connections"],
    row: dict[str, str | None],
) -> None:
    """Insert or replace one record's row; the caller commits."""
    columns = ", ".join(row)
    placeholders = ", ".join(f":{column}" for column in row)
    # The table and column names are this module's constants, never request data.
    db.execute(f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({placeholders})", row)  # noqa: S608


def _save_pair_session(db: sqlite3.Connection, session: PairSession) -> None:
    _upsert_row(
        db,
        "pair_sessions",
        {
            "id": session.id,
            "user_id": session.user_id,
            "pair_code_hash": session.pair_code_hash,
            "status": session.status,
            "created_at": _as_utc_iso(session.created_at),
            "expires_at": _as_utc_iso(session.expires_at),
            "completed_at": _as_utc_iso(session.completed_at),
            "connection_id": session.connection_id,
            "device_secret_hash": session.device_secret_hash,
            "client_name": session.client_name,
            "fingerprint": session.fingerprint,
            "approved_at": _as_utc_iso(session.approved_at),
            "client_ip": session.client_ip,
        },
    )


def _save_connection(db: sqlite3.Connection, connection: LocalConnection) -> None:
    _upsert_row(
        db,
        "connections",
        {
            "id": connection.id,
            "user_id": connection.user_id,
            "client_name": connection.client_name,
            "fingerprint": connection.fingerprint,
            "namespace": connection.namespace,
            "client_secret_hash": connection.client_secret_hash,
            "created_at": _as_utc_iso(connection.created_at),
            "last_seen_at": _as_utc_iso(connection.last_seen_at),
            "revoked_at": _as_utc_iso(connection.revoked_at),
        },
    )


def _pair_session_from_row(item: dict[str, Any]) -> PairSession:
    return PairSession(
        id=item["id"],
        user_id=item["user_id"],
        pair_code_hash=item["pair_code_hash"],
        status=item["status"],
        created_at=_from_utc_iso(item["created_at"]) or _now_utc(),
        expires_at=_from_utc_iso(item["expires_at"]) or _now_utc(),
        device_secret_hash=item["device_secret_hash"],
        client_name=item["client_name"],
        fingerprint=item["fingerprint"],
        completed_at=_from_utc_iso(item.get("completed_at")),
        connection_id=item.get("connection_id"),
        approved_at=_from_utc_iso(item.get("approved_at")),
        # LEGACY_COMPAT: pair sessions persisted before requester addresses were recorded lack client_ip
        # Legacy format: state written by the provisioning service before this change; client_ip is missing.
        # Last legacy release: unversioned service state; replaced by this change.
        # Handling: a missing client_ip loads as None, which the approval page shows as an unknown address.
        # Coverage: tests/test_local_mindroom_provisioning_service.py::test_legacy_state_loads_device_sessions_without_client_ip.
        client_ip=item.get("client_ip"),
    )


def _connection_from_row(item: dict[str, Any]) -> LocalConnection:
    connection_id = item["id"]
    raw_namespace = item.get("namespace")
    # Only a literal "" (the operator-set exemption sentinel, see module
    # docstring) may stay empty. Whitespace-only, null, and missing values
    # fail closed to a derived namespace so a connection can never become
    # namespace-exempt by accident.
    if raw_namespace == "":
        namespace = ""
    elif isinstance(raw_namespace, str) and raw_namespace.strip():
        namespace = raw_namespace.strip().lower()
    else:
        namespace = _derive_namespace(connection_id)
    return LocalConnection(
        id=connection_id,
        user_id=item["user_id"],
        client_name=item["client_name"],
        fingerprint=item["fingerprint"],
        namespace=namespace,
        client_secret_hash=item["client_secret_hash"],
        created_at=_from_utc_iso(item["created_at"]) or _now_utc(),
        last_seen_at=_from_utc_iso(item["last_seen_at"]) or _now_utc(),
        revoked_at=_from_utc_iso(item.get("revoked_at")),
    )


def _delete_excess_connections_unlocked(state: ProvisioningState, owned: list[LocalConnection], *, keep: int) -> None:
    """Delete one user's connections beyond ``keep``, revoked first, then least recently seen; the caller commits."""
    eviction_order = sorted(owned, key=lambda connection: (connection.revoked_at is None, connection.last_seen_at))
    excess = eviction_order[: max(0, len(owned) - keep)]
    for connection in excess:
        del state.connections[connection.id]
    state.db.executemany("DELETE FROM connections WHERE id = ?", [(connection.id,) for connection in excess])


def _open_state_database(state_path: Path) -> sqlite3.Connection:
    """Open the state database in WAL mode, so each commit appends only the rows it changed."""
    # A path still naming the legacy .json file opens the .sqlite3 database beside it, which imports that file.
    database_path = state_path.with_suffix(".sqlite3") if state_path.suffix == ".json" else state_path
    database_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(database_path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    # Like the earlier unsynced state file, a power loss can lose the latest commits, but it never corrupts the database.
    db.execute("PRAGMA synchronous=NORMAL")
    return db


def _create_state_tables(db: sqlite3.Connection, state_path: Path) -> None:
    """Create the tables in a new database; the import below commits with them, so an interrupted start imports again."""
    db.execute("BEGIN IMMEDIATE")
    for statement in STATE_SCHEMA:
        db.execute(statement)
    # LEGACY_COMPAT: provisioning state kept as one JSON file rewritten on every change
    # Legacy format: a JSON object with `pair_sessions` and `connections` lists at the configured state path, by default /var/lib/mindroom-local-provisioning/state.json; selected on the first start with a new database when the `.json` file of the same name exists beside it, or when the configured state path still names that file.
    # Last legacy release: unversioned service state; the service runs from a repository checkout, every revision before this change wrote that file, and this change replaces it with one SQLite row per record.
    # Handling: every record except pair sessions from the removed browser-initiated flow (see the marker in _load_state_unlocked) is imported through the current row readers in the transaction that creates the tables, and the file is never read again; a state path ending in .json opens the .sqlite3 database beside it, so deployments still configured with the old path import the same way and never overwrite the file.
    # Coverage: tests/test_local_mindroom_provisioning_service.py::test_first_start_imports_the_legacy_state_file_once, tests/test_local_mindroom_provisioning_service.py::test_legacy_json_state_path_opens_the_database_beside_it.
    legacy_state_path = state_path.with_suffix(".json")
    if legacy_state_path.exists():
        payload = json.loads(legacy_state_path.read_text(encoding="utf-8"))
        for item in payload.get("pair_sessions", []):
            # Sessions without a device secret come from the removed browser-initiated flow; see _load_state_unlocked.
            if item.get("device_secret_hash") is not None:
                _save_pair_session(db, _pair_session_from_row(item))
        for item in payload.get("connections", []):
            _save_connection(db, _connection_from_row(item))
    db.execute("PRAGMA user_version = 1")
    db.commit()


def _load_state_unlocked(state: ProvisioningState, state_path: Path) -> None:
    db = state.db
    if db.execute("PRAGMA user_version").fetchone()[0] == 0:
        _create_state_tables(db, state_path)

    # LEGACY_COMPAT: pair sessions from the removed browser-initiated flow have no device fields
    # Legacy format: a persisted pair session whose `device_secret_hash` is missing or null, written by the removed `POST /v1/local-mindroom/pair/start` endpoint, either as a state database row or as an entry in the legacy `state.json` that the first start imports; sessions written before device pairing also lack `client_name`, `fingerprint`, and `approved_at`.
    # Last legacy release: v2026.10.222 still wrote such sessions from `pair/start`; the first release containing #2409 writes only device sessions, which v2026.9.330 first introduced.
    # Handling: the state file import skips such sessions and startup deletes such rows, because no remaining endpoint can use them; connections, including ones paired through that flow, load unchanged.
    # Coverage: tests/test_local_mindroom_provisioning_service.py::test_state_drops_browser_initiated_sessions_and_keeps_connections.
    db.execute("DELETE FROM pair_sessions WHERE device_secret_hash IS NULL")
    for row in db.execute("SELECT * FROM pair_sessions"):
        session = _pair_session_from_row(dict(row))
        state.pair_sessions[session.id] = session
        state.pair_session_by_hash[session.pair_code_hash] = session.id
        state.pair_session_by_device_secret_hash[session.device_secret_hash] = session.id
    for row in db.execute("SELECT * FROM connections"):
        connection = _connection_from_row(dict(row))
        state.connections[connection.id] = connection

    for statement in (*_OWNERSHIP_SCHEMA, *_DESKTOP_SHARE_SCHEMA):
        db.execute(statement)
    db.execute("DELETE FROM desktop_pairing_shares WHERE expires_at <= ?", (_as_utc_iso(_now_utc()),))

    # LEGACY_COMPAT: SQLite state predating the namespace claim ledger
    # Legacy format: a provisioning database with connection rows but no claimed_namespaces table.
    # Last legacy release: unversioned service state; this change adds the append-only ledger.
    # Handling: claim each non-empty loaded namespace before startup can evict its connection.
    # Coverage: tests/test_local_mindroom_provisioning_service.py::test_loading_state_over_the_per_user_cap_trims_and_persists_it.
    db.executemany(
        "INSERT OR IGNORE INTO claimed_namespaces (namespace, user_id) VALUES (?, ?)",
        (
            (connection.namespace, connection.user_id)
            for connection in state.connections.values()
            if connection.namespace
        ),
    )
    state.claimed_namespaces = {row["namespace"] for row in db.execute("SELECT namespace FROM claimed_namespaces")}

    # LEGACY_COMPAT: SQLite state predating the exempt-owner ledger
    # Legacy format: connection rows with the literal empty namespace but no exempt_owners table.
    # Last legacy release: unversioned service state; this change adds the append-only ledger.
    # Handling: record every exempt user, even from revoked connections, before startup can evict them.
    # Coverage: tests/test_local_mindroom_provisioning_service.py::test_check_agents_remembers_former_exempt_user.
    db.execute(
        "INSERT OR IGNORE INTO exempt_owners (user_id) SELECT DISTINCT user_id FROM connections WHERE namespace = ''",
    )
    state.exempt_owners = {row["user_id"] for row in db.execute("SELECT user_id FROM exempt_owners")}

    connections_by_user: dict[str, list[LocalConnection]] = {}
    for connection in state.connections.values():
        connections_by_user.setdefault(connection.user_id, []).append(connection)
    for owned in connections_by_user.values():
        _delete_excess_connections_unlocked(state, owned, keep=MAX_CONNECTIONS_PER_USER)
    db.commit()


def _normalize_pair_code(pair_code: str) -> str:
    return pair_code.strip().upper()


def _normalize_homeserver_url(homeserver: str) -> str:
    return homeserver.strip().rstrip("/")


def _expected_user_id(server_name: str, username: str) -> str:
    return f"@{username}:{server_name}"


def _generate_pair_code() -> str:
    left = "".join(secrets.choice(PAIR_CODE_ALPHABET) for _ in range(4))
    right = "".join(secrets.choice(PAIR_CODE_ALPHABET) for _ in range(4))
    return f"{left}-{right}"


def _new_pair_code_unlocked(state: ProvisioningState) -> str:
    """Return a pair code no stored session already uses."""
    while True:
        pair_code = _generate_pair_code()
        if _hash_token(pair_code) not in state.pair_session_by_hash:
            return pair_code


def _is_managed_agent_username_for_namespace(username: str, namespace: str) -> bool:
    """Return whether username matches mindroom_<entity>_<namespace>."""
    suffix = f"_{namespace}"
    return (
        username.startswith(MANAGED_AGENT_USERNAME_PREFIX)
        and username.endswith(suffix)
        and len(username) > len(MANAGED_AGENT_USERNAME_PREFIX) + len(suffix)
    )


def _has_provisioned_namespace_suffix(username: str, claimed_namespaces: set[str]) -> bool:
    """Exclude claimed and generated-looking suffixes when treating a managed username as plain."""
    _, separator, tail = username.removeprefix(MANAGED_AGENT_USERNAME_PREFIX).rpartition("_")
    # Connections evicted before the ledger was added left no claims to backfill.
    return bool(separator) and (tail in claimed_namespaces or _PROVISIONED_NAMESPACE_RE.fullmatch(tail) is not None)


def _is_username_permitted_for_connection(username: str, namespace: str) -> bool:
    """Return whether a connection may register the requested agent username.

    An empty namespace marks a namespace-exempt connection (operator-set, see
    module docstring): the namespace suffix check is skipped, but the managed
    agent prefix is still required. Localpart syntax is validated separately
    in register_agent so it surfaces as 400, not 403.
    """
    if not namespace:
        return username.startswith(MANAGED_AGENT_USERNAME_PREFIX) and len(username) > len(
            MANAGED_AGENT_USERNAME_PREFIX,
        )
    return _is_managed_agent_username_for_namespace(username, namespace)


def _expire_if_needed(session: PairSession, now: datetime) -> None:
    if session.status in ("pending", "approved") and session.expires_at <= now:
        session.status = "expired"


def _prune_pair_sessions_unlocked(state: ProvisioningState, now: datetime, pair_code_ttl_seconds: int) -> None:
    """Remove finished sessions after one more code lifetime to prevent unbounded growth.

    Expired sessions stay one code lifetime past expiry so that an old code or
    poll still reports "expired" (410 / ``status="expired"``) instead of "not
    found" after the CLI renews its code. Connected sessions stay one code
    lifetime past completion so a replayed poll still reports 410. Connections
    are bounded per user when one is created and when state loads instead.
    """
    retain_after = now - timedelta(seconds=pair_code_ttl_seconds)
    finished_ids = []
    for session_id, session in state.pair_sessions.items():
        _expire_if_needed(session, now)
        if session.status == "expired":
            finished_at = session.expires_at
        elif session.status == "connected":
            finished_at = session.completed_at or session.expires_at
        else:
            continue
        if finished_at <= retain_after:
            finished_ids.append(session_id)

    for session_id in finished_ids:
        session = state.pair_sessions.pop(session_id)
        state.pair_session_by_hash.pop(session.pair_code_hash, None)
        state.pair_session_by_device_secret_hash.pop(session.device_secret_hash, None)
    if finished_ids:
        state.db.executemany("DELETE FROM pair_sessions WHERE id = ?", [(session_id,) for session_id in finished_ids])
        state.db.commit()


def _cleanup_rate_limit_buckets_unlocked(
    state: ProvisioningState,
    *,
    now: float,
    stale_seconds: int,
) -> None:
    stale_cutoff = now - stale_seconds
    stale_keys = [key for key, entries in state.rate_limit_buckets.items() if not entries or entries[-1] < stale_cutoff]
    for key in stale_keys:
        state.rate_limit_buckets.pop(key, None)


def _enforce_rate_limit_unlocked(
    state: ProvisioningState,
    *,
    key: str,
    limit: int,
    window_seconds: int,
) -> None:
    now = time.monotonic()
    if now - state.last_rate_limit_cleanup >= RATE_LIMIT_CLEANUP_INTERVAL_SECONDS:
        _cleanup_rate_limit_buckets_unlocked(state, now=now, stale_seconds=RATE_LIMIT_STALE_SECONDS)
        state.last_rate_limit_cleanup = now

    window_start = now - window_seconds
    entries = [value for value in state.rate_limit_buckets.get(key, []) if value >= window_start]
    if len(entries) >= limit:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    entries.append(now)
    state.rate_limit_buckets[key] = entries


def _require_local_client(
    state: ProvisioningState,
    client_id: str | None,
    client_secret: str | None,
) -> LocalConnection:
    if not client_id or not client_secret:
        raise HTTPException(status_code=401, detail="Missing local client credentials")
    connection = state.connections.get(client_id)
    if not connection:
        raise HTTPException(status_code=401, detail="Invalid local client credentials")
    expected_hash = connection.client_secret_hash
    provided_hash = _hash_token(client_secret)
    if not hmac.compare_digest(expected_hash, provided_hash):
        raise HTTPException(status_code=401, detail="Invalid local client credentials")
    if connection.revoked_at:
        raise HTTPException(status_code=403, detail=CONNECTION_REVOKED_DETAIL)
    return connection


def _record_last_seen_unlocked(state: ProvisioningState, connection: LocalConnection, now: datetime) -> None:
    """Refresh last_seen_at, writing the connection's row at most once per LAST_SEEN_RESOLUTION."""
    if now - connection.last_seen_at >= LAST_SEEN_RESOLUTION:
        connection.last_seen_at = now
        _save_connection(state.db, connection)
        state.db.commit()


async def _resolve_required_room_id(client: httpx.AsyncClient, config: ServiceConfig) -> str | None:
    if not config.required_room or not config.required_room.startswith("#"):
        return config.required_room or None
    alias_url = f"{config.homeserver_api_url}/_matrix/client/v3/directory/room/{quote(config.required_room, safe='')}"
    try:
        response = await client.get(alias_url)
    except httpx.HTTPError as exc:
        detail = f"Could not resolve required Matrix room: {type(exc).__name__}"
        raise HTTPException(status_code=502, detail=detail) from None

    try:
        body = response.json()
    except ValueError:
        body = None
    room_id = body.get("room_id") if isinstance(body, dict) else None
    if not response.is_success or not isinstance(room_id, str) or not room_id.startswith("!") or len(room_id) <= 1:
        raise HTTPException(status_code=502, detail="Could not resolve required Matrix room")
    return room_id


def _parse_openid_userinfo_response(response: httpx.Response, *, has_required_room: bool) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    errcode = payload.get("errcode") if isinstance(payload, dict) else None
    if response.status_code == 401 or errcode == "M_UNKNOWN_TOKEN":
        raise HTTPException(status_code=401, detail="Invalid Matrix OpenID token")
    if response.status_code == 403:
        if has_required_room:
            raise HTTPException(status_code=403, detail="Matrix account is not authorized for local provisioning")
        raise HTTPException(status_code=401, detail="Invalid Matrix OpenID token")
    if not response.is_success:
        raise HTTPException(status_code=502, detail="Matrix homeserver OpenID userinfo failed")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=502, detail="Matrix homeserver returned invalid OpenID userinfo response")
    return payload


async def _matrix_openid_userinfo(config: ServiceConfig, openid_token: str) -> str:
    url = f"{config.homeserver_api_url}/_matrix/federation/v1/openid/userinfo"
    async with httpx.AsyncClient(timeout=8, verify=config.matrix_ssl_verify) as client:
        room_id = await _resolve_required_room_id(client, config)
        params = {"access_token": openid_token}
        if room_id is not None:
            params["io.mindroom.room_id"] = room_id
        try:
            response = await client.get(url, params=params)
        except httpx.HTTPError as exc:
            # The token is in the request URL, which httpx errors may include, so report only the error type.
            raise HTTPException(
                status_code=502,
                detail=f"Could not reach Matrix homeserver: {type(exc).__name__}",
            ) from None

    payload = _parse_openid_userinfo_response(response, has_required_room=bool(config.required_room))
    user_id = payload.get("sub")
    if not isinstance(user_id, str) or not user_id.startswith("@"):
        raise HTTPException(status_code=401, detail="Matrix OpenID token has no valid user")
    localpart, _, server_name = user_id[1:].partition(":")
    if not localpart or server_name != config.matrix_server_name:
        raise HTTPException(status_code=401, detail="Matrix OpenID token belongs to another server")
    if localpart.lower().startswith(MANAGED_AGENT_USERNAME_PREFIX):
        raise HTTPException(
            status_code=403,
            detail="Managed agent accounts cannot authenticate to the provisioning service",
        )
    if config.required_room and payload.get("io.mindroom.room_joined") is not True:
        raise HTTPException(status_code=502, detail="Matrix homeserver did not verify required room membership")
    return user_id


async def _register_agent_with_matrix(config: ServiceConfig, payload: RegisterAgentRequest) -> RegisterAgentResponse:
    register_url = f"{config.homeserver_api_url}/_matrix/client/v3/register"
    generated_password = None if payload.password else secrets.token_urlsafe(32)
    request_payload = {
        "username": payload.username,
        "password": payload.password or generated_password,
        "device_name": "mindroom_agent",
        "auth": {
            "type": "m.login.registration_token",
            "token": config.matrix_registration_token,
        },
    }

    try:
        async with httpx.AsyncClient(timeout=10, verify=config.matrix_ssl_verify) as client:
            response = await client.post(register_url, json=request_payload)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Matrix homeserver: {exc}") from exc

    expected_user_id = _expected_user_id(config.matrix_server_name, payload.username)
    if response.is_success:
        try:
            body = response.json()
        except ValueError:
            body = {}
        user_id = body.get("user_id", expected_user_id) if isinstance(body, dict) else expected_user_id
        if not isinstance(user_id, str) or not user_id.startswith("@"):
            user_id = expected_user_id

        access_token = body.get("access_token") if isinstance(body, dict) else None
        if isinstance(access_token, str) and access_token:
            profile_url = f"{config.homeserver_api_url}/_matrix/client/v3/profile/{quote(user_id, safe='')}/displayname"
            headers = {"Authorization": f"Bearer {access_token}"}
            profile_payload = {"displayname": payload.display_name}
            try:
                async with httpx.AsyncClient(timeout=10, verify=config.matrix_ssl_verify) as client:
                    await client.put(profile_url, json=profile_payload, headers=headers)
            except httpx.HTTPError:
                pass

        return RegisterAgentResponse(status="created", user_id=user_id, password=generated_password)

    detail = response.text.strip() or "unknown error"
    errcode = None
    try:
        body = response.json()
        if isinstance(body, dict):
            errcode = body.get("errcode")
            detail = str(body.get("error", detail))
    except ValueError:
        pass

    if errcode == "M_USER_IN_USE":
        return RegisterAgentResponse(status="user_in_use", user_id=expected_user_id)

    raise HTTPException(status_code=502, detail=f"Matrix registration failed: {detail}")


async def _verify_openid_user(
    request: Request,
    x_matrix_openid_token: Annotated[str | None, Header(alias=OPENID_TOKEN_HEADER)] = None,
) -> str:
    token = x_matrix_openid_token.strip() if x_matrix_openid_token else ""
    if not token:
        raise HTTPException(status_code=401, detail="Missing Matrix OpenID token")
    # Bound homeserver lookups per client address so invalid tokens cannot amplify traffic.
    state = _runtime_state_from_request(request)
    remote = request.client.host if request.client else "unknown"
    async with state.lock:
        _enforce_rate_limit_unlocked(
            state,
            key=f"auth:homeserver-lookup:{remote}",
            limit=HOMESERVER_TOKEN_LOOKUP_LIMIT_PER_MINUTE,
            window_seconds=60,
        )
    return await _matrix_openid_userinfo(_service_config_from_request(request), token)


def _service_config_from_request(request: Request) -> ServiceConfig:
    return request.app.state.service_config


def _runtime_state_from_request(request: Request) -> ProvisioningState:
    return request.app.state.runtime_state


router = APIRouter()


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {"status": "ok"}


def _create_connection_unlocked(
    state: ProvisioningState,
    *,
    user_id: str,
    client_name: str,
    fingerprint: str,
    now: datetime,
) -> tuple[LocalConnection, str]:
    """Create a local connection and return it with its one-time plaintext secret; the caller commits.

    Keeps the user within MAX_CONNECTIONS_PER_USER, deleting one of their connections when they are at the limit.
    """
    owned = [connection for connection in state.connections.values() if connection.user_id == user_id]
    _delete_excess_connections_unlocked(state, owned, keep=MAX_CONNECTIONS_PER_USER - 1)
    client_secret = secrets.token_urlsafe(32)
    connection = LocalConnection(
        id=secrets.token_urlsafe(18),
        user_id=user_id,
        client_name=client_name.strip(),
        fingerprint=fingerprint.strip(),
        namespace=_generate_connection_namespace(state),
        client_secret_hash=_hash_token(client_secret),
        created_at=now,
        last_seen_at=now,
    )
    state.connections[connection.id] = connection
    _save_connection(state.db, connection)
    state.db.execute(
        "INSERT INTO claimed_namespaces (namespace, user_id) VALUES (?, ?)",
        (connection.namespace, user_id),
    )
    state.claimed_namespaces.add(connection.namespace)
    return connection, client_secret


def _live_pair_session_by_code_unlocked(state: ProvisioningState, pair_code: str, now: datetime) -> PairSession:
    session_id = state.pair_session_by_hash.get(_hash_token(_normalize_pair_code(pair_code)))
    session = state.pair_sessions.get(session_id) if session_id else None
    if session is None:
        raise HTTPException(status_code=404, detail="Pair code not found")
    _expire_if_needed(session, now)
    if session.status == "expired":
        raise HTTPException(status_code=410, detail="Pair code expired")
    if session.status == "connected":
        raise HTTPException(status_code=409, detail="Pair code already used")
    return session


def _device_session_out(session: PairSession) -> DevicePairSessionOut:
    if session.status not in ("pending", "approved"):
        raise HTTPException(status_code=500, detail="Corrupt pair session")
    return DevicePairSessionOut(
        client_name=session.client_name,
        client_ip=session.client_ip,
        created_at=session.created_at,
        expires_at=session.expires_at,
        status=session.status,
    )


@router.post("/v1/local-mindroom/pair/device/start", response_model=DevicePairStartResponse)
async def start_device_pair(
    request: Request,
    payload: DevicePairStartRequest,
    config: Annotated[ServiceConfig, Depends(_service_config_from_request)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> DevicePairStartResponse:
    """Start pairing from a local client; a signed-in browser user approves it later."""
    now = _now_utc()
    client_ip = request.client.host if request.client else None
    remote = client_ip or "unknown"
    device_secret = secrets.token_urlsafe(32)
    async with state.lock:
        _prune_pair_sessions_unlocked(state, now, config.pair_code_ttl_seconds)
        _enforce_rate_limit_unlocked(state, key=f"pair:device:start:{remote}", limit=10, window_seconds=60)
        pair_code = _new_pair_code_unlocked(state)
        session = PairSession(
            id=secrets.token_urlsafe(18),
            user_id=None,
            pair_code_hash=_hash_token(pair_code),
            status="pending",
            created_at=now,
            expires_at=now + timedelta(seconds=config.pair_code_ttl_seconds),
            device_secret_hash=_hash_token(device_secret),
            client_name=payload.client_name.strip(),
            fingerprint=payload.client_pubkey_or_fingerprint.strip(),
            client_ip=client_ip,
        )
        state.pair_sessions[session.id] = session
        state.pair_session_by_hash[session.pair_code_hash] = session.id
        state.pair_session_by_device_secret_hash[session.device_secret_hash] = session.id
        _save_pair_session(state.db, session)
        state.db.commit()
    return DevicePairStartResponse(
        pair_code=pair_code,
        device_secret=device_secret,
        approve_url=f"{config.approve_url}?{urlencode({'code': pair_code})}",
        expires_at=session.expires_at,
        poll_interval_seconds=config.pair_poll_interval_seconds,
    )


@router.post("/v1/local-mindroom/pair/device/inspect", response_model=DevicePairSessionOut)
async def inspect_device_pair(
    payload: DevicePairCodeRequest,
    user_id: Annotated[str, Depends(_verify_openid_user)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> DevicePairSessionOut:
    """Describe the machine waiting behind a device code before the user approves it."""
    async with state.lock:
        _enforce_rate_limit_unlocked(state, key=f"pair:device:inspect:{user_id}", limit=20, window_seconds=60)
        return _device_session_out(_live_pair_session_by_code_unlocked(state, payload.pair_code, _now_utc()))


@router.post("/v1/local-mindroom/pair/device/approve", response_model=DevicePairSessionOut)
async def approve_device_pair(
    payload: DevicePairCodeRequest,
    user_id: Annotated[str, Depends(_verify_openid_user)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> DevicePairSessionOut:
    """Bind a waiting device session to the approving Matrix user."""
    now = _now_utc()
    async with state.lock:
        _enforce_rate_limit_unlocked(state, key=f"pair:device:approve:{user_id}", limit=20, window_seconds=60)
        session = _live_pair_session_by_code_unlocked(state, payload.pair_code, now)
        if session.status == "approved" and session.user_id != user_id:
            raise HTTPException(status_code=409, detail="Pair code already approved")
        if session.status == "pending":
            session.status = "approved"
            session.user_id = user_id
            session.approved_at = now
            session.expires_at = max(session.expires_at, now + timedelta(seconds=APPROVED_CLAIM_GRACE_SECONDS))
            _save_pair_session(state.db, session)
            state.db.commit()
        return _device_session_out(session)


@router.post("/v1/local-mindroom/pair/device/poll", response_model=DevicePairPollResponse)
async def poll_device_pair(
    request: Request,
    payload: DevicePairPollRequest,
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> DevicePairPollResponse:
    """Report device pairing progress and hand out credentials once after approval."""
    now = _now_utc()
    remote = request.client.host if request.client else "unknown"
    device_secret_hash = _hash_token(payload.device_secret)
    async with state.lock:
        session_id = state.pair_session_by_device_secret_hash.get(device_secret_hash)
        session = state.pair_sessions.get(session_id) if session_id else None
        # Known devices are limited first so polls this rejects do not use up the address budget shared behind a NAT.
        # Unknown secrets get no bucket of their own, so random secrets cannot grow the rate-limit state.
        if session is not None:
            _enforce_rate_limit_unlocked(
                state,
                key=f"pair:device:poll:secret:{device_secret_hash}",
                limit=DEVICE_POLL_LIMIT_PER_SECRET_PER_MINUTE,
                window_seconds=60,
            )
        _enforce_rate_limit_unlocked(
            state,
            key=f"pair:device:poll:{remote}",
            limit=DEVICE_POLL_LIMIT_PER_ADDRESS_PER_MINUTE,
            window_seconds=60,
        )
        if session is None:
            raise HTTPException(status_code=404, detail="Pair session not found")
        _expire_if_needed(session, now)
        if session.status == "connected":
            raise HTTPException(status_code=410, detail=PAIR_SESSION_ALREADY_CLAIMED_DETAIL)
        if session.status in ("pending", "expired"):
            return DevicePairPollResponse(status=session.status, expires_at=session.expires_at)
        if session.user_id is None:
            raise HTTPException(status_code=500, detail="Corrupt pair session")
        connection, client_secret = _create_connection_unlocked(
            state,
            user_id=session.user_id,
            client_name=session.client_name,
            fingerprint=session.fingerprint,
            now=now,
        )
        session.status = "connected"
        session.completed_at = now
        session.connection_id = connection.id
        _save_pair_session(state.db, session)
        state.db.commit()
    return DevicePairPollResponse(
        status="connected",
        client_id=connection.id,
        client_secret=client_secret,
        namespace=connection.namespace,
        owner_user_id=session.user_id,
        connection=_serialize_connection(connection),
    )


@router.get("/v1/local-mindroom/connections", response_model=ConnectionsResponse)
async def list_connections(
    response: Response,
    user_id: Annotated[str, Depends(_verify_openid_user)],
    config: Annotated[ServiceConfig, Depends(_service_config_from_request)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> ConnectionsResponse:
    """List local connections and desktop pairing shares for the authenticated Matrix user."""
    async with state.lock:
        _enforce_rate_limit_unlocked(state, key=f"connections:list:{user_id}", limit=60, window_seconds=60)
        connections = [_serialize_connection(c) for c in state.connections.values() if c.user_id == user_id]
        grants = [
            agent_id
            for agent_id in config.desktop_pairing_grants.get(user_id, ())
            if not _has_provisioned_namespace_suffix(agent_id[1:].partition(":")[0], state.claimed_namespaces)
        ]
        shares = _list_desktop_shares(state, config.matrix_server_name, user_id)
    # Only plain identities have a safe legacy representation.
    grants.extend(share.user_id for share in shares if share.namespace == "")
    response.headers["Cache-Control"] = "private, no-store"
    return ConnectionsResponse(
        connections=connections,
        desktop_pairing_grants=list(dict.fromkeys(grants)),
        desktop_pairing_shares=shares,
    )


def _desktop_share_name(user_id: str, namespace: str, server: str, claimed_namespaces: set[str]) -> str | None:
    localpart = _canonical_localpart(user_id, server)
    if localpart is None or not _is_username_permitted_for_connection(localpart, namespace):
        return None
    if namespace:
        if re.fullmatch(r"[a-z0-9]{4,32}", namespace) is None:
            return None
        localpart = localpart.removesuffix(f"_{namespace}")
    elif _has_provisioned_namespace_suffix(localpart, claimed_namespaces):
        return None
    if not _DESKTOP_PAIRING_AGENT_RE.fullmatch(localpart):
        return None
    name = localpart.removeprefix(MANAGED_AGENT_USERNAME_PREFIX)
    return name if name not in {"router", "user", "_shared"} else None


def _list_desktop_shares(state: ProvisioningState, server: str, user_id: str) -> list[DesktopPairingShareOut]:
    rows = state.db.execute(
        "SELECT connection_id, namespace, user_id FROM desktop_pairing_shares "
        "WHERE recipient_id = ? AND expires_at > ? ORDER BY user_id",
        (user_id, _as_utc_iso(_now_utc())),
    )
    shares = {}
    for connection_id, namespace, agent_id in rows:
        link = state.connections.get(connection_id)
        if link is None or link.revoked_at is not None or link.user_id == user_id or link.namespace != namespace:
            continue
        if (name := _desktop_share_name(agent_id, namespace, server, state.claimed_namespaces)) is not None:
            shares[agent_id] = DesktopPairingShareOut(user_id=agent_id, agent_name=name, namespace=namespace)
    return list(shares.values())


async def _verify_desktop_share_proofs(config: ServiceConfig, shares: list[_DesktopShareIn]) -> None:
    if not shares:
        return
    base = config.homeserver_api_url
    try:
        async with asyncio.timeout(8), httpx.AsyncClient(verify=config.matrix_ssl_verify) as client:
            # Recheck subjects on both sides of the capability probe, like the bound OpenID session verifier.
            for after_probe in (False, True):
                if after_probe:
                    response = await client.get(f"{base}/_matrix/client/versions")
                    versions = response.json() if response.status_code == 200 else None
                    features = versions.get("unstable_features") if isinstance(versions, dict) else None
                    if not isinstance(features, dict) or features.get("io.mindroom.openid_audience") is not True:
                        raise HTTPException(status_code=503, detail="Matrix OpenID audience binding is unavailable")
                for share in shares:
                    response = await client.get(
                        f"{base}/_matrix/federation/v1/openid/userinfo",
                        params={"access_token": share.openid_token, "io.mindroom.audience": _DESKTOP_SHARE_AUDIENCE},
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        raise HTTPException(status_code=502, detail="Matrix agent OpenID verifier is unavailable")
                    subject = response.json() if response.status_code == 200 else None
                    if not isinstance(subject, dict) or subject.get("sub") != share.user_id:
                        raise HTTPException(status_code=403, detail="Invalid Matrix agent OpenID proof")
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError):
        # Exceptions can contain a token-bearing URL or upstream data. Never propagate them.
        raise HTTPException(status_code=502, detail="Matrix agent OpenID verification failed") from None


async def _read_desktop_shares(request: Request) -> list[_DesktopShareIn]:
    # Avoid FastAPI's automatic validation errors, which would echo the proof input.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _DESKTOP_SHARE_MAX_BYTES:
            raise HTTPException(status_code=413, detail="Desktop pairing share snapshot is too large")
        body.extend(chunk)
    try:
        return _DesktopSharesIn.model_validate_json(body).shares
    except ValidationError:
        raise HTTPException(status_code=422, detail="Invalid desktop pairing share snapshot") from None


@router.put("/v1/local-mindroom/desktop-pairing-shares", status_code=204)
async def replace_desktop_pairing_shares(
    request: Request,
    config: Annotated[ServiceConfig, Depends(_service_config_from_request)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
    x_local_mindroom_client_id: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Id")] = None,
    x_local_mindroom_client_secret: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Secret")] = None,
) -> Response:
    """Atomically replace one linked install's leased discovery, after proving each exact agent."""
    credentials = (x_local_mindroom_client_id, x_local_mindroom_client_secret)
    async with state.lock:
        link = _require_local_client(state, *credentials)
        remote = request.client.host if request.client else "unknown"
        _enforce_rate_limit_unlocked(state, key=f"desktop-share:link:{link.id}", limit=10, window_seconds=60)
        _enforce_rate_limit_unlocked(state, key=f"desktop-share:remote:{remote}", limit=30, window_seconds=60)
        namespace = link.namespace

    shares = await _read_desktop_shares(request)
    if len({share.user_id for share in shares}) != len(shares):
        raise HTTPException(status_code=422, detail="Duplicate desktop pairing share agents")
    server = config.matrix_server_name
    for share in shares:
        if _desktop_share_name(share.user_id, namespace, server, state.claimed_namespaces) is None:
            raise HTTPException(status_code=403, detail="Invalid agent for this desktop pairing share")
        recipients = share.recipients
        if len(recipients) != len(set(recipients)) or any(
            (localpart := _canonical_localpart(user, server)) is None
            or localpart.startswith(MANAGED_AGENT_USERNAME_PREFIX)
            for user in recipients
        ):
            raise HTTPException(status_code=422, detail="Invalid desktop pairing share recipients")

    await _verify_desktop_share_proofs(config, shares)
    async with state.lock:
        if _require_local_client(state, *credentials).namespace != namespace or any(
            _desktop_share_name(share.user_id, namespace, server, state.claimed_namespaces) is None for share in shares
        ):
            raise HTTPException(status_code=403, detail="Desktop pairing share scope changed")
        now = _now_utc()
        expiry = _as_utc_iso(now + _DESKTOP_SHARE_LEASE)
        with state.db:
            state.db.execute("DELETE FROM desktop_pairing_shares WHERE expires_at <= ?", (_as_utc_iso(now),))
            state.db.execute("DELETE FROM desktop_pairing_shares WHERE connection_id = ?", (link.id,))
            state.db.executemany(
                "INSERT INTO desktop_pairing_shares VALUES (?, ?, ?, ?, ?)",
                (
                    (link.id, namespace, share.user_id, recipient, expiry)
                    for share in shares
                    for recipient in share.recipients
                    if recipient != link.user_id
                ),
            )
    return Response(status_code=204)


@router.post("/v1/local-mindroom/check-agents", response_model=CheckAgentsResponse)
async def check_agents(
    payload: CheckAgentsRequest,
    response: Response,
    user_id: Annotated[str, Depends(_verify_openid_user)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> CheckAgentsResponse:
    """Report which requested agent localparts the authenticated Matrix user owns.

    This assumes the deployment reserves registration of ``mindroom_*`` accounts to this provisioning service.
    An active exempt connection confers plain-name ownership only if its user is the sole recorded exempt owner.
    The exemption omits names whose last underscore-separated segment looks like a provisioned namespace
    (for example, ``mindroom_web_research``).
    """
    owned_usernames: list[str] = []
    async with state.lock:
        _enforce_rate_limit_unlocked(state, key=f"agents:check:{user_id}", limit=60, window_seconds=60)
        active = [c for c in state.connections.values() if c.user_id == user_id and c.revoked_at is None]
        namespaces = {c.namespace for c in active if c.namespace}
        exempt = any(c.namespace == "" for c in active) and state.exempt_owners == {user_id}
        for lower in dict.fromkeys(username.lower() for username in payload.usernames):
            if not MATRIX_LOCALPART_RE.match(lower) or not lower.startswith(MANAGED_AGENT_USERNAME_PREFIX):
                continue
            rest = lower[len(MANAGED_AGENT_USERNAME_PREFIX) :]
            if not rest or rest == "router":
                continue
            if any(_is_managed_agent_username_for_namespace(lower, ns) for ns in namespaces) or (
                exempt and not _has_provisioned_namespace_suffix(lower, state.claimed_namespaces)
            ):
                owned_usernames.append(lower)

    response.headers["Cache-Control"] = "private, no-store"
    return CheckAgentsResponse(owned_usernames=owned_usernames)


@router.delete("/v1/local-mindroom/connections/{connection_id}", response_model=RevokeConnectionResponse)
async def revoke_connection(
    connection_id: str,
    user_id: Annotated[str, Depends(_verify_openid_user)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
) -> RevokeConnectionResponse:
    """Revoke a previously paired local client connection."""
    now = _now_utc()
    async with state.lock:
        _enforce_rate_limit_unlocked(state, key=f"connections:revoke:{user_id}", limit=20, window_seconds=60)
        connection = state.connections.get(connection_id)
        if not connection or connection.user_id != user_id:
            raise HTTPException(status_code=404, detail="Connection not found")
        connection.revoked_at = now
        connection.last_seen_at = now
        _save_connection(state.db, connection)
        state.db.commit()

    return RevokeConnectionResponse(revoked=True, connection_id=connection_id)


@router.post(
    "/v1/local-mindroom/register-agent",
    response_model=RegisterAgentResponse,
    response_model_exclude_none=True,
)
async def register_agent(
    payload: RegisterAgentRequest,
    config: Annotated[ServiceConfig, Depends(_service_config_from_request)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
    x_local_mindroom_client_id: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Id")] = None,
    x_local_mindroom_client_secret: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Secret")] = None,
) -> RegisterAgentResponse:
    """Register an agent account server-side for an authenticated local client."""
    now = _now_utc()
    configured_homeserver = _normalize_homeserver_url(config.matrix_homeserver)
    requested_homeserver = _normalize_homeserver_url(payload.homeserver)
    if requested_homeserver != configured_homeserver:
        msg = (
            "Invalid homeserver for this provisioning service. "
            f"Expected {configured_homeserver}, got {requested_homeserver}."
        )
        raise HTTPException(status_code=400, detail=msg)

    # 400, not 403: clients treat 403 as an authorization problem, but a
    # malformed localpart can only be fixed by changing the agent name.
    if MATRIX_LOCALPART_RE.match(payload.username) is None:
        raise HTTPException(
            status_code=400,
            detail="Requested username is not a valid Matrix localpart (allowed: a-z 0-9 . _ = / + -)",
        )

    async with state.lock:
        connection = _require_local_client(state, x_local_mindroom_client_id, x_local_mindroom_client_secret)
        _enforce_rate_limit_unlocked(state, key=f"register:agent:{connection.id}", limit=60, window_seconds=60)
        if not _is_username_permitted_for_connection(payload.username, connection.namespace):
            raise HTTPException(
                status_code=403,
                detail=NAMESPACE_MISMATCH_DETAIL,
            )
        _record_last_seen_unlocked(state, connection, now)

    return await _register_agent_with_matrix(config, payload)


@router.post("/v1/local-mindroom/heartbeat", response_model=HeartbeatResponse)
async def heartbeat(
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
    x_local_mindroom_client_id: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Id")] = None,
    x_local_mindroom_client_secret: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Secret")] = None,
) -> HeartbeatResponse:
    """Record that an authenticated local client is still running."""
    now = _now_utc()
    async with state.lock:
        connection = _require_local_client(state, x_local_mindroom_client_id, x_local_mindroom_client_secret)
        _enforce_rate_limit_unlocked(state, key=f"heartbeat:{connection.id}", limit=10, window_seconds=60)
        _record_last_seen_unlocked(state, connection, now)
    return HeartbeatResponse(status="ok")


@router.get("/v1/local-mindroom/oauth/google-client", response_model=GoogleOAuthClientResponse)
async def google_oauth_client(
    response: Response,
    config: Annotated[ServiceConfig, Depends(_service_config_from_request)],
    state: Annotated[ProvisioningState, Depends(_runtime_state_from_request)],
    x_local_mindroom_client_id: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Id")] = None,
    x_local_mindroom_client_secret: Annotated[str | None, Header(alias="X-Local-MindRoom-Client-Secret")] = None,
) -> GoogleOAuthClientResponse:
    """Return the Google installed-app client to one paired local runtime."""
    now = _now_utc()
    async with state.lock:
        connection = _require_local_client(state, x_local_mindroom_client_id, x_local_mindroom_client_secret)
        _enforce_rate_limit_unlocked(state, key=f"oauth:google-client:{connection.id}", limit=60, window_seconds=60)
        _record_last_seen_unlocked(state, connection, now)

    if not config.google_oauth_client_id or not config.google_oauth_client_secret:
        raise HTTPException(status_code=503, detail="Google OAuth client is not configured")
    response.headers["Cache-Control"] = "no-store"
    return GoogleOAuthClientResponse(
        client_id=config.google_oauth_client_id,
        client_secret=config.google_oauth_client_secret,
    )


def create_app(config: ServiceConfig | None = None) -> FastAPI:
    """Create the standalone provisioning FastAPI app."""
    service_config = config or _load_service_config_from_env()
    # httpx logs full request URLs at INFO, and the OpenID userinfo URL carries the token in its query string.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db = _open_state_database(service_config.state_path)
        try:
            runtime_state = _new_runtime_state(db)
            app.state.service_config = service_config
            app.state.runtime_state = runtime_state
            async with runtime_state.lock:
                _load_state_unlocked(runtime_state, service_config.state_path)
            yield
        finally:
            db.close()

    app = FastAPI(title="MindRoom Local Provisioning Service", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=service_config.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", OPENID_TOKEN_HEADER],
    )
    app.include_router(router)
    return app


def main() -> None:
    """Run the provisioning API with uvicorn."""
    config = _load_service_config_from_env()
    app = create_app(config)
    uvicorn.run(
        app,
        host=config.listen_host,
        port=config.listen_port,
        proxy_headers=bool(config.forwarded_allow_ips),
        forwarded_allow_ips=list(config.forwarded_allow_ips),
    )


if __name__ == "__main__":
    main()

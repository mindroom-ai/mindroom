"""Trusted response-turn identity and ephemeral CLI bearer grants."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.events import ReportedCall

__all__ = [
    "CONFIG_RELOAD_CALL",
    "MAX_CLI_GRANT_LIFETIME_NS",
    "RELOAD_STOPPED",
    "CliAuthenticationError",
    "CliBashWindowRequiredError",
    "CliCallConflictError",
    "CliCatalogReloadedError",
    "CliGrant",
    "CliOperationError",
    "CliOperationOwner",
    "CliShuttingDownError",
    "CliTurnOwner",
    "ScopedAgentCliEndpoint",
    "TurnToolBridge",
    "TurnToolRegistry",
    "cli_turn_owner",
    "headless_agent_cli_endpoint",
    "reload_stop_text",
    "scoped_agent_cli_endpoint",
]

import hashlib
import hmac
import secrets
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterator

    from mindroom.agent_cli.protocol import AgentCliOperation
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.tool_system.runtime_context import DetachedToolRuntime, ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

MAX_CLI_GRANT_LIFETIME_NS = 24 * 60 * 60 * 1_000_000_000
_DUMMY_DIGEST = hashlib.sha256(b"mindroom-agent-cli-invalid-token").digest()


class CliCallConflictError(ValueError):
    """A live call ID was reused with a different qualified key or arguments."""


class CliBashWindowRequiredError(ValueError):
    """A tool call or describe named no Bash window of its turn that still admits calls."""


class CliOperationError(ValueError):
    """A caller-safe rejection whose message is relayed to the CLI."""


# The control call a minimal turn reports once a config reload refused a call, which stops its run, and the key of
# its run's metadata that holds why the run ended.
CONFIG_RELOAD_CALL = "mindroom:config_reload"


def reload_stop_text(controls: Sequence[ReportedCall]) -> str | None:
    """Return the visible explanation when a config reload ended an attempt."""
    return next((call.result for call in controls if call.tool_name == CONFIG_RELOAD_CALL), None)


RELOAD_STOPPED = (
    "MindRoom's configuration was reloaded while this turn ran, so the turn stopped: a MindRoom call it made did not "
    "run. A new turn runs under the reloaded configuration."
)


class CliCatalogReloadedError(CliOperationError):
    """A config reload changed what the turn's CLI tools were built from: the call does not run, nor any later one."""


@dataclass(frozen=True, slots=True)
class CliTurnOwner:
    """Server-derived identity for one response generation."""

    execution_identity: ToolExecutionIdentity
    turn_id: str
    generation: str


def cli_turn_owner(
    runtime_context: ToolRuntimeContext | None,
    turn_context: ResponseTurnContext,
    *,
    detached: DetachedToolRuntime | None = None,
) -> CliTurnOwner:
    """Build one owner only from matching trusted runtime objects."""
    if runtime_context is None:
        return _headless_cli_turn_owner(detached, turn_context)
    if runtime_context.agent_name not in runtime_context.config.agents:
        msg = "CLI turn owner requires an agent dispatch"
        raise ValueError(msg)
    if runtime_context.agent_name != turn_context.entity_label:
        msg = "CLI turn owner agent identity does not match"
        raise ValueError(msg)
    expected = (
        (runtime_context.requester_id, turn_context.requester_id, "requester"),
        (runtime_context.room_id, turn_context.room_id, "room"),
        (runtime_context.session_id, turn_context.session_id, "session"),
        (runtime_context.resolved_thread_id, turn_context.thread_id, "thread"),
        # A delegated child's turn replies to no event, while its runtime keeps
        # the parent's reply target for Matrix tools.
        *(
            ((runtime_context.reply_to_event_id, turn_context.reply_to_event_id, "reply target"),)
            if turn_context.reply_to_event_id is not None
            else ()
        ),
    )
    for runtime_value, turn_value, label in expected:
        if runtime_value != turn_value:
            msg = f"CLI turn owner {label} identity does not match"
            raise ValueError(msg)
    if runtime_context.correlation_id is not None and runtime_context.correlation_id != turn_context.correlation_id:
        msg = "CLI turn owner correlation identity does not match"
        raise ValueError(msg)
    turn_id = runtime_context.membership_turn_id or runtime_context.turn_id
    required = (
        (turn_id, "turn"),
        (turn_context.run_id, "generation"),
        (runtime_context.requester_id, "requester"),
        (runtime_context.room_id, "room"),
        (runtime_context.session_id, "session"),
    )
    for value, label in required:
        if not value:
            msg = f"CLI turn owner requires a non-empty {label} identity"
            raise ValueError(msg)
    return CliTurnOwner(
        execution_identity=runtime_context.execution_identity,
        turn_id=cast("str", turn_id),
        generation=cast("str", turn_context.run_id),
    )


def _headless_cli_turn_owner(
    detached: DetachedToolRuntime | None,
    turn: ResponseTurnContext,
) -> CliTurnOwner:
    msg = "CLI turn owner requires matching headless requester and turn identities"
    if detached is None:
        raise ValueError(msg)
    identity = detached.execution_identity
    requester = detached.requester_id
    if (
        headless_agent_cli_endpoint(identity) is None
        or turn.execution_identity != identity
        or turn.room_id is not None
        or identity.agent_name != turn.entity_label
        or not requester
        or identity.requester_id != requester
        or turn.requester_id != requester
        or not identity.session_id
        or identity.session_id != turn.session_id
        or not turn.correlation_id
        or not turn.run_id
    ):
        raise ValueError(msg)
    return CliTurnOwner(identity, turn.correlation_id, turn.run_id)


class CliAuthenticationError(ValueError):
    """Raised when a response's bearer grant is absent, expired, or revoked."""


class CliShuttingDownError(RuntimeError):
    """The process is shutting down before a receipt can settle."""


@dataclass(frozen=True, slots=True)
class CliGrant:
    """One raw bearer returned to the response's shell setup exactly once."""

    raw_token: str = field(repr=False)
    expires_at_ns: int


@dataclass(frozen=True, slots=True)
class _GrantRecord:
    digest: bytes
    expires_at_ns: int


class TurnToolBridge:
    """Ephemeral bearer authority owned by one verified response turn."""

    def __init__(self, owner: CliTurnOwner) -> None:
        self.owner = owner
        self._grant: _GrantRecord | None = None
        self._revoked = False

    def issue(self, *, now_ns: int, expires_at_ns: int) -> CliGrant:
        """Mint a non-extendable grant whose raw token is never retained."""
        if now_ns < 0 or expires_at_ns <= now_ns:
            msg = "CLI grant expiry must be later than issuance"
            raise ValueError(msg)
        if self._grant is not None or self._revoked:
            msg = "A CLI turn can issue only one grant"
            raise RuntimeError(msg)
        expiry = min(expires_at_ns, now_ns + MAX_CLI_GRANT_LIFETIME_NS)
        raw_token = f"mrcli_{secrets.token_urlsafe(32)}"
        self._grant = _GrantRecord(hashlib.sha256(raw_token.encode()).digest(), expiry)
        return CliGrant(raw_token=raw_token, expires_at_ns=expiry)

    def authenticate(self, raw_token: str, *, now_ns: int) -> CliTurnOwner:
        """Resolve bearer authority; possession does not authenticate the caller's host."""
        digest = hashlib.sha256(raw_token.encode()).digest()
        record = self._grant
        candidate = record.digest if record is not None else _DUMMY_DIGEST
        digest_matches = hmac.compare_digest(digest, candidate)
        valid = record is not None and digest_matches and not self._revoked and now_ns < record.expires_at_ns
        if not valid:
            msg = "Agent CLI authority is unavailable"
            raise CliAuthenticationError(msg)
        return self.owner

    def revoke(self) -> None:
        """Revoke this turn's bearer when its response ends."""
        self._revoked = True


class CliOperationOwner(Protocol):
    """Registered response owner; transport never executes prepared tools."""

    owner: CliTurnOwner

    @property
    def gateway_only(self) -> bool:
        """Whether the shell's grant is scoped to the isolated gateway listener."""
        ...

    def authenticate(self, raw_token: str, *, now_ns: int) -> CliTurnOwner:
        """Validate the response's ephemeral bearer authority."""
        ...

    def begin_shutdown(self) -> None:
        """End receipt polls and negotiated streams without revoking the grant."""
        ...

    def revoke(self) -> None:
        """Fence authority before response-owned teardown."""
        ...

    async def operation(self, operation: AgentCliOperation, *, window: str | None) -> dict[str, object]:
        """Read metadata, or enqueue one owned operation from the shell command that opened ``window``."""
        ...

    async def get_call(
        self,
        call_id: str,
        *,
        wait: float = 0.0,
        after_progress: int | None = None,
        window: str | None = None,
    ) -> dict[str, object]:
        """Read one exact-owner receipt, optionally long-polling for settlement or progress."""
        ...

    def get_call_result(self, call_id: str, *, window: str | None) -> bytes:
        """Read a referenced result while its owning command window is open."""
        ...

    async def cancel_call(self, call_id: str, *, window: str | None = None) -> dict[str, object]:
        """Idempotently cancel one exact-owner call without requiring a free capacity slot."""
        ...

    def stream_call(
        self,
        call_id: str,
        *,
        window: str | None,
        authorize_drain: Callable[[], bool] | None = None,
    ) -> AsyncGenerator[dict[str, object] | None]:
        """Return frames through the receipt, or yield None for an authenticated, negotiated handoff."""
        ...

    async def write_stdin(self, call_id: str, seq: int, data: str, *, eof: bool, window: str | None) -> bool:
        """Write one numbered base64 chunk to the stdin of a streamed call's command; False once it takes no more."""
        ...


class TurnToolRegistry:
    """One listener's live turn registrations, with no global execution lock."""

    def __init__(self) -> None:
        self._owners: list[CliOperationOwner] = []
        self._closed = False
        self._shutting_down = False

    def register(self, owner: CliOperationOwner) -> None:
        """Register only a response-created owner while transport is available."""
        if self._closed:
            msg = "Agent CLI registry is closed"
            raise CliAuthenticationError(msg)
        if self._shutting_down:
            owner.begin_shutdown()
        self._owners.append(owner)

    def unregister(self, owner: CliOperationOwner) -> None:
        """Remove an owner after revocation and response cleanup."""
        if owner in self._owners:
            self._owners.remove(owner)

    def resolve(self, authorization: str | None, *, now_ns: int, allow_gateway_only: bool = True) -> CliOperationOwner:
        """Resolve a bearer for this listener; caller-supplied worker or owner fields are ignored."""
        if (
            authorization is not None
            and authorization.startswith("Bearer ")
            and len(authorization) <= 4096
            and not self._closed
        ):
            token = authorization.removeprefix("Bearer ")
            for owner in self._owners:
                if not allow_gateway_only and owner.gateway_only:
                    continue
                try:
                    owner.authenticate(token, now_ns=now_ns)
                except CliAuthenticationError:
                    continue
                return owner
        msg = "Agent CLI authority is unavailable"
        raise CliAuthenticationError(msg)

    def begin_shutdown(self) -> None:
        """Release waiting transport requests while leaving grants valid for settling work."""
        if self._shutting_down:
            return
        self._shutting_down = True
        for owner in self._owners:
            owner.begin_shutdown()

    def close(self) -> None:
        """Fence new registrations and revoke grants; response owners drain work."""
        self._closed = True
        for owner in self._owners:
            owner.revoke()


@dataclass(frozen=True, slots=True)
class ScopedAgentCliEndpoint:
    """The transport and registry owned by one detached turn and its subagents."""

    registry: TurnToolRegistry
    base_url: str


_SCOPED_CLI_ENDPOINT: ContextVar[ScopedAgentCliEndpoint | None] = ContextVar(
    "mindroom_scoped_cli_endpoint",
    default=None,
)


@contextmanager
def scoped_agent_cli_endpoint(endpoint: ScopedAgentCliEndpoint | None) -> Iterator[None]:
    """Bind a turn's private endpoint, or mask an enclosing turn's endpoint."""
    token = _SCOPED_CLI_ENDPOINT.set(endpoint)
    try:
        yield
    finally:
        _SCOPED_CLI_ENDPOINT.reset(token)


def headless_agent_cli_endpoint(identity: ToolExecutionIdentity | None) -> ScopedAgentCliEndpoint | None:
    """Return the scoped CLI endpoint only for a roomless headless identity."""
    if identity is None or identity.channel != "headless" or identity.room_id is not None:
        return None
    return _SCOPED_CLI_ENDPOINT.get()

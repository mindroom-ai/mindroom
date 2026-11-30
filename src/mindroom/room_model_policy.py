"""Resolve room model locks and carry their restrictions to outbound AI calls."""

from __future__ import annotations

from collections.abc import Collection
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.models import split_model_reference
from mindroom.entity_resolution import canonical_room_reference, resolve_room_scoped_value
from mindroom.logging_config import get_logger
from mindroom.room_settings import (
    ALLOWED_MODELS,
    allowed_models_state_recent,
    cached_allowed_models_state,
    refresh_room_setting,
    resolve_room_model_override,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator, Sequence
    from pathlib import Path

    import nio

    from mindroom.config.judgment import JudgmentConfig
    from mindroom.config.main import Config
    from mindroom.config.voice import SpeechServiceConfig
    from mindroom.constants import RuntimePaths

logger = get_logger(__name__)
_stale_aliases_logged: set[tuple[Path, str, str]] = set()


class RoomModelPolicyViolation(RuntimeError):  # noqa: N818 - this is a policy violation
    """An operation would run outside the room's model lock."""


class PolicyScopeState(Enum):
    """Distinguish an unchecked execution path from one explicitly scoped to an unlocked room."""

    UNSCOPED = "unscoped"
    UNLOCKED = "unlocked"


class RoomLockState(Enum):
    """Distinguish private history to skip permanently from a room that must be checked again."""

    LOCKED = "locked"
    UNVERIFIED = "unverified"
    UNLOCKED = "unlocked"


@dataclass(frozen=True, slots=True)
class RoomModelPolicy:
    """A room's effective base model allowlist, or the reason it must deny all inference."""

    room_id: str
    allowed_models: tuple[str, ...]
    fail_closed_reason: str | None = None

    @property
    def is_fail_closed(self) -> bool:
        """Whether the lock authorizes no inference, including opted-in services."""
        return self.fail_closed_reason is not None or not self.allowed_models

    def allows_model(self, model_ref: str) -> bool:
        """A reasoning-level selection inherits its base alias's permission."""
        return not self.is_fail_closed and split_model_reference(model_ref)[0] in self.allowed_models


def configured_room_model_ceiling(config: Config, runtime_paths: RuntimePaths, room_id: str) -> list[str] | None:
    """Return the operator ceiling, resolving the same keys used by policy enforcement."""
    by_room = config.room_allowed_models
    models = resolve_room_scoped_value(by_room, room_id, runtime_paths)
    if models is not None:
        return models
    # Validation also recognizes a generated managed alias when the persisted alias differs.
    return next(
        (models for ref, models in by_room.items() if canonical_room_reference(ref, runtime_paths) == room_id),
        None,
    )


def room_lock_state(
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str,
    *,
    require_observed: bool = False,
) -> RoomLockState:
    """Classify a room for shared storage, deferring rather than discarding history on read errors."""
    state = cached_allowed_models_state(runtime_paths, room_id)
    if configured_room_model_ceiling(config, runtime_paths, room_id) is not None or state.malformed:
        return RoomLockState.LOCKED
    if state.read_failed_unverified:
        return RoomLockState.UNVERIFIED
    if state.values is not None:
        return RoomLockState.LOCKED
    if require_observed and not allowed_models_state_recent(runtime_paths, room_id):
        return RoomLockState.UNVERIFIED
    return RoomLockState.UNLOCKED


def resolve_room_model_policy(config: Config, runtime_paths: RuntimePaths, room_id: str) -> RoomModelPolicy | None:
    """Intersect the operator's YAML ceiling and the room's cached Matrix allowlist, preserving Matrix order."""
    state = cached_allowed_models_state(runtime_paths, room_id)
    if state.malformed:
        return RoomModelPolicy(room_id, (), "Malformed room allowed_models state")
    if state.read_failed_unverified:
        return RoomModelPolicy(room_id, (), "Could not verify room model lock state from homeserver")

    ceiling = configured_room_model_ceiling(config, runtime_paths, room_id)
    if state.values is None:
        return None if ceiling is None else RoomModelPolicy(room_id, tuple(ceiling))

    allowed: list[str] = []
    for alias in state.values:
        if alias not in config.models:
            key = (runtime_paths.storage_root, room_id, alias)
            if key not in _stale_aliases_logged:
                _stale_aliases_logged.add(key)
                logger.warning("room_allowed_model_stale", room_id=room_id, model=alias)
        elif ceiling is None or alias in ceiling:
            allowed.append(alias)
    if not allowed:
        return RoomModelPolicy(room_id, (), "Room model lock permits no configured models")
    return RoomModelPolicy(room_id, tuple(allowed))


def room_model_selection_denial(policy: RoomModelPolicy | None, model_ref: str) -> str | None:
    """Explain a forbidden explicit selection without echoing any untrusted state or endpoint."""
    if policy is None or policy.allows_model(model_ref):
        return None
    if policy.is_fail_closed:
        reason = policy.fail_closed_reason or "No models are permitted"
        return f"Room model lock is fail-closed: {reason}. Permitted models: none."
    allowed = ", ".join(f"`{alias}`" for alias in policy.allowed_models)
    return f"That model is not permitted by the room model lock. Permitted models: {allowed}."


def intersect_policies(a: RoomModelPolicy | None, b: RoomModelPolicy | None) -> RoomModelPolicy | None:
    """Narrow two locks, keeping the first lock's model order and preserving any fail-closed denial."""
    if a is None or (b is not None and b.is_fail_closed):
        return b
    if b is None or a.is_fail_closed:
        return a
    allowed = tuple(model for model in a.allowed_models if model in b.allowed_models)
    reason = None if allowed else "Room model locks have no allowed models in common"
    return RoomModelPolicy(a.room_id, allowed, reason)


def resolve_origin_rooms_policy(
    config: Config,
    runtime_paths: RuntimePaths,
    origin_room_ids: Sequence[str],
) -> RoomModelPolicy | None:
    """Resolve all origin rooms against current state, not a snapshot of old permissions."""
    policy = None
    for room_id in origin_room_ids:
        policy = intersect_policies(policy, resolve_room_model_policy(config, runtime_paths, room_id))
    return policy


def effective_room_policy(
    config: Config,
    runtime_paths: RuntimePaths,
    *room_ids: str | None,
    current_policy: RoomModelPolicy | PolicyScopeState | None = PolicyScopeState.UNSCOPED,
) -> RoomModelPolicy | None:
    """Intersect the active or explicitly supplied policy with the current locks of the given rooms."""
    current = current_room_model_policy() if current_policy is PolicyScopeState.UNSCOPED else current_policy
    rooms = tuple(room_id for room_id in room_ids if room_id is not None)
    return intersect_policies(
        current if isinstance(current, RoomModelPolicy) else None,
        resolve_origin_rooms_policy(config, runtime_paths, rooms),
    )


def policy_is_subset_of(narrower: RoomModelPolicy | None, broader: RoomModelPolicy | None) -> bool:
    """Whether the narrower policy permits only models allowed by the broader, excluding unusable locks."""
    if (narrower is not None and narrower.is_fail_closed) or (broader is not None and broader.is_fail_closed):
        return False
    if broader is None:
        return True
    if narrower is None:
        return False
    return all(broader.allows_model(model) for model in narrower.allowed_models)


async def refresh_joined_room_model_lock(
    runtime_paths: RuntimePaths,
    room_id: str,
    client: nio.AsyncClient | None,
    *,
    joined_rooms: Collection[str] | None = None,
    force: bool = False,
    allow_cached: bool = False,
) -> bool | None:
    """Return whether the lock was verified, or None when no joined observer was available.

    A departed client can get historical state. An HTTP-only client must supply its current joined room list
    from the homeserver in place of its local sync cache. Without a joined observer, callers may
    opt into using a recent observation. A failed live read never takes that fallback.
    """
    rooms = getattr(client, "rooms", None) if joined_rooms is None else joined_rooms
    if client is None or not isinstance(rooms, Collection) or room_id not in rooms:
        return allowed_models_state_recent(runtime_paths, room_id) if allow_cached else None
    read = await refresh_room_setting(ALLOWED_MODELS, client, runtime_paths, room_id, force=force, put_state=None)
    return read.ok and allowed_models_state_recent(runtime_paths, room_id)


async def refresh_room_model_policy(
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str,
    client: nio.AsyncClient | None = None,
    *,
    joined_rooms: Collection[str] | None = None,
) -> RoomModelPolicy | None:
    """Resolve the lock, rereading it with live joins or allowing recent observations from sync."""
    if client is not None and not await refresh_joined_room_model_lock(
        runtime_paths,
        room_id,
        client,
        joined_rooms=joined_rooms,
        force=joined_rooms is not None,
        allow_cached=joined_rooms is None,
    ):
        return RoomModelPolicy(room_id, (), "Could not verify room model lock state from homeserver")
    return resolve_room_model_policy(config, runtime_paths, room_id)


def may_read_room_under_policy(
    config: Config,
    runtime_paths: RuntimePaths,
    target_room_id: str,
    *,
    current_policy: RoomModelPolicy | PolicyScopeState | None = PolicyScopeState.UNSCOPED,
) -> bool:
    """Allow reads only when the reader cannot expose the target to any additional models."""
    current = current_room_model_policy() if current_policy is PolicyScopeState.UNSCOPED else current_policy
    source = current if isinstance(current, RoomModelPolicy) else None
    target = resolve_room_model_policy(config, runtime_paths, target_room_id)
    return _same_room(source, target, target_room_id) or policy_is_subset_of(source, target)


async def authorize_room_read[T](
    config: Config,
    runtime_paths: RuntimePaths,
    target_room_id: str,
    *,
    client: nio.AsyncClient | None,
    authorize_requester: Callable[[], Awaitable[T]],
    current_policies: tuple[RoomModelPolicy | PolicyScopeState | None, ...] = (),
    force: bool = False,
) -> T | None:
    """Refresh the room lock before applying the caller's requester and audience checks.

    Every policy that can receive the result must permit the read. By default this is only the active scope.
    Return None on model-policy denial, or preserve the requester's decision and any proof it carries.
    """
    if not await refresh_joined_room_model_lock(runtime_paths, target_room_id, client, force=force, allow_cached=True):
        return None
    policies = current_policies or (PolicyScopeState.UNSCOPED,)
    if not all(
        may_read_room_under_policy(config, runtime_paths, target_room_id, current_policy=policy) for policy in policies
    ):
        return None
    return await authorize_requester()


def may_send_to_room_under_policy(
    config: Config,
    runtime_paths: RuntimePaths,
    target_room_id: str,
    *,
    current_policy: RoomModelPolicy | PolicyScopeState | None = PolicyScopeState.UNSCOPED,
) -> bool:
    """Allow sends from locked rooms only to destinations with no additional permitted models."""
    current = current_room_model_policy() if current_policy is PolicyScopeState.UNSCOPED else current_policy
    if not isinstance(current, RoomModelPolicy):
        return True
    target = resolve_room_model_policy(config, runtime_paths, target_room_id)
    return _same_room(current, target, target_room_id) or policy_is_subset_of(target, current)


def _same_room(source: RoomModelPolicy | None, target: RoomModelPolicy | None, target_room_id: str) -> bool:
    return (
        source is not None
        and source.room_id == target_room_id
        and not source.is_fail_closed
        and (target is None or not target.is_fail_closed)
    )


def redirect_model_for_policy(
    config: Config,
    runtime_paths: RuntimePaths,
    room_id: str | None,
    policy: RoomModelPolicy,
) -> str:
    """Prefer the room's resolved model when permitted; otherwise choose the first allowed alias."""
    if policy.is_fail_closed:
        raise RoomModelPolicyViolation(policy.fail_closed_reason or "Room model lock permits no models")
    default = resolve_room_model_override(runtime_paths, room_id, configured_models=config.models).active
    if default is None:
        default = resolve_room_scoped_value(config.room_models, room_id, runtime_paths)
    return default if default is not None and policy.allows_model(default) else policy.allowed_models[0]


_active_policy: ContextVar[RoomModelPolicy | PolicyScopeState] = ContextVar(
    "active_room_model_policy",
    default=PolicyScopeState.UNSCOPED,
)
_require_scoped_outbound_ai: ContextVar[bool | None] = ContextVar("require_scoped_outbound_ai", default=None)
# An empty Context() also drops the local test switch. A running canary must still catch unscoped calls there.
_strict_scopes = 0


def current_room_model_policy() -> RoomModelPolicy | PolicyScopeState:
    """Return the lock or explicit scope state of this execution path."""
    return _active_policy.get()


def active_lock_policy() -> RoomModelPolicy | None:
    """Return the lock, rejecting an unscoped outbound call when strict checking is enabled."""
    current = current_room_model_policy()
    if isinstance(current, RoomModelPolicy):
        return current
    strict = _require_scoped_outbound_ai.get()
    if current is PolicyScopeState.UNSCOPED and (strict if strict is not None else _strict_scopes > 0):
        msg = "Unscoped outbound AI call: resolve the room model policy first"
        raise RoomModelPolicyViolation(msg)
    return None


@contextmanager
def room_model_policy_scope(policy: RoomModelPolicy | None) -> Iterator[None]:
    """Enter an explicit room scope; nested scopes can only retain or narrow the active lock."""
    current = current_room_model_policy()
    narrowed = intersect_policies(current, policy) if isinstance(current, RoomModelPolicy) else policy
    token = _active_policy.set(narrowed if narrowed is not None else PolicyScopeState.UNLOCKED)
    try:
        yield
    finally:
        _active_policy.reset(token)


@contextmanager
def strict_outbound_ai_scope(enabled: bool = True) -> Iterator[None]:
    """Test/canary switch that also detects forgotten scopes in detached tasks."""
    global _strict_scopes
    token = _require_scoped_outbound_ai.set(enabled)
    _strict_scopes += enabled
    try:
        yield
    finally:
        _strict_scopes -= enabled
        _require_scoped_outbound_ai.reset(token)


def _allows_service(opted_in: bool, policy: RoomModelPolicy | None) -> bool:
    return policy is None or (opted_in and not policy.is_fail_closed)


def policy_allows_embedder(config: Config, policy: RoomModelPolicy | None) -> bool:
    """Whether the global embedder can process content in this policy."""
    return _allows_service(config.memory.embedder.allow_in_locked_rooms, policy)


def policy_allows_reranker(config: Config, policy: RoomModelPolicy | None) -> bool:
    """Whether the global reranker is permitted under this policy."""
    return _allows_service(config.reranker is not None and config.reranker.allow_in_locked_rooms, policy)


def policy_allows_stt(config: Config, policy: RoomModelPolicy | None) -> bool:
    """Whether the configured voice STT service may process this room's content."""
    return policy_allows_speech_service(config.voice.stt, policy)


def policy_allows_speech_service(service: SpeechServiceConfig, policy: RoomModelPolicy | None) -> bool:
    """Whether this configured STT or TTS service may process room content."""
    return _allows_service(service.allow_in_locked_rooms, policy)


def policy_allows_judgment(settings: JudgmentConfig, policy: RoomModelPolicy | None) -> bool:
    """Require an allowed model for an LLM judgment, or opt-in for a probability service."""
    if isinstance(settings, LLMJudgmentConfig):
        return policy is None or policy.allows_model(settings.model)
    return _allows_service(settings.allow_in_locked_rooms, policy)


def enforce_active_model_allowed(model_ref: str, *, subsystem: str) -> None:
    """Refuse outbound inference for a disallowed model under the active policy."""
    policy = active_lock_policy()
    if policy is not None and not policy.allows_model(model_ref):
        reason = policy.fail_closed_reason or f"model {model_ref!r} is not allowed in room {policy.room_id}"
        msg = f"{subsystem}: {reason}"
        raise RoomModelPolicyViolation(msg)

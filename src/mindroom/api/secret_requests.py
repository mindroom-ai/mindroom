"""Chat clients' answer to an agent's secret request: the requester's key or temporary secret, or a decline.

A saved key becomes the agent's Agent Keys key for the request's service in the scope of the tool call that asked,
and the broker adds it only to requests to that service's hosts. Only the person the agent asked may answer, once,
while the request is pending, and only while the config the API serves now still lets them set this agent's keys,
still keeps them in that scope, and still gives the service the hosts the card showed.
A card that proposes a new service adds it as the requester's own with the key, while that config would still let
the Agent Keys page add it.
A temporary secret goes to the conversation that asked, kept as the requester chooses: in memory, or also on disk.
The value never appears in a response body or a log line.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Annotated, Literal, Self

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, SecretStr, model_validator

from mindroom.api import config_lifecycle
from mindroom.api.app_state import app_state
from mindroom.api.egress_status import agent_services, key_save_refusal, resolve_agent_keys_scope
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.egress_broker.secrets import egress_key_path, save_secret, validate_secret
from mindroom.egress_broker.user_services import (
    UserServiceConflictError,
    UserServicesUnavailableError,
    add_user_service,
    consistent_read,
    user_service_hosts_error,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.authenticated_user import AuthenticatedMatrixUser
from mindroom.matrix.http_asgi import SECRET_ANSWER_PATH
from mindroom.plugin_http import ClientUser, require_room_member
from mindroom.secret_requests import (
    KeyTarget,
    SecretKeep,
    secret_request_hosts,
    secret_request_log_fields,
    secret_request_registry,
    temporary_secrets,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from mindroom.api.egress_status import AgentKeysScope
    from mindroom.config.egress_broker import EgressService
    from mindroom.secret_requests import PendingSecretRequest, SecretRequestOutcome

__all__ = ["SecretRequestAnswer", "answer_secret_request", "require_olm_secret_answer", "router"]

logger = get_logger(__name__)
_NOT_ACTIVE = "This request is no longer active."

router = APIRouter(tags=["secret-requests"])

_Member = Annotated[ClientUser, Depends(require_room_member)]


class SecretRequestAnswer(BaseModel):
    """The requester's answer: exactly one of the secret or ``decline: true``.

    ``keep`` says where MindRoom keeps a temporary secret, and so for how long; without it, in memory.
    """

    model_config = ConfigDict(extra="forbid")
    secret: SecretStr | None = None
    decline: bool = False
    keep: SecretKeep | None = None

    @model_validator(mode="after")
    def _secret_or_decline(self) -> Self:
        if (self.secret is not None) == self.decline:
            msg = "Send either a secret or decline: true."
            raise ValueError(msg)
        if self.keep is not None and self.secret is None:
            msg = "Only a secret can be kept."
            raise ValueError(msg)
        return self


async def require_olm_secret_answer(request: Request) -> None:
    """The isolated route needs an internal Olm identity with a receiving device, not a direct session."""
    sender = AuthenticatedMatrixUser.from_scope(request.scope)
    if sender is None or sender.recipient is None:
        raise HTTPException(404, _NOT_ACTIVE)


@router.post(SECRET_ANSWER_PATH, status_code=204)
async def answer_secret_request(
    request: Request,
    room_id: str,
    request_id: str,
    answer: SecretRequestAnswer,
    user: _Member,
) -> None:
    """Take the requester's answer and tell the waiting tool.

    A key is stored in the agent's scope, a temporary secret is given to the conversation that asked, and a decline
    stores nothing.
    404 when the request is unknown, answered, expired, or asked in another room, and also when the config served now
    keeps the agent's keys in another scope, changed the service, or would no longer add the service the card proposed;
    that ends the request as expired, so the agent can ask again with a new card. 403 when the caller is not the
    requester or may no longer set the agent's keys; 422
    with the reason when the value is refused, or when a key's answer names a keep; 503 when the services store
    cannot be read while adding or verifying a proposal. A 403, 422, or 503 leaves the request pending.
    """
    sender = AuthenticatedMatrixUser.from_scope(request.scope)
    recipient = None if sender is None else sender.recipient
    if sender is not None and recipient is None:
        raise HTTPException(404, _NOT_ACTIVE)
    registry = secret_request_registry()
    pending = registry.claim(request_id, room_id=room_id, now=time.time(), recipient=recipient)
    if pending is None:
        raise HTTPException(404, _NOT_ACTIVE)
    # Release any pre-write refusal before yielding, so another answer can still claim the card.
    try:
        write = _prepare_answer(request, pending, user, answer)
    except BaseException:
        registry.release(request_id)
        raise

    def finish(outcome: SecretRequestOutcome) -> None:
        registry.resolve(request_id, outcome)
        _log_answer(pending, user, "stale" if outcome == "expired" else outcome)
        if outcome == "expired":
            raise HTTPException(404, _NOT_ACTIVE)

    if write is None:
        finish("declined")
        return

    async def settle() -> None:
        try:
            outcome = await write
        except BaseException:
            registry.release(request_id)
            raise
        finish(outcome)

    # A cancelled request cannot stop a store write in to_thread. The claim and its final outcome belong together.
    await run_coroutine_until_complete(settle())


def _prepare_answer(
    request: Request,
    pending: PendingSecretRequest,
    user: ClientUser,
    answer: SecretRequestAnswer,
) -> Awaitable[SecretRequestOutcome] | None:
    """Refuse an invalid answer synchronously, return no write for a decline, or prepare a store write."""
    if user.user_id != pending.requester_id:
        _log_answer(pending, user, "forbidden")
        raise HTTPException(403, "Only the person the agent asked can answer.")
    target = pending.target
    if isinstance(target, KeyTarget) and answer.keep is not None:
        raise HTTPException(422, "A key is always stored as the agent's key, so it has no keep to choose.")
    if answer.secret is None:
        return None
    value = answer.secret.get_secret_value()
    if isinstance(target, KeyTarget):
        return _prepare_key_write(request, pending, user, target, value)

    try:
        validate_secret(value)
    except ValueError as error:
        raise _invalid_value(request, pending, user, error) from None
    keep = answer.keep or "memory"
    store = temporary_secrets()
    now = time.time()
    storage_root = config_lifecycle.bind_current_request_snapshot(request).runtime_paths.storage_root

    async def give() -> SecretRequestOutcome:
        await asyncio.to_thread(
            store.give,
            target.holder,
            target.name,
            value,
            keep=keep,
            now=now,
            storage_root=storage_root,
        )
        pending.kept = keep
        return "saved"

    return give()


def _prepare_key_write(
    request: Request,
    pending: PendingSecretRequest,
    user: ClientUser,
    target: KeyTarget,
    value: str,
) -> Awaitable[SecretRequestOutcome]:
    """Capture the key's current scope before handing its store checks and write to a thread."""
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    config = snapshot.runtime_config
    memberships = app_state(request.app).runtime.agent_reply_memberships
    scope = (
        None
        if config is None
        else resolve_agent_keys_scope(config, snapshot.runtime_paths, memberships, user.user_id, pending.agent_name)
    )

    def forbidden() -> HTTPException:
        _log_answer(pending, user, "forbidden")
        return HTTPException(403, "You can no longer set keys for this agent.")

    if scope is None:
        raise forbidden()

    async def save() -> SecretRequestOutcome:
        try:
            outcome = await asyncio.to_thread(_save_where_asked, scope, target, value)
        except ValueError as error:
            raise _invalid_value(request, pending, user, error) from None
        if outcome == "forbidden":
            raise forbidden()
        return outcome

    return save()


def _invalid_value(
    request: Request,
    pending: PendingSecretRequest,
    user: ClientUser,
    error: ValueError,
) -> HTTPException:
    _log_answer(pending, user, "invalid")
    # The store reasons never repeat the value; Olm replies omit even those reasons.
    detail = str(error) if AuthenticatedMatrixUser.from_scope(request.scope) is None else "The secret was refused."
    return HTTPException(422, detail)


def _save_where_asked(
    scope: AgentKeysScope,
    target: KeyTarget,
    secret: str,
) -> Literal["saved", "expired", "forbidden"]:
    """Store the key in the card's scope for the card's service, while the config served now still agrees with both.

    `expired` when the agent's keys for the requester now live in another store, which never gets the key, or when
    the service is gone, no longer takes the requester's key (`key_save_refusal`), or has other hosts than the card
    showed. `forbidden` when the requester may no longer manage keys in the card's store. User-service edits wait from
    the service check to the write, so the key is saved for the service as checked. Runs in a thread: it reads the
    credential store.
    """
    destination = egress_key_path(scope.manager, scope.target, target.service)
    if destination != egress_key_path(scope.manager, target.worker_target, target.service):
        return "expired"
    if not scope.can_manage:
        return "forbidden"
    if target.new_service is not None:
        return _add_service_and_save(scope, target, target.new_service, secret)
    with consistent_read():
        service = agent_services(scope.config, scope.manager, scope.target).get(target.service)
        if service is None or key_save_refusal(service) is not None or secret_request_hosts(service) != target.hosts:
            return "expired"
        save_secret(scope.manager, target.worker_target, target.service, secret)
    return "saved"


def _add_service_and_save(
    scope: AgentKeysScope,
    target: KeyTarget,
    service: EgressService,
    secret: str,
) -> Literal["saved", "expired"]:
    """Add the card's proposed service as the requester's own, then store its key; never one without the other.

    `expired` when the config served now or the scope no longer lets the Agent Keys page add it as a new service, or
    when it changed before the key was stored. A refused value raises before anything is added.
    """
    validate_secret(secret)
    operator = scope.config.egress_broker
    if user_service_hosts_error(operator, service) is not None:
        return "expired"

    def save_key() -> bool:
        # The service as this agent's requests now match it must be the whole one the card showed.
        if agent_services(scope.config, scope.manager, scope.target, strict=True).get(target.service) != service:
            return False
        save_secret(scope.manager, target.worker_target, target.service, secret)
        return True

    try:
        added = add_user_service(
            scope.manager,
            target.worker_target,
            target.service,
            service,
            config_services=operator.services,
            then=save_key,
        )
    except UserServicesUnavailableError as exc:
        raise HTTPException(503, str(exc)) from None
    except (ValueError, UserServiceConflictError):
        return "expired"
    return "saved" if added else "expired"


def _log_answer(pending: PendingSecretRequest, user: ClientUser, status: str) -> None:
    logger.info(
        "secret_request_answered",
        request_id=pending.request_id,
        agent=pending.agent_name,
        status=status,
        user_id=user.user_id,
        **secret_request_log_fields(pending.target),
    )

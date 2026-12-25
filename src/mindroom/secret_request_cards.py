"""The card an agent's secret request posts, and the wait for the requester's answer to it.

The tools that ask for a secret share this: they decide who may be asked and what the card says, then post it here
and wait. The answer goes from MindRoom Chat to the backend route and never passes through a tool, Matrix, or the
model.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from mindroom.active_runs import pause_current_active_run
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.logging_config import get_logger
from mindroom.matrix.authenticated_user import MatrixDeviceAddress
from mindroom.matrix.client_delivery import edit_message_result, send_message_result
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix_openid import homeserver_openid_binding, openid_audience
from mindroom.origins import allowed_client_origins
from mindroom.reply_scope import current_reply_event_id
from mindroom.runtime_env_policy import COMPUTER_ALLOWED_ORIGINS_ENV
from mindroom.secret_requests import (
    SECRET_REQUEST_CONTENT_KEY,
    TemporaryTarget,
    secret_request_body,
    secret_request_content,
    secret_request_log_fields,
    secret_request_registry,
    temporary_secret_body,
)
from mindroom.tool_jobs.control import current_job_id, job_checkpoint
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_system.context_scope import current_tool_call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.constants import RuntimePaths
    from mindroom.secret_requests import KeyTarget, PendingSecretRequest, SecretRequestOutcome, SecretRequestStatus
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "LINK_REFUSAL",
    "SecretRequestCard",
    "ask_with_card",
    "card_line",
    "card_link",
    "card_reason",
    "chat_refusal",
]

logger = get_logger(__name__)

_MAX_REASON_LENGTH = 500
_MAX_LINE_LENGTH = 80
_MAX_LINK_LENGTH = 2000
LINK_REFUSAL = (
    "Give `url` as an `http` or `https` link with a host, no sign-in part and no spaces, at most "
    f"{_MAX_LINK_LENGTH} characters, or leave it out. No card was posted."
)
# How long a request whose answer the route claimed before the wait ended may still take to save (a local file write).


@dataclass(frozen=True)
class SecretRequestCard:
    """What a secret request card shows, who answers it, and what its answer becomes.

    Never a value.
    """

    requester_id: str
    agent_display_name: str
    reason: str
    target: KeyTarget | TemporaryTarget
    # A key card's service as people read its name, and whether the service already has a key the answer replaces.
    display_name: str = ""
    replaces: bool = False
    # What the agent chose to show, each empty when it gave none: what it calls a temporary secret, the page that
    # gives the secret (a button), and the hint in the empty field.
    label: str = ""
    url: str = ""
    placeholder: str = ""
    # The event of the reply whose tool call asks and that call's id, both set when that reply shows an event.
    response_event_id: str | None = None
    tool_call_id: str | None = None

    def message(
        self,
        request: PendingSecretRequest,
        status: SecretRequestStatus,
        *,
        thread_id: str | None = None,
        reply_to_event_id: str | None = None,
        latest_thread_event_id: str | None = None,
    ) -> dict[str, Any]:
        """Return the card's message content in `status`, in the thread when `thread_id` is given."""
        if isinstance(self.target, TemporaryTarget):
            body = temporary_secret_body(
                status,
                agent_display_name=self.agent_display_name,
                name=self.target.name,
                label=self.label,
                url=self.url,
            )
        else:
            body = secret_request_body(
                status,
                agent_display_name=self.agent_display_name,
                display_name=self.display_name,
                url=self.url,
            )
        metadata = secret_request_content(
            request,
            display_name=self.display_name,
            reason=self.reason,
            status=status,
            replaces=self.replaces,
            label=self.label,
            url=self.url,
            placeholder=self.placeholder,
            response_event_id=self.response_event_id,
            tool_call_id=self.tool_call_id,
        )
        return build_message_content(
            body,
            thread_event_id=thread_id,
            reply_to_event_id=reply_to_event_id,
            latest_thread_event_id=latest_thread_event_id,
            extra_content={"msgtype": "m.notice", SECRET_REQUEST_CONTENT_KEY: metadata},
        )


def card_reason(reason: str) -> str | None:
    """Return the reason a card shows, cut to its limit, or None when the agent gave none."""
    return reason.strip()[:_MAX_REASON_LENGTH] or None


def card_line(text: str | None) -> str:
    """Return a label or a field hint as a card shows it: one line, cut to its limit, empty when the agent gave none."""
    return " ".join((text or "").split())[:_MAX_LINE_LENGTH]


def card_link(url: str | None) -> str | None:
    """Return the page a card's button opens, empty when the agent named none, or None for one no card shows.

    A card shows an `http` or `https` URL with a host and no sign-in part (`user:password@`), written without spaces
    or control characters. The person sees its host on the button; MindRoom never fetches it.
    """
    link = (url or "").strip()
    if not link:
        return ""
    if len(link) > _MAX_LINK_LENGTH or any(char.isspace() or not char.isprintable() for char in link):
        return None
    try:
        parts = urlsplit(link)
        # Reading the port refuses one that is no port.
        host, _port = parts.hostname, parts.port
    except ValueError:
        return None
    with_account = parts.username is not None or parts.password is not None
    return link if parts.scheme in {"http", "https"} and host and not with_account else None


async def chat_refusal(runtime_paths: RuntimePaths, *, noun: str) -> str | None:
    """Return why MindRoom Chat could not answer a card here, or None: it signs in to this API with a client session.

    `noun` names what the card asks for, a key or a secret.
    """
    if not allowed_client_origins(runtime_paths, COMPUTER_ALLOWED_ORIGINS_ENV):
        return (
            "MindRoom Chat may not call this MindRoom (no origin in `MINDROOM_COMPUTER_ALLOWED_ORIGINS`), so nobody "
            "could answer a card and none was posted."
        )
    if openid_audience(runtime_paths) is None:
        return (
            "MindRoom has no origin to bind MindRoom Chat's sign-in to (set `MINDROOM_PUBLIC_URL`), so Chat cannot "
            f"send a {noun} here and no card was posted."
        )
    if await homeserver_openid_binding(runtime_paths) is not True:
        return (
            "MindRoom could not confirm that the homeserver binds OpenID tokens to this deployment, which MindRoom "
            f"Chat needs to send a {noun} here, so no card was posted."
        )
    return None


async def ask_with_card(
    context: ToolRuntimeContext,
    card: SecretRequestCard,
    *,
    agent_name: str,
) -> PendingSecretRequest | str:
    """Post `card` in the call's conversation and wait for the requester's answer, or say why no card was posted.

    The request returned is settled: its `outcome` is done and the posted card shows it.

    The card, and each edit of it, names the reply whose tool call asks and that call, when the reply shows an event.
    A call made through the CLI from a Bash call has a line of its own in the reply, so the card names that call.
    """
    call = current_tool_call()
    card = replace(
        card,
        response_event_id=current_reply_event_id(),
        tool_call_id=None if call is None else call.context.call_id,
    )
    thread_id = context.resolved_thread_id
    latest_thread_event_id = context.reply_to_event_id
    if thread_id is not None and latest_thread_event_id is None:
        latest_thread_event_id = await context.conversation_reader.latest_thread_event_id(
            room_id=context.room_id,
            thread_id=thread_id,
        )
        if latest_thread_event_id is None:
            return "The thread's latest message could not be found, so no card was posted."
    # A Stop of the reply that started this call's job, before the card is posted, posts none.
    job_checkpoint(approval=True)
    registry = secret_request_registry()
    user_id, device_id = context.client.user_id, context.client.device_id
    request = registry.register(
        room_id=context.room_id,
        requester_id=card.requester_id,
        agent_name=agent_name,
        target=card.target,
        asking_device=MatrixDeviceAddress(user_id, device_id) if user_id and device_id else None,
        now=time.time(),
    )
    try:
        content = card.message(
            request,
            "pending",
            thread_id=thread_id,
            reply_to_event_id=context.reply_to_event_id if thread_id is not None else None,
            latest_thread_event_id=latest_thread_event_id if thread_id is not None else None,
        )
        delivered = await send_message_result(
            context.client,
            context.room_id,
            content,
            provenance=TurnOutput(context.turn_restrictions),
            operation="secret_request",
        )
        if delivered is None:
            return "The card could not be sent to the conversation."
        logger.info(
            "secret_request_posted",
            request_id=request.request_id,
            agent=agent_name,
            room_id=context.room_id,
            **secret_request_log_fields(card.target),
        )
        await _await_outcome(context, delivered.event_id, card, request)
    finally:
        request.accepting_answers = False
        try:
            # A cancellation can also interrupt delivery after the card reached the requester.
            if request.claimed and not request.outcome.done():
                await run_coroutine_until_complete(_finish_request(request))
        finally:
            registry.discard(request.request_id)
    return request


async def _edit_card(
    context: ToolRuntimeContext,
    event_id: str,
    card: SecretRequestCard,
    request: PendingSecretRequest,
    status: SecretRequestStatus,
) -> None:
    """Replace the posted card with its final `status`; a failed edit is only logged, never the reason."""
    content = card.message(request, status)
    try:
        delivered = await edit_message_result(
            context.client,
            context.room_id,
            event_id,
            content,
            content["body"],
            provenance=TurnOutput(context.turn_restrictions),
        )
    except Exception as exc:
        logger.warning(
            "secret_request_edit_failed",
            request_id=request.request_id,
            status=status,
            error_type=type(exc).__name__,
        )
    else:
        if delivered is None:
            logger.warning("secret_request_edit_failed", request_id=request.request_id, status=status)


async def _await_outcome(
    context: ToolRuntimeContext,
    event_id: str,
    card: SecretRequestCard,
    request: PendingSecretRequest,
) -> SecretRequestOutcome:
    """Wait for the requester's answer until the request expires, then edit the card; a stopped reply ends it too.

    Close admission when the wait ends, but let an accepted write finish before showing any final status.
    The shield keeps the registry's future intact when the normal wait ends.
    """
    try:
        async with _job_awaits_requester(context.runtime_paths):
            outcome = await asyncio.wait_for(
                asyncio.shield(request.outcome),
                max(0.0, request.expires_at - time.time()),
            )
    except (TimeoutError, asyncio.CancelledError) as interrupted:
        request.accepting_answers = False
        try:
            await run_coroutine_until_complete(_finish_request(request))
        finally:
            # Shield the write, not the Matrix edit, which can retry on an unavailable homeserver.
            if request.outcome.done():
                await _edit_card(context, event_id, card, request, request.outcome.result())
        if isinstance(interrupted, asyncio.CancelledError):
            raise
        return request.outcome.result()
    await _edit_card(context, event_id, card, request, outcome)
    return outcome


@contextlib.asynccontextmanager
async def _job_awaits_requester(runtime_paths: RuntimePaths) -> AsyncIterator[None]:
    """Mark the background job this call runs in, if any, as awaiting a human decision while its card is open.

    A Stop of the reply then cancels the job, as it does a job waiting on approval cards; one that came first cancels
    it here. Outside a job, the Stop cancels the call itself.
    """
    job_id = current_job_id()
    if job_id is None:
        with pause_current_active_run():
            yield
        return
    runtime = get_background_runtime(runtime_paths)
    if runtime is None:
        yield
        return
    async with runtime.human_decision_wait(job_id, kind="secret"):
        job_checkpoint(approval=True)
        yield


async def _finish_request(request: PendingSecretRequest) -> None:
    """Drain the last claim after closing admission, then expire the card if nothing was accepted."""
    if request.claimed and not request.outcome.done():
        released = asyncio.ensure_future(request.claim_released.wait())
        try:
            await asyncio.wait(
                {request.outcome, released},
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            released.cancel()
    secret_request_registry().resolve(request.request_id, "expired")

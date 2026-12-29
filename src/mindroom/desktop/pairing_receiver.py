"""Matrix transport receiver for requester-owned Olm Desktop pairing lifecycle events."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from nio import AuthenticatedToDeviceEvent

from mindroom.access_policy import resolve_responder_access
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.authorization import is_sender_allowed_for_responder
from mindroom.constants import runtime_matrix_homeserver, runtime_matrix_public_homeserver
from mindroom.credentials.manager import CredentialsUnreadableError, get_runtime_credentials_manager
from mindroom.desktop.configuration import (
    DESKTOP_PAIRING_LINK_REQUIRED,
    DesktopComputerError,
    desktop_configuration_state,
    desktop_disconnect_error,
    desktop_pairing_error,
    desktop_pairing_owners,
    public_desktop_pairing_requesters,
    public_desktop_share_config,
    uses_public_desktop_pairing,
)
from mindroom.desktop.credentials import (
    DesktopPairingPostConsumeError,
    has_paired_desktop_computer,
    load_desktop_credentials,
    mutate_desktop_computer,
    pair_desktop_computer,
)
from mindroom.desktop.pairing import (
    DesktopPairingError,
    claim_desktop_pairing,
    create_desktop_pairing,
)
from mindroom.desktop.protocol import (
    DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE,
    DESKTOP_COMPUTERS_RESULT_EVENT_TYPE,
    DESKTOP_DEVICE_UPDATE_CONFIRMED_EVENT_TYPE,
    DESKTOP_DEVICE_UPDATE_REQUEST_EVENT_TYPE,
    DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE,
    DESKTOP_DISCONNECT_CONFIRMED_V2_EVENT_TYPE,
    DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
    DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE,
    DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE,
    DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
    DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
    DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE,
    DESKTOP_SETUP_OFFER_EVENT_TYPE,
    DESKTOP_SETUP_REQUEST_EVENT_TYPE,
    DesktopComputersRequest,
    DesktopDisconnectConfirmed,
    DesktopDisconnectRequest,
    DesktopPairingAccepted,
    DesktopPairingClaim,
    DesktopPairingConfirm,
    DesktopPairingConfirmed,
    DesktopProtocolError,
    DesktopRosterResult,
    DesktopSetupOffer,
    DesktopSetupRequest,
    DesktopTargetedDeviceRequest,
    desktop_pairing_verification,
    event_content,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.olm_to_device import OlmToDeviceError, authenticated_sender_is_current, send_encrypted_to_device
from mindroom.requester_identity import is_human_requester_id

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.desktop.protocol import DesktopComputerSummary

logger = get_logger(__name__)

_UNAVAILABLE_ERROR = "Desktop pairing is temporarily unavailable. Please try again."
_ROSTER_REPLIES = {
    DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE: DESKTOP_COMPUTERS_RESULT_EVENT_TYPE,
    DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE: DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE,
    DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE: DESKTOP_DISCONNECT_CONFIRMED_V2_EVENT_TYPE,
    DESKTOP_DEVICE_UPDATE_REQUEST_EVENT_TYPE: DESKTOP_DEVICE_UPDATE_CONFIRMED_EVENT_TYPE,
}
_DISCONNECT_REQUESTS = {DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE, DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE}
_HANDLED_EVENT_TYPES = frozenset(
    {
        DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
        DESKTOP_SETUP_REQUEST_EVENT_TYPE,
        DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
        *_ROSTER_REPLIES,
    },
)


@dataclass(frozen=True, slots=True)
class _DesktopPairingReceiver:
    """Receive Olm Desktop pairing lifecycle events for one configured agent Matrix identity."""

    client: nio.AsyncClient
    agent_name: str
    runtime_paths: RuntimePaths
    config: Config | None = None
    config_getter: Callable[[], Config] | None = None
    applied_config_getter: Callable[[], Config] | None = None
    eligibility_error: Callable[[], str | None] | None = None
    membership_index: AgentReplyMembershipIndex | None = None

    def _current_config(self) -> Config | None:
        return self.config_getter() if self.config_getter is not None else self.config

    def _public_share_config(self, live_config: Config) -> Config | None:
        return public_desktop_share_config(live_config, self.agent_name, self.runtime_paths, self.applied_config_getter)

    async def _is_sender_authorized(self, sender_id: str, *, event_type: str) -> bool:
        if event_type == DESKTOP_PAIRING_CLAIM_EVENT_TYPE:
            # Manual claims may come from a dedicated bridge; authorize the pending requester instead.
            return True
        config = self._current_config()
        if config is None:
            return True
        if self.agent_name not in config.agents or not is_human_requester_id(sender_id, config, self.runtime_paths):
            return False
        if config.generated_agent_owners(self.agent_name) is not None:
            if event_type in _DISCONNECT_REQUESTS:
                return True  # Former generated-agent owners can still revoke their own credentials.
            owners = await asyncio.to_thread(desktop_pairing_owners, config, self.agent_name, self.runtime_paths)
            return sender_id in (owners or ())
        # A former guest can revoke an existing pairing, but cannot create a new credential store.
        return self._is_shared_sender_authorized(sender_id, config) or (
            event_type in _DISCONNECT_REQUESTS
            and uses_public_desktop_pairing(self.runtime_paths)
            and await asyncio.to_thread(has_paired_desktop_computer, self.runtime_paths, self.agent_name, sender_id)
        )

    def _is_shared_sender_authorized(self, sender_id: str, config: Config) -> bool:
        membership_index = self.membership_index if self.membership_index is not None else AgentReplyMembershipIndex()
        if is_sender_allowed_for_responder(
            sender_id,
            self.agent_name,
            None,
            config,
            self.runtime_paths,
            membership_index,
        ):
            return True
        rooms = getattr(self.client, "rooms", None)
        if not isinstance(rooms, Mapping):
            return False
        if self.membership_index is not None:
            return any(
                is_sender_allowed_for_responder(
                    sender_id,
                    self.agent_name,
                    room.room_id,
                    config,
                    self.runtime_paths,
                    self.membership_index,
                )
                for room in rooms.values()
            )
        return resolve_responder_access(config, self.agent_name).current_room_members and any(
            sender_id in room.users and sender_id not in getattr(room, "invited_users", ()) for room in rooms.values()
        )

    def _check_eligibility(self, requester: str | None = None) -> str | None:
        if self.eligibility_error is not None:
            return self.eligibility_error()
        config = self._current_config()
        if config is None:
            return None
        if (error := desktop_pairing_error(config, self.agent_name)) is not None:
            return error
        if (share_config := self._public_share_config(config)) is not None:
            if (error := desktop_pairing_error(share_config, self.agent_name)) is not None:
                return error
            if requester is not None:
                allowed = public_desktop_pairing_requesters(share_config, self.agent_name, self.runtime_paths)
                if requester not in (allowed or ()):
                    return (
                        DESKTOP_PAIRING_LINK_REQUIRED
                        if allowed == ()
                        else "This agent has not been shared with you for Desktop pairing."
                    )
        return None

    async def _send_reply(
        self,
        target: PinnedMatrixDevice,
        *,
        event_type: str,
        content: dict[str, object],
        failure_event: str,
    ) -> bool:
        try:
            await send_encrypted_to_device(self.client, target, event_type=event_type, content=content)
        except OlmToDeviceError:
            logger.exception(failure_event, agent=self.agent_name)
            return False
        return True

    async def _reply_setup_error(self, target: PinnedMatrixDevice, nonce: str, error: str) -> bool:
        offer = DesktopSetupOffer(
            nonce=nonce,
            agent_name=self.agent_name,
            eligible=False,
            error=error,
            multi_computer=True,
        )
        return await self._send_reply(
            target,
            event_type=DESKTOP_SETUP_OFFER_EVENT_TYPE,
            content=offer.to_content(),
            failure_event="desktop_setup_offer_delivery_failed",
        )

    async def _reply_pairing_confirmed(
        self,
        target: PinnedMatrixDevice,
        nonce: str,
        *,
        ok: bool,
        error: str | None = None,
    ) -> bool:
        reply = DesktopPairingConfirmed(nonce=nonce, agent_name=self.agent_name, ok=ok, error=error)
        return await self._send_reply(
            target,
            event_type=DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE,
            content=reply.to_content(),
            failure_event="desktop_pairing_confirmed_delivery_failed",
        )

    async def on_event(self, event: AuthenticatedToDeviceEvent) -> None:
        """Handle authenticated Olm Desktop pairing setup, claim, confirm, and disconnect events."""
        if event.type not in _HANDLED_EVENT_TYPES:
            return
        if not authenticated_sender_is_current(self.client, event):
            logger.warning(
                "desktop_pairing_event_rejected",
                agent=self.agent_name,
                event_type=event.type,
                reason="untrusted_device",
            )
            return
        if not await self._is_sender_authorized(event.sender, event_type=event.type):
            logger.warning(
                "desktop_pairing_event_rejected",
                agent=self.agent_name,
                event_type=event.type,
                reason="unauthorized_sender",
            )
            return
        identity = event.authenticated_sender
        target = PinnedMatrixDevice(
            user_id=event.sender,
            device_id=identity.device_id,
            ed25519=identity.ed25519,
        )
        if event.type == DESKTOP_PAIRING_CLAIM_EVENT_TYPE:
            await self._handle_pairing_claim(event, target)
        elif event.type == DESKTOP_SETUP_REQUEST_EVENT_TYPE:
            await self._handle_setup_request(event, target)
        elif event.type == DESKTOP_PAIRING_CONFIRM_EVENT_TYPE:
            await self._handle_pairing_confirm(event, target)
        else:
            await self._handle_roster_request(event, target)

    async def _handle_pairing_claim(self, event: AuthenticatedToDeviceEvent, target: PinnedMatrixDevice) -> None:
        try:
            claim = DesktopPairingClaim.from_content(event_content(event.source))
        except DesktopProtocolError as exc:
            logger.warning("desktop_pairing_claim_malformed", agent=self.agent_name, reason=str(exc))
            return
        if (error := self._check_eligibility()) is not None:
            logger.warning("desktop_pairing_claim_ineligible", agent=self.agent_name, reason=error)
            return
        config = self._current_config()
        requesters = None
        if config is not None and (share_config := self._public_share_config(config)) is not None:
            shared = public_desktop_pairing_requesters(share_config, self.agent_name, self.runtime_paths)
            requesters = tuple(user for user in shared or () if self._is_shared_sender_authorized(user, config))

        def _claim() -> None:
            allowed = requesters
            if allowed is None and config is not None:
                allowed = desktop_pairing_owners(config, self.agent_name, self.runtime_paths)
            claim_desktop_pairing(
                self.runtime_paths,
                token=claim.token,
                agent_name=self.agent_name,
                device_user_id=target.user_id,
                device_id=target.device_id,
                device_ed25519=target.ed25519,
                allowed_requester_ids=allowed,
                metadata=claim.metadata,
            )

        try:
            await asyncio.to_thread(_claim)
        except DesktopPairingError as exc:
            logger.warning("desktop_pairing_claim_rejected", agent=self.agent_name, reason=str(exc))
            return
        except sqlite3.Error:
            logger.exception("desktop_pairing_claim_db_error", agent=self.agent_name)
            return
        verification = desktop_pairing_verification(claim.token, target.ed25519)
        if await self._send_reply(
            target,
            event_type=DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE,
            content=DesktopPairingAccepted(verification).to_content(),
            failure_event="desktop_pairing_ack_delivery_failed",
        ):
            logger.info("desktop_pairing_claimed", agent=self.agent_name)

    async def _handle_setup_request(self, event: AuthenticatedToDeviceEvent, target: PinnedMatrixDevice) -> None:
        try:
            request = DesktopSetupRequest.from_content(event_content(event.source))
        except DesktopProtocolError as exc:
            logger.warning("desktop_setup_request_malformed", agent=self.agent_name, reason=str(exc))
            return
        if request.agent_name != self.agent_name:
            await self._reply_setup_error(
                target,
                request.nonce,
                f"Desktop setup request targets agent '{request.agent_name}', not '{self.agent_name}'.",
            )
            return
        if (error := self._check_eligibility(target.user_id)) is not None:
            await self._reply_setup_error(target, request.nonce, error)
            return
        try:
            pairing = await asyncio.to_thread(
                create_desktop_pairing,
                self.runtime_paths,
                requester_id=target.user_id,
                agent_name=self.agent_name,
                initiator_device_id=target.device_id,
                initiator_ed25519=target.ed25519,
            )
        except DesktopPairingError as exc:
            logger.warning("desktop_setup_request_rejected", agent=self.agent_name, reason=str(exc))
            await self._reply_setup_error(target, request.nonce, str(exc))
            return
        except sqlite3.Error:
            logger.exception("desktop_setup_request_db_error", agent=self.agent_name)
            await self._reply_setup_error(target, request.nonce, _UNAVAILABLE_ERROR)
            return

        homeserver = runtime_matrix_public_homeserver(self.runtime_paths) or runtime_matrix_homeserver(
            self.runtime_paths,
        )
        offer = DesktopSetupOffer(
            nonce=request.nonce,
            agent_name=self.agent_name,
            eligible=True,
            multi_computer=True,
            homeserver=homeserver,
            user_id=target.user_id,
            code=pairing.token,
            cloudflare_access=self.runtime_paths.env_flag("MINDROOM_DESKTOP_CLOUDFLARE_ACCESS"),
        )
        if await self._send_reply(
            target,
            event_type=DESKTOP_SETUP_OFFER_EVENT_TYPE,
            content=offer.to_content(),
            failure_event="desktop_setup_offer_delivery_failed",
        ):
            logger.info("desktop_setup_offer_sent", agent=self.agent_name)

    async def _handle_pairing_confirm(self, event: AuthenticatedToDeviceEvent, target: PinnedMatrixDevice) -> None:
        try:
            confirm = DesktopPairingConfirm.from_content(event_content(event.source))
        except DesktopProtocolError as exc:
            logger.warning("desktop_pairing_confirm_malformed", agent=self.agent_name, reason=str(exc))
            return
        if (error := self._check_eligibility(target.user_id)) is not None:
            await self._reply_pairing_confirmed(target, confirm.nonce, ok=False, error=error)
            return
        try:
            await asyncio.to_thread(
                pair_desktop_computer,
                self.runtime_paths,
                token=confirm.token,
                requester_id=target.user_id,
                agent_name=self.agent_name,
                verification=confirm.verification,
                initiator=target,
                expected=(confirm.device_id, confirm.device_ed25519),
                metadata=confirm.metadata,
                replace_legacy_single=not confirm.multi_computer,
                multi_computer=confirm.multi_computer,
            )
        except ValueError as exc:
            logger.warning("desktop_pairing_confirm_rejected", agent=self.agent_name, reason=str(exc))
            await self._reply_pairing_confirmed(target, confirm.nonce, ok=False, error=str(exc))
            return
        except DesktopPairingPostConsumeError as exc:
            logger.exception("desktop_pairing_confirm_post_consume_error", agent=self.agent_name)
            error = f"{exc} To continue, start setup again."
            await self._reply_pairing_confirmed(target, confirm.nonce, ok=False, error=error)
            return
        except (CredentialsUnreadableError, OSError, sqlite3.Error):
            logger.exception("desktop_pairing_confirm_save_error", agent=self.agent_name)
            await self._reply_pairing_confirmed(target, confirm.nonce, ok=False, error=_UNAVAILABLE_ERROR)
            return
        if await self._reply_pairing_confirmed(target, confirm.nonce, ok=True):
            logger.info("desktop_pairing_confirmed", agent=self.agent_name)

    async def _handle_roster_request(self, event: AuthenticatedToDeviceEvent, target: PinnedMatrixDevice) -> None:
        legacy = event.type == DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE
        rename = event.type == DESKTOP_DEVICE_UPDATE_REQUEST_EVENT_TYPE
        request: DesktopComputersRequest | DesktopDisconnectRequest | DesktopTargetedDeviceRequest
        try:
            content = event_content(event.source)
            if legacy:
                request = DesktopDisconnectRequest.from_content(content)
            elif event.type == DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE:
                request = DesktopComputersRequest.from_content(content)
            else:
                request = DesktopTargetedDeviceRequest.from_content(content, update_label=rename)
        except DesktopProtocolError as exc:
            logger.warning("desktop_roster_request_malformed", agent=self.agent_name, reason=str(exc))
            return
        error: str | None = None
        if request.agent_name != self.agent_name:
            error = (
                f"Desktop disconnect request targets agent '{request.agent_name}', not '{self.agent_name}'."
                if legacy
                else "Desktop roster request targets a different agent."
            )
        elif (config := self._current_config()) is not None:
            error = desktop_disconnect_error(config, self.agent_name)
        code = "not_eligible" if error is not None else None
        computers = None
        if error is None:
            try:
                computers = await asyncio.to_thread(self._apply_roster_request, request, target.user_id, rename=rename)
            except DesktopComputerError as exc:
                error, code = str(exc), exc.code
            except (CredentialsUnreadableError, OSError, ValueError) as exc:
                logger.exception("desktop_roster_request_failed", agent=self.agent_name)
                error = str(exc) if legacy and isinstance(exc, ValueError) else _UNAVAILABLE_ERROR
                code = "unavailable"
        if legacy:
            result = DesktopDisconnectConfirmed(request.nonce, self.agent_name, ok=error is None, error=error)
            content = result.to_content()
        else:
            roster = DesktopRosterResult(
                request.nonce,
                self.agent_name,
                ok=error is None,
                error=error,
                code=code,
                computers=computers,
            )
            content = roster.to_content(version=2 if event.type == DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE else 1)
        await self._send_reply(
            target,
            event_type=_ROSTER_REPLIES[event.type],
            content=content,
            failure_event="desktop_roster_reply_delivery_failed",
        )

    def _apply_roster_request(
        self,
        request: DesktopComputersRequest | DesktopDisconnectRequest | DesktopTargetedDeviceRequest,
        requester_id: str,
        *,
        rename: bool,
    ) -> tuple[DesktopComputerSummary, ...] | None:
        manager = get_runtime_credentials_manager(self.runtime_paths)
        if isinstance(request, DesktopComputersRequest):
            state = desktop_configuration_state(
                load_desktop_credentials(manager, requester_id=requester_id, agent_name=self.agent_name),
            )
            state.require_valid()
            return tuple(row.summary for row in state.devices)
        target, label = (
            ((request.device_id, request.pairing_ref), request.label)
            if isinstance(request, DesktopTargetedDeviceRequest)
            else (None, None)
        )
        mutate_desktop_computer(
            manager,
            requester_id=requester_id,
            agent_name=self.agent_name,
            target=target,
            update_label=rename,
            label=label,
        )
        if isinstance(request, DesktopDisconnectRequest):
            logger.info("desktop_disconnected", agent=self.agent_name)
        return None


def register_desktop_pairing_receiver(
    config: Config,
    *,
    client: nio.AsyncClient,
    agent_name: str,
    runtime_paths: RuntimePaths,
    callback_wrapper: Callable[
        [Callable[[AuthenticatedToDeviceEvent], Awaitable[None]]],
        Callable[..., Awaitable[None]],
    ],
    config_getter: Callable[[], Config] | None = None,
    applied_config_getter: Callable[[], Config] | None = None,
    membership_index: AgentReplyMembershipIndex | None = None,
) -> None:
    """Register a pairing receiver for any concrete agent and check policy dynamically."""
    if agent_name not in config.agents:
        return
    receiver = _DesktopPairingReceiver(
        client=client,
        agent_name=agent_name,
        runtime_paths=runtime_paths,
        config=config,
        config_getter=config_getter,
        applied_config_getter=applied_config_getter,
        membership_index=membership_index,
    )
    client.add_to_device_callback(
        callback_wrapper(receiver.on_event),  # ty: ignore[invalid-argument-type]  # nio types reject async wrappers
        AuthenticatedToDeviceEvent,
    )


__all__ = ["register_desktop_pairing_receiver"]

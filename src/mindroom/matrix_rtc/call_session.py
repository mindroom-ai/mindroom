"""One active MatrixRTC call for one agent bot.

Owns the full per-call lifecycle: membership state event publish/refresh,
SFU credential exchange, frame-key distribution, the media bridge, and
teardown. Collaborators are injected behind small protocols so the session
logic is testable without LiveKit or a homeserver.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import aiohttp
import nio

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.logging_config import get_logger
from mindroom.matrix.event_types import CALL_MEMBER_EVENT_TYPE
from mindroom.matrix_rtc.events import (
    DEFAULT_MEMBERSHIP_EXPIRES_MS,
    CallMember,
    ReceivedFrameKey,
    build_membership_content,
    membership_state_key,
)
from mindroom.matrix_rtc.frame_keys import USE_KEY_DELAY_MS, FrameKeyManager

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from mindroom.matrix_rtc.focus import SfuGrant
    from mindroom.matrix_rtc.voice_agent import CallVoiceAgentOptions

__all__ = [
    "CallJoinError",
    "CallSession",
    "CallSessionDeps",
    "CallStartRevokedError",
    "VoiceBridgeLike",
    "required_device_id",
]

logger = get_logger(__name__)

#: Refresh the membership state event this long before its expiry window ends.
_MEMBERSHIP_REFRESH_MARGIN_MS = 5 * 60 * 1000

#: Retry delay after a failed membership refresh.
_MEMBERSHIP_REFRESH_RETRY_MS = 60 * 1000

#: Backoff for members that could not receive a media frame key yet; after
#: the last delay, delivery waits for the next membership change instead of
#: polling the homeserver forever for a device that may never come online.
_KEY_DISTRIBUTION_RETRY_DELAYS_S = (1.0, 5.0, 30.0)

_MATRIX_NETWORK_ERRORS = (nio.exceptions.ProtocolError, OSError, aiohttp.ClientError)
_OWN_KEY_FAILURE = "own_key_install_failed"
_OWN_KEY_FAILURE_NOTICE = "Encrypted call error: the agent left because it could not switch keys."


class CallJoinError(RuntimeError):
    """Joining the call failed before the media bridge came up."""


class CallStartRevokedError(CallJoinError):
    """The owning runtime withdrew permission while the call was starting."""


def required_device_id(client: nio.AsyncClient) -> str:
    """The client's device ID, which a logged-in call participant must have."""
    device_id = client.device_id
    if not device_id:
        msg = "Matrix client has no device_id; cannot participate in a call"
        raise CallJoinError(msg)
    return device_id


class VoiceBridgeLike(Protocol):
    """Media-plane surface the session drives (see ``RealtimeVoiceBridge``)."""

    def set_participant_identities(self, participant_identities: frozenset[str]) -> None:
        """Restrict media input and output to the current Matrix call roster."""
        ...

    def vacate_roster(self) -> None:
        """Keep the last roster's media after the Matrix roster emptied, ending once it leaves the SFU."""
        ...

    async def connect(self, grant: SfuGrant) -> None:
        """Connect to the SFU with the granted credentials."""
        ...

    def set_frame_key(self, participant_identity: str, key: bytes, key_index: int) -> None:
        """Install a frame key; report fatal local failures through the registered handler."""
        ...

    def set_own_key_failure_handler(self, handler: Callable[[], None]) -> None:
        """Report a fatal local key failure during an install or a media event, even before agent startup."""
        ...

    async def start_agent(self, options: CallVoiceAgentOptions) -> None:
        """Start the configured voice agent on the connected room."""
        ...

    def set_speaking_rate(self, rate: float) -> None:
        """Adjust the voice speaking rate for subsequent speech."""
        ...

    async def aclose(self) -> None:
        """Tear down the agent and leave the SFU."""
        ...


class _FrameKeyTransportLike(Protocol):
    """Key distribution surface (see ``ToDeviceFrameKeyTransport``)."""

    async def send_key(
        self,
        *,
        room_id: str,
        key_base64: str,
        key_index: int,
        targets: list[CallMember],
    ) -> list[CallMember]:
        """Deliver our frame key and return the members that received it."""
        ...


@dataclass
class CallSessionDeps:
    """Injected collaborators for one call session."""

    client: nio.AsyncClient
    bridge: VoiceBridgeLike
    key_transport: _FrameKeyTransportLike
    fetch_grant: Callable[[], Coroutine[None, None, SfuGrant]]
    #: Prepares the voice agent while the session joins the call's media.
    prepare_agent: Callable[[], Coroutine[None, None, CallVoiceAgentOptions]]
    livekit_service_url: str
    start_is_allowed: Callable[[], bool]
    clock_ms: Callable[[], int] = lambda: int(time.time() * 1000)
    #: Frame-key timing (grace and activation delay); a wall-clock jump cannot shorten it.
    monotonic_ms: Callable[[], int] = lambda: int(time.monotonic() * 1000)
    #: Transfer ownership of the actual cleanup task before a caller can detach or cancel its wait.
    on_stop_started: Callable[[asyncio.Task[None]], None] | None = None
    #: Awaited once after the session fully stopped (transcript finalization).
    on_stopped: Callable[[], Coroutine[None, None, None]] | None = None
    #: Publish a safe, actionable failure notice into the Matrix room.
    on_failure: Callable[[str], None] | None = None
    #: Fence the process bridge synchronously, before cancellation or Matrix cleanup can yield.
    begin_bridge_close: Callable[[], None] | None = None


@dataclass(slots=True)
class _CallerFrameKey:
    membership: tuple[str, str, int]
    sender: nio.AuthenticatedDevice
    index: int
    key: bytes = field(repr=False)
    received_at_ms: int = field(compare=False)
    token: object = field(default_factory=object, compare=False)


@dataclass
class CallSession:
    """Drives one agent's participation in one room call."""

    room_id: str
    requester_id: str
    e2ee_enabled: bool
    deps: CallSessionDeps
    #: Client UI hint from the profile selected at join time, not sharing authorization.
    native_video: bool = False
    _key_manager: FrameKeyManager = field(init=False)
    _caller_frame_key: _CallerFrameKey | None = field(default=None, init=False, repr=False)
    _tasks: set[asyncio.Task[None]] = field(default_factory=set, init=False)
    _refresh_iteration: int = field(default=1, init=False)
    _created_ts: int | None = field(default=None, init=False)
    _stopped: bool = field(default=False, init=False)
    _stop_task: asyncio.Task[None] | None = field(default=None, init=False)
    _members: list[CallMember] = field(default_factory=list, init=False)
    _key_distribution_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _key_distribution_retry_scheduled: bool = field(default=False, init=False)
    _key_distribution_wakeup_scheduled: bool = field(default=False, init=False)
    _key_retry_attempt: int = field(default=0, init=False)
    _applied_key_generation: int = field(default=-1, init=False)
    _agent_options: CallVoiceAgentOptions | None = field(default=None, init=False)
    _undelivered_key_device_ids: frozenset[str] = field(default_factory=frozenset, init=False)
    _reported_failure_codes: set[str] = field(default_factory=set, init=False)
    _preparing_agent: asyncio.Task[CallVoiceAgentOptions] | None = field(default=None, init=False)
    _starting: asyncio.Task[None] | None = field(default=None, init=False)
    _own_key_failed: bool = field(default=False, init=False)
    #: When each start step finished, in ``time.monotonic()`` seconds.
    start_stages: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        """Initialize the frame-key manager from the client identity."""
        client = self.deps.client
        self._key_manager = FrameKeyManager(
            own_user_id=client.user_id,
            own_device_id=required_device_id(client),
        )

    @property
    def members(self) -> tuple[CallMember, ...]:
        """Return the Matrix call roster this session last applied."""
        return tuple(self._members)

    @property
    def stopped(self) -> bool:
        """Whether the session has begun stopping, even if cleanup is still running."""
        return self._stopped

    def exclusive_sender_key(self, member: CallMember) -> bool:
        """No screen-derived speech while a previously shared voice key could still be active."""
        return not self._stopped and self._key_manager.exclusive_to(member, self._applied_key_generation)

    def current_caller_key(
        self,
        member: CallMember,
        sender: nio.AuthenticatedDevice,
        index: int,
    ) -> tuple[object, bytes] | None:
        """Return only the latest admitted key for this exact private caller and signed device."""
        current = self._caller_frame_key
        if (
            current is not None
            and current.membership == member.membership_identity
            and (current.sender, current.index) == (sender, index)
        ):
            return current.token, current.key
        return None

    @property
    def caller_key_token(self) -> object | None:
        """Check a grant's key generation without retaining the key in consent state."""
        return self._caller_frame_key.token if self._caller_frame_key is not None else None

    @property
    def _local_identity(self) -> str:
        """Our LiveKit participant identity (``user_id:device_id``)."""
        client = self.deps.client
        return f"{client.user_id}:{required_device_id(client)}"

    async def start(self, members: list[CallMember]) -> None:
        """Join the call: connect media, publish membership, distribute keys, then start the voice agent.

        The voice agent is prepared while the media steps, which hold most of a join's wait, run.
        """
        self._members = members
        self._sync_bridge_participants()
        stages = self.start_stages

        def prepared(task: asyncio.Task[CallVoiceAgentOptions]) -> None:
            stages["agent_prepared"] = time.monotonic()
            # A join that fails in a media step never awaits the preparation, so take its failure here.
            if not task.cancelled():
                task.exception()

        preparing: asyncio.Task[CallVoiceAgentOptions] | None = None
        self._starting = asyncio.current_task()
        try:
            # A caller whose access went while the service was discovered gets no agent built.
            self._require_start_allowed()
            if self.e2ee_enabled:
                self.deps.bridge.set_own_key_failure_handler(self._fail_own_key)
            preparing = self._preparing_agent = asyncio.create_task(
                self.deps.prepare_agent(),
                name=f"matrix_rtc_prepare_agent_{self.room_id}",
            )
            preparing.add_done_callback(prepared)
            grant = await self.deps.fetch_grant()
            stages["sfu_granted"] = time.monotonic()
            self._require_start_allowed()
            try:
                await self.deps.bridge.connect(grant)
            except Exception as error:
                # livekit raises SDK-native exception types; convert them so the
                # manager's join guard handles them as an ordinary failed join.
                msg = f"LiveKit SFU connect failed: {error}"
                raise CallJoinError(msg) from error
            stages["sfu_connected"] = time.monotonic()
            self._require_start_allowed()
            await self._publish_membership(initial=True)
            stages["membership_published"] = time.monotonic()
            self._require_start_allowed()
            if self.e2ee_enabled:
                await self._distribute_keys()
                stages["keys_sent"] = time.monotonic()
                self._require_start_allowed()
            self._spawn(self._membership_refresh_loop())
            # Shielded: a cancelled start leaves the media at once instead of after an agent build drains.
            options = self._agent_options = await asyncio.shield(preparing)
            self._require_start_allowed()
            await self._start_agent(options)
            stages["agent_started"] = time.monotonic()
            self._require_start_allowed()
        except BaseException as error:
            await self._end_failed_start(error, preparing)
            if self._own_key_failed and isinstance(error, asyncio.CancelledError) and error.args == (_OWN_KEY_FAILURE,):
                self._require_start_allowed()
            raise
        finally:
            self._starting = None
        logger.info("call_joined", room_id=self.room_id, identity=self._local_identity)

    async def _start_agent(self, options: CallVoiceAgentOptions) -> None:
        try:
            await self.deps.bridge.start_agent(options)
        except CallJoinError:
            raise
        except Exception as error:
            msg = f"Voice agent start failed: {error}"
            raise CallJoinError(msg) from error

    async def _end_failed_start(
        self,
        error: BaseException,
        preparing: asyncio.Task[CallVoiceAgentOptions] | None,
    ) -> None:
        """Leave the media first, then wait out the agent preparation, whose failure decides the outcome."""
        if preparing is not None:
            preparing.cancel()
        try:
            await self.stop()
        except Exception:
            # The manager logs the tracked stop failure separately; preserve the startup outcome.
            if self.deps.on_stop_started is None:
                raise
        finally:
            if preparing is not None:
                # The real agent build finishes before it takes a cancellation, and none may outlive the start.
                # Awaited directly, so a cancellation arriving now still finds the wait running.
                await wait_for_future_until_complete(asyncio.gather(preparing, return_exceptions=True))
        if not isinstance(error, Exception) or isinstance(error, CallStartRevokedError) or preparing is None:
            return
        failure = None if preparing.cancelled() else preparing.exception()
        if failure is not None and failure is not error:
            # An agent that cannot start is skipped, whatever media step failed after its preparation did.
            raise failure

    def _require_start_allowed(self) -> None:
        """Abort before the next call-start side effect when ownership was revoked or the agent's preparation failed."""
        if self._own_key_failed and self.deps.start_is_allowed():
            raise CallJoinError(_OWN_KEY_FAILURE_NOTICE)
        if self._stopped or not self.deps.start_is_allowed():
            raise CallStartRevokedError
        preparing = self._preparing_agent
        if preparing is not None and preparing.done():
            # Raises the preparation's failure, so a call whose agent cannot start publishes nothing more.
            preparing.result()

    async def on_members_changed(self, members: list[CallMember]) -> None:
        """React to remote membership changes (key rotation/sharing)."""
        if self._stopped:
            return
        if self._caller_frame_key is not None and (
            len(members) != 1 or members[0].membership_identity != self._caller_frame_key.membership
        ):
            self._caller_frame_key = None
        self._members = members
        self._sync_bridge_participants()
        if not self.e2ee_enabled:
            return
        # A roster change is a fresh delivery opportunity: restart the backoff.
        self._key_retry_attempt = 0
        await self._distribute_keys()

    def vacate_roster(self) -> None:
        """Keep this roster's media and frame keys while the caller's lapsed membership returns."""
        self._caller_frame_key = None
        if not self._stopped:
            self.deps.bridge.vacate_roster()

    def on_key_received(self, received: ReceivedFrameKey, *, sender: nio.AuthenticatedDevice | None = None) -> bool:
        """Handle an inbound frame key; return false when the manager should buffer it."""
        if self._stopped:
            return not self._own_key_failed  # Only fatal cleanup expects a replacement session.
        member = next(
            (
                candidate
                for candidate in self._members
                if candidate.user_id == received.user_id and candidate.device_id == received.claimed_device_id
            ),
            None,
        )
        if member is None:
            return False
        participant_identity = f"{member.user_id}:{member.device_id}"
        if participant_identity == self._local_identity:
            # A colon in a server or device ID can make another device's identity read as ours.
            logger.warning("call_frame_key_aliases_own_identity", room_id=self.room_id, user_id=member.user_id)
            return True
        inbound = self._key_manager.receive(
            received,
            participant_identity=participant_identity,
        )
        if inbound is None:
            return True
        if self.native_video and self.e2ee_enabled and self._members == [member] and sender is not None:
            current = self._caller_frame_key
            if current is None or received.received_at_ms >= current.received_at_ms:
                admitted = _CallerFrameKey(
                    member.membership_identity,
                    sender,
                    inbound.key_index,
                    inbound.key,
                    received.received_at_ms,
                )
                if current is not None and current == admitted:
                    current.received_at_ms = admitted.received_at_ms
                else:
                    self._caller_frame_key = admitted
        self.deps.bridge.set_frame_key(inbound.participant_identity, inbound.key, inbound.key_index)
        if self._stopped:
            return False  # A synchronous fatal callback needs this event on the replacement.
        logger.info(
            "call_frame_key_installed",
            room_id=self.room_id,
            participant=inbound.participant_identity,
            key_index=inbound.key_index,
        )
        # Decrypting this Olm event proves that a usable bidirectional session
        # now exists with the sender. Wake outbound key distribution
        # immediately instead of waiting for the old bounded retry timer (or a
        # future membership change after that retry budget was exhausted).
        if self.e2ee_enabled and self._created_ts is not None:
            self._wake_key_distribution_after_inbound_key()
        return True

    def _wake_key_distribution_after_inbound_key(self) -> None:
        """Coalesce immediate outbound retries after authenticated key intake."""
        if self._stopped or self._key_distribution_wakeup_scheduled:
            return
        self._key_distribution_wakeup_scheduled = True
        self._spawn(self._redistribute_after_inbound_key())

    async def _redistribute_after_inbound_key(self) -> None:
        """Retry our key now that inbound Olm traffic established a session."""
        try:
            self._key_retry_attempt = 0
            await self._distribute_keys()
        except _MATRIX_NETWORK_ERRORS as error:
            logger.warning("call_key_distribution_error", room_id=self.room_id, error=str(error))
            self._schedule_key_distribution_retry()
        finally:
            self._key_distribution_wakeup_scheduled = False

    def fence_media(self) -> None:
        """Signal process-owned media without waiting for cleanup."""
        if self.deps.begin_bridge_close is not None:
            try:
                self.deps.begin_bridge_close()
            except Exception:
                logger.warning("call_process_shutdown_signal_failed", room_id=self.room_id, exc_info=True)

    def begin_stop(self) -> None:
        """Fence the session immediately and start its single owned cleanup task."""
        if self._stop_task is None:
            self._stopped = True
            self._caller_frame_key = None
            self._stop_task = asyncio.create_task(
                self._run_stop(),
                name=f"matrix_rtc_stop_{self.room_id}",
            )
            if self.deps.on_stop_started is not None:
                self.deps.on_stop_started(self._stop_task)
            self.fence_media()

    async def stop(self) -> None:
        """Leave the call through one cancellation-safe shared cleanup task."""
        self.begin_stop()
        assert self._stop_task is not None
        await asyncio.shield(self._stop_task)

    async def _run_stop(self) -> None:
        """Clear membership, cancel background work, and close media once."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        # Media must close even while Matrix is stalled, but membership clear must follow any in-flight refresh.
        close = asyncio.create_task(self.deps.bridge.aclose())
        try:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await self._clear_membership()
        finally:
            try:
                await close
            finally:
                if self.deps.on_stopped is not None:
                    await self.deps.on_stopped()
        logger.info("call_left", room_id=self.room_id, identity=self._local_identity)

    async def _distribute_keys(self) -> None:
        async with self._key_distribution_lock:
            if self._stopped:
                return
            members = list(self._members)
            distribution = self._key_manager.update_memberships(members, self.deps.monotonic_ms())
            if distribution is None:
                return
            delivered: list[CallMember] = []
            raised = True
            try:
                if distribution.targets:
                    self._key_manager.mark_exposed(distribution)
                    delivered = await self.deps.key_transport.send_key(
                        room_id=self.room_id,
                        key_base64=distribution.key_base64,
                        key_index=distribution.key_index,
                        targets=list(distribution.targets),
                    )
                raised = False
            finally:
                first_attempt = self._key_manager.mark_distributed(distribution, tuple(delivered))
                delivered_members = set(delivered)
                undelivered_device_ids = frozenset(
                    target.device_id for target in distribution.targets if target not in delivered_members
                )
                if not undelivered_device_ids:
                    self._key_retry_attempt = 0
                    self._undelivered_key_device_ids = frozenset()
                else:
                    self._schedule_key_distribution_retry(undelivered_device_ids)
                # One deadline per key generation, fixed when its first send attempt ends. A raised send
                # fixes it too (fail closed), so the old key still retires.
                own_key = (distribution.key, distribution.key_index, distribution.generation)
                if first_attempt and not self._stopped and (raised or distribution.generation):
                    delay_ms = USE_KEY_DELAY_MS if distribution.generation else 0
                    self._spawn(self._apply_own_key_at(self.deps.monotonic_ms() + delay_ms, *own_key))
            if first_attempt and distribution.generation == 0:
                self._apply_own_key(*own_key)

    def _schedule_key_distribution_retry(
        self,
        undelivered_device_ids: frozenset[str] | None = None,
    ) -> None:
        """Re-attempt undelivered recipients on a bounded backoff."""
        if undelivered_device_ids is not None:
            self._undelivered_key_device_ids = undelivered_device_ids
        if self._key_distribution_retry_scheduled or self._stopped:
            return
        if self._key_retry_attempt >= len(_KEY_DISTRIBUTION_RETRY_DELAYS_S):
            logger.warning(
                "call_key_distribution_gave_up",
                room_id=self.room_id,
                hint="undelivered recipients will be retried on the next membership change",
            )
            target_devices = ", ".join(sorted(self._undelivered_key_device_ids)) or "unknown device"
            self._report_failure_once(
                "outbound_encryption_key_missing",
                "Encrypted call setup error: MindRoom could not deliver the agent's media encryption key to "
                f"your Matrix device ({target_devices}) after several retries. You may be able to speak to the "
                "agent, but you will not hear its audio. Leave and rejoin the call after the client has fully "
                "synced. If it repeats, restart the Matrix client and have the server operator check Olm "
                "one-time-key counts and encrypted to-device delivery for that device.",
            )
            return
        delay_s = _KEY_DISTRIBUTION_RETRY_DELAYS_S[self._key_retry_attempt]
        self._key_retry_attempt += 1
        self._key_distribution_retry_scheduled = True
        self._spawn(self._retry_key_distribution(delay_s))

    async def _retry_key_distribution(self, delay_s: float) -> None:
        try:
            await asyncio.sleep(delay_s)
        finally:
            self._key_distribution_retry_scheduled = False
        if not self._stopped:
            try:
                await self._distribute_keys()
            except _MATRIX_NETWORK_ERRORS as error:
                logger.warning("call_key_distribution_error", room_id=self.room_id, error=str(error))
                self._schedule_key_distribution_retry()

    def _report_failure_once(self, code: str, message: str) -> None:
        """Coalesce one actionable room notice per failure mode."""
        if code in self._reported_failure_codes or self.deps.on_failure is None:
            return
        self._reported_failure_codes.add(code)
        self.deps.on_failure(message)

    def _apply_own_key(self, key: bytes, key_index: int, generation: int) -> None:
        # Only a newer generation applies, so an older key never takes slot 0 or our senders back.
        if self._stopped or generation <= self._applied_key_generation:
            return
        self.deps.bridge.set_frame_key(self._local_identity, key, key_index)
        if not self._stopped:
            self._applied_key_generation = generation

    def _fail_own_key(self) -> None:
        """Stop without the room lock, then let the manager retry the join or replace the active session."""
        if self._stopped:
            return
        self._own_key_failed = True
        starting = self._starting
        if starting is not None and starting is not asyncio.current_task() and not starting.cancelling():
            # A child or SDK event may fail while startup is waiting on the agent or a provider.
            starting.cancel(_OWN_KEY_FAILURE)
        self.begin_stop()
        self._report_failure_once(_OWN_KEY_FAILURE, _OWN_KEY_FAILURE_NOTICE)
        if starting is None and self._agent_options is not None:
            terminate = self._agent_options.on_session_terminated
            if terminate is not None:
                terminate(True)

    def _sync_bridge_participants(self) -> None:
        """Apply the authoritative Matrix call roster to the SFU bridge."""
        self.deps.bridge.set_participant_identities(
            frozenset(f"{member.user_id}:{member.device_id}" for member in self._members),
        )

    async def _apply_own_key_at(self, deadline_ms: int, key: bytes, key_index: int, generation: int) -> None:
        # Outside the distribution lock: a newer key's slow send cannot postpone this one.
        await asyncio.sleep(max(0, deadline_ms - self.deps.monotonic_ms()) / 1000)
        self._apply_own_key(key, key_index, generation)

    async def _publish_membership(self, *, initial: bool, expires_iteration: int | None = None) -> bool:
        """Publish or refresh our membership state event; returns success."""
        client = self.deps.client
        now = self.deps.clock_ms()
        if self._created_ts is None:
            self._created_ts = now
        device_id = required_device_id(client)
        content = build_membership_content(
            user_id=client.user_id,
            device_id=device_id,
            livekit_service_url=self.deps.livekit_service_url,
            expires_ms=DEFAULT_MEMBERSHIP_EXPIRES_MS
            * (self._refresh_iteration if expires_iteration is None else expires_iteration),
            # Like matrix-js-sdk: the first event carries no created_ts (a
            # "join", timestamped by the server); refreshes repeat the
            # original timestamp so the expiry window stays anchored.
            created_ts=None if initial else self._created_ts,
            native_video=self.native_video,
        )
        response = await client.room_put_state(
            self.room_id,
            CALL_MEMBER_EVENT_TYPE,
            content,
            state_key=membership_state_key(client.user_id, device_id),
        )
        if isinstance(response, nio.RoomPutStateError):
            message = f"Failed to publish call membership in {self.room_id}: {response.message}"
            if initial:
                raise CallJoinError(message)
            logger.warning("call_membership_refresh_failed", room_id=self.room_id, error=response.message)
            return False
        return True

    async def _membership_refresh_loop(self) -> None:
        while not self._stopped:
            created_ts = self._created_ts if self._created_ts is not None else self.deps.clock_ms()
            target_ms = (
                created_ts + DEFAULT_MEMBERSHIP_EXPIRES_MS * self._refresh_iteration - _MEMBERSHIP_REFRESH_MARGIN_MS
            )
            delay_ms = max(0, target_ms - self.deps.clock_ms())
            await asyncio.sleep(delay_ms / 1000)
            if self._stopped:
                return
            try:
                next_iteration = self._refresh_iteration + 1
                published = await self._publish_membership(initial=False, expires_iteration=next_iteration)
            except _MATRIX_NETWORK_ERRORS as error:
                logger.warning("call_membership_refresh_error", room_id=self.room_id, error=str(error))
                published = False
            if not published:
                # Retry the SAME refresh window after a short delay instead of
                # skipping ahead a whole expiry period (which would let the
                # membership expire out of the roster).
                await asyncio.sleep(_MEMBERSHIP_REFRESH_RETRY_MS / 1000)
                continue
            self._refresh_iteration = next_iteration

    async def _clear_membership(self) -> None:
        client = self.deps.client
        try:
            response = await client.room_put_state(
                self.room_id,
                CALL_MEMBER_EVENT_TYPE,
                {},
                state_key=membership_state_key(client.user_id, required_device_id(client)),
            )
        except _MATRIX_NETWORK_ERRORS as error:
            logger.warning("call_membership_clear_failed", room_id=self.room_id, error=str(error))
            return
        if isinstance(response, nio.RoomPutStateError):
            logger.warning("call_membership_clear_failed", room_id=self.room_id, error=response.message)

    def _spawn(self, coro: Coroutine[None, None, None]) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)

        def _observe(done: asyncio.Task[None]) -> None:
            self._tasks.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.warning("call_session_task_failed", room_id=self.room_id, error=str(done.exception()))

        task.add_done_callback(_observe)

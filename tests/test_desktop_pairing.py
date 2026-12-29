"""Tests for requester-agent Desktop pairing over authenticated Matrix events."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import nio
import pytest
from nio import AuthenticatedDevice, AuthenticatedToDeviceEvent
from nio.durable import RecordKind, SyncBatch, SyncRecord

import mindroom.tools  # noqa: F401
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.bot import AgentBot
from mindroom.commands.desktop_commands import (
    DesktopCommandScope,
    admits_desktop_revocation,
    desktop_room_agent,
    handle_desktop_command,
)
from mindroom.commands.handler import handle_command
from mindroom.commands.parsing import Command, CommandType
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.generated_agents import GeneratedAgentInfo
from mindroom.config.personal_agents import (
    CreatedAgentEntry,
    GeneratedAgentEdits,
    PersonalAgentRoster,
    PersonalAgentRosterEntry,
    personal_agent_roster_path,
)
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.credentials.manager import CredentialsManager, CredentialsUnreadableError, get_runtime_credentials_manager
from mindroom.desktop.configuration import desktop_configuration_state
from mindroom.desktop.credentials import load_desktop_credentials, pair_desktop_computer
from mindroom.desktop.identity import DesktopControllerIdentity, DesktopIdentityError
from mindroom.desktop.pairing import (
    DesktopPairingError,
    claim_desktop_pairing,
    confirm_desktop_pairing,
    create_desktop_pairing,
)
from mindroom.desktop.pairing_client import send_desktop_pairing_claim
from mindroom.desktop.pairing_receiver import _DesktopPairingReceiver, register_desktop_pairing_receiver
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
    DesktopPairingMetadata,
    DesktopRosterResult,
    DesktopSetupDescriptor,
    DesktopSetupOffer,
    DesktopSetupRequest,
    DesktopTargetedDeviceRequest,
    desktop_pairing_verification,
)
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.olm_to_device import OlmToDeviceError
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.orchestration.bot_receivers import register_bot_receivers
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.personal_agents import _write_personal_agent_roster
from tests.access_schema_support import joined_members_response, refresh_memberships
from tests.authorization_helpers import make_test_bot_for_entity, make_test_command_handler_context
from tests.desktop_roster_helpers import seed_desktop_document
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.runtime_fixture_helpers import make_matrix_client_mock, test_runtime_paths
from tests.support.config_reload import install_bots, published_config_load

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


_TOMBSTONE = {"v": 2, "legacy_untargeted_ok": False, "devices": []}


def test_pairing_binds_claim_and_confirmation_to_requester_agent(tmp_path: Path) -> None:
    """Only the initiating requester-agent scope can consume a device claim."""
    runtime_paths = test_runtime_paths(tmp_path)
    pairing = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
        now=100,
    )

    with pytest.raises(DesktopPairingError, match="another agent"):
        claim_desktop_pairing(
            runtime_paths,
            token=pairing.token,
            agent_name="other",
            device_user_id="@alice:example.org",
            device_id="DEVICE",
            device_ed25519="fingerprint",
            now=101,
        )

    claim_desktop_pairing(
        runtime_paths,
        token=pairing.token,
        agent_name="computer",
        device_user_id="@alice:example.org",
        device_id="DEVICE",
        device_ed25519="fingerprint",
        now=101,
    )

    with (
        pytest.raises(DesktopPairingError, match="requester and agent"),
        confirm_desktop_pairing(
            runtime_paths,
            token=pairing.token,
            requester_id="@bob:example.org",
            agent_name="computer",
            verification="ignored",
            now=102,
        ),
    ):
        pass

    verification = desktop_pairing_verification(pairing.token, "fingerprint")
    with (
        pytest.raises(DesktopPairingError, match="verification"),
        confirm_desktop_pairing(
            runtime_paths,
            token=pairing.token,
            requester_id="@alice:example.org",
            agent_name="computer",
            verification="wrong-device",
            now=102,
        ),
    ):
        pass

    with confirm_desktop_pairing(
        runtime_paths,
        token=pairing.token,
        requester_id="@alice:example.org",
        agent_name="computer",
        verification=verification,
        now=102,
    ) as confirmed:
        pass
    assert confirmed.device_user_id == "@alice:example.org"
    assert confirmed.device_id == "DEVICE"
    assert confirmed.device_ed25519 == "fingerprint"

    with (
        pytest.raises(DesktopPairingError, match="invalid or expired"),
        confirm_desktop_pairing(
            runtime_paths,
            token=pairing.token,
            requester_id="@alice:example.org",
            agent_name="computer",
            verification=verification,
            now=103,
        ),
    ):
        pass


@pytest.mark.parametrize("retry", [None, DesktopPairingMetadata(label="Travel")])
def test_repeated_desktop_claim_preserves_unsupplied_metadata(
    tmp_path: Path,
    retry: DesktopPairingMetadata | None,
) -> None:
    """A retry can update a supplied field without clearing the other fields at confirmation."""
    paths = test_runtime_paths(tmp_path)
    pairing = create_desktop_pairing(paths, requester_id="@alice:example.org", agent_name="computer")
    identity = {
        "token": pairing.token,
        "agent_name": "computer",
        "device_user_id": "@alice:example.org",
        "device_id": "DEVICE",
        "device_ed25519": "fingerprint",
    }
    initial = DesktopPairingMetadata(hostname="desk.local", platform="darwin", label="Desk")
    claim_desktop_pairing(paths, **identity, metadata=initial)
    expected = (
        initial if retry is None else DesktopPairingMetadata(hostname="desk.local", platform="darwin", label="Travel")
    )
    assert claim_desktop_pairing(paths, **identity, metadata=retry).metadata == expected
    with confirm_desktop_pairing(
        paths,
        token=pairing.token,
        requester_id="@alice:example.org",
        agent_name="computer",
        verification=desktop_pairing_verification(pairing.token, "fingerprint"),
    ) as confirmed:
        assert confirmed.metadata == expected


def test_pairing_stores_only_a_hash_and_expires(tmp_path: Path) -> None:
    """The raw bearer code is not persisted and an expired code cannot be claimed."""
    runtime_paths = test_runtime_paths(tmp_path)
    pairing = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
        now=100,
    )
    database_path = runtime_paths.storage_root / "tracking" / "desktop_pairing.sqlite"
    with sqlite3.connect(database_path) as connection:
        token_hash = connection.execute("SELECT token_hash FROM desktop_pairings").fetchone()[0]
    assert token_hash != pairing.token
    assert pairing.token.encode() not in database_path.read_bytes()

    with pytest.raises(DesktopPairingError, match="invalid or expired"):
        claim_desktop_pairing(
            runtime_paths,
            token=pairing.token,
            agent_name="computer",
            device_user_id="@alice:example.org",
            device_id="DEVICE",
            device_ed25519="fingerprint",
            now=pairing.expires_at,
        )


@pytest.mark.asyncio
async def test_pairing_claim_uses_authenticated_device_store_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claim content cannot choose the stored Matrix user, device, or fingerprint."""
    runtime_paths = test_runtime_paths(tmp_path)
    pairing = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
    )
    device = SimpleNamespace(ed25519="signed-fingerprint", curve25519="curve-key", deleted=False, blacklisted=False)
    client = SimpleNamespace(
        olm=SimpleNamespace(device_store={"@alice:example.org": {"SIGNED": device}}),
    )
    event = AuthenticatedToDeviceEvent(
        source={"content": DesktopPairingClaim(pairing.token).to_content()},
        sender="@alice:example.org",
        type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice("@alice:example.org", "SIGNED", "curve-key", "signed-fingerprint"),
    )
    send_ack = AsyncMock()
    monkeypatch.setattr("mindroom.desktop.pairing_receiver.send_encrypted_to_device", send_ack)

    await _DesktopPairingReceiver(
        client=client,  # type: ignore[arg-type]
        agent_name="computer",
        runtime_paths=runtime_paths,
    ).on_event(event)

    with confirm_desktop_pairing(
        runtime_paths,
        token=pairing.token,
        requester_id="@alice:example.org",
        agent_name="computer",
        verification=desktop_pairing_verification(pairing.token, "signed-fingerprint"),
    ) as confirmed:
        pass
    assert (
        confirmed.device_user_id,
        confirmed.device_id,
        confirmed.device_ed25519,
    ) == ("@alice:example.org", "SIGNED", "signed-fingerprint")
    assert send_ack.await_args.kwargs["event_type"] == DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE
    assert DesktopPairingAccepted.from_content(send_ack.await_args.kwargs["content"]).verification == (
        desktop_pairing_verification(pairing.token, "signed-fingerprint")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ack_failure", [False, True])
async def test_pairing_client_retries_until_authenticated_controller_ack(
    monkeypatch: pytest.MonkeyPatch,
    ack_failure: bool,
) -> None:
    """Pairing consumes durable acknowledgements and removes its scoped callback."""
    controller = PinnedMatrixDevice("@computer:example.org", "CLOUD", "cloud-fingerprint")
    verification = desktop_pairing_verification("pair-code", "desktop-fingerprint")
    ready = asyncio.Event()
    acknowledged = asyncio.Event()
    client = nio.AsyncClient("https://matrix.example.org", config=nio.AsyncClientConfig(encryption_enabled=False))
    client.olm = SimpleNamespace(
        account=SimpleNamespace(identity_keys={"ed25519": "desktop-fingerprint"}),
        device_store={
            controller.user_id: {
                controller.device_id: SimpleNamespace(
                    ed25519=controller.ed25519,
                    curve25519="curve-key",
                    deleted=False,
                    blacklisted=False,
                ),
            },
        },
    )
    event = AuthenticatedToDeviceEvent(
        source={"content": DesktopPairingAccepted(verification).to_content()},
        sender=controller.user_id,
        type=DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice(
            controller.user_id,
            controller.device_id,
            "curve-key",
            controller.ed25519,
        ),
    )
    batch = SyncBatch(uuid4(), 1, (SyncRecord(RecordKind.TO_DEVICE, None, event.source),))

    class Source:
        async def run(self) -> None:
            await asyncio.Event().wait()

        async def wait_for_work(self) -> None:
            await ready.wait()

        async def next_batch(self) -> SyncBatch:
            ready.clear()
            return batch

        async def dispatch(self, _record: SyncRecord) -> None:
            await client._on_to_device(event)

        async def ack(self, _batch: SyncBatch) -> None:
            if ack_failure:
                await asyncio.sleep(0.01)
                msg = "durable acknowledgement failed"
                raise OSError(msg)
            acknowledged.set()

    sends = []

    async def send_claim(*_args: object, **_kwargs: object) -> None:
        sends.append("claim")
        if len(sends) == 2:
            ready.set()

    owner = SimpleNamespace(client=client, source=Source())
    monkeypatch.setattr("mindroom.desktop.pairing_client.resolve_pinned_device", AsyncMock())
    monkeypatch.setattr("mindroom.desktop.pairing_client.prepare_desktop_client", AsyncMock())
    monkeypatch.setattr("mindroom.desktop.pairing_client.send_encrypted_to_device", send_claim)
    monkeypatch.setattr("mindroom.desktop.pairing_client._PAIRING_RETRY_SECONDS", 0, raising=False)
    try:
        if ack_failure:
            with pytest.raises(OSError, match="durable acknowledgement failed"):
                await send_desktop_pairing_claim(owner, controller, code="pair-code")
            assert not acknowledged.is_set()
        else:
            assert await send_desktop_pairing_claim(owner, controller, code="pair-code") == verification
            assert sends == ["claim", "claim"]
            assert acknowledged.is_set()
        assert client.to_device_callbacks == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_pairing_callback_removed_when_pinning_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Early preparation errors cannot leave a stale pairing callback registered."""
    client = nio.AsyncClient("https://matrix.example.org", config=nio.AsyncClientConfig(encryption_enabled=False))
    client.olm = SimpleNamespace(account=SimpleNamespace(identity_keys={"ed25519": "desktop-fingerprint"}))
    monkeypatch.setattr(
        "mindroom.desktop.pairing_client.resolve_pinned_device",
        AsyncMock(side_effect=OlmToDeviceError("pin changed")),
    )
    try:
        with pytest.raises(OlmToDeviceError, match="pin changed"):
            await send_desktop_pairing_claim(
                SimpleNamespace(client=client, source=object()),
                PinnedMatrixDevice("@c:example.org", "C", "key"),
                code="code",
            )
        assert client.to_device_callbacks == []
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_pairing_claim_contains_database_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient pairing storage failures must not fail the Matrix callback."""

    def fail_claim(*_args: object, **_kwargs: object) -> None:
        message = "database is locked"
        raise sqlite3.OperationalError(message)

    monkeypatch.setattr("mindroom.desktop.pairing_receiver.claim_desktop_pairing", fail_claim)
    device = SimpleNamespace(ed25519="signed-fingerprint", curve25519="curve-key", deleted=False, blacklisted=False)
    client = SimpleNamespace(
        olm=SimpleNamespace(device_store={"@desktop:example.org": {"SIGNED": device}}),
    )
    event = AuthenticatedToDeviceEvent(
        source={"content": DesktopPairingClaim("pairing-token").to_content()},
        sender="@desktop:example.org",
        type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
        authenticated_sender=AuthenticatedDevice("@desktop:example.org", "SIGNED", "curve-key", "signed-fingerprint"),
    )

    await _DesktopPairingReceiver(
        client=client,  # type: ignore[arg-type]
        agent_name="computer",
        runtime_paths=test_runtime_paths(tmp_path),
    ).on_event(event)


def test_pairing_receiver_registration_owns_desktop_enablement_check(tmp_path: Path) -> None:
    """The transport collaborator registers only concrete agents, skipping router/unknown entities."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate local apps",
                    "tools": ["desktop"],
                },
                "chat": {
                    "display_name": "Chat",
                    "role": "Talk",
                    "tools": [],
                },
            },
        },
        runtime_paths,
    )
    client = SimpleNamespace(add_to_device_callback=Mock())

    register_desktop_pairing_receiver(
        config,
        client=client,  # type: ignore[arg-type]
        agent_name="router",
        runtime_paths=runtime_paths,
        callback_wrapper=lambda callback: callback,
    )
    client.add_to_device_callback.assert_not_called()

    register_desktop_pairing_receiver(
        config,
        client=client,  # type: ignore[arg-type]
        agent_name="computer",
        runtime_paths=runtime_paths,
        callback_wrapper=lambda callback: callback,
    )

    callback, event_type = client.add_to_device_callback.call_args.args
    assert callback.__self__.agent_name == "computer"
    assert event_type is AuthenticatedToDeviceEvent


@pytest.mark.parametrize("public_override", [{}, {"MATRIX_PUBLIC_HOMESERVER": "https://matrix.example.org"}])
def test_setup_command_uses_public_homeserver_and_access_flag(
    tmp_path: Path,
    public_override: dict[str, str],
) -> None:
    """Terminal and legacy Mac setup agree on reachable Desktop settings."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate local apps",
                    "tools": ["desktop"],
                },
            },
        },
        runtime_paths,
    )
    controller_identity = lambda _entity_name: SimpleNamespace(  # noqa: E731
        user_id="@computer:example.org",
        device_id="CLOUD",
        ed25519="cloud-fingerprint",
    )
    scope = DesktopCommandScope(
        config=config,
        runtime_paths=runtime_paths,
        agent_name="computer",
        requester_id="@alice:example.org",
        controller_identity=controller_identity,
    )

    setup_response = handle_desktop_command("setup", scope=scope)
    setup_command = next(line for line in setup_response.splitlines() if line.startswith("mindroom desktop setup"))
    assert setup_command.startswith(
        "mindroom desktop setup --user-id @alice:example.org --homeserver http://localhost:8008 --code ",
    )
    assert "--allow-requester @alice:example.org" in setup_command
    assert "--allow-agent computer" in setup_command
    assert "--controller-user-id @computer:example.org" in setup_command
    assert "--cloudflare-access" not in setup_command

    public_runtime_paths = replace(
        runtime_paths,
        process_env={
            **runtime_paths.process_env,
            "MINDROOM_DESKTOP_MATRIX_HOMESERVER": "https://legacy.example.org"
            if public_override
            else "https://matrix.example.org",
            **public_override,
            "MINDROOM_DESKTOP_CLOUDFLARE_ACCESS": "true",
        },
    )
    public_setup_response = handle_desktop_command(
        "setup",
        scope=replace(scope, runtime_paths=public_runtime_paths),
    )
    primary, legacy_heading, legacy = public_setup_response.partition("**Legacy setup for the MindRoom menu bar app**")
    assert "MindRoom Chat for macOS, choose **Give Mac Access**" in primary
    assert "```json" not in primary
    public_setup_command = next(line for line in primary.splitlines() if line.startswith("mindroom desktop setup"))
    assert "--homeserver https://matrix.example.org" in public_setup_command
    assert public_setup_command.endswith("--cloudflare-access")
    token_match = re.search(r"--code ([A-Za-z0-9_-]+)", public_setup_command)
    assert token_match is not None
    assert legacy_heading
    json_match = re.search(r"```json\n(.*?)\n```", legacy, re.DOTALL)
    assert json_match is not None
    assert DesktopSetupDescriptor.from_content(json.loads(json_match.group(1))) == DesktopSetupDescriptor(
        homeserver="https://matrix.example.org",
        user_id="@alice:example.org",
        code=token_match.group(1),
        controller_user_id="@computer:example.org",
        controller_device_id="CLOUD",
        controller_ed25519="cloud-fingerprint",
        requester_id="@alice:example.org",
        agent_name="computer",
        cloudflare_access=True,
    )
    message_content = format_message_with_mentions(
        config,
        public_runtime_paths,
        public_setup_response,
    )
    assert message_content["body"] == public_setup_response
    assert "https://matrix.to/#/" not in message_content["formatted_body"]
    assert "m.mentions" not in message_content


@pytest.mark.parametrize("paired", [False, True], ids=["unpaired", "legacy-pairing"])
def test_setup_command_warns_about_legacy_replacement_only_when_paired(tmp_path: Path, *, paired: bool) -> None:
    """Setup distinguishes first-time pairing from adding to an existing pairing."""
    paths = test_runtime_paths(tmp_path)
    scope = DesktopCommandScope(
        _desktop_config(paths),
        paths,
        "computer",
        "@alice:example.org",
        lambda name: DesktopControllerIdentity(name, "@computer:example.org", "CLOUD", "cloud-key"),
    )
    manager = get_runtime_credentials_manager(paths)
    store_scope = {"requester_id": scope.requester_id, "agent_name": scope.agent_name}
    legacy = {"device_user_id": scope.requester_id, "device_id": "ONE", "device_ed25519": "one-key"}
    if paired:
        seed_desktop_document(manager, legacy, **store_scope)

    response = handle_desktop_command("setup", scope=scope)

    assert "Desktop pairing started" in response
    assert "\n```bash\nmindroom desktop setup " in response
    warning = "Older MindRoom Chat versions replace a sole legacy pairing instead of adding a second computer."
    if paired:
        assert "run the terminal command below" in response
        assert "multi-computer-capable MindRoom Chat" in response
        assert warning in response
    else:
        assert "MindRoom Chat for macOS, choose **Give Mac Access**" in response
        assert warning not in response
    assert load_desktop_credentials(manager, **store_scope) == (legacy if paired else None)


def test_confirmation_keeps_claim_retryable_when_controller_lookup_fails(
    tmp_path: Path,
) -> None:
    """Startup-guidance failure must not consume a valid pairing claim."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {"computer": {"display_name": "Computer", "role": "Operate apps", "tools": ["desktop"]}},
        },
        runtime_paths,
    )
    controller = SimpleNamespace(
        user_id="@computer:example.org",
        device_id="CLOUD",
        ed25519="cloud-fingerprint",
    )
    identity_lookup = Mock(return_value=controller)
    scope = DesktopCommandScope(
        config=config,
        runtime_paths=runtime_paths,
        agent_name="computer",
        requester_id="@alice:example.org",
        controller_identity=identity_lookup,
    )
    setup_response = handle_desktop_command("setup", scope=scope)
    token_match = re.search(r"--code ([A-Za-z0-9_-]+)", setup_response)
    assert token_match is not None
    token = token_match.group(1)
    claim_desktop_pairing(
        runtime_paths,
        token=token,
        agent_name="computer",
        device_user_id="@alice:example.org",
        device_id="ALICE",
        device_ed25519="alice-fingerprint",
    )
    verification = desktop_pairing_verification(token, "alice-fingerprint")

    identity_lookup.side_effect = DesktopIdentityError("controller unavailable")
    assert "controller unavailable" in handle_desktop_command(f"confirm {token} {verification}", scope=scope)
    identity_lookup.side_effect = None
    assert "Desktop paired" in handle_desktop_command(f"confirm {token} {verification}", scope=scope)


def test_chat_confirmation_reports_consumed_code_when_roster_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed publication needs a new code, not a retry of the same confirmation."""
    paths = test_runtime_paths(tmp_path)
    scope = DesktopCommandScope(
        _desktop_config(paths),
        paths,
        "computer",
        "@alice:example.org",
        lambda name: DesktopControllerIdentity(name, "@computer:example.org", "CLOUD", "cloud-key"),
    )
    code = create_desktop_pairing(paths, requester_id=scope.requester_id, agent_name=scope.agent_name).token
    claim_desktop_pairing(
        paths,
        token=code,
        agent_name=scope.agent_name,
        device_user_id=scope.requester_id,
        device_id="HELPER1",
        device_ed25519="helper1-key",
    )
    confirm = f"confirm {code} {desktop_pairing_verification(code, 'helper1-key')}"
    monkeypatch.setattr(CredentialsManager, "save_credentials", Mock(side_effect=OSError))

    response = handle_desktop_command(confirm, scope=scope)

    assert "pairing code was consumed" in response
    assert "start setup or rotation again" in response
    assert "invalid or expired" in handle_desktop_command(confirm, scope=scope)


def test_chat_confirmation_saves_only_the_initiating_requester_agent_scope(
    tmp_path: Path,
) -> None:
    """A normal agent stores each requester's Desktop separately from every other scope."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate local apps",
                    "tools": ["desktop"],
                },
                "other": {
                    "display_name": "Other",
                    "role": "Operate other local apps",
                    "private": {"per": "user_agent"},
                    "tools": ["desktop"],
                },
            },
        },
        runtime_paths,
    )
    controller_identity = lambda _entity_name: SimpleNamespace(  # noqa: E731
        user_id="@computer:example.org",
        device_id="CLOUD",
        ed25519="cloud-fingerprint",
    )
    alice_scope = DesktopCommandScope(
        config=config,
        runtime_paths=runtime_paths,
        agent_name="computer",
        requester_id="@alice:example.org",
        controller_identity=controller_identity,
    )
    bob_scope = DesktopCommandScope(
        config=config,
        runtime_paths=runtime_paths,
        agent_name="computer",
        requester_id="@bob:example.org",
        controller_identity=controller_identity,
    )
    alice_other_agent_scope = DesktopCommandScope(
        config=config,
        runtime_paths=runtime_paths,
        agent_name="other",
        requester_id="@alice:example.org",
        controller_identity=controller_identity,
    )

    setup_response = handle_desktop_command("setup", scope=alice_scope)
    assert "mindroom desktop setup --user-id @alice:example.org --homeserver http://localhost:8008" in setup_response
    token_match = re.search(r"--code ([A-Za-z0-9_-]+)", setup_response)
    assert token_match is not None
    token = token_match.group(1)
    claim_desktop_pairing(
        runtime_paths,
        token=token,
        agent_name="computer",
        device_user_id="@alice:example.org",
        device_id="ALICE",
        device_ed25519="alice-fingerprint",
    )
    verification = desktop_pairing_verification(token, "alice-fingerprint")

    assert "does not belong" in handle_desktop_command(f"confirm {token} {verification}", scope=bob_scope)
    assert "verification does not match" in handle_desktop_command(f"confirm {token} vérification", scope=alice_scope)
    confirmation = handle_desktop_command(f"confirm {token} {verification}", scope=alice_scope)
    assert "Desktop paired" in confirmation
    assert "mindroom desktop run \\" in confirmation
    assert "--controller-user-id @computer:example.org" in confirmation
    assert "--controller-device-id CLOUD" in confirmation
    assert "--controller-ed25519 cloud-fingerprint" in confirmation
    assert "--allow-requester @alice:example.org" in confirmation
    assert "--allow-agent computer" in confirmation
    assert "--allow-control" in confirmation
    assert "add the same option" in confirmation
    for instruction in (
        "For a first terminal run with no saved access, use this command",
        "--allow-app APPLICATION_ID",
        "older MindRoom.app, return there and click **I've Confirmed in Chat**",
        "Do not run the old app's bridge and `mindroom desktop run` at the same time",
    ):
        assert instruction in confirmation
    assert "Desktop is configured" in handle_desktop_command("", scope=alice_scope)
    assert "Desktop is configured" in handle_desktop_command("status", scope=alice_scope)
    assert "setup is required" in handle_desktop_command("status", scope=bob_scope)
    assert "setup is required" in handle_desktop_command("status", scope=alice_other_agent_scope)

    def pair_scope(scope: DesktopCommandScope, *, device_id: str, fingerprint: str) -> None:
        setup = handle_desktop_command("setup", scope=scope)
        scope_token_match = re.search(r"--code ([A-Za-z0-9_-]+)", setup)
        assert scope_token_match is not None
        scope_token = scope_token_match.group(1)
        claim_desktop_pairing(
            runtime_paths,
            token=scope_token,
            agent_name=scope.agent_name,
            device_user_id=scope.requester_id,
            device_id=device_id,
            device_ed25519=fingerprint,
        )
        scope_verification = desktop_pairing_verification(scope_token, fingerprint)
        assert "Desktop paired" in handle_desktop_command(
            f"confirm {scope_token} {scope_verification}",
            scope=scope,
        )

    pair_scope(bob_scope, device_id="BOB", fingerprint="bob-fingerprint")
    pair_scope(alice_other_agent_scope, device_id="ALICEOTHER", fingerprint="alice-other-fingerprint")

    assert "mindroom desktop setup" in handle_desktop_command("rotate", scope=alice_scope)
    assert "Usage:" in handle_desktop_command("unknown", scope=alice_scope)
    assert "disconnect --computer pair:" in handle_desktop_command("disconnect", scope=alice_scope)
    assert "Desktop is configured" in handle_desktop_command("status", scope=alice_scope)

    assert "Desktop disconnected" in handle_desktop_command("disconnect confirm", scope=alice_scope)
    assert "setup is required" in handle_desktop_command("status", scope=alice_scope)
    assert "Desktop is configured" in handle_desktop_command("status", scope=bob_scope)
    assert "Desktop is configured" in handle_desktop_command("status", scope=alice_other_agent_scope)


def test_desktop_command_contains_pairing_database_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient SQLite failure becomes a retryable chat response."""
    monkeypatch.setattr(
        "mindroom.commands.desktop_commands.load_desktop_credentials",
        Mock(side_effect=sqlite3.OperationalError("database is locked")),
    )
    paths = test_runtime_paths(tmp_path)
    scope = DesktopCommandScope(_desktop_config(paths), paths, "computer", "@alice:example.org", Mock())

    response = handle_desktop_command("status", scope=scope)

    assert "temporarily unavailable" in response


def test_claim_enforces_requester_account_for_olm_while_preserving_legacy_bridge_account(tmp_path: Path) -> None:
    """Olm pairings strictly require the requester's Matrix account; legacy manual setup still supports dedicated bridge accounts."""
    runtime_paths = test_runtime_paths(tmp_path)

    # Legacy manual /desktop setup (initiator_device_id is None): dedicated bridge Matrix account succeeds.
    legacy = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
        now=100,
    )
    legacy_claimed = claim_desktop_pairing(
        runtime_paths,
        token=legacy.token,
        agent_name="computer",
        device_user_id="@desktop-bridge:example.org",
        device_id="BRIDGE",
        device_ed25519="bridge-fingerprint",
        now=101,
    )
    assert legacy_claimed.device_user_id == "@desktop-bridge:example.org"
    with confirm_desktop_pairing(
        runtime_paths,
        token=legacy.token,
        requester_id="@alice:example.org",
        agent_name="computer",
        verification=desktop_pairing_verification(legacy.token, "bridge-fingerprint"),
        now=102,
    ) as legacy_confirmed:
        pass
    assert legacy_confirmed.device_user_id == "@desktop-bridge:example.org"

    # Olm-initiated pairing (initiator_device_id is set): another Matrix account is rejected.
    olm = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
        initiator_device_id="CHAT1",
        initiator_ed25519="chat1-key",
        now=100,
    )
    with pytest.raises(DesktopPairingError, match="does not belong to this Matrix account"):
        claim_desktop_pairing(
            runtime_paths,
            token=olm.token,
            agent_name="computer",
            device_user_id="@mallory:example.org",
            device_id="MALLORY",
            device_ed25519="mallory-fingerprint",
            now=101,
        )

    claimed = claim_desktop_pairing(
        runtime_paths,
        token=olm.token,
        agent_name="computer",
        device_user_id="@alice:example.org",
        device_id="HELPER",
        device_ed25519="helper-fingerprint",
        now=102,
    )
    assert claimed.device_user_id == "@alice:example.org"
    # Legacy /desktop confirm (without initiator_device_id) cannot confirm an Olm-initiated pairing.
    with (
        pytest.raises(DesktopPairingError, match="initiating device"),
        confirm_desktop_pairing(
            runtime_paths,
            token=olm.token,
            requester_id="@alice:example.org",
            agent_name="computer",
            verification=desktop_pairing_verification(olm.token, "helper-fingerprint"),
            now=103,
        ),
    ):
        pass


def test_pairing_db_migrates_legacy_schema_without_initiator_columns(tmp_path: Path) -> None:
    """Opening an existing 7-column pairing database adds initiator columns without losing rows."""
    runtime_paths = test_runtime_paths(tmp_path)
    db_path = runtime_paths.storage_root / "tracking" / "desktop_pairing.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE desktop_pairings (
                token_hash TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                device_user_id TEXT,
                device_id TEXT,
                device_ed25519 TEXT
            )
            """,
        )

    pairing = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
        initiator_device_id="CHAT1",
        initiator_ed25519="chat1-key",
        now=100,
    )
    claimed = claim_desktop_pairing(
        runtime_paths,
        token=pairing.token,
        agent_name="computer",
        device_user_id="@alice:example.org",
        device_id="HELPER",
        device_ed25519="helper-key",
        now=101,
    )
    assert (claimed.initiator_device_id, claimed.initiator_ed25519) == ("CHAT1", "chat1-key")


def _olm_device(ed25519: str, curve25519: str = "curve-key", *, deleted: bool = False) -> SimpleNamespace:
    return SimpleNamespace(ed25519=ed25519, curve25519=curve25519, deleted=deleted, blacklisted=False)


def _olm_event(
    *,
    sender: str,
    device_id: str,
    ed25519: str,
    event_type: str,
    content: dict[str, object],
    curve25519: str = "curve-key",
) -> AuthenticatedToDeviceEvent:
    return AuthenticatedToDeviceEvent(
        source={"content": content},
        sender=sender,
        type=event_type,
        authenticated_sender=AuthenticatedDevice(sender, device_id, curve25519, ed25519),
    )


def _desktop_config(runtime_paths: object) -> Config:
    return validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {"display_name": "Computer", "role": "Operate apps", "tools": ["desktop"]},
                "notes": {"display_name": "Notes", "role": "Take notes", "tools": []},
            },
        },
        runtime_paths,  # type: ignore[arg-type]
    )


def _record_created_desktop_owner(config: Config, paths: RuntimePaths, agent: str, owner: str) -> None:
    config.record_generated_agents(
        {agent: GeneratedAgentInfo(created=True, allowed_tools=("desktop",), owners=(owner,))},
        added_agents_section=False,
    )
    entry = CreatedAgentEntry(agent_name=agent, creator="creator", owner=owner, edits=GeneratedAgentEdits())
    _write_personal_agent_roster(paths, PersonalAgentRoster(created=[entry]))


def _olm_receiver(
    runtime_paths: object,
    monkeypatch: pytest.MonkeyPatch,
    *,
    devices: dict[str, dict[str, SimpleNamespace]],
    agent_name: str = "computer",
    config: Config | None = None,
    rooms: dict[str, object] | None = None,
    membership_index: AgentReplyMembershipIndex | None = None,
) -> tuple[_DesktopPairingReceiver, list[tuple[PinnedMatrixDevice, str, dict[str, object]]]]:
    sent: list[tuple[PinnedMatrixDevice, str, dict[str, object]]] = []

    async def capture_send(
        _client: object,
        target: PinnedMatrixDevice,
        *,
        event_type: str,
        content: dict[str, object],
    ) -> None:
        sent.append((target, event_type, content))

    monkeypatch.setattr("mindroom.desktop.pairing_receiver.send_encrypted_to_device", capture_send)
    client = SimpleNamespace(olm=SimpleNamespace(device_store=devices), rooms=rooms or {})
    receiver = _DesktopPairingReceiver(
        client=client,  # type: ignore[arg-type]
        agent_name=agent_name,
        runtime_paths=runtime_paths,  # type: ignore[arg-type]
        config=config if config is not None else _desktop_config(runtime_paths),
        membership_index=membership_index,
    )
    return receiver, sent


async def _start_and_claim_olm_pairing(
    receiver: _DesktopPairingReceiver,
    sent: list[tuple[PinnedMatrixDevice, str, dict[str, object]]],
    *,
    helper_id: str = "HELPER1",
    helper_key: str = "helper1-key",
) -> tuple[DesktopSetupOffer, str]:
    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT1",
            ed25519="chat1-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="setup-nonce-01234567", agent_name="computer").to_content(),
        ),
    )
    target, event_type, content = sent.pop()
    assert target == PinnedMatrixDevice("@alice:example.org", "CHAT1", "chat1-key")
    assert event_type == DESKTOP_SETUP_OFFER_EVENT_TYPE
    offer = DesktopSetupOffer.from_content(content)
    assert offer.eligible is True
    assert offer.multi_computer is True
    assert offer.code is not None

    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id=helper_id,
            ed25519=helper_key,
            event_type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
            content=DesktopPairingClaim(offer.code).to_content(),
        ),
    )
    target, event_type, content = sent.pop()
    assert target == PinnedMatrixDevice("@alice:example.org", helper_id, helper_key)
    assert event_type == DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE
    return offer, DesktopPairingAccepted.from_content(content).verification


@pytest.mark.asyncio
async def test_olm_pairing_happy_path_setup_claim_confirm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Olm setup_request -> pairing_claim -> pairing_confirm completes and saves scoped credentials."""
    runtime_paths = replace(
        test_runtime_paths(tmp_path),
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MATRIX_PUBLIC_HOMESERVER": "https://matrix.example.org",
            "MINDROOM_DESKTOP_CLOUDFLARE_ACCESS": "true",
        },
    )
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key"), "HELPER1": _olm_device("helper1-key")}}
    config = _desktop_config(runtime_paths)
    receiver, sent = _olm_receiver(runtime_paths, monkeypatch, devices=devices, config=config)

    offer, verification = await _start_and_claim_olm_pairing(receiver, sent)
    assert offer.homeserver == "https://matrix.example.org"
    assert offer.user_id == "@alice:example.org"
    assert offer.cloudflare_access is True
    assert offer.code is not None

    confirm_event = _olm_event(
        sender="@alice:example.org",
        device_id="CHAT1",
        ed25519="chat1-key",
        event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
        content=DesktopPairingConfirm(
            nonce="confirm-nonce-012345",
            token=offer.code,
            verification=verification,
            device_id="HELPER1",
            device_ed25519="helper1-key",
            metadata=DesktopPairingMetadata(label="Office", hostname="fallback.local", platform="darwin"),
        ).to_content(),
    )
    await receiver.on_event(confirm_event)
    target, event_type, content = sent.pop()
    assert target == PinnedMatrixDevice("@alice:example.org", "CHAT1", "chat1-key")
    assert event_type == DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE
    assert DesktopPairingConfirmed.from_content(content) == DesktopPairingConfirmed(
        nonce="confirm-nonce-012345",
        agent_name="computer",
        ok=True,
    )
    saved = load_desktop_credentials(
        get_runtime_credentials_manager(runtime_paths),
        requester_id="@alice:example.org",
        agent_name="computer",
    )
    assert saved is not None
    assert saved["v"] == 2
    assert saved["legacy_untargeted_ok"] is True
    (row,) = desktop_configuration_state(saved).devices
    assert row.pin == PinnedMatrixDevice("@alice:example.org", "HELPER1", "helper1-key")
    assert (row.summary.label, row.summary.hostname, row.summary.platform) == ("Office", "fallback.local", "darwin")

    # Replaying confirmation fails because the token was consumed.
    await receiver.on_event(confirm_event)
    assert DesktopPairingConfirmed.from_content(sent.pop()[2]).ok is False

    # Ineligible agent under explicit_only replies with eligible=False and no code.
    explicit_config = config.model_copy(
        update={"defaults": config.defaults.model_copy(update={"desktop_pairing": "explicit_only"})},
    )
    ineligible_receiver, sent2 = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="notes",
        config=explicit_config,
    )
    await ineligible_receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT1",
            ed25519="chat1-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="inelig-nonce-0123456", agent_name="notes").to_content(),
        ),
    )
    denied = DesktopSetupOffer.from_content(sent2.pop()[2])
    assert denied.eligible is False
    assert denied.code is None
    assert denied.error is not None


@pytest.mark.asyncio
async def test_olm_confirmation_reports_consumed_code_when_roster_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat must start setup again when confirmation consumes the token but cannot publish the roster."""
    paths = test_runtime_paths(tmp_path)
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key"), "HELPER1": _olm_device("helper1-key")}}
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices)
    offer, verification = await _start_and_claim_olm_pairing(receiver, sent)
    assert offer.code is not None
    confirm = DesktopPairingConfirm("confirm-nonce-012345", offer.code, verification, "HELPER1", "helper1-key")
    event = _olm_event(
        sender="@alice:example.org",
        device_id="CHAT1",
        ed25519="chat1-key",
        event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
        content=confirm.to_content(),
    )
    monkeypatch.setattr(CredentialsManager, "save_credentials", Mock(side_effect=CredentialsUnreadableError))

    await receiver.on_event(event)

    _, event_type, content = sent.pop()
    assert event_type == DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE
    reply = DesktopPairingConfirmed.from_content(content)
    assert reply.nonce == confirm.nonce
    assert not reply.ok
    assert reply.error is not None
    assert "pairing code was consumed" in reply.error
    assert "start setup again" in reply.error
    await receiver.on_event(event)
    assert "invalid or expired" in (DesktopPairingConfirmed.from_content(sent.pop()[2]).error or "")


@pytest.mark.asyncio
async def test_olm_pairing_confirm_rejects_different_chat_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second Chat device of the same user cannot confirm an Olm pairing initiated elsewhere."""
    runtime_paths = test_runtime_paths(tmp_path)
    devices = {
        "@alice:example.org": {
            "CHAT1": _olm_device("chat1-key"),
            "CHAT2": _olm_device("chat2-key"),
            "HELPER1": _olm_device("helper1-key"),
            "DELETED": _olm_device("deleted-key", deleted=True),
        },
    }
    receiver, sent = _olm_receiver(runtime_paths, monkeypatch, devices=devices)
    offer, verification = await _start_and_claim_olm_pairing(receiver, sent)
    assert offer.code is not None

    # Untrusted/deleted device is silently ignored.
    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="DELETED",
            ed25519="deleted-key",
            event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
            content=DesktopPairingConfirm(
                nonce="confirm-deleted-0123",
                token=offer.code,
                verification=verification,
                device_id="HELPER1",
                device_ed25519="helper1-key",
            ).to_content(),
        ),
    )
    assert sent == []

    # Second trusted device gets ok=False and credentials are not saved.
    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT2",
            ed25519="chat2-key",
            event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
            content=DesktopPairingConfirm(
                nonce="confirm-chat2-012345",
                token=offer.code,
                verification=verification,
                device_id="HELPER1",
                device_ed25519="helper1-key",
            ).to_content(),
        ),
    )
    target, event_type, content = sent.pop()
    assert target == PinnedMatrixDevice("@alice:example.org", "CHAT2", "chat2-key")
    assert event_type == DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE
    reply = DesktopPairingConfirmed.from_content(content)
    assert reply.ok is False
    assert reply.error is not None
    assert (
        load_desktop_credentials(
            get_runtime_credentials_manager(runtime_paths),
            requester_id="@alice:example.org",
            agent_name="computer",
        )
        is None
    )


@pytest.mark.asyncio
async def test_olm_pairing_confirm_rejects_mismatched_device_key_or_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmation rejects mismatched device_id, device_ed25519, or verification without saving."""
    runtime_paths = test_runtime_paths(tmp_path)
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key"), "HELPER1": _olm_device("helper1-key")}}
    receiver, sent = _olm_receiver(runtime_paths, monkeypatch, devices=devices)
    offer, verification = await _start_and_claim_olm_pairing(receiver, sent)
    assert offer.code is not None

    for bad_confirm in (
        DesktopPairingConfirm("nonce-bad-dev-012345", offer.code, verification, "OTHER_DEV", "helper1-key"),
        DesktopPairingConfirm("nonce-bad-key-012345", offer.code, verification, "HELPER1", "wrong-key"),
        DesktopPairingConfirm("nonce-bad-ver-012345", offer.code, "BADVERIFY", "HELPER1", "helper1-key"),
    ):
        await receiver.on_event(
            _olm_event(
                sender="@alice:example.org",
                device_id="CHAT1",
                ed25519="chat1-key",
                event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
                content=bad_confirm.to_content(),
            ),
        )
        _, event_type, content = sent.pop()
        assert event_type == DESKTOP_PAIRING_CONFIRMED_EVENT_TYPE
        reply = DesktopPairingConfirmed.from_content(content)
        assert reply.ok is False
        assert reply.error is not None

    assert (
        load_desktop_credentials(
            get_runtime_credentials_manager(runtime_paths),
            requester_id="@alice:example.org",
            agent_name="computer",
        )
        is None
    )


@pytest.mark.asyncio
async def test_olm_legacy_disconnect_survives_repairing_an_empty_roster(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deployed Chat can disconnect, pair again, and disconnect again using its v1 RPC."""
    paths = test_runtime_paths(tmp_path)
    user = "@alice:example.org"
    devices = {user: {"CHAT1": _olm_device("chat1-key"), "HELPER1": _olm_device("helper1-key")}}
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices)
    manager = get_runtime_credentials_manager(paths)

    for attempt in range(2):
        offer, verification = await _start_and_claim_olm_pairing(receiver, sent)
        assert offer.code is not None
        confirm = DesktopPairingConfirm(
            f"confirm-round-{attempt:05}",
            offer.code,
            verification,
            "HELPER1",
            "helper1-key",
        )
        await receiver.on_event(
            _olm_event(
                sender=user,
                device_id="CHAT1",
                ed25519="chat1-key",
                event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
                content=confirm.to_content(),
            ),
        )
        assert DesktopPairingConfirmed.from_content(sent.pop()[2]).ok
        disconnect = DesktopDisconnectRequest(f"disconnect-round-{attempt:05}", "computer")
        await receiver.on_event(
            _olm_event(
                sender=user,
                device_id="CHAT1",
                ed25519="chat1-key",
                event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
                content=disconnect.to_content(),
            ),
        )
        assert DesktopDisconnectConfirmed.from_content(sent.pop()[2]).ok
        assert load_desktop_credentials(manager, requester_id=user, agent_name="computer") == _TOMBSTONE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [
        pytest.param((False, False), ("HELPER2",), id="legacy-repair"),
        pytest.param((False, True), ("HELPER1", "HELPER2"), id="opt-into-multi-computer"),
        pytest.param((False, True, False), ("HELPER1", "HELPER2", "HELPER3"), id="legacy-on-multi-computer"),
        pytest.param((True, False), ("HELPER1", "HELPER2"), id="legacy-on-single-nonlegacy-row"),
    ],
)
async def test_olm_pairing_confirm_preserves_legacy_or_adds_computers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capabilities: tuple[bool, ...],
    expected: tuple[str, ...],
) -> None:
    """A legacy helper replacement preserves its slot; multi-computer pairing never clobbers a row."""
    paths = test_runtime_paths(tmp_path)
    user = "@alice:example.org"
    devices = {user: {"CHAT1": _olm_device("chat1-key")}}
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices)
    manager = get_runtime_credentials_manager(paths)
    rosters = []
    for index, multi_computer in enumerate(capabilities, start=1):
        helper_id, helper_key = f"HELPER{index}", f"helper{index}-key"
        devices[user][helper_id] = _olm_device(helper_key)
        offer, verification = await _start_and_claim_olm_pairing(
            receiver,
            sent,
            helper_id=helper_id,
            helper_key=helper_key,
        )
        assert offer.code is not None
        confirm = DesktopPairingConfirm(
            f"confirm-round-{index:05}",
            offer.code,
            verification,
            helper_id,
            helper_key,
            metadata=DesktopPairingMetadata(label="Office", hostname="old.local", platform="darwin")
            if index == 1
            else DesktopPairingMetadata(),
            multi_computer=multi_computer,
        )
        await receiver.on_event(
            _olm_event(
                sender=user,
                device_id="CHAT1",
                ed25519="chat1-key",
                event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
                content=confirm.to_content(),
            ),
        )
        assert DesktopPairingConfirmed.from_content(sent.pop()[2]).ok
        saved = load_desktop_credentials(manager, requester_id=user, agent_name="computer")
        rosters.append(desktop_configuration_state(saved))

    state = rosters[-1]
    assert rosters[0].legacy_untargeted_ok is not capabilities[0]
    assert tuple(row.pin.device_id for row in state.devices) == expected
    assert state.legacy_untargeted_ok is (len(expected) == 1)
    if len(expected) == 1:
        old, new = rosters[0].devices[0].summary, state.devices[0].summary
        assert new.pairing_ref != old.pairing_ref
        assert (new.paired_at_ms, new.label) == (old.paired_at_ms, "Office")
        assert new.hostname is None
        assert new.platform is None
        await receiver.on_event(
            _olm_event(
                sender=user,
                device_id="CHAT1",
                ed25519="chat1-key",
                event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
                content=DesktopDisconnectRequest("disconnect-after-repair", "computer").to_content(),
            ),
        )
        assert DesktopDisconnectConfirmed.from_content(sent.pop()[2]).ok
        assert load_desktop_credentials(manager, requester_id=user, agent_name="computer") == _TOMBSTONE
    else:
        assert state.devices[:-1] == rosters[-2].devices


@pytest.mark.asyncio
@pytest.mark.parametrize("generated", [False, True], ids=["static", "former-owner"])
async def test_olm_disconnect_writes_tombstone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated: bool,
) -> None:
    """An authenticated sender can delete only their credentials, even after losing ownership."""
    runtime_paths = test_runtime_paths(tmp_path)
    creds_manager = get_runtime_credentials_manager(runtime_paths)
    seed_desktop_document(
        creds_manager,
        {"device_user_id": "@alice:example.org", "device_id": "ALICE", "device_ed25519": "alice-key"},
        requester_id="@alice:example.org",
        agent_name="computer",
    )
    seed_desktop_document(
        creds_manager,
        {"device_user_id": "@bob:example.org", "device_id": "BOB", "device_ed25519": "bob-key"},
        requester_id="@bob:example.org",
        agent_name="computer",
    )
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key")}}
    config = _desktop_config(runtime_paths)
    if generated:
        _record_created_desktop_owner(config, runtime_paths, "computer", "@bob:example.org")
    receiver, sent = _olm_receiver(runtime_paths, monkeypatch, devices=devices, config=config)

    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT1",
            ed25519="chat1-key",
            event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
            content=DesktopDisconnectRequest(nonce="disc-wrong-agent-123", agent_name="other").to_content(),
        ),
    )
    assert DesktopDisconnectConfirmed.from_content(sent.pop()[2]).ok is False
    assert load_desktop_credentials(creds_manager, requester_id="@alice:example.org", agent_name="computer") is not None

    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT1",
            ed25519="chat1-key",
            event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
            content=DesktopDisconnectRequest(nonce="disc-nonce-012345678", agent_name="computer").to_content(),
        ),
    )
    target, event_type, content = sent.pop()
    assert target == PinnedMatrixDevice("@alice:example.org", "CHAT1", "chat1-key")
    assert event_type == DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE
    assert DesktopDisconnectConfirmed.from_content(content) == DesktopDisconnectConfirmed(
        nonce="disc-nonce-012345678",
        agent_name="computer",
        ok=True,
    )
    assert (
        load_desktop_credentials(creds_manager, requester_id="@alice:example.org", agent_name="computer") == _TOMBSTONE
    )
    assert load_desktop_credentials(creds_manager, requester_id="@bob:example.org", agent_name="computer") is not None


@pytest.mark.asyncio
async def test_slash_desktop_setup_named_agent_in_multi_agent_room_and_rejects_other_human(
    tmp_path: Path,
) -> None:
    """`/desktop setup <agent>` works in a multi-agent room with one human and refuses any second human."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "matrix_sync": {"mode": "classic"},
            "defaults": {"tools": []},
            "agents": {
                "dev": {"display_name": "Dev", "role": "Develop", "tools": ["desktop"]},
                "notes": {"display_name": "Notes", "role": "Notes", "tools": []},
            },
        },
        runtime_paths,
    )
    persist_entity_accounts(
        config,
        runtime_paths,
        usernames={"router": "mindroom_router", "dev": "mindroom_dev", "notes": "mindroom_notes"},
    )
    members = ["@mindroom_router:localhost", "@mindroom_dev:localhost", "@mindroom_notes:localhost", "@alice:localhost"]
    room = nio.MatrixRoom(room_id="!multi:localhost", own_user_id="@mindroom_dev:localhost")
    for user_id in members:
        room.add_member(user_id, None, None)
    client = AsyncMock()
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(user_id, None, None) for user_id in members],
        room_id=room.room_id,
    )
    assert await ensure_room_membership_synced(client, room, sender_id="@alice:localhost")

    # Unnamed /desktop is ambiguous in a multi-agent room; under self_service both named concrete agents work.
    assert desktop_room_agent(config, runtime_paths, room, "@alice:localhost", args_text="setup") is None
    assert desktop_room_agent(config, runtime_paths, room, "@alice:localhost", args_text="setup notes") == "notes"

    explicit_config = config.model_copy(
        update={"defaults": config.defaults.model_copy(update={"desktop_pairing": "explicit_only"})},
    )
    disabled_config = config.model_copy(
        update={"defaults": config.defaults.model_copy(update={"desktop_pairing": "disabled"})},
    )
    assert desktop_room_agent(explicit_config, runtime_paths, room, "@alice:localhost", args_text="setup notes") is None
    assert desktop_room_agent(explicit_config, runtime_paths, room, "@alice:localhost", args_text="setup dev") == "dev"
    assert desktop_room_agent(disabled_config, runtime_paths, room, "@alice:localhost", args_text="setup dev") is None
    for args_text in (
        "setup dev",
        "status dev",
        "rotate dev",
        "disconnect dev",
        "disconnect dev confirm",
        "confirm dev tok ver",
    ):
        assert desktop_room_agent(config, runtime_paths, room, "@alice:localhost", args_text=args_text) == "dev"

    controller = SimpleNamespace(user_id="@mindroom_dev:localhost", device_id="CLOUD", ed25519="cloud-key")
    send_response = AsyncMock(return_value="$reply")
    context = make_test_command_handler_context(
        client=client,
        config=config,
        runtime_paths=runtime_paths,
        logger=Mock(),
        stable_target=MessageTarget.resolve(room.room_id, None, "$event"),
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=send_response,
        responder_candidates_for_room=AsyncMock(return_value=[MatrixID.parse("@mindroom_dev:localhost")]),
        controller_identity=lambda _name: controller,
    )

    async def run_cmd(args_text: str) -> str:
        send_response.reset_mock()
        await handle_command(
            context=context,
            room=room,
            event=SimpleNamespace(
                sender="@alice:localhost",
                event_id="$event",
                body=f"!desktop {args_text}",
                source={"content": {"body": f"!desktop {args_text}"}},
            ),
            command=Command(type=CommandType.DESKTOP, args={"args_text": args_text}, raw_text=f"!desktop {args_text}"),
            requester_user_id="@alice:localhost",
        )
        return send_response.await_args.args[0]

    setup_reply = await run_cmd("setup dev")
    assert "Desktop pairing started" in setup_reply
    assert "MindRoom Chat for macOS, choose **Give Mac Access**" in setup_reply
    assert "mindroom desktop setup" in setup_reply
    assert "/desktop confirm dev <code> <verification>" in setup_reply
    token_match = re.search(r"--code ([A-Za-z0-9_-]+)", setup_reply)
    assert token_match is not None
    token = token_match.group(1)
    claim_desktop_pairing(
        runtime_paths,
        token=token,
        agent_name="dev",
        device_user_id="@alice:localhost",
        device_id="ALICE",
        device_ed25519="alice-key",
    )
    verification = desktop_pairing_verification(token, "alice-key")
    confirm_reply = await run_cmd(f"confirm dev {token} {verification}")
    assert "Desktop paired" in confirm_reply
    assert "Desktop is configured" in await run_cmd("status dev")

    _record_created_desktop_owner(config, runtime_paths, "dev", "@bob:localhost")
    for args in ("setup dev", "rotate dev", "status dev", "confirm dev token code"):
        assert "Only this agent's owners" in await run_cmd(args)

    # Adding a second human immediately causes /desktop setup dev to be refused.
    members_with_bob = [*members, "@bob:localhost"]
    room_with_bob = nio.MatrixRoom(room_id="!shared:localhost", own_user_id="@mindroom_dev:localhost")
    for user_id in members_with_bob:
        room_with_bob.add_member(user_id, None, None)
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(user_id, None, None) for user_id in members_with_bob],
        room_id=room_with_bob.room_id,
    )
    assert await ensure_room_membership_synced(client, room_with_bob, sender_id="@alice:localhost")
    assert desktop_room_agent(config, runtime_paths, room_with_bob, "@alice:localhost", args_text="setup dev") is None


@pytest.mark.asyncio
async def test_self_service_registers_pairing_receiver_without_static_desktop_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """self_service registers pairing on concrete agents without desktop tool and honors live config reloads."""
    runtime_paths = test_runtime_paths(tmp_path)
    sent: list[tuple[PinnedMatrixDevice, str, dict[str, object]]] = []

    async def capture_send(
        _client: object,
        target: PinnedMatrixDevice,
        *,
        event_type: str,
        content: dict[str, object],
    ) -> None:
        sent.append((target, event_type, content))

    monkeypatch.setattr("mindroom.desktop.pairing_receiver.send_encrypted_to_device", capture_send)
    base_config = _desktop_config(runtime_paths)
    current_config = base_config.model_copy(
        update={"defaults": base_config.defaults.model_copy(update={"desktop_pairing": "disabled"})},
    )
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key")}}
    client = SimpleNamespace(add_to_device_callback=Mock(), olm=SimpleNamespace(device_store=devices))

    register_desktop_pairing_receiver(
        current_config,
        client=client,  # type: ignore[arg-type]
        agent_name="notes",
        runtime_paths=runtime_paths,
        callback_wrapper=lambda callback: callback,
        config_getter=lambda: current_config,
    )
    callback, event_type = client.add_to_device_callback.call_args.args
    assert event_type is AuthenticatedToDeviceEvent

    request_event = _olm_event(
        sender="@alice:example.org",
        device_id="CHAT1",
        ed25519="chat1-key",
        event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
        content=DesktopSetupRequest(nonce="reload-nonce-0123456", agent_name="notes").to_content(),
    )
    await callback(request_event)
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert offer.eligible is False
    assert offer.error == "Desktop pairing is disabled by configuration."

    current_config = base_config
    await callback(request_event)
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert offer.eligible is True
    assert offer.code is not None


@pytest.mark.asyncio
async def test_setup_request_reports_ineligible_when_policy_disabled_or_explicit_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """setup_request.v1 returns eligible=False with clear errors for disabled or explicit_only without desktop."""
    runtime_paths = test_runtime_paths(tmp_path)
    base_config = _desktop_config(runtime_paths)
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key"), "HELPER1": _olm_device("helper1-key")}}

    def with_policy(policy: str) -> Config:
        return base_config.model_copy(
            update={"defaults": base_config.defaults.model_copy(update={"desktop_pairing": policy})},
        )

    def setup_event(agent_name: str, nonce: str) -> AuthenticatedToDeviceEvent:
        return _olm_event(
            sender="@alice:example.org",
            device_id="CHAT1",
            ed25519="chat1-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce=nonce, agent_name=agent_name).to_content(),
        )

    disabled_receiver, sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="computer",
        config=with_policy("disabled"),
    )
    await disabled_receiver.on_event(setup_event("computer", "disabled-nonce-01234"))
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert (offer.eligible, offer.error) == (False, "Desktop pairing is disabled by configuration.")

    pending = create_desktop_pairing(runtime_paths, requester_id="@alice:example.org", agent_name="computer")
    await disabled_receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="HELPER1",
            ed25519="helper1-key",
            event_type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
            content=DesktopPairingClaim(pending.token).to_content(),
        ),
    )
    assert sent == []

    explicit_config = with_policy("explicit_only")
    notes_receiver, sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="notes",
        config=explicit_config,
    )
    await notes_receiver.on_event(setup_event("notes", "explicit-notes-01234"))
    notes_offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert (notes_offer.eligible, notes_offer.error) == (False, "Agent 'notes' does not declare the Desktop tool.")

    computer_receiver, sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="computer",
        config=explicit_config,
    )
    await computer_receiver.on_event(setup_event("computer", "explicit-comp-012345"))
    comp_offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert comp_offer.eligible is True
    assert comp_offer.code is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_agent", [False, True], ids=["unnamed", "named_with_label"])
async def test_confirm_accepts_dash_prefixed_codes_in_named_and_unnamed_forms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_agent: bool,
) -> None:
    """A generated-format pairing code starting with `--` is positional, not an option."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = _desktop_config(runtime_paths)
    persist_entity_accounts(config, runtime_paths, usernames={"computer": "mindroom_computer"})
    room = nio.MatrixRoom(room_id="!dm:localhost", own_user_id="@mindroom_computer:localhost")
    for user_id in ("@alice:localhost", "@mindroom_computer:localhost"):
        room.add_member(user_id, None, None)
    client = SimpleNamespace(
        user_id="@mindroom_computer:localhost",
        joined_members=AsyncMock(
            return_value=nio.JoinedMembersResponse(
                members=[
                    nio.RoomMember("@alice:localhost", None, None),
                    nio.RoomMember("@mindroom_computer:localhost", None, None),
                ],
                room_id=room.room_id,
            ),
        ),
    )
    assert await ensure_room_membership_synced(client, room, sender_id="@alice:localhost")

    with monkeypatch.context() as patch:
        patch.setattr("mindroom.desktop.pairing.secrets.token_urlsafe", lambda _: "--" + "a" * 30)
        pairing = create_desktop_pairing(runtime_paths, requester_id="@alice:localhost", agent_name="computer")
    claim_desktop_pairing(
        runtime_paths,
        token=pairing.token,
        agent_name="computer",
        device_user_id="@alice:localhost",
        device_id="DEV1",
        device_ed25519="dev1-key",
    )
    ver = desktop_pairing_verification(pairing.token, "dev1-key")
    agent_arg = "computer " if explicit_agent else ""
    label_arg = ' --label "--Office Mac"' if explicit_agent else ""
    args_text = f"confirm {agent_arg}{pairing.token} {ver}{label_arg}"
    assert desktop_room_agent(config, runtime_paths, room, "@alice:localhost", args_text=args_text) == "computer"
    scope = DesktopCommandScope(
        config=config,
        runtime_paths=runtime_paths,
        agent_name="computer",
        requester_id="@alice:localhost",
        controller_identity=lambda _name: SimpleNamespace(
            user_id="@mindroom_computer:localhost",
            device_id="CLOUD",
            ed25519="cloud-key",
        ),
    )
    reply = handle_desktop_command(args_text, scope=scope)
    assert "Desktop paired" in reply
    saved = load_desktop_credentials(
        get_runtime_credentials_manager(runtime_paths),
        requester_id="@alice:localhost",
        agent_name="computer",
    )
    (computer,) = desktop_configuration_state(saved).devices
    assert computer.summary.label == ("--Office Mac" if explicit_agent else None)
    if explicit_agent:
        response = handle_desktop_command(
            'rename --computer "--Office Mac" --label "--Studio Mac"',
            scope=scope,
        )
        assert "Desktop renamed" in response
        assert "--Studio Mac" in handle_desktop_command("list", scope=scope)


@pytest.mark.asyncio
async def test_disconnect_succeeds_under_disabled_desktop_pairing_via_chat_and_olm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing pairings can still be disconnected via chat and Olm even when desktop_pairing == 'disabled'."""
    runtime_paths = test_runtime_paths(tmp_path)
    base_config = _desktop_config(runtime_paths)
    disabled_config = base_config.model_copy(
        update={"defaults": base_config.defaults.model_copy(update={"desktop_pairing": "disabled"})},
    )
    persist_entity_accounts(
        disabled_config,
        runtime_paths,
        usernames={"computer": "mindroom_computer", "notes": "mindroom_notes"},
    )
    creds_manager = get_runtime_credentials_manager(runtime_paths)
    saved_creds = {"device_user_id": "@alice:example.org", "device_id": "HELPER1", "device_ed25519": "helper1-key"}

    # 1. Chat /desktop disconnect in both 1-agent and multi-agent rooms succeeds under disabled policy.
    room = nio.MatrixRoom(room_id="!shared:localhost", own_user_id="@mindroom_computer:localhost")
    for user_id in ("@alice:example.org", "@mindroom_computer:localhost", "@mindroom_notes:localhost"):
        room.add_member(user_id, None, None)
    client = SimpleNamespace(
        user_id="@mindroom_computer:localhost",
        joined_members=AsyncMock(
            return_value=nio.JoinedMembersResponse(
                members=[
                    nio.RoomMember(u, None, None)
                    for u in ("@alice:example.org", "@mindroom_computer:localhost", "@mindroom_notes:localhost")
                ],
                room_id=room.room_id,
            ),
        ),
    )
    assert await ensure_room_membership_synced(client, room, sender_id="@alice:example.org")

    seed_desktop_document(creds_manager, saved_creds, requester_id="@alice:example.org", agent_name="computer")
    assert (
        desktop_room_agent(disabled_config, runtime_paths, room, "@alice:example.org", args_text="setup computer")
        is None
    )
    assert (
        desktop_room_agent(
            disabled_config,
            runtime_paths,
            room,
            "@alice:example.org",
            args_text="disconnect computer confirm",
        )
        == "computer"
    )
    chat_reply = handle_desktop_command(
        "disconnect computer confirm",
        scope=DesktopCommandScope(
            config=disabled_config,
            runtime_paths=runtime_paths,
            agent_name="computer",
            requester_id="@alice:example.org",
            controller_identity=lambda _name: SimpleNamespace(
                user_id="@mindroom_computer:localhost",
                device_id="CLOUD",
                ed25519="cloud-key",
            ),
        ),
    )
    assert "Desktop disconnected" in chat_reply
    assert (
        load_desktop_credentials(creds_manager, requester_id="@alice:example.org", agent_name="computer") == _TOMBSTONE
    )

    # Room ownership check still rejects rooms with another human even for disconnect.
    room_with_bob = nio.MatrixRoom(room_id="!twohumans:localhost", own_user_id="@mindroom_computer:localhost")
    for user_id in ("@alice:example.org", "@bob:example.org", "@mindroom_computer:localhost"):
        room_with_bob.add_member(user_id, None, None)
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[
            nio.RoomMember(u, None, None)
            for u in ("@alice:example.org", "@bob:example.org", "@mindroom_computer:localhost")
        ],
        room_id=room_with_bob.room_id,
    )
    assert await ensure_room_membership_synced(client, room_with_bob, sender_id="@alice:example.org")
    assert (
        desktop_room_agent(
            disabled_config,
            runtime_paths,
            room_with_bob,
            "@alice:example.org",
            args_text="disconnect confirm",
        )
        is None
    )

    # 2. Olm disconnect_request.v1 succeeds under disabled policy while setup_request.v1 stays rejected.
    seed_desktop_document(creds_manager, saved_creds, requester_id="@alice:example.org", agent_name="computer")
    devices = {"@alice:example.org": {"CHAT1": _olm_device("chat1-key")}}
    receiver, sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="computer",
        config=disabled_config,
    )
    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT1",
            ed25519="chat1-key",
            event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
            content=DesktopDisconnectRequest(nonce="disc-disabled-01234", agent_name="computer").to_content(),
        ),
    )
    _, event_type, content = sent.pop()
    assert event_type == DESKTOP_DISCONNECT_CONFIRMED_EVENT_TYPE
    assert DesktopDisconnectConfirmed.from_content(content) == DesktopDisconnectConfirmed(
        nonce="disc-disabled-01234",
        agent_name="computer",
        ok=True,
    )
    assert (
        load_desktop_credentials(creds_manager, requester_id="@alice:example.org", agent_name="computer") == _TOMBSTONE
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("generated", [False, True], ids=["static", "owned"])
async def test_olm_pairing_receiver_rejects_unauthorized_pairing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated: bool,
) -> None:
    """Reject outsiders on pairing events, even with general agent access for a generated agent."""
    runtime_paths = replace(
        test_runtime_paths(tmp_path),
        process_env={
            "MATRIX_HOMESERVER": "http://localhost:8008",
            "MINDROOM_DESKTOP_MATRIX_HOMESERVER": "https://secret.example.org",
            "MINDROOM_DESKTOP_CLOUDFLARE_ACCESS": "true",
        },
    )
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate apps",
                    "tools": ["desktop"],
                    "access": {"users": ["@mallory:example.org" if generated else "@alice:example.org"]},
                },
            },
        },
        runtime_paths,
    )
    if generated:
        entry = PersonalAgentRosterEntry(
            template="studio",
            user_id="@alice:example.org",
            username="alice",
            agent_name="computer",
            matrix_username=None,
            user_display_name="Alice",
            source_room_id="!lobby:example.org",
        )
        config.record_generated_agents(
            {"computer": GeneratedAgentInfo(created=False, allowed_tools=("desktop",), owners=tuple(entry.owners))},
            added_agents_section=False,
        )
        _write_personal_agent_roster(runtime_paths, PersonalAgentRoster(entries=[entry]))
    devices = {
        "@alice:example.org": {"CHAT_A": _olm_device("chat-a-key"), "HELP_A": _olm_device("help-a-key")},
        "@mallory:example.org": {"CHAT_M": _olm_device("chat-m-key"), "HELP_M": _olm_device("help-m-key")},
    }
    receiver, sent = _olm_receiver(runtime_paths, monkeypatch, devices=devices, agent_name="computer", config=config)

    # Pre-create a claimed pairing and saved credentials for mallory to prove none can be mutated or confirmed.
    pending = create_desktop_pairing(
        runtime_paths,
        requester_id="@mallory:example.org",
        agent_name="computer",
        initiator_device_id="CHAT_M",
        initiator_ed25519="chat-m-key",
    )
    creds_manager = get_runtime_credentials_manager(runtime_paths)
    existing_creds = {"device_user_id": "@mallory:example.org", "device_id": "OLD", "device_ed25519": "old-key"}
    seed_desktop_document(creds_manager, existing_creds, requester_id="@mallory:example.org", agent_name="computer")

    # 1. setup_request.v1 from unauthorized sender -> silently dropped, no homeserver/cloudflare_access leaked.
    await receiver.on_event(
        _olm_event(
            sender="@mallory:example.org",
            device_id="CHAT_M",
            ed25519="chat-m-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="unauth-setup-01234", agent_name="computer").to_content(),
        ),
    )
    assert sent == []

    # 2. pairing_claim.v1 from unauthorized sender against an Olm-initiated pairing -> rejected by claim_desktop_pairing.
    alice_pending = create_desktop_pairing(
        runtime_paths,
        requester_id="@alice:example.org",
        agent_name="computer",
        initiator_device_id="CHAT_A",
        initiator_ed25519="chat-a-key",
    )
    await receiver.on_event(
        _olm_event(
            sender="@mallory:example.org",
            device_id="HELP_M",
            ed25519="help-m-key",
            event_type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
            content=DesktopPairingClaim(alice_pending.token).to_content(),
        ),
    )
    assert sent == []
    # Alice's pairing remains unclaimed and can still be claimed by Alice.
    claim_desktop_pairing(
        runtime_paths,
        token=alice_pending.token,
        agent_name="computer",
        device_user_id="@alice:example.org",
        device_id="HELP_A",
        device_ed25519="help-a-key",
    )

    # Claim in DB directly so confirm would otherwise succeed if authorization weren't checked.
    claim_desktop_pairing(
        runtime_paths,
        token=pending.token,
        agent_name="computer",
        device_user_id="@mallory:example.org",
        device_id="HELP_M",
        device_ed25519="help-m-key",
    )
    ver = desktop_pairing_verification(pending.token, "help-m-key")

    # 3. pairing_confirm.v1 from unauthorized sender -> silently dropped, credentials untouched.
    await receiver.on_event(
        _olm_event(
            sender="@mallory:example.org",
            device_id="CHAT_M",
            ed25519="chat-m-key",
            event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
            content=DesktopPairingConfirm(
                nonce="unauth-confirm-012",
                token=pending.token,
                verification=ver,
                device_id="HELP_M",
                device_ed25519="help-m-key",
            ).to_content(),
        ),
    )
    assert sent == []
    assert (
        load_desktop_credentials(creds_manager, requester_id="@mallory:example.org", agent_name="computer")
        == existing_creds
    )

    if not generated:
        # Shared agents still gate disconnect on their existing sender access policy.
        await receiver.on_event(
            _olm_event(
                sender="@mallory:example.org",
                device_id="CHAT_M",
                ed25519="chat-m-key",
                event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
                content=DesktopDisconnectRequest(nonce="unauth-disc-012345", agent_name="computer").to_content(),
            ),
        )
        assert sent == []
        assert (
            load_desktop_credentials(creds_manager, requester_id="@mallory:example.org", agent_name="computer")
            == existing_creds
        )

    # Authorized sender (@alice:example.org) still succeeds end-to-end!
    await receiver.on_event(
        _olm_event(
            sender="@alice:example.org",
            device_id="CHAT_A",
            ed25519="chat-a-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="auth-setup-0123456", agent_name="computer").to_content(),
        ),
    )
    assert len(sent) == 1
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert offer.eligible is True
    assert offer.homeserver == "https://secret.example.org"


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("generated", [False, True], ids=["static", "owned"])
async def test_legacy_dedicated_bridge_account_claim_requires_ownership_only_for_generated_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated: bool,
) -> None:
    """A bridge can claim a manual code, but for generated agents the requester must still own the agent."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate apps",
                    "tools": ["desktop"],
                    "access": {"users": ["@alice:example.org"]},
                },
            },
        },
        runtime_paths,
    )

    owner, bridge = "@alice:example.org", "@bridge:example.org"
    if generated:
        _record_created_desktop_owner(config, runtime_paths, "computer", owner)
    devices = {bridge: {"BRIDGE1": _olm_device("bridge1-key")}}
    receiver, sent = _olm_receiver(runtime_paths, monkeypatch, devices=devices, agent_name="computer", config=config)
    legacy = create_desktop_pairing(runtime_paths, requester_id=owner, agent_name="computer")
    claim_event = _olm_event(
        sender=bridge,
        device_id="BRIDGE1",
        ed25519="bridge1-key",
        event_type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
        content=DesktopPairingClaim(legacy.token).to_content(),
    )
    if generated:
        _record_created_desktop_owner(config, runtime_paths, "computer", "@bob:example.org")
        await receiver.on_event(claim_event)
        assert sent == []
        with (
            pytest.raises(DesktopPairingError, match="has not claimed"),
            confirm_desktop_pairing(
                runtime_paths,
                token=legacy.token,
                requester_id=owner,
                agent_name="computer",
                verification=desktop_pairing_verification(legacy.token, "bridge1-key"),
            ),
        ):
            pass
        _record_created_desktop_owner(config, runtime_paths, "computer", owner)

    await receiver.on_event(claim_event)
    assert len(sent) == 1
    target, event_type, content = sent.pop()
    assert target == PinnedMatrixDevice(bridge, "BRIDGE1", "bridge1-key")
    assert event_type == DESKTOP_PAIRING_ACCEPTED_EVENT_TYPE
    expected_ver = desktop_pairing_verification(legacy.token, target.ed25519)
    assert DesktopPairingAccepted.from_content(content).verification == expected_ver

    # Having the pairing code does not authorize the bridge to start its own setup.
    await receiver.on_event(
        _olm_event(
            sender=bridge,
            device_id="BRIDGE1",
            ed25519="bridge1-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="bridge-setup-01234", agent_name="computer").to_content(),
        ),
    )
    assert sent == []


_OWNER = "@owner:example.org"
_REVOKED_CO_OWNER = "@former:example.org"
_NEW_CO_OWNER = "@new-owner:example.org"


@pytest.fixture
def stale_desktop_config(tmp_path: Path) -> tuple[RuntimePaths, Config]:
    """Load the old generated agent while the roster on disk already has the new owners."""
    paths = test_runtime_paths(tmp_path)
    base_config = _desktop_config(paths)
    base_config.agents["computer"].created_agents_per_owner = 1
    entry = CreatedAgentEntry(
        agent_name="research",
        creator="computer",
        owner=_OWNER,
        co_owners=[_REVOKED_CO_OWNER],
        edits=GeneratedAgentEdits(),
    )
    applied_roster = PersonalAgentRoster(created=[entry])
    config = validate_config_with_runtime(base_config.authored_model_dump(), paths, roster=applied_roster)
    roster = PersonalAgentRoster(created=[entry.model_copy(update={"co_owners": [_NEW_CO_OWNER]})])
    _write_personal_agent_roster(paths, roster)
    assert config.generated_agent_owners("research") == (_OWNER, _REVOKED_CO_OWNER)
    return paths, config


@pytest.mark.parametrize(
    "roster_override",
    [None, "", "{}", "not JSON"],
    ids=["revoked", "missing-file", "missing-entry", "corrupt"],
)
def test_desktop_commands_check_live_roster_before_reload(
    stale_desktop_config: tuple[RuntimePaths, Config],
    roster_override: str | None,
) -> None:
    """Only owners in both snapshots may pair."""
    paths, config = stale_desktop_config
    roster_path = personal_agent_roster_path(paths)
    if roster_override == "":
        roster_path.unlink()
    elif roster_override is not None:
        roster_path.write_text(roster_override, encoding="utf-8")
    controller = DesktopControllerIdentity("research", "@mindroom_research:example.org", "AGENT", "agent-key")
    scope = DesktopCommandScope(config, paths, "research", _REVOKED_CO_OWNER, lambda _name: controller)
    for args in ("setup", "rotate", "status", "confirm code verification"):
        assert "Only this agent's owners" in handle_desktop_command(args, scope=scope)
    new_scope = replace(scope, requester_id=_NEW_CO_OWNER)
    assert "Only this agent's owners" in handle_desktop_command("setup", scope=new_scope)
    if roster_override is None:
        assert "Desktop pairing started" in handle_desktop_command("setup", scope=replace(scope, requester_id=_OWNER))


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_former_co_owner_can_disconnect_through_chat_dispatch(
    stale_desktop_config: tuple[RuntimePaths, Config],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A former co-owner denied normal replies can dispatch only a revocation of their own pairing."""
    paths, old_config = stale_desktop_config
    config = validate_config_with_runtime(old_config.authored_model_dump(), paths)
    agent = "research"
    user_id = entity_ids(config, paths)[agent].full_id
    bot = make_test_bot_for_entity(agent, AgentMatrixUser(agent, user_id, "Research", None), config, paths)
    client = make_matrix_client_mock(user_id=user_id)
    bot.client = client
    room = nio.MatrixRoom("!private:example.org", user_id)
    for member in (user_id, _REVOKED_CO_OWNER):
        room.add_member(member, None, None)
    room.members_synced = True
    client.rooms[room.room_id] = room
    client.room_send.return_value = nio.RoomSendResponse("$reply", room.room_id)
    assert not bot._turn_policy.can_reply_to_sender_in_room(_REVOKED_CO_OWNER, room.room_id)
    hooks = AsyncMock(return_value=False)
    monkeypatch.setattr(bot._ingress_hook_runner, "emit_message_received_hooks", hooks)

    async def send(event_id: str, body: str) -> None:
        event = nio.RoomMessageText.from_dict(
            {
                "type": "m.room.message",
                "room_id": room.room_id,
                "event_id": event_id,
                "sender": _REVOKED_CO_OWNER,
                "origin_server_ts": 1_000_000,
                "content": {"msgtype": "m.text", "body": body},
            },
        )
        await bot._turn_ingress.handle_text_event(room, event)

    await send("$unpaired", "/desktop disconnect confirm")
    manager = get_runtime_credentials_manager(paths)
    stored = {"device_user_id": "@bridge:example.org", "device_id": "DESKTOP", "device_ed25519": "desktop-key"}
    for requester in (_OWNER, _REVOKED_CO_OWNER):
        seed_desktop_document(manager, stored, requester_id=requester, agent_name=agent)
    await send("$setup", "/desktop setup")
    await send("$other", "/help")
    await send("$wrong-target", "/desktop disconnect computer confirm")
    await send("$message", "Please answer me")
    client.room_send.assert_not_awaited()

    await send("$preview", "/desktop disconnect research")
    assert load_desktop_credentials(manager, requester_id=_REVOKED_CO_OWNER, agent_name=agent) == stored
    client.room_send.assert_awaited_once()
    assert "/desktop disconnect research --computer pair:" in client.room_send.await_args.kwargs["content"]["body"]
    client.room_send.reset_mock()
    client.room_send.return_value = nio.RoomSendResponse("$confirmation", room.room_id)

    await send("$disconnect", "/desktop disconnect research confirm")
    assert load_desktop_credentials(manager, requester_id=_REVOKED_CO_OWNER, agent_name=agent) == _TOMBSTONE
    assert load_desktop_credentials(manager, requester_id=_OWNER, agent_name=agent) == stored
    client.room_send.assert_awaited_once()
    assert "Desktop disconnected" in client.room_send.await_args.kwargs["content"]["body"]
    client.room_send.reset_mock()
    await send("$already-disconnected", "/desktop disconnect research confirm")
    client.room_send.assert_not_awaited()
    hooks.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["setup", "self-claim", "bridge-claim", "confirm"])
async def test_olm_pairing_checks_live_roster_before_reload(
    stale_desktop_config: tuple[RuntimePaths, Config],
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Reject setup, both claim modes, and confirmation by a removed co-owner."""
    paths, config = stale_desktop_config
    agent = "research"
    bridge = "@bridge:example.org"
    devices = {
        _REVOKED_CO_OWNER: {"CHAT": _olm_device("chat-key"), "LOCAL": _olm_device("local-key")},
        bridge: {"LOCAL": _olm_device("local-key")},
    }
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices, agent_name=agent, config=config)
    sender, device, key = _REVOKED_CO_OWNER, "CHAT", "chat-key"
    if operation == "setup":
        event_type = DESKTOP_SETUP_REQUEST_EVENT_TYPE
        content = DesktopSetupRequest(nonce="revoked-setup-01234", agent_name=agent).to_content()
    else:
        initiator = {} if operation == "bridge-claim" else {"initiator_device_id": device, "initiator_ed25519": key}
        pending = create_desktop_pairing(paths, requester_id=_REVOKED_CO_OWNER, agent_name=agent, **initiator)
        if operation == "confirm":
            claim_desktop_pairing(
                paths,
                token=pending.token,
                agent_name=agent,
                device_user_id=sender,
                device_id="LOCAL",
                device_ed25519="local-key",
            )
            event_type = DESKTOP_PAIRING_CONFIRM_EVENT_TYPE
            content = DesktopPairingConfirm(
                nonce="revoked-confirm-01234",
                token=pending.token,
                verification=desktop_pairing_verification(pending.token, "local-key"),
                device_id="LOCAL",
                device_ed25519="local-key",
            ).to_content()
        else:
            sender = bridge if operation == "bridge-claim" else sender
            device, key = "LOCAL", "local-key"
            event_type = DESKTOP_PAIRING_CLAIM_EVENT_TYPE
            content = DesktopPairingClaim(pending.token).to_content()
    event = _olm_event(sender=sender, device_id=device, ed25519=key, event_type=event_type, content=content)
    await receiver.on_event(event)
    assert sent == []

    manager = get_runtime_credentials_manager(paths)
    assert load_desktop_credentials(manager, requester_id=_REVOKED_CO_OWNER, agent_name=agent) is None
    stored = {"device_user_id": _REVOKED_CO_OWNER, "device_id": "OLD", "device_ed25519": "old-key"}
    seed_desktop_document(manager, stored, requester_id=_REVOKED_CO_OWNER, agent_name=agent)
    await receiver.on_event(
        _olm_event(
            sender=_REVOKED_CO_OWNER,
            device_id="CHAT",
            ed25519="chat-key",
            event_type=DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
            content=DesktopDisconnectRequest(nonce="revoked-disconnect-01234", agent_name=agent).to_content(),
        ),
    )
    assert DesktopDisconnectConfirmed.from_content(sent.pop()[2]).ok
    assert load_desktop_credentials(manager, requester_id=_REVOKED_CO_OWNER, agent_name=agent) == _TOMBSTONE


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_olm_pairing_receiver_authorizes_current_room_members_via_shared_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Users authorized only via access.current_room_members in a verified shared room can pair over Olm."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate apps",
                    "tools": ["desktop"],
                    "access": {"users": [], "current_room_members": True, "members_of_rooms": []},
                },
            },
        },
        runtime_paths,
    )
    shared_room_id = "!shared:example.org"
    observer_client = AsyncMock()
    observer_client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[shared_room_id])
    observer_client.joined_members.return_value = joined_members_response(shared_room_id, "@bob:example.org")
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, observer_client)

    devices = {
        "@bob:example.org": {"CHAT_B": _olm_device("chat-b-key"), "HELP_B": _olm_device("help-b-key")},
        "@outsider:example.org": {"CHAT_O": _olm_device("chat-o-key")},
        "@invited:example.org": {"CHAT_I": _olm_device("chat-i-key")},
    }
    shared_room = SimpleNamespace(
        room_id=shared_room_id,
        users={"@bob:example.org": object(), "@invited:example.org": object()},
        invited_users={"@invited:example.org": object()},
    )
    receiver, sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="computer",
        config=config,
        rooms={shared_room_id: shared_room},
        membership_index=memberships,
    )

    # Outsider not in any shared room is silently rejected.
    await receiver.on_event(
        _olm_event(
            sender="@outsider:example.org",
            device_id="CHAT_O",
            ed25519="chat-o-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="outsider-setup-012", agent_name="computer").to_content(),
        ),
    )
    assert sent == []

    # Invited-only user is not a joined member and is also rejected.
    await receiver.on_event(
        _olm_event(
            sender="@invited:example.org",
            device_id="CHAT_I",
            ed25519="chat-i-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="invited-setup-0123", agent_name="computer").to_content(),
        ),
    )
    assert sent == []

    # @bob:example.org is authorized via access.current_room_members in the verified shared room.
    await receiver.on_event(
        _olm_event(
            sender="@bob:example.org",
            device_id="CHAT_B",
            ed25519="chat-b-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="bob-setup-01234567", agent_name="computer").to_content(),
        ),
    )
    assert len(sent) == 1
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert offer.eligible is True
    assert offer.code is not None

    await receiver.on_event(
        _olm_event(
            sender="@bob:example.org",
            device_id="HELP_B",
            ed25519="help-b-key",
            event_type=DESKTOP_PAIRING_CLAIM_EVENT_TYPE,
            content=DesktopPairingClaim(offer.code).to_content(),
        ),
    )
    ver = DesktopPairingAccepted.from_content(sent.pop()[2]).verification

    await receiver.on_event(
        _olm_event(
            sender="@bob:example.org",
            device_id="CHAT_B",
            ed25519="chat-b-key",
            event_type=DESKTOP_PAIRING_CONFIRM_EVENT_TYPE,
            content=DesktopPairingConfirm(
                nonce="bob-confirm-012345",
                token=offer.code,
                verification=ver,
                device_id="HELP_B",
                device_ed25519="help-b-key",
            ).to_content(),
        ),
    )
    confirmed = DesktopPairingConfirmed.from_content(sent.pop()[2])
    assert confirmed == DesktopPairingConfirmed(nonce="bob-confirm-012345", agent_name="computer", ok=True)
    saved = load_desktop_credentials(
        get_runtime_credentials_manager(runtime_paths),
        requester_id="@bob:example.org",
        agent_name="computer",
    )
    assert saved is not None
    assert saved["v"] == 2
    assert saved["legacy_untargeted_ok"] is True
    (row,) = desktop_configuration_state(saved).devices
    assert row.pin == PinnedMatrixDevice("@bob:example.org", "HELP_B", "help-b-key")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_olm_pairing_receiver_authorizes_lazy_room_member_via_membership_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under Sliding Sync $LAZY membership, a joined member absent from room.users is still authorized via membership_index."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = validate_config_with_runtime(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "defaults": {"tools": []},
            "agents": {
                "computer": {
                    "display_name": "Computer",
                    "role": "Operate apps",
                    "tools": ["desktop"],
                    "access": {"users": [], "current_room_members": True, "members_of_rooms": []},
                },
            },
        },
        runtime_paths,
    )
    shared_room_id = "!lazy-shared:example.org"
    other_room_id = "!other-agent-room:example.org"
    observer_client = AsyncMock()
    observer_client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[shared_room_id, other_room_id])
    observer_client.joined_members.side_effect = lambda room_id: (
        joined_members_response(shared_room_id, "@bob:example.org")
        if room_id == shared_room_id
        else joined_members_response(other_room_id, "@carol:example.org")
    )
    memberships = AgentReplyMembershipIndex()
    await refresh_memberships(memberships, config, runtime_paths, observer_client)

    devices = {
        "@bob:example.org": {"CHAT_B": _olm_device("chat-b-key")},
        "@carol:example.org": {"CHAT_C": _olm_device("chat-c-key")},
        "@invited:example.org": {"CHAT_I": _olm_device("chat-i-key")},
    }
    # Simulate Sliding Sync $LAZY: room.users omits @bob:example.org even though bob is joined in membership_index.
    lazy_shared_room = SimpleNamespace(
        room_id=shared_room_id,
        users={"@invited:example.org": object()},
        invited_users={"@invited:example.org": object()},
    )
    receiver, sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="computer",
        config=config,
        rooms={shared_room_id: lazy_shared_room},
        membership_index=memberships,
    )

    # Joined requester present in membership_index but absent from lazy room.users is authorized.
    await receiver.on_event(
        _olm_event(
            sender="@bob:example.org",
            device_id="CHAT_B",
            ed25519="chat-b-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="lazy-bob-01234567", agent_name="computer").to_content(),
        ),
    )
    assert len(sent) == 1
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert offer.eligible is True
    assert offer.code is not None

    # Invited-only user stays rejected.
    await receiver.on_event(
        _olm_event(
            sender="@invited:example.org",
            device_id="CHAT_I",
            ed25519="chat-i-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="lazy-inv-01234567", agent_name="computer").to_content(),
        ),
    )
    assert sent == []

    # User joined only to a room this agent has NOT joined stays rejected.
    await receiver.on_event(
        _olm_event(
            sender="@carol:example.org",
            device_id="CHAT_C",
            ed25519="chat-c-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="lazy-carol-012345", agent_name="computer").to_content(),
        ),
    )
    assert sent == []

    # Fallback when membership_index is None: checks room.users while excluding invited_users.
    fallback_room = SimpleNamespace(
        room_id=shared_room_id,
        users={"@bob:example.org": object(), "@invited:example.org": object()},
        invited_users={"@invited:example.org": object()},
    )
    fallback_receiver, fallback_sent = _olm_receiver(
        runtime_paths,
        monkeypatch,
        devices=devices,
        agent_name="computer",
        config=config,
        rooms={shared_room_id: fallback_room},
        membership_index=None,
    )
    await fallback_receiver.on_event(
        _olm_event(
            sender="@invited:example.org",
            device_id="CHAT_I",
            ed25519="chat-i-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="fb-invited-012345", agent_name="computer").to_content(),
        ),
    )
    assert fallback_sent == []
    await fallback_receiver.on_event(
        _olm_event(
            sender="@bob:example.org",
            device_id="CHAT_B",
            ed25519="chat-b-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest(nonce="fb-bob-0123456789", agent_name="computer").to_content(),
        ),
    )
    assert len(fallback_sent) == 1
    assert DesktopSetupOffer.from_content(fallback_sent.pop()[2]).eligible is True


@pytest.mark.asyncio
async def test_olm_roster_rpcs_are_exact_scoped_and_revoke_legacy_disconnect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public lists and exact-target writes are requester scoped; v1 cannot remove from a changed roster."""
    paths = test_runtime_paths(tmp_path)
    manager = get_runtime_credentials_manager(paths)
    requester = "@alice:example.org"
    devices = {requester: {"CHAT": _olm_device("chat-key")}, "@bob:example.org": {"CHAT": _olm_device("bob-key")}}
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices, config=_desktop_config(paths))
    scope = {"requester_id": requester, "agent_name": "computer"}
    for name in ("ONE", "TWO"):
        code = create_desktop_pairing(paths, **scope).token
        claim_desktop_pairing(
            paths,
            token=code,
            agent_name="computer",
            device_user_id=requester,
            device_id=name,
            device_ed25519=f"{name}-key",
            metadata=DesktopPairingMetadata(hostname=f"{name}.local"),
        )
        pair_desktop_computer(
            paths,
            **scope,
            token=code,
            verification=desktop_pairing_verification(code, f"{name}-key"),
        )

    nonce = "computer-nonce-01234"

    async def call(kind: str, payload: dict[str, object], *, bob: bool = False) -> tuple[str, dict[str, object]]:
        sender = "@bob:example.org" if bob else requester
        key = "bob-key" if bob else "chat-key"
        await receiver.on_event(
            _olm_event(sender=sender, device_id="CHAT", ed25519=key, event_type=kind, content=payload),
        )
        target, reply_type, content = sent.pop()
        assert target == PinnedMatrixDevice(sender, "CHAT", key)
        return reply_type, content

    request = DesktopComputersRequest(nonce, "computer")
    reply_type, content = await call(DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE, request.to_content())
    assert reply_type == DESKTOP_COMPUTERS_RESULT_EVENT_TYPE
    assert "ed25519" not in json.dumps(content)
    reply = DesktopRosterResult.from_content(content, listing=True)
    assert reply.ok
    assert reply.computers is not None
    one, two = reply.computers
    assert [(row.device_id, row.hostname) for row in (one, two)] == [("ONE", "ONE.local"), ("TWO", "TWO.local")]
    _, bob_list = await call(DESKTOP_COMPUTERS_REQUEST_EVENT_TYPE, request.to_content(), bob=True)
    assert DesktopRosterResult.from_content(bob_list, listing=True).computers == ()

    wrong_target = DesktopTargetedDeviceRequest(nonce, "computer", one.device_id, two.pairing_ref)
    actual_target = DesktopTargetedDeviceRequest(nonce, "computer", one.device_id, one.pairing_ref)
    for spec, bob in ((wrong_target, False), (actual_target, True)):
        reply_type, failure = await call(DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE, spec.to_content(), bob=bob)
        assert reply_type == DESKTOP_DISCONNECT_CONFIRMED_V2_EVENT_TYPE
        assert DesktopRosterResult.from_content(failure, version=2).code == "computer_not_found"

    legacy = DesktopDisconnectRequest(nonce, "computer").to_content()
    for remaining in (2, 1):
        _, refused = await call(DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE, legacy)
        assert "targeted disconnect" in (DesktopDisconnectConfirmed.from_content(refused).error or "")
        assert len(desktop_configuration_state(load_desktop_credentials(manager, **scope)).devices) == remaining
        row = one if remaining == 2 else two
        if remaining == 2:
            for label in ("Office", None):
                update = DesktopTargetedDeviceRequest(nonce, "computer", row.device_id, row.pairing_ref, label)
                reply_type, result = await call(
                    DESKTOP_DEVICE_UPDATE_REQUEST_EVENT_TYPE,
                    update.to_content(update_label=True),
                )
                assert reply_type == DESKTOP_DEVICE_UPDATE_CONFIRMED_EVENT_TYPE
                assert DesktopRosterResult.from_content(result).ok
                assert (
                    desktop_configuration_state(load_desktop_credentials(manager, **scope)).devices[0].summary.label
                    == label
                )
        disconnect = DesktopTargetedDeviceRequest(nonce, "computer", row.device_id, row.pairing_ref)
        _, result = await call(DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE, disconnect.to_content())
        assert DesktopRosterResult.from_content(result, version=2).ok
    # Repeating an untargeted disconnect after the last row is removed is an idempotent v1 success.
    _, already_disconnected = await call(DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE, legacy)
    assert DesktopDisconnectConfirmed.from_content(already_disconnected) == DesktopDisconnectConfirmed(
        nonce,
        "computer",
        ok=True,
    )
    assert load_desktop_credentials(manager, **scope) == _TOMBSTONE


def test_desktop_commands_select_one_computer_for_rotate_rename_and_disconnect(tmp_path: Path) -> None:
    """Command previews pin the generation, and rotation cannot silently append or replace another row."""
    paths = test_runtime_paths(tmp_path)
    scope = DesktopCommandScope(
        _desktop_config(paths),
        paths,
        "computer",
        "@alice:example.org",
        lambda _: SimpleNamespace(user_id="@computer:example.org", device_id="CLOUD", ed25519="cloud-key"),
    )

    def command(text: str) -> str:
        return handle_desktop_command(text, scope=scope)

    def confirm(
        offer: str,
        device_id: str,
        extra: str = "",
        *,
        metadata: DesktopPairingMetadata | None = None,
    ) -> str:
        match = re.search(r"--code ([A-Za-z0-9_-]+)", offer)
        assert match is not None
        code = match.group(1)
        claim_desktop_pairing(
            paths,
            token=code,
            agent_name="computer",
            device_user_id=scope.requester_id,
            device_id=device_id,
            device_ed25519=f"{device_id}-key",
            metadata=metadata,
        )
        return command(f"confirm {code} {desktop_pairing_verification(code, f'{device_id}-key')} {extra}")

    assert "Desktop paired" in confirm(
        command("setup"),
        "ONE",
        '--label "Office Mac"',
        metadata=DesktopPairingMetadata(hostname="retired.local", platform="darwin"),
    )
    assert "Desktop paired" in confirm(command("setup"), "TWO")
    summary = command("list")
    assert "Office Mac" in summary
    assert summary.count("pair:") == 2
    for op in ("rotate", "rename --label desk", "disconnect confirm"):
        assert "computer_required" in command(op)
    preview = command('disconnect --computer "Office Mac"')
    ref_match = re.search(r"--computer (pair:[A-Za-z0-9_-]+) confirm", preview)
    assert ref_match is not None
    stale_selector = ref_match.group(1)
    assert "Desktop renamed" in command('rename --computer TWO --label "Travel Mac"')
    before_rotation = command("list")
    rotation = command(f"rotate --computer {stale_selector}")
    assert "Office Mac" in rotation
    assert stale_selector in rotation
    assert "Give Mac Access" not in rotation
    assert command("list") == before_rotation
    confirmation = confirm(rotation, "NEW")
    assert "Desktop paired" in confirmation
    assert "Give Mac Access" not in confirmation
    assert "computer_not_found" in command(f"disconnect --computer {stale_selector} confirm")
    for selector in ("retired.local", "retired"):
        assert "computer_not_found" in command(f"disconnect --computer {selector}")
    assert "darwin" not in command("status")
    assert "Desktop disconnected" in command('disconnect --computer "Travel Mac" confirm')
    assert "Office Mac" in command("status")
    assert "NEW" in command("status")


_PUBLIC_OWNER = "@owner:mindroom.chat"
_PUBLIC_GUEST = "@guest:mindroom.chat"


def _public_paths(tmp_path: Path) -> RuntimePaths:
    return replace(
        test_runtime_paths(tmp_path),
        process_env={
            "MATRIX_HOMESERVER": "https://mindroom.chat",
            "MINDROOM_OWNER_USER_ID": _PUBLIC_OWNER,
            "MINDROOM_LOCAL_CLIENT_ID": "example-install",
            "MINDROOM_LOCAL_CLIENT_SECRET": "example-install-secret",
        },
    )


@pytest.mark.parametrize(
    ("overrides", "requester", "error"),
    [
        ({"MATRIX_HOMESERVER": "https://matrix.internal.test"}, _PUBLIC_GUEST, "has not been shared"),
        ({"MINDROOM_LOCAL_CLIENT_ID": "", "MINDROOM_LOCAL_CLIENT_SECRET": ""}, _PUBLIC_OWNER, "mindroom connect"),
        ({"MINDROOM_LOCAL_CLIENT_SECRET": ""}, _PUBLIC_OWNER, "mindroom connect"),
    ],
    ids=["internal-transport", "missing-link", "partial-link"],
)
@pytest.mark.asyncio
async def test_public_pairing_rejects_unshared_or_unlinked_requesters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, str],
    requester: str,
    error: str,
) -> None:
    """Manual and Olm setup enforce hosted policy independent of the transport URL."""
    paths = _public_paths(tmp_path)
    paths = replace(paths, process_env={**paths.process_env, "MATRIX_SERVER_NAME": "mindroom.chat", **overrides})
    config = _desktop_config(paths)
    scope = DesktopCommandScope(
        config,
        paths,
        "computer",
        requester,
        lambda _: DesktopControllerIdentity("computer", "@mindroom_computer:mindroom.chat", "CLOUD", "cloud-key"),
    )
    devices = {requester: {"CHAT": _olm_device("chat-key")}}
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices, config=config)
    await receiver.on_event(
        _olm_event(
            sender=requester,
            device_id="CHAT",
            ed25519="chat-key",
            event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
            content=DesktopSetupRequest("public-test-nonce", "computer").to_content(),
        ),
    )
    offer = DesktopSetupOffer.from_content(sent.pop()[2])
    assert error in handle_desktop_command("setup", scope=scope)
    assert not offer.eligible
    assert error in (offer.error or "")


def test_public_manual_setup_requires_linked_owner_or_agent_share(tmp_path: Path) -> None:
    """Pairing is agent-specific, exact-sender, and requires a public install owner."""
    paths = _public_paths(tmp_path)
    config = _desktop_config(paths)
    guest = DesktopCommandScope(
        config,
        paths,
        "computer",
        "@guest:mindroom.chat",
        lambda _: DesktopControllerIdentity("computer", "@mindroom_computer:mindroom.chat", "CLOUD", "cloud-key"),
    )
    assert "Desktop pairing started" not in handle_desktop_command("setup", scope=guest)
    owner = replace(guest, requester_id="@owner:mindroom.chat")
    assert "Desktop pairing started" in handle_desktop_command("setup", scope=owner)
    config.agents["computer"].desktop_pairing_users = [_PUBLIC_GUEST]
    offer = handle_desktop_command("setup", scope=guest)
    assert "Shared agent" in offer
    assert "Desktop pairing started" in offer
    assert "Shared agent" not in handle_desktop_command("setup", scope=owner)
    assert "has not been shared" in handle_desktop_command("setup", scope=replace(guest, agent_name="notes"))
    assert "has not been shared" in handle_desktop_command(
        "setup",
        scope=replace(guest, sender_id="@other:mindroom.chat"),
    )
    no_owner = replace(paths, process_env={k: v for k, v in paths.process_env.items() if k != "MINDROOM_OWNER_USER_ID"})
    assert "mindroom connect" in handle_desktop_command("setup", scope=replace(guest, runtime_paths=no_owner))
    unlinked = replace(
        paths,
        process_env={"MATRIX_HOMESERVER": "https://mindroom.chat", "MINDROOM_OWNER_USER_ID": _PUBLIC_OWNER},
    )
    assert "mindroom connect" in handle_desktop_command("setup", scope=replace(guest, runtime_paths=unlinked))
    custom = replace(paths, process_env={**paths.process_env, "MATRIX_HOMESERVER": "https://example.org"})
    assert "Desktop pairing started" in handle_desktop_command("setup", scope=replace(guest, runtime_paths=custom))


@pytest.mark.parametrize(
    "recipients",
    [
        ["@g*:mindroom.chat"],
        ["@guest:example.org"],
        ["@Guest:mindroom.chat"],
        ["@mindroom_lark:mindroom.chat"],
        ["!room:mindroom.chat"],
        [_PUBLIC_GUEST, _PUBLIC_GUEST],
    ],
)
def test_desktop_pairing_users_reject_noncanonical_recipients(tmp_path: Path, recipients: list[str]) -> None:
    """Runtime validation accepts only a unique list of canonical local human IDs."""
    paths = _public_paths(tmp_path)
    with pytest.raises(ValueError, match="desktop_pairing_users"):
        validate_config_with_runtime(
            {"agents": {"lark": {"display_name": "Lark", "desktop_pairing_users": recipients}}},
            paths,
        )


@pytest.mark.parametrize("field", ["template", "user_override", "team"])
def test_desktop_pairing_users_cannot_be_inherited(tmp_path: Path, field: str) -> None:
    """Templates, per-user template overrides, and teams cannot authorize desktop sharing."""
    paths = _public_paths(tmp_path)
    grant = {"desktop_pairing_users": [_PUBLIC_GUEST]}
    if field == "team":
        data = {"teams": {"studio": {"display_name": "Studio", "agents": [], **grant}}}
    else:
        template = {"agent": {"display_name": "Lark", **(grant if field == "template" else {})}}
        if field == "user_override":
            template["users"] = {_PUBLIC_OWNER: grant}
        data = {"personal_agents": {"studio": template}}
    with pytest.raises(ValueError, match="desktop_pairing_users"):
        validate_config_with_runtime(data, paths)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_public_pairing_rechecks_the_requester_on_applied_removal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing a share blocks ongoing setup, not the existing guest's paired computer or its revocation."""
    paths = _public_paths(tmp_path)
    config = _desktop_config(paths)
    outsider, blocked, bridge = (f"@{name}:mindroom.chat" for name in ("outsider", "blocked", "bridge"))
    config.agents["computer"].access = ResponderAccessConfig(users=[_PUBLIC_OWNER, _PUBLIC_GUEST, outsider])
    config.agents["computer"].desktop_pairing_users = [_PUBLIC_GUEST, blocked]
    current = config
    devices = {user: {"CHAT": _olm_device("chat-key")} for user in (_PUBLIC_OWNER, _PUBLIC_GUEST, outsider, blocked)}
    devices[_PUBLIC_GUEST]["MAC"] = _olm_device("mac-key")
    devices[bridge] = {"MAC": _olm_device("mac-key")}
    receiver, sent = _olm_receiver(paths, monkeypatch, devices=devices, config=config)
    receiver = replace(receiver, config_getter=lambda: current)
    nonce = "public-test-nonce"

    async def call(user: str, kind: str, content: dict[str, object], device: str = "CHAT") -> dict[str, object] | None:
        await receiver.on_event(
            _olm_event(
                sender=user,
                device_id=device,
                ed25519=f"{device.lower()}-key",
                event_type=kind,
                content=content,
            ),
        )
        return sent.pop()[2] if sent else None

    setup = DesktopSetupRequest(nonce, "computer").to_content()
    assert DesktopSetupOffer.from_content(await call(_PUBLIC_OWNER, DESKTOP_SETUP_REQUEST_EVENT_TYPE, setup)).eligible
    assert not DesktopSetupOffer.from_content(await call(outsider, DESKTOP_SETUP_REQUEST_EVENT_TYPE, setup)).eligible
    assert await call(blocked, DESKTOP_SETUP_REQUEST_EVENT_TYPE, setup) is None
    forbidden = create_desktop_pairing(paths, requester_id=blocked, agent_name="computer")
    assert (
        await call(bridge, DESKTOP_PAIRING_CLAIM_EVENT_TYPE, DesktopPairingClaim(forbidden.token).to_content(), "MAC")
        is None
    )

    # A dedicated bridge claims a manual guest code, while the guest still gives separate consent.
    guest = DesktopCommandScope(
        config,
        paths,
        "computer",
        _PUBLIC_GUEST,
        lambda _: DesktopControllerIdentity("computer", "@mindroom_computer:mindroom.chat", "CLOUD", "cloud-key"),
    )
    manual_offer = re.search(r"--code ([A-Za-z0-9_-]+)", handle_desktop_command("setup", scope=guest))
    assert manual_offer is not None
    manual = manual_offer.group(1)
    claimed = await call(bridge, DESKTOP_PAIRING_CLAIM_EVENT_TYPE, DesktopPairingClaim(manual).to_content(), "MAC")
    verification = DesktopPairingAccepted.from_content(claimed).verification
    assert "Desktop paired" in handle_desktop_command(f"confirm {manual} {verification}", scope=guest)

    offer = DesktopSetupOffer.from_content(await call(_PUBLIC_GUEST, DESKTOP_SETUP_REQUEST_EVENT_TYPE, setup))
    assert offer.code is not None
    claim = DesktopPairingClaim(offer.code).to_content()
    accepted = await call(_PUBLIC_GUEST, DESKTOP_PAIRING_CLAIM_EVENT_TYPE, claim, "MAC")
    confirm = DesktopPairingConfirm(
        nonce,
        offer.code,
        DesktopPairingAccepted.from_content(accepted).verification,
        "MAC",
        "mac-key",
    ).to_content()
    roster = {"requester_id": _PUBLIC_GUEST, "agent_name": "computer"}
    manager = get_runtime_credentials_manager(paths)
    before = load_desktop_credentials(manager, **roster)
    pending = create_desktop_pairing(paths, **roster)
    current = config.model_copy(deep=True)
    current.agents["computer"].desktop_pairing_users = []
    guest = replace(guest, config=current)
    assert (
        await call(bridge, DESKTOP_PAIRING_CLAIM_EVENT_TYPE, DesktopPairingClaim(pending.token).to_content(), "MAC")
        is None
    )
    assert not DesktopPairingConfirmed.from_content(
        await call(_PUBLIC_GUEST, DESKTOP_PAIRING_CONFIRM_EVENT_TYPE, confirm),
    ).ok
    assert "has not been shared" in handle_desktop_command(f"confirm {manual} {verification}", scope=guest)
    assert "has not been shared" in handle_desktop_command("rotate", scope=guest)
    assert load_desktop_credentials(manager, **roster) == before
    assert "Desktop is configured" in handle_desktop_command("list", scope=guest)
    assert "Desktop renamed" in handle_desktop_command('rename --label "Travel Mac"', scope=guest)
    current.agents["computer"].access = ResponderAccessConfig(users=[_PUBLIC_OWNER])
    assert DesktopDisconnectConfirmed.from_content(
        await call(
            _PUBLIC_GUEST,
            DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
            DesktopDisconnectRequest(nonce, "computer").to_content(),
        ),
    ).ok
    assert not desktop_configuration_state(load_desktop_credentials(manager, **roster)).devices


@pytest.mark.parametrize("targeted", [False, True], ids=["legacy", "targeted"])
@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_public_disconnect_for_an_unpaired_unauthorized_requester_does_not_create_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    targeted: bool,
) -> None:
    """The disconnect exception requires a paired computer in this exact requester-agent scope."""
    paths = _public_paths(tmp_path)
    config = _desktop_config(paths)
    config.agents["computer"].access = ResponderAccessConfig(users=[_PUBLIC_OWNER])
    receiver, sent = _olm_receiver(
        paths,
        monkeypatch,
        devices={_PUBLIC_GUEST: {"CHAT": _olm_device("chat-key")}},
        config=config,
    )
    before = set(paths.storage_root.rglob("*"))
    nonce = "disconnect-test-nonce"
    await receiver.on_event(
        _olm_event(
            sender=_PUBLIC_GUEST,
            device_id="CHAT",
            ed25519="chat-key",
            event_type=DESKTOP_DISCONNECT_REQUEST_V2_EVENT_TYPE if targeted else DESKTOP_DISCONNECT_REQUEST_EVENT_TYPE,
            content=(
                DesktopTargetedDeviceRequest(nonce, "computer", "MAC", "example-pairing-ref").to_content()
                if targeted
                else DesktopDisconnectRequest(nonce, "computer").to_content()
            ),
        ),
    )
    assert set(paths.storage_root.rglob("*")) == before
    assert not sent


@pytest.mark.asyncio
async def test_manual_public_disconnect_probe_does_not_create_a_roster(tmp_path: Path) -> None:
    """Manual disconnect, too, checks the existing requester-agent roster without creating storage."""
    paths = _public_paths(tmp_path)
    config = _desktop_config(paths)
    persist_entity_accounts(config, paths, usernames={"computer": "mindroom_computer"})
    user_id = "@mindroom_computer:mindroom.chat"
    room = nio.MatrixRoom(room_id="!desktop:mindroom.chat", own_user_id=user_id)
    for member in (_PUBLIC_GUEST, user_id):
        room.add_member(member, None, None)
    room.members_synced = True
    client = make_matrix_client_mock(user_id=user_id)
    scope = {"requester_id": _PUBLIC_GUEST, "agent_name": "computer"}
    before = set(paths.storage_root.rglob("*"))
    assert not await admits_desktop_revocation(config, paths, room, client=client, args_text="disconnect", **scope)
    assert set(paths.storage_root.rglob("*")) == before
    seed_desktop_document(
        get_runtime_credentials_manager(paths),
        {"device_user_id": _PUBLIC_GUEST, "device_id": "MAC", "device_ed25519": "mac-key"},
        **scope,
    )
    assert await admits_desktop_revocation(config, paths, room, client=client, args_text="disconnect", **scope)


async def _confirm_in_private_room(bot: AgentBot, requester_id: str, confirmation: str) -> str:
    computer_id = bot.agent_user.user_id
    room = nio.MatrixRoom(room_id="!pairing:example.org", own_user_id=computer_id)
    for member in (requester_id, computer_id):
        room.add_member(member, None, None)
    room.members_synced = True
    send_response = AsyncMock(return_value="$reply")
    context = make_test_command_handler_context(
        client=make_matrix_client_mock(user_id=computer_id),
        config=bot.config,
        runtime_paths=bot.runtime_paths,
        logger=Mock(),
        stable_target=MessageTarget.resolve(room.room_id, None, "$confirm"),
        record_handled_turn=AsyncMock(),
        record_command_result=AsyncMock(),
        send_response=send_response,
        controller_identity=lambda name: DesktopControllerIdentity(name, computer_id, "CLOUD", "cloud-key"),
        current_config=lambda: bot.config,
        applied_desktop_share_config=bot.orchestrator.applied_config,
    )
    await handle_command(
        context=context,
        room=room,
        event=SimpleNamespace(sender=requester_id, event_id="$confirm", source={}),
        command=Command(
            type=CommandType.DESKTOP,
            args={"args_text": confirmation},
            raw_text=f"/desktop {confirmation}",
        ),
        requester_user_id=requester_id,
    )
    return send_response.await_args.args[0]


@pytest.mark.parametrize("public", [False, True], ids=["custom", "public"])
@pytest.mark.parametrize("disabled", [False, True], ids=["enabled", "disabled"])
@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_desktop_pairing_respects_live_policy_after_partial_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    public: bool,
    disabled: bool,
) -> None:
    """A partial reload preserves live access and disablement without applying proposed public shares."""
    paths = _public_paths(tmp_path) if public else test_runtime_paths(tmp_path)
    removed, retained = "@alice:mindroom.chat", "@bob:mindroom.chat"
    config = _desktop_config(paths)
    del config.agents["notes"]
    config.agents["computer"].access = ResponderAccessConfig(users=[removed, retained])
    if public:
        config.agents["computer"].desktop_pairing_users = [removed, retained]
    proposed = config.model_copy(deep=True)
    proposed.agents["computer"].access = ResponderAccessConfig(users=[retained])
    proposed.agents["computer"].desktop_pairing_users = []
    if disabled:
        proposed.defaults.desktop_pairing = "disabled"
    persist_entity_accounts(config, paths, usernames={"computer": "mindroom_computer"})
    computer_id = f"@mindroom_computer:{config.get_domain(paths)}"
    scope = {"requester_id": retained, "agent_name": "computer"}
    pending = create_desktop_pairing(paths, **scope)
    claim_desktop_pairing(
        paths,
        token=pending.token,
        agent_name="computer",
        device_user_id=retained,
        device_id="MAC",
        device_ed25519="mac-key",
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    orchestrator.running = True
    bot = AgentBot(
        AgentMatrixUser("computer", computer_id, "Computer", None),
        rooms=[],
        orchestrator=orchestrator,
    )
    router = AgentBot(
        AgentMatrixUser("router", "@mindroom_router:mindroom.chat", "Router", None),
        rooms=[],
        orchestrator=orchestrator,
    )
    bot.running = True
    router.running = True
    install_bots(orchestrator, {"computer": bot, "router": router})
    receiver, sent = _olm_receiver(
        paths,
        monkeypatch,
        devices={user: {"CHAT": _olm_device("chat-key")} for user in (removed, retained)},
    )
    client = Mock(olm=receiver.client.olm, rooms={})
    await register_bot_receivers(bot, client, callback_wrapper=lambda callback: callback)
    callback = client.add_to_device_callback.call_args_list[0].args[0]

    async def setup(user: str) -> None:
        await callback(
            _olm_event(
                sender=user,
                device_id="CHAT",
                ed25519="chat-key",
                event_type=DESKTOP_SETUP_REQUEST_EVENT_TYPE,
                content=DesktopSetupRequest("reload-test-nonce", "computer").to_content(),
            ),
        )

    await setup(removed)
    assert DesktopSetupOffer.from_content(sent.pop()[2]).eligible
    monkeypatch.setattr(orchestrator.config_reload, "load_config", lambda: published_config_load(proposed))
    monkeypatch.setattr(
        orchestrator,
        "_reconcile_post_update_rooms",
        AsyncMock(side_effect=RuntimeError("room setup failed")),
    )
    monkeypatch.setattr(orchestrator, "_finalize_config_reload", AsyncMock())
    with pytest.raises(RuntimeError, match="room setup failed"):
        await orchestrator.config_reload._update_config()
    assert orchestrator.applied_config() is config
    assert bot.config is proposed
    await setup(removed)
    assert not sent
    await setup(retained)
    assert DesktopSetupOffer.from_content(sent.pop()[2]).eligible is not disabled

    confirmation = f"confirm {pending.token} {desktop_pairing_verification(pending.token, 'mac-key')}"
    reply = await _confirm_in_private_room(bot, retained, confirmation)
    assert ("Desktop paired" in reply) is not disabled
    saved = load_desktop_credentials(get_runtime_credentials_manager(paths), **scope)
    assert (saved is None) is disabled

"""Requester-agent credential storage for Matrix Desktop devices."""

from __future__ import annotations

import secrets
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.credentials.manager import (
    CredentialsUnreadableError,
    credential_layers,
    get_runtime_credentials_manager,
    read_primary_runtime_requester_credentials,
)
from mindroom.desktop.configuration import (
    DesktopComputer,
    DesktopComputerError,
    DesktopConfigurationState,
    desktop_configuration_state,
)
from mindroom.desktop.pairing import DesktopPairingError, confirm_desktop_pairing
from mindroom.desktop.protocol import DesktopComputerSummary, DesktopPairingMetadata, desktop_metadata_text
from mindroom.file_locks import advisory_file_lock
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.credentials.manager import CredentialsManager
    from mindroom.desktop.pairing import PendingDesktopPairing

_DESKTOP_SERVICE = "desktop"


class DesktopPairingPostConsumeError(RuntimeError):
    """The pairing code was consumed, but the roster could not be published."""


def _desktop_credentials_manager(
    credentials_manager: CredentialsManager,
    *,
    requester_id: str,
    agent_name: str,
) -> CredentialsManager:
    """Return the store the credential policy names for one requester's Desktop identity with one agent."""
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name=agent_name,
        requester_id=requester_id,
        room_id=None,
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    target = resolve_worker_target(None, agent_name, execution_identity=identity)
    layers = credential_layers(_DESKTOP_SERVICE, credentials_manager=credentials_manager, worker_target=target)
    return layers.writable_store()


def load_desktop_credentials(
    credentials_manager: CredentialsManager,
    *,
    requester_id: str,
    agent_name: str,
) -> dict[str, object] | None:
    """Load one requester's private Desktop roster for one agent."""
    return _desktop_credentials_manager(
        credentials_manager,
        requester_id=requester_id,
        agent_name=agent_name,
    ).read_saved_credentials(_DESKTOP_SERVICE)


@contextmanager
def _locked_desktop_roster(
    credentials_manager: CredentialsManager,
    *,
    requester_id: str,
    agent_name: str,
) -> Iterator[tuple[CredentialsManager, DesktopConfigurationState]]:
    store = _desktop_credentials_manager(credentials_manager, requester_id=requester_id, agent_name=agent_name)
    # Do not lock the replaceable document inode or anything in a worker workspace.
    lock_path = store.get_credentials_path(_DESKTOP_SERVICE).with_suffix(".lock")
    with advisory_file_lock(lock_path):
        saved = store.read_saved_credentials(_DESKTOP_SERVICE)
        state = desktop_configuration_state(saved)
        state.require_valid()
        yield store, state


def _write_roster(store: CredentialsManager, devices: list[DesktopComputer], *, legacy: bool = False) -> None:
    store.save_credentials(
        _DESKTOP_SERVICE,
        {"v": 2, "legacy_untargeted_ok": legacy, "devices": [row.to_document() for row in devices]},
    )


def pair_desktop_computer(
    runtime_paths: RuntimePaths,
    *,
    requester_id: str,
    agent_name: str,
    token: str,
    verification: str,
    initiator: PinnedMatrixDevice | None = None,
    expected: tuple[str, str] | None = None,
    metadata: DesktopPairingMetadata | None = None,
    replace_legacy_single: bool = False,
    multi_computer: bool = False,
) -> DesktopComputer:
    """Confirm and publish a pairing under its requester-agent lock, without any Matrix I/O."""
    manager = get_runtime_credentials_manager(runtime_paths)
    with _locked_desktop_roster(manager, requester_id=requester_id, agent_name=agent_name) as (store, state):
        with confirm_desktop_pairing(
            runtime_paths,
            requester_id=requester_id,
            agent_name=agent_name,
            token=token,
            verification=verification,
            initiator_device_id=initiator.device_id if initiator else None,
            initiator_ed25519=initiator.ed25519 if initiator else None,
            expected_device_id=expected[0] if expected else None,
            expected_device_ed25519=expected[1] if expected else None,
        ) as pending:
            alias = DesktopPairingMetadata.from_content(metadata.to_content()) if metadata else DesktopPairingMetadata()
            devices, row = _upsert_desktop_computer(state, pending, alias, replace_legacy_single=replace_legacy_single)
            # CLI and legacy Chat can start a legacy cycle on an empty roster. An opted-in client never does.
            legacy = (
                not multi_computer
                and len(devices) == 1
                and (
                    not state.devices
                    or (
                        state.legacy_untargeted_ok
                        and (
                            state.devices[0].identity == row.identity
                            or replace_legacy_single
                            or pending.rotate_pairing_ref is not None
                        )
                    )
                )
            )
        # The token is now consumed. If file publication fails, a new setup code is required.
        try:
            _write_roster(store, devices, legacy=legacy)
        except (CredentialsUnreadableError, OSError) as exc:
            msg = "The Desktop pairing code was consumed, but the pairing could not be saved."
            raise DesktopPairingPostConsumeError(msg) from exc
        return row


def _upsert_desktop_computer(
    state: DesktopConfigurationState,
    pending: PendingDesktopPairing,
    metadata: DesktopPairingMetadata,
    *,
    replace_legacy_single: bool,
) -> tuple[list[DesktopComputer], DesktopComputer]:
    assert pending.device_user_id is not None
    assert pending.device_id is not None
    assert pending.device_ed25519 is not None
    pin = PinnedMatrixDevice(pending.device_user_id, pending.device_id, pending.device_ed25519)
    devices = list(state.devices)
    existing = next((row for row in devices if row.identity == (pin.user_id, pin.device_id)), None)
    previous = existing
    if pending.rotate_pairing_ref is not None:
        previous = next((row for row in devices if row.summary.pairing_ref == pending.rotate_pairing_ref), None)
        if previous is None or (existing is not None and existing != previous):
            msg = (
                "The selected pairing has changed, or the replacement computer is already paired. Start rotation again."
            )
            raise DesktopPairingError(msg)
    elif existing is None and replace_legacy_single and state.legacy_untargeted_ok and len(devices) == 1:
        # LEGACY_COMPAT: Deployed single-device Chat confirms pairing_confirm.v1 without multi_computer.
        # Legacy format: the external v1 writer has no target or capability; replacing its helper changes the pin.
        # Handling: Replace only the sole legacy row, preserving its user label but not the old hostname or platform.
        # Coverage: tests/test_desktop_pairing.py::test_olm_pairing_confirm_preserves_legacy_or_adds_computers.
        previous = devices[0]
    now = time.time_ns() // 1_000_000
    old = previous.summary if previous else None
    same_device = existing.summary if existing else None
    ref = secrets.token_urlsafe(12)
    while any(row.summary.pairing_ref == ref for row in devices):
        ref = secrets.token_urlsafe(12)
    summary = DesktopComputerSummary(
        ref,
        pin.user_id,
        pin.device_id,
        old.paired_at_ms if old else now,
        max(now, old.updated_at_ms + 1) if old else now,
        label=metadata.label or pending.metadata.label or (old.label if old else None),
        hostname=pending.metadata.hostname or metadata.hostname or (same_device.hostname if same_device else None),
        platform=pending.metadata.platform or metadata.platform or (same_device.platform if same_device else None),
    )
    row = DesktopComputer(pin, summary, previous.timeout_seconds if previous else state.legacy_timeout_seconds)
    if previous is None:
        devices.append(row)
    else:
        devices[devices.index(previous)] = row
    return devices, row


def mutate_desktop_computer(
    credentials_manager: CredentialsManager,
    *,
    requester_id: str,
    agent_name: str,
    target: tuple[str, str] | None,
    update_label: bool = False,
    label: str | None = None,
) -> None:
    """Remove or rename one exact (device ID, pairing ref); untargeted removal is legacy-only."""
    with _locked_desktop_roster(credentials_manager, requester_id=requester_id, agent_name=agent_name) as (
        store,
        state,
    ):
        devices = list(state.devices)
        if target is None and not update_label:
            if not devices:
                return
            if not state.legacy_untargeted_ok or len(devices) > 1:
                msg = "Use targeted disconnect (disconnect_request.v2 or /desktop disconnect --computer <selector>)."
                code = "computer_required"
                raise DesktopComputerError(code, msg)
            _write_roster(store, [])
            return
        for index, row in enumerate(devices):
            if (row.pin.device_id, row.summary.pairing_ref) != target:
                continue
            if update_label:
                summary = replace(
                    row.summary,
                    label=desktop_metadata_text(label, "label"),
                    updated_at_ms=max(time.time_ns() // 1_000_000, row.summary.updated_at_ms + 1),
                )
                devices[index] = replace(row, summary=summary)
            else:
                devices.pop(index)
            _write_roster(store, devices, legacy=update_label and state.legacy_untargeted_ok)
            return
        msg = "Desktop computer not found or pairing reference no longer matches; list computers and try again."
        code = "computer_not_found"
        raise DesktopComputerError(code, msg)


def has_ready_self_service_desktop(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    requester_id: str | None,
) -> bool:
    """Return whether self-service Desktop pairing is READY for one requester and agent."""
    if config.defaults.desktop_pairing != "self_service" or agent_name not in config.agents or not requester_id:
        return False
    return has_paired_desktop_computer(runtime_paths, agent_name, requester_id)


def has_paired_desktop_computer(runtime_paths: RuntimePaths, agent_name: str, requester_id: str) -> bool:
    """Whether this requester has a paired computer with this agent, without creating a roster or lock."""
    return bool(_paired_computers(runtime_paths, agent_name, requester_id))


def single_paired_desktop(runtime_paths: RuntimePaths, agent_name: str, requester_id: str) -> DesktopComputer | None:
    """Return a single established requester/agent pairing; never a static, ambiguous or legacy pin."""
    rows = _paired_computers(runtime_paths, agent_name, requester_id)
    return rows[0] if len(rows) == 1 and rows[0].summary.paired_at_ms > 0 else None


def has_desktop_pairing(
    runtime_paths: RuntimePaths,
    agent_name: str,
    requester_id: str,
    pairing_ref: str,
) -> bool:
    """Whether the requester and agent still have this exact pairing generation."""
    return any(
        row.summary.pairing_ref == pairing_ref for row in _paired_computers(runtime_paths, agent_name, requester_id)
    )


def _paired_computers(
    runtime_paths: RuntimePaths,
    agent_name: str,
    requester_id: str,
) -> tuple[DesktopComputer, ...]:
    try:
        credentials = read_primary_runtime_requester_credentials(
            runtime_paths,
            _DESKTOP_SERVICE,
            requester_id=requester_id,
            agent_name=agent_name,
        )
    except CredentialsUnreadableError:
        return ()
    return desktop_configuration_state(credentials).devices


__all__ = [
    "DesktopPairingPostConsumeError",
    "has_desktop_pairing",
    "has_paired_desktop_computer",
    "has_ready_self_service_desktop",
    "load_desktop_credentials",
    "mutate_desktop_computer",
    "pair_desktop_computer",
    "single_paired_desktop",
]

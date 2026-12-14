"""Test helpers for planting old Desktop documents and confirming real pairings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.desktop.configuration import desktop_configuration_state, resolve_desktop_computer
from mindroom.desktop.credentials import load_desktop_credentials, mutate_desktop_computer

if TYPE_CHECKING:
    from mindroom.credentials.manager import CredentialsManager


def seed_desktop_document(
    manager: CredentialsManager,
    document: dict[str, object],
    *,
    requester_id: str,
    agent_name: str,
) -> None:
    """Plant a legacy or malformed credential document without going through managed writes."""
    manager.for_primary_runtime_scope(requester_id, agent_name).save_credentials("desktop", document)


def disconnect_test_computer(manager: CredentialsManager, *, requester_id: str, agent_name: str) -> None:
    """Perform a targeted removal of the sole computer in a test's scope."""
    document = load_desktop_credentials(manager, requester_id=requester_id, agent_name=agent_name)
    row = resolve_desktop_computer(desktop_configuration_state(document), None)
    mutate_desktop_computer(
        manager,
        requester_id=requester_id,
        agent_name=agent_name,
        target=(row.pin.device_id, row.summary.pairing_ref),
    )

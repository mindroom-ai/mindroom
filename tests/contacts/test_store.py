"""Tests for the contacts store."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from mindroom.contacts.store import (
    ContactBook,
    ContactParty,
    ContactRecord,
    ContactSide,
    _contacts_path,
    is_contact_room,
    read_contacts,
    update_contacts,
)
from mindroom.turn_restrictions import _MALFORMED_TURN_RESTRICTIONS
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.contacts.store import ContactStatus

ALICE = "@alice:localhost"
BOB = "@bob:localhost"


def _record(contact_id: str = "c1", **kwargs: object) -> ContactRecord:
    fields: dict[str, object] = {
        "id": contact_id,
        "status": "pending",
        "requester": ContactParty(kind="agent", id="mind_alice", owner=ALICE),
        "target": ContactParty(kind="agent", id="mind_bob", owner=BOB),
        "reason": "Plan a dinner",
        "requester_side": ContactSide(),
        "target_side": ContactSide(),
        "origin_room_id": "!alice:localhost",
        "origin_thread_id": "$thread",
    }
    return ContactRecord.model_validate(fields | kwargs)


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """Runtime paths whose tracking directory holds the contacts file."""
    return test_runtime_paths(tmp_path)


def test_a_missing_file_is_an_empty_book(paths: RuntimePaths) -> None:
    """Before the first contact, the book is empty and no file is created by reading."""
    assert read_contacts(paths) == ContactBook()
    assert not _contacts_path(paths).exists()


def test_update_contacts_round_trips_and_read_sees_new_mtime(paths: RuntimePaths) -> None:
    """A read after each update returns what that update wrote, even though the earlier read was cached."""
    assert update_contacts(paths, lambda book: book.contacts.append(_record()) or "added") == "added"
    first = read_contacts(paths)
    assert [record.id for record in first.contacts] == ["c1"]
    assert first.contacts[0].status == "pending"
    assert read_contacts(paths) is first

    def activate(book: ContactBook) -> ContactRecord:
        record = book.contacts[0]
        record.status = "active"
        record.room_id = "!room:localhost"
        return record

    assert update_contacts(paths, activate).status == "active"
    second = read_contacts(paths)
    assert second.contacts[0].status == "active"
    assert second.contacts[0].room_id == "!room:localhost"
    assert first.contacts[0].status == "pending"


def test_update_contacts_leaves_the_file_alone_when_the_change_raises(paths: RuntimePaths) -> None:
    """A refused change stores nothing, and the next read sees the earlier book."""
    update_contacts(paths, lambda book: book.contacts.append(_record()))

    def refuse(book: ContactBook) -> None:
        book.contacts.clear()
        msg = "refused"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="refused"):
        update_contacts(paths, refuse)
    assert [record.id for record in read_contacts(paths).contacts] == ["c1"]


def test_invalid_contacts_file_raises(paths: RuntimePaths) -> None:
    """A corrupt file is reported with its path instead of reading as no contacts."""
    path = _contacts_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match=f"^Contacts file {re.escape(str(path))} is invalid: "):
        read_contacts(paths)
    with pytest.raises(ValueError, match=r"^Contacts file"):
        update_contacts(paths, lambda book: book.contacts.append(_record()))


def test_contact_files_reject_unknown_fields(paths: RuntimePaths) -> None:
    """A file with a field this version does not know is invalid."""
    path = _contacts_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"contacts": [], "extra": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"^Contacts file"):
        read_contacts(paths)


def test_record_helpers_name_the_side_of_an_agent_or_owner() -> None:
    """Sides resolve by agent name or owner, each side has the other as its counterparty, and a person has no agent side."""
    record = _record(
        target=ContactParty(kind="person", id="@carol:localhost", owner="@carol:localhost"),
        requester_side=ContactSide(rules="Be brief", tools=["calculator"]),
    )
    assert record.party("requester").id == "mind_alice"
    assert record.party("target").kind == "person"
    assert record.side("requester") == ContactSide(rules="Be brief", tools=["calculator"])
    assert record.side("target") == ContactSide()
    assert record.counterparty("requester") == record.target
    assert record.counterparty("target") == record.requester
    assert record.agent_side("mind_alice") == "requester"
    assert record.agent_side("@carol:localhost") is None
    assert record.agent_side("nobody") is None
    assert record.owner_side(ALICE) == "requester"
    assert record.owner_side("@carol:localhost") == "target"
    assert record.owner_side(BOB) is None


def test_a_record_written_before_dates_reads_them_unset() -> None:
    """A contact stored before requests and decisions were dated reads with neither date."""
    record = ContactRecord.model_validate_json(_record().model_dump_json(exclude={"requested_at", "decided_at"}))
    assert (record.requested_at, record.decided_at) == (None, None)


@pytest.mark.parametrize("invalid", [None, "malformed"])
def test_a_present_invalid_contact_policy_fails_closed(invalid: object) -> None:
    """Missing legacy policy stays unrestricted, but an explicit invalid field never drops denials."""
    record = _record()
    data = record.model_dump(mode="json")
    assert "turn_restrictions" not in data
    assert ContactRecord.model_validate({**data, "turn_restrictions": invalid}).turn_restrictions == (
        _MALFORMED_TURN_RESTRICTIONS
    )


def test_only_an_agent_of_another_deployment_has_no_owner() -> None:
    """Another deployment's agent is known by its Matrix ID alone, while every party here has an owner."""
    remote = ContactParty(kind="remote_agent", id="@mindroom_mind:other.org", owner=None)
    assert _record(target=remote).target.owner is None
    with pytest.raises(ValueError, match="owner"):
        ContactParty(kind="remote_agent", id="@mindroom_mind:other.org", owner=BOB)
    with pytest.raises(ValueError, match="owner"):
        ContactParty(kind="agent", id="mind_bob", owner=None)


def test_a_request_from_another_deployment_has_no_origin_here() -> None:
    """A request another deployment sent was asked in no room of this deployment."""
    remote = ContactParty(kind="remote_agent", id="@mindroom_mind:other.org", owner=None)
    record = _record(requester=remote, origin_room_id=None, origin_thread_id=None)
    assert record.origin_room_id is None
    assert record.owner_side(BOB) == "target"


@pytest.mark.parametrize("status", ["pending", "declined", "removed", "active"])
def test_contact_room_lookup_can_exclude_inactive_inbound_requests(paths: RuntimePaths, status: ContactStatus) -> None:
    """All records count by default; only active inbound records count for non-party guards."""
    remote = ContactParty(kind="remote_agent", id="@mindroom_mind:other.org", owner=None)
    room_id = "!shared:localhost"
    record = _record(status=status, requester=remote, origin_room_id=None, room_id=room_id)
    update_contacts(paths, lambda book: book.contacts.append(record))

    assert is_contact_room(paths, room_id)
    assert is_contact_room(paths, room_id, include_unaccepted_inbound=True)
    assert is_contact_room(paths, room_id, include_unaccepted_inbound=False) is (status == "active")


def test_only_a_request_from_another_deployment_has_no_origin_room() -> None:
    """A request made here was asked in a room here, and another deployment's request was asked in none."""
    remote = ContactParty(kind="remote_agent", id="@mindroom_mind:other.org", owner=None)
    with pytest.raises(ValueError, match="origin room"):
        _record(origin_room_id=None)
    with pytest.raises(ValueError, match="origin room"):
        _record(requester=remote)

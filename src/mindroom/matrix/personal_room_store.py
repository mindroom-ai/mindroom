"""Narrow durable ownership and welcome receipts for personal rooms."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, Literal

import nio
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mindroom.config.access import validate_concrete_matrix_user_ids
from mindroom.constants import ROUTER_AGENT_NAME, primary_records_dir
from mindroom.durable_write import write_json_file_durable
from mindroom.file_locks import async_exclusive_file_lock
from mindroom.tool_system.worker_routing import agent_scope_root_path

if TYPE_CHECKING:
    from collections.abc import Mapping
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path
    from typing import TextIO

    from mindroom.constants import RuntimePaths

__all__ = [
    "PERSONAL_ROOM_OWNERSHIP_EVENT",
    "PersonalRoomAdoption",
    "PersonalRoomRecord",
    "is_personal_room",
    "personal_room_cleanup_exclusions",
    "personal_room_create_lock",
    "personal_room_digest",
    "personal_room_ids",
    "personal_room_ownership",
    "personal_room_record_path",
    "read_personal_room",
    "retained_personal_rooms",
    "write_personal_room",
]


PERSONAL_ROOM_OWNERSHIP_EVENT = "org.mindroom.personal_room"


def personal_room_ownership(user_id: str, agent_user_id: str) -> dict[str, str]:
    """Return the exact Matrix ownership marker for one requester and assistant account."""
    return {"user_id": user_id, "agent_user_id": agent_user_id}


class PersonalRoomAdoption(BaseModel):
    """Operator attestation for one existing room; never inferred from an alias."""

    model_config = ConfigDict(extra="forbid")

    creator_user_id: str
    agent_user_id: str
    # LEGACY_COMPAT: personal-room adoption records that name the router account.
    # Legacy format: `adoption.router_user_id`, the router an operator attested as a member of an imported room.
    # Last legacy release: every release before the router-free change ships, v2026.11.459 the newest when written,
    #   writes it; replacement: unreleased, a personal room needs no owner account, so new records omit the field.
    # Handling: the field still loads; a named ID must be the persisted owner account, which then stays a
    #   permitted member and keeps the room at cleanup.
    # Coverage: tests/test_personal_rooms.py::test_adoption_record_naming_router_still_loads
    router_user_id: str | None = None
    expected_history_visibility: Literal["invited", "joined", "shared"] = "invited"
    additional_user_ids: list[str] = Field(default_factory=list)

    @field_validator("additional_user_ids")
    @classmethod
    def validate_additional_user_ids(cls, value: list[str]) -> list[str]:
        """Keep imported membership attestations exact and unambiguous."""
        return validate_concrete_matrix_user_ids(value, field_name="additional_user_ids")


class PersonalRoomRecord(BaseModel):
    """One user-owned room and its immutable welcome transaction."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    alias: str
    # Original onboarding source remains the confirmation destination.
    source_room_id: str
    # Latest source validated for deferred work; absent in older records.
    resume_source_room_id: str | None = None
    room_id: str | None = None
    welcome_content: dict[str, Any] | None = None
    welcome_event_id: str | None = None
    welcome_completed: bool = False
    welcome_device_id: str | None = None
    confirmation_content: dict[str, Any] | None = None
    # The account that sends the confirmation; absent in older records, which the owner account sent.
    confirmation_user_id: str | None = None
    confirmation_device_id: str | None = None
    confirmation_event_id: str | None = None
    avatar_done: bool = False
    adoption: PersonalRoomAdoption | None = None
    initial_join_pending: bool = False

    def matches_agent(self, agent_user_id: str) -> bool:
        """Check the attested agent account, when the room was adopted."""
        return self.adoption is None or self.adoption.agent_user_id == agent_user_id

    def matches_identity(self, agent_user_id: str, creator_user_id: object, marker: Mapping[str, object]) -> bool:
        """Compare the reported room creator and ownership marker with the record."""
        adoption = self.adoption
        return (
            self.matches_agent(agent_user_id)
            and creator_user_id == (agent_user_id if adoption is None else adoption.creator_user_id)
            and marker.get("sender") == agent_user_id
            and marker.get("content") == personal_room_ownership(self.user_id, agent_user_id)
        )

    def matches_join_and_history(self, join: Mapping[str, object], history: Mapping[str, object]) -> bool:
        """Compare the join rule and history to the record, independent of access policy."""
        expected = "invited" if self.adoption is None else self.adoption.expected_history_visibility
        return join.get("join_rule") == "invite" and history.get("history_visibility") == expected

    @model_validator(mode="after")
    def require_adoption_room_id(self) -> PersonalRoomRecord:
        """Operator trust applies only to an explicit immutable room ID."""
        if self.adoption is not None and not self.room_id:
            msg = "Personal-room adoption requires an exact room_id"
            raise ValueError(msg)
        if self.adoption is not None and self.initial_join_pending:
            msg = "Personal-room adoption cannot request initial joining"
            raise ValueError(msg)
        if self.initial_join_pending and not self.room_id:
            msg = "Personal-room initial joining requires an exact room_id"
            raise ValueError(msg)
        return self


def personal_room_digest(user_id: str) -> str:
    """Hash the full Matrix ID, including its homeserver."""
    return hashlib.sha256(user_id.encode()).hexdigest()


def personal_room_record_path(runtime_paths: RuntimePaths, agent_name: str, user_id: str) -> Path:
    """Keep lifecycle records in primary-only storage, outside every directory a worker mounts."""
    return (
        primary_records_dir(agent_scope_root_path(runtime_paths.storage_root, agent_name), runtime_paths)
        / "personal_rooms"
        / f"{personal_room_digest(user_id)}.json"
    )


def read_personal_room(path: Path) -> PersonalRoomRecord | None:
    """Reject corrupt or misbound records instead of silently losing retention."""
    if not path.exists():
        return None
    record = PersonalRoomRecord.model_validate_json(path.read_bytes())
    if path.stem != personal_room_digest(record.user_id):
        msg = "Personal-room record has mismatched requester identity"
        raise ValueError(msg)
    return record


def personal_room_create_lock(path: Path) -> AbstractAsyncContextManager[TextIO]:
    """Hold one record's room create until its room ID is recorded; room cleanup waits on this lock alone."""
    return async_exclusive_file_lock(path.with_suffix(".create.lock"))


# Each agent's records directory by storage root, and the room IDs of its records with the directory's mtime when read.
_RECORDS_DIRECTORIES: dict[tuple[Path, str], Path] = {}
_PERSONAL_ROOM_IDS: dict[Path, tuple[int, frozenset[str]]] = {}


def write_personal_room(path: Path, record: PersonalRoomRecord) -> None:
    """Publish one lifecycle update with the existing durable-write primitive."""
    data = record.model_dump(mode="json")
    PersonalRoomRecord.model_validate(data)
    write_json_file_durable(path, data, strict_atomic_replace=True)
    _PERSONAL_ROOM_IDS.pop(path.parent, None)


def personal_room_ids(runtime_paths: RuntimePaths, agent_name: str) -> frozenset[str]:
    """Return the rooms of one agent's personal-room records, read again only after a record changes.

    Call-room checks ask on every call event. A damaged record leaves out only its own room; the lifecycle reports it.
    """
    key = (runtime_paths.storage_root, agent_name)
    if (directory := _RECORDS_DIRECTORIES.get(key)) is None:
        directory = _RECORDS_DIRECTORIES[key] = personal_room_record_path(runtime_paths, agent_name, "").parent
    try:
        version = directory.stat().st_mtime_ns
    except FileNotFoundError:
        return frozenset()
    cached = _PERSONAL_ROOM_IDS.get(directory)
    if cached is not None and cached[0] == version:
        return cached[1]
    rooms: set[str] = set()
    for path in directory.glob("*.json"):
        try:
            record = read_personal_room(path)
        except ValueError:
            continue
        if record is not None and record.room_id is not None:
            rooms.add(record.room_id)
    _PERSONAL_ROOM_IDS[directory] = (version, frozenset(rooms))
    return frozenset(rooms)


def _personal_room_records(runtime_paths: RuntimePaths, agent_name: str) -> list[PersonalRoomRecord]:
    """Read only one agent's room lifecycle records."""
    directory = personal_room_record_path(runtime_paths, agent_name, "").parent
    return [record for path in directory.glob("*.json") if (record := read_personal_room(path)) is not None]


def _every_agents_personal_room_records(runtime_paths: RuntimePaths) -> list[PersonalRoomRecord]:
    """Read the room lifecycle records of every agent."""
    directory = primary_records_dir(
        agent_scope_root_path(runtime_paths.storage_root, ROUTER_AGENT_NAME),
        runtime_paths,
    ).parent
    return [
        record for path in directory.glob("*/personal_rooms/*.json") if (record := read_personal_room(path)) is not None
    ]


def retained_personal_rooms(runtime_paths: RuntimePaths, agent_name: str, *, user_id: str | None = None) -> set[str]:
    """Protect existing rooms even when onboarding has subsequently been disabled."""
    records = _personal_room_records(runtime_paths, agent_name)
    if agent_name == ROUTER_AGENT_NAME and user_id is not None:
        records.extend(
            record
            for record in _every_agents_personal_room_records(runtime_paths)
            if record.adoption is not None and record.adoption.router_user_id == user_id
        )
    return {record.room_id for record in records if record.room_id is not None}


def is_personal_room(runtime_paths: RuntimePaths, room_id: str) -> bool:
    """Return whether any agent's personal-room record names this room."""
    return any(record.room_id == room_id for record in _every_agents_personal_room_records(runtime_paths))


async def personal_room_cleanup_exclusions(
    client: nio.AsyncClient,
    runtime_paths: RuntimePaths,
    agent_name: str,
) -> set[str]:
    """Wait out in-flight creates and conservatively preserve interrupted ones without adopting or joining aliases."""
    rooms = retained_personal_rooms(runtime_paths, agent_name, user_id=client.user_id)
    for record in _personal_room_records(runtime_paths, agent_name):
        room_id = record.room_id
        if room_id is None:
            # A homeserver can make the creator a member before the new alias resolves,
            # so wait for a create in flight to record its room.
            path = personal_room_record_path(runtime_paths, agent_name, record.user_id)
            async with personal_room_create_lock(path):
                room_id = (read_personal_room(path) or record).room_id
        if room_id is not None:
            rooms.add(room_id)
            continue
        response = await client.room_resolve_alias(record.alias)
        if isinstance(response, nio.RoomResolveAliasResponse):
            rooms.add(response.room_id)
        elif not isinstance(response, nio.RoomResolveAliasError) or response.status_code != "M_NOT_FOUND":
            msg = "Cannot safely clean up rooms while a personal-room create is unresolved"
            raise RuntimeError(msg)
    return rooms

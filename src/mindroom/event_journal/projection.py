"""The visible-message projection: one row per logical message.

Every fold runs inside the journal transaction that admits, acknowledges, or
installs its source facts, so projection and durable lifecycle truth agree.

The projection deliberately keeps no edit-body history. An edit overwrites the
visible row and the previous body is gone. Answer admission atomically snapshots
the interactive prompt revision currently exposed by this projection, so later
edits cannot reinterpret that source. Redacting the current revision still has
to ask the homeserver for its new body rather than popping a local content stack.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from mindroom.matrix.event_info import EventInfo, event_type_supports_thread_relations
from mindroom.matrix.sidecar_content import holds_unresolved_sidecar
from mindroom.matrix_identifiers import storable_matrix_id

from . import turn_rows
from .identity import agent_of_principal, encode_thread_id
from .interactive_questions import record_projected_prompt
from .membership_state import claim_membership_epoch, projection_generation
from .outbox import event_belongs_to_membership

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .backend import Row, Transaction
    from .models import RefreshRequest

__all__ = [
    "ProjectedEvent",
    "decode_content",
    "discard_delivery_event",
    "drop_refetched_message",
    "install_refetched_revision",
    "is_newer_revision",
    "is_redacted",
    "project",
    "replacement_target",
    "scrub_redacted_projection",
    "thread_root",
    "visible_content",
]

_RELATES_TO = "m.relates_to"
_REL_TYPE = "rel_type"
_REPLACE_REL_TYPE = "m.replace"
_THREAD_REL_TYPE = "m.thread"
_NEW_CONTENT = "m.new_content"


@dataclass(frozen=True, slots=True)
class ProjectedEvent:
    """One event's projection-relevant shape, extracted from its Matrix source."""

    event_id: str
    room_id: str
    thread_id: str | None
    sender: str
    origin_server_ts: int
    content: Mapping[str, object]
    replaces_event_id: str | None
    redacts_event_id: str | None
    transaction_id: str | None = None
    event_type: str = "m.room.message"


def _relation(content: Mapping[str, object]) -> Mapping[str, object]:
    relation = content.get(_RELATES_TO)
    return cast("Mapping[str, object]", relation) if isinstance(relation, dict) else {}


def replacement_target(content: Mapping[str, object]) -> str | None:
    """Return the event this content replaces, if it is an edit."""
    relation = _relation(content)
    if relation.get(_REL_TYPE) != _REPLACE_REL_TYPE:
        return None
    return storable_matrix_id(relation.get("event_id"))


def thread_root(content: Mapping[str, object]) -> str | None:
    """Return the thread this content belongs to, if any."""
    relation = _relation(content)
    if relation.get(_REL_TYPE) != _THREAD_REL_TYPE:
        return None
    return storable_matrix_id(relation.get("event_id"))


def visible_content(content: Mapping[str, object]) -> Mapping[str, object]:
    """Return the body an edit installs, which lives under ``m.new_content``."""
    new_content = content.get(_NEW_CONTENT)
    return cast("Mapping[str, object]", new_content) if isinstance(new_content, dict) else content


def is_newer_revision(candidate: tuple[int, str], current: tuple[int, str]) -> bool:
    """Order revisions by ``(origin_server_ts, event_id)``.

    Timestamps alone are not a total order: two edits can share a millisecond,
    and clients disagree about clocks. The event ID breaks the tie so every
    replica of this projection reaches the same visible revision.

    Hydration reduces a fetched relation tree with this same rule, so a
    conversation looks identical whether it was built from live events or
    reconstructed from the server.
    """
    return candidate > current


_is_newer = is_newer_revision


def _dumps(content: Mapping[str, object]) -> str:
    return json.dumps(content, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _stored_body(content: Mapping[str, object], receipt_order: int) -> tuple[str | None, int | None]:
    """Return how one revision's body is stored, and what it still owes.

    A message too large for a single Matrix event carries a truncated preview
    in its content and its real text in an attached file. Storing that preview
    would hand every reader a body that looks complete and is not, and no
    reader can tell the difference by inspecting it.

    So the row records the same shape a redaction leaves behind: no body, and a
    refresh token. Reads omit it and report it as owed rather than serving it,
    and the existing resolver repairs it. Resolved content carries no sidecar
    metadata of its own, so storing the resolution is what clears the debt --
    nothing has to remember to.
    """
    if holds_unresolved_sidecar(content):
        return None, receipt_order
    return _dumps(content), None


def _loads(content_json: str) -> Mapping[str, object]:
    decoded = json.loads(content_json)
    if not isinstance(decoded, dict):
        msg = "Projected content must be a JSON object"
        raise TypeError(msg)
    return cast("Mapping[str, object]", decoded)


def is_redacted(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
    event_id: str,
) -> bool:
    """Return whether one event was redacted in ``room_id``, as any Matrix login of this principal's agent saw it."""
    return bool(
        turn_rows.redacted_events(transaction, agent_of_principal(principal_id), room_id, (event_id,)),
    )


def project(
    transaction: Transaction,
    principal_id: str,
    event: ProjectedEvent,
    *,
    receipt_order: int,
    membership_epoch: int,
) -> str | None:
    """Fold one event and report redaction authority to admission.

    A redaction returns its target ID and changes nothing here: the caller
    records it once for the agent and applies it to every login of the agent
    (``journal.redact_for_agent``), in this transaction. A newly admitted
    event that was already redacted returns its own ID. Every other projection
    returns ``None``.
    """
    if not event_belongs_to_membership(
        transaction,
        principal_id,
        room_id=event.room_id,
        event_id=event.event_id,
        membership_epoch=membership_epoch,
        sender=event.sender,
        transaction_id=event.transaction_id,
        content=event.content,
    ):
        return None
    if event.redacts_event_id is not None:
        return event.redacts_event_id
    if is_redacted(transaction, principal_id, event.room_id, event.event_id):
        return event.event_id
    replaces = replacement_target(event.content)
    if replaces is None:
        _project_original(
            transaction,
            principal_id,
            event,
            receipt_order=receipt_order,
            membership_epoch=membership_epoch,
        )
    else:
        _project_edit(
            transaction,
            principal_id,
            event,
            target_event_id=replaces,
            receipt_order=receipt_order,
            membership_epoch=membership_epoch,
        )
    return None


def _original_related_event_id(
    event_type: str,
    thread_id: str | None,
    event_id: str,
    content: Mapping[str, object],
) -> str | None:
    if thread_id is not None or not event_type_supports_thread_relations(event_type):
        return None
    info = EventInfo.from_event({"type": event_type, "content": dict(content)})
    return storable_matrix_id(info.next_related_event_id(event_id))


def _project_original(
    transaction: Transaction,
    principal_id: str,
    event: ProjectedEvent,
    *,
    receipt_order: int,
    membership_epoch: int,
) -> None:
    """Install a new logical message and apply an edit that beat it here.

    Every event reaching here came from sync, so a repeat is the same event
    twice and changes nothing. An edit that arrived before the message it
    revises was held, and is applied now that its target exists.
    """
    content_json, refresh_token = _stored_body(event.content, receipt_order)
    transaction.execute(
        """
        INSERT INTO visible_messages (
            principal_id, room_id, logical_event_id, thread_id, sender,
            created_ts, revision_event_id, revision_ts, content_json,
            refresh_token, membership_epoch, event_type, original_related_event_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, room_id, logical_event_id) DO NOTHING
        """,
        (
            principal_id,
            event.room_id,
            event.event_id,
            encode_thread_id(event.thread_id),
            event.sender,
            event.origin_server_ts,
            event.event_id,
            event.origin_server_ts,
            content_json,
            refresh_token,
            membership_epoch,
            event.event_type,
            _original_related_event_id(event.event_type, event.thread_id, event.event_id, event.content),
        ),
    )
    record_projected_prompt(
        transaction,
        principal_id,
        room_id=event.room_id,
        question_event_id=event.event_id,
        revision_event_id=event.event_id,
        sender=event.sender,
        membership_epoch=membership_epoch,
        content=event.content,
    )
    _apply_unresolved_edit(
        transaction,
        principal_id,
        event,
        receipt_order=receipt_order,
        membership_epoch=membership_epoch,
    )


def _apply_unresolved_edit(
    transaction: Transaction,
    principal_id: str,
    event: ProjectedEvent,
    *,
    receipt_order: int,
    membership_epoch: int,
) -> None:
    """Apply the original sender's held edit, then drop every held edit.

    Unresolved edits are keyed by target, sender and type. An edit from a
    different sender or of a different type cannot evict the valid edit.
    """
    held = transaction.fetchone(
        """
        SELECT edit_event_id, edit_ts, content_json FROM unresolved_edits
        WHERE principal_id = ? AND room_id = ? AND target_event_id = ? AND sender = ? AND event_type = ?
        """,
        (principal_id, event.room_id, event.event_id, event.sender, event.event_type),
    )
    transaction.execute(
        """
        DELETE FROM unresolved_edits
        WHERE principal_id = ? AND room_id = ? AND target_event_id = ?
        """,
        (principal_id, event.room_id, event.event_id),
    )
    if held is None:
        return
    if is_redacted(transaction, principal_id, event.room_id, held["edit_event_id"]):
        # Earlier surviving edits were discarded when this held revision won.
        # The original cannot stand in for them: ask the server for its winner.
        transaction.execute(
            """
            UPDATE visible_messages
            SET revision_event_id = ?, revision_ts = ?, content_json = NULL, refresh_token = ?
            WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
            """,
            (held["edit_event_id"], int(held["edit_ts"]), receipt_order, principal_id, event.room_id, event.event_id),
        )
        return
    content = visible_content(_loads(held["content_json"]))
    record_projected_prompt(
        transaction,
        principal_id,
        room_id=event.room_id,
        question_event_id=event.event_id,
        revision_event_id=str(held["edit_event_id"]),
        sender=event.sender,
        membership_epoch=membership_epoch,
        content=content,
    )
    _install_revision(
        transaction,
        principal_id,
        room_id=event.room_id,
        logical_event_id=event.event_id,
        revision_event_id=held["edit_event_id"],
        revision_ts=int(held["edit_ts"]),
        content=content,
        receipt_order=receipt_order,
    )


def _project_edit(
    transaction: Transaction,
    principal_id: str,
    event: ProjectedEvent,
    *,
    target_event_id: str,
    receipt_order: int,
    membership_epoch: int,
) -> None:
    """Replace the target's visible body, or hold the edit until it arrives."""
    current = transaction.fetchone(
        """
        SELECT sender, event_type, revision_event_id, revision_ts FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
        """,
        (principal_id, event.room_id, target_event_id),
    )
    if current is None:
        if is_redacted(transaction, principal_id, event.room_id, target_event_id):
            return
        _hold_unresolved_edit(transaction, principal_id, event, target_event_id=target_event_id)
        return
    if current["sender"] != event.sender or current["event_type"] != event.event_type:
        return
    content = visible_content(event.content)
    record_projected_prompt(
        transaction,
        principal_id,
        room_id=event.room_id,
        question_event_id=target_event_id,
        revision_event_id=event.event_id,
        sender=event.sender,
        membership_epoch=membership_epoch,
        content=content,
    )
    if not _is_newer(
        (event.origin_server_ts, event.event_id),
        (int(current["revision_ts"]), current["revision_event_id"]),
    ):
        return
    _install_revision(
        transaction,
        principal_id,
        room_id=event.room_id,
        logical_event_id=target_event_id,
        revision_event_id=event.event_id,
        revision_ts=event.origin_server_ts,
        content=content,
        receipt_order=receipt_order,
    )


def _held_edit_yields_to(held: Row, event: ProjectedEvent) -> bool:
    """Return whether an incoming edit should replace the one already held.

    The same rule the installed-revision path uses, because a held edit is the
    installed revision of a message that has not arrived yet.
    """
    return _is_newer(
        (event.origin_server_ts, event.event_id),
        (int(held["edit_ts"]), held["edit_event_id"]),
    )


def _hold_unresolved_edit(
    transaction: Transaction,
    principal_id: str,
    event: ProjectedEvent,
    *,
    target_event_id: str,
) -> None:
    """Keep at most one latest edit per target, sender and event type.

    A held edit is not scoped to a membership. It survives until its target
    arrives or that target is redacted, whichever happens first, and the fence
    deletes the whole table for the room it invalidates, so there is nothing an
    epoch on the row could decide.

    Both endings have to be spelled out, because the row holds a message body
    and only one of them is the ordinary case. A target that is redacted before
    it ever arrives never lands afterwards -- ``project`` turns it away as
    already redacted -- so the arrival this row is waiting for is not coming,
    and ``scrub_redacted_projection`` is the only thing left to collect it.

    A target that neither arrives nor is redacted has no third ending, and the
    membership fence is the whole bound on it. That is deliberate: the row is
    the only record of an edit whose message may still be one sync away.
    """
    held = transaction.fetchone(
        """
        SELECT edit_event_id, edit_ts FROM unresolved_edits
        WHERE principal_id = ? AND room_id = ? AND target_event_id = ? AND sender = ? AND event_type = ?
        """,
        (principal_id, event.room_id, target_event_id, event.sender, event.event_type),
    )
    if held is not None and not _held_edit_yields_to(held, event):
        return
    transaction.execute(
        """
        INSERT INTO unresolved_edits (
            principal_id, room_id, target_event_id, sender,
            edit_event_id, edit_ts, content_json, event_type
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, room_id, target_event_id, sender, event_type) DO UPDATE SET
            edit_event_id = excluded.edit_event_id,
            edit_ts = excluded.edit_ts,
            content_json = excluded.content_json
        """,
        (
            principal_id,
            event.room_id,
            target_event_id,
            event.sender,
            event.event_id,
            event.origin_server_ts,
            _dumps(event.content),
            event.event_type,
        ),
    )


def discard_delivery_event(
    transaction: Transaction,
    principal_id: str,
    *,
    event_id: str,
) -> None:
    """Remove a delivery event that raced into projection before stale ACK."""
    transaction.execute(
        """
        DELETE FROM unresolved_edits
        WHERE principal_id = ? AND (target_event_id = ? OR edit_event_id = ?)
        """,
        (principal_id, event_id, event_id),
    )
    removed = transaction.fetchone(
        """
        SELECT room_id, thread_id FROM visible_messages
        WHERE principal_id = ? AND (logical_event_id = ? OR revision_event_id = ?)
        """,
        (principal_id, event_id, event_id),
    )
    # Deleting a current edit's logical row is conservative and convergent:
    # hydration reconstructs the target while the acknowledged outbox row
    # prevents this stale physical revision from being applied again. Revoke
    # the matching coverage proof too, or the missing row is trusted forever.
    transaction.execute(
        """
        DELETE FROM visible_messages
        WHERE principal_id = ? AND (logical_event_id = ? OR revision_event_id = ?)
        """,
        (principal_id, event_id, event_id),
    )
    if removed is not None:
        transaction.execute(
            """
            DELETE FROM conversation_hydration
            WHERE principal_id = ? AND room_id = ? AND thread_id = ?
            """,
            (principal_id, removed["room_id"], removed["thread_id"]),
        )


def _install_revision(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    logical_event_id: str,
    revision_event_id: str,
    revision_ts: int,
    content: Mapping[str, object],
    receipt_order: int,
) -> None:
    # LEGACY_COMPAT: A projected message from before its original relation was stored separately.
    # Legacy format: the upgrade leaves original_related_event_id NULL on existing rows.
    # Last legacy release: v2026.12.446 (stable base); the new projection stores the original relation at admission.
    # Handling: recover the relation before overwriting the original body; never trust a selected edit's relation.
    # Coverage: tests/test_turns_focused.py::test_edited_route_uses_original_reply_relation
    original = transaction.fetchone(
        """
        SELECT event_type, content_json FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ? AND revision_event_id = logical_event_id
          AND thread_id = ? AND original_related_event_id IS NULL AND content_json IS NOT NULL
        """,
        (principal_id, room_id, logical_event_id, encode_thread_id(None)),
    )
    related_event_id = None
    if original is not None:
        related_event_id = _original_related_event_id(
            original["event_type"],
            None,
            logical_event_id,
            _loads(original["content_json"]),
        )
    content_json, refresh_token = _stored_body(content, receipt_order)
    transaction.execute(
        """
        UPDATE visible_messages
        SET revision_event_id = ?, revision_ts = ?, content_json = ?, refresh_token = ?,
            original_related_event_id = COALESCE(original_related_event_id, ?)
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
        """,
        (
            revision_event_id,
            revision_ts,
            content_json,
            refresh_token,
            related_event_id,
            principal_id,
            room_id,
            logical_event_id,
        ),
    )


def scrub_redacted_projection(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    event_id: str,
    receipt_order: int,
) -> None:
    """Remove a redacted event's text from one principal's projection of ``room_id``.

    ``receipt_order`` is the redaction's; it becomes the refresh token of a
    visible message whose current revision was redacted.
    """
    # Prompt revisions retain their text for replay and consumed-revision
    # proof, so a redaction must erase that payload explicitly. Selections
    # bound to the revision disappear through their foreign-key cascade.
    transaction.execute(
        """
        DELETE FROM interactive_questions
        WHERE principal_id = ? AND room_id = ? AND revision_event_id = ?
        """,
        (principal_id, room_id, event_id),
    )
    # Keep only identity and ordering proof so a late original requests a
    # refetch instead of silently forgetting any earlier surviving edit.
    transaction.execute(
        """
        UPDATE unresolved_edits SET content_json = '{}'
        WHERE principal_id = ? AND room_id = ? AND edit_event_id = ?
        """,
        (principal_id, room_id, event_id),
    )
    # Held edits for this target, and not only when the target is visible. An
    # edit is held only while its target has no visible row, and the insert
    # that makes one visible drops the held edits for it in the same
    # transaction -- so the two states never coexist, and this delete guarded
    # on the visible row matched nothing every time it ran.
    #
    # Unguarded it collects the case that has no other ending. A target that is
    # redacted before it arrives never arrives afterwards either, because
    # `project` turns it away as already redacted, so the arrival the row waits
    # for is not coming. It would otherwise outlive the redaction for the whole
    # membership epoch holding the only copy of the replacement text left on
    # this host, settlement having already blanked the journal's `source_json`.
    transaction.execute(
        """
        DELETE FROM unresolved_edits
        WHERE principal_id = ? AND room_id = ? AND target_event_id = ?
        """,
        (principal_id, room_id, event_id),
    )
    logical = transaction.fetchone(
        """
        SELECT logical_event_id FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
        """,
        (principal_id, room_id, event_id),
    )
    if logical is not None:
        transaction.execute(
            """
            DELETE FROM visible_messages
            WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
            """,
            (principal_id, room_id, event_id),
        )
        return
    # Redacting the revision that is currently on screen. The body must stop
    # being readable in this same transaction; the server-authoritative
    # replacement arrives later through a point refetch. Redacting an already
    # superseded edit matches nothing here and correctly changes nothing.
    transaction.execute(
        """
        UPDATE visible_messages
        SET content_json = NULL, refresh_token = ?
        WHERE principal_id = ? AND room_id = ? AND revision_event_id = ?
        """,
        (receipt_order, principal_id, room_id, event_id),
    )


def install_refetched_revision(
    transaction: Transaction,
    principal_id: str,
    request: RefreshRequest,
    *,
    revision_event_id: str,
    revision_event_type: str,
    revision_ts: int,
    revision_sender: str,
    revision_transaction_id: str | None,
    content: Mapping[str, object],
) -> int | None:
    """Install a refetched revision only if nothing changed underneath it.

    Returns the size the content is stored at, which is what a page's content
    budget counts, or 0 when the message was removed instead.

    A newer edit or redaction landing while the refetch was in flight changes
    either the revision identity or the refresh token, so this conditional
    update stops a slow refetch from overwriting fresher truth. Returning
    ``None`` leaves the debt durable and the message unreadable, which is the
    safe direction.

    Content that still holds a sidecar reference is refused for the same
    reason. A refetch returns the event as the server stored it, preview and
    all, so installing it unread would resolve the debt by satisfying it with
    the very text it was raised about.

    The revision is checked against the agent's recorded redactions for a
    reason the token cannot cover. Redacting a revision that is not the one on
    screen matches no row, so it correctly moves no token -- but it does record
    the redaction. A refetch already in flight, having chosen that very revision
    from the server, then still matches the token it was issued and would
    install a body the sender deleted. Nothing later disturbs it: hydration does
    not re-run under the same membership, so the deleted text would be served to
    every prompt, summary and export of that room from then on. Every other
    install path already checks the recorded redactions; this was the one that
    did not.
    """
    membership_is_current = claim_membership_epoch(
        transaction,
        principal_id,
        room_id=request.room_id,
        expected_membership_epoch=request.membership_epoch,
        expected_projection_generation=request.projection_generation,
    )
    if not membership_is_current or not event_belongs_to_membership(
        transaction,
        principal_id,
        room_id=request.room_id,
        event_id=revision_event_id,
        membership_epoch=request.membership_epoch,
        sender=revision_sender,
        transaction_id=revision_transaction_id,
        content=content,
    ):
        dropped = drop_refetched_message(transaction, principal_id, request)
        return 0 if dropped else None
    if holds_unresolved_sidecar(content):
        return None
    if is_redacted(transaction, principal_id, request.room_id, revision_event_id):
        return None
    content_json = _dumps(content)
    row = transaction.fetchone(
        """
        UPDATE visible_messages
        SET revision_event_id = ?, revision_ts = ?, content_json = ?, refresh_token = NULL
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
          AND revision_event_id = ? AND refresh_token = ? AND membership_epoch = ? AND event_type = ?
        RETURNING sender, membership_epoch
        """,
        (
            revision_event_id,
            revision_ts,
            content_json,
            principal_id,
            request.room_id,
            request.logical_event_id,
            request.revision_event_id,
            request.refresh_token,
            request.membership_epoch,
            revision_event_type,
        ),
    )
    if row is None:
        return None
    record_projected_prompt(
        transaction,
        principal_id,
        room_id=request.room_id,
        question_event_id=request.logical_event_id,
        revision_event_id=revision_event_id,
        sender=str(row["sender"]),
        membership_epoch=int(row["membership_epoch"]),
        content=content,
    )
    # Stored content is ASCII, so its length in characters is its size in bytes.
    return len(content_json)


def drop_refetched_message(
    transaction: Transaction,
    principal_id: str,
    request: RefreshRequest,
) -> bool:
    """Remove a logical message and revoke the coverage that included it."""
    # A walk after a rejoin projects the same revision and token again, which this refetch never read.
    if request.projection_generation != projection_generation(transaction, principal_id, request.room_id):
        return False
    row = transaction.fetchone(
        """
        DELETE FROM visible_messages
        WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
          AND revision_event_id = ? AND refresh_token = ? AND membership_epoch = ?
        RETURNING thread_id
        """,
        (
            principal_id,
            request.room_id,
            request.logical_event_id,
            request.revision_event_id,
            request.refresh_token,
            request.membership_epoch,
        ),
    )
    if row is None:
        return False
    transaction.execute(
        """
        DELETE FROM conversation_hydration
        WHERE principal_id = ? AND room_id = ? AND thread_id = ?
        """,
        (principal_id, request.room_id, row["thread_id"]),
    )
    return True


def decode_content(content_json: str) -> Mapping[str, object]:
    """Decode one stored visible body."""
    return _loads(content_json)

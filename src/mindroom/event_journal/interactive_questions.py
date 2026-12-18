"""Durable interactive questions and the journal sources selecting them."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast
from uuid import uuid4

from mindroom.interactive_models import (
    InteractivePrompt,
    InteractiveSelection,
    interactive_answer_delivery_id,
    interactive_prompt_from_content,
)
from mindroom.matrix_content_keys import INTERACTIVE_ANSWER_EVENT_TYPE, SUPPRESS_PUSH_KEY
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.reply_lifecycle import WriteStage

from . import outbox
from .history_recovery import HistoryRecoveryState
from .identity import agent_of_principal, decode_thread_id, encode_thread_id, journal_principal_id
from .membership_state import admitted_membership_owner, claim_active_membership_epoch, claim_membership_epoch
from .models import DeliveryProjectionPendingError, EventClass, EventKind, SemanticConsumer
from .schema import PENDING_STATE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .backend import Row, Transaction
    from .history_recovery import RoomHistoryRecovery
    from .models import InboundEvent

__all__ = [
    "PluginAnswerClaimResult",
    "PluginAnswerLostError",
    "QuestionOwner",
    "TextAnswerClaimResult",
    "claim_plugin_answer",
    "claim_reaction",
    "claim_text",
    "has_open_text_prompt",
    "oldest_open_text_prompt",
    "prompt_is_current",
    "question_owner",
    "record_projected_prompt",
    "snapshot_source_candidate",
    "source_candidate",
    "stored_selection",
    "stored_selection_revision",
]


type PluginAnswerClaimResult = Literal["not_found", "already_answered"] | InteractiveSelection
type TextAnswerClaimResult = Literal["lost"] | InteractiveSelection | None

_LOCK_VISIBLE_MESSAGE = """
    UPDATE visible_messages SET revision_event_id = revision_event_id
    WHERE principal_id = ? AND room_id = ? AND logical_event_id = ?
"""
_VISIBLE_QUESTIONS = """
    FROM interactive_questions AS iq
    JOIN visible_messages AS vm
      ON vm.principal_id = iq.principal_id
     AND vm.room_id = iq.room_id
     AND vm.logical_event_id = iq.question_event_id
     AND vm.revision_event_id = iq.revision_event_id
"""


class _ProjectedPromptPayload(TypedDict):
    """The durable prompt fields, with an optional source anchor on legacy rows."""

    option_labels: dict[str, str]
    options: dict[str, str]
    question_text: str
    source_event_id: NotRequired[str]


@dataclass(frozen=True, slots=True)
class _StoredSelection:
    """One source's immutable prompt snapshot."""

    selection: InteractiveSelection
    revision_event_id: str


def _consume_selection_revision(
    transaction: Transaction,
    principal_id: str,
    source_event_id: str,
    stored: _StoredSelection,
) -> bool:
    """Claim one immutable revision and preserve only the fact that competing text lost."""
    claimed = transaction.fetchone(
        """
        UPDATE interactive_questions
        SET consumed_by_source_event_id = COALESCE(consumed_by_source_event_id, ?)
        WHERE principal_id = ? AND question_event_id = ? AND revision_event_id = ?
          AND (consumed_by_source_event_id IS NULL OR consumed_by_source_event_id = ?)
        RETURNING consumed_by_source_event_id
        """,
        (
            source_event_id,
            principal_id,
            stored.selection.question_event_id,
            stored.revision_event_id,
            source_event_id,
        ),
    )
    if claimed is None:
        return False
    competing = (principal_id, stored.selection.question_event_id, stored.revision_event_id, source_event_id)
    # Lock source rows before deleting their snapshots, like ordinary source settlement does.
    for row in transaction.fetchall(
        """
        SELECT source_event_id FROM interactive_selections
        WHERE principal_id = ? AND question_event_id = ? AND revision_event_id = ?
          AND source_event_id != ?
        ORDER BY source_event_id
        """,
        competing,
    ):
        transaction.execute(
            """
            UPDATE journal_events SET lost_interactive_text = 1
            WHERE principal_id = ? AND event_id = ? AND kind = 'message' AND state = 'pending'
              AND semantic_consumer IS NULL
            """,
            (principal_id, row["source_event_id"]),
        )
    transaction.execute(
        """
        DELETE FROM interactive_selections
        WHERE principal_id = ? AND question_event_id = ? AND revision_event_id = ? AND source_event_id != ?
        """,
        competing,
    )
    return True


def _decode_prompt_payload(question_json: object) -> _ProjectedPromptPayload:
    return cast("_ProjectedPromptPayload", json.loads(str(question_json)))


def _prompt_fields(prompt: InteractivePrompt) -> _ProjectedPromptPayload:
    """Keep the prompt facts independently of the visible body, which may live in a sidecar."""
    return {
        "option_labels": dict(prompt.option_labels),
        "options": dict(prompt.options),
        "question_text": prompt.question_text,
        "source_event_id": prompt.source_event_id,
    }


def _prompt_membership_epoch(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    source_event_id: str,
) -> int | None:
    """Resolve the membership that admitted one prompt's required source."""
    owner = admitted_membership_owner(transaction, principal_id, source_event_id)
    return owner[1] if owner is not None and owner[0] == room_id else None


def prompt_is_current(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    question_event_id: str,
    expected: InteractivePrompt,
) -> bool:
    """Claim membership and match the prompt currently exposed by projection."""
    membership_epoch = _prompt_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        source_event_id=expected.source_event_id,
    )
    if membership_epoch is None or not claim_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        expected_membership_epoch=membership_epoch,
    ):
        return False
    row = transaction.fetchone(
        _LOCK_VISIBLE_MESSAGE + " RETURNING revision_event_id",
        (principal_id, room_id, question_event_id),
    )
    if row is None:
        return False
    prompt = transaction.fetchone(
        """
        SELECT question_json
        FROM interactive_questions
        WHERE principal_id = ? AND question_event_id = ? AND revision_event_id = ?
        """,
        (principal_id, question_event_id, row["revision_event_id"]),
    )
    if prompt is None:
        return False
    stored = _decode_prompt_payload(prompt["question_json"])
    expected_fields = _prompt_fields(expected)
    # LEGACY_COMPAT: Prompt projections without the source anchor in question_json.
    # Legacy format: projections before trusted-plugin answers omit source_event_id.
    # Last legacy release: all releases before trusted-plugin answers; replacement: the first release with this change.
    # Handling: compare only the serialized fields present in the old format.
    # Coverage: tests/test_interactive_plugin_answers.py::test_answer_of_legacy_projected_prompt.
    if "source_event_id" not in stored:
        del expected_fields["source_event_id"]
    return stored == expected_fields


def record_projected_prompt(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    question_event_id: str,
    revision_event_id: str,
    sender: str,
    membership_epoch: int,
    content: Mapping[str, object],
) -> None:
    """Record one authorized prompt revision."""
    prompt = interactive_prompt_from_content(content)
    if prompt is None or principal_id != journal_principal_id(prompt.creator_agent, sender):
        return
    prompt_membership_epoch = _prompt_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        source_event_id=prompt.source_event_id,
    )
    if (
        prompt_membership_epoch is None
        or membership_epoch != prompt_membership_epoch
        or not claim_membership_epoch(
            transaction,
            principal_id,
            room_id=room_id,
            expected_membership_epoch=prompt_membership_epoch,
        )
    ):
        return
    transaction.execute(
        """
        INSERT INTO interactive_questions (
            principal_id, question_event_id, revision_event_id, room_id, question_json
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, question_event_id, revision_event_id) DO NOTHING
        """,
        (
            principal_id,
            question_event_id,
            revision_event_id,
            room_id,
            outbox.canonical_json(_prompt_fields(prompt)),
        ),
    )


def _build_selection(
    payload: _ProjectedPromptPayload,
    selection_key: str,
    *,
    question_event_id: str,
    thread_id: str | None,
) -> InteractiveSelection | None:
    """Resolve a key against the projected prompt."""
    selected_value = payload["options"].get(selection_key)
    if selected_value is None:
        return None
    return InteractiveSelection(
        question_event_id=question_event_id,
        question_text=str(payload["question_text"]),
        selection_key=selection_key,
        selected_label=str(payload["option_labels"].get(selection_key, selected_value)),
        selected_value=str(selected_value),
        thread_id=thread_id,
    )


def _selection_from_row(row: Row, key: str) -> InteractiveSelection | None:
    return _build_selection(
        _decode_prompt_payload(row["question_json"]),
        key,
        question_event_id=str(row["question_event_id"]),
        thread_id=decode_thread_id(str(row["thread_id"])),
    )


def _stored_selection_from_row(row: Row, key: str) -> _StoredSelection | None:
    selection = _selection_from_row(row, key)
    return None if selection is None else _StoredSelection(selection, str(row["revision_event_id"]))


def _stored_selection(
    transaction: Transaction,
    principal_id: str,
    source_event_id: str,
) -> _StoredSelection | None:
    """Return the immutable prompt snapshot stored for one source."""
    row = transaction.fetchone(
        """
        SELECT selected.question_event_id, selected.revision_event_id,
               selected.selection_key, question.question_json, visible.thread_id
        FROM interactive_selections AS selected
        JOIN interactive_questions AS question
          ON question.principal_id = selected.principal_id
         AND question.question_event_id = selected.question_event_id
         AND question.revision_event_id = selected.revision_event_id
        JOIN visible_messages AS visible
          ON visible.principal_id = question.principal_id
         AND visible.room_id = question.room_id
         AND visible.logical_event_id = question.question_event_id
        WHERE selected.principal_id = ? AND selected.source_event_id = ?
        """,
        (principal_id, source_event_id),
    )
    return None if row is None else _stored_selection_from_row(row, str(row["selection_key"]))


def stored_selection(transaction: Transaction, principal_id: str, source_event_id: str) -> InteractiveSelection | None:
    """Read the source's replayable selection, if it has not lost the revision."""
    stored = _stored_selection(transaction, principal_id, source_event_id)
    return None if stored is None else stored.selection


def stored_selection_revision(transaction: Transaction, principal_id: str, source_event_id: str) -> str | None:
    """Return the physical prompt event a replay source selected."""
    stored = _stored_selection(transaction, principal_id, source_event_id)
    return None if stored is None else stored.revision_event_id


def _snapshot_selection(
    transaction: Transaction,
    principal_id: str,
    source_event_id: str,
    stored: _StoredSelection,
) -> None:
    """Store one source-bound prompt revision snapshot."""
    transaction.execute(
        """
        INSERT INTO interactive_selections (
            principal_id, source_event_id, question_event_id,
            revision_event_id, selection_key
        ) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (principal_id, source_event_id) DO NOTHING
        """,
        (
            principal_id,
            source_event_id,
            stored.selection.question_event_id,
            stored.revision_event_id,
            stored.selection.selection_key,
        ),
    )


def source_candidate(event: InboundEvent) -> tuple[str | None, str] | None:
    """Parse the prompt target and selection key; a text answer has no specific target."""
    if event.event_class is not EventClass.ACTIONABLE or event.kind not in {EventKind.MESSAGE, EventKind.REACTION}:
        return None
    content = event.source.get("content")
    if not isinstance(content, dict):
        return None
    content = cast("dict[str, object]", content)
    if event.kind is EventKind.MESSAGE:
        body = content.get("body")
        digit = body.strip() if isinstance(body, str) else ""
        return (None, digit) if len(digit) == 1 and digit.isdigit() else None
    relation = content.get("m.relates_to")
    if not isinstance(relation, dict):
        return None
    relation = cast("dict[str, object]", relation)
    target = storable_matrix_id(relation.get("event_id"))
    key = relation.get("key")
    if relation.get("rel_type") == "m.annotation" and target is not None and isinstance(key, str):
        return target, key
    return None


def _snapshot_reaction_candidate(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    question_event_id: str,
    selection_key: str,
) -> None:
    """Snapshot one reaction's visible prompt, if any."""
    source = transaction.fetchone(
        """
        SELECT membership_epoch
        FROM journal_events
        WHERE principal_id = ? AND event_id = ? AND state = ?
        """,
        (principal_id, event.event_id, PENDING_STATE),
    )
    if source is None:
        return
    membership_epoch = int(source["membership_epoch"])
    question_row = _active_question_row(
        transaction,
        principal_id,
        room_id=event.room_id,
        question_event_id=question_event_id,
    )
    if (
        question_row is None
        or question_row["room_id"] != event.room_id
        or int(question_row["membership_epoch"]) != membership_epoch
    ):
        return
    stored = _stored_selection_from_row(question_row, selection_key)
    if stored is not None:
        _snapshot_selection(transaction, principal_id, event.event_id, stored)


_OPEN_TEXT_PROMPTS = f"""
    SELECT iq.principal_id, iq.question_event_id, iq.revision_event_id, iq.question_json,
           vm.thread_id, vm.membership_epoch
    {_VISIBLE_QUESTIONS}
    WHERE vm.room_id = ? AND vm.thread_id = ? AND iq.consumed_by_source_event_id IS NULL
"""
_OLDEST_TEXT_PROMPT_FIRST = " ORDER BY vm.revision_ts, iq.question_event_id/*bytes*/ "


def has_open_text_prompt(
    transaction: Transaction,
    *,
    room_id: str,
    thread_id: str | None,
    selection_key: str,
    source_event_id: str,
    eligible_principal_ids: tuple[str, ...],
) -> bool:
    """Check eligible owners' oldest prompts and snapshots, or any owner's completed selection."""
    placeholders = ", ".join("?" for _ in eligible_principal_ids) or "NULL"
    rows = transaction.fetchall(
        _OPEN_TEXT_PROMPTS  # noqa: S608 - only the placeholder count varies; IDs are bound
        + f" AND iq.principal_id IN ({placeholders}) "
        + """
        AND EXISTS (
            SELECT 1 FROM room_membership AS rm
            WHERE rm.principal_id = iq.principal_id AND rm.room_id = vm.room_id
              AND rm.membership_epoch = vm.membership_epoch AND rm.departure_fenced = 0
        )
        """
        + _OLDEST_TEXT_PROMPT_FIRST,
        (room_id, encode_thread_id(thread_id), *eligible_principal_ids),
    )
    seen: set[str] = set()
    for row in rows:
        principal = str(row["principal_id"])
        if principal not in seen and _selection_from_row(row, selection_key) is not None:
            return True
        seen.add(principal)
    # Check snapshots and consumption after open prompts: an owner can consume the question while the steward plans.
    # Authorized winners and losers stay answers even after their snapshots are settled.
    return (
        transaction.fetchone(
            f"""
        SELECT 1 FROM interactive_selections AS s
        JOIN interactive_questions AS q
          ON q.principal_id = s.principal_id
         AND q.question_event_id = s.question_event_id
         AND q.revision_event_id = s.revision_event_id
        WHERE s.source_event_id = ? AND q.room_id = ? AND q.consumed_by_source_event_id IS NULL
          AND s.principal_id IN ({placeholders})
        UNION ALL
        SELECT 1 FROM interactive_questions WHERE consumed_by_source_event_id = ? AND room_id = ?
        UNION ALL
        SELECT 1 FROM room_membership AS m JOIN journal_events AS source
          ON source.principal_id = m.principal_id AND source.room_id = m.room_id AND source.event_id = ?
        WHERE m.room_id = ? AND (
            source.semantic_consumer = ?
            OR (source.principal_id IN ({placeholders}) AND source.state = 'pending'
                AND source.lost_interactive_text = 1 AND source.semantic_consumer IS NULL
                AND m.membership_epoch = source.membership_epoch AND m.departure_fenced = 0)
        )
        LIMIT 1
        """,  # noqa: S608 - only the placeholder count varies; IDs are bound
            (
                source_event_id,
                room_id,
                *eligible_principal_ids,
                source_event_id,
                room_id,
                source_event_id,
                room_id,
                SemanticConsumer.INTERACTIVE_TEXT_LOST.value,
                *eligible_principal_ids,
            ),
        )
        is not None
    )


def oldest_open_text_prompt(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str | None,
    membership_epoch: int,
) -> Row | None:
    """Load the prompt a numeric answer would select in this membership."""
    return transaction.fetchone(
        _OPEN_TEXT_PROMPTS
        + " AND iq.principal_id = ? AND vm.membership_epoch = ? "
        + _OLDEST_TEXT_PROMPT_FIRST
        + "LIMIT 1",
        (room_id, encode_thread_id(thread_id), principal_id, membership_epoch),
    )


def _snapshot_text_candidate(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    selection_key: str,
    question_row: Row | None,
) -> None:
    """Snapshot one numeric answer's oldest prompt, if any."""
    if question_row is None or (stored := _stored_selection_from_row(question_row, selection_key)) is None:
        return
    source = transaction.fetchone(
        """
        SELECT 1 AS present
        FROM journal_events
        WHERE principal_id = ? AND event_id = ? AND state = ?
        """,
        (principal_id, event.event_id, PENDING_STATE),
    )
    if source is None:
        return
    _snapshot_selection(transaction, principal_id, event.event_id, stored)


def snapshot_source_candidate(
    transaction: Transaction,
    principal_id: str,
    event: InboundEvent,
    candidate: tuple[str | None, str],
    *,
    text_prompt: Row | None,
) -> None:
    """Freeze the visible prompt for an eligible source."""
    target, key = candidate
    if target is None:
        _snapshot_text_candidate(transaction, principal_id, event, key, text_prompt)
    else:
        _snapshot_reaction_candidate(transaction, principal_id, event, target, key)


def _source_row(transaction: Transaction, principal_id: str, source_event_id: str) -> Row | None:
    """Lock and return one still-pending source event."""
    return transaction.fetchone(
        """
        UPDATE journal_events
        SET state = state
        WHERE principal_id = ? AND event_id = ? AND state = ?
        RETURNING room_id, thread_id, kind, membership_epoch, semantic_consumer, lost_interactive_text
        """,
        (principal_id, source_event_id, PENDING_STATE),
    )


def _active_question_row(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    question_event_id: str,
) -> Row | None:
    """Lock one target and return its currently visible unconsumed prompt."""
    visible = transaction.fetchone(
        _LOCK_VISIBLE_MESSAGE + " RETURNING room_id, thread_id, revision_event_id, revision_ts, membership_epoch",
        (principal_id, room_id, question_event_id),
    )
    if visible is None:
        return None
    return transaction.fetchone(
        f"""
        SELECT iq.question_event_id, iq.revision_event_id, iq.question_json,
               vm.room_id, vm.thread_id, vm.membership_epoch, vm.revision_ts
        {_VISIBLE_QUESTIONS}
        WHERE iq.principal_id = ? AND iq.question_event_id = ?
          AND iq.consumed_by_source_event_id IS NULL
        """,
        (principal_id, question_event_id),
    )


def _claim_selection(
    transaction: Transaction,
    principal_id: str,
    *,
    source_event_id: str,
    expected_kind: EventKind,
    claimed_consumer: SemanticConsumer | None,
) -> TextAnswerClaimResult:
    """Atomically transfer one frozen selection to its still-current source."""
    lost_consumer = SemanticConsumer.INTERACTIVE_TEXT_LOST
    consumer_value = (claimed_consumer or lost_consumer).value
    candidate = transaction.fetchone(
        """
        SELECT room_id, kind, membership_epoch, semantic_consumer
        FROM journal_events
        WHERE principal_id = ? AND event_id = ? AND state = ?
        """,
        (principal_id, source_event_id, PENDING_STATE),
    )
    if (
        candidate is None
        or EventKind(candidate["kind"]) is not expected_kind
        or candidate["semantic_consumer"] not in (None, consumer_value)
    ):
        return None
    room_id = str(candidate["room_id"])
    membership_epoch = int(candidate["membership_epoch"])
    if not claim_membership_epoch(
        transaction,
        principal_id,
        room_id=room_id,
        expected_membership_epoch=membership_epoch,
    ):
        return None

    source = _source_row(transaction, principal_id, source_event_id)
    if (
        source is None
        or source["room_id"] != room_id
        or int(source["membership_epoch"]) != membership_epoch
        or EventKind(source["kind"]) is not expected_kind
        or source["semantic_consumer"] not in (None, consumer_value)
    ):
        return None
    if source["semantic_consumer"] == lost_consumer.value:
        return "lost"
    lost = expected_kind is EventKind.MESSAGE and bool(source["lost_interactive_text"])
    stored = None if lost else _stored_selection(transaction, principal_id, source_event_id)
    if not lost and (
        stored is None or not _consume_selection_revision(transaction, principal_id, source_event_id, stored)
    ):
        return None
    consumer = lost_consumer if lost else claimed_consumer
    if consumer is not None and source["semantic_consumer"] is None:
        transaction.execute(
            """
            UPDATE journal_events
            SET semantic_consumer = ?, lost_interactive_text = 0
            WHERE principal_id = ? AND event_id = ?
            """,
            (consumer.value, principal_id, source_event_id),
        )
    return "lost" if lost else None if stored is None else stored.selection


def claim_reaction(
    transaction: Transaction,
    principal_id: str,
    *,
    source_event_id: str,
) -> InteractiveSelection | None:
    """Atomically transfer one valid question selection to its reaction source."""
    result = _claim_selection(
        transaction,
        principal_id,
        source_event_id=source_event_id,
        expected_kind=EventKind.REACTION,
        claimed_consumer=SemanticConsumer.INTERACTIVE_REACTION,
    )
    assert result != "lost"
    return result


def claim_text(
    transaction: Transaction,
    principal_id: str,
    *,
    source_event_id: str,
) -> TextAnswerClaimResult:
    """Atomically claim the prompt selection frozen for one text source."""
    return _claim_selection(
        transaction,
        principal_id,
        source_event_id=source_event_id,
        expected_kind=EventKind.MESSAGE,
        claimed_consumer=None,
    )


class PluginAnswerLostError(Exception):
    """Roll back all writes when another source consumes the prompt."""


@dataclass(frozen=True, slots=True)
class QuestionOwner:
    """The prompt's candidate owner, with timestamps once its target message is projected."""

    principal_id: str
    room_id: str
    created_ts: int | None = None
    revision_ts: int | None = None
    revision_event_id: str | None = None


def question_owner(transaction: Transaction, *, question_event_id: str) -> QuestionOwner | None:
    """Find the owner candidate without checking options, consumption, or claimability."""
    owners = transaction.fetchall(
        f"""
        SELECT iq.principal_id, iq.room_id, vm.created_ts, vm.revision_ts, vm.revision_event_id
        {_VISIBLE_QUESTIONS}
        WHERE iq.question_event_id = ?
        LIMIT 2
        """,
        (question_event_id,),
    )
    if not owners:
        owners = outbox.pending_prompt_owners(transaction, target_event_id=question_event_id)
    if len(owners) > 1:
        msg = "Interactive question has ambiguous ownership"
        raise RuntimeError(msg)
    if not owners:
        return None
    (owner,) = owners
    return QuestionOwner(
        str(owner["principal_id"]),
        str(owner["room_id"]),
        int(owner["created_ts"]) if owner["created_ts"] is not None else None,
        int(owner["revision_ts"]) if owner["revision_ts"] is not None else None,
        storable_matrix_id(owner["revision_event_id"]),
    )


def _plugin_selection(
    payload: _ProjectedPromptPayload,
    option: int,
    *,
    question_event_id: str,
    thread_id: str | None,
) -> InteractiveSelection:
    selection = _build_selection(payload, str(option), question_event_id=question_event_id, thread_id=thread_id)
    if selection is not None:
        return selection
    msg = "Option does not match a choice on the current interactive question"
    raise ValueError(msg)


def _plugin_prompt_source(
    transaction: Transaction,
    principal_id: str,
    payload: _ProjectedPromptPayload,
    *,
    question_event_id: str,
    visible_content_json: object,
    room_id: str,
    epoch: int,
) -> str | None:
    if "source_event_id" in payload:
        source = storable_matrix_id(payload["source_event_id"])
    # LEGACY_COMPAT: Interactive question projections without a source anchor.
    # Legacy format: question_json omits source_event_id, which was stored only in the visible body.
    # Last legacy release: all releases before trusted-plugin answers; the new format includes source_event_id.
    # Handling: read the visible body's anchor or use the logical question for an unresolved but validated sidecar.
    # Coverage: tests/test_interactive_plugin_answers.py::test_answer_of_legacy_projected_prompt.
    elif visible_content_json is None:
        return question_event_id
    else:
        prompt = interactive_prompt_from_content(json.loads(str(visible_content_json)))
        source = None if prompt is None else prompt.source_event_id
    if (
        source is None
        or _prompt_membership_epoch(transaction, principal_id, room_id=room_id, source_event_id=source) != epoch
    ):
        return None
    return source


def _require_current_answer_projection(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    question_event_id: str,
    epoch: int,
    visible_revision: object,
    expected_revision: str,
    proven_recovery: RoomHistoryRecovery | None,
) -> None:
    from .journal import room_history_recovery  # noqa: PLC0415 - journal imports the prompt projector

    recovery = room_history_recovery(transaction, principal_id, room_id)
    pending_delivery = outbox.has_attempted_unacknowledged_prompt_delivery(
        transaction,
        principal_id,
        room_id=room_id,
        membership_epoch=epoch,
        target_event_id=question_event_id,
        allow_unbound_create=False,
    )
    unproven = recovery is not None and recovery != proven_recovery
    needs_repair = recovery is not None and recovery.state is HistoryRecoveryState.REPAIRABLE
    if unproven and (
        visible_revision == expected_revision or (needs_repair and (visible_revision or pending_delivery))
    ):
        msg = "Interactive question room history recovery is pending"
        raise RuntimeError(msg)
    if pending_delivery:
        msg = "Matrix prompt delivery projection is pending"
        raise DeliveryProjectionPendingError(msg, room_id=room_id)


def claim_plugin_answer(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    question_event_id: str,
    revision_event_id: str,
    option: int,
    receipt_encryption: bool | None,
    physical_sender: str,
    run_requester_id: str,
    contact_owner_id: str | None,
    allows_timestamp: Callable[[int], bool] | None = None,
    proven_recovery: RoomHistoryRecovery | None = None,
) -> PluginAnswerClaimResult:
    """Consume the current question and persist a replayable selection in the same transaction."""
    # Acknowledgement, projection and departure lock membership first. Keep that order on Postgres.
    epoch = claim_active_membership_epoch(transaction, principal_id, room_id=room_id)
    if epoch is None:
        msg = "Interactive question room membership has ended"
        raise RuntimeError(msg)
    visible = transaction.fetchone(
        _LOCK_VISIBLE_MESSAGE + " RETURNING revision_event_id, content_json, thread_id, membership_epoch, "
        "created_ts, revision_ts",
        (principal_id, room_id, question_event_id),
    )
    if visible is not None and int(visible["membership_epoch"]) != epoch:
        visible = None
    # A pending delivery can acquire a visible projection since ownership was read.
    if (
        visible is not None
        and allows_timestamp is not None
        and not (allows_timestamp(int(visible["created_ts"])) and allows_timestamp(int(visible["revision_ts"])))
    ):
        return "not_found"
    _require_current_answer_projection(
        transaction,
        principal_id,
        room_id=room_id,
        question_event_id=question_event_id,
        epoch=epoch,
        visible_revision=visible["revision_event_id"] if visible is not None else None,
        expected_revision=revision_event_id,
        proven_recovery=proven_recovery,
    )
    if visible is None or visible["revision_event_id"] != revision_event_id:
        return "not_found"
    row = transaction.fetchone(
        """
        SELECT question_json, consumed_by_source_event_id
        FROM interactive_questions
        WHERE principal_id = ? AND question_event_id = ? AND revision_event_id = ?
        """,
        (principal_id, question_event_id, revision_event_id),
    )
    if row is None:
        return "not_found"
    payload = _decode_prompt_payload(row["question_json"])
    prompt_source_event_id = _plugin_prompt_source(
        transaction,
        principal_id,
        payload,
        question_event_id=question_event_id,
        visible_content_json=visible["content_json"],
        room_id=room_id,
        epoch=epoch,
    )
    if prompt_source_event_id is None:
        return "not_found"
    if row["consumed_by_source_event_id"] is not None:
        return "already_answered"

    selection = _plugin_selection(
        payload,
        option,
        question_event_id=question_event_id,
        thread_id=decode_thread_id(str(visible["thread_id"])),
    )
    source_event_id = f"interactive-answer:{uuid4().hex}"
    source = {
        "room_id": room_id,
        "physical_sender": physical_sender,
        "run_requester_id": run_requester_id,
        "contact_owner_id": contact_owner_id,
        "creator_agent": agent_of_principal(principal_id),
        "prompt_source_event_id": prompt_source_event_id,
    }
    transaction.execute(
        """
        INSERT INTO journal_events (
            principal_id, event_id, room_id, thread_id, kind, sender,
            origin_server_ts, source_json, membership_epoch, state
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            principal_id,
            source_event_id,
            room_id,
            encode_thread_id(selection.thread_id),
            EventKind.INTERACTIVE_ANSWER.value,
            physical_sender,
            int(time.time() * 1000),
            json.dumps(source, ensure_ascii=True, separators=(",", ":")),
            epoch,
            PENDING_STATE,
        ),
    )
    stored = _StoredSelection(selection, revision_event_id)
    _snapshot_selection(transaction, principal_id, source_event_id, stored)
    if not _consume_selection_revision(transaction, principal_id, source_event_id, stored):
        raise PluginAnswerLostError
    if (
        receipt_encryption is not None
        and outbox.enqueue(
            transaction,
            principal_id,
            delivery_id=interactive_answer_delivery_id(revision_event_id),
            stage=WriteStage.FINAL,
            event_type=INTERACTIVE_ANSWER_EVENT_TYPE,
            room_id=room_id,
            membership_epoch=epoch,
            thread_id=selection.thread_id,
            edits_event_id=None,
            result={"require_encryption": receipt_encryption},
            payload={
                "version": 1,
                "m.relates_to": {"rel_type": "m.reference", "event_id": question_event_id},
                "revision_event_id": revision_event_id,
                "selection_key": selection.selection_key,
                "answerer_user_id": physical_sender,
                SUPPRESS_PUSH_KEY: True,
            },
        )
        is None
    ):
        msg = "Interactive answer receipt could not be recorded for this membership"
        raise RuntimeError(msg)
    return selection

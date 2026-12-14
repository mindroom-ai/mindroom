"""Per-source answer evidence owned by a completed reply span."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .identity import agent_of_principal
from .room_claims import COMMAND_CLAIM_PURPOSE

if TYPE_CHECKING:
    from mindroom.reply_lifecycle import Reply, Span
    from mindroom.response_sources import EligiblePrompt

    from .backend import Transaction

__all__ = ["has_newer_answered_thread_prompt", "record_answered_prompts"]


def record_answered_prompts(
    transaction: Transaction,
    principal_id: str,
    reply: Reply,
    span: Span,
    prompts: tuple[EligiblePrompt, ...],
) -> None:
    """Keep only certified logical sources with receipts consistent with the locked reply's membership."""
    if reply.thread_id is None:
        return
    for prompt in prompts:
        if prompt.logical_event_id not in span.sources.logical_source_event_ids:
            continue
        routed = prompt.logical_event_id != prompt.authored_event_id
        if routed and (
            span.sources.logical_source_event_ids != (prompt.logical_event_id,)
            or span.sources.discovery_event_ids != (prompt.authored_event_id,)
        ):
            continue
        # Look up an original across this principal before checking its room/epoch. A stale receipt
        # must not masquerade as an original only discovered through history hydration.
        transaction.execute(
            """
            INSERT INTO reply_answered_prompts (
                principal_id, span_id, logical_event_id, authored_event_id, revision_event_id,
                room_id, thread_id, membership_epoch, requester_id, speaker, authored_ts,
                logical_receipt_order, original_receipt_order
            )
            SELECT e.principal_id, ?, e.event_id, v.logical_event_id, v.revision_event_id,
                   e.room_id, ?, e.membership_epoch, ?, ?, v.created_ts, e.receipt_order,
                   CASE WHEN e.event_id <> v.logical_event_id THEN o.receipt_order END
            FROM journal_events AS e
            JOIN visible_messages AS v ON v.principal_id = e.principal_id AND v.room_id = e.room_id
              AND v.membership_epoch = e.membership_epoch AND v.logical_event_id = ?
            LEFT JOIN journal_events AS o ON o.principal_id = v.principal_id AND o.event_id = v.logical_event_id
            WHERE e.principal_id = ? AND e.room_id = ? AND e.membership_epoch = ? AND e.event_id = ?
              AND v.revision_event_id = ? AND v.created_ts = ? AND v.content_json IS NOT NULL
              AND ((e.event_id = v.logical_event_id AND e.kind IN ('message', 'media'))
                OR (e.event_id <> v.logical_event_id AND e.kind = 'route'))
              AND (o.event_id IS NULL OR (o.room_id = e.room_id AND o.membership_epoch = e.membership_epoch
                AND o.origin_server_ts = v.created_ts AND o.sender = v.sender AND o.kind IN ('message', 'media')))
              AND NOT EXISTS (
                SELECT 1 FROM room_event_claims AS claim
                WHERE claim.room_id = e.room_id AND claim.purpose = ?
                  AND claim.event_id IN (e.event_id, v.logical_event_id, v.revision_event_id)
              )
            ON CONFLICT (principal_id, span_id, logical_event_id) DO NOTHING
            """,
            (
                span.span_id,
                reply.thread_id,
                prompt.requester_id,
                prompt.speaker,
                prompt.authored_event_id,
                principal_id,
                reply.room_id,
                reply.membership_epoch,
                prompt.logical_event_id,
                prompt.revision_event_id,
                prompt.authored_ts,
                COMMAND_CLAIM_PURPOSE,
            ),
        )


def has_newer_answered_thread_prompt(
    transaction: Transaction,
    principal_id: str,
    *,
    room_id: str,
    thread_id: str,
    requester_id: str,
    speaker: str | None,
    after_origin_server_ts: int,
    source_event_ids: tuple[str, ...],
    discovery_event_ids: tuple[str, ...] = (),
) -> bool:
    """Prove a newer, acknowledged answer to a still-current prompt in one snapshot."""
    required = tuple(dict.fromkeys(source_event_ids))
    if not required:
        return False
    optional = tuple(dict.fromkeys(event_id for event_id in discovery_event_ids if event_id not in required))
    values = ", ".join(["(?, 1)"] * len(required) + ["(?, 0)"] * len(optional))
    speaker_clause, speaker_params = ("IS NULL", ()) if speaker is None else ("= ?", (speaker,))
    # Absent membership is epoch zero; a departure fence proves nothing (as in current_active_membership_epoch).
    # Keep the equality prefix of the lookup index for both speaker forms, then seek by receipt order.
    row = transaction.fetchone(
        f"""
        WITH source_ids(event_id, mandatory) AS (VALUES {values}), candidate AS (
            SELECT COALESCE(m.membership_epoch, 0) AS membership_epoch, MAX(e.receipt_order) AS receipt_order
            FROM journal_events AS e
            JOIN source_ids AS i ON i.event_id = e.event_id
            LEFT JOIN room_membership AS m ON m.principal_id = e.principal_id AND m.room_id = e.room_id
            WHERE e.principal_id = ? AND e.room_id = ? AND COALESCE(m.departure_fenced, 0) = 0
              AND e.membership_epoch = COALESCE(m.membership_epoch, 0)
            GROUP BY COALESCE(m.membership_epoch, 0)
            HAVING COUNT(*) FILTER (WHERE i.mandatory = 1) = ?
        )
        SELECT EXISTS (
            SELECT 1 FROM candidate AS c
            CROSS JOIN reply_answered_prompts AS p
            CROSS JOIN reply_spans AS s
            JOIN reply_messages AS r ON r.principal_id = s.principal_id AND r.reply_id = s.reply_id
              AND r.state = 'completed'
            JOIN matrix_delivery_outbox AS d ON d.principal_id = s.principal_id AND d.delivery_id = s.delivery_id
              AND d.span_id = s.span_id AND d.stage = 'final' AND d.retired = 0
              AND d.acknowledged_event_id IS NOT NULL AND d.membership_epoch = c.membership_epoch
            JOIN visible_messages AS v ON v.principal_id = p.principal_id AND v.room_id = p.room_id
              AND v.logical_event_id = p.authored_event_id AND v.revision_event_id = p.revision_event_id
              AND v.membership_epoch = c.membership_epoch AND v.content_json IS NOT NULL
            WHERE p.principal_id = ? AND p.room_id = ? AND p.thread_id = ? AND p.membership_epoch = c.membership_epoch
              AND p.requester_id = ? AND p.speaker {speaker_clause} AND p.logical_receipt_order > c.receipt_order
              AND (p.original_receipt_order IS NULL OR p.original_receipt_order > c.receipt_order)
              AND p.authored_ts > ?
              AND s.principal_id = p.principal_id AND s.span_id = p.span_id AND s.outcome = 'completed'
              AND NOT EXISTS (
                SELECT 1 FROM source_ids WHERE event_id IN (p.logical_event_id, p.authored_event_id, p.revision_event_id)
              )
              AND NOT EXISTS (
                SELECT 1 FROM event_redactions AS redaction WHERE redaction.agent_name = ? AND redaction.room_id = p.room_id
                  AND redaction.event_id IN (
                    p.logical_event_id, p.authored_event_id, p.revision_event_id, d.acknowledged_event_id, r.event_id
                  )
              )
        ) AS found
        """,  # noqa: S608 - generated placeholders and fixed SQL variants
        (
            *required,
            *optional,
            principal_id,
            room_id,
            len(required),
            principal_id,
            room_id,
            thread_id,
            requester_id,
            *speaker_params,
            after_origin_server_ts,
            agent_of_principal(principal_id),
        ),
    )
    return row is not None and bool(row["found"])

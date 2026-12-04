"""Leaf identity helpers shared by every event-journal boundary.

These are the encode/decode rules that primary keys depend on, kept free of
storage and Matrix runtime imports so both backends and the pure reducer can use them.
"""

from __future__ import annotations

import uuid

from mindroom.matrix_identifiers import storable_matrix_id

__all__ = [
    "agent_of_principal",
    "decode_thread_id",
    "delivery_transaction_id",
    "encode_thread_id",
    "journal_principal_id",
    "matrix_user_of_principal",
]

_UNTHREADED_STORAGE_VALUE = ""

# Stable namespace for deterministic Matrix transaction IDs. Changing it would
# make every unacknowledged delivery retry look like a new message to the
# homeserver, so it is frozen.
_TRANSACTION_NAMESPACE = uuid.UUID("6f2a0e1c-6a7e-5f39-9a5b-2c0d3e4f5a6b")


def encode_thread_id(thread_id: str | None) -> str:
    """Return the single canonical storage value for a conversation thread.

    Typed APIs represent an unthreaded conversation as ``None``, but durable
    tables store ``NOT NULL`` text so primary keys and uniqueness constraints
    never depend on nullable equality, which SQLite and PostgreSQL disagree
    about.
    """
    if thread_id is None:
        return _UNTHREADED_STORAGE_VALUE
    if thread_id == _UNTHREADED_STORAGE_VALUE:
        msg = "The empty string is reserved for the unthreaded conversation"
        raise ValueError(msg)
    if storable_matrix_id(thread_id) is None:
        msg = "A thread ID must be storable text"
        raise ValueError(msg)
    return thread_id


# LEGACY_COMPAT: The journal accepted invalid thread IDs from Matrix.
# Legacy format: A stored thread ID can be overlong or, on SQLite, contain a NUL from an unvalidated Matrix relation.
# Last legacy release: Unversioned external input; no distinct durable format.
# Handling: Treat unstorable thread IDs as room-level on read and redelivery.
# Coverage: tests/test_durable_ingestion_admission.py::test_redelivery_matches_a_legacy_sqlite_thread_id.
def decode_thread_id(stored_thread_id: str) -> str | None:
    """Return the typed thread identity for one stored value."""
    return storable_matrix_id(stored_thread_id)


def journal_principal_id(agent_name: str, matrix_user_id: str) -> str:
    """Return the journal principal of one Matrix login of an agent: ``agent@mxid``, as agent names hold no ``@``."""
    return f"{agent_name}@{matrix_user_id}"


def agent_of_principal(principal_id: str) -> str:
    """Return the agent a journal principal belongs to."""
    return principal_id.partition("@")[0]


def matrix_user_of_principal(principal_id: str) -> str:
    """Return the Matrix login a journal principal belongs to."""
    return principal_id.partition("@")[2]


def delivery_transaction_id(principal_id: str, delivery_id: str, stage: str) -> str:
    """Return the deterministic Matrix transaction ID for one delivery stage.

    Derived rather than random so that a retry after a crash reuses the exact
    transaction the homeserver may already have accepted, which is what makes
    redelivery idempotent.

    Deliberately not varied by membership epoch. A rejoin does not undo a send:
    if the homeserver accepted the message it is still in the room, so the only
    convergent thing a retry can do is present the same transaction again and
    collapse back onto the same event. Deriving a fresh identity per epoch
    would post the answer a second time instead.
    """
    if not principal_id or not delivery_id or not stage:
        msg = "A delivery transaction requires a principal, delivery, and stage"
        raise ValueError(msg)
    name = f"{principal_id}:{delivery_id}:{stage}"
    return f"mindroom-{uuid.uuid5(_TRANSACTION_NAMESPACE, name)}"

"""Run rows to run records and back.

A run's stored dict (``record.to_dict()``) spreads over its ``*_log_runs`` row (``run_columns``), one message row per
message, and one tool row per tool execution; ``run_record`` joins them again. The JSON keys are the ones
``mindroom.llm.runs`` reads and writes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mindroom.llm.runs import PROVIDER_CALLS_INCOMPLETE, RunRecord, TeamRunRecord, decode_provider_calls
from mindroom.llm.usage import Decoded
from mindroom.run_metadata_keys import (
    MATRIX_EVENT_ID_METADATA_KEY,
    MATRIX_RESPONSE_EVENT_ID_METADATA_KEY,
    MATRIX_SEEN_EVENT_IDS_METADATA_KEY,
    MATRIX_SOURCE_EVENT_IDS_METADATA_KEY,
    MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY,
    MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import SessionKind

# The keys of a stored run dict that a run row holds in columns of their own, or in rows of other tables:
# messages and tool executions in tables of their own, and a paused team run's members in their own run rows.
_NOT_IN_RECORD = frozenset(
    {
        "run_id",
        "session_id",
        "parent_run_id",
        "status",
        "messages",
        "tools",
        "metadata",
        "member_responses",
    },
)


# Escaped backslashes match first, so no escape starts inside one; surrogate pairs, which ``json.dumps`` writes for every
# character beyond the Basic Multilingual Plane, match before a lone surrogate's escape.
_SURROGATE_ESCAPES = re.compile(
    r"\\\\|\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[dD][89a-fA-F][0-9a-fA-F]{2}",
)
# Text without this holds no surrogate escape, so it skips the substitution.
_SURROGATE_ESCAPE_START = re.compile(r"\\u[dD]")


def decode_json(text: str | bytes | bytearray) -> object:
    """Decode JSON text worker code may have written, with each lone surrogate in it read as a replacement character.

    A lone surrogate decodes to a string SQLite cannot store, so writing it would fail the conversion. Bytes that are not
    text in their encoding read as replacement characters too.
    """
    if not isinstance(text, str):
        text = bytes(text).decode(json.detect_encoding(text), "replace")
    if _SURROGATE_ESCAPE_START.search(text):
        text = _SURROGATE_ESCAPES.sub(_kept_or_replaced, text)
    return json.loads(text)


def decoded_mapping(raw_value: object) -> dict[str, Any] | None:
    """Return a stored JSON object column, or None when it is null, unreadable, or not an object.

    An odd row therefore never fails a load or a conversion; JSON nested too deep to decode is unreadable too.
    """
    if not isinstance(raw_value, (str, bytes, bytearray)):
        return None
    try:
        value = decode_json(raw_value)
    except (RecursionError, ValueError):
        return None
    return cast("dict[str, Any]", value) if isinstance(value, dict) else None


def _kept_or_replaced(match: re.Match[str]) -> str:
    """Keep an escaped backslash or a surrogate pair, and replace a lone surrogate's escape."""
    return "\\ufffd" if len(match.group()) == len("\\ud800") else match.group()


@dataclass(frozen=True, slots=True)
class RunColumns:
    """The columns of a run row that its stored dict fills, the ids, the messages, and the tool executions aside.

    ``record`` is the JSON of every other key. ``metadata`` is JSON, or None when the record has none, so ``{}`` stays
    distinct from none; ``has_tools`` does the same for the tool list, whose entries are rows of their own. The row's
    ``requirements`` column, which earlier releases filled, is left NULL (``legacy_run_requirements``).
    """

    kind: SessionKind
    scope_key: str
    status: str
    has_tools: bool
    record: str
    metadata: str | None


def run_columns(data: Mapping[str, Any], kind: SessionKind) -> RunColumns:
    """Return the run-row columns of ``data``, a ``kind`` run's stored dict (``record.to_dict()``).

    ``scope_key`` is the run's ``HistoryScope.key``, ``agent:<agent_id>`` or ``team:<team_id>``; a run without its
    agent or team id gets a key no scope has.
    """
    owner = data.get("team_id" if kind == "team" else "agent_id")
    return RunColumns(
        kind=kind,
        scope_key=f"{kind}:{owner or ''}",
        status=data["status"],
        has_tools=data.get("tools") is not None,
        record=json.dumps({key: value for key, value in data.items() if key not in _NOT_IN_RECORD}),
        metadata=_encoded(data.get("metadata")),
    )


def run_record(
    run_id: str,
    session_id: str,
    parent_run_id: str | None,
    columns: RunColumns,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> Decoded[AnyRunRecord]:
    """Decode a run row, its messages' stored dicts in replay order, and its tool executions' in order, into its record.

    The row's ids win over any the record JSON holds. A team run decodes without ``member_responses``; the store
    fills them from the member rows.
    """
    metadata = _decoded(columns.metadata)
    data = {
        **json.loads(columns.record),
        "run_id": run_id,
        "session_id": session_id,
        "parent_run_id": parent_run_id,
        "status": columns.status,
        "messages": messages,
        "tools": tools if columns.has_tools else None,
        "metadata": metadata,
    }
    calls = decode_provider_calls(data)
    if not calls.complete:
        # A later resume or interruption can rewrite the sanitized record; it cannot restore lost evidence.
        data["metadata"] = {**(metadata if isinstance(metadata, dict) else {}), PROVIDER_CALLS_INCOMPLETE: True}
    cls = TeamRunRecord if columns.kind == "team" else RunRecord
    return Decoded(cls.from_dict(data, calls=calls.value), calls.complete)


def _encoded(value: object) -> str | None:
    return None if value is None else json.dumps(value)


def _decoded(text: str | None) -> object:
    return None if text is None else json.loads(text)


def run_kind(run: AnyRunRecord) -> SessionKind:
    """Return the ``kind`` of ``run``'s row."""
    return "team" if isinstance(run, TeamRunRecord) else "agent"


def source_event_ids(metadata: object) -> set[str]:
    """Return the Matrix event ids a run answered, from its metadata."""
    if not isinstance(metadata, dict):
        return set()
    metadata = cast("dict[str, Any]", metadata)
    event_ids: set[str] = set()
    event_id = metadata.get(MATRIX_EVENT_ID_METADATA_KEY)
    if isinstance(event_id, str) and event_id:
        event_ids.add(event_id)
    for key in (MATRIX_SOURCE_EVENT_IDS_METADATA_KEY, MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY):
        raw_ids = metadata.get(key)
        if isinstance(raw_ids, list):
            event_ids.update(candidate for candidate in raw_ids if isinstance(candidate, str) and candidate)
    return event_ids


def seen_event_ids(metadata: object) -> set[str]:
    """Return the Matrix event ids a run already represents, from its metadata."""
    if not isinstance(metadata, dict):
        return set()
    metadata = cast("dict[str, Any]", metadata)
    event_ids: set[str] = set()
    raw_seen_ids = metadata.get(MATRIX_SEEN_EVENT_IDS_METADATA_KEY)
    if isinstance(raw_seen_ids, list):
        event_ids.update(event_id for event_id in raw_seen_ids if isinstance(event_id, str) and event_id)
    raw_revisions = metadata.get(MATRIX_SOURCE_EVENT_REVISIONS_METADATA_KEY)
    if isinstance(raw_revisions, dict):
        event_ids.update(
            revision[1]
            for revision in raw_revisions.values()
            if isinstance(revision, list | tuple) and len(revision) == 2 and isinstance(revision[1], str)
        )
    response_event_id = metadata.get(MATRIX_RESPONSE_EVENT_ID_METADATA_KEY)
    if isinstance(response_event_id, str) and response_event_id:
        event_ids.add(response_event_id)
    return event_ids


def summary_event_sets(run_metadata: Sequence[object]) -> tuple[set[str], set[str]]:
    """Return the ``event_ids`` and ``seen_event_ids`` a summary row keeps of the runs whose metadata it is given.

    ``event_ids``, which redactions match, hold what the runs answered and represent; ``seen_event_ids`` only what they
    represent.
    """
    seen = set().union(*map(seen_event_ids, run_metadata))
    return seen.union(*map(source_event_ids, run_metadata)), seen


__all__ = [
    "RunColumns",
    "decode_json",
    "decoded_mapping",
    "run_columns",
    "run_kind",
    "run_record",
    "seen_event_ids",
    "source_event_ids",
    "summary_event_sets",
]

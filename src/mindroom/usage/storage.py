"""Content-free usage snapshots, independent of conversation run retention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast, get_args

from mindroom.history.types import HistoryScope
from mindroom.llm.message_meta import InvalidStamp, ModelProvenance
from mindroom.llm.runs import PROVIDER_CALLS_INCOMPLETE, RunRecord, TeamRunRecord
from mindroom.llm.usage import TOKEN_FIELDS, RequestUsage, TokenCounts

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import HelperUsage, RunMetrics

__all__ = [
    "COMPACTED_REQUESTS_METADATA_KEY",
    "SYSTEM_USAGE_ENTITY",
    "SYSTEM_USAGE_OWNER",
    "SYSTEM_USAGE_STORAGE_NAME",
    "USAGE_KINDS",
    "IndependentUsageKind",
    "UsageKind",
    "carry_request_usage",
    "helper_usage_snapshot",
    "project_model_entry",
    "project_token_counters",
    "run_usage_snapshot",
    "stored_token_counts",
]

# Run metadata key holding projected usage for requests whose messages were folded or discarded.
COMPACTED_REQUESTS_METADATA_KEY = "mindroom_compacted_requests"

type IndependentUsageKind = Literal[
    "call_transcript",
    "claude_agent",
    "compaction_summary",
    "composer_edit",
    "memory_auto_flush",
    "memory_extraction",
    "knowledge_chunk_context",
    "knowledge_graph",
    "listening",
    "live_voice",
    "realtime_voice",
    "skill_learning",
    "routing",
    "room_topic",
    "team_mode",
    "thread_summary",
    "voice_dictation",
    "voice_normalization",
    "voice_transcription",
]
# LEGACY_COMPAT: Historical `dynamic_workflow` helper usage rows in existing SQLite databases.
# Legacy format: Pre-removal Dynamic Workflow participant turns wrote usage rows with `"kind": "dynamic_workflow"`.
# Last legacy release: v2026.11.590; replacement: unreleased; the Dynamic Workflows engine was removed.
# Handling: Keep `"dynamic_workflow"` outside `IndependentUsageKind` so nothing new writes it, while including it in
#   `_LEGACY_USAGE_KINDS`, `UsageKind`, and `USAGE_KINDS` so historical rows keep counting in usage reports and budgets.
# Coverage: tests/test_usage_storage.py::test_legacy_dynamic_workflow_usage_row_is_preserved.
# LEGACY_COMPAT: Historical `schedule_parse` helper usage rows in `system.db`.
# Legacy format: Usage rows with `kind == "schedule_parse"` written by the removed natural-language schedule parser.
# Last legacy release: v2026.11.574; replacement: unreleased; structured scheduler tool calls parse no model prompt.
# Handling: Keep `schedule_parse` in `_LEGACY_USAGE_KINDS`, `UsageKind`, and `USAGE_KINDS` so historical `system.db`
#   rows still read and aggregate cleanly, while removing it from `IndependentUsageKind` so no new writer can emit it.
# Coverage: tests/test_usage_stats_storage.py::test_retired_schedule_parse_usage_rows_still_read_and_aggregate.
_LEGACY_USAGE_KINDS: frozenset[str] = frozenset({"dynamic_workflow", "schedule_parse"})
# ``pre_ledger`` is the row holding the usage a session's stored totals counted beyond its run rows when this ledger
# replaced them (``session_storage.legacy_usage_totals``): part of the session's totals, with no date or requester.
type UsageKind = Literal["run", "pre_ledger", "dynamic_workflow", "schedule_parse"] | IndependentUsageKind
USAGE_KINDS: frozenset[str] = frozenset(
    {"run", "pre_ledger", *_LEGACY_USAGE_KINDS, *get_args(IndependentUsageKind.__value__)},
)

SYSTEM_USAGE_ENTITY = "system:internal"
SYSTEM_USAGE_STORAGE_NAME = "system"
# The owner the system usage database records: the internal entity, as an agent.
SYSTEM_USAGE_OWNER = HistoryScope(kind="agent", scope_id=SYSTEM_USAGE_ENTITY)


def run_usage_snapshot(record: AnyRunRecord, *, kind: IndependentUsageKind | None = None) -> dict[str, object]:
    """Return the ledger snapshot of ``record``'s usage, without the times of the save that records it.

    It keeps the run's attribution, its requester, its token counters in total and per model, and its requests: those
    carried out of replay, then those its messages answered (``_message_request_snapshot``),
    plus observed provider attempts, never conversation content. A run resumed from a row worker code wrote can hold
    values of any shape: an attribution value that is not a scalar is left out, and a parent or a counter of another
    shape becomes ``False`` for the reporter (``project_token_counters``). ``kind`` records the run as that helper,
    as a turn no requester asked for is, instead of as a conversation's run.
    """
    team_id = record.team_id if isinstance(record, TeamRunRecord) else None
    attribution = {
        "run_id": record.run_id,
        "parent_run_id": record.parent_run_id,
        "team_id": team_id,
        "user_id": record.user_id,
        "model_provider": record.model_provider,
        "model": record.model,
    }
    snapshot: dict[str, object] = {
        key: value for key, value in attribution.items() if isinstance(value, (str, int, float))
    }
    if record.parent_run_id is not None and "parent_run_id" not in snapshot:
        snapshot["parent_run_id"] = False
    metadata = record.metadata if isinstance(record.metadata, dict) else {}
    requester = metadata.get("requester_id")
    usage_metadata: dict[str, object] = {"requester_id": requester} if isinstance(requester, str) else {}
    if metadata.get(PROVIDER_CALLS_INCOMPLETE) is True:
        usage_metadata[PROVIDER_CALLS_INCOMPLETE] = True
    if usage_metadata:
        snapshot["metadata"] = usage_metadata
    snapshot["metrics"] = {} if record.metrics is None else _project_run_metrics(record.metrics)
    snapshot["requests"] = _run_request_snapshots(record)
    if record.provider_calls:
        snapshot["provider_calls"] = [call.to_dict() for call in record.provider_calls]
    if kind is not None:
        snapshot["kind"] = kind
    return snapshot


def _run_request_snapshots(record: AnyRunRecord) -> list[dict[str, object]]:
    """Project carried and retained requests alike for conversation and helper runs."""
    return [
        *_carried_requests(record),
        *(request for message in record.messages if (request := _message_request_snapshot(message)) is not None),
    ]


def _message_request_snapshot(message: Message) -> dict[str, object] | None:
    """Project the usage of a request this run answered, not history or the sum of a retried request's attempts.

    A provenance stamp of another shape, as a row worker code wrote can hold, stays visible to the reporter as invalid
    attribution (``False``), apart from a message stored before stamps existed, whose model the report infers.
    """
    if message.role != "assistant" or message.from_history or message.meta.aggregate_usage:
        return None
    model = message.meta.model
    snapshot = _project_request(
        RequestUsage(
            created_at=message.created_at,
            metrics=message.metrics,
            model=model if isinstance(model, ModelProvenance) else None,
        ),
    )
    if snapshot is not None and isinstance(model, InvalidStamp):
        snapshot["model"] = snapshot["model_provider"] = False
    return snapshot


def _carried_requests(record: AnyRunRecord) -> list[dict[str, object]]:
    """Return the usage carried out of replay, minus any message the run still saves.

    A reply that failed after a compaction can still hold some folded messages, which already count.
    """
    metadata = record.metadata if isinstance(record.metadata, dict) else {}
    carried = metadata.get(COMPACTED_REQUESTS_METADATA_KEY)
    if not isinstance(carried, list):
        return []
    saved = {message.id for message in record.messages}
    requests: list[dict[str, object]] = []
    for item in carried:
        if not isinstance(item, dict):
            continue
        entry = cast("dict[str, object]", item)
        if entry.get("message_id") not in saved:
            requests.append({key: value for key, value in entry.items() if key != "message_id"})
    return requests


def carry_request_usage(record: AnyRunRecord, dropped: Sequence[Message]) -> None:
    """Keep usage for requests whose messages are compacted or discarded.

    Each request keeps its message id, so a run that still saves that message (a reply that failed afterwards) is not
    counted twice.
    """
    requests = [
        {**request, "message_id": message.id}
        for message in dropped
        if (request := _message_request_snapshot(message)) is not None
    ]
    if not requests:
        return
    metadata = dict(record.metadata or {})
    carried = metadata.get(COMPACTED_REQUESTS_METADATA_KEY)
    metadata[COMPACTED_REQUESTS_METADATA_KEY] = [*(carried if isinstance(carried, list) else []), *requests]
    record.metadata = metadata


def helper_usage_snapshot(
    usage: HelperUsage | RunRecord,
    *,
    usage_id: str,
    kind: IndependentUsageKind,
    requester_id: str | None,
) -> dict[str, object]:
    """Return the snapshot of helper usage recorded as ``usage_id`` for ``requester_id``, with a run snapshot's keys.

    Whole helper runs use the conversation ledger's request projection, including carried usage.
    A model or provider left unknown is omitted, and a request that reported no counters is not listed.
    """
    if isinstance(usage, RunRecord):
        provider, voice, requests = usage.model_provider, None, _run_request_snapshots(usage)
    else:
        provider, voice = usage.provider, usage.voice
        requests = (
            None
            if voice is not None
            else [request for request in map(_project_request, usage.requests) if request is not None]
        )
    snapshot: dict[str, object] = {"run_id": usage_id, "parent_run_id": None, "team_id": None, "user_id": requester_id}
    if provider is not None:
        snapshot["model_provider"] = provider
    if usage.model is not None:
        snapshot["model"] = usage.model
    snapshot["created_at"] = usage.created_at
    if voice is not None:
        snapshot["voice_seconds"] = voice.seconds
        snapshot["voice_finalized"] = voice.finalized
    snapshot["metrics"] = {} if usage.metrics is None else _project_run_metrics(usage.metrics)
    if requests is not None:
        snapshot["requests"] = requests
    if usage.provider_calls:
        snapshot["provider_calls"] = [call.to_dict() for call in usage.provider_calls]
    snapshot["kind"] = kind
    return snapshot


def _project_request(request: RequestUsage) -> dict[str, object] | None:
    if not request.metrics.reported:
        return None
    projected: dict[str, object] = {
        "created_at": request.created_at,
        "metrics": project_token_counters(request.metrics.to_dict()),
    }
    if request.model is not None:
        projected["model"] = request.model.model_id
        projected["model_provider"] = request.model.provider
    return projected


def _project_run_metrics(metrics: RunMetrics) -> dict[str, object]:
    selected = project_token_counters(metrics.to_dict())
    if metrics.details:
        selected["details"] = {
            "model": [
                project_model_entry(entry.to_dict()) for entries in metrics.details.values() for entry in entries
            ],
        }
    return selected


def project_model_entry(entry: Mapping[str, object]) -> dict[str, object]:
    """Return a stored model entry's token counters as ``project_token_counters`` does, and its string model names."""
    model = project_token_counters(entry)
    for key in ("id", "provider"):
        if isinstance(entry.get(key), str):
            model[key] = entry[key]
    return model


def project_token_counters(metrics: Mapping[str, object]) -> dict[str, object]:
    """Return the token counters of a stored usage dict, each that is not a scalar as ``False``.

    The reporter tells such an invalid counter from an absent one, and no nested value is ever kept.
    """
    return {
        key: value if isinstance(value, (int, float, str, type(None))) else False
        for key in TOKEN_FIELDS
        if (value := metrics.get(key)) is not None
    }


def stored_token_counts(values: Mapping[str, object]) -> TokenCounts | None:
    """Return the token counters a stored usage dict holds, or None when it holds none.

    A whole float or a short digit string counts, as rows older releases wrote can hold them. Raises ValueError for any
    other counter that is not a nonnegative whole number, so a report never counts part of a damaged dict.
    """
    if all(values.get(name) is None for name in TOKEN_FIELDS):
        return None
    return TokenCounts(**{name: _stored_count(values.get(name)) for name in TOKEN_FIELDS})


def _stored_count(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, int) and not isinstance(value, bool):
        count = value
    elif (isinstance(value, float) and value.is_integer()) or (isinstance(value, str) and len(value) <= 32):
        count = int(value)
    else:
        raise ValueError
    if count < 0:
        raise ValueError
    return count

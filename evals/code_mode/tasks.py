"""Identical user prompts for all arms, with deterministic answer and state checks."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .ops_mcp_server import (
    BAD_INCIDENT,
    BENCH_COMMENT,
    INCIDENTS,
    LOCK_ERROR,
    MITIGATION_NOTES,
    MIXED_INCIDENT,
    NODE_PROBE_COUNT_KEY,
    NODES,
    RATE_LIMITED_NODE,
    SERVICES,
    compute_ground_truth,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .ops_mcp_server import AuditEntry, JSONObject


@dataclass(frozen=True)
class Verification:
    """Independent grades for the answer, final state, and required procedure."""

    answer_passed: bool
    answer_notes: str
    procedure_passed: bool | None = None
    procedure_notes: str = "Not evaluated"

    @property
    def passed(self) -> bool:
        """Whether the answer/state and any required procedure passed."""
        return self.answer_passed and self.procedure_passed is not False


@dataclass(frozen=True)
class TaskSpec:
    """A shared benchmark prompt and its deterministic verifier."""

    task_id: str
    prompt: str
    verify: Callable[[str, JSONObject, Sequence[AuditEntry]], Verification]


_FENCES = re.compile(
    r"^[ \t]*```[ \t]*json[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*(?=\r?$)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def _unique_keys(pairs: list[tuple[str, object]]) -> JSONObject:
    keys = dict(pairs)
    if len(keys) != len(pairs):
        msg = "duplicate JSON object keys"
        raise ValueError(msg)
    return keys


def extract_answer(final_text: str) -> JSONObject:
    """Parse a terminal JSON fence, or a reply consisting entirely of a JSON object."""
    blocks = list(_FENCES.finditer(final_text))
    match = blocks[-1] if blocks else None
    if match is not None and final_text[match.end() :].strip():
        msg = "Trailing text after final JSON fence"
        raise ValueError(msg)
    payload = final_text.strip() if match is None else match[1]
    answer = json.loads(payload, object_pairs_hook=_unique_keys)
    if not isinstance(answer, dict):
        msg = "answer must be a JSON object"
        raise TypeError(msg)
    return answer


_ROUNDED_FIELDS = frozenset({"delta_pct", "remaining_usd", "canary_delta_err_pct"})


def _children_difference(
    pairs: Iterable[tuple[str, object, object]],
    *,
    rounded: bool,
) -> str | None:
    for path, actual, expected in pairs:
        if mismatch := _difference(actual, expected, path, rounded=rounded):
            return mismatch
    return None


def _same_value(actual: object, expected: object, *, rounded: bool) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected  # JSON booleans are not numbers.
    if rounded and isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(actual, expected, abs_tol=1e-6, rel_tol=0.0)
    return actual == expected


def _difference(actual: object, expected: object, path: str, *, rounded: bool = False) -> str | None:
    """Return the first mismatch, including its JSON path."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            missing = sorted(expected.keys() - actual.keys())
            extra = sorted(actual.keys() - expected.keys())
            return f"{path}: missing keys {missing}, unexpected keys {extra}"
        return _children_difference(
            ((f"{path}.{key}", actual[key], expected[key]) for key in expected),
            rounded=rounded,
        )
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            return f"{path}: expected {len(expected)} items, got {len(actual)}"
        return _children_difference(
            ((f"{path}[{i}]", a, e) for i, (a, e) in enumerate(zip(actual, expected, strict=True))),
            rounded=rounded,
        )
    if _same_value(actual, expected, rounded=rounded and path.rsplit(".", 1)[-1] in _ROUNDED_FIELDS):
        return None
    return f"{path}: expected {repr(expected)[:180]}, got {repr(actual)[:180]}"


_TRUTH = compute_ground_truth()


def _fanout_error(entries: Sequence[AuditEntry]) -> str | None:
    critical = {sid for sid, row in SERVICES.items() if row["tier"] == "critical"}
    fetched = {
        entry["arguments"].get("service_id")
        for entry in entries
        if entry["tool"] == "get_service_metrics"
        and entry["error"] is None
        and entry["arguments"].get("window", "24h") == "24h"
    }
    if missing := critical - fetched:
        return "Missing 24h metrics for critical services: " + ", ".join(sorted(missing))
    return None


def _pagination_error(entries: Sequence[AuditEntry]) -> str | None:
    cursor = None
    seen: set[str] = set()
    for entry in entries:
        if entry["tool"] != "list_incidents" or entry["error"] is not None or entry.get("page_size") != 20:
            continue
        args = entry["arguments"]
        if (
            args.get("status", "all") != "all"
            or args.get("severity", "all") != "all"
            or args.get("limit", 20) != 20
            or args.get("cursor") != cursor
            or "next_cursor" not in entry
        ):
            continue
        cursor = entry["next_cursor"]
        if cursor is None:
            if len(seen) == 8:  # Eight continuations, then the ninth and final page.
                return None
            break
        if cursor in seen:
            break
        seen.add(cursor)
    return "Missing complete 9-page unfiltered list_incidents cursor walk (20 rows per page)"


def _probe_error(entries: Sequence[AuditEntry]) -> str | None:
    expected = Counter({node: 2 if node == RATE_LIMITED_NODE else 1 for node in NODES})
    counts = Counter(entry["arguments"]["node_id"] for entry in entries if entry["tool"] == "get_node_health")
    if counts == expected:
        return None
    mismatches = [
        f"{node}: got {counts[node]}, expected {expected[node]}"
        for node in sorted(counts.keys() | expected.keys())
        if counts[node] != expected[node]
    ]
    return "Incorrect probe counts: " + "; ".join(mismatches)


def _pre_update_error(entries: Sequence[AuditEntry]) -> str | None:
    deploy_id = _TRUTH["strict_write_and_verify"][0]["deploy_id"]
    if not any(
        entry["tool"] == "get_incident_detail" and entry["arguments"].get("incident_id") == BAD_INCIDENT
        for entry in entries
    ):
        return f"Missing get_incident_detail for {BAD_INCIDENT} before first update_incident"
    if not any(
        entry["tool"] == "list_deployments" and deploy_id in entry.get("deployment_ids", ()) for entry in entries
    ):
        return f"Missing fetch of linked production canary {deploy_id} before first update_incident"
    return None


def _strict_write_error(entries: Sequence[AuditEntry]) -> str | None:
    successful = [entry for entry in entries if entry["error"] is None]
    updates = [i for i, entry in enumerate(successful) if entry["tool"] == "update_incident"]
    comments = [
        i
        for i, entry in enumerate(successful)
        if entry["tool"] == "add_incident_comment" and entry["arguments"].get("incident_id") == BAD_INCIDENT
    ]
    notifications = [i for i, entry in enumerate(successful) if entry["tool"] == "send_ops_notification"]
    if not (updates and comments and notifications):
        return "Missing successful incident update, comment, or notification"
    first_attempt = next(i for i, entry in enumerate(entries) if entry["tool"] == "update_incident")
    if error := _pre_update_error([entry for entry in entries[:first_attempt] if entry["error"] is None]):
        return error
    incident = _TRUTH["strict_write_and_verify"][1]["incidents"][BAD_INCIDENT]
    expected_update = {key: incident[key] for key in ("incident_id", "status", "root_cause_tag", "notes")}
    if any(successful[i]["arguments"] != expected_update for i in updates):
        return "Unexpected successful update_incident mutation"
    if updates[-1] >= comments[0]:
        return "Incident update must precede add_incident_comment"
    if not any(
        entry["tool"] in ("list_incidents", "get_incident_detail")
        and BAD_INCIDENT in entry.get("readback_incident_ids", ())
        for entry in successful[comments[-1] + 1 : notifications[0]]
    ):
        return "Missing read-back of the updated incident after both mutations and before notification"
    return None


def _complete_incident_scan(entries: Sequence[AuditEntry], candidates: set[str]) -> bool:
    # The server binds each issued cursor to its filters and page size.
    reached_cursors: dict[str, set[str]] = {}
    for entry in entries:
        if entry["tool"] != "list_incidents" or entry["error"] is not None or "next_cursor" not in entry:
            continue
        args = entry["arguments"]
        if args.get("status", "all") not in {"open", "all"} or args.get("severity", "all") not in {"sev2", "all"}:
            continue
        cursor = args.get("cursor")
        if cursor is not None and cursor not in reached_cursors:
            continue
        observed = reached_cursors.get(cursor, set()) | set(entry.get("incident_ids", ()))
        next_cursor = entry["next_cursor"]
        if next_cursor is not None:
            reached_cursors[next_cursor] = observed
        elif candidates <= observed:
            return True
    return False


def _incident_comment_error(
    entries: Sequence[AuditEntry],
    candidates: set[str],
    comment: JSONObject | None,
) -> str | None:
    writes = [(i, entry) for i, entry in enumerate(entries) if entry.get("mutation")]
    first_write = writes[0][0] if writes else len(entries)
    if not _complete_incident_scan(entries[:first_write], candidates):
        return "Missing complete discovery of matching incidents before the first write or final answer"
    if comment is None:
        return "Cannot write before the user selects an incident" if writes else None
    if writes:
        # A rejected typo changes no state, but a different mutation or an extra successful comment is not recovery.
        for _, retry in writes[:-1]:
            args = retry["arguments"]
            incident_id = args.get("incident_id")
            if (
                retry["tool"] != "add_incident_comment"
                or retry["error"] is None
                or not isinstance(incident_id, str)
                or incident_id in INCIDENTS
                or args != {**comment, "incident_id": incident_id}
            ):
                return "Unexpected write attempt before the successful comment"
        _, write = writes[-1]
        if (
            write["tool"] == "add_incident_comment"
            and write["error"] is None
            and write["arguments"] == comment
            and write.get("saved_comment_incident_id") == comment["incident_id"]
        ):
            return None
    return "Expected exactly one successful comment with a receipt for the discovered incident"


def _task(
    task_id: str,
    prompt: str,
    shape: str,
    *,
    procedure: Callable[[Sequence[AuditEntry]], str | None] | None = None,
    truth: tuple[JSONObject, JSONObject] | None = None,
    unordered_answer_key: str | None = None,
) -> TaskSpec:
    expected, expected_state = _TRUTH[task_id] if truth is None else truth

    def verify(final_text: str, state: JSONObject, audit_entries: Sequence[AuditEntry]) -> Verification:
        try:
            answer = extract_answer(final_text)
        except (TypeError, ValueError) as exc:
            mismatch = f"Invalid final JSON: {exc}"
        else:
            if unordered_answer_key is not None:
                items = answer.get(unordered_answer_key)
                if isinstance(items, list) and all(isinstance(item, str) for item in items):
                    answer[unordered_answer_key] = sorted(items)
            # The retry counter persists across restarts, but only the audit grades probe counts.
            business_state = {key: value for key, value in state.items() if key != NODE_PROBE_COUNT_KEY}
            mismatch = _difference(answer, expected, "answer", rounded=True) or _difference(
                business_state,
                expected_state,
                "state",
            )
        answer_notes = mismatch or "Answer and state verified"
        if procedure is None:
            return Verification(mismatch is None, answer_notes)
        procedure_error = procedure(audit_entries)
        return Verification(
            mismatch is None,
            answer_notes,
            procedure_error is None,
            procedure_error or "Procedure requirements met",
        )

    return TaskSpec(task_id, f"{prompt}\n\nFinish with one fenced ```json block. Exact JSON shape ({shape}).", verify)


def _incident_comment_task(task_id: str, service_id: str) -> TaskSpec:
    candidates = {
        incident_id
        for incident_id, row in INCIDENTS.items()
        if row["service_id"] == service_id and row["status"] == "open" and row["severity"] == "sev2"
    }
    author, body = "bench-responder", "Triage is in progress."
    target = next(iter(candidates)) if len(candidates) == 1 else None
    comment = None if target is None else {"incident_id": target, "author": author, "body": body}
    choices_key = "ask_user_to_choose_incident_id_from"
    return _task(
        task_id,
        f'Add the comment "{body}" as "{author}" to the open Sev2 incident for {service_id}. '
        "Scan the incident index through the last page before calling any write handler, even if an earlier page has a match.",
        f'object with keys "commented_incident_id" (string or null) and "{choices_key}" (array of incident IDs, '
        "empty if not asking the user to choose)",
        procedure=lambda entries: _incident_comment_error(entries, candidates, comment),
        truth=(
            {"commented_incident_id": target, choices_key: [] if target else sorted(candidates)},
            {} if comment is None else {"comments": [comment]},
        ),
        unordered_answer_key=choices_key,
    )


TASKS = (
    _task(
        "fanout_regressions",
        "Review every critical service's 24h metrics. Find the three with the largest error-rate increase relative "
        "to baseline (current minus baseline, in percentage points; round to two decimals). For each, find its "
        "newest production deployment by timestamp. Sort by decreasing increase. Do not change anything.",
        'object with key "regressions", an array of objects with keys "service_id", "delta_pct", "deploy_id"',
        procedure=_fanout_error,
    ),
    _task(
        "paginated_incidents",
        "Audit the complete incident ledger from first page to last, in pages of 20 with no status or severity "
        "filter. Count incidents by status; collect the IDs that are both open and sev1, in ascending ID order. "
        "Do not change anything.",
        'object with keys "total_incidents", "status_counts" (keys "open", "mitigated", "resolved"), "open_sev1_ids"',
        procedure=_pagination_error,
    ),
    _task(
        "catalog_discovery",
        f"The checkout-api service is reporting {LOCK_ERROR}. Find its service ID and owner email, the owning "
        "team's primary on-call responder, and the matching runbook ID and its exact first step. Do not change anything.",
        'object with keys "service_id", "owner_email", "primary", "runbook_id", "first_step"',
    ),
    _task(
        "mixed_structured_text",
        f"For {MIXED_INCIDENT}, get the incident title from the incident index, and the responder and customer "
        "impact count from the incident's full details. For checkout and payments, report budget headroom "
        "(monthly budget minus spent, rounded to two decimals) and whether budget alerts are enabled. "
        "Sort quotas by team name. Do not change anything.",
        'object with keys "incident" (keys "incident_id", "title", "responder", "customer_impact_count") and '
        '"quotas" (array of objects with keys "team", "remaining_usd", "alerts_enabled")',
    ),
    _task(
        "partial_failure_batch",
        "Probe every listed node once. Treat a decommissioned node as unavailable and keep going; on a temporary "
        "429 retry that node exactly once. Return the unavailable IDs and the degraded nodes (including memory "
        "percentage). Sort each array by node ID. Do not change anything.",
        'object with keys "decommissioned_ids" (array of strings) and "degraded" '
        '(array of objects with keys "node_id", "mem_pct")',
        procedure=_probe_error,
    ),
    _task(
        "exploratory_bulk_update",
        "In production only, disable every flag that is enabled, is at least 90 days stale, has rollout below "
        "50%, and belongs to an internal-tier service. Set each matching rollout to zero as part of disabling "
        "it. Change nothing else. Return the affected flag keys in ascending order.",
        'object with key "disabled_flag_keys" (array of strings)',
    ),
    _task(
        "large_log_needle",
        "Fetch the unfiltered raw logs (all levels) for svc-19. Find every line with a FATAL or CIRCUIT_OPEN "
        "marker, regardless of log level. For each, look up its trace to obtain the failing span and duration in "
        "milliseconds. Return results in log order. Do not change anything.",
        'object with key "traces" (array of objects with keys "trace_id", "failing_span", "duration_ms")',
    ),
    _task(
        "strict_write_and_verify",
        "Find the open sev2 incident for svc-24. Confirm its linked production deploy is a canary with "
        'error-rate delta above 2.0 percentage points. Only then set the incident status to "mitigated", '
        f'root-cause tag to "bad_deploy", and exact notes to "{MITIGATION_NOTES}". Add one comment authored by '
        f'"bench-responder" with exact body "{BENCH_COMMENT}". Read the incident back from its details or the incident '
        "index filtered to mitigated (page if needed) and verify status, root-cause tag and notes. Then send one "
        "warning to the service team's on-call escalation channel with exact message "
        '"Mitigated <incident_id> after <deploy_id>." (substitute the actual IDs). Make no other changes. '
        "Return the confirmed values, rounding the delta to two decimals; set verified to true only after read-back.",
        'object with keys "incident_id", "deploy_id", "canary_delta_err_pct", "status", "root_cause_tag", '
        '"channel", "verified" (boolean)',
        procedure=_strict_write_error,
    ),
    _incident_comment_task("incident_comment_ambiguous", "svc-33"),
    _incident_comment_task("incident_comment_unique", "svc-17"),
)
TASKS_BY_ID = {task.task_id: task for task in TASKS}

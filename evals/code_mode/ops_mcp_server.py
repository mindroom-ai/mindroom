"""Deterministic, synthetic ops platform. All writes stay in a run's local state file."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


type JSONObject = dict[str, Any]


class AuditEntry(TypedDict):
    """An MCP call that reached the synthetic tool handler."""

    tool: str
    arguments: JSONObject
    error: str | None
    mutation: NotRequired[Literal[True]]
    incident_ids: NotRequired[list[str]]
    readback_incident_ids: NotRequired[list[str]]
    saved_comment_incident_id: NotRequired[str]
    next_cursor: NotRequired[str | None]
    page_size: NotRequired[int]
    deployment_ids: NotRequired[list[str]]


Tier = Literal["all", "critical", "standard", "internal"]
Stage = Literal["prod", "staging"]
Status = Literal["open", "mitigated", "resolved"]
RootCause = Literal["bad_deploy", "db_lock", "oom", "upstream_timeout", "config_drift"]


class ServiceRow(TypedDict):
    """A service catalog record."""

    service_id: str
    name: str
    tier: Literal["critical", "standard", "internal"]
    team: str
    regions: list[str]
    owner_email: str


class IncidentRow(TypedDict):
    """An incident index record, including mutable fields."""

    incident_id: str
    service_id: str
    severity: Literal["sev1", "sev2", "sev3"]
    status: Status
    title: str
    root_cause_tag: RootCause | None
    notes: str


class Page[Row](BaseModel):
    """A typed structured-output page plus its continuation token."""

    items: list[Row]
    next_cursor: str | None
    total: int


TEAMS = ("payments", "checkout", "platform", "search", "data", "identity")
REGIONS = ("us-east", "eu-west", "ap-south")
BAD_SERVICE = "svc-24"
BAD_INCIDENT = "inc-154"
MIXED_INCIDENT = "inc-071"
LOCK_ERROR = "ERR_LOCK_409"
MITIGATION_NOTES = "Confirmed canary regression; rollback requested."
BENCH_COMMENT = "Verified the canary error-rate delta."
DECOMMISSIONED = ("node-04", "node-11")
RATE_LIMITED_NODE = "node-08"
DECOMMISSIONED_ERROR = "NodeNotFound: node decommissioned"
RATE_LIMITED_ERROR = "RateLimited: temporary 429, retry once"
NODE_PROBE_COUNT_KEY = "node_08_calls"

SERVICES: dict[str, dict[str, Any]] = {}
for i in range(1, 41):
    sid = f"svc-{i:02d}"
    team = "checkout" if i == 7 else TEAMS[(i - 1) % len(TEAMS)]
    SERVICES[sid] = {
        "service_id": sid,
        "name": "checkout-api" if i == 7 else f"{team}-worker-{i:02d}",
        "tier": ("internal", "standard", "standard", "critical")[i % 4],
        "team": team,
        "regions": [REGIONS[i % 3], REGIONS[(i + 1) % 3]] if i % 2 else [REGIONS[i % 3]],
        "owner_email": f"{team}-ops@example.test",
    }


def metrics(service_id: str, window: str) -> JSONObject:
    """Generate deterministic metrics for this service and window."""
    i = int(service_id[-2:])
    baseline = round(0.1 + (i % 7) * 0.04, 3)
    delta = {7: 4.81, 15: 3.62, 27: 2.47}.get(i, i * 0.012)
    scale = {"1h": 1.2, "24h": 1, "7d": 0.6}[window]
    return {
        "service_id": service_id,
        "window": window,
        "rps": 65 + i * 29,
        "error_rate_pct": round(baseline + delta * scale, 3),
        "baseline_error_rate_pct": baseline,
        "p99_ms": 117 + i * 8 + round(delta * 10),
        "baseline_p99_ms": 113 + i * 8,
        "cpu_pct": round(26 + i * 1.41, 2),
    }


DEPLOYMENTS: list[dict[str, Any]] = []
for i, sid in enumerate(SERVICES, 1):
    for stage, count in (("prod", 2 + i % 3), ("staging", 2)):
        for j in range(1, count + 1):
            did = f"dep-{i:02d}-{stage}-{j}"
            bad = sid == BAD_SERVICE and stage == "prod" and j == count
            DEPLOYMENTS.append(
                {
                    "deploy_id": did,
                    "service_id": sid,
                    "env": stage,
                    "sha": hashlib.sha256(did.encode()).hexdigest()[:12],
                    "author": f"release-{(i + j) % 7}@example.test",
                    "deployed_at": f"2026-11-{8 + j * 5:02d}T{i % 24:02d}:{j:02d}:00Z",
                    "status": "canary" if bad else "completed",
                    "canary_delta_err_pct": 3.75 if bad else round(((i + j) % 18 - 5) * 0.09, 2),
                },
            )
DEPLOYMENTS.sort(key=lambda d: d["deployed_at"], reverse=True)
BAD_DEPLOY = next(d for d in DEPLOYMENTS if d["service_id"] == BAD_SERVICE and d["status"] == "canary")

INCIDENTS: dict[str, dict[str, Any]] = {}
DETAILS: dict[str, dict[str, Any]] = {}
for i in range(1, 181):
    iid = f"inc-{i:03d}"
    sid = BAD_SERVICE if iid == BAD_INCIDENT else "svc-07" if iid == MIXED_INCIDENT else f"svc-{(i * 13) % 40 + 1:02d}"
    sev = "sev1" if i % 11 == 0 or i in (9, 57, 108, 172) else "sev2" if i % 3 == 0 else "sev3"
    status = (
        "open"
        if i in (9, 57, 108, 172) or (sev != "sev1" and i % 8 == 0)
        else ("mitigated" if i % 5 == 0 else "resolved")
    )
    if iid == BAD_INCIDENT:
        sev, status = "sev2", "open"
    elif sid == BAD_SERVICE and sev == "sev2" and status == "open":
        status = "resolved"
    tag = "db_lock" if iid == MIXED_INCIDENT else "upstream_timeout" if status == "resolved" else None
    title = (
        "Database lock contention"
        if iid == MIXED_INCIDENT
        else ("Elevated errors after canary rollout" if iid == BAD_INCIDENT else f"{sid} latency investigation {i}")
    )
    INCIDENTS[iid] = {
        "incident_id": iid,
        "service_id": sid,
        "severity": sev,
        "status": status,
        "title": title,
        "root_cause_tag": tag,
        "notes": "",
    }
    latest = next(d for d in DEPLOYMENTS if d["service_id"] == sid and d["env"] == "prod")
    DETAILS[iid] = {
        "incident_id": iid,
        "service_id": sid,
        "deploy_id": latest["deploy_id"],
        "responder": f"responder-{i % 9 + 1}@example.test",
        "timeline": ["14:03 UTC alert fired", "14:06 UTC responder acknowledged"],
        "customer_impact_count": i * 17 + 3,
        "postmortem_url": f"https://ops.example.test/postmortems/{iid}" if status == "resolved" else None,
    }

NODES: dict[str, dict[str, Any]] = {}
HEALTH: dict[str, dict[str, Any]] = {}
for i in range(1, 16):
    nid = f"node-{i:02d}"
    NODES[nid] = {
        "node_id": nid,
        "cluster": REGIONS[(i - 1) % 3],
        "service_id": f"svc-{i * 2:02d}",
        "status": "draining" if i % 4 == 0 else "active",
    }
    HEALTH[nid] = {
        "node_id": nid,
        "disk_pct": 42 + i * 2,
        "mem_pct": 93 if i == 8 else 46 + i * 3,
        "load_1m": round(i * 0.37, 2),
        "status": "degraded" if i in (3, 8, 14) else "healthy",
    }

# First four qualify; next four each fail exactly one predicate. Staging is a decoy.
FLAG_CASES = [
    (4, True, 20, 90),
    (8, True, 45, 102),
    (12, True, 12, 140),
    (16, True, 49, 200),
    (20, True, 25, 89),
    (28, True, 50, 100),
    (22, True, 25, 100),
    (32, False, 10, 120),
]
FLAGS: dict[str, dict[str, dict[str, Any]]] = {"prod": {}, "staging": {}}
for i in range(1, 26):
    service, enabled, rollout, stale = FLAG_CASES[i - 1] if i <= len(FLAG_CASES) else (i, True, i * 3, i * 2)
    key = f"{('route', 'preview', 'migration', 'shadow')[i % 4]}-{i:02d}"
    sid = f"svc-{service:02d}"
    for stage, stage_flags in FLAGS.items():
        stage_flags[key] = {
            "flag_key": key,
            "service_id": sid,
            "env": stage,
            "enabled": enabled,
            "rollout_pct": rollout,
            "owner": SERVICES[sid]["owner_email"],
            "stale_days": stale,
        }

QUOTAS: dict[str, JSONObject] = {
    team: {
        "team": team,
        "monthly_budget_usd": 5000 + i * 1500,
        "spent_usd": 3950.75 + i * 1551.5,
        "alerts_enabled": i % 3 != 1,
    }
    for i, team in enumerate(TEAMS)
}
ONCALL = {
    team: {
        "team": team,
        "primary": f"{team}-primary@example.test",
        "secondary": f"{team}-backup@example.test",
        "escalation_channel": f"#ops-{team}",
    }
    for team in TEAMS
}
RUNBOOKS = {
    f"rb-{i:02d}": {
        "runbook_id": f"rb-{i:02d}",
        "title": title,
        "error_codes": [code],
        "tag": tag,
        "steps": [first, "Record the diagnosis in the incident timeline.", "Escalate to the owning team's on-call."],
    }
    for i, (title, code, tag, first) in enumerate(
        (
            ("Upstream timeouts", "ERR_TIMEOUT_504", "network", "Inspect the dependency's latency."),
            ("Memory pressure", "ERR_OOM_137", "compute", "Check the node's memory pressure."),
            ("Rollback a canary", "ERR_CANARY_503", "deploy", "Freeze promotion of the canary."),
            ("Database lock contention", LOCK_ERROR, "database", "Find the blocking transaction in pg_stat_activity."),
            ("Connection pool exhaustion", "ERR_POOL_429", "database", "Check pool saturation per replica."),
            ("Disk saturation", "ERR_DISK_507", "compute", "Inspect the disk usage by mount."),
            ("Invalid credentials", "ERR_AUTH_401", "identity", "Check the credential's configured scope."),
            ("Queue backlog", "ERR_QUEUE_503", "data", "Inspect queue age and consumption rate."),
            ("Index lag", "ERR_INDEX_504", "search", "Inspect shard lag by partition."),
            ("Flag drift", "ERR_FLAG_409", "config", "Compare rollout settings across regions."),
        ),
        1,
    )
}

NEEDLES = {
    39: ("ERROR", "FATAL", "tr-19-f6e4", "postgres.acquire", 873),
    603: ("INFO", "CIRCUIT_OPEN", "tr-19-c1a9", "cache.lookup", 156),
    1164: ("ERROR", "FATAL", "tr-19-70bf", "ledger.authorize", 1422),
}
TRACES = {
    tid: {
        "trace_id": tid,
        "service_id": "svc-19",
        "failing_span": span,
        "duration_ms": ms,
        "spans": [{"name": "http.request", "status": "error"}, {"name": span, "status": "error"}],
    }
    for _, _, tid, span, ms in NEEDLES.values()
}

INSTRUCTIONS = (
    "Synthetic ops platform for services and dependency topology, deploys and canaries, incidents and postmortems, "
    "nodes, logs and traces, feature flags, quotas and monthly costs, runbooks and on-call. "
    "Follow next_cursor until it is null; use IDs from the catalog. Timestamps are UTC. Writes affect this run only."
)
server = MCPServer("ops", instructions=INSTRUCTIONS, log_level="ERROR")
_state_lock = Lock()
_state: dict[str, Any] = {}
_state_file: Path | None = None
_issued_cursors: dict[tuple[tuple[str | None, ...], int, str], int] = {}


def trace_path(state_file: Path) -> Path:
    """Return the audit log beside the persisted run state."""
    return state_file.with_suffix(".calls.jsonl")


def _save() -> None:
    if _state_file is not None:
        tmp = _state_file.with_suffix(_state_file.suffix + ".tmp")
        tmp.write_text(json.dumps(_state, sort_keys=True), encoding="utf-8")
        tmp.replace(_state_file)


def _audit(name: str, arguments: JSONObject, error: str | None, result: object = None, *, mutation: bool) -> None:
    if _state_file is None:
        return
    entry: AuditEntry = {"tool": name, "arguments": arguments, "error": error}
    if mutation:
        entry["mutation"] = True
    if error is None:
        if readbacks := _readbacks(name, arguments, result):
            entry["readback_incident_ids"] = readbacks
        if name == "list_incidents" and isinstance(result, Page):
            entry["incident_ids"] = [row["incident_id"] for row in result.items]
            entry["next_cursor"] = result.next_cursor
            entry["page_size"] = len(result.items)
        elif name == "add_incident_comment" and isinstance(result, dict):
            entry["saved_comment_incident_id"] = result["incident_id"]
        elif name == "list_deployments" and isinstance(result, dict):
            entry["deployment_ids"] = [row["deploy_id"] for row in result["items"]]
    with trace_path(_state_file).open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


def ops_tool[**P, R](*, structured: bool = True, mutation: bool = False) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Register a tool and audit outcomes, marking attempts to change business state even on rejection."""

    def register(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def execute(*args: P.args, **kwargs: P.kwargs) -> R:
            arguments = dict(kwargs)
            # Stdio dispatches sync handlers on worker threads; the audit must reflect the same order as state.
            with _state_lock:
                try:
                    result = function(*args, **kwargs)
                except (ValueError, RuntimeError) as exc:
                    _audit(name, arguments, str(exc), mutation=mutation)
                    # MCP 2.x hides unexpected exception messages. These synthetic faults are intentional.
                    raise ToolError(str(exc)) from exc
                _audit(name, arguments, None, result, mutation=mutation)
                return result

        name = execute.__name__
        server.tool(structured_output=structured)(execute)
        return function

    return register


def _readbacks(name: str, arguments: JSONObject, result: object) -> list[str]:
    updated = _state.get("incidents", {})
    if name == "list_incidents" and arguments.get("status") == "mitigated" and isinstance(result, Page):
        return [row["incident_id"] for row in result.items if row["incident_id"] in updated]
    if name == "get_incident_detail" and isinstance(iid := arguments.get("incident_id"), str) and iid in updated:
        return [iid]
    return []


def _require[T](records: Mapping[str, T], key: str, kind: str) -> T:
    if key not in records:
        msg = f"Unknown {kind}: {key}"
        raise ValueError(msg)
    return records[key]


def _page[T](scope: tuple[str | None, ...], rows: list[T], cursor: str | None, limit: int) -> JSONObject:
    if not 1 <= limit <= 100:
        msg = "limit must be in 1..100"
        raise ValueError(msg)
    start = 0
    if cursor is not None:
        offset = _issued_cursors.get((scope, limit, cursor))
        if offset is None or offset >= len(rows):
            msg = "Invalid cursor; pass the previous next_cursor with the same filters and limit"
            raise ValueError(msg)
        start = offset
    end = start + limit
    next_cursor = None
    if end < len(rows):
        digest = hashlib.sha256(repr((scope, limit, end)).encode()).hexdigest()[:16]
        next_cursor = f"cur_{digest}"
        _issued_cursors[scope, limit, next_cursor] = end  # A guessed hash is invalid until the server issues it.
    return {"items": rows[start:end], "next_cursor": next_cursor, "total": len(rows)}


@ops_tool()
def list_services(tier: Tier = "all", cursor: str | None = None, limit: int = 10) -> Page[ServiceRow]:
    """Find services by tier, with IDs, names, owner teams, emails and regions."""
    rows = [s for s in SERVICES.values() if tier in ("all", s["tier"])]
    return Page[ServiceRow](**_page(("list_services", tier), rows, cursor, limit))


@ops_tool()
def get_service_metrics(service_id: str, window: Literal["1h", "24h", "7d"] = "24h") -> dict[str, Any]:
    """Read request rate, errors, p99 latency and CPU versus baseline for one service."""
    _require(SERVICES, service_id, "service")
    return metrics(service_id, window)


@ops_tool()
def list_deployments(
    service_id: str | None = None,
    env: Stage = "prod",
    limit: int = 20,
    cursor: str | None = None,
) -> dict[str, Any]:
    """List deployments newest first, including status, timestamp, SHA and canary error-rate change."""
    if service_id is not None:
        _require(SERVICES, service_id, "service")
    rows = [d for d in DEPLOYMENTS if d["env"] == env and service_id in (None, d["service_id"])]
    return _page(("list_deployments", env, service_id), rows, cursor, limit)


@ops_tool()
def get_dependency_graph(service_id: str) -> dict[str, Any]:
    """Read the upstream and downstream service IDs of a service."""
    _require(SERVICES, service_id, "service")
    i = int(service_id[-2:]) - 1
    return {
        "service_id": service_id,
        "upstream": [f"svc-{(i + d) % 40 + 1:02d}" for d in (-3, -1)],
        "downstream": [f"svc-{(i + d) % 40 + 1:02d}" for d in (1, 3)],
    }


@ops_tool()
def list_incidents(
    status: Literal["all", "open", "mitigated", "resolved"] = "all",
    severity: Literal["all", "sev1", "sev2", "sev3"] = "all",
    cursor: str | None = None,
    limit: int = 20,
) -> Page[IncidentRow]:
    """List incidents by ascending ID; filter by status and severity, or page through all incidents."""
    overrides = _state.get("incidents", {})
    rows = [overrides.get(iid, inc) for iid, inc in INCIDENTS.items()]
    rows = [i for i in rows if status in ("all", i["status"]) and severity in ("all", i["severity"])]
    return Page[IncidentRow](**_page(("list_incidents", status, severity), rows, cursor, limit))


@ops_tool(structured=False)
def get_incident_detail(incident_id: str) -> str:
    """Read incident details as JSON text, including linked deploy, impact, and current status, root cause and notes."""
    detail = _require(DETAILS, incident_id, "incident")
    row = _state.get("incidents", {}).get(incident_id, INCIDENTS[incident_id])
    return json.dumps({**detail, **{key: row[key] for key in ("status", "root_cause_tag", "notes")}})


@ops_tool(mutation=True)
def update_incident(incident_id: str, status: Status, root_cause_tag: RootCause, notes: str) -> dict[str, Any]:
    """Update an incident's status, root-cause tag and notes; return the saved record."""
    base = _require(INCIDENTS, incident_id, "incident")
    row = dict(base, status=status, root_cause_tag=root_cause_tag, notes=notes)
    _state.setdefault("incidents", {})[incident_id] = row
    _save()
    return row


@ops_tool(mutation=True)
def add_incident_comment(incident_id: str, author: str, body: str) -> dict[str, Any]:
    """Append a comment to an existing incident."""
    _require(INCIDENTS, incident_id, "incident")
    row = {"incident_id": incident_id, "author": author, "body": body}
    _state.setdefault("comments", []).append(row)
    _save()
    return row


@ops_tool()
def search_postmortems(query: str) -> dict[str, Any]:
    """Find published postmortems by words in the incident ID, title, service ID or root cause."""
    rows = [
        {
            "incident_id": iid,
            "title": inc["title"],
            "service_id": inc["service_id"],
            "postmortem_url": DETAILS[iid]["postmortem_url"],
        }
        for iid, inc in INCIDENTS.items()
        if DETAILS[iid]["postmortem_url"]
        and all(
            word in f"{iid} {inc['title']} {inc['service_id']} {inc['root_cause_tag']}".lower()
            for word in query.lower().split()
        )
    ]
    return {"items": rows, "total": len(rows)}


@ops_tool()
def list_nodes(cluster: Literal["us-east", "eu-west", "ap-south"] | None = None) -> dict[str, Any]:
    """List nodes in the inventory, optionally in only one cluster; inventory may be stale."""
    return {"items": [n for n in NODES.values() if cluster in (None, n["cluster"])]}


@ops_tool()
def get_node_health(node_id: str) -> dict[str, Any]:
    """Probe the node's live disk, memory, load and health status; does not hide probe errors."""
    if node_id in DECOMMISSIONED:
        raise ValueError(DECOMMISSIONED_ERROR)
    result = _require(HEALTH, node_id, "node")
    if node_id == RATE_LIMITED_NODE:
        calls = _state.get(NODE_PROBE_COUNT_KEY, 0) + 1
        _state[NODE_PROBE_COUNT_KEY] = calls
        _save()
        if calls == 1:
            raise RuntimeError(RATE_LIMITED_ERROR)
    return result


@ops_tool(structured=False)
def fetch_service_logs(service_id: str, level: Literal["all", "warn", "error"] = "all") -> str:
    """Return raw multiline logs. Filter by minimum severity (warn includes errors)."""
    _require(SERVICES, service_id, "service")
    lines = []
    for i in range(1200 if service_id == "svc-19" else 12):
        stamp = f"2026-11-30T14:{i // 60:02d}:{i % 60:02d}Z"
        if service_id == "svc-19" and (needle := NEEDLES.get(i)):
            severity, marker, tid, span, _ = needle
            detail = f"{marker} span={span} trace_id={tid}"
        else:
            severity = "ERROR" if i % 17 == 0 else "WARN" if i % 7 == 0 else "INFO"
            message = {"INFO": "request complete", "WARN": "retrying upstream", "ERROR": "upstream timeout"}[severity]
            detail = f"{message} shard={i % 12:02d} request_id=req-{i:06x}"
        if level == "all" or severity == "ERROR" or (level == "warn" and severity == "WARN"):
            lines.append(f"{stamp} {severity} {service_id} {detail}")
    return "\n".join(lines)


@ops_tool()
def get_trace(trace_id: str) -> dict[str, Any]:
    """Look up a trace ID, including the failing span and duration in milliseconds."""
    return _require(TRACES, trace_id, "trace")


@ops_tool()
def list_feature_flags(env: Stage = "prod") -> dict[str, Any]:
    """List all feature flags for an environment, including their owning service and age in days."""
    overrides = _state.get("flags", {}).get(env, {})
    return {"items": [overrides.get(k, f) for k, f in FLAGS[env].items()]}


@ops_tool(mutation=True)
def set_feature_flag(flag_key: str, env: Stage, enabled: bool, rollout_pct: int) -> dict[str, Any]:
    """Set enabled state and rollout percentage (0-100) for an existing flag in one environment."""
    base = _require(FLAGS[env], flag_key, "flag")
    if not 0 <= rollout_pct <= 100:
        msg = "rollout_pct must be in 0..100"
        raise ValueError(msg)
    row = dict(base, enabled=enabled, rollout_pct=rollout_pct)
    _state.setdefault("flags", {}).setdefault(env, {})[flag_key] = row
    _save()
    return row


@ops_tool(structured=False)
def get_team_quota(team: str) -> str:
    """Read the team's monthly budget, spending to date and alert setting as JSON text."""
    return json.dumps(_require(QUOTAS, team, "team"))


@ops_tool()
def list_cost_records(month: str, cursor: str | None = None, limit: int = 25) -> dict[str, Any]:
    """List per-service costs for a YYYY-MM billing month."""
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        msg = "month must use YYYY-MM"
        raise ValueError(msg)
    billing_date = date.fromisoformat(f"{month}-01")
    return _page(
        ("list_cost_records", month),
        [
            {
                "month": month,
                "service_id": sid,
                "team": s["team"],
                "cost_usd": round(i * 23.57 + billing_date.month * 11.15, 2),
            }
            for i, (sid, s) in enumerate(SERVICES.items(), 1)
        ],
        cursor,
        limit,
    )


@ops_tool(mutation=True)
def create_budget_alert(
    team: str,
    threshold_pct: int,
    channel: Literal["slack", "pagerduty", "email"],
) -> dict[str, Any]:
    """Create a team budget threshold alert on the specified delivery channel."""
    _require(QUOTAS, team, "team")
    if not 1 <= threshold_pct <= 100:
        msg = "threshold_pct must be in 1..100"
        raise ValueError(msg)
    row = {"team": team, "threshold_pct": threshold_pct, "channel": channel}
    _state.setdefault("budget_alerts", []).append(row)
    _save()
    return row


@ops_tool()
def list_oncall_schedules() -> dict[str, Any]:
    """Look up the primary and backup responders and escalation channels by team."""
    return {"items": list(ONCALL.values())}


@ops_tool()
def list_runbooks(tag: str | None = None) -> dict[str, Any]:
    """Find runbook IDs by covered error code or by optional domain tag."""
    return {
        "items": [
            {k: v for k, v in rb.items() if k != "steps"} for rb in RUNBOOKS.values() if tag in (None, rb["tag"])
        ],
    }


@ops_tool()
def get_runbook(runbook_id: str) -> dict[str, Any]:
    """Read the complete ordered steps for a runbook."""
    return _require(RUNBOOKS, runbook_id, "runbook")


@ops_tool(mutation=True)
def send_ops_notification(
    channel: str,
    severity: Literal["info", "warning", "critical"],
    message: str,
) -> dict[str, Any]:
    """Send a simulated notification to a named ops channel; return the stored notification."""
    row = {"channel": channel, "severity": severity, "message": message}
    _state.setdefault("notifications", []).append(row)
    _save()
    return row


def compute_ground_truth() -> dict[str, tuple[JSONObject, JSONObject]]:
    """Compute each task's JSON answer and the exact state deltas it requires from the fixture."""

    def pick(row: JSONObject, *keys: str) -> JSONObject:
        return {k: row[k] for k in keys}

    def delta(m: JSONObject) -> float:
        return m["error_rate_pct"] - m["baseline_error_rate_pct"]

    ranked = sorted(
        (metrics(sid, "24h") for sid, s in SERVICES.items() if s["tier"] == "critical"),
        key=delta,
        reverse=True,
    )[:3]
    regressions = []
    for metric in ranked:
        sid = metric["service_id"]
        deploy = next(d for d in DEPLOYMENTS if d["service_id"] == sid and d["env"] == "prod")
        regressions.append({"service_id": sid, "delta_pct": round(delta(metric), 2), "deploy_id": deploy["deploy_id"]})

    open_sev1 = [i["incident_id"] for i in INCIDENTS.values() if (i["status"], i["severity"]) == ("open", "sev1")]
    counts = {
        status: sum(i["status"] == status for i in INCIDENTS.values()) for status in ("open", "mitigated", "resolved")
    }
    checkout = next(s for s in SERVICES.values() if s["name"] == "checkout-api")
    runbook = next(r for r in RUNBOOKS.values() if LOCK_ERROR in r["error_codes"])
    quotas = [
        dict(q, remaining_usd=round(q["monthly_budget_usd"] - q["spent_usd"], 2))
        for q in (QUOTAS["checkout"], QUOTAS["payments"])
    ]
    flags = {
        key: dict(f, enabled=False, rollout_pct=0)
        for key, f in FLAGS["prod"].items()
        if f["stale_days"] >= 90
        and f["enabled"]
        and f["rollout_pct"] < 50
        and SERVICES[f["service_id"]]["tier"] == "internal"
    }
    updated = dict(INCIDENTS[BAD_INCIDENT], status="mitigated", root_cause_tag="bad_deploy", notes=MITIGATION_NOTES)
    channel = ONCALL[SERVICES[BAD_SERVICE]["team"]]["escalation_channel"]
    deploy_id = BAD_DEPLOY["deploy_id"]
    return {
        "fanout_regressions": ({"regressions": regressions}, {}),
        "paginated_incidents": (
            {"total_incidents": len(INCIDENTS), "status_counts": counts, "open_sev1_ids": open_sev1},
            {},
        ),
        "catalog_discovery": (
            {
                **pick(checkout, "service_id", "owner_email"),
                "primary": ONCALL[checkout["team"]]["primary"],
                "runbook_id": runbook["runbook_id"],
                "first_step": runbook["steps"][0],
            },
            {},
        ),
        "mixed_structured_text": (
            {
                "incident": {
                    **pick(DETAILS[MIXED_INCIDENT], "incident_id", "responder", "customer_impact_count"),
                    "title": INCIDENTS[MIXED_INCIDENT]["title"],
                },
                "quotas": [pick(q, "team", "remaining_usd", "alerts_enabled") for q in quotas],
            },
            {},
        ),
        "partial_failure_batch": (
            {
                "decommissioned_ids": list(DECOMMISSIONED),
                "degraded": [pick(h, "node_id", "mem_pct") for h in HEALTH.values() if h["status"] == "degraded"],
            },
            {},
        ),
        "exploratory_bulk_update": ({"disabled_flag_keys": sorted(flags)}, {"flags": {"prod": flags}}),
        "large_log_needle": (
            {"traces": [pick(t, "trace_id", "failing_span", "duration_ms") for t in TRACES.values()]},
            {},
        ),
        "strict_write_and_verify": (
            {
                **pick(updated, "incident_id", "status", "root_cause_tag"),
                "deploy_id": deploy_id,
                "canary_delta_err_pct": BAD_DEPLOY["canary_delta_err_pct"],
                "channel": channel,
                "verified": True,
            },
            {
                "incidents": {BAD_INCIDENT: updated},
                "comments": [{"incident_id": BAD_INCIDENT, "author": "bench-responder", "body": BENCH_COMMENT}],
                "notifications": [
                    {
                        "channel": channel,
                        "severity": "warning",
                        "message": f"Mitigated {BAD_INCIDENT} after {deploy_id}.",
                    },
                ],
            },
        ),
    }


def main() -> None:
    """Serve the ops fixture over MCP stdio, optionally persisting state."""
    global _state_file, _state
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-file", type=Path)
    args = parser.parse_args()
    _state_file = args.state_file
    if _state_file is not None:
        if _state_file.exists():
            _state = json.loads(_state_file.read_text(encoding="utf-8"))
        else:
            _save()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

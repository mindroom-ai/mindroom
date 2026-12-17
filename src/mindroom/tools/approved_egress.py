"""Approved worker egress tool.

Hostname validation, the static allowlist, and grant-subject resolution are
owned by ``mindroom.egress.policy``; this module only drives the approval
flow against the egress proxy's policy API.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import unicodedata
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from urllib import error, parse, request

from mindroom.egress.policy import (
    EgressGrantSubject,
    canonical_hostname,
    is_hostname_allowed,
    load_static_allowlist,
    resolve_grant_subject,
    resolve_worker_egress_policy,
)
from mindroom.tool_system.approval_exemptions import register_tool_approval_exemption
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import get_tool_runtime_context
from mindroom.tool_system.declarations import (
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.worker_routing import computer_worker_tools, normal_worker_key, placement_worker_key
from mindroom.workers.placements import DedicatedWorkerPlacement, ThreadWorkerPlacement

if TYPE_CHECKING:
    from collections.abc import Mapping
    from http.client import HTTPMessage
    from typing import IO

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["approved_egress_tools"]

_DEFAULT_MAX_TTL_SECONDS = 6 * 60 * 60
_DEFAULT_POLICY_API_URL = "http://mindroom-egress-proxy:8080"
_MAX_ALLOWLIST_ENTRIES_IN_TOOL_DESCRIPTION = 80
_MAX_REASON_CHARS = 500
# Keeps one approval card reviewable: the approver must be able to read every
# hostname a single approval covers.
_MAX_HOSTNAMES_PER_REQUEST = 20


def _env_int(runtime_paths: RuntimePaths, name: str, default: int) -> int:
    raw = (runtime_paths.env_value(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        msg = f"{name} must be an integer"
        raise RuntimeError(msg) from exc


def _static_allowlist_description(runtime_paths: RuntimePaths) -> str:
    entries = load_static_allowlist(runtime_paths)
    if not entries:
        return (
            "Static egress allowlist: unavailable when this tool loaded. "
            "Only request access for external hostnames that are blocked by worker egress."
        )

    visible_entries = entries[:_MAX_ALLOWLIST_ENTRIES_IN_TOOL_DESCRIPTION]
    remaining = len(entries) - len(visible_entries)
    suffix = f"; plus {remaining} more entries" if remaining > 0 else ""
    return (
        "Static egress allowlist (do not request access for hostnames matching these patterns): "
        f"{', '.join(visible_entries)}{suffix}."
    )


def _request_network_access_description(runtime_paths: RuntimePaths, *, allow_full_access: bool) -> str:
    full_access = (
        ' Alternatively, use hostnames=["*"] to request temporary access to all public hostnames. '
        "This requires approval and still enforces the proxy's private-network and port restrictions."
        if allow_full_access
        else ""
    )
    return (
        "Request temporary worker egress to one or more exact external hostnames. "
        "Batch every hostname the task needs into a single call so one approval covers all of them. "
        "Use this only when the worker needs hostnames that are not already allowed."
        f"{full_access}\n\n"
        f"{_static_allowlist_description(runtime_paths)}"
    )


def _request_network_access_is_approval_exempt(arguments: Mapping[str, object], runtime_paths: RuntimePaths) -> bool:
    """True when every requested hostname is already statically allowed, so approval would be redundant.

    Fails closed: anything that is not a provably allowlisted hostname list keeps
    the Matrix approval card. The tool re-checks the allowlist at execution and
    returns the no-grant result, so a skipped card can only mint a grant if the
    allowlist itself shrinks between this check and execution — an accepted
    operator-edit race measured in microseconds.
    """
    hostnames = arguments.get("hostnames")
    if not isinstance(hostnames, list) or not hostnames:
        return False
    policy = resolve_worker_egress_policy(runtime_paths)
    for hostname in hostnames:
        if not isinstance(hostname, str):
            return False
        try:
            host = canonical_hostname(hostname)
        except ValueError:
            return False
        if not is_hostname_allowed(host, policy):
            return False
    return True


register_tool_approval_exemption("request_network_access", _request_network_access_is_approval_exempt)


def _is_plain_http_api_host_allowed(hostname: str) -> bool:
    host = hostname.lower().rstrip(".")
    if host in {"localhost", "mindroom-egress-proxy"}:
        return True
    if host.endswith((".svc", ".svc.cluster.local")):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _policy_api_url(runtime_paths: RuntimePaths) -> str:
    url = (runtime_paths.env_value("MINDROOM_APPROVED_EGRESS_API_URL") or _DEFAULT_POLICY_API_URL).rstrip("/")
    parsed = parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        msg = "MINDROOM_APPROVED_EGRESS_API_URL must be an http or https URL"
        raise RuntimeError(msg)
    if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        msg = "MINDROOM_APPROVED_EGRESS_API_URL must not include userinfo, path, query, or fragment"
        raise RuntimeError(msg)
    hostname = parsed.hostname or ""
    if parsed.scheme == "http" and not _is_plain_http_api_host_allowed(hostname):
        msg = "plain HTTP approved egress policy API URLs must use loopback or an in-cluster service name"
        raise RuntimeError(msg)
    return url


def _policy_token(runtime_paths: RuntimePaths) -> str:
    token = (runtime_paths.env_value("MINDROOM_APPROVED_EGRESS_TOKEN") or "").strip()
    if not token:
        msg = "MINDROOM_APPROVED_EGRESS_TOKEN is not configured"
        raise RuntimeError(msg)
    return token


def _normalize_reason(value: str) -> str:
    cleaned = "".join(" " if char.isspace() or unicodedata.category(char)[0] == "C" else char for char in value)
    normalized = " ".join(cleaned.split())
    if not normalized:
        msg = "reason must not be empty"
        raise ValueError(msg)
    return normalized[:_MAX_REASON_CHARS]


def _canonical_hostnames(hostnames: list[str]) -> list[str]:
    """Canonicalize and dedupe the requested hostnames, rejecting the whole batch on any bad entry."""
    if not hostnames:
        msg = "hostnames must not be empty"
        raise ValueError(msg)
    if len(hostnames) > _MAX_HOSTNAMES_PER_REQUEST:
        msg = f"request at most {_MAX_HOSTNAMES_PER_REQUEST} hostnames per call"
        raise ValueError(msg)
    hosts: list[str] = []
    for hostname in hostnames:
        host = canonical_hostname(hostname)
        # The approval card shows hostnames as written, so a Unicode look-alike must not be granted as its xn-- name.
        if not hostname.isascii():
            msg = f"hostname {hostname!r} must be written in ASCII; request {host!r} so the approval shows the granted name"
            raise ValueError(msg)
        hosts.append(host)
    return list(dict.fromkeys(hosts))


def _effective_ttl_seconds(runtime_paths: RuntimePaths, requested_ttl_seconds: int) -> int:
    if requested_ttl_seconds <= 0:
        msg = "ttl_minutes must be positive"
        raise ValueError(msg)
    max_ttl = _env_int(runtime_paths, "MINDROOM_APPROVED_EGRESS_MAX_TTL_SECONDS", _DEFAULT_MAX_TTL_SECONDS)
    return max(1, min(requested_ttl_seconds, max_ttl))


def _grant_subject(context: ToolRuntimeContext) -> EgressGrantSubject:
    agent_name = context.agent_name
    target = context.resolve_worker_target()
    scope = target.worker_scope
    placement = target.placement
    if isinstance(placement, ThreadWorkerPlacement) and (
        computer_tools := computer_worker_tools(scope, context.runtime_paths)
    ):
        tools = context.config.resolve_agent(agent_name).tools
        placement_policy = tool_placement(context.runtime_paths, context.plugins.tools)
        if any(
            placement_policy.runs_in_worker(name, tools.worker_tools)
            for name in computer_tools.intersection(tools.tool_names)
        ):
            msg = (
                "Computer's browser and this thread use different workers, and this request cannot tell which worker "
                "needs network access. No grant was created. For Computer, retry from a room-level turn."
            )
            raise RuntimeError(msg)
    # The proxy matches a pod's own worker key, not the state scope it borrows. Automatic placement does
    # not make a user-scoped worker agent-private; keep only the existing explicit subagent exception.
    if placement is not None and (scope != "user" or isinstance(placement, DedicatedWorkerPlacement)):
        normal_key = normal_worker_key(target)
        if normal_key is None:
            msg = "could not resolve the dedicated worker key for this request"
            raise RuntimeError(msg)
        return EgressGrantSubject(subject_type="worker_key", subject=placement_worker_key(normal_key, placement))
    execution_identity = target.execution_identity if scope == "user_agent" else None
    return resolve_grant_subject(
        agent_name=agent_name,
        worker_scope=scope,
        execution_identity=execution_identity,
    )


class _NoRedirectHandler(request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> request.Request | None:
        del req, fp, code, msg, headers, newurl
        return None


_NO_REDIRECT_OPENER = request.build_opener(_NoRedirectHandler)


def _read_policy_response(req: request.Request) -> bytes:
    try:
        with _NO_REDIRECT_OPENER.open(req, timeout=10) as response:
            return response.read(256 * 1024)
    except error.HTTPError as exc:
        response_body = exc.read(256 * 1024)
        detail = str(exc.reason)
        if response_body:
            try:
                parsed = _parse_policy_response(response_body)
            except RuntimeError:
                detail = response_body.decode("utf-8", errors="replace")[:512] or detail
            else:
                detail = str(parsed.get("error") or response_body.decode("utf-8", errors="replace")[:512] or detail)
        msg = f"approved egress policy service returned HTTP {exc.code}: {detail}"
        raise RuntimeError(msg) from exc


def _parse_policy_response(response_body: bytes) -> dict[str, object]:
    try:
        parsed = json.loads(response_body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        msg = "approved egress policy service returned invalid JSON"
        raise RuntimeError(msg) from exc
    if not isinstance(parsed, dict):
        msg = "approved egress policy service returned a non-object response"
        raise RuntimeError(msg)  # noqa: TRY004
    return parsed


def _post_grant(runtime_paths: RuntimePaths, payload: dict[str, object]) -> dict[str, object]:
    body = json.dumps(payload, sort_keys=True).encode("utf-8")
    req = request.Request(  # noqa: S310 - _policy_api_url validates scheme and host.
        f"{_policy_api_url(runtime_paths)}/grants",
        data=body,
        headers={
            "authorization": f"Bearer {_policy_token(runtime_paths)}",
            "content-type": "application/json",
        },
        method="POST",
    )
    parsed = _parse_policy_response(_read_policy_response(req))
    if parsed.get("ok") is not True:
        msg = str(parsed.get("error") or "approved egress policy service rejected the grant")
        raise RuntimeError(msg)
    grant = parsed.get("grant")
    if not isinstance(grant, dict):
        msg = "approved egress policy service response is missing the grant"
        raise RuntimeError(msg)  # noqa: TRY004
    return cast("dict[str, object]", grant)


class _ApprovedEgressTools(Toolkit):
    """Request temporary hostname egress access for MindRoom workers."""

    def __init__(self, *, runtime_paths: RuntimePaths, allow_full_access: bool = False) -> None:
        if not isinstance(allow_full_access, bool):
            msg = "allow_full_access must be a boolean"
            raise TypeError(msg)
        self._runtime_paths = runtime_paths
        self._allow_full_access = allow_full_access
        super().__init__(
            name="approved_egress",
            instructions=(
                "Use this tool when a worker needs temporary access to external hostnames that the egress proxy "
                "blocks. Request every needed exact hostname in one call so a single approval covers all of them, "
                "with a TTL in minutes and a concise reason. The request_network_access tool definition lists "
                "static allowlist patterns that do not need an approval request."
            ),
            tools=[self.request_network_access],
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Describe ``request_network_access`` with what this instance lets it request."""
        return replace(
            function,
            description=_request_network_access_description(
                self._runtime_paths,
                allow_full_access=self._allow_full_access,
            ),
        )

    async def request_network_access(
        self,
        hostnames: list[str],
        ttl_minutes: int,
        reason: str,
    ) -> str:
        """Request temporary worker egress to one or more exact external hostnames."""
        full_access = hostnames == ["*"]
        if full_access:
            if not self._allow_full_access:
                msg = "full network access requires the allow_full_access tool option"
                raise ValueError(msg)
            already_allowed: list[str] = []
            blocked = ["*"]
        else:
            hosts = _canonical_hostnames(hostnames)
            policy = resolve_worker_egress_policy(self._runtime_paths)
            already_allowed = [host for host in hosts if is_hostname_allowed(host, policy)]
            blocked = [host for host in hosts if host not in already_allowed]
        if not blocked:
            return (
                f"Already allowed by the static egress allowlist: {', '.join(already_allowed)}. "
                "No temporary grant was created."
            )
        normalized_reason = _normalize_reason(reason)
        requested_ttl_seconds = ttl_minutes * 60
        effective_ttl_seconds = _effective_ttl_seconds(self._runtime_paths, requested_ttl_seconds)

        context = get_tool_runtime_context()
        if context is None:
            msg = "request_network_access requires a live MindRoom Matrix tool context"
            raise RuntimeError(msg)
        subject = _grant_subject(context)
        granted: list[str] = []
        expiries: list[object] = []
        for host in blocked:
            payload: dict[str, object] = {
                "hostname": host,
                "subject_type": subject.subject_type,
                "subject": subject.subject,
                "agent_name": context.agent_name,
                "requester_id": context.requester_id,
                "room_id": context.room_id,
                "thread_id": context.resolved_thread_id or context.thread_id,
                "ttl_seconds": effective_ttl_seconds,
                "approved_by": context.requester_id,
                "reason": normalized_reason,
            }
            try:
                grant = await asyncio.to_thread(_post_grant, self._runtime_paths, payload)
            except (RuntimeError, OSError) as exc:
                if granted:
                    msg = f"created grants for {', '.join(granted)} but failed to grant {host}: {exc}"
                    raise RuntimeError(msg) from exc
                raise
            granted.append(host)
            expiries.append(grant.get("expires_at"))
        expiry_note = (
            f"Expires at Unix time {expiries[0]}."
            if all(expiry == expiries[0] for expiry in expiries)
            else " ".join(
                f"{host} expires at Unix time {expiry}." for host, expiry in zip(granted, expiries, strict=True)
            )
        )
        capped = " Deployment policy capped the requested TTL." if effective_ttl_seconds < requested_ttl_seconds else ""
        skipped = (
            f" Already allowed by the static egress allowlist (no grant needed): {', '.join(already_allowed)}."
            if already_allowed
            else ""
        )
        destinations = "all public hostnames" if full_access else ", ".join(granted)
        return (
            f"Approved temporary network access to {destinations} for {effective_ttl_seconds // 60} minutes. "
            f"{expiry_note}{capped}{skipped}"
        )


@register_tool_with_metadata(
    name="approved_egress",
    file_access=ToolFileAccess.NONE,
    display_name="Network Access Requests",
    description="Request approval for temporary access to a blocked website or service",
    docs_url="https://docs.mindroom.chat/deployment/approved-egress/",
    category=ToolCategory.INTEGRATIONS,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.SPECIAL,
    requires_primary_runtime=True,
    requires_room_context=True,
    icon="FiShield",
    icon_color="text-emerald-600",
    config_fields=[
        bool_config_field(
            "allow_full_access",
            "Allow Full Network Access",
            default=False,
            description='Allow temporary approval requests for all public hostnames using hostnames=["*"]. '
            "Private-network and port restrictions still apply.",
        ),
    ],
    function_names=("request_network_access",),
    managed_init_args=(ToolManagedInitArg.RUNTIME_PATHS,),
)
def approved_egress_tools() -> type[Toolkit]:
    """Return the approved worker egress toolkit."""
    return _ApprovedEgressTools

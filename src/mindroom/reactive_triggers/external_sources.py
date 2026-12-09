"""Shared external event source verification, normalization, and fan-out."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ValidationError

from mindroom.config.triggers import (
    Ed25519EventSourceConfig,
    ExternalEventSourceConfig,
    GitHubEventSourceConfig,
    HmacEventSourceConfig,
)
from mindroom.credentials.environment import get_secret_from_env
from mindroom.delivery_replay import DeliveryReplayStore, DeliveryReplayStoreError
from mindroom.external_triggers.auth import (
    TriggerAuthError,
    TriggerSignatureHeaders,
    verify_trigger_request,
)
from mindroom.external_triggers.models import ExternalTriggerPayload
from mindroom.external_triggers.policy import is_source_subscriber_allowed
from mindroom.reactive_triggers.github_pr import nudge_github_pr_watches_for_webhook
from mindroom.reactive_triggers.matching import lookup_data_key, matches_external_event
from mindroom.reactive_triggers.models import ExternalEventSourceSpec, TriggerEvent
from mindroom.turn_restrictions import AUTOMATION_WRITE_CAPABILITY

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.reactive_triggers.store import ReactiveTriggerStore

__all__ = [
    "EventSourceIgnoredReason",
    "ExternalSourceAuthError",
    "ExternalSourceBadRequestError",
    "ExternalSourceReplayError",
    "ExternalSourceUnavailableError",
    "IgnoredExternalEvent",
    "check_external_event_source_access",
    "event_source_replay_store",
    "fan_out_external_event",
    "validate_subscription_against_source",
    "verify_and_normalize_ed25519_event",
    "verify_and_normalize_github_webhook",
    "verify_and_normalize_hmac_webhook",
]

_MAX_GITHUB_DELIVERY_BYTES = 256
_MAX_TITLE_CHARS = 500
_MAX_SUMMARY_CHARS = 2000

EventSourceIgnoredReason = Literal["repository_missing", "repository_not_allowed", "event_not_allowed"]


@dataclass(frozen=True, slots=True)
class IgnoredExternalEvent:
    """Authenticated delivery outside the event source's scope."""

    event_id: str
    reason: EventSourceIgnoredReason


class ExternalSourceAuthError(RuntimeError):
    """Raised when an external event source request fails authentication (HTTP 401)."""


class ExternalSourceBadRequestError(RuntimeError):
    """Raised when an external event source request is malformed (HTTP 400 / 422)."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class ExternalSourceReplayError(RuntimeError):
    """Raised when an external event source signature nonce is replayed (HTTP 409)."""


class ExternalSourceUnavailableError(RuntimeError):
    """Raised when an external event source dependency or secret is unavailable (HTTP 503)."""


def event_source_replay_store(runtime_paths: RuntimePaths) -> DeliveryReplayStore:
    """Return the dedicated replay store for shared Ed25519 event sources."""
    control_root = runtime_paths.control_state_root
    if control_root is None:
        msg = "Event source replay store requires primary control state"
        raise ExternalSourceUnavailableError(msg)
    return DeliveryReplayStore(root=control_root / "event_source_replay")


def validate_subscription_against_source(
    source: ExternalEventSourceConfig,
    *,
    kind: str,
    match: Mapping[str, str | bool | int | list[str]],
) -> None:
    """Validate that a rule's event kind and structured match filters fit source allowlists."""
    stripped_kind = kind.strip()
    if not stripped_kind:
        msg = "Event kind must not be empty"
        raise ValueError(msg)

    if isinstance(source, GitHubEventSourceConfig):
        base_event = stripped_kind.split(".", 1)[0]
        if base_event not in source.allowed_events:
            msg = f"GitHub event {base_event!r} is not allowed for this event source"
            raise ValueError(msg)
        if "repo" in match:
            repo_value = match["repo"]
            if not isinstance(repo_value, str):
                msg = "GitHub repo match value must be a string"
                raise ValueError(msg)
            if repo_value not in source.allowed_repos:
                msg = f"Repository {repo_value!r} is not allowed for this event source"
                raise ValueError(msg)
        return

    if (
        isinstance(source, (Ed25519EventSourceConfig, HmacEventSourceConfig))
        and source.allowed_kinds
        and stripped_kind not in source.allowed_kinds
    ):
        msg = f"Event kind {stripped_kind!r} is not allowed for this event source"
        raise ValueError(msg)


def check_external_event_source_access(
    *,
    owner_user_id: str,
    source_spec: ExternalEventSourceSpec,
    event: TriggerEvent,
    config: Config,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Recheck shared external event source existence, subscriber allowlist, and event/repo grants."""
    if source_spec.is_registered or (source := config.triggers.event_sources.get(source_spec.source_id)) is None:
        return "source_removed"
    if not is_source_subscriber_allowed(source, owner_user_id, config, runtime_paths):
        return "source_subscriber_revoked"
    try:
        validate_subscription_against_source(source, kind=source_spec.kind, match=source_spec.match)
    except ValueError:
        return "source_grant_revoked"
    if isinstance(source, GitHubEventSourceConfig):
        repo = event.data.get("repo")
        base_event = event.kind.split(".", 1)[0]
        if (
            not isinstance(repo, str)
            or not any(allowed.lower() == repo.lower() for allowed in source.allowed_repos)
            or base_event not in source.allowed_events
        ):
            return "source_grant_revoked"
    elif (
        isinstance(source, (Ed25519EventSourceConfig, HmacEventSourceConfig))
        and source.allowed_kinds
        and event.kind not in source.allowed_kinds
    ):
        return "source_grant_revoked"
    return None


def verify_and_normalize_github_webhook(
    *,
    source_id: str,
    source: GitHubEventSourceConfig,
    headers: Mapping[str, str],
    body: bytes,
    runtime_paths: RuntimePaths,
    now: float | None = None,
) -> TriggerEvent | IgnoredExternalEvent:
    """Verify a GitHub HMAC-SHA256 webhook and normalize it if in scope."""
    normalized_headers = {name.lower(): value for name, value in headers.items()}

    secret = get_secret_from_env(source.secret_env, runtime_paths=runtime_paths)
    if secret is None or not secret.strip():
        msg = "GitHub webhook secret is not configured"
        raise ExternalSourceUnavailableError(msg)

    delivery_id = normalized_headers.get("x-github-delivery", "").strip()
    if not delivery_id:
        msg = "Missing X-GitHub-Delivery header"
        raise ExternalSourceBadRequestError(msg)
    if len(delivery_id.encode("utf-8")) > _MAX_GITHUB_DELIVERY_BYTES:
        msg = "X-GitHub-Delivery header exceeds maximum length"
        raise ExternalSourceBadRequestError(msg)

    gh_event = normalized_headers.get("x-github-event", "").strip()
    if not gh_event:
        msg = "Missing X-GitHub-Event header"
        raise ExternalSourceBadRequestError(msg)

    _verify_github_signature(normalized_headers, body=body, secret=secret)

    payload = _parse_json_object(body)
    if gh_event not in source.allowed_events:
        return IgnoredExternalEvent(event_id=delivery_id, reason="event_not_allowed")

    repo = _extract_allowed_github_repo(payload, source, delivery_id=delivery_id)
    if isinstance(repo, IgnoredExternalEvent):
        return repo
    kind, data, title, summary = _normalize_github_payload(gh_event, repo, payload)

    return TriggerEvent(
        source_type="external_event",
        source_id=source_id,
        kind=kind,
        event_id=delivery_id,
        timestamp=time.time() if now is None else now,
        actor=_optional_str(_mapping(payload.get("sender")).get("login")),
        title=title,
        summary=summary,
        data=data,
    )


def verify_and_normalize_ed25519_event(
    *,
    source_id: str,
    source: Ed25519EventSourceConfig,
    path: str,
    headers: Mapping[str, str],
    body: bytes,
    replay_store: DeliveryReplayStore,
    now: float | None = None,
    method: str = "POST",
) -> TriggerEvent | IgnoredExternalEvent:
    """Verify an Ed25519-signed event, claim its nonce, and normalize it if in scope."""
    current_time = time.time() if now is None else now

    try:
        signature_headers = TriggerSignatureHeaders.from_mapping(headers)
        verify_trigger_request(
            method=method,
            path=path,
            body=body,
            headers=signature_headers,
            expected_key_id=source.key_id,
            public_key_b64=source.public_key,
            replay_window_seconds=source.replay_window_seconds,
            now=int(current_time),
        )
    except TriggerAuthError as exc:
        msg = "Invalid event source signature"
        raise ExternalSourceAuthError(msg) from exc

    try:
        claimed = replay_store.claim_nonce(
            f"event_source:{source_id}",
            signature_headers.nonce,
            now=int(current_time),
            ttl_seconds=source.replay_window_seconds,
        )
    except DeliveryReplayStoreError as exc:
        msg = "Event source replay store is not available"
        raise ExternalSourceUnavailableError(msg) from exc

    if not claimed:
        msg = "Event source nonce has already been used"
        raise ExternalSourceReplayError(msg)

    try:
        payload = ExternalTriggerPayload.model_validate_json(body)
    except ValidationError as exc:
        msg = "Invalid event source payload"
        raise ExternalSourceBadRequestError(msg, status_code=422) from exc

    # Only direct trigger heartbeats may omit the message.
    if not payload.message:
        msg = "Invalid event source payload"
        raise ExternalSourceBadRequestError(msg, status_code=422)

    event_id = payload.event_id or signature_headers.nonce
    if source.allowed_kinds and payload.kind not in source.allowed_kinds:
        return IgnoredExternalEvent(event_id=event_id, reason="event_not_allowed")

    return TriggerEvent(
        source_type="external_event",
        source_id=source_id,
        kind=payload.kind,
        event_id=event_id,
        timestamp=current_time,
        title=payload.title,
        text=payload.message,
        data=dict(payload.data),
    )


def verify_and_normalize_hmac_webhook(
    *,
    source_id: str,
    source: HmacEventSourceConfig,
    headers: Mapping[str, str],
    body: bytes,
    runtime_paths: RuntimePaths,
    now: float | None = None,
) -> TriggerEvent | IgnoredExternalEvent:
    """Verify a generic HMAC-SHA256 webhook and normalize it if in scope."""
    normalized_headers = {name.lower(): value for name, value in headers.items()}

    secret = get_secret_from_env(source.secret_env, runtime_paths=runtime_paths)
    if secret is None or not secret.strip():
        msg = "HMAC webhook secret is not configured"
        raise ExternalSourceUnavailableError(msg)

    _verify_hmac_signature(
        normalized_headers,
        header_name=source.signature_header,
        prefix=source.signature_prefix,
        body=body,
        secret=secret,
    )

    payload = _parse_json_object(body, source_label="HMAC webhook")

    if source.kind_header is not None:
        resolved_kind = normalized_headers.get(source.kind_header.lower(), "").strip()
        if not resolved_kind:
            msg = f"Missing {source.kind_header} header"
            raise ExternalSourceBadRequestError(msg)
    else:
        raw_kind = lookup_data_key(payload, source.kind_field)
        if not isinstance(raw_kind, str) or not raw_kind.strip():
            msg = f"Missing or invalid {source.kind_field!r} event kind in HMAC webhook payload"
            raise ExternalSourceBadRequestError(msg)
        resolved_kind = raw_kind.strip()

    event_id = _resolve_hmac_event_id(normalized_headers, source=source, payload=payload, body=body)
    if len(event_id.encode("utf-8")) > _MAX_GITHUB_DELIVERY_BYTES:
        msg = "Event ID exceeds maximum length"
        raise ExternalSourceBadRequestError(msg)
    if source.allowed_kinds and resolved_kind not in source.allowed_kinds:
        return IgnoredExternalEvent(event_id=event_id, reason="event_not_allowed")

    return TriggerEvent(
        source_type="external_event",
        source_id=source_id,
        kind=resolved_kind,
        event_id=event_id,
        timestamp=time.time() if now is None else now,
        actor=_optional_str(payload.get("actor")),
        title=_clip_text(_optional_str(payload.get("title")), _MAX_TITLE_CHARS),
        summary=_clip_text(_optional_str(payload.get("summary")), _MAX_SUMMARY_CHARS),
        text=_clip_text(_optional_str(payload.get("text")), _MAX_SUMMARY_CHARS),
        data=dict(payload),
    )


def fan_out_external_event(
    *,
    source_id: str,
    source: ExternalEventSourceConfig,
    event: TriggerEvent,
    store: ReactiveTriggerStore,
    config: Config,
    runtime_paths: RuntimePaths,
    now: float | None = None,
    on_github_pr_nudged: Callable[[], None] | None = None,
) -> int:
    """Enqueue deduplicated firings for all matching, authorized, unexpired rules subscribed to source_id."""
    current_time = time.time() if now is None else now
    verified_event = event.model_copy(
        update={
            "verified_source_kind": source.kind,
            "denied_capabilities": tuple(sorted({AUTOMATION_WRITE_CAPABILITY, *event.denied_capabilities})),
        },
    )
    matched_count = 0
    for rule in store.list_active_external_rules(source_id, current_time, registered=False):
        assert isinstance(rule.source, ExternalEventSourceSpec)
        if not is_source_subscriber_allowed(source, rule.owner_user_id, config, runtime_paths):
            continue
        if not matches_external_event(rule.source, event):
            continue
        if store.enqueue_firing(
            rule.trigger_id,
            verified_event.event_id,
            verified_event,
            expected_rule_uid=rule.rule_uid,
        ):
            matched_count += 1
    repo = event.data.get("repo") if event.kind.split(".", 1)[0] != "ping" else None
    if isinstance(source, GitHubEventSourceConfig) and isinstance(repo, str) and repo:
        nudged = nudge_github_pr_watches_for_webhook(
            source_id=source_id,
            source=source,
            repo=repo,
            store=store,
            config=config,
            runtime_paths=runtime_paths,
            now=current_time,
        )
        if nudged > 0 and on_github_pr_nudged is not None:
            on_github_pr_nudged()
    return matched_count


def _verify_github_signature(headers: Mapping[str, str], *, body: bytes, secret: str) -> None:
    signature_header = headers.get("x-hub-signature-256", "").strip()
    if not signature_header.startswith("sha256="):
        msg = "Invalid GitHub webhook signature"
        raise ExternalSourceAuthError(msg)
    provided = signature_header.removeprefix("sha256=")
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode("ascii"), provided.encode("utf-8", "surrogateescape")):
        msg = "Invalid GitHub webhook signature"
        raise ExternalSourceAuthError(msg)


def _verify_hmac_signature(
    headers: Mapping[str, str],
    *,
    header_name: str,
    prefix: str,
    body: bytes,
    secret: str,
) -> None:
    raw_signature = headers.get(header_name.lower(), "").strip()
    if not raw_signature or (prefix and not raw_signature.startswith(prefix)):
        msg = "Invalid HMAC webhook signature"
        raise ExternalSourceAuthError(msg)
    provided = raw_signature.removeprefix(prefix).lower() if prefix else raw_signature.lower()
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode("ascii"), provided.encode("utf-8", "surrogateescape")):
        msg = "Invalid HMAC webhook signature"
        raise ExternalSourceAuthError(msg)


def _resolve_hmac_event_id(
    headers: Mapping[str, str],
    *,
    source: HmacEventSourceConfig,
    payload: Mapping[str, Any],
    body: bytes,
) -> str:
    if source.event_id_header is not None:
        header_id = headers.get(source.event_id_header.lower(), "").strip()
        if header_id:
            return header_id
    for key in ("event_id", "id"):
        candidate = payload.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return str(candidate)
    return f"sha256:{hashlib.sha256(body).hexdigest()[:32]}"


def _parse_json_object(body: bytes, *, source_label: str = "GitHub webhook") -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"{source_label} body must be valid JSON"
        raise ExternalSourceBadRequestError(msg) from exc
    if not isinstance(parsed, dict):
        msg = f"{source_label} body must be a JSON object"
        raise ExternalSourceBadRequestError(msg)
    return parsed


def _extract_allowed_github_repo(
    payload: Mapping[str, Any],
    source: GitHubEventSourceConfig,
    *,
    delivery_id: str,
) -> str | IgnoredExternalEvent:
    repository = payload.get("repository")
    if repository is None:
        return IgnoredExternalEvent(event_id=delivery_id, reason="repository_missing")
    if not isinstance(repository, Mapping):
        msg = "Invalid repository in GitHub webhook payload"
        raise ExternalSourceBadRequestError(msg)
    repo = _optional_str(repository.get("full_name"))
    if repo is None:
        msg = "Missing or invalid repository.full_name in GitHub webhook payload"
        raise ExternalSourceBadRequestError(msg)
    repo_lower = repo.lower()
    canonical_repo = next(
        (allowed for allowed in source.allowed_repos if allowed.lower() == repo_lower),
        None,
    )
    if canonical_repo is None:
        return IgnoredExternalEvent(event_id=delivery_id, reason="repository_not_allowed")
    return canonical_repo


_REQUIRED_GITHUB_OBJECT_KEYS: dict[str, tuple[str, ...]] = {
    "pull_request": ("pull_request",),
    "pull_request_review": ("review",),
    "pull_request_review_comment": ("pull_request", "comment"),
    "issues": ("issue",),
    "issue_comment": ("issue", "comment"),
    "release": ("release",),
    "check_run": ("check_run",),
    "check_suite": ("check_suite",),
    "workflow_run": ("workflow_run",),
}


def _normalize_github_payload(
    gh_event: str,
    repo: str,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    for key in _REQUIRED_GITHUB_OBJECT_KEYS.get(gh_event, ()):
        if not isinstance(payload.get(key), dict):
            msg = f"Missing or invalid {key!r} object for GitHub {gh_event!r} webhook"
            raise ExternalSourceBadRequestError(msg)
    action = _optional_str(payload.get("action"))
    normalizer = _GITHUB_EVENT_NORMALIZERS.get(gh_event)
    if normalizer is not None:
        return normalizer(repo, action, payload)
    kind = f"{gh_event}.{action}" if action else gh_event
    data = _clean_data({"repo": repo, "action": action})
    return kind, data, None, None


def _normalize_pull_request(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    pr = _mapping(payload.get("pull_request"))
    merged = pr.get("merged") is True
    if action == "closed" and merged:
        kind = "pull_request.merged"
    elif action:
        kind = f"pull_request.{action}"
    else:
        kind = "pull_request"
    head = _mapping(pr.get("head"))
    base = _mapping(pr.get("base"))
    user = _mapping(pr.get("user"))
    data = _clean_data(
        {
            "repo": repo,
            "number": pr.get("number"),
            "action": action,
            "merged": merged,
            "branch": head.get("ref"),
            "base_branch": base.get("ref"),
            "author": user.get("login"),
            "sha": pr.get("merge_commit_sha") or head.get("sha"),
            "url": pr.get("html_url"),
        },
    )
    title = _clip_text(pr.get("title"), _MAX_TITLE_CHARS)
    summary = _clip_text(pr.get("body"), _MAX_SUMMARY_CHARS)
    return kind, data, title, summary


def _normalize_pull_request_review(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    pr = _mapping(payload.get("pull_request"))
    review = _mapping(payload.get("review"))
    kind = f"pull_request_review.{action}" if action else "pull_request_review"
    data = _clean_data(
        {
            "repo": repo,
            "number": pr.get("number"),
            "action": action,
            "state": review.get("state"),
            "author": _mapping(review.get("user")).get("login"),
            "url": review.get("html_url"),
        },
    )
    title = _clip_text(pr.get("title"), _MAX_TITLE_CHARS)
    summary = _clip_text(review.get("body"), _MAX_SUMMARY_CHARS)
    return kind, data, title, summary


def _normalize_pull_request_review_comment(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    pr = _mapping(payload.get("pull_request"))
    comment = _mapping(payload.get("comment"))
    kind = f"pull_request_review_comment.{action}" if action else "pull_request_review_comment"
    data = _clean_data(
        {
            "repo": repo,
            "number": _optional_int(pr.get("number")),
            "action": action,
            "author": _mapping(comment.get("user")).get("login"),
            "comment_id": _optional_int(comment.get("id")),
            "review_id": _optional_int(comment.get("pull_request_review_id")),
            "path": comment.get("path"),
            "url": comment.get("html_url") or pr.get("html_url"),
        },
    )
    title = _clip_text(pr.get("title"), _MAX_TITLE_CHARS)
    summary = _clip_text(comment.get("body"), _MAX_SUMMARY_CHARS)
    return kind, data, title, summary


def _normalize_issues(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    issue = _mapping(payload.get("issue"))
    kind = f"issues.{action}" if action else "issues"
    data = _clean_data(
        {
            "repo": repo,
            "number": issue.get("number"),
            "action": action,
            "author": _mapping(issue.get("user")).get("login"),
            "url": issue.get("html_url"),
        },
    )
    title = _clip_text(issue.get("title"), _MAX_TITLE_CHARS)
    summary = _clip_text(issue.get("body"), _MAX_SUMMARY_CHARS)
    return kind, data, title, summary


def _normalize_issue_comment(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    issue = _mapping(payload.get("issue"))
    comment = _mapping(payload.get("comment"))
    kind = f"issue_comment.{action}" if action else "issue_comment"
    data = _clean_data(
        {
            "repo": repo,
            "number": _optional_int(issue.get("number")),
            "action": action,
            "author": _mapping(comment.get("user")).get("login"),
            "comment_id": _optional_int(comment.get("id")),
            "is_pull_request": isinstance(issue.get("pull_request"), Mapping),
            "url": comment.get("html_url") or issue.get("html_url"),
        },
    )
    title = _clip_text(issue.get("title"), _MAX_TITLE_CHARS)
    summary = _clip_text(comment.get("body"), _MAX_SUMMARY_CHARS)
    return kind, data, title, summary


def _normalize_release(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    rel = _mapping(payload.get("release"))
    kind = f"release.{action}" if action else "release"
    data = _clean_data(
        {
            "repo": repo,
            "tag": rel.get("tag_name"),
            "action": action,
            "prerelease": rel.get("prerelease") is True,
            "author": _mapping(rel.get("author")).get("login"),
            "url": rel.get("html_url"),
        },
    )
    title = _clip_text(rel.get("name") or rel.get("tag_name"), _MAX_TITLE_CHARS)
    summary = _clip_text(rel.get("body"), _MAX_SUMMARY_CHARS)
    return kind, data, title, summary


def _first_pull_request_number(pull_requests: object) -> int | None:
    if not isinstance(pull_requests, list):
        return None
    for pull_request in pull_requests:
        number = _optional_int(_mapping(pull_request).get("number"))
        if number is not None:
            return number
    return None


def _normalize_check_run(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    cr = _mapping(payload.get("check_run"))
    kind = f"check_run.{action}" if action else "check_run"
    check_suite = _mapping(cr.get("check_suite"))
    data = _clean_data(
        {
            "repo": repo,
            "id": _optional_int(cr.get("id")),
            "action": action,
            "status": cr.get("status"),
            "conclusion": cr.get("conclusion"),
            "branch": check_suite.get("head_branch"),
            "sha": cr.get("head_sha"),
            "check_suite_id": _optional_int(check_suite.get("id")),
            "number": _first_pull_request_number(cr.get("pull_requests")),
            "url": cr.get("html_url") or cr.get("url"),
        },
    )
    output = _mapping(cr.get("output"))
    # Check names can include expression values such as PR titles, so they stay untrusted text.
    check_name = _optional_str(cr.get("name"))
    output_title = _optional_str(output.get("title"))
    title = _clip_text(check_name or output_title, _MAX_TITLE_CHARS)
    summary = _clip_text(
        output.get("summary") or (output_title if check_name else None),
        _MAX_SUMMARY_CHARS,
    )
    return kind, data, title, summary


def _normalize_check_suite(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    cs = _mapping(payload.get("check_suite"))
    kind = f"check_suite.{action}" if action else "check_suite"
    data = _clean_data(
        {
            "repo": repo,
            "id": cs.get("id"),
            "action": action,
            "status": cs.get("status"),
            "conclusion": cs.get("conclusion"),
            "branch": cs.get("head_branch"),
            "sha": cs.get("head_sha"),
            "url": cs.get("url"),
        },
    )
    title = _clip_text(_mapping(cs.get("head_commit")).get("message"), _MAX_TITLE_CHARS)
    return kind, data, title, None


def _normalize_workflow_run(
    repo: str,
    action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    run = _mapping(payload.get("workflow_run"))
    kind = f"workflow_run.{action}" if action else "workflow_run"
    data = _clean_data(
        {
            "repo": repo,
            "id": run.get("id"),
            "action": action,
            "workflow": _mapping(payload.get("workflow")).get("path") or run.get("path"),
            "event": run.get("event"),
            "status": run.get("status"),
            "conclusion": run.get("conclusion"),
            "branch": run.get("head_branch"),
            "sha": run.get("head_sha"),
            "run_number": run.get("run_number"),
            "actor": _mapping(run.get("triggering_actor")).get("login") or _mapping(run.get("actor")).get("login"),
            "url": run.get("html_url"),
        },
    )
    # The run name can carry workflow_dispatch inputs, so it stays untrusted text.
    title = _clip_text(run.get("display_title") or run.get("name"), _MAX_TITLE_CHARS)
    return kind, data, title, None


def _normalize_push(
    repo: str,
    _action: str | None,
    payload: Mapping[str, Any],
) -> tuple[str, dict[str, str | int | bool], str | None, str | None]:
    ref = payload.get("ref")
    branch = ref.removeprefix("refs/heads/") if isinstance(ref, str) and ref.startswith("refs/heads/") else None
    data = _clean_data(
        {
            "repo": repo,
            "ref": ref,
            "branch": branch,
            "after": payload.get("after"),
            "pusher": _mapping(payload.get("pusher")).get("name"),
            "url": payload.get("compare"),
        },
    )
    title = _clip_text(_mapping(payload.get("head_commit")).get("message"), _MAX_TITLE_CHARS)
    return "push", data, title, None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _optional_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _clip_text(value: object, max_chars: int) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value[:max_chars]


def _clean_data(values: Mapping[str, object]) -> dict[str, str | int | bool]:
    return {key: value for key, value in values.items() if isinstance(value, str | int | bool)}


_GITHUB_EVENT_NORMALIZERS: dict[
    str,
    Callable[[str, str | None, Mapping[str, Any]], tuple[str, dict[str, str | int | bool], str | None, str | None]],
] = {
    "pull_request": _normalize_pull_request,
    "pull_request_review": _normalize_pull_request_review,
    "pull_request_review_comment": _normalize_pull_request_review_comment,
    "issues": _normalize_issues,
    "issue_comment": _normalize_issue_comment,
    "release": _normalize_release,
    "check_run": _normalize_check_run,
    "check_suite": _normalize_check_suite,
    "workflow_run": _normalize_workflow_run,
    "push": _normalize_push,
}

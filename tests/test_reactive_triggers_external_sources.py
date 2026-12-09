"""Tests for shared external event sources (GitHub HMAC-SHA256 + Ed25519 fan-out API)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sqlite3
import time
from typing import TYPE_CHECKING, cast

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.testclient import TestClient

from mindroom.api import config_lifecycle
from mindroom.api import main as api_main
from mindroom.api.app_state import app_state
from mindroom.config.main import Config
from mindroom.config.triggers import (
    Ed25519EventSourceConfig,
    GitHubEventSourceConfig,
    HmacEventSourceConfig,
)
from mindroom.constants import RuntimePaths, resolve_primary_runtime_paths
from mindroom.external_triggers.auth import sign_trigger_request
from mindroom.external_triggers.policy import is_source_subscriber_allowed
from mindroom.external_triggers.store import ExternalTriggerStore, ExternalTriggerTarget, external_trigger_replay_store
from mindroom.reactive_triggers import external_sources
from mindroom.reactive_triggers.external_sources import (
    ExternalSourceAuthError,
    ExternalSourceBadRequestError,
    ExternalSourceReplayError,
    ExternalSourceUnavailableError,
    IgnoredExternalEvent,
    check_external_event_source_access,
    event_source_replay_store,
    fan_out_external_event,
    validate_subscription_against_source,
    verify_and_normalize_ed25519_event,
    verify_and_normalize_github_webhook,
    verify_and_normalize_hmac_webhook,
)
from mindroom.reactive_triggers.matching import matches_external_event
from mindroom.reactive_triggers.models import (
    ExternalEventSourceSpec,
    GitHubPRCheckpoint,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from tests.runtime_fakes import bind_test_embedded_runtime

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.bot import AgentBot

_ADMIN = "@admin:example.org"
_TRIGGER_ADMIN = "@trigadmin:example.org"
_ALICE = "@alice:example.org"
_ALICE_ALIAS = "@alice_tg:example.org"
_BOB = "@bob:example.org"
_ROOM = "!room:example.org"
_GH_SECRET_ENV = "GITHUB_WEBHOOK_SECRET"  # noqa: S105 - env var name, not a secret
_GH_SECRET = "super-secret-github-hmac-token"  # noqa: S105 - test fixture secret
_GH_WRONG_SECRET = "wrong-secret"  # noqa: S105 - test fixture secret


def _public_key_b64(private_key: Ed25519PrivateKey) -> str:
    raw = private_key.public_key().public_bytes(encoding=Encoding.Raw, format=PublicFormat.Raw)
    return base64.b64encode(raw).decode("ascii")


def _github_signature(body: bytes, secret: str = _GH_SECRET) -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def _runtime_paths(tmp_path: Path, *, env: dict[str, str] | None = None) -> RuntimePaths:
    process_env = {"MATRIX_HOMESERVER": "https://example.org", "MATRIX_SERVER_NAME": "example.org"}
    if env:
        process_env.update(env)
    return resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env=process_env,
    )


def _config(
    *,
    event_sources: dict[str, object] | None = None,
    enabled: bool = True,
    reactive_enabled: bool = True,
) -> Config:
    return Config.model_validate(
        {
            "administrators": [_ADMIN],
            "authorization": {
                "aliases": {_ALICE: [_ALICE_ALIAS]},
            },
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "router": {"model": "default"},
            "triggers": {
                "enabled": enabled,
                "reactive_enabled": reactive_enabled,
                "admin_users": [_TRIGGER_ADMIN],
                "event_sources": event_sources or {},
            },
        },
    )


def _github_source(
    *,
    secret_env: str = _GH_SECRET_ENV,
    allowed_repos: list[str] | None = None,
    allowed_events: list[str] | None = None,
    subscribers: list[str] | None = None,
    max_body_bytes: int = 262144,
) -> GitHubEventSourceConfig:
    kwargs: dict[str, object] = {
        "secret_env": secret_env,
        "allowed_repos": allowed_repos if allowed_repos is not None else ["mindroom-ai/mindroom"],
        "subscribers": subscribers if subscribers is not None else [_ALICE],
        "max_body_bytes": max_body_bytes,
    }
    if allowed_events is not None:
        kwargs["allowed_events"] = allowed_events
    return GitHubEventSourceConfig.model_validate(kwargs)


def _ed25519_source(
    private_key: Ed25519PrivateKey,
    *,
    key_id: str = "ci-key",
    allowed_kinds: list[str] | None = None,
    subscribers: list[str] | None = None,
    replay_window_seconds: int = 300,
    max_body_bytes: int = 65536,
) -> Ed25519EventSourceConfig:
    return Ed25519EventSourceConfig(
        public_key=_public_key_b64(private_key),
        key_id=key_id,
        allowed_kinds=allowed_kinds or [],
        subscribers=subscribers if subscribers is not None else [_ALICE],
        replay_window_seconds=replay_window_seconds,
        max_body_bytes=max_body_bytes,
    )


def _make_external_rule(
    *,
    trigger_id: str,
    owner_user_id: str = _ALICE,
    source_id: str = "github",
    kind: str = "pull_request.merged",
    match: dict[str, str | bool | int] | None = None,
    enabled: bool = True,
    expires_at: float | None = None,
) -> ReactiveTriggerRecord:
    return ReactiveTriggerRecord(
        trigger_id=trigger_id,
        owner_user_id=owner_user_id,
        source=ExternalEventSourceSpec(
            source_id=source_id,
            kind=kind,
            match=match or {},
        ),
        target=TriggerTargetSpec(
            agent="code",
            room_id=_ROOM,
            prompt="Handle external event",
        ),
        enabled=enabled,
        expires_at=expires_at,
        created_at=1000.0,
        updated_at=1000.0,
    )


# ---------------------------------------------------------------------------
# Subscriber authorization & subscription validation
# ---------------------------------------------------------------------------


def test_is_source_subscriber_allowed_checks_subscribers_admins_and_aliases(tmp_path: Path) -> None:
    """Subscribers, trigger/platform admins, and equivalent bridge aliases are allowed; others denied."""
    config = _config()
    runtime_paths = _runtime_paths(tmp_path)
    source = _github_source(subscribers=[_ALICE])

    assert is_source_subscriber_allowed(source, _ALICE, config, runtime_paths) is True
    assert is_source_subscriber_allowed(source, _ALICE_ALIAS, config, runtime_paths) is True
    assert is_source_subscriber_allowed(source, _ADMIN, config, runtime_paths) is True
    assert is_source_subscriber_allowed(source, _TRIGGER_ADMIN, config, runtime_paths) is True
    assert is_source_subscriber_allowed(source, _BOB, config, runtime_paths) is False

    # Alias listed in source.subscribers also authorizes the canonical owner ID.
    aliased_source = _github_source(subscribers=[_ALICE_ALIAS])
    assert is_source_subscriber_allowed(aliased_source, _ALICE, config, runtime_paths) is True
    assert is_source_subscriber_allowed(aliased_source, _BOB, config, runtime_paths) is False

    # Empty subscribers list is fail-closed for non-admins, still allows admins.
    closed_source = _github_source(subscribers=[])
    assert is_source_subscriber_allowed(closed_source, _ALICE, config, runtime_paths) is False
    assert is_source_subscriber_allowed(closed_source, _ADMIN, config, runtime_paths) is True


def test_validate_subscription_against_github_source() -> None:
    """GitHub subscriptions enforce allowed_events on base event and exact allowed_repos matching."""
    source = _github_source(
        allowed_repos=["MindRoom-AI/MindRoom"],
        allowed_events=["pull_request", "push"],
    )

    validate_subscription_against_source(
        source,
        kind="pull_request.merged",
        match={"repo": "MindRoom-AI/MindRoom", "number": 42},
    )
    validate_subscription_against_source(source, kind="push", match={})

    # Mismatched casing is rejected so validated rules match matches_external_event's exact equality
    with pytest.raises(ValueError, match="Repository"):
        validate_subscription_against_source(
            source,
            kind="pull_request.merged",
            match={"repo": "mindroom-ai/mindroom"},
        )

    with pytest.raises(ValueError, match="allowed"):
        validate_subscription_against_source(source, kind="issues.opened", match={})

    with pytest.raises(ValueError, match="Repository"):
        validate_subscription_against_source(
            source,
            kind="pull_request.merged",
            match={"repo": "other-org/private-repo"},
        )

    with pytest.raises(ValueError, match="string"):
        validate_subscription_against_source(
            source,
            kind="pull_request.merged",
            match={"repo": 123},
        )


def test_validate_subscription_against_ed25519_source() -> None:
    """Ed25519 subscriptions enforce allowed_kinds when non-empty and allow any kind when empty."""
    key = Ed25519PrivateKey.generate()
    open_source = _ed25519_source(key, allowed_kinds=[])
    validate_subscription_against_source(open_source, kind="deploy.finished", match={"env": "prod"})

    restricted_source = _ed25519_source(key, allowed_kinds=["deploy.finished", "deploy.failed"])
    validate_subscription_against_source(restricted_source, kind="deploy.finished", match={})
    with pytest.raises(ValueError, match="allowed"):
        validate_subscription_against_source(restricted_source, kind="other.event", match={})


# ---------------------------------------------------------------------------
# GitHub HMAC-SHA256 verification and payload normalization
# ---------------------------------------------------------------------------


def test_github_webhook_missing_secret_raises_unavailable_without_leaking(tmp_path: Path) -> None:
    """Missing or blank webhook secret raises ExternalSourceUnavailableError."""
    source = _github_source(secret_env=_GH_SECRET_ENV)
    runtime_paths = _runtime_paths(tmp_path)
    body = json.dumps({"repository": {"full_name": "mindroom-ai/mindroom"}}).encode("utf-8")

    with pytest.raises(ExternalSourceUnavailableError, match="not configured"):
        verify_and_normalize_github_webhook(
            source_id="github",
            source=source,
            headers={
                "X-GitHub-Delivery": "deliv-1",
                "X-GitHub-Event": "push",
                "X-Hub-Signature-256": _github_signature(body),
            },
            body=body,
            runtime_paths=runtime_paths,
        )


def test_github_webhook_header_and_signature_validation(tmp_path: Path) -> None:
    """GitHub verification rejects missing headers, oversized delivery ID, bad signatures, and bad JSON."""
    source = _github_source()
    runtime_paths = _runtime_paths(tmp_path, env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET})
    body = json.dumps({"repository": {"full_name": "mindroom-ai/mindroom"}}).encode("utf-8")
    sig = _github_signature(body)

    # Missing X-GitHub-Delivery
    with pytest.raises(ExternalSourceBadRequestError, match="X-GitHub-Delivery"):
        verify_and_normalize_github_webhook(
            source_id="github",
            source=source,
            headers={"X-GitHub-Event": "push", "X-Hub-Signature-256": sig},
            body=body,
            runtime_paths=runtime_paths,
        )

    # Oversized X-GitHub-Delivery (> 256 bytes)
    with pytest.raises(ExternalSourceBadRequestError, match="X-GitHub-Delivery"):
        verify_and_normalize_github_webhook(
            source_id="github",
            source=source,
            headers={
                "X-GitHub-Delivery": "d" * 257,
                "X-GitHub-Event": "push",
                "X-Hub-Signature-256": sig,
            },
            body=body,
            runtime_paths=runtime_paths,
        )

    # Missing X-GitHub-Event
    with pytest.raises(ExternalSourceBadRequestError, match="X-GitHub-Event"):
        verify_and_normalize_github_webhook(
            source_id="github",
            source=source,
            headers={"X-GitHub-Delivery": "deliv-1", "X-Hub-Signature-256": sig},
            body=body,
            runtime_paths=runtime_paths,
        )

    # Bad signature (wrong secret or missing sha256= prefix)
    for bad_sig in (
        "",
        "sha1=deadbeef",
        "sha256=\xff",
        "sha256=café",
        _github_signature(body, secret=_GH_WRONG_SECRET),
    ):
        with pytest.raises(ExternalSourceAuthError, match="signature") as exc_info:
            verify_and_normalize_github_webhook(
                source_id="github",
                source=source,
                headers={
                    "X-GitHub-Delivery": "deliv-1",
                    "X-GitHub-Event": "push",
                    "X-Hub-Signature-256": bad_sig,
                },
                body=body,
                runtime_paths=runtime_paths,
            )
        assert _GH_SECRET not in str(exc_info.value)

    # Non-JSON and non-object body
    for bad_body in (b"not json", b"[1, 2, 3]"):
        with pytest.raises(ExternalSourceBadRequestError):
            verify_and_normalize_github_webhook(
                source_id="github",
                source=source,
                headers={
                    "X-GitHub-Delivery": "deliv-1",
                    "X-GitHub-Event": "push",
                    "X-Hub-Signature-256": _github_signature(bad_body),
                },
                body=bad_body,
                runtime_paths=runtime_paths,
            )


def test_github_webhook_normalizes_pull_request_merged_and_closed(tmp_path: Path) -> None:
    """PR merged vs closed-unmerged normalize distinctly and isolate title/body from structured data."""
    source = _github_source(allowed_repos=["MindRoom-AI/MindRoom"])
    runtime_paths = _runtime_paths(tmp_path, env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET})

    long_title = "T" * 600
    long_body = "B" * 2500
    merged_payload = {
        "action": "closed",
        "repository": {"full_name": "mindroom-ai/mindroom"},
        "sender": {"login": "basnijholt"},
        "pull_request": {
            "number": 123,
            "merged": True,
            "title": long_title,
            "body": long_body,
            "head": {"ref": "feat/triggers", "sha": "headsha123"},
            "base": {"ref": "main"},
            "user": {"login": "dev-author"},
            "merge_commit_sha": "mergesha999",
            "html_url": "https://github.com/mindroom-ai/mindroom/pull/123",
        },
    }
    raw_merged = json.dumps(merged_payload).encode("utf-8")
    event = verify_and_normalize_github_webhook(
        source_id="github",
        source=source,
        headers={
            "x-github-delivery": "delivery-pr-123",
            "x-github-event": "pull_request",
            "x-hub-signature-256": _github_signature(raw_merged),
        },
        body=raw_merged,
        runtime_paths=runtime_paths,
        now=1700000000.0,
    )

    assert isinstance(event, TriggerEvent)
    assert event.source_type == "external_event"
    assert event.source_id == "github"
    assert event.kind == "pull_request.merged"
    assert event.event_id == "delivery-pr-123"
    assert event.timestamp == 1700000000.0
    assert event.actor == "basnijholt"
    assert event.title == "T" * 500
    assert event.summary == "B" * 2000
    assert "title" not in event.data
    assert "body" not in event.data
    assert event.data == {
        "repo": "MindRoom-AI/MindRoom",
        "number": 123,
        "action": "closed",
        "merged": True,
        "branch": "feat/triggers",
        "base_branch": "main",
        "author": "dev-author",
        "sha": "mergesha999",
        "url": "https://github.com/mindroom-ai/mindroom/pull/123",
    }

    # Closed without merge -> pull_request.closed and head sha fallback
    closed_payload = {
        "action": "closed",
        "repository": {"full_name": "mindroom-ai/mindroom"},
        "sender": {"login": "basnijholt"},
        "pull_request": {
            "number": 124,
            "merged": False,
            "title": "Abandoned PR",
            "body": None,
            "head": {"ref": "feat/abandoned", "sha": "headsha456"},
            "base": {"ref": "main"},
            "user": {"login": "dev-author"},
            "merge_commit_sha": None,
            "html_url": "https://github.com/mindroom-ai/mindroom/pull/124",
        },
    }
    raw_closed = json.dumps(closed_payload).encode("utf-8")
    closed_event = verify_and_normalize_github_webhook(
        source_id="github",
        source=source,
        headers={
            "X-GitHub-Delivery": "delivery-pr-124",
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": _github_signature(raw_closed),
        },
        body=raw_closed,
        runtime_paths=runtime_paths,
        now=1700000010.0,
    )
    assert isinstance(closed_event, TriggerEvent)
    assert closed_event.kind == "pull_request.closed"
    assert closed_event.data["merged"] is False
    assert closed_event.data["sha"] == "headsha456"
    assert closed_event.summary is None


def test_github_webhook_normalizes_other_event_types(tmp_path: Path) -> None:
    """Review, issues, release, check_suite, push, and generic events normalize cleanly."""
    source = _github_source(
        allowed_events=[
            "pull_request_review",
            "issues",
            "release",
            "check_suite",
            "push",
            "deployment_status",
        ],
    )
    runtime_paths = _runtime_paths(tmp_path, env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET})

    def _run(gh_event: str, payload: dict[str, object], delivery_id: str) -> TriggerEvent:
        body = json.dumps(payload).encode("utf-8")
        event = verify_and_normalize_github_webhook(
            source_id="github",
            source=source,
            headers={
                "X-GitHub-Delivery": delivery_id,
                "X-GitHub-Event": gh_event,
                "X-Hub-Signature-256": _github_signature(body),
            },
            body=body,
            runtime_paths=runtime_paths,
            now=1700000100.0,
        )
        assert isinstance(event, TriggerEvent)
        return event

    review_ev = _run(
        "pull_request_review",
        {
            "action": "submitted",
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "pull_request": {"number": 10, "title": "PR title"},
            "review": {
                "state": "approved",
                "body": "LGTM",
                "user": {"login": "reviewer"},
                "html_url": "https://github.com/mindroom-ai/mindroom/pull/10#review-1",
            },
        },
        "d-review",
    )
    assert review_ev.kind == "pull_request_review.submitted"
    assert review_ev.data == {
        "repo": "mindroom-ai/mindroom",
        "number": 10,
        "action": "submitted",
        "state": "approved",
        "author": "reviewer",
        "url": "https://github.com/mindroom-ai/mindroom/pull/10#review-1",
    }

    issue_ev = _run(
        "issues",
        {
            "action": "opened",
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "issue": {
                "number": 77,
                "title": "Bug report",
                "body": "Details",
                "user": {"login": "reporter"},
                "html_url": "https://github.com/mindroom-ai/mindroom/issues/77",
            },
        },
        "d-issue",
    )
    assert issue_ev.kind == "issues.opened"
    assert issue_ev.data == {
        "repo": "mindroom-ai/mindroom",
        "number": 77,
        "action": "opened",
        "author": "reporter",
        "url": "https://github.com/mindroom-ai/mindroom/issues/77",
    }
    assert issue_ev.title == "Bug report"
    assert issue_ev.summary == "Details"

    release_ev = _run(
        "release",
        {
            "action": "published",
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "release": {
                "tag_name": "v1.2.3",
                "prerelease": True,
                "author": {"login": "releaser"},
                "html_url": "https://github.com/mindroom-ai/mindroom/releases/tag/v1.2.3",
            },
        },
        "d-release",
    )
    assert release_ev.kind == "release.published"
    assert release_ev.data == {
        "repo": "mindroom-ai/mindroom",
        "tag": "v1.2.3",
        "action": "published",
        "prerelease": True,
        "author": "releaser",
        "url": "https://github.com/mindroom-ai/mindroom/releases/tag/v1.2.3",
    }

    cs_ev = _run(
        "check_suite",
        {
            "action": "completed",
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "check_suite": {
                "status": "completed",
                "conclusion": "success",
                "head_branch": "main",
                "head_sha": "abc123",
            },
        },
        "d-cs",
    )
    assert cs_ev.kind == "check_suite.completed"
    assert cs_ev.data == {
        "repo": "mindroom-ai/mindroom",
        "action": "completed",
        "status": "completed",
        "conclusion": "success",
        "branch": "main",
        "sha": "abc123",
    }

    push_ev = _run(
        "push",
        {
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "ref": "refs/heads/main",
            "after": "def456",
            "pusher": {"name": "alice"},
            "compare": "https://github.com/mindroom-ai/mindroom/compare/a...b",
        },
        "d-push",
    )
    assert push_ev.kind == "push"
    assert push_ev.data == {
        "repo": "mindroom-ai/mindroom",
        "ref": "refs/heads/main",
        "branch": "main",
        "after": "def456",
        "pusher": "alice",
        "url": "https://github.com/mindroom-ai/mindroom/compare/a...b",
    }

    tag_push_ev = _run(
        "push",
        {
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "ref": "refs/tags/v1.2.3",
            "after": "def456",
        },
        "d-tag-push",
    )
    assert tag_push_ev.kind == "push"
    assert "branch" not in tag_push_ev.data

    generic_ev = _run(
        "deployment_status",
        {
            "action": "created",
            "repository": {"full_name": "mindroom-ai/mindroom"},
        },
        "d-generic",
    )
    assert generic_ev.kind == "deployment_status.created"
    assert generic_ev.data == {"repo": "mindroom-ai/mindroom", "action": "created"}


# ---------------------------------------------------------------------------
# Ed25519 verification, replay protection, and normalization
# ---------------------------------------------------------------------------


def test_ed25519_event_verification_replay_and_kind_allowlist(tmp_path: Path) -> None:
    """Ed25519 event source verifies signatures, rejects replayed nonces, and enforces allowed_kinds."""
    private_key = Ed25519PrivateKey.generate()
    source = _ed25519_source(private_key, allowed_kinds=["deploy.finished"])
    runtime_paths = _runtime_paths(tmp_path)
    assert runtime_paths.control_state_root is not None
    replay_store = external_trigger_replay_store(runtime_paths.control_state_root)
    now = 1700001000.0
    path = "/api/event-sources/ci"

    body = json.dumps(
        {
            "kind": "deploy.finished",
            "message": "Production deploy succeeded.",
            "title": "Deploy #9",
            "data": {"env": "prod", "version": 9},
        },
    ).encode("utf-8")
    headers = sign_trigger_request(
        method="POST",
        path=path,
        body=body,
        key_id="ci-key",
        timestamp=str(int(now)),
        nonce="nonce-1",
        private_key=private_key,
    )

    event = verify_and_normalize_ed25519_event(
        source_id="ci",
        source=source,
        path=path,
        headers=headers,
        body=body,
        replay_store=replay_store,
        now=now,
    )
    assert isinstance(event, TriggerEvent)
    assert event.source_type == "external_event"
    assert event.source_id == "ci"
    assert event.kind == "deploy.finished"
    assert event.event_id == "nonce-1"
    assert event.title == "Deploy #9"
    assert event.text == "Production deploy succeeded."
    assert event.data == {"env": "prod", "version": 9}

    # Replaying the exact same nonce raises ExternalSourceReplayError
    with pytest.raises(ExternalSourceReplayError, match="nonce"):
        verify_and_normalize_ed25519_event(
            source_id="ci",
            source=source,
            path=path,
            headers=headers,
            body=body,
            replay_store=replay_store,
            now=now,
        )

    # Wrong private key raises ExternalSourceAuthError
    wrong_key = Ed25519PrivateKey.generate()
    bad_headers = sign_trigger_request(
        method="POST",
        path=path,
        body=body,
        key_id="ci-key",
        timestamp=str(int(now)),
        nonce="nonce-2",
        private_key=wrong_key,
    )
    with pytest.raises(ExternalSourceAuthError):
        verify_and_normalize_ed25519_event(
            source_id="ci",
            source=source,
            path=path,
            headers=bad_headers,
            body=body,
            replay_store=replay_store,
            now=now,
        )

    # Disallowed kind returns a typed ignored outcome
    disallowed_body = json.dumps(
        {"kind": "deploy.started", "message": "Started", "event_id": "evt-99"},
    ).encode("utf-8")
    disallowed_headers = sign_trigger_request(
        method="POST",
        path=path,
        body=disallowed_body,
        key_id="ci-key",
        timestamp=str(int(now)),
        nonce="nonce-3",
        private_key=private_key,
    )
    ignored = verify_and_normalize_ed25519_event(
        source_id="ci",
        source=source,
        path=path,
        headers=disallowed_headers,
        body=disallowed_body,
        replay_store=replay_store,
        now=now,
    )
    assert ignored == IgnoredExternalEvent(event_id="evt-99", reason="event_not_allowed")


@pytest.mark.parametrize(
    "body",
    [b'{"kind":"trigger.heartbeat"}', b'{"kind":"trigger.heartbeat","message":""}'],
    ids=["missing-message", "empty-message"],
)
def test_ed25519_event_source_requires_message_for_allowed_heartbeat(tmp_path: Path, body: bytes) -> None:
    """The direct heartbeat exception does not relax shared event source validation."""
    private_key = Ed25519PrivateKey.generate()
    source = _ed25519_source(private_key, allowed_kinds=["trigger.heartbeat"])
    replay_store = event_source_replay_store(_runtime_paths(tmp_path))
    now = 1_700_001_000
    path = "/api/event-sources/ci"
    headers = sign_trigger_request(
        method="POST",
        path=path,
        body=body,
        key_id=source.key_id,
        timestamp=str(now),
        nonce="heartbeat-nonce",
        private_key=private_key,
    )

    with pytest.raises(ExternalSourceBadRequestError, match=r"^Invalid event source payload$") as error:
        verify_and_normalize_ed25519_event(
            source_id="ci",
            source=source,
            path=path,
            headers=headers,
            body=body,
            replay_store=replay_store,
            now=now,
        )
    assert error.value.status_code == 422


# ---------------------------------------------------------------------------
# Fan-out matching, authorization, expiry, and deduplication
# ---------------------------------------------------------------------------


def test_fan_out_external_event_enforces_subscribers_expiry_matching_and_dedupe(tmp_path: Path) -> None:
    """Fan-out enqueues only enabled, unexpired, authorized, matching rules and deduplicates deliveries."""
    runtime_paths = _runtime_paths(tmp_path, env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET})
    config = _config()
    source = _github_source(subscribers=[_ALICE])
    store = ReactiveTriggerStore(runtime_paths)

    # 1. Matching rule owned by subscriber Alice -> SHOULD fire
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_alice_match",
            owner_user_id=_ALICE,
            match={"repo": "mindroom-ai/mindroom", "number": 42},
        ),
    )
    # 2. Matching rule owned by admin (not explicitly in subscribers) -> SHOULD fire
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_admin_match",
            owner_user_id=_ADMIN,
            match={"repo": "mindroom-ai/mindroom"},
        ),
    )
    # 3. Matching rule owned by unauthorized Bob -> MUST NOT fire (prevents private-repo leak)
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_bob_unauthorized",
            owner_user_id=_BOB,
            match={"repo": "mindroom-ai/mindroom"},
        ),
    )
    # 4. Disabled rule -> MUST NOT fire
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_disabled",
            owner_user_id=_ALICE,
            enabled=False,
        ),
    )
    # 5. Expired rule -> MUST NOT fire
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_expired",
            owner_user_id=_ALICE,
            expires_at=1500.0,
        ),
    )
    # 6. Non-matching PR number -> MUST NOT fire
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_other_pr",
            owner_user_id=_ALICE,
            match={"repo": "mindroom-ai/mindroom", "number": 99},
        ),
    )
    # 7. Different source_id -> MUST NOT fire
    store.create_trigger(
        _make_external_rule(
            trigger_id="rule_other_source",
            owner_user_id=_ALICE,
            source_id="other_gh",
        ),
    )

    body = json.dumps(
        {
            "action": "closed",
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "pull_request": {"number": 42, "merged": True, "title": "Ship it"},
        },
    ).encode("utf-8")
    event = verify_and_normalize_github_webhook(
        source_id="github",
        source=source,
        headers={
            "X-GitHub-Delivery": "gh-delivery-42",
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": _github_signature(body),
        },
        body=body,
        runtime_paths=runtime_paths,
        now=2000.0,
    )

    assert isinstance(event, TriggerEvent)
    matched = fan_out_external_event(
        source_id="github",
        source=source,
        event=event,
        store=store,
        config=config,
        runtime_paths=runtime_paths,
        now=2000.0,
    )
    assert matched == 2

    due = store.list_due_firings(now=2000.0)
    assert {f.trigger_id for f in due} == {"rule_alice_match", "rule_admin_match"}
    assert all(f.dedupe_key == "gh-delivery-42" for f in due)

    # Duplicate delivery with same event_id does not enqueue again
    matched_again = fan_out_external_event(
        source_id="github",
        source=source,
        event=event,
        store=store,
        config=config,
        runtime_paths=runtime_paths,
        now=2005.0,
    )
    assert matched_again == 0
    assert len(store.list_due_firings(now=2005.0)) == 2


# ---------------------------------------------------------------------------
# FastAPI endpoint POST /api/event-sources/{source_id}
# ---------------------------------------------------------------------------


def _setup_event_source_api(
    tmp_path: Path,
    *,
    event_sources: dict[str, object],
    enabled: bool = True,
    reactive_enabled: bool = True,
    env: dict[str, str] | None = None,
    on_reactive_event: Callable[[], None] | None = None,
) -> tuple[RuntimePaths, Config]:
    config_payload: dict[str, object] = {
        "administrators": [_ADMIN],
        "authorization": {"aliases": {_ALICE: [_ALICE_ALIAS]}},
        "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
        "router": {"model": "default"},
        "triggers": {
            "enabled": enabled,
            "reactive_enabled": reactive_enabled,
            "admin_users": [_TRIGGER_ADMIN],
            "event_sources": event_sources,
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_payload), encoding="utf-8")
    config = Config.model_validate(config_payload)
    runtime_paths = _runtime_paths(tmp_path, env=env)
    api_main.initialize_api_app(api_main.app, runtime_paths)
    assert config_lifecycle.load_config_into_app(runtime_paths, api_main.app).loaded
    bind_test_embedded_runtime(api_main.app)
    api_main.unbind_external_trigger_runtime(api_main.app)
    if on_reactive_event is not None:
        api_main.bind_external_trigger_runtime(
            api_main.app,
            runtime_config=config,
            target_bot=lambda _name: cast("AgentBot | None", None),
            on_reactive_event=on_reactive_event,
        )
    return runtime_paths, config


def _github_headers(gh_event: str, body: bytes, delivery_id: str) -> dict[str, str]:
    return {
        "X-GitHub-Event": gh_event,
        "X-GitHub-Delivery": delivery_id,
        "X-Hub-Signature-256": _github_signature(body),
    }


def _seed_github_pr_watch(store: ReactiveTriggerStore, repo: str, *, number: int = 7) -> None:
    store.create_trigger(
        ReactiveTriggerRecord(
            trigger_id=f"gh_pr_watch_{number}",
            owner_user_id=_ALICE,
            source=GitHubPRSourceSpec(repo=repo, number=number, webhook_source_id="github"),
            target=TriggerTargetSpec(agent="dev", room_id=_ROOM, prompt="Watch PR"),
            created_at=1000.0,
            updated_at=1000.0,
        ),
        initial_github_pr_checkpoint=GitHubPRCheckpoint(seeded=True, updated_at=1000.0),
    )


def test_event_sources_endpoint_github_fan_out_dedupe_and_wake_callback(tmp_path: Path) -> None:
    """POST /api/event-sources/github verifies HMAC, enqueues matching rules, wakes loop, and dedupes."""
    woke: list[bool] = []
    runtime_paths, _ = _setup_event_source_api(
        tmp_path,
        event_sources={
            "github": {
                "kind": "github",
                "secret_env": "GITHUB_WEBHOOK_SECRET",
                "allowed_repos": ["mindroom-ai/mindroom"],
                "subscribers": [_ALICE],
                "max_body_bytes": 4096,
            },
        },
        env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET},
        on_reactive_event=lambda: woke.append(True),
    )

    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(
        _make_external_rule(
            trigger_id="gh_pr_42",
            owner_user_id=_ALICE,
            source_id="github",
            kind="pull_request.merged",
            match={"repo": "mindroom-ai/mindroom", "number": 42},
        ),
    )
    store.create_trigger(
        _make_external_rule(
            trigger_id="gh_pr_99",
            owner_user_id=_ALICE,
            source_id="github",
            kind="pull_request.merged",
            match={"repo": "mindroom-ai/mindroom", "number": 99},
        ),
    )

    body = json.dumps(
        {
            "action": "closed",
            "repository": {"full_name": "mindroom-ai/mindroom"},
            "pull_request": {"number": 42, "merged": True, "title": "Ready"},
        },
    ).encode("utf-8")
    path = "/api/event-sources/github"
    headers = _github_headers("pull_request", body, "delivery-http-42")

    try:
        with TestClient(api_main.app) as client:
            # First delivery -> 202 with matched_rules=1 and wake callback fired
            resp = client.post(path, content=body, headers=headers)
            assert resp.status_code == 202
            assert resp.json() == {
                "accepted": True,
                "source_id": "github",
                "event_id": "delivery-http-42",
                "matched_rules": 1,
            }
            assert len(woke) == 1
            assert [f.trigger_id for f in store.list_due_firings()] == ["gh_pr_42"]

            # Duplicate delivery -> 202 with matched_rules=0 and no wake callback
            dup = client.post(path, content=body, headers=headers)
            assert dup.status_code == 202
            assert dup.json()["matched_rules"] == 0
            assert len(woke) == 1

            # A disallowed event with a missing or wrong signature still fails authentication.
            star_headers = {"X-GitHub-Delivery": "delivery-star", "X-GitHub-Event": "star"}
            assert client.post(path, content=body, headers=star_headers).status_code == 401
            bad_sig = client.post(
                path,
                content=body,
                headers={**star_headers, "X-Hub-Signature-256": "sha256=deadbeef"},
            )
            assert bad_sig.status_code == 401

            # Nudging a webhook-backed github_pr watch wakes the reactive loop without inflating matched_rules.
            _seed_github_pr_watch(store, "mindroom-ai/mindroom")
            ic_body = json.dumps(
                {
                    "action": "created",
                    "repository": {"full_name": "mindroom-ai/mindroom"},
                    "issue": {"number": 7, "pull_request": {}},
                    "comment": {"id": 123},
                },
            ).encode("utf-8")
            ic_resp = client.post(
                path,
                content=ic_body,
                headers=_github_headers("issue_comment", ic_body, "delivery-http-pr-nudge"),
            )
            assert ic_resp.status_code == 202
            assert ic_resp.json()["matched_rules"] == 0
            assert len(woke) == 2
            assert [r.trigger_id for r, _ in store.list_due_github_pr_triggers()] == ["gh_pr_watch_7"]

            # Non-ASCII signature -> 401 (never 500 from hmac.compare_digest TypeError)
            non_ascii_sig = client.post(
                path,
                content=body,
                headers=[
                    (b"x-github-delivery", b"delivery-http-42"),
                    (b"x-github-event", b"pull_request"),
                    (b"x-hub-signature-256", b"sha256=\xff"),
                ],
            )
            assert non_ascii_sig.status_code == 401

            # Missing X-GitHub-Delivery -> 400
            no_deliv = client.post(
                path,
                content=body,
                headers={
                    "X-GitHub-Event": "star",
                    "X-Hub-Signature-256": _github_signature(body),
                },
            )
            assert no_deliv.status_code == 400

            invalid_json = b"not json"
            invalid = client.post(path, content=invalid_json, headers=_github_headers("star", invalid_json, "bad-json"))
            assert invalid.status_code == 400

            # Oversized body -> 413
            oversized = b"x" * 5000
            too_large = client.post(path, content=oversized, headers=_github_headers("star", oversized, "oversized"))
            assert too_large.status_code == 413

            # Unknown source -> 404
            missing = client.post("/api/event-sources/unknown", content=body, headers=headers)
            assert missing.status_code == 404
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_event_sources_endpoint_ed25519_fan_out_and_replay(tmp_path: Path) -> None:
    """POST /api/event-sources/ci verifies Ed25519, enqueues matching rules, and rejects nonce replay with 409."""
    private_key = Ed25519PrivateKey.generate()
    woke: list[bool] = []
    runtime_paths, _ = _setup_event_source_api(
        tmp_path,
        event_sources={
            "ci": {
                "kind": "ed25519",
                "public_key": _public_key_b64(private_key),
                "key_id": "ci-main",
                "allowed_kinds": ["build.failed"],
                "subscribers": [_ALICE],
            },
        },
        on_reactive_event=lambda: woke.append(True),
    )

    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(
        _make_external_rule(
            trigger_id="ci_build_failed",
            owner_user_id=_ALICE,
            source_id="ci",
            kind="build.failed",
            match={"branch": "main"},
        ),
    )
    store.create_trigger(_make_external_rule(trigger_id="stale-ci-rule", source_id="ci", kind="build.passed"))

    body = json.dumps(
        {
            "kind": "build.failed",
            "message": "Main branch tests failed",
            "event_id": "build-55",
            "data": {"branch": "main"},
        },
    ).encode("utf-8")
    path = "/api/event-sources/ci"

    def _sign(content: bytes, nonce: str) -> dict[str, str]:
        return sign_trigger_request(
            method="POST",
            path=path,
            body=content,
            key_id="ci-main",
            timestamp=str(int(time.time())),
            nonce=nonce,
            private_key=private_key,
        )

    try:
        with TestClient(api_main.app) as client:
            for nonce, fields in (("ignored-nonce-1", {"event_id": "ignored-id"}), ("ignored-nonce-2", {})):
                ignored_body = json.dumps({"kind": "build.passed", "message": "ok", **fields}).encode()
                signed = _sign(ignored_body, nonce)
                ignored = client.post(path, content=ignored_body, headers=signed)
                assert ignored.status_code == 202
                assert ignored.json() == {
                    "accepted": True,
                    "source_id": "ci",
                    "event_id": fields.get("event_id", nonce),
                    "matched_rules": 0,
                    "ignored": "event_not_allowed",
                }
                assert client.post(path, content=ignored_body, headers=signed).status_code == 409
            assert store.list_due_firings() == []
            assert woke == []

            headers = _sign(body, "ci-nonce-55")
            out_of_scope_body = b'{"kind":"build.passed","message":"ok"}'
            assert client.post(path, content=out_of_scope_body).status_code == 401
            bad_sig = client.post(path, content=out_of_scope_body, headers=headers)
            assert bad_sig.status_code == 401

            for i, invalid in enumerate((b'{"kind":"trigger.heartbeat"}', b'{"kind":"build.passed","message":42}')):
                assert client.post(path, content=invalid, headers=_sign(invalid, f"invalid-{i}")).status_code == 422

            resp = client.post(path, content=body, headers=headers)
            assert resp.status_code == 202
            assert resp.json() == {
                "accepted": True,
                "source_id": "ci",
                "event_id": "build-55",
                "matched_rules": 1,
            }
            assert len(woke) == 1
            assert [f.trigger_id for f in store.list_due_firings()] == ["ci_build_failed"]

            # Replayed nonce -> 409 Conflict
            replay = client.post(path, content=body, headers=headers)
            assert replay.status_code == 409
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


@pytest.mark.parametrize(
    ("enabled", "reactive_enabled"),
    [(False, True), (True, False)],
)
def test_event_sources_endpoint_returns_404_when_policy_disabled(
    tmp_path: Path,
    enabled: bool,
    reactive_enabled: bool,
) -> None:
    """Endpoint returns 404 whenever triggers.enabled or reactive_enabled is False."""
    _setup_event_source_api(
        tmp_path,
        event_sources={
            "github": {
                "kind": "github",
                "secret_env": "GITHUB_WEBHOOK_SECRET",
                "allowed_repos": ["mindroom-ai/mindroom"],
                "subscribers": [_ALICE],
            },
        },
        enabled=enabled,
        reactive_enabled=reactive_enabled,
        env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET},
    )
    body = json.dumps({"repository": {"full_name": "mindroom-ai/mindroom"}}).encode("utf-8")
    try:
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/api/event-sources/github",
                content=body,
                headers={
                    "X-GitHub-Delivery": "d1",
                    "X-GitHub-Event": "push",
                    "X-Hub-Signature-256": _github_signature(body),
                },
            )
            assert resp.status_code == 404
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_event_sources_endpoint_missing_secret_returns_503(tmp_path: Path) -> None:
    """Missing GitHub webhook secret maps to HTTP 503."""
    _setup_event_source_api(
        tmp_path,
        event_sources={
            "github": {
                "kind": "github",
                "secret_env": "GITHUB_WEBHOOK_SECRET",
                "allowed_repos": ["mindroom-ai/mindroom"],
                "subscribers": [_ALICE],
            },
        },
    )
    body = json.dumps({"repository": {"full_name": "mindroom-ai/mindroom"}}).encode("utf-8")
    try:
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/api/event-sources/github",
                content=body,
                headers={
                    "X-GitHub-Delivery": "d1",
                    "X-GitHub-Event": "push",
                    "X-Hub-Signature-256": _github_signature(body),
                },
            )
            assert resp.status_code == 503
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_bind_and_unbind_external_trigger_runtime_with_reactive_callback(tmp_path: Path) -> None:
    """bind_external_trigger_runtime stores optional on_reactive_event and unbind clears it."""
    _, config = _setup_event_source_api(tmp_path, event_sources={})
    cb = lambda: None  # noqa: E731

    try:
        api_main.bind_external_trigger_runtime(
            api_main.app,
            runtime_config=config,
            target_bot=lambda _name: cast("AgentBot | None", None),
        )
        bound = app_state(api_main.app).external_trigger_runtime
        assert bound is not None
        assert bound.on_reactive_event is None

        api_main.bind_external_trigger_runtime(
            api_main.app,
            runtime_config=config,
            target_bot=lambda _name: cast("AgentBot | None", None),
            on_reactive_event=cb,
        )
        bound_with_cb = app_state(api_main.app).external_trigger_runtime
        assert bound_with_cb is not None
        assert bound_with_cb.on_reactive_event is cb

        api_main.unbind_external_trigger_runtime(api_main.app)
        assert app_state(api_main.app).external_trigger_runtime is None
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_bind_external_trigger_runtime_distinguishes_bool_from_int_in_approval_arguments(tmp_path: Path) -> None:
    """bind_external_trigger_runtime clears binding when snapshot and runtime differ only by True vs 1 in arguments."""
    from dataclasses import replace  # noqa: PLC0415

    from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig  # noqa: PLC0415

    _, config = _setup_event_source_api(tmp_path, event_sources={})
    bool_cfg = config.model_copy(
        update={
            "tool_approval": ToolApprovalConfig(
                rules=[
                    ApprovalRuleConfig(
                        match="run_shell_command",
                        arguments={"dry_run": True},
                        action="require_approval",
                    ),
                ],
            ),
        },
    )
    int_cfg = config.model_copy(
        update={
            "tool_approval": ToolApprovalConfig(
                rules=[
                    ApprovalRuleConfig(match="run_shell_command", arguments={"dry_run": 1}, action="require_approval"),
                ],
            ),
        },
    )
    state = config_lifecycle.require_api_state(api_main.app)
    state.snapshot = replace(state.snapshot, runtime_config=bool_cfg)
    try:
        api_main.bind_external_trigger_runtime(
            api_main.app,
            runtime_config=int_cfg,
            target_bot=lambda _name: cast("AgentBot | None", None),
        )
        assert app_state(api_main.app).external_trigger_runtime is None
        api_main.bind_external_trigger_runtime(
            api_main.app,
            runtime_config=bool_cfg,
            target_bot=lambda _name: cast("AgentBot | None", None),
        )
        assert app_state(api_main.app).external_trigger_runtime is not None
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_event_sources_endpoint_sqlite_error_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fan-out store error returns 503 but does not prevent acknowledging ignored deliveries."""
    _setup_event_source_api(
        tmp_path,
        event_sources={
            "github": {
                "kind": "github",
                "secret_env": "GITHUB_WEBHOOK_SECRET",
                "allowed_repos": ["mindroom-ai/mindroom"],
                "subscribers": [_ALICE],
            },
        },
        env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET},
    )

    def _raise_sqlite_error(*_args: object, **_kwargs: object) -> int:
        msg = "database is locked"
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr("mindroom.api.external_triggers.fan_out_external_event", _raise_sqlite_error)

    body = json.dumps({"repository": {"full_name": "mindroom-ai/mindroom"}}).encode("utf-8")
    path = "/api/event-sources/github"
    try:
        with TestClient(api_main.app) as client:
            resp = client.post(path, content=body, headers=_github_headers("push", body, "d-sqlite-err"))
            assert resp.status_code == 503
            ignored = client.post(path, content=body, headers=_github_headers("star", body, "d-ignored"))
            assert ignored.status_code == 202
            assert ignored.json()["ignored"] == "event_not_allowed"
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


def test_github_webhook_canonicalizes_repo_casing_for_rule_matching(tmp_path: Path) -> None:
    """GitHub repo casing normalizes to the configured allowed_repos spelling so validated rules match."""
    source = _github_source(allowed_repos=["mindroom-ai/mindroom"], subscribers=[_ALICE])
    config = _config()
    runtime_paths = _runtime_paths(tmp_path, env={"GITHUB_WEBHOOK_SECRET": _GH_SECRET})
    store = ReactiveTriggerStore(runtime_paths)

    validate_subscription_against_source(
        source,
        kind="pull_request.merged",
        match={"repo": "mindroom-ai/mindroom"},
    )
    rule = _make_external_rule(
        trigger_id="gh-pr-canonical-repo",
        kind="pull_request.merged",
        match={"repo": "mindroom-ai/mindroom"},
    )
    store.create_trigger(rule)

    payload = {
        "action": "closed",
        "repository": {"full_name": "MindRoom-AI/mindroom"},
        "sender": {"login": "basnijholt"},
        "pull_request": {
            "number": 4198,
            "merged": True,
            "title": "Add reactive triggers",
            "body": "Details",
            "head": {"ref": "feat/reactive-triggers", "sha": "abc123"},
            "base": {"ref": "main"},
            "user": {"login": "basnijholt"},
            "merge_commit_sha": "merge999",
            "html_url": "https://github.com/MindRoom-AI/mindroom/pull/4198",
        },
    }
    raw_body = json.dumps(payload).encode("utf-8")
    event = verify_and_normalize_github_webhook(
        source_id="github",
        source=source,
        headers={
            "X-GitHub-Delivery": "delivery-canonical-repo",
            "X-GitHub-Event": "pull_request",
            "X-Hub-Signature-256": _github_signature(raw_body),
        },
        body=raw_body,
        runtime_paths=runtime_paths,
        now=1700000000.0,
    )

    assert isinstance(event, TriggerEvent)
    assert event.data["repo"] == "mindroom-ai/mindroom"

    matched = fan_out_external_event(
        source_id="github",
        source=source,
        event=event,
        store=store,
        config=config,
        runtime_paths=runtime_paths,
        now=1700000000.0,
    )
    assert matched == 1
    pending = store.list_due_firings(now=1700000000.0)
    assert [row.trigger_id for row in pending] == ["gh-pr-canonical-repo"]
    assert pending[0].event.data["repo"] == "mindroom-ai/mindroom"


def test_ed25519_event_source_replay_store_isolated_from_direct_trigger_writes(tmp_path: Path) -> None:
    """Direct trigger store writes must NOT prune shared Ed25519 event source replay nonces."""
    private_key = Ed25519PrivateKey.generate()
    runtime_paths, _config = _setup_event_source_api(
        tmp_path,
        event_sources={
            "ci": {
                "kind": "ed25519",
                "public_key": _public_key_b64(private_key),
                "key_id": "ci-main",
                "allowed_kinds": ["build.failed"],
                "subscribers": [_ALICE],
            },
        },
    )
    direct_config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "agents": {"research": {"display_name": "Research", "model": "default", "rooms": [_ROOM]}},
            "rooms": {"main": {"display_name": "Main"}},
            "triggers": {"enabled": True, "reactive_enabled": True},
        },
    )

    body = json.dumps({"kind": "build.failed", "message": "CI failed", "event_id": "evt-isolated-1"}).encode("utf-8")
    headers = sign_trigger_request(
        method="POST",
        path="/api/event-sources/ci",
        body=body,
        key_id="ci-main",
        timestamp=str(int(time.time())),
        nonce="nonce-isolated-replay-1",
        private_key=private_key,
    )

    with TestClient(api_main.app) as client:
        first = client.post("/api/event-sources/ci", content=body, headers=headers)
        assert first.status_code == 202

        # Creating a direct trigger calls ExternalTriggerStore._write_records -> retain_scopes on direct replay store
        direct_key = Ed25519PrivateKey.generate()
        direct_store = ExternalTriggerStore(runtime_paths)
        direct_store.create_record(
            trigger_id="direct_other",
            owner_user_id=_ALICE,
            created_by_agent_name="research",
            created_in_room_id=_ROOM,
            created_in_thread_id=None,
            target=ExternalTriggerTarget(room_id=_ROOM, agent="research"),
            public_key=_public_key_b64(direct_key),
            config=direct_config,
        )

        # Replaying the exact same signed Ed25519 event MUST still return 409
        replayed = client.post("/api/event-sources/ci", content=body, headers=headers)
        assert replayed.status_code == 409


@pytest.mark.parametrize(
    ("gh_event", "payload", "allow_ping", "ignored"),
    [
        pytest.param(
            "star",
            {"repository": {"full_name": "other-org/repo"}},
            False,
            "event_not_allowed",
            id="star",
        ),
        pytest.param(
            "ping",
            {"repository": {"full_name": "mindroom-ai/mindroom"}},
            False,
            "event_not_allowed",
            id="repo-ping",
        ),
        pytest.param("ping", {"organization": {"login": "mindroom-ai"}}, False, "event_not_allowed", id="org-ping"),
        pytest.param("pull_request", {}, False, "repository_missing", id="absent-repository"),
        pytest.param("pull_request", {"repository": None}, False, "repository_missing", id="null-repository"),
        pytest.param(
            "pull_request",
            {"repository": {"full_name": "other-org/repo"}},
            False,
            "repository_not_allowed",
            id="other-repo",
        ),
        pytest.param("ping", {"repository": {"full_name": "mindroom-ai/mindroom"}}, True, None, id="allowed-repo-ping"),
        pytest.param(
            "ping",
            {"organization": {"login": "mindroom-ai"}},
            True,
            "repository_missing",
            id="allowed-org-ping",
        ),
    ],
)
def test_github_event_source_scope_and_ping(
    tmp_path: Path,
    gh_event: str,
    payload: dict[str, object],
    ignored: str | None,
    *,
    allow_ping: bool,
) -> None:
    """Only in-scope deliveries fan out, and even allowlisted pings do not nudge watches."""
    woke: list[bool] = []
    source = _github_source()
    if allow_ping:
        source.allowed_events.append("ping")
    runtime_paths, _ = _setup_event_source_api(
        tmp_path,
        event_sources={"github": source.model_dump()},
        env={_GH_SECRET_ENV: _GH_SECRET},
        on_reactive_event=lambda: woke.append(True),
    )
    store = ReactiveTriggerStore(runtime_paths)
    # Existing rules can outlive a config change that removes their event or repo from the allowlist.
    store.create_trigger(_make_external_rule(trigger_id="existing-rule", kind=gh_event))
    _seed_github_pr_watch(store, "mindroom-ai/mindroom")
    _seed_github_pr_watch(store, "other-org/repo", number=8)
    body = json.dumps(payload).encode()
    try:
        with TestClient(api_main.app) as client:
            response = client.post(
                "/api/event-sources/github",
                content=body,
                headers=_github_headers(gh_event, body, "scope-check"),
            )
        assert response.status_code == 202
        expected: dict[str, str | int | bool] = {
            "accepted": True,
            "source_id": "github",
            "event_id": "scope-check",
            "matched_rules": int(ignored is None),
        }
        if ignored is not None:
            expected["ignored"] = ignored
        assert response.json() == expected
        assert [f.trigger_id for f in store.list_due_firings()] == (["existing-rule"] if ignored is None else [])
        assert store.list_due_github_pr_triggers() == []
        assert woke == ([True] if ignored is None else [])
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)


@pytest.mark.parametrize(
    ("gh_event", "fields", "error"),
    [
        ("pull_request", {}, "'pull_request' object"),
        ("pull_request", {"pull_request": "not-a-dict"}, "'pull_request' object"),
        ("pull_request_review", {}, "'review' object"),
        ("issues", {"issue": ["list"]}, "'issue' object"),
        ("release", {}, "'release' object"),
        ("check_suite", {"check_suite": 123}, "'check_suite' object"),
        ("workflow_run", {"workflow_run": "not-a-dict"}, "'workflow_run' object"),
        ("issue_comment", {}, "'issue' object"),
        ("issue_comment", {"comment": {}}, "'issue' object"),
        ("issue_comment", {"issue": {}}, "'comment' object"),
        ("issue_comment", {"issue": {}, "comment": []}, "'comment' object"),
        ("pull_request_review_comment", {}, "'pull_request' object"),
        ("pull_request_review_comment", {"comment": {}}, "'pull_request' object"),
        ("pull_request_review_comment", {"pull_request": {}}, "'comment' object"),
        ("pull_request_review_comment", {"pull_request": False, "comment": {}}, "'pull_request' object"),
        ("check_run", {}, "'check_run' object"),
        ("check_run", {"check_run": "not-a-dict"}, "'check_run' object"),
        ("pull_request", {"repository": "not-a-dict"}, "Invalid repository in"),
        ("pull_request", {"repository": {}}, "Missing or invalid repository.full_name"),
        ("pull_request", {"repository": {"full_name": "  "}}, "Missing or invalid repository.full_name"),
        ("pull_request", {"repository": {"full_name": 42}}, "Missing or invalid repository.full_name"),
    ],
)
def test_github_allowed_events_reject_malformed_payload_fields(
    tmp_path: Path,
    gh_event: str,
    fields: dict[str, object],
    error: str,
) -> None:
    """Allowlisted GitHub events require valid repository and event-specific objects."""
    _setup_event_source_api(
        tmp_path,
        event_sources={"github": _github_source().model_dump()},
        env={_GH_SECRET_ENV: _GH_SECRET},
    )
    payload = json.dumps({"repository": {"full_name": "mindroom-ai/mindroom"}, **fields}).encode()
    with TestClient(api_main.app) as client:
        resp = client.post(
            "/api/event-sources/github",
            content=payload,
            headers=_github_headers(gh_event, payload, "bad"),
        )
    assert resp.status_code == 400
    assert error in resp.json()["detail"]


def test_default_github_events_have_normalizers() -> None:
    """Only explicitly configured GitHub event types may need the generic fallback."""
    defaults = GitHubEventSourceConfig(secret_env=_GH_SECRET_ENV, allowed_repos=["owner/repo"])
    assert set(defaults.allowed_events) <= external_sources._GITHUB_EVENT_NORMALIZERS.keys()


def _deliver_to_github_subscription(
    tmp_path: Path,
    kind: str,
    fields: dict[str, object],
    match: dict[str, str | bool | int],
) -> TriggerEvent:
    runtime_paths, _ = _setup_event_source_api(
        tmp_path,
        event_sources={"github": _github_source(allowed_repos=["owner/repo"]).model_dump()},
        env={_GH_SECRET_ENV: _GH_SECRET},
    )
    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(_make_external_rule(trigger_id="matching-rule", kind=kind, match=match))
    gh_event, _, action = kind.partition(".")
    payload = json.dumps({"repository": {"full_name": "owner/repo"}, "action": action, **fields}).encode()
    with TestClient(api_main.app) as client:
        resp = client.post(
            "/api/event-sources/github",
            content=payload,
            headers=_github_headers(gh_event, payload, "d1"),
        )
    assert resp.status_code == 202
    assert resp.json()["matched_rules"] == 1
    (firing,) = store.list_due_firings()
    assert firing.event.kind == kind
    return firing.event


@pytest.mark.parametrize("is_pull_request", [False, True], ids=["issue", "pr"])
def test_github_issue_comment_matches_on_comment_metadata(tmp_path: Path, *, is_pull_request: bool) -> None:
    """Issue and PR conversation comments match on their metadata, not their text."""
    issue_url = "https://github.com/owner/repo/issues/7"
    comment_url = "https://github.com/owner/repo/pull/7#issuecomment-12"
    issue: dict[str, object] = {"number": 7, "title": "Issue or PR title", "html_url": issue_url}
    comment: dict[str, object] = {"id": 12, "body": "x" * 2100, "user": {"login": "octocat"}}
    if is_pull_request:
        issue["pull_request"] = {}
        comment["html_url"] = comment_url
    match = {
        "repo": "owner/repo",
        "number": 7,
        "is_pull_request": is_pull_request,
        "author": "octocat",
        "comment_id": 12,
    }
    event = _deliver_to_github_subscription(
        tmp_path,
        "issue_comment.created",
        {"issue": issue, "comment": comment},
        match,
    )
    assert event.data == {**match, "action": "created", "url": comment_url if is_pull_request else issue_url}
    assert event.title == "Issue or PR title"
    assert event.summary == "x" * 2000


@pytest.mark.parametrize("review_id", [92, None, True], ids=["review-id", "no-review-id", "invalid-review-id"])
def test_github_pull_request_review_comment_matches_on_diff_metadata(
    tmp_path: Path,
    review_id: int | bool | None,
) -> None:
    """Inline review comments match on file path and review ID when present."""
    pr_url = "https://github.com/owner/repo/pull/7"
    fields = {
        "pull_request": {"number": 7, "title": "PR title", "html_url": pr_url},
        "comment": {
            "id": 13,
            "pull_request_review_id": review_id,
            "path": "src/example.py",
            "body": "Review comment",
            "diff_hunk": "+untrusted code",
            "user": {"login": "reviewer"},
        },
    }
    match: dict[str, str | bool | int] = {
        "repo": "owner/repo",
        "number": 7,
        "author": "reviewer",
        "comment_id": 13,
        "path": "src/example.py",
    }
    if type(review_id) is int:
        match["review_id"] = review_id
    event = _deliver_to_github_subscription(tmp_path, "pull_request_review_comment.edited", fields, match)
    assert event.data == {**match, "action": "edited", "url": pr_url}
    assert event.title == "PR title"
    assert event.summary == "Review comment"


@pytest.mark.parametrize(
    ("pull_requests", "number", "check_name", "output", "expected_text"),
    [
        (None, None, "Fix PR typo", {"title": "Lint result"}, ("Fix PR typo", "Lint result")),
        (["not a PR", {"number": True}], None, None, {"title": "Lint result"}, ("Lint result", None)),
        (
            ["not a PR", {"number": False}, {"number": 7}, {"number": 8}],
            7,
            "Fix PR typo",
            {"title": "Lint result", "summary": "Lint output", "text": "Full output"},
            ("Fix PR typo", "Lint output"),
        ),
    ],
    ids=["no-prs", "invalid-prs", "first-valid-pr"],
)
def test_github_check_run_matches_on_check_metadata(
    tmp_path: Path,
    pull_requests: list[object] | None,
    number: int | None,
    check_name: str | None,
    output: dict[str, str],
    expected_text: tuple[str, str | None],
) -> None:
    """Check runs match on run metadata, never on check names or output text."""
    api_url = "https://api.github.com/repos/owner/repo/check-runs/15"
    html_url = "https://github.com/owner/repo/runs/15"
    check_run: dict[str, object] = {
        "id": 15,
        "name": check_name,
        "output": output,
        "status": "completed",
        "conclusion": "failure",
        "head_sha": "abc123",
        "check_suite": {"id": 23, "head_branch": "main"},
        "url": api_url,
    }
    if pull_requests is not None:
        check_run["pull_requests"] = pull_requests
    match: dict[str, str | bool | int] = {
        "repo": "owner/repo",
        "id": 15,
        "status": "completed",
        "conclusion": "failure",
        "sha": "abc123",
        "check_suite_id": 23,
        "branch": "main",
    }
    if number is not None:
        check_run["html_url"] = html_url
        match["number"] = number
    event = _deliver_to_github_subscription(tmp_path, "check_run.completed", {"check_run": check_run}, match)
    if check_name is not None:
        by_name = ExternalEventSourceSpec(source_id="github", kind=event.kind, match={"name": check_name})
        assert not matches_external_event(by_name, event)
    assert event.data == {**match, "action": "completed", "url": html_url if number is not None else api_url}
    assert (event.title, event.summary) == expected_text


def test_github_check_suite_preserves_id_and_url_for_subscription_matching(tmp_path: Path) -> None:
    """check_suite.completed preserves check_suite.id and check_suite.url so match={'id': ...} fans out cleanly."""
    secret = _GH_SECRET
    runtime_paths, config = _setup_event_source_api(
        tmp_path,
        event_sources={
            "gh": {
                "kind": "github",
                "secret_env": "GH_CS_SECRET",
                "allowed_repos": ["mindroom-ai/mindroom"],
                "subscribers": [_ALICE],
            },
        },
        env={"GH_CS_SECRET": secret},
    )
    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(
        _make_external_rule(
            trigger_id="cs-match-id",
            owner_user_id=_ALICE,
            source_id="gh",
            kind="check_suite.completed",
            match={"repo": "mindroom-ai/mindroom", "id": 987654, "conclusion": "failure"},
        ),
    )

    body_obj = {
        "action": "completed",
        "repository": {"full_name": "mindroom-ai/mindroom"},
        "sender": {"login": "github-actions[bot]"},
        "check_suite": {
            "id": 987654,
            "status": "completed",
            "conclusion": "failure",
            "head_branch": "main",
            "head_sha": "abc1234",
            "url": "https://api.github.com/repos/mindroom-ai/mindroom/check-suites/987654",
            "head_commit": {"message": "ci run"},
        },
    }
    payload = json.dumps(body_obj).encode("utf-8")
    with TestClient(api_main.app) as client:
        resp = client.post(
            "/api/event-sources/gh",
            content=payload,
            headers={
                "X-GitHub-Event": "check_suite",
                "X-GitHub-Delivery": "deliv-cs-987654",
                "X-Hub-Signature-256": _github_signature(payload, secret),
                "Content-Type": "application/json",
            },
        )
    assert resp.status_code == 202
    assert resp.json()["matched_rules"] == 1
    due = store.list_due_firings()
    assert len(due) == 1
    assert due[0].event.data["id"] == 987654
    assert due[0].event.data["url"] == "https://api.github.com/repos/mindroom-ai/mindroom/check-suites/987654"
    assert config.triggers.enabled is True


@pytest.mark.parametrize("use_fallbacks", [False, True], ids=["primary-fields", "fallback-fields"])
def test_github_workflow_run_matches_on_workflow_and_keeps_run_name_untrusted(
    tmp_path: Path,
    use_fallbacks: bool,
) -> None:
    """Workflow runs match on structured fields and keep both title sources out of event data."""
    secret = _GH_SECRET
    runtime_paths, _config = _setup_event_source_api(
        tmp_path,
        event_sources={
            "gh": {
                "kind": "github",
                "secret_env": "GH_WR_SECRET",
                "allowed_repos": ["mindroom-ai/mindroom"],
                "subscribers": [_ALICE],
            },
        },
        env={"GH_WR_SECRET": secret},
    )
    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(
        _make_external_rule(
            trigger_id="wr-deploys",
            owner_user_id=_ALICE,
            source_id="gh",
            kind="workflow_run.completed",
            match={
                "workflow": ".github/workflows/deploy.yml",
                "event": "workflow_dispatch",
                "branch": "main",
                "conclusion": "success",
            },
        ),
    )

    def run(delivery: str, *, path: str, event: str, conclusion: str) -> dict[str, object]:
        body = json.dumps(
            {
                "action": "completed",
                "repository": {"full_name": "mindroom-ai/mindroom"},
                "sender": {"login": "octocat"},
                "workflow": None if use_fallbacks else {"path": path, "name": "Deploy Services"},
                "workflow_run": {
                    "id": 4242,
                    "path": path,
                    "event": event,
                    "status": "completed",
                    "conclusion": conclusion,
                    "head_branch": "main",
                    "head_sha": "abc1234",
                    "run_number": 17,
                    "display_title": None if use_fallbacks else "Deploy api-service to prod",
                    "name": "Deploy Services",
                    "triggering_actor": None if use_fallbacks else {"login": "octocat"},
                    "actor": {"login": "original-actor"},
                    "html_url": "https://github.com/mindroom-ai/mindroom/actions/runs/4242",
                },
            },
        ).encode("utf-8")
        with TestClient(api_main.app) as client:
            resp = client.post(
                "/api/event-sources/gh",
                content=body,
                headers={
                    "X-GitHub-Event": "workflow_run",
                    "X-GitHub-Delivery": delivery,
                    "X-Hub-Signature-256": _github_signature(body, secret),
                    "Content-Type": "application/json",
                },
            )
        assert resp.status_code == 202
        return resp.json()

    assert (
        run("wr-ci", path=".github/workflows/ci.yml", event="pull_request", conclusion="success")["matched_rules"] == 0
    )
    assert (
        run("wr-failed", path=".github/workflows/deploy.yml", event="workflow_dispatch", conclusion="failure")[
            "matched_rules"
        ]
        == 0
    )
    assert (
        run("wr-deploy", path=".github/workflows/deploy.yml", event="workflow_dispatch", conclusion="success")[
            "matched_rules"
        ]
        == 1
    )
    due = store.list_due_firings()
    assert len(due) == 1
    event = due[0].event
    assert event.kind == "workflow_run.completed"
    assert event.data == {
        "repo": "mindroom-ai/mindroom",
        "id": 4242,
        "action": "completed",
        "workflow": ".github/workflows/deploy.yml",
        "event": "workflow_dispatch",
        "status": "completed",
        "conclusion": "success",
        "branch": "main",
        "sha": "abc1234",
        "run_number": 17,
        "actor": "original-actor" if use_fallbacks else "octocat",
        "url": "https://github.com/mindroom-ai/mindroom/actions/runs/4242",
    }
    assert event.title == ("Deploy Services" if use_fallbacks else "Deploy api-service to prod")


def _hmac_sig(body: bytes, secret: str, *, prefix: str = "sha256=") -> str:
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"{prefix}{digest}"


def test_verify_and_normalize_hmac_webhook_variants_and_errors(tmp_path: Path) -> None:
    """verify_and_normalize_hmac_webhook enforces 503/401/400 errors and normalizes header, dot-path, and fallback fields."""
    secret = "hmac-super-secret"  # noqa: S105
    paths_no_secret = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={},
    )
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"CUSTOM_HMAC_SECRET": secret},
    )
    src = HmacEventSourceConfig(
        secret_env="CUSTOM_HMAC_SECRET",  # noqa: S106
        signature_header="X-Custom-Sig",
        signature_prefix="sha256=",
        kind_field="meta.event_type",
        allowed_kinds=["deploy.done", "alert.fired"],
        subscribers=[_ALICE],
    )
    body = json.dumps(
        {
            "meta": {"event_type": "deploy.done"},
            "id": 42,
            "actor": "ci-bot",
            "title": "T" * 600,
            "summary": "S" * 2500,
            "text": "Deploy finished",
            "env": "prod",
        },
    ).encode("utf-8")

    # 503 when secret env var is missing
    with pytest.raises(ExternalSourceUnavailableError):
        verify_and_normalize_hmac_webhook(
            source_id="ops",
            source=src,
            headers={"X-Custom-Sig": _hmac_sig(body, secret)},
            body=body,
            runtime_paths=paths_no_secret,
        )

    # 401 on missing / wrong / wrong-prefix signature
    for bad_headers in (
        {},
        {"X-Custom-Sig": "sha256=deadbeef"},
        {"X-Custom-Sig": _hmac_sig(body, secret, prefix="")},
    ):
        with pytest.raises(ExternalSourceAuthError):
            verify_and_normalize_hmac_webhook(
                source_id="ops",
                source=src,
                headers=bad_headers,
                body=body,
                runtime_paths=paths,
            )

    # Uppercase hex is normalized and accepted; dot-path kind, int id, bounded fields, and full data preserved
    event = verify_and_normalize_hmac_webhook(
        source_id="ops",
        source=src,
        headers={"x-custom-sig": "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest().upper()},
        body=body,
        runtime_paths=paths,
        now=1234.0,
    )
    assert isinstance(event, TriggerEvent)
    assert event.source_type == "external_event"
    assert event.source_id == "ops"
    assert event.kind == "deploy.done"
    assert event.event_id == "42"
    assert event.actor == "ci-bot"
    assert event.title is not None
    assert len(event.title) == 500
    assert event.summary is not None
    assert len(event.summary) == 2000
    assert event.text == "Deploy finished"
    assert event.data["env"] == "prod"

    # 400 on bad JSON, non-dict JSON, missing kind, or oversized event_id (even for disallowed kinds).
    for bad_body in (b"not-json", b"[1,2]", b"{}"):
        with pytest.raises(ExternalSourceBadRequestError):
            verify_and_normalize_hmac_webhook(
                source_id="ops",
                source=src,
                headers={"X-Custom-Sig": _hmac_sig(bad_body, secret)},
                body=bad_body,
                runtime_paths=paths,
            )

    huge_id_body = json.dumps({"meta": {"event_type": "disallowed"}, "event_id": "x" * 300}).encode()
    with pytest.raises(ExternalSourceBadRequestError, match="Event ID exceeds maximum length"):
        verify_and_normalize_hmac_webhook(
            source_id="ops",
            source=src,
            headers={"X-Custom-Sig": _hmac_sig(huge_id_body, secret)},
            body=huge_id_body,
            runtime_paths=paths,
        )

    # Bare hex signature + kind_header + event_id_header fallback to sha256 body hash (and ignores bool id)
    bare_src = HmacEventSourceConfig(
        secret_env="CUSTOM_HMAC_SECRET",  # noqa: S106
        signature_header="Linear-Signature",
        signature_prefix="",
        kind_header="Linear-Event",
        event_id_header="Linear-Delivery",
    )
    no_id_body = json.dumps({"id": True, "team": "eng"}).encode()
    ev_fallback = verify_and_normalize_hmac_webhook(
        source_id="linear",
        source=bare_src,
        headers={
            "Linear-Signature": _hmac_sig(no_id_body, secret, prefix=""),
            "Linear-Event": "Issue",
        },
        body=no_id_body,
        runtime_paths=paths,
    )
    assert isinstance(ev_fallback, TriggerEvent)
    assert ev_fallback.kind == "Issue"
    assert ev_fallback.event_id == f"sha256:{hashlib.sha256(no_id_body).hexdigest()[:32]}"

    ev_header_id = verify_and_normalize_hmac_webhook(
        source_id="linear",
        source=bare_src,
        headers={
            "Linear-Signature": _hmac_sig(no_id_body, secret, prefix=""),
            "Linear-Event": "Issue",
            "Linear-Delivery": "lin-deliv-99",
        },
        body=no_id_body,
        runtime_paths=paths,
    )
    assert ev_header_id.event_id == "lin-deliv-99"

    with pytest.raises(ExternalSourceBadRequestError):
        verify_and_normalize_hmac_webhook(
            source_id="linear",
            source=bare_src,
            headers={"Linear-Signature": _hmac_sig(no_id_body, secret, prefix="")},
            body=no_id_body,
            runtime_paths=paths,
        )


def test_hmac_event_source_api_fanout_dedupe_and_access_recheck(tmp_path: Path) -> None:
    """POST /api/event-sources/{source_id} verifies HMAC webhooks, fans out, deduplicates, and rechecks allowed_kinds."""
    secret = "api-hmac-secret"  # noqa: S105
    woke: list[bool] = []
    runtime_paths, config = _setup_event_source_api(
        tmp_path,
        event_sources={
            "alerts": {
                "kind": "hmac",
                "secret_env": "ALERT_HMAC_SECRET",
                "signature_header": "X-Alert-Sig",
                "signature_prefix": "sha256=",
                "kind_field": "alert.type",
                "allowed_kinds": ["page.triggered"],
                "subscribers": [_ALICE],
            },
        },
        env={"ALERT_HMAC_SECRET": secret},
        on_reactive_event=lambda: woke.append(True),
    )
    source_cfg = config.triggers.event_sources["alerts"]
    validate_subscription_against_source(source_cfg, kind="page.triggered", match={"service": "api"})
    with pytest.raises(ValueError, match="not allowed"):
        validate_subscription_against_source(source_cfg, kind="page.ignored", match={})

    store = ReactiveTriggerStore(runtime_paths)
    store.create_trigger(
        _make_external_rule(
            trigger_id="hmac-sub",
            owner_user_id=_ALICE,
            source_id="alerts",
            kind="page.triggered",
            match={"service": "api"},
        ),
    )
    store.create_trigger(_make_external_rule(trigger_id="stale-hmac-rule", source_id="alerts", kind="page.ignored"))

    payload = json.dumps({"alert": {"type": "page.triggered"}, "service": "api", "text": "5xx spike"}).encode()
    headers = {"X-Alert-Sig": _hmac_sig(payload, secret), "Content-Type": "application/json"}
    path = "/api/event-sources/alerts"
    ignored_body = b'{"alert":{"type":"page.ignored"},"id":42}'
    huge_id = json.dumps({"alert": {"type": "page.ignored"}, "event_id": "x" * 300}).encode()
    try:
        with TestClient(api_main.app) as client:
            assert client.post(path, content=ignored_body).status_code == 401
            bad_sig = client.post(path, content=ignored_body, headers={"X-Alert-Sig": "sha256=bad"})
            assert bad_sig.status_code == 401

            ignored = client.post(path, content=ignored_body, headers={"X-Alert-Sig": _hmac_sig(ignored_body, secret)})
            assert ignored.status_code == 202
            assert ignored.json() == {
                "accepted": True,
                "source_id": "alerts",
                "event_id": "42",
                "matched_rules": 0,
                "ignored": "event_not_allowed",
            }
            assert store.list_due_firings() == []
            assert woke == []

            for invalid in (b"not json", b"{}", huge_id):
                assert (
                    client.post(path, content=invalid, headers={"X-Alert-Sig": _hmac_sig(invalid, secret)}).status_code
                    == 400
                )

            ok = client.post(path, content=payload, headers=headers)
            assert ok.status_code == 202
            assert ok.json()["matched_rules"] == 1
            assert "ignored" not in ok.json()

            # Same body hashes to same sha256 dedupe_key -> deduplicated
            dup = client.post(path, content=payload, headers=headers)
            assert dup.status_code == 202
            assert dup.json()["matched_rules"] == 0
            assert len(woke) == 1
    finally:
        api_main.unbind_external_trigger_runtime(api_main.app)

    due = store.list_due_firings()
    assert len(due) == 1
    spec = ExternalEventSourceSpec(source_id="alerts", kind="page.triggered", match={"service": "api"})
    assert (
        check_external_event_source_access(
            owner_user_id=_ALICE,
            source_spec=spec,
            event=due[0].event,
            config=config,
            runtime_paths=runtime_paths,
        )
        is None
    )
    # Revoking allowed_kinds fails closed at dispatch access check
    revoked_config = config.model_copy(deep=True)
    revoked_src = revoked_config.triggers.event_sources["alerts"]
    assert isinstance(revoked_src, HmacEventSourceConfig)
    revoked_src.allowed_kinds = ["other.kind"]
    assert (
        check_external_event_source_access(
            owner_user_id=_ALICE,
            source_spec=spec,
            event=due[0].event,
            config=revoked_config,
            runtime_paths=runtime_paths,
        )
        == "source_grant_revoked"
    )

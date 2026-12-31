"""End-to-end tests for unified GitHub PR watching (ETag poller + webhook nudge)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import random
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import nio
import pytest

from mindroom import github_client as ghc
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.approval.tool_approval import evaluate_tool_approval, tool_may_require_approval, toolkit_approval_alias
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.config.main import Config
from mindroom.config.triggers import (
    GitHubEventSourceConfig,
    HmacEventSourceConfig,
    TriggersConfig,
)
from mindroom.constants import (
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    SKIP_MENTIONS_KEY,
    SOURCE_KIND_KEY,
    TURN_RESTRICTIONS_KEY,
    RuntimePaths,
    resolve_primary_runtime_paths,
)
from mindroom.credentials.manager import CredentialsUnreadableError
from mindroom.custom_tools.triggers import TriggersTools
from mindroom.dispatch_source import REACTIVE_TRIGGER_SOURCE_KIND
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.journal_dispatch import _scheduled_trigger_as_message
from mindroom.matrix.client_delivery import DeliveredMatrixEvent
from mindroom.matrix.provenance import stamped
from mindroom.matrix.state import MatrixState
from mindroom.matrix_content_keys import SILENT_SCHEDULE_CLEARTEXT_KEY, SILENT_SCHEDULE_EVENT_TYPE
from mindroom.message_target import MessageTarget
from mindroom.reactive_triggers import github_pr
from mindroom.reactive_triggers.dispatch import check_reactive_source_access
from mindroom.reactive_triggers.event_sources import EventSourceRegistry
from mindroom.reactive_triggers.external_sources import fan_out_external_event, verify_and_normalize_github_webhook
from mindroom.reactive_triggers.github_pr import GitHubPRPoller
from mindroom.reactive_triggers.models import (
    GitHubPRCheckpoint,
    GitHubPRSourceSpec,
    ReactiveTriggerRecord,
    TriggerEvent,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.turn_restrictions import (
    AUTOMATION_WRITE_CAPABILITY,
    SCRIPT_CHECK_WRITE_CAPABILITY,
    GitHubPRScope,
    TurnRestrictions,
    github_allowed_repos_digest,
)
from tests.access_schema_support import joined_member_state_response, joined_members_response
from tests.agent_tool_helpers import toolkit_offers
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.event_source_fakes import FakeEventSource
from tests.identity_helpers import entity_ids
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fakes import ready_runtime
from tests.runtime_fixture_helpers import bind_runtime_paths, make_conversation_reader_mock, make_relation_lookup
from tests.support.delivery import thread_reply_client

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.tool_system.invocation import CallResult

_OWNER, _OTHER = "@owner:example.org", "@other:example.org"
_ROOM, _THREAD = "!lobby:example.org", "$thread_root"
_GH_ENV_NAME, _GH_HMAC_KEY = "TEST_GH_WEBHOOK_SECRET", "super-secret-webhook-key"


def _gh_source(
    allowed_repos: list[str],
    *,
    subscribers: list[str] | None = None,
    allowed_events: list[str] | None = None,
) -> GitHubEventSourceConfig:
    subs = [_OWNER] if subscribers is None else subscribers
    kw: dict[str, Any] = {} if allowed_events is None else {"allowed_events": allowed_events}
    return GitHubEventSourceConfig(secret_env=_GH_ENV_NAME, allowed_repos=allowed_repos, subscribers=subs, **kw)


def _config(
    tmp_path: Path,
    *,
    event_sources: dict[str, Any] | None = None,
    github_pr_polling_enabled: bool = True,
    min_poll: int = 60,
    max_triggers: int = 50,
    max_watches: int = 20,
) -> tuple[Config, RuntimePaths]:
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={_GH_ENV_NAME: _GH_HMAC_KEY},
    )
    state = MatrixState.load(runtime_paths=paths)
    state.add_room("lobby", _ROOM, "#lobby:example.org", "Lobby")
    save_matrix_state(state, paths)
    policy = TriggersConfig(
        event_sources=event_sources or {},
        github_pr_polling_enabled=github_pr_polling_enabled,
        min_github_pr_poll_interval_seconds=min_poll,
        max_reactive_triggers_per_owner=max_triggers,
        max_github_pr_watches_per_owner=max_watches,
    )
    dev = {"display_name": "Dev", "model": "default", "rooms": ["lobby"], "access": {"users": [_OWNER, _OTHER]}}
    raw = {
        "models": {"default": {"provider": "openai", "id": "gpt-test"}},
        "agents": {"dev": dev},
        "rooms": {"lobby": {"display_name": "Lobby"}},
        "triggers": policy.model_dump(mode="json"),
    }
    return bind_runtime_paths(Config.model_validate(raw), paths), paths


def _room_client(*, resolved_thread: bool = False) -> SimpleNamespace:
    joined_users = {_OWNER: SimpleNamespace(user_id=_OWNER)}
    rooms = {_ROOM: SimpleNamespace(room_id=_ROOM, users=joined_users)}
    rkey = json.dumps([_THREAD, "resolved"], separators=(",", ":"))
    tag_state: dict[str, dict[str, Any] | None] = {
        "resolved": {"set_by": _OWNER, "set_at": "2026-11-25T10:00:00Z"} if resolved_thread else None,
    }

    async def get_state(room_id: str) -> object:
        evs = [
            {
                "type": "m.room.member",
                "state_key": user_id,
                "sender": user_id,
                "event_id": f"$m{index}",
                "origin_server_ts": 1000,
                "content": {"membership": "join"},
            }
            for index, user_id in enumerate(joined_users, start=1)
        ]
        if (tag_c := tag_state["resolved"]) is not None:
            evs.append(
                {
                    "type": THREAD_TAGS_EVENT_TYPE,
                    "state_key": rkey,
                    "sender": _OWNER,
                    "event_id": "$t1",
                    "origin_server_ts": 1001,
                    "content": tag_c,
                },
            )
        return nio.RoomGetStateResponse(events=evs, room_id=room_id)

    async def get_ev(room_id: str, event_type: str, state_key: str = "") -> object:
        if event_type == "m.room.member":
            return joined_member_state_response(room_id, event_type, state_key, joined_users=joined_users)
        if event_type == THREAD_TAGS_EVENT_TYPE and state_key == rkey and (tag_c := tag_state["resolved"]) is not None:
            return nio.RoomGetStateEventResponse(tag_c, event_type, state_key, room_id)
        if event_type == "m.room.power_levels":
            pl = {"users": {_OWNER: 100, "@mindroom_dev:example.org": 100}, "events_default": 0, "state_default": 50}
            return nio.RoomGetStateEventResponse(pl, event_type, "", room_id)
        if event_type == "m.room.create":
            return nio.RoomGetStateEventResponse({"creator": _OWNER, "room_version": "10"}, event_type, "", room_id)
        return nio.RoomGetStateEventError(message="not found", status_code="M_NOT_FOUND", room_id=room_id)

    async def put_state(room_id: str, event_type: str, content: dict[str, Any], state_key: str = "") -> object:
        if event_type == THREAD_TAGS_EVENT_TYPE and state_key == rkey:
            tag_state["resolved"] = content
        return nio.RoomPutStateResponse(event_id="$reopen_tag", room_id=room_id)

    return SimpleNamespace(
        rooms=rooms,
        user_id="@mindroom_dev:example.org",
        tag_state=tag_state,
        room_get_state=AsyncMock(side_effect=get_state),
        room_get_state_event=AsyncMock(side_effect=get_ev),
        room_put_state=AsyncMock(side_effect=put_state),
        joined_members=AsyncMock(return_value=joined_members_response(_ROOM, *joined_users)),
    )


def _tool_ctx(config: Config, paths: RuntimePaths) -> ToolRuntimeContext:
    client = _room_client()
    orch = SimpleNamespace(
        config=config,
        agent_bots={"dev": SimpleNamespace(running=True, client=client, agent_name="dev")},
        agent_reply_memberships=AgentReplyMembershipIndex(),
        reactive_triggers=SimpleNamespace(notify_work=MagicMock(), event_sources=None),
    )
    return make_test_tool_runtime_context(
        agent_name="dev",
        target=MessageTarget.resolve(room_id=_ROOM, thread_id=_THREAD, reply_to_event_id=None),
        requester_id=_OWNER,
        client=client,
        config=config,
        runtime_paths=paths,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        orchestrator=orch,
    )


async def _watch(tool: TriggersTools, **kwargs: object) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(await cast("Any", tool).triggers_write(action="watch_pr", **kwargs)))


async def _trig(tool: TriggersTools, **kwargs: object) -> dict[str, Any]:
    action = kwargs.get("action")
    fn = cast("Any", tool).triggers_read if action in {"list", "history", "test"} else cast("Any", tool).triggers_write
    return cast("dict[str, Any]", json.loads(await fn(**kwargs)))


def _scoped_turn(config: Config, paths: RuntimePaths) -> ToolRuntimeContext:
    source = config.triggers.event_sources["gh"]
    assert isinstance(source, GitHubEventSourceConfig)
    return replace(
        _tool_ctx(config, paths),
        turn_restrictions=TurnRestrictions(
            denied=frozenset({AUTOMATION_WRITE_CAPABILITY, SCRIPT_CHECK_WRITE_CAPABILITY}),
            github_pr_scope=GitHubPRScope(
                source_id="gh",
                requester_id=_OWNER,
                agent_name="dev",
                room_id=_ROOM,
                thread_id=_THREAD,
                allowed_repos_digest=github_allowed_repos_digest(source.allowed_repos),
            ),
        ),
    )


async def _policy_write(context: ToolRuntimeContext, action: str, **arguments: object) -> CallResult:
    with tool_runtime_context(context):
        return await run_tool_call(
            toolkit_offers(TriggersTools(), "triggers_write"),
            {"action": action, **arguments},
            ToolCallContext(run_id="run", session_id="session", user_id=context.requester_id),
            middleware=(build_tool_hook_middleware(context.hooks, context.config, context.runtime_paths),),
        )


def _cp(store: ReactiveTriggerStore, tid: str) -> GitHubPRCheckpoint:
    cp = store._get_github_pr_checkpoint(tid)
    assert cp is not None
    return cp


def _rule(store: ReactiveTriggerStore, tid: str) -> ReactiveTriggerRecord:
    rec = store.get_trigger(tid)
    assert rec is not None
    return rec


def _pr(
    repo: str,
    number: int,
    *,
    state: str = "open",
    merged: bool = False,
    sha: str = "sha1",
    closed_at: str | None = None,
) -> dict[str, Any]:
    return {
        "state": "closed" if merged else state,
        "merged": merged,
        "merged_at": "2026-11-25T12:00:00Z" if merged else None,
        "closed_at": closed_at,
        "title": f"PR {number}",
        "html_url": f"https://github.com/{repo}/pull/{number}",
        "head": {"sha": sha},
    }


def _chk(
    cid: int,
    name: str,
    conclusion: str | None,
    *,
    status: str = "completed",
    suite: int | str | None = None,
) -> dict[str, Any]:
    run = {"id": cid, "name": name, "status": status, "conclusion": conclusion}
    if suite is not None:
        run["check_suite"] = {"id": suite}
    return run


def _suite(sid: int | str, status: str, count: int, *, conclusion: str | None = None) -> dict[str, Any]:
    return {"id": sid, "status": status, "latest_check_runs_count": count, "conclusion": conclusion}


def _cmt(cid: int, body: str, login: str = "alice", *, user_type: str = "User") -> dict[str, Any]:
    return {"id": cid, "event": "commented", "body": body, "user": {"login": login, "type": user_type}}


def _rc(
    cid: int,
    rid: int | None,
    path: str,
    body: str,
    login: str = "alice",
    updated_at: str = "2026-11-25T10:00:00Z",
) -> dict[str, Any]:
    return {
        "id": cid,
        "pull_request_review_id": rid,
        "path": path,
        "body": body,
        "updated_at": updated_at,
        "user": {"login": login},
    }


class _FakeGitHub:
    """In-memory GitHub REST handler exercising real github_get_json ETag, Link, and rate-limit parsing."""

    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, object, dict[str, str]]] = {}
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.on_request: Callable[[str], Awaitable[None]] | None = None

    def set_json(
        self,
        path: str,
        payload: object,
        *,
        status: int = 200,
        etag: str | None = None,
        headers: dict[str, str] | None = None,
        next_path: str | None = None,
        last_path: str | None = None,
    ) -> None:
        hdrs = dict(headers or {})
        if etag is not None:
            hdrs["ETag"] = etag
        links = [
            f'<https://api.github.com{p}>; rel="{rel}"' for rel, p in (("next", next_path), ("last", last_path)) if p
        ]
        if links:
            hdrs["Link"] = ", ".join(links)
        self.routes[path] = (status, payload, hdrs)

    def seed_open(self, repo: str, number: int, *, sha: str = "sha1", tag: str = "e") -> None:
        self.set_json(f"/repos/{repo}/pulls/{number}", _pr(repo, number, sha=sha), etag=f'"{tag}p"')
        self.set_json(f"/repos/{repo}/issues/{number}/timeline?per_page=100&page=1", [], etag=f'"{tag}t"')
        rc_base = f"/repos/{repo}/pulls/{number}/comments?sort=updated"
        self.set_json(f"{rc_base}&direction=desc&per_page=100", [], etag=f'"{tag}cs"')
        self.set_json(f"{rc_base}&direction=asc&per_page=100", [], etag=f'"{tag}c"')
        chk_p = f"/repos/{repo}/commits/{sha}/check-runs?per_page=100&page=1"
        self.set_json(chk_p, {"check_runs": []}, etag=f'"{tag}k"')
        self.set_json(f"/repos/{repo}/commits/{sha}/check-suites?per_page=100&page=1", {"check_suites": []})

    def client(self) -> httpx.AsyncClient:
        async def _handler(request: httpx.Request) -> httpx.Response:
            path = request.url.raw_path.decode("ascii")
            if self.on_request is not None:
                await self.on_request(path)
            inm = request.headers.get("if-none-match")
            self.calls.append((path, inm, request.headers.get("authorization")))
            route = self.routes.get(path)
            if route is None and "&since=" in path:
                prefix, _, rest = path.partition("&since=")
                tail = f"&{rest.partition('&')[2]}" if "&" in rest else ""
                route = self.routes.get(f"{prefix}{tail}")
            status, payload, hdrs = route or (404, {"message": "Not Found"}, {})
            if status == 200 and inm and hdrs.get("ETag") == inm:
                return httpx.Response(304, headers=hdrs, request=request)
            return httpx.Response(status, json=payload, headers=hdrs, request=request)

        return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _patch_github(
    monkeypatch: pytest.MonkeyPatch,
    fake: _FakeGitHub,
    *,
    token_fn: Callable[..., Awaitable[tuple[str | None, ghc.GitHubAuthMode]]] | None = None,
) -> httpx.AsyncClient:
    http, orig_get = fake.client(), ghc.github_get_json

    async def _get(
        path: str,
        *,
        token: str | None,
        etag: str | None = None,
        client: httpx.AsyncClient | None = None,  # noqa: ARG001
        timeout_seconds: float = 20.0,
    ) -> ghc.GitHubGetResult:
        return await orig_get(path, token=token, etag=etag, client=http, timeout_seconds=timeout_seconds)

    async def _default_tok(*_args: object) -> tuple[str | None, ghc.GitHubAuthMode]:
        return ("tok-owner", "token")

    monkeypatch.setattr(ghc, "github_get_json", _get)
    monkeypatch.setattr(ghc, "resolve_owner_github_token", token_fn or _default_tok)
    return http


def _deliver_gh(
    src_cfg: GitHubEventSourceConfig,
    cfg: Config,
    paths: RuntimePaths,
    store: ReactiveTriggerStore,
    gh_event: str,
    repo: str,
    delivery_id: str,
    now: float,
    *,
    action: str | None = None,
) -> tuple[list[str], int, bool]:
    payload: dict[str, Any] = {"repository": {"full_name": repo}}
    if gh_event == "pull_request":
        pr = {"number": 5, "title": "Fix", "head": {"ref": "f", "sha": "sha1"}, "base": {"ref": "main"}}
        payload |= {"action": "synchronize", "pull_request": pr}
    elif gh_event == "issue_comment":
        payload |= {"issue": {"number": 5, "pull_request": {}}, "comment": {"id": 1}}
    elif gh_event == "check_run":
        payload["check_run"] = _chk(1, "tests", "success")
    if action is not None:
        payload["action"] = action
    body = json.dumps(payload).encode("utf-8")
    sig = "sha256=" + hmac.new(_GH_HMAC_KEY.encode("utf-8"), body, hashlib.sha256).hexdigest()
    hdrs = {"X-GitHub-Delivery": delivery_id, "X-GitHub-Event": gh_event, "X-Hub-Signature-256": sig}
    ev = verify_and_normalize_github_webhook(
        source_id="gh",
        source=src_cfg,
        headers=hdrs,
        body=body,
        runtime_paths=paths,
        now=now,
    )
    assert isinstance(ev, TriggerEvent)
    if action is not None:
        assert ev.kind == f"{gh_event}.{action}"
    nudged = False

    def _on_nudged() -> None:
        nonlocal nudged
        nudged = True

    matched = fan_out_external_event(
        source_id="gh",
        source=src_cfg,
        event=ev,
        store=store,
        config=cfg,
        runtime_paths=paths,
        now=now,
        on_github_pr_nudged=_on_nudged,
    )
    return [r.trigger_id for r, _ in store.list_due_github_pr_triggers(now=now)], matched, nudged


@pytest.mark.asyncio
@pytest.mark.parametrize("draft_only", [None, True])
async def test_watch_pr_delivery_mode_validation_limits_and_unreadable_pat(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    draft_only: bool | None,
) -> None:
    """watch_pr binds covering webhooks with zero idle polling, falls back to polling, and enforces policy/quotas."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 1, tag="o1")
    fake.set_json("/repos/org/owned/issues/1/timeline?per_page=100&page=1", [_cmt(1, "old")])
    fake.seed_open("ext/repo", 2, tag="e2")
    fake.set_json("/repos/ext/repo/pulls/3", _pr("ext/repo", 3, merged=True))
    _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])}, min_poll=120, max_watches=2)
    tool, store = TriggersTools(), ReactiveTriggerStore(paths)

    with tool_runtime_context(_tool_ctx(cfg, paths)):
        wh = await _watch(tool, repo="org/owned", number=1, trigger_id="pr-wh", draft_only=draft_only)
        assert (wh["status"], wh["delivery_mode"], wh["webhook_source_id"], wh["auth_mode"]) == (
            "ok",
            "webhook",
            "gh",
            "token",
        )
        assert (wh["trigger"]["target"]["reopen_on_fire"], wh["trigger"]["target"]["thread_id"]) == (True, _THREAD)
        assert wh["trigger"]["target"]["draft_only"] is bool(draft_only)
        expected_prompt = "without taking external action" if draft_only else "explicitly authorized"
        assert expected_prompt in wh["trigger"]["target"]["prompt"]
        assert (wh["trigger"]["source"]["ignore_bots"], wh["trigger"]["source"]["auto_disable_on_close"]) == (
            True,
            True,
        )
        assert wh["trigger"]["expires_at"] is not None
        assert abs((wh["trigger"]["expires_at"] - wh["trigger"]["created_at"]) - 720.0 * 3600.0) < 1.0
        assert (_cp(store, "pr-wh").seeded, _cp(store, "pr-wh").next_poll_at) == (True, None)
        assert store.list_due_github_pr_triggers(now=time.time() + 1_000) == []

        polled = await _watch(tool, repo="ext/repo", number=2, poll_interval_seconds=30, trigger_id="pr-poll")
        assert (polled["status"], polled["delivery_mode"], polled["webhook_source_id"]) == ("ok", "poll", None)
        assert polled["trigger"]["target"]["draft_only"] is True
        assert polled["trigger"]["target"]["reopen_on_fire"] is True
        assert "without taking external action" in polled["trigger"]["target"]["prompt"]
        assert polled["trigger"]["source"]["poll_interval_seconds"] == 120
        assert _cp(store, "pr-poll").next_poll_at is not None

        for bad_kwargs, expected in (
            ({"number": 1}, "repo is required"),
            ({"repo": "   ", "number": 1}, "repo is required"),
            ({"repo": "bad-repo", "number": 1}, "Invalid GitHub repository"),
            ({"repo": "ext/repo"}, "number is required"),
            ({"repo": "ext/repo", "number": True}, "positive integer"),
            ({"repo": "ext/repo", "number": False}, "positive integer"),
            ({"repo": "ext/repo", "number": 0}, "positive integer"),
            ({"repo": "ext/repo", "number": -2}, "positive integer"),
            ({"repo": "ext/repo", "number": "2"}, "positive integer"),
            ({"repo": "ext/repo", "number": 2, "poll_interval_seconds": True}, "integer"),
            ({"repo": "ext/repo", "number": 2, "room_id": _ROOM}, "cannot be used with action='watch_pr'"),
            (
                {"repo": "ext/repo", "number": 2, "triage_instructions": "only prod"},
                "cannot be used with action='watch_pr'",
            ),
            ({"repo": "ext/repo", "number": 2, "thread_key": "k"}, "cannot be used with action='watch_pr'"),
        ):
            bad_res = await _watch(tool, **bad_kwargs)
            assert bad_res["status"] == "error", (bad_kwargs, bad_res)
            assert expected in bad_res["message"], (bad_kwargs, bad_res)

        merged_err = await _watch(tool, repo="ext/repo", number=3)
        assert (merged_err["status"], "already merged" in merged_err["message"]) == ("error", True)
        quota_err = await _watch(tool, repo="ext/repo", number=2, trigger_id="pr-over")
        assert (quota_err["status"], "GitHub PR watch limit" in quota_err["message"]) == ("error", True)

        assert (await _trig(tool, action="set_enabled", enabled=False, trigger_id="pr-poll"))["status"] == "ok"
        pr_2b = await _watch(
            tool,
            repo="ext/repo",
            number=2,
            trigger_id="pr-2b",
            include_bots=True,
            draft_only=False,
            reopen_on_fire=False,
            auto_disable_on_close=False,
        )
        assert pr_2b["status"] == "ok"
        assert pr_2b["trigger"]["target"]["draft_only"] is False
        assert (
            pr_2b["trigger"]["source"]["ignore_bots"],
            pr_2b["trigger"]["source"]["auto_disable_on_close"],
            pr_2b["trigger"]["target"]["reopen_on_fire"],
        ) == (False, False, False)
        reen_err = await _trig(tool, action="set_enabled", enabled=True, trigger_id="pr-poll")
        assert (reen_err["status"], "GitHub PR watch limit" in reen_err["message"]) == ("error", True)

    np_cfg, np_paths = _config(
        tmp_path / "nopoll",
        event_sources={"gh": _gh_source(["org/owned"])},
        github_pr_polling_enabled=False,
    )
    with tool_runtime_context(_tool_ctx(np_cfg, np_paths)):
        assert (await _watch(tool, repo="ext/repo", number=2))["status"] == "error"
        assert (await _watch(tool, repo="org/owned", number=1))["delivery_mode"] == "webhook"

    fake.calls.clear()

    async def _unreadable(*_args: object) -> tuple[str | None, ghc.GitHubAuthMode]:
        msg = "corrupt credentials.json"
        raise CredentialsUnreadableError(msg)

    monkeypatch.setattr(ghc, "resolve_owner_github_token", _unreadable)
    with tool_runtime_context(_tool_ctx(np_cfg, np_paths)):
        err = await _watch(tool, repo="org/owned", number=1, trigger_id="pr-unreadable")
        assert (err["status"], "Unable to resolve GitHub credentials" in err["message"]) == ("error", True)
    assert fake.calls == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("default_httpx_ca")
async def test_service_reuses_the_pr_client_until_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ETag poll after another nudge uses the same client; stopping the service releases it."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 5)
    get = ghc.github_get_json
    http = _patch_github(monkeypatch, fake)
    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])})
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo="org/owned", number=5, trigger_id="pr-pool"))["status"] == "ok"

    monkeypatch.setattr(ghc, "github_get_json", get)
    factory = MagicMock(return_value=http)
    monkeypatch.setattr(github_pr, "_github_pr_http_client", factory)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    polls: asyncio.Queue[int] = asyncio.Queue()
    poll = service._poll_github_prs_once

    async def record_poll() -> int:
        count = await poll()
        polls.put_nowait(count)
        return count

    monkeypatch.setattr(service, "_poll_github_prs_once", record_poll)
    try:
        fake.calls.clear()
        store.nudge_github_pr_checkpoints(["pr-pool"], now=time.time() - 1)
        await service.sync(cfg)
        assert await asyncio.wait_for(polls.get(), timeout=5) == 0
        store.nudge_github_pr_checkpoints(["pr-pool"], now=time.time() - 1)
        service.notify_work()
        assert await asyncio.wait_for(polls.get(), timeout=5) == 0
        factory.assert_called_once_with()
        assert [etag for path, etag, _ in fake.calls if path == "/repos/org/owned/pulls/5"] == ['"ep"', '"ep"']
        assert not http.is_closed
    finally:
        await service.stop()
    assert http.is_closed


@pytest.mark.asyncio
async def test_webhook_nudge_end_to_end_concurrent_nudge_and_revocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Signed GitHub webhooks nudge matching watches, preserve concurrent nudges, and fail closed on revocation."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 5, tag="w5")
    http = _patch_github(monkeypatch, fake)

    src_cfg = _gh_source(["org/owned", "org/other"])
    src_cfg.allowed_events.append("ping")
    cfg, paths = _config(tmp_path, event_sources={"gh": src_cfg})
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo="org/owned", number=5, trigger_id="pr-wh-5"))[
            "delivery_mode"
        ] == "webhook"

    for tid, owner, enabled in (("pr-dis", _OWNER, False), ("pr-unauth", _OTHER, True)):
        rec = ReactiveTriggerRecord(
            trigger_id=tid,
            owner_user_id=owner,
            enabled=enabled,
            source=GitHubPRSourceSpec(repo="org/owned", number=9, webhook_source_id="gh"),
            target=TriggerTargetSpec(agent="dev", room_id=_ROOM, prompt="Watch"),
            created_at=1000.0,
            updated_at=1000.0,
        )
        store.create_trigger(rec, initial_github_pr_checkpoint=GitHubPRCheckpoint(seeded=True, updated_at=1000.0))

    assert _deliver_gh(src_cfg, cfg, paths, store, "ping", "org/owned", "d-ping", 2000.0) == ([], 0, False)
    assert _deliver_gh(src_cfg, cfg, paths, store, "ping", "org/owned", "d-ping-action", 2000.0, action="created") == (
        [],
        0,
        False,
    )
    assert _deliver_gh(src_cfg, cfg, paths, store, "pull_request", "org/other", "d-other", 2001.0) == ([], 0, False)

    fake.set_json("/repos/org/owned/issues/5/timeline?per_page=100&page=1", [_cmt(50, "LGTM!")], etag='"w5t-2"')
    assert _deliver_gh(src_cfg, cfg, paths, store, "pull_request", "org/owned", "d-hit1", 2010.0) == (
        ["pr-wh-5"],
        0,
        True,
    )

    nudged = False

    async def _inject_nudge(path: str) -> None:
        nonlocal nudged
        if not nudged and "/timeline" in path:
            nudged = True
            store.nudge_github_pr_checkpoints(["pr-wh-5"], now=2015.0)

    fake.on_request = _inject_nudge
    active_cfg = cfg
    poller = GitHubPRPoller(store=store, config_provider=lambda: active_cfg, runtime_paths=paths, client=http)
    assert await poller.poll_due_once(now=2010.0) == 1
    firings = store.list_firings(trigger_id="pr-wh-5")
    assert [f.event.summary for f in firings] == ["Comment by alice: LGTM!"]
    assert _cp(store, "pr-wh-5").next_poll_at == 2015.0

    fake.on_request = None
    assert await poller.poll_due_once(now=2015.0) == 0
    assert _cp(store, "pr-wh-5").next_poll_at is None
    assert store.list_due_github_pr_triggers(now=time.time() + 1_000) == []

    for expected, sources in (
        ("source_grant_revoked", {"gh": _gh_source(["org/other"])}),
        ("source_grant_revoked", {"gh": _gh_source(["org/owned"], allowed_events=["pull_request"])}),
        ("source_subscriber_revoked", {"gh": _gh_source(["org/owned"], subscribers=[_OTHER])}),
        ("source_removed", {}),
    ):
        store.nudge_github_pr_checkpoints(["pr-wh-5"], now=2020.0)
        active_cfg, _ = _config(tmp_path, event_sources=sources)
        rev_cfg = active_cfg
        fake.calls.clear()
        assert await poller.poll_due_once(now=2020.0) == 0
        assert fake.calls == []
        assert _cp(store, "pr-wh-5").next_poll_at is None
        access = await check_reactive_source_access(
            rule=_rule(store, "pr-wh-5"),
            event=firings[0].event,
            source_bot=None,
            config=rev_cfg,
            runtime_paths=paths,
            memberships=AgentReplyMembershipIndex(),
        )
        assert access is not None
        assert (access.status, access.reason) == ("skipped", expected)


@pytest.mark.asyncio
async def test_poller_etag_304_timeline_pagination_and_grouped_review_comments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seeding jumps directly to rel='last', 304 PR still polls collections, and timeline/review pagination advances cleanly."""
    fake = _FakeGitHub()
    tl = "/repos/ext/repo/issues/10/timeline?per_page=100&page="
    rc_seed = "/repos/ext/repo/pulls/10/comments?sort=updated&direction=desc&per_page=100"
    rc1 = "/repos/ext/repo/pulls/10/comments?sort=updated&direction=asc&per_page=100&since=2026-11-25T10:00:00Z"
    rc2 = f"{rc1}&page=2"
    fake.set_json("/repos/ext/repo/pulls/10", _pr("ext/repo", 10), etag='"pr10"')
    fake.set_json(f"{tl}1", [_cmt(1, "old")], last_path=f"{tl}10")
    fake.set_json(f"{tl}10", [_cmt(100, "seed tail")], etag='"tl10"')
    fake.set_json(rc_seed, [_rc(500, None, "a.py", "old inline", "bob", "2026-11-25T10:00:00Z")], etag='"rc0"')
    http = _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        created = await _watch(
            TriggersTools(),
            repo="ext/repo",
            number=10,
            events=["activity"],
            ignore_actors=["muted"],
            include_bots=False,
            trigger_id="pr-10",
        )
        assert created["status"] == "ok"

    assert [p for p, _, _ in fake.calls if "/timeline" in p] == [f"{tl}1", f"{tl}10"]
    assert store.list_firings(trigger_id="pr-10") == []

    tl10 = [
        _cmt(100, "seed tail"),
        _cmt(101, "bot", "ci[bot]", user_type="Bot"),
        _cmt(102, "muted", "muted"),
        {"id": 103, "event": "reviewed", "state": "approved", "body": "Ship it", "user": {"login": "alice"}},
    ]
    fake.set_json(f"{tl}10", tl10, etag='"tl10-new"', next_path=f"{tl}11")
    fake.set_json(
        f"{tl}11",
        [{"id": 104, "event": "labeled", "label": {"name": "ready"}, "actor": {"login": "alice"}}],
        next_path=f"{tl}12",
    )
    fake.set_json(f"{tl}12", [_cmt(105, "page 12", "carol")], next_path=f"{tl}13")
    fake.set_json(f"{tl}13", [_cmt(106, "page 13", "dave")], etag='"tl13"')
    fake.set_json(
        rc1,
        [
            _rc(500, None, "a.py", "old inline", "bob", "2026-11-25T10:00:00Z"),
            _rc(501, None, "c.py", "Solo", "erin", "2026-11-25T10:01:00Z"),
        ],
        etag='"rc-new"',
        next_path=rc2,
    )
    fake.set_json(
        rc2,
        [
            _rc(502, 77, "a.py", "First", updated_at="2026-11-25T10:02:00Z"),
            _rc(503, 77, "b.py", "Second", updated_at="2026-11-25T10:03:00Z"),
        ],
    )
    fake.set_json(
        "/repos/ext/repo/pulls/10/comments?sort=updated&direction=asc&per_page=100&since=2026-11-25T10:03:00Z",
        [_rc(503, 77, "b.py", "Second", updated_at="2026-11-25T10:03:00Z")],
    )

    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    t0 = time.time() + 1_000
    assert await poller.poll_due_once(now=t0) == 1
    assert "checks_etag" not in _cp(store, "pr-10").state
    items = store.list_firings(trigger_id="pr-10")[0].event.data["items"]
    assert [it["type"] for it in items] == ["review", "labeled", "comment", "review_comment", "review_comments"]
    grouped = next(it for it in items if it["type"] == "review_comments")
    assert (grouped["count"], [c["id"] for c in grouped["comments"]]) == (2, [502, 503])
    assert (_cp(store, "pr-10").state["timeline_page"], _cp(store, "pr-10").state["timeline_etag"]) == (13, None)

    assert await poller.poll_due_once(now=t0 + 10_000) == 1
    assert any(f.event.summary == "Comment by dave: page 13" for f in store.list_firings(trigger_id="pr-10"))
    assert (_cp(store, "pr-10").state["timeline_page"], _cp(store, "pr-10").state["timeline_etag"]) == (13, '"tl13"')


@pytest.mark.parametrize(
    ("overrides", "blocker", "attempts"),
    [
        pytest.param({"mergeability_gated": True, "attempts": 8}, "mergeability", 8, id="mergeability-capped"),
        pytest.param({"pending_suite": True, "suites_truncated": True}, "pending_suite", 4, id="pending-suite"),
        pytest.param({"suites_truncated": True}, "truncated_suites", 0, id="truncated-suites"),
        pytest.param({}, "settle", 0, id="settle"),
        pytest.param({"settle_until": None}, None, 0, id="unblocked"),
        pytest.param({"overall": "failing", "mergeability_gated": True}, None, 0, id="failure-not-gated"),
    ],
)
def test_ci_passing_verdict(overrides: dict[str, Any], blocker: str | None, attempts: int) -> None:
    """Only genuine passing blockers downgrade the verdict and drop its ETag."""
    clear = {"mergeability_gated": False, "pending_suite": False, "suites_truncated": False}
    snapshot = {"overall": "passing", "settle_until": 120.0, "attempts": 3}
    inputs = clear | snapshot | overrides
    etag = '"checks"'
    actual_blocker, overall, checks_etag, retry_attempts, poll_at = github_pr._ci_passing_verdict(etag=etag, **inputs)
    assert (actual_blocker, retry_attempts) == (blocker, attempts)
    assert (overall, checks_etag) == (("pending", None) if blocker else (inputs["overall"], etag))
    assert poll_at == (120.0 if blocker == "settle" else None)


@pytest.mark.asyncio
async def test_check_runs_304_only_updates_etag() -> None:
    """An unchanged check-runs snapshot must not consume the suite retry state."""
    state = {
        "ci_head_sha": "sha1",
        "ci_head_seen_at": 100.0,
        "ci_suite_gate_attempts": 3,
        "last_ci_overall": "pending",
        "seen_check_suite_ids": ["20", "10"],
        "checks_etag": '"old"',
    }
    before = dict(state)
    fetch = AsyncMock(return_value=ghc.GitHubGetResult(304, '"refreshed"', None, {}, False, None))
    await github_pr._poll_check_runs("ext/repo", "sha1", state, fetch, [], seed_only=False, now=105.0, min_poll=60.0)
    fetch.assert_awaited_once_with("/repos/ext/repo/commits/sha1/check-runs?per_page=100&page=1", '"old"')
    assert state == before | {"checks_etag": '"refreshed"'}


@pytest.mark.asyncio
@pytest.mark.parametrize("already_failing", [True, False], ids=["failing", "passing"])
async def test_watch_pr_reports_seeded_ci_without_replaying_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    already_failing: bool,
) -> None:
    """Report the existing CI snapshot at seed time, then fire only for new transitions."""
    fake = _FakeGitHub()
    fake.seed_open("ext/repo", 4689)
    check_path = "/repos/ext/repo/commits/sha1/check-runs?per_page=100&page=1"
    suites_path = "/repos/ext/repo/commits/sha1/check-suites?per_page=100&page=1"
    url = "https://github.com/ext/repo/runs/1"
    lint = _chk(1, "pre-commit", "failure" if already_failing else "success") | {"html_url": url}
    passed = _chk(2, "pytest", "success")
    test = _chk(2, "pytest", None, status="in_progress") if already_failing else passed
    fake.set_json(check_path, {"check_runs": [lint, test]}, etag='"seed"')
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            result = await _watch(TriggersTools(), repo="ext/repo", number=4689, events=["ci"], trigger_id="seed-ci")
        assert result["status"] == "ok", result
        assert result["ci"] == {
            "status": "failing" if already_failing else "passing",
            "total_checks": 2,
            "pending_checks": int(already_failing),
            "failed_count": int(already_failing),
            "failed_checks": [{"id": "1", "name": "pre-commit", "conclusion": "failure", "url": url}]
            if already_failing
            else [],
            "truncated": False,
        }
        if already_failing:
            assert "will not re-notify; inspect ci.failed_checks now" in result["note"]
        else:
            assert result["note"] == (
                "All observed Check Runs already passed for this head SHA; "
                "no ci_passing notification will fire for this baseline."
            )
        expected_calls = ["/repos/ext/repo/pulls/4689", check_path]
        if not already_failing:
            expected_calls.append(suites_path)
        assert [path for path, _, _ in fake.calls] == expected_calls

        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        t0 = time.time() + 1_000
        if already_failing:
            fake.set_json(check_path, {"check_runs": [lint, passed]}, etag='"pytest-passed"')
        assert await poller.poll_due_once(now=t0) == 0
        assert store.list_firings(trigger_id="seed-ci") == []
        fake.set_json(check_path, {"check_runs": [lint, passed, _chk(3, "build", "failure")]})
        assert await poller.poll_due_once(now=t0 + 1_000) == 1
        items = store.list_firings(trigger_id="seed-ci")[0].event.data["items"]
        assert [(item["type"], item["id"]) for item in items] == [("ci_failure", "3")]
        fake.set_json(
            check_path,
            {"check_runs": [_chk(4, "pre-commit", "success"), passed, _chk(5, "build", "success")]},
        )
        assert await poller.poll_due_once(now=t0 + 2_000) == 1
        assert store.list_firings(trigger_id="seed-ci")[0].event.data["items"][0]["type"] == "ci_passing"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["non_passing", "pending", "none", "unavailable", "many_failed", "truncated"])
async def test_watch_pr_seeded_ci_edge_states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Bound the CI snapshot and only add a note when it conveys something actionable."""
    fake = _FakeGitHub()
    fake.seed_open("ext/repo", 21)
    checks = "/repos/ext/repo/commits/sha1/check-runs?per_page=100&page="
    if case == "unavailable":
        fake.set_json("/repos/ext/repo/pulls/21", _pr("ext/repo", 21) | {"head": {}})
    elif case == "truncated":
        for page in range(1, 4):
            runs = [_chk(idx, "check", "success") for idx in range(100 * page, 100 * (page + 1))]
            fake.set_json(f"{checks}{page}", {"check_runs": runs}, next_path=f"{checks}{page + 1}")
    else:
        runs = {
            "non_passing": [_chk(1, "test", "cancelled"), _chk(2, "lint", "success")],
            "pending": [_chk(1, "test", None, status="queued")],
            "many_failed": [_chk(idx, "a" if idx % 2 else "z", "failure") for idx in range(12, 0, -1)],
        }.get(case, [])
        if case == "many_failed":
            runs[-1]["html_url"] = "https://example.com/" + "x" * 2048
        fake.set_json(f"{checks}1", {"check_runs": runs})
    cfg, paths = _config(tmp_path)
    async with _patch_github(monkeypatch, fake):
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            result = await _watch(TriggersTools(), repo="ext/repo", number=21, events=["ci"])
    assert result["status"] == "ok", result
    ci = result["ci"]
    assert ci["status"] == {"truncated": "pending", "many_failed": "failing"}.get(case, case)
    assert ("note" in result) == (case not in {"none", "pending"})
    assert not any("/check-suites?" in path for path, _, _ in fake.calls)
    if case == "unavailable":
        assert ci == {"status": "unavailable"}
        assert len(fake.calls) == 1
        assert "existing Check Runs were not inspected" in result["note"]
    elif case == "truncated":
        assert (ci["total_checks"], ci["truncated"]) == (300, True)
        assert "first 3 pages and ci_passing is suppressed while truncated" in result["note"]
    elif case == "many_failed":
        assert (ci["total_checks"], ci["failed_count"], ci["truncated"]) == (12, 12, False)
        assert [run["id"] for run in ci["failed_checks"]] == ["1", "11", "3", "5", "7", "9", "10", "12", "2", "4"]
        assert ci["failed_checks"][0]["url"] is None
    else:
        assert (ci["total_checks"], ci["pending_checks"], ci["failed_count"]) == (len(runs), int(case == "pending"), 0)
        if case == "non_passing":
            assert "completed without all passing (for example cancelled)" in result["note"]


@pytest.mark.asyncio
async def test_watch_pr_seeds_ci_pending_on_truncated_suites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A passing snapshot needs the entire suites list, even when every inspected suite is completed."""
    repo, tid = "ext/repo", "truncated-suites"
    fake = _FakeGitHub()
    fake.seed_open(repo, 21)
    commit = f"/repos/{repo}/commits/sha1"
    suites = f"{commit}/check-suites?per_page=100&page="
    fake.set_json(f"{commit}/check-runs?per_page=100&page=1", {"check_runs": [_chk(1, "test", "success", suite=1)]})
    for page in range(1, 4):
        suite_page = {"check_suites": [_suite(sid, "completed", 1) for sid in range(100 * page - 99, 100 * page + 1)]}
        fake.set_json(f"{suites}{page}", suite_page, next_path=f"{suites}{page + 1}")
    fake.set_json(f"{suites}4", {"check_suites": [_suite(301, "completed", 1)]})
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=21, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook"), watch
        assert (watch["ci"]["status"], watch["ci"]["truncated"]) == ("pending", True)
        assert "Check Suites" in watch["note"]
        assert [path for path, _, _ in fake.calls if path.startswith(suites)] == [
            f"{suites}{page}" for page in range(1, 4)
        ]
        seed = _cp(store, tid)
        assert seed.next_poll_at is None

        now = seed.updated_at + 1
        assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "d1", now, action="completed")[2]
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=now) == 0
        checkpoint = _cp(store, tid)
        assert (checkpoint.state["last_ci_overall"], checkpoint.next_poll_at) == ("pending", None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "conclusion"),
    [
        pytest.param("actions", "skipped", id="5095-queued-actions"),
        pytest.param("webhook", "success", id="before-actions-register"),
        pytest.param("webhook", "skipped", id="docs-only-skipped"),
        pytest.param("low-quota", "neutral", id="docs-only-neutral-low-quota"),
        pytest.param("poll", "success", id="poll-backed"),
    ],
)
async def test_new_head_waits_for_check_registration(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    conclusion: str,
) -> None:
    """A fast green check on a push is not enough before Actions has registered the other checks."""
    repo, tid, sha = "ext/repo", "new-head-ci", "ce44946"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    webhook = case != "poll"
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src} if webhook else {}, github_pr_polling_enabled=not webhook)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook" if webhook else "poll"), watch
        seed = _cp(store, tid)
        now = seed.updated_at + 1 if webhook else seed.updated_at + 300
        fake.seed_open(repo, 5, sha=sha, tag="push")
        commit = f"/repos/{repo}/commits/{sha}"
        checks, suites = (f"{commit}/check-{kind}?per_page=100&page=1" for kind in ("runs", "suites"))
        fast_check = _chk(1, "fast", conclusion, suite=10)
        fake.set_json(checks, {"check_runs": [fast_check]}, etag='"fast"')
        actions = {"app": {"slug": "github-actions"}}
        if case == "actions":
            fake.set_json(suites, {"check_suites": [_suite(sid, "queued", 0) | actions for sid in (20, 30)]})
        elif case == "low-quota":
            fake.set_json(suites, {"check_suites": []}, headers={"x-ratelimit-remaining": "99"})
        if webhook:
            assert _deliver_gh(src, cfg, paths, store, "pull_request", repo, "push", now)[2]
        monkeypatch.setattr(random, "uniform", lambda _a, _b: 1.0)
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=now) == 0
        pending = _cp(store, tid)
        assert (pending.head_sha, pending.state["ci_head_seen_at"]) == (sha, now)
        assert (pending.state["last_ci_overall"], pending.state["checks_etag"]) == ("pending", None)
        due = now + {"poll": 300, "low-quota": 120}.get(case, 60)
        assert pending.next_poll_at == due
        assert pending.state.get("ci_suite_gate_poll_at") == (due if webhook else None)
        assert "ci_settle_poll_at" not in pending.state

        if case == "actions":
            assert pending.state["ci_suite_gate_attempts"] == 1
            assert await poller.poll_due_once(now=due) == 0
            due += 120
            assert _cp(store, tid).next_poll_at == due  # Still queued after the settle window; back off again.
            fake.set_json(suites, {"check_suites": [_suite(sid, "completed", 1) | actions for sid in (20, 30)]})
            fake.set_json(checks, {"check_runs": [fast_check, _chk(2, "unit", "success", suite=20)]}, etag='"green"')
        elif case == "low-quota":
            assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "early", now + 5, action="completed")[2]
            assert await poller.poll_due_once(now=now + 5) == 0
            due += 5
            assert _cp(store, tid).next_poll_at == due
        elif case == "webhook":
            fake.set_json(suites, {"check_suites": [_suite(40, "queued", 0) | {"app": {"slug": "greptile-apps"}}]})
            assert ReactiveTriggerStore(paths).nudge_idle_webhook_github_pr_checkpoints(now=now + 1) == 1
            assert await poller.poll_due_once(now=now + 1) == 0
            for offset in (5, 20):
                assert _deliver_gh(src, cfg, paths, store, "check_run", repo, f"early-{offset}", now + offset)[2]
                assert await poller.poll_due_once(now=now + offset) == 0
                pending = _cp(store, tid)
                assert pending.next_poll_at == due
                assert pending.state["ci_head_seen_at"] == now
                assert "ci_suite_gate_attempts" not in pending.state

        assert store.list_firings(trigger_id=tid) == []
        assert await poller.poll_due_once(now=due - 1) == 0
        assert await poller.poll_due_once(now=due) == 1
        items = store.list_firings(trigger_id=tid)[0].event.data["items"]
        assert [(item["type"], item["sha"]) for item in items] == [("ci_passing", sha)]
        settled = _cp(store, tid)
        assert "ci_head_seen_at" not in settled.state
        assert settled.next_poll_at == (None if webhook else due + 300)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["fresh", "green", "legacy", "clock-skew"])
async def test_ci_settle_from_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Only a freshly seeded, not-yet-green head needs a settle window."""
    repo, tid = "ext/repo", "seed-settle"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    checks = f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1"
    passing = {"check_runs": [_chk(1, "docs", "skipped")]}
    if case == "green":
        fake.set_json(checks, passing, etag='"baseline"')
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        seed = _cp(store, tid)
        assert watch["ci"]["status"] == ("passing" if case == "green" else "none")
        assert seed.state.get("ci_head_seen_at") == (None if case == "green" else seed.updated_at)
        if case == "legacy":
            seed.state.pop("ci_head_seen_at")
            store.upsert_github_pr_checkpoint(tid, seed)

        now = seed.updated_at + (-1 if case == "clock-skew" else 1)
        fake.set_json(checks, passing, etag='"changed"')
        assert store.nudge_idle_webhook_github_pr_checkpoints(now=now) == 1
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=now) == int(case in {"legacy", "clock-skew"})
        if case == "fresh":
            assert _cp(store, tid).next_poll_at == seed.updated_at + 60
            assert await poller.poll_due_once(now=seed.updated_at + 60) == 1
        elif case == "green":
            assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "early", now + 1, action="completed")[2]
            assert await poller.poll_due_once(now=now + 1) == 0
            assert store.list_firings(trigger_id=tid) == []
        assert _cp(store, tid).next_poll_at is None
        assert "ci_head_seen_at" not in _cp(store, tid).state


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({"mergeable_state": "dirty"}, "conflicting", id="dirty-state"),
        pytest.param({"mergeable": False}, "conflicting", id="not-mergeable"),
        pytest.param({"mergeable": False, "mergeable_state": "unknown"}, "conflicting", id="false-over-unknown"),
        pytest.param({"mergeable": None, "mergeable_state": "dirty"}, "conflicting", id="dirty-over-null"),
        pytest.param({"mergeable": None}, "unknown", id="null-mergeable"),
        pytest.param({"mergeable_state": "unknown"}, "unknown", id="unknown-state"),
        pytest.param({"mergeable": True}, "clear", id="mergeable"),
        pytest.param({"mergeable_state": "blocked"}, "clear", id="blocked-state"),
        pytest.param({}, "unavailable", id="missing-fields"),
    ],
)
async def test_seed_pr_mergeability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, str | bool | None],
    expected: str,
) -> None:
    """Classify each GitHub mergeability field and give conflicts precedence over unknowns."""
    repo, number = "ext/repo", 5
    cfg, paths = _config(tmp_path)
    fake = _FakeGitHub()
    fake.set_json(f"/repos/{repo}/pulls/{number}", _pr(repo, number) | fields)
    monkeypatch.setattr(ghc, "resolve_owner_github_token", AsyncMock(return_value=(None, "anonymous")))
    async with fake.client() as http:
        seeded = await github_pr.seed_github_pr_watch(
            repo,
            number,
            ["merge"],
            owner_user_id=_OWNER,
            config=cfg,
            runtime_paths=paths,
            poll_interval_seconds=60,
            webhook_source_id=None,
            now=1.0,
            client=http,
        )
    assert seeded.checkpoint.state["pr_mergeability"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resolution", "conclusion", "seed_gated"),
    [
        ("push", "skipped", False),
        ("base", "skipped", False),
        ("base", "skipped", True),
        ("base-unknown", "skipped", False),
        ("unknown", "skipped", False),
        ("unknown", "skipped", True),
        ("unknown", "success", False),
        ("unknown", "success", True),
    ],
)
async def test_ci_passing_waits_for_mergeability(  # noqa: PLR0915 - exercise the full once-watch lifecycle.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resolution: str,
    conclusion: str,
    seed_gated: bool,
) -> None:
    """A passing checks snapshot cannot consume a once-watch until mergeability clears."""
    repo, tid = "ext/repo", "mergeability-ci"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    pr_path = f"/repos/{repo}/pulls/5"
    pr_etag = '"gated"'
    checks = f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1"
    unknown = resolution == "unknown"
    mergeable, mergeable_state = (None, "unknown") if unknown else (False, "dirty")
    gated_pr = _pr(repo, 5) | {"mergeable": mergeable, "mergeable_state": mergeable_state}
    runs = {"check_runs": [_chk(n, f"app-{n}", conclusion) for n in range(1, 4)]}
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    if seed_gated:
        fake.set_json(pr_path, gated_pr, etag=pr_etag)
        fake.set_json(checks, runs, etag='"completed"')
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid, once=True)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook"), watch
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        seed = _cp(store, tid)
        now = seed.updated_at
        if seed_gated:
            assert watch["ci"]["status"] == "pending"
            assert ("still computing PR mergeability" if unknown else "merge conflicts") in watch["note"]
        else:
            now += 120  # Initial head has already had time to settle.
            fake.set_json(pr_path, gated_pr, etag=pr_etag)
            fake.set_json(checks, runs, etag='"completed"')
            assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "skipped", now, action="completed")[2]
            assert await poller.poll_due_once(now=now) == 0
        gated = _cp(store, tid)
        assert gated.state["pr_mergeability"] == ("unknown" if unknown else "conflicting")
        assert (gated.state["last_ci_overall"], gated.state["checks_etag"]) == ("pending", None)
        assert gated.state["ci_head_seen_at"] == seed.updated_at
        assert gated.next_poll_at == gated.state["ci_suite_gate_poll_at"] == now + 60
        assert not any("/check-suites?" in path for path, _, _ in fake.calls)
        if resolution == "base-unknown":
            computing_pr = _pr(repo, 5) | {"mergeable": None, "mergeable_state": "unknown"}
            fake.set_json(pr_path, computing_pr, etag=pr_etag)
        assert await poller.poll_due_once(now=now + 60) == 0  # No new webhook required.
        if resolution == "base-unknown":
            assert _cp(store, tid).state["pr_mergeability"] == "unknown"
        assert [etag for path, etag, _ in fake.calls if path == pr_path][-1] is None
        assert _cp(store, tid).next_poll_at == now + 180
        assert _rule(store, tid).enabled
        assert store.list_firings(trigger_id=tid) == []

        sha = "sha2" if resolution == "push" else "sha1"
        if sha == "sha2":
            fake.seed_open(repo, 5, sha=sha)
            checks = checks.replace("sha1", sha)
            fake.set_json(checks, {"check_runs": [_chk(4, "unit", "success")]}, etag='"passed"')
        resolved_etag = pr_etag if sha == "sha1" else '"push"'
        fake.set_json(pr_path, _pr(repo, 5, sha=sha) | {"mergeable": True}, etag=resolved_etag)
        now += 180
        fake.calls.clear()
        assert await poller.poll_due_once(now=now) == int(unknown)
        assert [(path, etag) for path, etag, _ in fake.calls[:2]] == [(pr_path, None), (checks, None)]
        if not unknown:
            settling = _cp(store, tid)
            assert settling.state["ci_head_seen_at"] == now
            assert "ci_suite_gate_attempts" not in settling.state
            assert settling.next_poll_at == now + 60
            now += 60
            assert await poller.poll_due_once(now=now) == 1
        (firing,) = store.list_firings(trigger_id=tid)
        assert [(item["type"], item["sha"]) for item in firing.event.data["items"]] == [("ci_passing", sha)]
        assert store.claim_firing(firing.id, now=now) == "claimed"
        assert _rule(store, tid).disabled_reason == "once_consumed"


@pytest.mark.asyncio
async def test_mergeability_clear_resets_suite_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pending check suite starts its own backoff when unknown mergeability clears."""
    repo, tid = "ext/repo", "mergeability-suite-backoff"
    pr_path = f"/repos/{repo}/pulls/5"
    commit = f"/repos/{repo}/commits/sha1"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    fake.set_json(pr_path, _pr(repo, 5) | {"mergeable": None, "mergeable_state": "unknown"})
    fake.set_json(f"{commit}/check-runs?per_page=100&page=1", {"check_runs": [_chk(1, "unit", "success", suite=10)]})
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook"), watch
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        seed = _cp(store, tid)
        assert seed.state["ci_suite_gate_attempts"] == 1
        now = seed.updated_at + 60
        assert await poller.poll_due_once(now=now) == 0
        gated = _cp(store, tid)
        assert gated.state["pr_mergeability"] == "unknown"
        assert gated.state["ci_suite_gate_attempts"] == 2
        assert gated.next_poll_at == now + 120

        now += 120
        fake.set_json(pr_path, _pr(repo, 5) | {"mergeable": True})
        fake.set_json(f"{commit}/check-suites?per_page=100&page=1", {"check_suites": [_suite(20, "in_progress", 0)]})
        assert await poller.poll_due_once(now=now) == 0
        pending = _cp(store, tid)
        assert pending.state["pr_mergeability"] == "clear"
        assert pending.state["ci_suite_gate_attempts"] == 1
        assert pending.next_poll_at == pending.state["ci_suite_gate_poll_at"] == now + 60


@pytest.mark.asyncio
async def test_transient_unknown_keeps_passing_ci_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unchanged head becoming unknown and then clear cannot re-notify a passing baseline."""
    repo, tid = "ext/repo", "passing-ci"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    pr_path = f"/repos/{repo}/pulls/5"
    checks = f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1"
    fake.set_json(pr_path, _pr(repo, 5) | {"mergeable": True}, etag='"clear"')
    fake.set_json(checks, {"check_runs": [_chk(1, "unit", "success")]}, etag='"baseline"')
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        assert watch["ci"]["status"] == "passing"
        # Exercise the state field independently of null, including normalization.
        fake.set_json(pr_path, _pr(repo, 5) | {"mergeable_state": " UNKNOWN "}, etag='"async"')
        fake.set_json(checks, {"check_runs": [_chk(2, "unit", "success")]}, etag='"passing"')
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        now = _cp(store, tid).updated_at + 1_000
        assert await poller.poll_due_once(now=now) == 0
        state = _cp(store, tid).state
        assert (state["pr_mergeability"], state["last_ci_overall"], state["checks_etag"]) == (
            "unknown",
            "passing",
            '"passing"',
        )
        fake.set_json(pr_path, _pr(repo, 5) | {"mergeable": True}, etag='"async"')
        fake.calls.clear()
        assert await poller.poll_due_once(now=now + 1_000) == 0
        assert [(path, etag) for path, etag, _ in fake.calls[:2]] == [(pr_path, None), (checks, None)]
        assert store.list_firings(trigger_id=tid) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mergeable_state", "conclusions", "breakdown"),
    [
        ("blocked", ["skipped"] * 3, "3 skipped, none passed"),
        ("behind", ["neutral"], "1 neutral, none passed"),
        ("unstable", ["neutral", "skipped", "skipped"], "1 neutral, 2 skipped, none passed"),
        ("blocked", ["success", "neutral", "skipped"], "1 passed, 1 neutral, 1 skipped"),
    ],
)
async def test_non_clean_prs_report_truthful_ci_passing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mergeable_state: str,
    conclusions: list[str],
    breakdown: str,
) -> None:
    """Non-conflict states allow skipped and neutral checks with truthful event and seed text."""
    repo, tid = "ext/repo", "non-clean-ci"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    fake.set_json(f"/repos/{repo}/pulls/5", _pr(repo, 5) | {"mergeable_state": mergeable_state}, etag='"pr"')
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            assert (await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid))["status"] == "ok"
            runs = [_chk(idx, f"app-{idx}", conclusion) for idx, conclusion in enumerate(conclusions, 1)]
            fake.set_json(f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1", {"check_runs": runs})
            seeded = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id="seeded")
        assert seeded["ci"]["status"] == "passing"
        assert seeded["note"] == (
            f"Observed Check Runs for this head SHA already completed ({breakdown}); "
            "no ci_passing notification will fire for this baseline."
        )
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=_cp(store, tid).updated_at + 1_000) == 1
        (item,) = store.list_firings(trigger_id=tid)[0].event.data["items"]
        assert (item["type"], item["summary"]) == ("ci_passing", f"GitHub Check Runs for sha1: {breakdown}")


@pytest.mark.asyncio
async def test_force_push_resets_ci_settle_but_does_not_delay_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A force-push starts a new window without retaining the previous head's suite backoff."""
    repo, tid = "ext/repo", "force-push-settle"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    commit = f"/repos/{repo}/commits/sha1"
    fake.set_json(f"{commit}/check-runs?per_page=100&page=1", {"check_runs": [_chk(1, "fast", "success")]})
    actions = _suite(20, "queued", 0) | {"app": {"slug": "github-actions"}}
    fake.set_json(f"{commit}/check-suites?per_page=100&page=1", {"check_suites": [actions]})
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        assert watch["ci"]["status"] == "pending"
        seed = _cp(store, tid)
        assert seed.state["ci_suite_gate_attempts"] == 1
        now = seed.updated_at + 5
        fake.seed_open(repo, 5, sha="forced", tag="force")
        checks = f"/repos/{repo}/commits/forced/check-runs?per_page=100&page=1"
        fake.set_json(checks, {"check_runs": [_chk(1, "fast", "success")]})
        assert _deliver_gh(src, cfg, paths, store, "pull_request", repo, "force", now)[2]
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=now) == 0
        pending = _cp(store, tid)
        assert (pending.state["ci_head_seen_at"], pending.next_poll_at) == (now, now + 60)
        assert "ci_suite_gate_attempts" not in pending.state

        fake.set_json(f"/repos/{repo}/pulls/5", _pr(repo, 5, sha="forced") | {"mergeable": False}, etag='"dirty"')
        fake.set_json(checks, {"check_runs": [_chk(2, "unit", "failure")]})
        assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "failed", now + 1, action="completed")[2]
        assert await poller.poll_due_once(now=now + 1) == 1
        items = store.list_firings(trigger_id=tid)[0].event.data["items"]
        assert [(item["type"], item["sha"]) for item in items] == [("ci_failure", "forced")]
        assert _cp(store, tid).state["pr_mergeability"] == "conflicting"
        assert _cp(store, tid).next_poll_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "count"), [("queued", 0), ("in_progress", 2), ("requested", 2), ("queued", 2)])
async def test_poller_does_not_report_ci_passing_during_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    count: int,
) -> None:
    """A rerunning suite's failed/cancelled checks can disappear before their replacements are visible."""
    repo, tid = "ext/repo", "rerun-ci"
    pr_path = f"/repos/{repo}/pulls/20"
    checks = f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1"
    suites = f"/repos/{repo}/commits/sha1/check-suites?per_page=100&page=1"
    fake = _FakeGitHub()
    fake.seed_open(repo, 20)
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=20, events=["ci"], trigger_id=tid)
        assert watch["status"] == "ok", watch
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        passing = [_chk(1, "lint", "success", suite=10), _chk(2, "docs", "success", suite=10)]
        failed = [_chk(3, "unit", "failure", suite=20), _chk(4, "build", "cancelled", suite=20)]
        fake.set_json(checks, {"check_runs": passing + failed}, etag='"failed"')
        t0 = time.time() + 1_000
        fake.calls.clear()
        assert await poller.poll_due_once(now=t0) == 1
        assert _cp(store, tid).state["last_ci_overall"] == "failing"
        assert [item["type"] for item in store.list_firings(trigger_id=tid)[0].event.data["items"]] == ["ci_failure"]
        assert [(path, etag) for path, etag, _ in fake.calls] == [(pr_path, '"ep"'), (checks, '"ek"')]
        fake.calls.clear()
        assert await poller.poll_due_once(now=t0 + 1_000) == 0
        assert [(path, etag) for path, etag, _ in fake.calls] == [(pr_path, '"ep"'), (checks, '"failed"')]

        fake.set_json(checks, {"check_runs": passing}, etag='"rerun"')
        page2 = suites.removesuffix("1") + "2"
        fake.set_json(suites, {"check_suites": [_suite(10, "completed", 2)]}, next_path=page2)
        fake.set_json(page2, {"check_suites": [_suite(" 20 ", f" {status.upper()} ", count)]})
        enqueued = await poller.poll_due_once(now=t0 + 2_000)
        assert enqueued == 0, [f.event.data["items"] for f in store.list_firings(trigger_id=tid)]
        gated = _cp(store, tid).state
        assert gated["last_ci_overall"] == "pending"
        assert gated["checks_etag"] is None
        assert set(gated["seen_check_suite_ids"]) == {"10", "20"}

        fake.calls.clear()
        assert await poller.poll_due_once(now=t0 + 3_000) == 0
        assert [(path, etag) for path, etag, _ in fake.calls] == [
            (pr_path, '"ep"'),
            (checks, None),
            (suites, None),
            (page2, None),
        ]

        replacements = [_chk(5, "unit", "success", suite=20), _chk(6, "build", "success", suite=20)]
        fake.set_json(checks, {"check_runs": passing + replacements}, etag='"settled"')
        settled_suites = [
            _suite(10, "completed", 2),
            _suite(20, "completed", 2, conclusion=""),
            _suite(30, "queued", 0),
            _suite(40, "completed", 0, conclusion="failure"),
            _suite(50, "completed", 1, conclusion="success"),
            _suite(51, "completed", 1, conclusion="neutral"),
            _suite(52, "completed", 1, conclusion="skipped"),
        ]
        fake.set_json(suites, {"check_suites": settled_suites})
        assert await poller.poll_due_once(now=t0 + 4_000) == 1
        items = store.list_firings(trigger_id=tid)[0].event.data["items"]
        assert [(item["type"], item["total"]) for item in items] == [("ci_passing", 4)]

        fake.calls.clear()
        assert await poller.poll_due_once(now=t0 + 5_000) == 0
        assert [(path, etag) for path, etag, _ in fake.calls] == [(pr_path, '"ep"'), (checks, '"settled"')]


@pytest.mark.asyncio
async def test_poller_learns_check_suites_before_rerun_from_legacy_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refresh check suite history even if the first poll after upgrade sees unchanged runs."""
    repo, tid = "ext/repo", "legacy-ci"
    fake = _FakeGitHub()
    fake.seed_open(repo, 20)
    commit = f"/repos/{repo}/commits/sha1"
    checks, suites = (f"{commit}/check-{kind}?per_page=100&page=1" for kind in ("runs", "suites"))
    passing = _chk(1, "lint", "success", suite=10)
    failed = _chk(2, "unit", "failure", suite=20)
    fake.set_json(checks, {"check_runs": [passing, failed]}, etag='"failed"')
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=20, events=["ci"], trigger_id=tid)
        assert watch["status"] == "ok", watch
        seed = _cp(store, tid)
        assert (seed.state["last_ci_overall"], seed.state["checks_etag"]) == ("failing", '"failed"')
        seed.state.pop("seen_check_suite_ids")
        seed.state.pop("pr_mergeability")
        store.upsert_github_pr_checkpoint(tid, seed)

        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        pr_path = f"/repos/{repo}/pulls/20"
        fake.set_json(pr_path, _pr(repo, 20) | {"mergeable_state": "blocked"}, etag='"ep"')
        t0 = time.time() + 1_000
        assert await poller.poll_due_once(now=t0) == 0
        caught_up = _cp(store, tid)
        assert caught_up.state["pr_mergeability"] == "clear"

        fake.set_json(checks, {"check_runs": [passing]}, etag='"rerun"')
        fake.set_json(suites, {"check_suites": [_suite(10, "completed", 1), _suite(20, "queued", 0)]})
        enqueued = await poller.poll_due_once(now=t0 + 1_000)
        assert enqueued == 0, [f.event.data["items"] for f in store.list_firings(trigger_id=tid)]
        assert caught_up.state["seen_check_suite_ids"] == ["10", "20"]
        assert [etag for path, etag, _ in fake.calls if path == pr_path] == [None, None, '"ep"']
        assert _cp(store, tid).state["last_ci_overall"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "count", "min_poll"), [("in_progress", 0, 300), ("queued", 2, 30)])
async def test_watch_pr_seeds_ci_pending_during_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    count: int,
    min_poll: int,
) -> None:
    """A check_run-only CI webhook watch follows up after seeding until the suites settle."""
    repo, tid = "ext/repo", "seed-rerun"
    fake = _FakeGitHub()
    fake.seed_open(repo, 21)
    commit = f"/repos/{repo}/commits/sha1"
    checks, suites = (f"{commit}/check-{kind}?per_page=100&page=1" for kind in ("runs", "suites"))
    fake.set_json(checks, {"check_runs": [_chk(1, "lint", "success", suite=10)]}, etag='"unchanged"')
    fake.set_json(suites, {"check_suites": [_suite(20, status, count)]})
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False, min_poll=min_poll)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=21, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook"), watch
        assert watch["ci"]["status"] == "pending"
        seed = _cp(store, tid)
        assert seed.state["last_ci_overall"] == "pending"
        assert seed.next_poll_at == seed.state["ci_suite_gate_poll_at"] == seed.updated_at + min_poll

        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        due = seed.updated_at + 1
        fake.calls.clear()
        assert await poller.poll_due_once(now=due) == 0
        assert fake.calls == []
        assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "d1", due, action="completed")[2]
        assert _cp(store, tid).next_poll_at == due

        async def _concurrent_nudge(path: str) -> None:
            if path == suites:
                _, _, nudged = _deliver_gh(src, cfg, paths, store, "check_run", repo, "d2", due + 1, action="completed")
                assert nudged

        fake.on_request = _concurrent_nudge
        assert await poller.poll_due_once(now=due) == 0
        due += 1
        assert _cp(store, tid).next_poll_at == due
        fake.on_request = None

        delay = float(min_poll)
        for _ in range(8):
            assert await poller.poll_due_once(now=due) == 0
            next_due = _cp(store, tid).next_poll_at
            assert next_due is not None
            assert delay <= next_due - due <= 3_600
            delay, due = next_due - due, next_due
        assert delay == 3_600

        # The suites catch up without another check-run change or webhook.
        fake.set_json(suites, {"check_suites": [_suite(20, "completed", count)]})
        assert await poller.poll_due_once(now=due) == 1
        assert store.list_firings(trigger_id=tid)[0].event.data["items"][0]["type"] == "ci_passing"
        assert _cp(store, tid).next_poll_at is None


@pytest.mark.asyncio
async def test_poller_remembers_active_suites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A suite seen with runs still blocks passing when it returns to queued with zero runs."""
    repo, tid = "ext/repo", "suite-history"
    fake = _FakeGitHub()
    fake.seed_open(repo, 21)
    commit = f"/repos/{repo}/commits/sha1"
    checks, suites = (f"{commit}/check-{kind}?per_page=100&page=1" for kind in ("runs", "suites"))
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=21, events=["ci"], trigger_id=tid)
        assert watch["status"] == "ok", watch
        fake.set_json(checks, {"check_runs": [_chk(1, "lint", "success", suite=10)]})
        fake.set_json(suites, {"check_suites": [_suite(20, "in_progress", 0), _suite(30, "queued", 1)]})
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        now = time.time() + 1_000
        assert await poller.poll_due_once(now=now) == 0
        assert _cp(store, tid).state["seen_check_suite_ids"] == ["10", "20", "30"]

        fake.set_json(suites, {"check_suites": [_suite(20, "completed", 0), _suite(30, "queued", 0)]})
        assert await poller.poll_due_once(now=now + 1_000) == 0
        assert _cp(store, tid).state["last_ci_overall"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize(("remaining", "delay"), [("100", 60), ("99", 120)], ids=["normal-quota", "low-quota"])
async def test_webhook_poll_retries_when_suite_finishes_before_runs_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remaining: str,
    delay: int,
) -> None:
    """A completed failing suite invalidates the earlier passing runs snapshot."""
    repo, tid = "ext/repo", "suite-skew"
    fake = _FakeGitHub()
    fake.seed_open(repo, 21)
    commit = f"/repos/{repo}/commits/sha1"
    checks, suites = (f"{commit}/check-{kind}?per_page=100&page=1" for kind in ("runs", "suites"))
    src = _gh_source([repo], allowed_events=["pull_request", "check_run"])
    cfg, paths = _config(tmp_path, event_sources={"gh": src}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=21, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook"), watch
        fake.set_json(checks, {"check_runs": [_chk(1, "unit", "success", suite=10)]}, etag='"passing"')
        failed_suite = _suite(10, "completed", 1, conclusion="failure")
        fake.set_json(suites, {"check_suites": [failed_suite]}, headers={"x-ratelimit-remaining": remaining})
        now = _cp(store, tid).updated_at + 1
        assert _deliver_gh(src, cfg, paths, store, "check_run", repo, "d1", now, action="completed")[2]
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=now) == 0
        gated = _cp(store, tid)
        assert (gated.state["last_ci_overall"], gated.state["checks_etag"]) == ("pending", None)
        assert gated.next_poll_at == gated.state["ci_suite_gate_poll_at"] == now + delay

        fake.set_json(checks, {"check_runs": [_chk(2, "unit", "failure", suite=10)]}, etag='"failing"')
        assert await poller.poll_due_once(now=now + delay - 1) == 0
        assert await poller.poll_due_once(now=now + delay) == 1
        assert [item["type"] for item in store.list_firings(trigger_id=tid)[0].event.data["items"]] == ["ci_failure"]
        settled = _cp(store, tid)
        assert settled.next_poll_at is None
        assert "ci_suite_gate_poll_at" not in settled.state


@pytest.mark.asyncio
async def test_poller_ci_check_runs_transitions_cancelled_truncation_and_sha_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CI check-runs fail fast, keep cancelled silent, suppress truncated all-green, emit all-green once, and reset on new SHA."""
    fake = _FakeGitHub()
    fake.seed_open("ext/repo", 20, sha="shaA", tag="c20")
    http = _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo="ext/repo", number=20, events=["ci"], trigger_id="pr-ci"))[
            "status"
        ] == "ok"

    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    t0 = time.time() + 1_000
    c_a = "/repos/ext/repo/commits/shaA/check-runs?per_page=100&page="
    runs_a1 = [
        _chk(1, "pytest", "failure", suite=20),
        _chk(2, "cancel", "cancelled"),
        _chk(3, "lint", None, status="in_progress"),
    ]
    fake.set_json(f"{c_a}1", {"check_runs": runs_a1}, etag='"k1"')
    assert await poller.poll_due_once(now=t0) == 1
    assert [it["type"] for it in store.list_firings(trigger_id="pr-ci")[0].event.data["items"]] == ["ci_failure"]
    assert _cp(store, "pr-ci").state["seen_check_suite_ids"] == ["20"]
    runs_a2 = [_chk(1, "pytest", "failure"), _chk(2, "cancel", "cancelled"), _chk(3, "lint", "success")]
    fake.set_json(f"{c_a}1", {"check_runs": runs_a2}, etag='"k2"')
    assert await poller.poll_due_once(now=t0 + 10_000) == 0

    fake.set_json("/repos/ext/repo/pulls/20", _pr("ext/repo", 20, sha="shaB"), etag='"pB"')
    c_b = "/repos/ext/repo/commits/shaB/check-runs?per_page=100&page="
    for idx in (1, 2, 3):
        fake.set_json(f"{c_b}{idx}", {"check_runs": [_chk(idx, f"ok-{idx}", "success")]}, next_path=f"{c_b}{idx + 1}")
    assert await poller.poll_due_once(now=t0 + 20_000) == 0
    fake.set_json(f"{c_b}2", {"check_runs": [_chk(22, "build", "timed_out")]}, next_path=f"{c_b}3")
    assert await poller.poll_due_once(now=t0 + 30_000) == 1
    assert store.list_firings(trigger_id="pr-ci")[0].event.data["items"][0]["conclusion"] == "timed_out"

    fake.seed_open("ext/repo", 20, sha="shaC", tag="c20-new")
    c_c = "/repos/ext/repo/commits/shaC/check-runs?per_page=100&page=1"
    unit = _chk(31, "unit", "success", suite=" 30 ")
    fake.set_json(c_c, {"check_runs": [unit, _chk(32, "opt", "cancelled")]}, etag='"kC1"')
    assert await poller.poll_due_once(now=t0 + 40_000) == 0
    assert _cp(store, "pr-ci").state["seen_check_suite_ids"] == ["30"]
    fake.set_json(c_c, {"check_runs": [unit, _chk(32, "opt", "skipped")]}, etag='"kC2"')
    assert await poller.poll_due_once(now=t0 + 50_000) == 1
    first_pass = store.list_firings(trigger_id="pr-ci")[0].event
    assert first_pass.data["items"][0]["type"] == "ci_passing"
    assert first_pass.data["items"][0]["summary"] == "GitHub Check Runs for shaC: 1 passed, 1 skipped"
    assert await poller.poll_due_once(now=t0 + 60_000) == 0
    # Pass -> fail -> pass recovery on the same SHA must not be dropped by event dedupe.
    fake.set_json(c_c, {"check_runs": [_chk(31, "unit", "success"), _chk(33, "opt", "failure")]}, etag='"kC3"')
    assert await poller.poll_due_once(now=t0 + 70_000) == 1
    assert store.list_firings(trigger_id="pr-ci")[0].event.data["items"][0]["type"] == "ci_failure"
    fake.set_json(c_c, {"check_runs": [_chk(31, "unit", "success"), _chk(34, "opt", "success")]}, etag='"kC4"')
    assert await poller.poll_due_once(now=t0 + 80_000) == 1
    recovery_pass = store.list_firings(trigger_id="pr-ci")[0].event
    assert recovery_pass.data["items"][0]["type"] == "ci_passing"
    assert recovery_pass.data["items"][0]["summary"] == "All 2 GitHub Check Runs passed for shaC"
    assert recovery_pass.event_id != first_pass.event_id


@pytest.mark.asyncio
async def test_poller_rate_limit_buckets_adaptive_backoff_and_unreadable_pat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate limits pause only the affected bucket, low remaining doubles delay, and unreadable PATs fail closed."""
    fake = _FakeGitHub()
    fake.set_json("/repos/ext/r1/pulls/1", {}, status=429, headers={"Retry-After": "180"})
    fake.set_json("/repos/ext/r2/pulls/2", _pr("ext/r2", 2), headers={"x-ratelimit-remaining": "5"})
    fake.set_json("/repos/ext/r2/issues/2/timeline?per_page=100&page=1", [])
    fake.set_json("/repos/ext/r2/pulls/2/comments?sort=updated&direction=asc&per_page=100", [])

    async def _tok(owner: str, _cfg: Config, _paths: RuntimePaths) -> tuple[str | None, ghc.GitHubAuthMode]:
        if owner == "@broken:example.org":
            msg = "bad creds"
            raise CredentialsUnreadableError(msg)
        return ("tok1", "token") if owner == _OWNER else (None, "anonymous")

    http = _patch_github(monkeypatch, fake, token_fn=_tok)
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    base_cp = GitHubPRCheckpoint(head_sha="sha1", seeded=True, next_poll_at=1000.0, updated_at=900.0)
    for tid, owner, repo, num in (
        ("r-rl", _OWNER, "ext/r1", 1),
        ("r-anon", _OTHER, "ext/r2", 2),
        ("r-bad", "@broken:example.org", "ext/r3", 3),
    ):
        rec = ReactiveTriggerRecord(
            trigger_id=tid,
            owner_user_id=owner,
            source=GitHubPRSourceSpec(repo=repo, number=num, events=["activity"], poll_interval_seconds=100),
            target=TriggerTargetSpec(agent="dev", room_id=_ROOM, prompt="Watch"),
            created_at=900.0,
            updated_at=900.0,
        )
        store.create_trigger(rec, initial_github_pr_checkpoint=base_cp)

    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    assert await poller.poll_due_once(now=1000.0) == 0
    assert _cp(store, "r-rl").next_poll_at == 1180.0
    anon_nxt = _cp(store, "r-anon").next_poll_at
    assert anon_nxt is not None
    assert anon_nxt >= 1180.0
    assert (_cp(store, "r-bad").consecutive_errors, _cp(store, "r-bad").next_poll_at) == (1, 1200.0)
    assert all("/ext/r3/" not in p for p, _, _ in fake.calls)

    # Raising min_github_pr_poll_interval_seconds takes effect immediately and jitter never dips below the floor.
    fake.set_json("/repos/ext/r2/pulls/2", _pr("ext/r2", 2), headers={"x-ratelimit-remaining": "500"})
    raised_cfg, _ = _config(tmp_path, min_poll=240)
    monkeypatch.setattr("mindroom.reactive_triggers.github_pr.random.uniform", lambda _a, _b: 0.9)
    raised_poller = GitHubPRPoller(store=store, config_provider=lambda: raised_cfg, runtime_paths=paths, client=http)
    assert await raised_poller.poll_due_once(now=2000.0) == 0
    assert _cp(store, "r-anon").next_poll_at == 2240.0


@pytest.mark.asyncio
async def test_rate_limit_backoff_matching_ci_follow_up_survives_startup_nudge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A webhook can nudge early, then hit a rate limit that resumes at the original CI deadline."""
    repo, tid = "ext/repo", "rate-limit-ci"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    pr_path = f"/repos/{repo}/pulls/5"
    checks = f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1"
    fake.set_json(pr_path, _pr(repo, 5) | {"mergeable": None})
    fake.set_json(checks, {"check_runs": [_chk(1, "unit", "success")]})
    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source([repo])}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    async with _patch_github(monkeypatch, fake) as http:
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook")
        gated = _cp(store, tid)
        now, resume_at = gated.updated_at + 1, gated.updated_at + 60
        assert gated.next_poll_at == gated.state["ci_suite_gate_poll_at"] == resume_at
        assert store.nudge_github_pr_checkpoints([tid], now=now) == 1

        fake.set_json(pr_path, {}, status=429, headers={"Retry-After": "59"})
        poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
        assert await poller.poll_due_once(now=now) == 0
        assert store.nudge_idle_webhook_github_pr_checkpoints(now=now + 1) == 0
        backed_off = _cp(store, tid)
        assert backed_off.next_poll_at == resume_at
        assert "ci_suite_gate_poll_at" not in backed_off.state


@pytest.mark.asyncio
async def test_pr_health_notices_require_two_consecutive_failed_polls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An isolated 503 is silent; a second consecutive 503 opens a single notice streak."""
    repo, tid = "ext/repo", "pr-health-threshold"
    path = f"/repos/{repo}/pulls/7"
    fake = _FakeGitHub()
    fake.seed_open(repo, 7)
    http = _patch_github(monkeypatch, fake)
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo=repo, number=7, trigger_id=tid, events=["activity"]))[
            "status"
        ] == "ok"
    bot = SimpleNamespace(
        running=True,
        client=_room_client(),
        agent_name="dev",
        conversation_reader=make_conversation_reader_mock(),
    )
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$health", content_sent={}))
    monkeypatch.setattr("mindroom.reactive_triggers.dispatch.send_matrix_message", send)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=lambda: {"dev": cast("Any", bot)},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)

    async def poll(status: int, errors: int) -> int:
        if status == 200:
            fake.seed_open(repo, 7)
        else:
            fake.set_json(path, {}, status=status)
        next_poll_at = _cp(store, tid).next_poll_at
        assert next_poll_at is not None
        assert await poller.poll_due_once(now=next_poll_at) == 0
        assert _cp(store, tid).consecutive_errors == errors
        return await service._drain_due_health_notices_once()

    assert await poll(503, 1) == 0
    assert await poll(200, 0) == 0
    assert await poll(503, 1) == 0
    send.assert_not_awaited()

    assert await poll(503, 2) == 1
    assert await poll(503, 3) == 0
    assert await poll(200, 0) == 1
    failed, recovered = [call.args[2]["body"] for call in send.await_args_list]
    assert failed.startswith(f"⚠️ Trigger `{tid}` failed (`github_api_error`):")
    assert recovered == f"✅ Trigger `{tid}` recovered."


@pytest.mark.asyncio
async def test_pr_health_notices_survive_rate_limit_revocation_and_terminal_recovery(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One sanitized failure and recovery survive a PR poll that auto-disables the watch."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 7, tag="watch")
    http = _patch_github(monkeypatch, fake)
    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])})
    revoked, _ = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"], subscribers=[_OTHER])})
    active = cfg
    store = ReactiveTriggerStore(paths)
    tid = "pr-health"
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo="org/owned", number=7, trigger_id=tid, events=["activity"]))[
            "delivery_mode"
        ] == "webhook"
    wake = MagicMock()
    poller = GitHubPRPoller(
        store=store,
        config_provider=lambda: active,
        runtime_paths=paths,
        client=http,
        on_enqueued=wake,
    )
    path = "/repos/org/owned/pulls/7"
    start = time.time()

    async def poll(offset: float) -> None:
        store.nudge_github_pr_checkpoints([tid], now=start + offset)
        assert await poller.poll_due_once(now=start + offset) == 0

    active = revoked
    await poll(0)
    active = cfg
    fake.set_json(path, {}, status=429, headers={"Retry-After": "60"})
    await poll(1)
    assert store.list_due_health_notices() == []
    assert _cp(store, tid).active_error_streak_id is None

    async def fail_with_secret(_path: str) -> None:
        if not _cp(store, tid).consecutive_errors:
            store.nudge_github_pr_checkpoints([tid], now=start + 70.5)
        msg = "connection failed: api_key=placeholder-secret"
        raise httpx.ConnectError(msg)

    fake.on_request = fail_with_secret
    await poll(70)
    assert _cp(store, tid).next_poll_at == start + 70.5
    assert store.list_due_health_notices() == []
    await poll(71)
    (failure,) = store.list_due_health_notices()
    assert failure.error_code == "network_error"
    assert failure.error_message is not None
    assert "placeholder-secret" not in failure.error_message
    assert _cp(store, tid).consecutive_errors == 2
    fake.on_request = None
    fake.set_json(path, {}, status=429, headers={"Retry-After": "60"})
    await poll(72)
    active = revoked
    await poll(73)
    assert _cp(store, tid).active_error_streak_id == failure.streak_id
    assert store.list_due_health_notices() == [failure]
    wake.assert_called_once()

    active = cfg
    fake.set_json(path, _pr("org/owned", 7, state="closed"), etag='"closed"')
    await poll(140)
    (recovery,) = store.list_due_health_notices()
    assert (recovery.id, recovery.recovered_at) == (failure.id, start + 140)
    assert _cp(store, tid).active_error_streak_id is None
    assert _rule(store, tid).disabled_reason == "pr_closed"
    assert wake.call_count == 2

    reader = SimpleNamespace(latest_thread_event_id=AsyncMock(return_value="$latest"))
    bot = SimpleNamespace(running=True, client=_room_client(), agent_name="dev", conversation_reader=reader)
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$health", content_sent={}))
    monkeypatch.setattr("mindroom.reactive_triggers.dispatch.send_matrix_message", send)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=lambda: {"dev": cast("Any", bot)},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    with monkeypatch.context() as stale_snapshot:
        stale_snapshot.setattr(store, "list_due_health_notices", lambda: [failure])
        assert await service._drain_due_health_notices_once() == 0
    assert store.list_due_health_notices() == [recovery]
    assert await service._drain_due_health_notices_once() == 2
    assert send.await_args_list[0].args[2]["msgtype"] == "m.notice"
    assert send.await_args_list[1].args[2]["body"] == "✅ Trigger `pr-health` recovered."
    for call in send.await_args_list:
        content = stamped(call.args[2], call.kwargs["provenance"])
        assert content[TURN_RESTRICTIONS_KEY] == {"denied": [AUTOMATION_WRITE_CAPABILITY]}
        assert content[SKIP_MENTIONS_KEY] is True
        assert content["m.mentions"] == {}
        assert HOOK_SOURCE_KEY not in content
    assert store.list_due_health_notices() == []


@pytest.mark.asyncio
async def test_terminal_pr_health_recovery_survives_metadata_edit_and_redundant_disable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After failure was posted, edits and a no-op disable must leave the terminal recovery deliverable."""
    fake = _FakeGitHub()
    fake.seed_open("ext/repo", 7, tag="terminal")
    http = _patch_github(monkeypatch, fake)
    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    tid = "pr-terminal-health"
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo="ext/repo", number=7, trigger_id=tid, events=["activity"]))[
            "status"
        ] == "ok"
    bot = SimpleNamespace(
        running=True,
        client=_room_client(),
        agent_name="dev",
        conversation_reader=make_conversation_reader_mock(),
    )
    send = AsyncMock(return_value=DeliveredMatrixEvent(event_id="$health", content_sent={}))
    monkeypatch.setattr("mindroom.reactive_triggers.dispatch.send_matrix_message", send)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=lambda: {"dev": cast("Any", bot)},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    path = "/repos/ext/repo/pulls/7"
    now = time.time() + 1000
    fake.set_json(path, {}, status=503)
    assert await poller.poll_due_once(now=now) == 0
    next_poll_at = _cp(store, tid).next_poll_at
    assert next_poll_at is not None
    assert await poller.poll_due_once(now=next_poll_at) == 0
    (failure,) = store.list_due_health_notices()
    assert failure.error_code == "github_api_error"
    assert await service._drain_due_health_notices_once() == 1
    assert "failed" in send.await_args_list[-1].args[2]["body"]

    fake.set_json(path, _pr("ext/repo", 7, state="closed"))
    next_poll_at = _cp(store, tid).next_poll_at
    assert next_poll_at is not None
    assert await poller.poll_due_once(now=next_poll_at) == 0
    closed = _rule(store, tid)
    assert closed.disabled_reason == "pr_closed"
    (notice,) = store.list_due_health_notices()
    assert notice.failure_sent_at is not None
    assert notice.recovered_at is not None
    edited = store.update_trigger(closed.model_copy(update={"description": "Edited by owner"}))
    assert edited is not None
    assert edited.description == "Edited by owner"
    assert store.list_due_health_notices() == [notice]
    disabled = store.set_enabled(tid, False)
    assert disabled is not None
    assert disabled.disabled_reason == "pr_closed"
    assert store.list_due_health_notices() == [notice]
    assert await service._drain_due_health_notices_once() == 1
    assert send.await_args_list[-1].args[2]["body"] == f"✅ Trigger `{tid}` recovered."


@pytest.mark.asyncio
async def test_terminal_pr_close_lifecycle_reopen_thread_and_auto_disable_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminal PR events survive retries, reopen resolved threads, auto-disable on settle, and honor auto_disable_on_close=False."""
    fake = _FakeGitHub()
    for n in (30, 31, 32, 33, 34):
        fake.seed_open("ext/repo", n, tag=f"p{n}")
    http = _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        tools = TriggersTools()
        for kwargs in (
            {"number": 30, "events": ["merge"], "trigger_id": "pr-merge"},
            {"number": 31, "events": ["activity"], "trigger_id": "pr-unsub"},
            {"number": 32, "events": ["close"], "auto_disable_on_close": False, "trigger_id": "pr-keep"},
            {"number": 33, "events": ["close"], "trigger_id": "pr-skip"},
            {"number": 34, "events": ["close"], "trigger_id": "pr-exhaust"},
        ):
            assert (await _watch(tools, repo="ext/repo", **kwargs))["status"] == "ok"

    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    fake.set_json("/repos/ext/repo/pulls/30", _pr("ext/repo", 30, merged=True), etag='"p30-m"')
    for n in (31, 32, 33, 34):
        fake.set_json(
            f"/repos/ext/repo/pulls/{n}",
            _pr("ext/repo", n, state="closed", sha="sha1", closed_at="2026-11-25T12:00:00Z"),
            etag=f'"p{n}-c"',
        )
    t0 = time.time() + 1_000
    assert await poller.poll_due_once(now=t0) == 4

    assert (_rule(store, "pr-unsub").enabled, _rule(store, "pr-unsub").disabled_reason) == (False, "pr_closed")
    assert store.list_firings(trigger_id="pr-unsub") == []
    assert store.mark_skipped(store.list_firings(trigger_id="pr-skip")[0].id, "triage_no", now=t0 + 1)
    assert (_rule(store, "pr-skip").enabled, _rule(store, "pr-skip").disabled_reason) == (False, "pr_closed")
    ex_id = store.list_firings(trigger_id="pr-exhaust")[0].id
    assert store.defer_pending_firing(ex_id, "err", now=t0 + 1, max_attempts=2) == "retrying"
    assert _rule(store, "pr-exhaust").enabled is True
    assert store.defer_pending_firing(ex_id, "err", now=t0 + 2, max_attempts=2) == "failed"
    assert (_rule(store, "pr-exhaust").enabled, _rule(store, "pr-exhaust").disabled_reason) == (False, "pr_closed")

    keep_f = store.list_firings(trigger_id="pr-keep")[0]
    assert store.claim_firing(keep_f.id, now=1.0) == "claimed"
    assert store.mark_delivered(keep_f.id, "$k_del", now=2.0)

    room_cli = _room_client(resolved_thread=True)
    reader = SimpleNamespace(latest_thread_event_id=AsyncMock(return_value="$latest"))
    bot = SimpleNamespace(running=True, client=room_cli, agent_name="dev", conversation_reader=reader)
    send_mock = AsyncMock(side_effect=[None, DeliveredMatrixEvent(event_id="$delivered_merge", content_sent={})])
    monkeypatch.setattr("mindroom.reactive_triggers.dispatch.send_matrix_message", send_mock)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=lambda: {"dev": cast("Any", bot)},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    await service._drain_due_firings_once()
    assert (_rule(store, "pr-merge").enabled, _rule(store, "pr-merge").disabled_reason) == (False, "pr_closed")
    merge_f = store.list_firings(trigger_id="pr-merge")[0]
    assert merge_f.status == "claimed"
    with store._write_transaction() as conn:
        conn.execute("UPDATE trigger_firings SET next_retry_at = 0.0 WHERE id = ?", (merge_f.id,))
    await service._drain_due_firings_once()
    delivered = store.list_firings(trigger_id="pr-merge")[0]
    assert (delivered.status, delivered.matrix_event_id, room_cli.tag_state["resolved"]) == (
        "delivered",
        "$delivered_merge",
        {TURN_RESTRICTIONS_KEY: {"denied": [], "no_tools": True}},
    )

    assert _rule(store, "pr-keep").enabled is True
    fake.set_json("/repos/ext/repo/pulls/32", _pr("ext/repo", 32, state="open", sha="sha1"), etag='"p32-o"')
    assert await poller.poll_due_once(now=t0 + 10_000) == 0
    fake.set_json(
        "/repos/ext/repo/pulls/32",
        _pr("ext/repo", 32, state="closed", sha="sha1", closed_at="2026-11-25T13:00:00Z"),
        etag='"p32-c2"',
    )
    assert await poller.poll_due_once(now=t0 + 20_000) == 1
    assert len(store.list_firings(trigger_id="pr-keep")) == 2


@pytest.mark.asyncio
async def test_disable_reenable_reseeds_silently_and_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-enable resets checkpoint to silently reseed back to idle, and dry-run filters actors/categories."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 40, tag="r40")
    http = _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])})
    store, tools = ReactiveTriggerStore(paths), TriggersTools()
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        created = await _watch(
            tools,
            repo="org/owned",
            number=40,
            events=["activity", "merge"],
            ignore_actors=["noisy"],
            trigger_id="pr-40",
        )
        assert created["status"] == "ok"
        assert (await _trig(tools, action="test", trigger_id="pr-40", kind="merge"))["matched"] is True
        assert (await _trig(tools, action="test", trigger_id="pr-40", kind="ci"))["matched"] is False
        assert (await _trig(tools, action="test", trigger_id="pr-40", kind="ci_failure"))["matched"] is False
        ign_dry = await _trig(tools, action="test", trigger_id="pr-40", kind="activity", actor="noisy")
        assert (ign_dry["matched"], "ignored" in ign_dry["note"]) == (False, True)
        upd_ok = await _trig(
            tools,
            action="test",
            trigger_id="pr-40",
            kind="github_pr.update",
            sample_data={"items": [{"type": "comment", "actor": "alice"}]},
        )
        assert (upd_ok["status"], upd_ok["matched"], upd_ok["would_fire"]) == ("ok", True, True)
        upd_ci = await _trig(
            tools,
            action="test",
            trigger_id="pr-40",
            kind="github_pr.update",
            sample_data={"items": [{"type": "ci_failure", "name": "pytest"}]},
        )
        assert upd_ci["matched"] is False
        upd_ign = await _trig(
            tools,
            action="test",
            trigger_id="pr-40",
            kind="github_pr.update",
            sample_data={"items": [{"type": "comment", "actor": "noisy"}]},
        )
        assert (upd_ign["matched"], "ignored" in upd_ign["note"]) == (False, True)

        assert (await _trig(tools, action="set_enabled", enabled=False, trigger_id="pr-40"))["status"] == "ok"
        fake.set_json("/repos/org/owned/issues/40/timeline?per_page=100&page=1", [_cmt(999, "paused")], etag='"r40t-p"')
        assert (await _trig(tools, action="set_enabled", enabled=True, trigger_id="pr-40"))["status"] == "ok"

    assert _cp(store, "pr-40").seeded is False
    assert _cp(store, "pr-40").next_poll_at is not None
    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    assert await poller.poll_due_once(now=time.time() + 1_000) == 0
    assert store.list_firings(trigger_id="pr-40") == []
    assert (_cp(store, "pr-40").seeded, _cp(store, "pr-40").next_poll_at) == (True, None)


@pytest.mark.asyncio
async def test_watch_pr_action_governed_by_triggers_approval_rules(tmp_path: Path) -> None:
    """`triggers_write(action="watch_pr", ...)` is governed natively by `triggers_write` rules and action-scoped grants."""
    cfg, paths = _config(tmp_path)
    req_rules = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="triggers_write", action="require_approval")])
    auto_rules = ToolApprovalConfig(rules=[ApprovalRuleConfig(match="triggers_write", action="auto_approve")])
    req_cfg = bind_runtime_paths(cfg.model_copy(update={"tool_approval": req_rules}), paths)
    auto_cfg = bind_runtime_paths(cfg.model_copy(update={"tool_approval": auto_rules}), paths)

    registry = builtin_tool_registry()
    meta = registry.entries["triggers"]
    assert meta.function_names == ("triggers_read", "triggers_write")
    assert set(meta.approval_aliases) == {"triggers_write"}
    triggers_alias = meta.approval_aliases["triggers_write"]
    assert triggers_alias.judged_as == "script_write"
    assert toolkit_approval_alias(req_cfg, registry, "triggers", "watch_pr") is None

    args: dict[str, object] = {"action": "watch_pr", "repo": "org/owned", "number": 40}
    assert triggers_alias.judge(args) == []
    assert tool_may_require_approval(req_cfg, "triggers_write") is True
    assert (await evaluate_tool_approval(req_cfg, paths, "triggers_write", args, "dev", triggers_alias))[0] is True
    assert tool_may_require_approval(auto_cfg, "triggers_write") is False
    assert (await evaluate_tool_approval(auto_cfg, paths, "triggers_write", args, "dev", triggers_alias))[0] is False

    watch_pr_op = grant_operation(req_cfg, "triggers_write", args, tools=registry, toolkit_name="triggers")
    list_op = grant_operation(req_cfg, "triggers_read", {"action": "list"}, tools=registry, toolkit_name="triggers")
    assert watch_pr_op is not None
    assert list_op is not None
    assert watch_pr_op.mcp_server_id == "triggers"
    assert watch_pr_op.mcp_tool_name == "watch_pr"
    assert watch_pr_op != list_op


@pytest.mark.asyncio
@pytest.mark.parametrize("suite_gated", [False, True], ids=["idle", "suite-gated"])
async def test_service_reconciles_webhook_watches_only_on_start(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suite_gated: bool,
) -> None:
    """Catch up after downtime without disturbing ineligible checkpoints or polling again on hot reload."""
    repo, tid = "org/owned", "startup"
    pr_path = f"/repos/{repo}/pulls/5"
    checks = f"/repos/{repo}/commits/sha1/check-runs?per_page=100&page=1"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source([repo])}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    polls: asyncio.Queue[int] = asyncio.Queue()
    poll = service._poll_github_prs_once

    async def _record_poll() -> int:
        count = await poll()
        polls.put_nowait(count)
        return count

    monkeypatch.setattr(service, "_poll_github_prs_once", _record_poll)
    async with _patch_github(monkeypatch, fake):
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci", "merge"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"]) == ("ok", "webhook")
        rule, seed = _rule(store, tid), _cp(store, tid)
        assert (seed.seeded, seed.next_poll_at) == (True, None)
        assert isinstance(rule.source, GitHubPRSourceSpec)
        future_poll = seed.updated_at + 3_600
        gate_state = {"ci_suite_gate_attempts": 8, "ci_suite_gate_poll_at": future_poll}
        gated = seed.model_copy(update={"next_poll_at": future_poll, "state": seed.state | gate_state})
        untouched = {
            "rate-limit-no-marker": ({}, seed.model_copy(update={"next_poll_at": future_poll})),
            "rate-limit-backoff": ({}, gated.model_copy(update={"next_poll_at": future_poll + 60})),
            "error-backoff": ({}, gated.model_copy(update={"consecutive_errors": 1})),
            "unseeded": ({}, seed.model_copy(update={"seeded": False})),
            "closed": ({}, seed.model_copy(update={"pr_state": "closed"})),
            "disabled": ({"enabled": False}, seed),
            "expired": ({"expires_at": seed.updated_at - 1}, seed),
            "poll-only": ({"source": rule.source.model_copy(update={"webhook_source_id": None})}, seed),
            "corrupt": ({}, seed),
            "corrupt-checkpoint-idle": ({}, seed),
            "corrupt-checkpoint-future": ({}, gated),
        }
        for name, (updates, checkpoint) in untouched.items():
            clone = rule.model_copy(update={"trigger_id": name, "rule_uid": name, **updates})
            store.create_trigger(clone, initial_github_pr_checkpoint=checkpoint)
        other_rows_sql = "SELECT * FROM github_pr_checkpoints WHERE trigger_id != ? ORDER BY trigger_id"
        with closing(sqlite3.connect(store.db_path)) as conn, conn:
            conn.execute("UPDATE reactive_triggers SET spec_json = '{' WHERE trigger_id = 'corrupt'")
            conn.execute(
                "UPDATE github_pr_checkpoints SET checkpoint_json = '{' WHERE trigger_id LIKE 'corrupt-checkpoint-%'",
            )
            untouched_rows = conn.execute(other_rows_sql, (tid,)).fetchall()

        fake.calls.clear()
        fake.set_json(checks, {"check_runs": [_chk(1, "pytest", "failure")]}, etag='"failed"')
        await service.sync(cfg)
        try:
            assert await asyncio.wait_for(polls.get(), timeout=5) == 1
            assert [(path, etag) for path, etag, _ in fake.calls] == [(pr_path, '"ep"'), (checks, '"ek"')]
            assert store.list_firings(trigger_id=tid)[0].event.data["items"][0]["type"] == "ci_failure"
            assert _cp(store, tid).next_poll_at is None

            if suite_gated:
                current = _cp(store, tid)
                store.upsert_github_pr_checkpoint(
                    tid,
                    current.model_copy(update={"next_poll_at": future_poll, "state": current.state | gate_state}),
                )
            fake.calls.clear()
            fake.set_json(pr_path, _pr(repo, 5, merged=True), etag='"merged"')
            await service.sync(cfg)
            assert await asyncio.wait_for(polls.get(), timeout=5) == 0
            assert fake.calls == []
            assert _cp(store, tid).next_poll_at == (future_poll if suite_gated else None)

            await service.stop()
            await service.sync(cfg)
            assert await asyncio.wait_for(polls.get(), timeout=5) == 1
            assert store.list_firings(trigger_id=tid)[0].event.kind == "github_pr.merged"
            assert _cp(store, tid).next_poll_at is None
            with closing(sqlite3.connect(store.db_path)) as conn:
                assert conn.execute(other_rows_sql, (tid,)).fetchall() == untouched_rows
        finally:
            await service.stop()


@pytest.mark.asyncio
async def test_startup_reconcile_failure_recovers_on_next_webhook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed startup catch-up counts toward a streak that a healthy webhook ETag poll closes."""
    repo, tid = "org/owned", "startup-health"
    pr_path = f"/repos/{repo}/pulls/5"
    fake = _FakeGitHub()
    fake.seed_open(repo, 5)
    source = _gh_source([repo])
    cfg, paths = _config(tmp_path, event_sources={"gh": source}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    bot = SimpleNamespace(
        running=True,
        client=_room_client(),
        agent_name="dev",
        conversation_reader=make_conversation_reader_mock(),
    )
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=lambda: {"dev": cast("Any", bot)},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    messages: asyncio.Queue[str] = asyncio.Queue()
    polled = asyncio.Event()
    poll = service._poll_github_prs_once

    async def record_poll() -> int:
        count = await poll()
        polled.set()
        return count

    async def send_notice(
        _client: object,
        _room_id: str,
        content: dict[str, Any],
        **_kwargs: object,
    ) -> DeliveredMatrixEvent:
        assert content["msgtype"] == "m.notice"
        messages.put_nowait(content["body"])
        return DeliveredMatrixEvent(event_id="$health", content_sent=content)

    monkeypatch.setattr("mindroom.reactive_triggers.dispatch.send_matrix_message", send_notice)
    monkeypatch.setattr(service, "_poll_github_prs_once", record_poll)
    async with _patch_github(monkeypatch, fake):
        with tool_runtime_context(_tool_ctx(cfg, paths)):
            watch = await _watch(TriggersTools(), repo=repo, number=5, events=["ci"], trigger_id=tid)
        assert (watch["status"], watch["delivery_mode"], _cp(store, tid).next_poll_at) == ("ok", "webhook", None)

        fake.calls.clear()
        fake.set_json(pr_path, {}, status=503)
        await service.sync(cfg)
        try:
            await asyncio.wait_for(polled.wait(), timeout=8)
            assert fake.calls[0][:2] == (pr_path, '"ep"')
            cp = _cp(store, tid)
            assert (cp.consecutive_errors, cp.active_error_streak_id) == (1, None)
            assert messages.empty()

            assert _deliver_gh(source, cfg, paths, store, "pull_request", repo, "retry", time.time()) == (
                [tid],
                0,
                True,
            )
            service.notify_work()
            failed = await asyncio.wait_for(messages.get(), timeout=8)
            assert failed.startswith(f"⚠️ Trigger `{tid}` failed (`github_api_error`):")
            assert _cp(store, tid).active_error_streak_id is not None
            assert _cp(store, tid).next_poll_at is not None

            fake.seed_open(repo, 5)
            assert _deliver_gh(source, cfg, paths, store, "pull_request", repo, "repair", time.time()) == (
                [tid],
                0,
                True,
            )
            service.notify_work()
            assert await asyncio.wait_for(messages.get(), timeout=8) == f"✅ Trigger `{tid}` recovered."
            cp = _cp(store, tid)
            assert (cp.active_error_streak_id, cp.next_poll_at, cp.consecutive_errors) == (None, None, 0)
            assert store.list_firings(trigger_id=tid) == []
        finally:
            await service.stop()


@pytest.mark.asyncio
async def test_service_notify_work_repoll_and_stop_cancels_inflight_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """notify_work queues a repoll only when poll_github_prs=True, and stop() cancels in-flight PR polls."""
    cfg, paths = _config(tmp_path)
    service = ReactiveTriggerService(
        runtime_paths=paths,
        config_provider=lambda: cfg,
        bots=dict,
        memberships=AgentReplyMembershipIndex(),
        store=ReactiveTriggerStore(paths),
    )
    started1, release1, done2, calls = asyncio.Event(), asyncio.Event(), asyncio.Event(), 0

    async def _controlled_poll() -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            started1.set()
            await release1.wait()
        else:
            done2.set()
        return 0

    monkeypatch.setattr(service, "_poll_github_prs_once", _controlled_poll)
    monkeypatch.setattr(service, "_poll_room_messages_once", AsyncMock(return_value=0))
    await service.sync(cfg)
    try:
        await asyncio.wait_for(started1.wait(), timeout=5.0)
        service.notify_work(poll_github_prs=False)
        await asyncio.sleep(0.05)
        assert service._pr_poll_requested is False
        service.notify_work(poll_github_prs=True)
        await asyncio.sleep(0.05)
        assert service._pr_poll_requested is True
        release1.set()
        await asyncio.wait_for(done2.wait(), timeout=5.0)
        assert calls == 2

        started2, cancelled = asyncio.Event(), False

        async def _slow_poll() -> int:
            nonlocal cancelled
            started2.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled = True
                raise
            return 0

        monkeypatch.setattr(service, "_poll_github_prs_once", _slow_poll)
        service.notify_work(poll_github_prs=True)
        await asyncio.wait_for(started2.wait(), timeout=5.0)
    finally:
        await service.stop()
    assert cancelled is True
    assert service._github_pr_poll_task is None


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_events", [["pull_request", "check_suite"], ["pull_request"]], ids=["webhook", "poll"])
async def test_github_event_source_turn_can_watch_ci_in_its_own_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed_events: list[str],
) -> None:
    """An authorized source can start a repeatable CI watch for the same agent and thread with either delivery mode."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 1)
    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["ORG/Owned"], allowed_events=allowed_events)})
    context = _scoped_turn(cfg, paths)
    async with _patch_github(monkeypatch, fake):
        call = await _policy_write(
            context,
            "watch_pr",
            repo="https://github.com/org/owned/",
            number=1,
            events=["ci"],
            trigger_id="ci-watch",
            target_room_id="lobby",
            target_agent="dev",
            target_thread_id=_THREAD,
            once=False,
        )
        delete = await _policy_write(context, "delete", trigger_id="ci-watch")

    assert call.status == "ok", call.failure_text
    result = json.loads(str(call.value))
    assert result["status"] == "ok", result
    assert result["delivery_mode"] == ("webhook" if "check_suite" in allowed_events else "poll")
    assert delete.status == "denied"
    watch = _rule(ReactiveTriggerStore(paths), "ci-watch")
    assert (watch.target.room_id, watch.target.thread_id, watch.target.agent) == (_ROOM, _THREAD, "dev")
    assert isinstance(watch.source, GitHubPRSourceSpec)
    assert watch.source.repo == "org/owned"
    assert not watch.target.new_thread
    assert not watch.once


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", [None, _THREAD], ids=["timeline", "fixed-thread"])
async def test_silent_github_wake_only_grants_watch_pr_in_fixed_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    thread_id: str | None,
) -> None:
    """A hidden timeline wake cannot grant an exception rooted at its invisible event ID."""
    fake = _FakeGitHub()
    fake.seed_open("acme/demo", 42)
    config, paths = _config(tmp_path, event_sources={"gh": _gh_source(["acme/demo"])})
    context = _scoped_turn(config, paths)
    scope = context.turn_restrictions.github_pr_scope
    assert scope is not None
    restrictions = replace(context.turn_restrictions, github_pr_scope=replace(scope, thread_id=None))
    dev = entity_ids(config, paths)["dev"]
    validator = IngressValidator(
        IngressValidatorDeps(
            runtime=BotRuntimeState(orchestrator=ready_runtime(config, paths)),
            runtime_paths=paths,
            agent_name="dev",
            matrix_id=dev,
            turn_store=MagicMock(),
            turn_policy=MagicMock(),
            settle_ignored_sources=AsyncMock(),
        ),
    )
    content: dict[str, object] = {
        "body": "Check CI",
        ORIGINAL_SENDER_KEY: _OWNER,
        SOURCE_KIND_KEY: REACTIVE_TRIGGER_SOURCE_KIND,
        SILENT_SCHEDULE_CLEARTEXT_KEY: True,
        TURN_RESTRICTIONS_KEY: restrictions.to_dict(),
    }
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.reference", "event_id": thread_id}
    wake = _scheduled_trigger_as_message(
        nio.UnknownEvent.from_dict(
            {
                "type": SILENT_SCHEDULE_EVENT_TYPE,
                "sender": dev.full_id,
                "event_id": "$wake",
                "origin_server_ts": 1_000,
                "content": content,
            },
        ),
    )
    facts = validator.classify(wake, room_id=_ROOM)
    assert facts.origin.silent
    assert facts.restrictions.github_pr_scope == replace(scope, thread_id=thread_id)
    context = replace(
        context,
        target=MessageTarget.resolve(_ROOM, thread_id, None),
        turn_restrictions=facts.restrictions,
    )
    async with _patch_github(monkeypatch, fake):
        call = await _policy_write(context, "watch_pr", repo="acme/demo", number=42, events=["ci"], silent=True)

    if thread_id is None:
        assert call.status == "denied"
        assert json.loads(call.failure_text)["message"] == "Ask me in a new message to change your triggers."
    else:
        assert call.status == "ok", call.failure_text
        result = json.loads(str(call.value))
        assert result["status"] == "ok", result
        assert result["trigger"]["target"]["thread_id"] == thread_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["derived", "unbound", "delegated", "workflow", "thread", "requester", "kind", "widen"],
)
async def test_watch_pr_checks_bound_scope_before_arguments(tmp_path: Path, change: str) -> None:
    """Only the original requester, thread and source grant can use a dispatched GitHub exception."""
    config, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])})
    context = _scoped_turn(config, paths)
    restrictions = context.turn_restrictions
    scope = restrictions.github_pr_scope
    assert scope is not None
    args: dict[str, object] = {}
    if change == "derived":
        context = replace(context, turn_restrictions=restrictions.derived())
    elif change == "unbound":
        context = replace(
            context,
            turn_restrictions=replace(restrictions, github_pr_scope=replace(scope, thread_id=None)),
        )
    elif change in ("delegated", "workflow"):
        context = replace(context, parent_turn_id="parent", _delegated_child=change == "delegated")
    elif change == "thread":
        context = replace(
            context,
            target=MessageTarget.resolve(room_id=_ROOM, thread_id="$other", reply_to_event_id=None),
        )
    elif change == "requester":
        context = replace(context, requester_id=_OTHER)
    else:
        source = (
            HmacEventSourceConfig(secret_env=_GH_ENV_NAME, subscribers=[_OWNER])
            if change == "kind"
            else _gh_source(["org/owned", "org/new"])
        )
        live, _ = _config(tmp_path, event_sources={"gh": source})
        context = replace(context, config_provider=lambda: live)
        if change == "widen":
            args = {"repo": "org/new", "number": 1}
    result = await _policy_write(context, "watch_pr", **args)
    assert result.status == "denied"
    assert json.loads(result.failure_text)["message"] == "Ask me in a new message to change your triggers."
    context.client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revoked", "deleted", "widened", "shadowed"])
async def test_watch_pr_rechecks_live_grant_before_persisting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A valid scope at middleware admission cannot commit after its source grant changes during seeding."""
    config, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])})
    without_gh, _ = _config(tmp_path)
    live = config
    registry = EventSourceRegistry(lambda: live, AsyncMock())
    context = _scoped_turn(config, paths)
    orchestrator = SimpleNamespace(
        config=config,
        agent_bots={"dev": SimpleNamespace(running=True, client=context.client, agent_name="dev")},
        reactive_triggers=SimpleNamespace(event_sources=registry, notify_work=MagicMock()),
    )
    context = replace(context, orchestrator=orchestrator, config_provider=lambda: live)
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 1)

    async def change_grant(*_args: object) -> tuple[str | None, ghc.GitHubAuthMode]:
        nonlocal live
        if change in ("deleted", "shadowed"):
            live = without_gh
            if change == "shadowed":
                registry.register(FakeEventSource("gh"), owner_plugin="gh")
                live = config  # A later config publication can collide with the registration.
        else:
            source = (
                _gh_source(["org/owned"], subscribers=[_OTHER])
                if change == "revoked"
                else _gh_source(["org/owned", "org/new"])
            )
            live, _ = _config(tmp_path, event_sources={"gh": source})
        return ("tok-owner", "token")

    async with _patch_github(monkeypatch, fake, token_fn=change_grant):
        result = await _policy_write(context, "watch_pr", repo="org/owned", number=1)

    assert fake.calls  # Admission and GitHub seeding succeeded before the commit-time refusal.
    assert json.loads(result.failure_text) == {
        "tool": "triggers",
        "status": "error",
        "message": "Ask me in a new message to change your triggers.",
    }
    assert ReactiveTriggerStore(paths).list_triggers() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"repo": "https://github.com/org/unowned"}, "repository"),
        ({"repo": "https://github.com.example.test/org/owned"}, "repository"),
        ({"auto_disable_on_close": False}, "auto_disable_on_close"),
        ({"expires_in_hours": 721}, "720"),
        ({"new_thread": True}, "current thread"),
        ({"target_thread_id": "room"}, "current thread"),
        ({"target_agent": "other"}, "current agent"),
        ({"target_room_id": "!other:example.org"}, "current room"),
        ({"target_room_id": "not-a-room"}, "current room"),
        ({"target_thread_id": "$elsewhere"}, "current thread"),
    ],
)
async def test_github_watch_turn_refuses_out_of_scope_watch_before_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    reason: str,
) -> None:
    """Scope checks run before Matrix membership, thread resolution, or GitHub calls."""
    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])})
    lookup_client = thread_reply_client("$elsewhere", "$another-root")
    context = replace(_scoped_turn(cfg, paths), relations=make_relation_lookup(client=lookup_client))
    fake = _FakeGitHub()
    async with _patch_github(monkeypatch, fake):
        result = await _policy_write(context, "watch_pr", **({"repo": "org/owned", "number": 1} | overrides))

    assert result.status == "denied"
    assert reason in json.loads(result.failure_text)["message"]
    assert fake.calls == []
    assert ReactiveTriggerStore(paths).list_triggers() == []
    lookup_client.room_get_event.assert_not_awaited()
    context.client.room_get_state.assert_not_awaited()
    context.client.joined_members.assert_not_awaited()


@pytest.mark.asyncio
async def test_webhook_allowed_events_coverage_and_owner_quota_on_pr_closed_revive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Webhook binding requires allowed_events coverage, and reviving pr_closed enforces max_reactive_triggers_per_owner."""
    fake = _FakeGitHub()
    for n in (1, 2, 3):
        fake.seed_open("org/owned", n, tag=f"ev{n}")
    _patch_github(monkeypatch, fake)

    narrow_src = _gh_source(["org/owned"], allowed_events=["pull_request"])
    cfg, paths = _config(
        tmp_path,
        event_sources={
            "z_ci": _gh_source(["org/owned"], allowed_events=["check_run"]),
            "aaa_private": _gh_source(["org/owned"], subscribers=[_OTHER]),
            "gh": narrow_src,
        },
        max_triggers=1,
        max_watches=5,
    )
    tool, store = TriggersTools(), ReactiveTriggerStore(paths)
    act_hint = (
        "GitHub webhook source 'gh' covers org/owned, but allowed_events is missing: "
        "issue_comment, pull_request_review, pull_request_review_comment."
    )
    ci_hint = "GitHub webhook source 'gh' covers org/owned, but allowed_events is missing: check_run or check_suite."
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        m_only = await _watch(tool, repo="org/owned", number=1, events=["merge", "close"], trigger_id="pr-narrow-wh")
        assert (m_only["status"], m_only["delivery_mode"], m_only["webhook_source_id"]) == ("ok", "webhook", "gh")
        assert "webhook_fallback_hint" not in m_only
        assert (await _trig(tool, action="delete", trigger_id="pr-narrow-wh"))["status"] == "ok"

        act_poll = await _watch(tool, repo="org/owned", number=2, events=["activity"], trigger_id="pr-act-poll")
        assert (act_poll["status"], act_poll["delivery_mode"], act_poll["webhook_source_id"]) == ("ok", "poll", None)
        assert act_poll["webhook_fallback_hint"] == act_hint
        assert {"ci", "note"}.isdisjoint(act_poll)
        assert (await _trig(tool, action="delete", trigger_id="pr-act-poll"))["status"] == "ok"

        ci_poll = await _watch(tool, repo="org/owned", number=3, events=["ci"], trigger_id="pr-ci-poll")
        assert (ci_poll["status"], ci_poll["delivery_mode"], ci_poll["webhook_source_id"]) == ("ok", "poll", None)
        assert ci_poll["webhook_fallback_hint"] == ci_hint

        cp = _cp(store, "pr-ci-poll").model_copy(update={"pr_state": "closed", "updated_at": time.time()})
        store.update_github_pr_checkpoint_and_enqueue("pr-ci-poll", cp, disable_reason="pr_closed")
        assert (await _trig(tool, action="watch_room", trigger_id="room-1", prompt="Watch"))["status"] == "ok"
        rev1 = await _trig(tool, action="set_enabled", trigger_id="pr-ci-poll", enabled=True)
        assert (rev1["status"], "reactive trigger limit" in rev1["message"]) == ("error", True)
        rev2 = await _trig(tool, action="update", trigger_id="pr-ci-poll", enabled=True)
        assert (rev2["status"], "reactive trigger limit" in rev2["message"]) == ("error", True)

    np_cfg, np_paths = _config(tmp_path / "np", event_sources={"gh": narrow_src}, github_pr_polling_enabled=False)
    with tool_runtime_context(_tool_ctx(np_cfg, np_paths)):
        for event, hint in (("activity", act_hint), ("ci", ci_hint)):
            refused = await _watch(tool, repo="org/owned", number=1, events=[event])
            assert refused["status"] == "error"
            assert hint in refused["message"]
        assert (await _watch(tool, repo="org/owned", number=1, events=["merge"]))["delivery_mode"] == "webhook"

    private_src = _gh_source(["org/owned"], allowed_events=["pull_request"], subscribers=[_OTHER])
    private_cfg, private_paths = _config(tmp_path / "private", event_sources={"private": private_src})
    with tool_runtime_context(_tool_ctx(private_cfg, private_paths)):
        private_poll = await _watch(tool, repo="org/owned", number=1, events=["ci"])
        assert (private_poll["status"], private_poll["delivery_mode"]) == ("ok", "poll")
        assert "webhook_fallback_hint" not in private_poll

    full_src = _gh_source(["org/owned"])
    f_cfg, f_paths = _config(tmp_path / "full", event_sources={"gh": full_src}, github_pr_polling_enabled=False)
    f_store = ReactiveTriggerStore(f_paths)
    with tool_runtime_context(_tool_ctx(f_cfg, f_paths)):
        all_wh = await _watch(tool, repo="org/owned", number=1, trigger_id="pr-all")
        assert (all_wh["status"], all_wh["delivery_mode"], all_wh["webhook_source_id"]) == ("ok", "webhook", "gh")
    assert _deliver_gh(full_src, f_cfg, f_paths, f_store, "issue_comment", "org/owned", "d-ic1", 2050.0) == (
        ["pr-all"],
        0,
        True,
    )


@pytest.mark.asyncio
async def test_poll_only_rows_do_not_starve_webhook_watches_when_polling_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When github_pr_polling_enabled=False, >50 due poll-only watches do not starve a nudged webhook watch."""
    fake = _FakeGitHub()
    fake.seed_open("org/owned", 7, tag="wh7")
    fake.set_json("/repos/org/owned/issues/7/timeline?per_page=100&page=1", [_cmt(70, "ping!")], etag='"wh7t-2"')
    http = _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path, event_sources={"gh": _gh_source(["org/owned"])}, github_pr_polling_enabled=False)
    store = ReactiveTriggerStore(paths)
    for idx in range(55):
        rec = ReactiveTriggerRecord(
            trigger_id=f"poll-{idx:02d}",
            owner_user_id=_OWNER,
            source=GitHubPRSourceSpec(repo="ext/repo", number=idx + 1, events=["activity"]),
            target=TriggerTargetSpec(agent="dev", room_id=_ROOM, prompt="Watch"),
            created_at=100.0,
            updated_at=100.0,
        )
        cp = GitHubPRCheckpoint(head_sha="sha1", seeded=True, next_poll_at=100.0 + idx, updated_at=100.0)
        store.create_trigger(rec, initial_github_pr_checkpoint=cp)

    wh_rec = ReactiveTriggerRecord(
        trigger_id="wh-target",
        owner_user_id=_OWNER,
        source=GitHubPRSourceSpec(repo="org/owned", number=7, events=["activity"], webhook_source_id="gh"),
        target=TriggerTargetSpec(agent="dev", room_id=_ROOM, prompt="Watch"),
        created_at=100.0,
        updated_at=100.0,
    )
    wh_cp = GitHubPRCheckpoint(head_sha="sha1", seeded=True, next_poll_at=999.0, updated_at=100.0)
    store.create_trigger(wh_rec, initial_github_pr_checkpoint=wh_cp)

    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    assert await poller.poll_due_once(now=1000.0) == 1
    assert [f.event.summary for f in store.list_firings(trigger_id="wh-target")] == ["Comment by alice: ping!"]
    assert all("/ext/repo/" not in p for p, _, _ in fake.calls)


@pytest.mark.asyncio
async def test_review_comment_updated_cursor_draft_id_pagination_cap_and_full_timeline_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review comments handle out-of-order draft IDs and 3-page caps via updated_at, and 100-item timeline seeds advance."""
    fake = _FakeGitHub()
    tl = "/repos/ext/repo/issues/60/timeline?per_page=100&page="
    rc_base = "/repos/ext/repo/pulls/60/comments?sort=updated"
    fake.set_json("/repos/ext/repo/pulls/60", _pr("ext/repo", 60), etag='"pr60"')
    fake.set_json(f"{tl}1", [_cmt(i, f"seed-{i}") for i in range(1, 101)], etag='"tl1-full"')
    fake.set_json(
        f"{rc_base}&direction=desc&per_page=100",
        [_rc(500, None, "a.py", "baseline", "bob", "2026-11-25T10:00:00Z")],
        etag='"rc-seed"',
    )
    http = _patch_github(monkeypatch, fake)

    cfg, paths = _config(tmp_path)
    store = ReactiveTriggerStore(paths)
    with tool_runtime_context(_tool_ctx(cfg, paths)):
        assert (await _watch(TriggersTools(), repo="ext/repo", number=60, events=["activity"], trigger_id="pr-60"))[
            "status"
        ] == "ok"

    cp0 = _cp(store, "pr-60")
    assert (cp0.state["timeline_page"], cp0.state["timeline_etag"]) == (2, None)
    assert (cp0.state["review_comments_since"], cp0.state["review_comments_etag"]) == ("2026-11-25T10:00:00Z", None)

    fake.set_json(f"{tl}2", [_cmt(101, "on page 2", "carol")], etag='"tl2"')
    s0 = f"{rc_base}&direction=asc&per_page=100&since=2026-11-25T10:00:00Z"
    fake.set_json(
        s0,
        [
            _rc(500, None, "a.py", "baseline", "bob", "2026-11-25T10:00:00Z"),
            _rc(400, None, "draft.py", "published draft", "alice", "2026-11-25T10:01:00Z"),
        ],
        etag='"rc-p1"',
        next_path=f"{s0}&page=2",
    )
    fake.set_json(
        f"{s0}&page=2",
        [_rc(502, None, "b.py", "p2", "alice", "2026-11-25T10:02:00Z")],
        next_path=f"{s0}&page=3",
    )
    fake.set_json(
        f"{s0}&page=3",
        [_rc(503, None, "c.py", "p3", "alice", "2026-11-25T10:03:00Z")],
        next_path=f"{s0}&page=4",
    )
    fake.set_json(f"{s0}&page=4", [_rc(504, None, "d.py", "p4", "alice", "2026-11-25T10:04:00Z")])

    poller = GitHubPRPoller(store=store, config_provider=lambda: cfg, runtime_paths=paths, client=http)
    t0 = time.time() + 1_000
    assert await poller.poll_due_once(now=t0) == 1
    items1 = store.list_firings(trigger_id="pr-60")[0].event.data["items"]
    assert [it["id"] for it in items1] == [101, 400, 502, 503]
    cp1 = _cp(store, "pr-60")
    assert (cp1.state["review_comments_since"], cp1.state["review_comments_etag"]) == ("2026-11-25T10:03:00Z", None)

    s3 = f"{rc_base}&direction=asc&per_page=100&since=2026-11-25T10:03:00Z"
    fake.set_json(
        s3,
        [
            _rc(503, None, "c.py", "p3", "alice", "2026-11-25T10:03:00Z"),
            _rc(504, None, "d.py", "p4", "alice", "2026-11-25T10:04:00Z"),
        ],
        etag='"rc-s3"',
    )
    assert await poller.poll_due_once(now=t0 + 10_000) == 1
    items2 = store.list_firings(trigger_id="pr-60")[0].event.data["items"]
    assert [it["id"] for it in items2] == [504]
    cp2 = _cp(store, "pr-60")
    assert (cp2.state["review_comments_since"], cp2.state["review_comments_etag"]) == ("2026-11-25T10:04:00Z", None)

    s4 = f"{rc_base}&direction=asc&per_page=100&since=2026-11-25T10:04:00Z"
    fake.set_json(s4, [_rc(504, None, "d.py", "p4", "alice", "2026-11-25T10:04:00Z")], etag='"rc-s4"')
    assert await poller.poll_due_once(now=t0 + 20_000) == 0
    assert _cp(store, "pr-60").state["review_comments_etag"] == '"rc-s4"'
    fake.calls.clear()
    assert await poller.poll_due_once(now=t0 + 30_000) == 0
    assert any(p == s4 and inm == '"rc-s4"' for p, inm, _ in fake.calls)


@pytest.mark.asyncio
async def test_shared_room_pr_watch_omits_webhook_fallback_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named webhook fallback hint must not act as a source catalog in a shared room."""
    config, paths = _config(
        tmp_path,
        event_sources={"example-feed": _gh_source(["org/repo"], allowed_events=["pull_request"])},
        github_pr_polling_enabled=False,
    )
    config.agents["dev"].worker_scope = "shared"
    fake = _FakeGitHub()
    fake.seed_open("org/repo", 1)
    _patch_github(monkeypatch, fake)
    tool = TriggersTools()
    with tool_runtime_context(_tool_ctx(config, paths)):
        refused = await _watch(tool, repo="org/repo", number=1, events=["ci"])
        assert refused["message"] == "GitHub PR polling is disabled and no webhook source covers org/repo."
        assert fake.calls == []
        bound = await _watch(tool, repo="org/repo", number=1, events=["merge"])
        assert (bound["status"], bound["delivery_mode"], bound["webhook_source_id"]) == (
            "ok",
            "webhook",
            "example-feed",
        )
    config.triggers.github_pr_polling_enabled = True
    with tool_runtime_context(_tool_ctx(config, paths)):
        polled = await _watch(tool, repo="org/repo", number=1, events=["ci"])
        assert (polled["status"], polled["delivery_mode"]) == ("ok", "poll")
        assert "webhook_fallback_hint" not in polled

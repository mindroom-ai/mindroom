"""Tests for the built-in approved egress toolkit."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.models import ToolConfigEntry
from mindroom.constants import resolve_runtime_paths
from mindroom.egress.policy import EgressGrantSubject
from mindroom.message_target import MessageTarget
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.sandbox_proxy import worker_route
from mindroom.tool_system.settings import ToolConfigOverrideError
from mindroom.tool_system.worker_routing import subagent_worker_key, thread_worker_key
from mindroom.tools import approved_egress as approved_egress_module
from mindroom.workers.placements import DedicatedWorkerPlacement, dedicated_worker_placement
from tests.agent_tool_helpers import blocking_entrypoint, toolkit_offers
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.test_named_workers import _FakeBackend

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import WorkerScope


def _runtime_paths(tmp_path: Path, env: dict[str, str] | None = None) -> RuntimePaths:
    """Return a runtime whose process environment holds only ``env``, with no `.env` beside its config."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env=env or {},
    )


def _approved_egress_tool(
    tmp_path: Path,
    *,
    allow_full_access: bool = False,
    env: dict[str, str] | None = None,
) -> Toolkit:
    return approved_egress_module.approved_egress_tools()(
        runtime_paths=_runtime_paths(tmp_path, env),
        allow_full_access=allow_full_access,
    )


def test_full_access_requires_opt_in(tmp_path: Path) -> None:
    """A full-access request must fail before reaching the policy API by default."""
    with pytest.raises(ValueError, match="allow_full_access"):
        asyncio.run(_approved_egress_tool(tmp_path).request_network_access(["*"], 5, "Install dependencies"))


@pytest.mark.parametrize("value", ["False", "yes", "1", 0, 1])
def test_full_access_rejects_non_boolean_credentials(tmp_path: Path, value: object) -> None:
    """Stored credential values must not enable broad access through Python truthiness."""
    with pytest.raises(ToolConfigOverrideError, match=r"'approved_egress\.allow_full_access' must be a boolean"):
        get_tool_by_name(
            "approved_egress",
            resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage"),
            credential_overrides={"allow_full_access": value},
            runs_in_worker=False,
            worker_target=None,
            tools=builtin_tool_registry(),
        )


@pytest.mark.parametrize(("value", "expected"), [("false", False), ("true", True)])
def test_full_access_reads_dashboard_boolean_spellings(tmp_path: Path, value: str, expected: bool) -> None:
    """A seeded string reaches the toolkit as the boolean the dashboard shows, so "false" never enables it."""
    tool = get_tool_by_name(
        "approved_egress",
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage"),
        credential_overrides={"allow_full_access": value},
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )

    assert tool._allow_full_access is expected


def test_full_access_posts_one_scoped_timed_grant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Opted-in full access uses the existing scoped grant API and deployment TTL cap."""
    payloads: list[dict[str, object]] = []

    def post_grant(_runtime_paths: object, payload: dict[str, object]) -> dict[str, object]:
        payloads.append(payload)
        return {"expires_at": 123}

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)
    monkeypatch.setattr(
        approved_egress_module,
        "get_tool_runtime_context",
        partial(_worker_context, tmp_path, "shared"),
    )
    tool = _approved_egress_tool(
        tmp_path,
        allow_full_access=True,
        env={"MINDROOM_APPROVED_EGRESS_MAX_TTL_SECONDS": "120"},
    )

    result = asyncio.run(tool.request_network_access(["*"], 5, "Install dependencies"))

    assert payloads == [
        {
            "hostname": "*",
            "subject_type": "agent",
            "subject": "assistant",
            "agent_name": "assistant",
            "requester_id": "@user:server",
            "room_id": "!room:server",
            "thread_id": "$thread",
            "ttl_seconds": 120,
            "approved_by": "@user:server",
            "reason": "Install dependencies",
        },
    ]
    assert "all public hostnames for 2 minutes" in result
    assert "Expires at Unix time 123" in result
    assert "Deployment policy capped" in result


@pytest.mark.parametrize("hostnames", [["*", "docs.example.com"], ["*.example.com"], ["*", "*"]])
def test_full_access_rejects_ambiguous_or_partial_wildcards(
    hostnames: list[str],
    tmp_path: Path,
) -> None:
    """Full access must be an explicit standalone request, never a mixed batch or pattern."""
    tool = _approved_egress_tool(tmp_path, allow_full_access=True)
    with pytest.raises(ValueError, match="wildcards are not supported"):
        asyncio.run(tool.request_network_access(hostnames, 5, "Install dependencies"))


@pytest.mark.parametrize("ttl_minutes", [0, -1])
def test_full_access_rejects_nonpositive_ttl(
    ttl_minutes: int,
    tmp_path: Path,
) -> None:
    """Full access must always carry a positive finite lifetime."""
    tool = _approved_egress_tool(tmp_path, allow_full_access=True)
    with pytest.raises(ValueError, match="ttl_minutes must be positive"):
        asyncio.run(tool.request_network_access(["*"], ttl_minutes, "Install dependencies"))


def test_full_access_option_is_configurable(tmp_path: Path) -> None:
    """Authored per-tool options must accept the opt-in and expose it to the model."""
    config = Config.model_validate({"defaults": {"tools": [{"approved_egress": {"allow_full_access": True}}]}})
    entry = config.defaults.tools[0]
    assert isinstance(entry, ToolConfigEntry)
    tool = get_tool_by_name(
        entry.name,
        resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage"),
        tool_config_overrides=entry.overrides,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    assert 'hostnames=["*"]' in toolkit_offers(tool, "request_network_access").description
    assert (
        'hostnames=["*"]' not in toolkit_offers(_approved_egress_tool(tmp_path), "request_network_access").description
    )


@pytest.mark.parametrize(
    ("hostnames", "match"),
    [
        (["metadata.google.internal"], "points at an internal name"),
        (["\u0430\u0440\u0440\u04cf\u0435.com"], "must be written in ASCII; request 'xn--"),
        (["g\u0456thub.com"], "must be written in ASCII; request 'xn--"),
        (["docs.example.com", "metadata.google.internal"], "points at an internal name"),
        ([], "hostnames must not be empty"),
        ([f"host{index}.example.com" for index in range(21)], "at most 20 hostnames"),
    ],
    ids=["internal", "unicode-lookalike", "unicode-mixed", "one-bad-in-batch", "empty", "oversized"],
)
def test_request_network_access_rejects_before_any_grant(
    monkeypatch: pytest.MonkeyPatch,
    hostnames: list[str],
    match: str,
    tmp_path: Path,
) -> None:
    """Internal names, Unicode look-alikes, empty batches, and batches too big for one approval card create no grant.

    One bad hostname fails the whole batch, and a Unicode name is never granted as an xn-- name the card never showed.
    """

    def post_grant(_runtime_paths: object, _payload: dict[str, object]) -> dict[str, object]:
        msg = "a rejected batch should not create any grant"
        raise AssertionError(msg)

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)

    with pytest.raises(ValueError, match=match):
        asyncio.run(_approved_egress_tool(tmp_path).request_network_access(hostnames, 5, "Need access"))


def test_request_network_access_rejects_bare_string_hostnames(tmp_path: Path) -> None:
    """A bare string must not be iterated as characters."""
    request_network_access = blocking_entrypoint(_approved_egress_tool(tmp_path), "request_network_access")

    with pytest.raises(ValidationError, match="hostnames"):
        request_network_access(hostnames="docs.example.com", ttl_minutes=5, reason="Need docs")


def test_effective_ttl_rejects_non_integer_max_ttl_env(tmp_path: Path) -> None:
    """A malformed max-TTL override must fail loudly instead of restoring the default cap."""
    runtime_paths = _runtime_paths(tmp_path, {"MINDROOM_APPROVED_EGRESS_MAX_TTL_SECONDS": "60s"})

    with pytest.raises(RuntimeError, match="MINDROOM_APPROVED_EGRESS_MAX_TTL_SECONDS must be an integer"):
        approved_egress_module._effective_ttl_seconds(runtime_paths, 300)


def test_request_network_access_skips_grant_when_static_allowed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Static allowlist matches should not call the policy API."""
    allowlist_path = tmp_path / "allowed-domains.txt"
    allowlist_path.write_text(".example.com\n", encoding="utf-8")
    env = {"MINDROOM_APPROVED_EGRESS_ALLOWLIST_PATH": str(allowlist_path)}

    def post_grant(_runtime_paths: object, _payload: dict[str, object]) -> dict[str, object]:
        msg = "static allowlist match should not create a grant"
        raise AssertionError(msg)

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)

    result = asyncio.run(
        _approved_egress_tool(tmp_path, env=env).request_network_access(
            ["docs.example.com", "api.example.com"],
            5,
            "Need documentation",
        ),
    )

    assert "Already allowed by the static egress allowlist: docs.example.com, api.example.com" in result
    assert "No temporary grant was created" in result


@pytest.mark.parametrize("full_access", [False, True])
def test_request_network_access_posts_worker_key_grant(
    monkeypatch: pytest.MonkeyPatch,
    full_access: bool,
    tmp_path: Path,
) -> None:
    """User-agent workers should receive worker-key scoped grants."""
    captured: dict[str, object] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["content-length"]))
            captured["path"] = self.path
            captured["authorization"] = self.headers["authorization"]
            captured["payload"] = json.loads(body.decode("utf-8"))
            response = json.dumps({"ok": True, "grant": {"expires_at": 123}}).encode()
            self.send_response(201)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    env = {
        "MINDROOM_APPROVED_EGRESS_API_URL": f"http://127.0.0.1:{server.server_port}",
        "MINDROOM_APPROVED_EGRESS_TOKEN": "token",
    }

    context = _worker_context(tmp_path, "user_agent")
    monkeypatch.setattr(approved_egress_module, "get_tool_runtime_context", lambda: context)

    try:
        result = asyncio.run(
            _approved_egress_tool(tmp_path, allow_full_access=full_access, env=env).request_network_access(
                ["*"] if full_access else ["docs.example.com"],
                5,
                "Need docs",
            ),
        )
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    destination = "all public hostnames" if full_access else "docs.example.com"
    assert result.startswith(f"Approved temporary network access to {destination}")
    assert captured["path"] == "/grants"
    assert captured["authorization"] == "Bearer token"
    assert captured["payload"] == {
        "agent_name": "assistant",
        "approved_by": "@user:server",
        "hostname": "*" if full_access else "docs.example.com",
        "reason": "Need docs",
        "requester_id": "@user:server",
        "room_id": "!room:server",
        "subject": "v1:default:user_agent:~@user:server:assistant",
        "subject_type": "worker_key",
        "thread_id": "$thread",
        "ttl_seconds": 300,
    }


@pytest.mark.parametrize(
    ("worker_scope", "normal_key"),
    [
        ("shared", "v1:default:shared:assistant"),
        (None, "v1:default:unscoped:assistant"),
        ("user", "v1:default:user:~@user:server"),
        ("user_agent", "v1:default:user_agent:~@user:server:assistant"),
    ],
)
def test_a_subagent_with_its_own_worker_is_granted_access_for_that_worker(
    tmp_path: Path,
    worker_scope: WorkerScope | None,
    normal_key: str,
) -> None:
    """The proxy knows a subagent's own worker by its key, so its grant names that key instead of its agent."""
    subagent_id = "a" * 32
    session_id = f"delegate:assistant:assistant:{subagent_id}"
    context = _worker_context(tmp_path, worker_scope, thread_workers=True)
    context = replace(context, target=replace(context.target, session_id=session_id))

    with dedicated_worker_placement(session_id, DedicatedWorkerPlacement(subagent_id)):
        subject = approved_egress_module._grant_subject(context)

    assert subject == EgressGrantSubject(
        subject_type="worker_key",
        subject=subagent_worker_key(normal_key, subagent_id),
    )
    # Outside the subagent's attempt the agent's own rule applies, which refuses a user-scope worker.
    if worker_scope == "user":
        with pytest.raises(RuntimeError, match="not supported for worker_scope=user"):
            approved_egress_module._grant_subject(context)
    else:
        assert approved_egress_module._grant_subject(context) != subject


def test_a_bare_run_reads_the_policy_settings_from_the_env_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The policy API URL and token, the TTL cap, and the allowlist set only in the `.env` beside `config.yaml` apply."""
    requests: list[tuple[str, dict[str, object]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["content-length"]))
            requests.append((self.headers["authorization"], json.loads(body.decode("utf-8"))))
            response = json.dumps({"ok": True, "grant": {"expires_at": 123}}).encode()
            self.send_response(201)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    (tmp_path / "config.yaml").write_text("agents: {}\n")
    (tmp_path / ".env").write_text(
        f"MINDROOM_APPROVED_EGRESS_API_URL=http://127.0.0.1:{server.server_port}\n"
        "MINDROOM_APPROVED_EGRESS_TOKEN=env-file-token\n"
        "MINDROOM_APPROVED_EGRESS_MAX_TTL_SECONDS=120\n"
        "MINDROOM_APPROVED_EGRESS_ALLOWLIST=docs.example.com\n",
    )
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = get_tool_by_name(
        "approved_egress",
        runtime_paths,
        tools=builtin_tool_registry(),
        runs_in_worker=False,
        worker_target=None,
    )
    monkeypatch.setattr(
        approved_egress_module,
        "get_tool_runtime_context",
        partial(_worker_context, tmp_path, "shared"),
    )

    try:
        result = asyncio.run(tool.request_network_access(["docs.example.com", "api.example.org"], 5, "Need docs"))
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()

    assert "docs.example.com" in toolkit_offers(tool, "request_network_access").description
    assert [(authorization, payload["hostname"], payload["ttl_seconds"]) for authorization, payload in requests] == [
        ("Bearer env-file-token", "api.example.org", 120),
    ]
    assert "Already allowed by the static egress allowlist (no grant needed): docs.example.com." in result


@pytest.mark.parametrize(
    ("status", "body", "match"),
    [
        (401, {"ok": False, "error": "bad token"}, "bad token"),
        (500, {"ok": True, "grant": {"expires_at": 123}}, "HTTP 500"),
    ],
    ids=["error-details", "success-payload"],
)
def test_post_grant_raises_on_http_error(tmp_path: Path, status: int, body: dict[str, object], match: str) -> None:
    """Policy API HTTP errors keep their JSON error details and never create grants, even with a success payload."""
    response = json.dumps(body).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    runtime_paths = _runtime_paths(
        tmp_path,
        {
            "MINDROOM_APPROVED_EGRESS_API_URL": f"http://127.0.0.1:{server.server_port}",
            "MINDROOM_APPROVED_EGRESS_TOKEN": "token",
        },
    )

    try:
        with pytest.raises(RuntimeError, match=match):
            approved_egress_module._post_grant(runtime_paths, {"hostname": "docs.example.com"})
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_request_network_access_posts_grant_without_blocking_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Grant posting should not block other coroutines on the event loop."""
    marker = threading.Event()

    def post_grant(_runtime_paths: object, _payload: dict[str, object]) -> dict[str, object]:
        if not marker.wait(timeout=0.5):
            msg = "event loop was blocked by grant request"
            raise AssertionError(msg)
        return {"expires_at": 123}

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)
    monkeypatch.setattr(
        approved_egress_module,
        "get_tool_runtime_context",
        partial(_worker_context, tmp_path, "shared"),
    )

    async def invoke_tool() -> str:
        task = asyncio.create_task(
            _approved_egress_tool(tmp_path).request_network_access(
                ["docs.example.com"],
                5,
                "Need docs",
            ),
        )
        await asyncio.sleep(0)
        marker.set()
        return await task

    result = asyncio.run(invoke_tool())

    assert result.startswith("Approved temporary network access to docs.example.com")


def _worker_context(
    tmp_path: Path,
    scope: WorkerScope | None,
    *,
    thread_workers: bool = False,
) -> ToolRuntimeContext:
    agent = AgentConfig(display_name="Assistant", worker_scope=scope, thread_workers=thread_workers)
    return make_test_tool_runtime_context(
        agent_name="assistant",
        target=MessageTarget.resolve("!room:server", "$thread", "$reply"),
        requester_id="@user:server",
        client=AsyncMock(),
        config=Config(agents={"assistant": agent}),
        runtime_paths=_runtime_paths(tmp_path, {"MINDROOM_WORKER_BACKEND": "docker"}),
        conversation_reader=make_conversation_reader_mock(),
        relations=make_relation_lookup(),
        turn_id="$request",
    )


@pytest.mark.parametrize("computer", [False, True], ids=["computer-off", "no-browser-tool"])
def test_thread_worker_grants_use_the_exact_key_without_allowing_user_scope(tmp_path: Path, computer: bool) -> None:
    """A grant follows the active thread's compute when no Computer browser splits the agent's tools."""
    context = _worker_context(tmp_path, "user_agent", thread_workers=True)
    if computer:
        context = replace(
            context,
            runtime_paths=_runtime_paths(
                tmp_path,
                {
                    "MINDROOM_WORKER_BACKEND": "kubernetes",
                    "MINDROOM_WORKER_COMPUTER_ENABLED": "true",
                },
            ),
        )
        context.config.agents["assistant"].include_default_tools = False
        context.config.agents["assistant"].tools = ["shell", "approved_egress"]

    assert approved_egress_module._grant_subject(context) == EgressGrantSubject(
        subject_type="worker_key",
        subject=thread_worker_key("v1:default:user_agent:~@user:server:assistant", "!room:server", "$thread"),
    )
    with pytest.raises(RuntimeError, match="not supported for worker_scope=user"):
        approved_egress_module._grant_subject(_worker_context(tmp_path, "user", thread_workers=True))


@pytest.mark.asyncio
@pytest.mark.parametrize("browser_tool", ["browser", "browser_mcp"])
async def test_approved_egress_refuses_an_ambiguous_computer_grant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    browser_tool: str,
) -> None:
    """A blocked Computer navigation cannot be unblocked by granting its thread's shell worker."""
    context = _worker_context(tmp_path, "user_agent", thread_workers=True)
    paths = _runtime_paths(
        tmp_path,
        {"MINDROOM_WORKER_BACKEND": "kubernetes", "MINDROOM_WORKER_COMPUTER_ENABLED": "true"},
    )
    context = replace(context, runtime_paths=paths)
    context.config.agents["assistant"].tools = [browser_tool, "shell", "approved_egress"]
    context.config.agents["assistant"].worker_tools = [browser_tool, "shell"]
    monkeypatch.setattr(approved_egress_module, "get_tool_runtime_context", lambda: context)
    grants: dict[str, str] = {}

    def post_grant(_paths: RuntimePaths, payload: dict[str, str]) -> dict[str, int]:
        grants[payload["subject"]] = payload["hostname"]
        return {"expires_at": 123}

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)
    backend = _FakeBackend()
    target = context.resolve_worker_target()

    def navigate() -> bool:
        route, _ = worker_route(
            runtime_paths=paths,
            runtime_config=context.config,
            tool_name=browser_tool,
            function_name="navigate",
            worker_target=target,
            worker_manager=backend,
            base_dir=None,
        )
        assert route.worker_key == target.worker_key
        return grants.get(route.worker_key or "") == "blocked.example.test"

    assert not navigate()
    with pytest.raises(RuntimeError, match="cannot tell which worker needs network access"):
        await _approved_egress_tool(tmp_path).request_network_access(["blocked.example.test"], 5, "Open the site")
    assert not grants
    assert not navigate()


def test_request_network_access_posts_one_grant_per_blocked_hostname(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """One call dedupes hostnames, skips static-allowed ones, and grants each blocked one."""
    payloads: list[dict[str, object]] = []

    def post_grant(_runtime_paths: object, payload: dict[str, object]) -> dict[str, object]:
        payloads.append(payload)
        return {"expires_at": 123}

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)
    monkeypatch.setattr(
        approved_egress_module,
        "get_tool_runtime_context",
        partial(_worker_context, tmp_path, "shared"),
    )

    result = asyncio.run(
        _approved_egress_tool(
            tmp_path,
            env={"MINDROOM_APPROVED_EGRESS_ALLOWLIST": ".example.com"},
        ).request_network_access(
            ["api.other.test", "docs.example.com", "cdn.other.test", "api.other.test"],
            5,
            "Need APIs",
        ),
    )

    assert [payload["hostname"] for payload in payloads] == ["api.other.test", "cdn.other.test"]
    assert all(payload["ttl_seconds"] == 300 for payload in payloads)
    assert result.startswith("Approved temporary network access to api.other.test, cdn.other.test for 5 minutes.")
    assert "Already allowed by the static egress allowlist (no grant needed): docs.example.com." in result


def test_request_network_access_reports_per_host_expiry_when_grants_differ(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Differing grant expiries must be reported per hostname, not as one shared timestamp."""
    expiries = iter([123, 124])

    def post_grant(_runtime_paths: object, _payload: dict[str, object]) -> dict[str, object]:
        return {"expires_at": next(expiries)}

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)
    monkeypatch.setattr(
        approved_egress_module,
        "get_tool_runtime_context",
        partial(_worker_context, tmp_path, "shared"),
    )

    result = asyncio.run(
        _approved_egress_tool(tmp_path).request_network_access(
            ["api.other.test", "cdn.other.test"],
            5,
            "Need APIs",
        ),
    )

    assert "api.other.test expires at Unix time 123." in result
    assert "cdn.other.test expires at Unix time 124." in result


@pytest.mark.parametrize("failure", [RuntimeError, OSError])
def test_request_network_access_reports_partial_grants_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure: type[Exception],
    tmp_path: Path,
) -> None:
    """A mid-batch policy or socket failure must report which hostnames already received grants."""

    def post_grant(_runtime_paths: object, payload: dict[str, object]) -> dict[str, object]:
        if payload["hostname"] == "cdn.other.test":
            msg = "policy service is down"
            raise failure(msg)
        return {"expires_at": 123}

    monkeypatch.setattr(approved_egress_module, "_post_grant", post_grant)
    monkeypatch.setattr(
        approved_egress_module,
        "get_tool_runtime_context",
        partial(_worker_context, tmp_path, "shared"),
    )

    with pytest.raises(
        RuntimeError,
        match=r"created grants for api\.other\.test but failed to grant cdn\.other\.test: policy service is down",
    ):
        asyncio.run(
            _approved_egress_tool(tmp_path).request_network_access(
                ["api.other.test", "cdn.other.test"],
                5,
                "Need APIs",
            ),
        )

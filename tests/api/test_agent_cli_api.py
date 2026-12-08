"""Real grant authentication, strict bounded requests and owner-only receipts."""

# ruff: noqa: D103, ARG001
from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from mindroom.agent_cli.session import CliTurnOwner, TurnToolRegistry
from mindroom.agent_cli.shell_contract import AGENT_CLI_WINDOW_HEADER, AgentCliShellEnv
from mindroom.api.agent_cli import bind_agent_cli_registry, router
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.toolkits import adapt_toolkit
from tests.support.turn_inputs import live_turn_tools_for_test
from tests.test_agent_tool_calls import _catalog

if TYPE_CHECKING:
    from pathlib import Path

    from starlette.types import Message, Receive, Scope, Send

    from mindroom.agent_cli.turn import LiveTurnTools


@pytest.mark.asyncio
async def test_real_api_auth_precedes_validation_and_hides_wrong_owner(
    tmp_path: Path,
) -> None:

    catalog = await _catalog(tmp_path, [adapt_toolkit(Toolkit(name="calculator", tools=[lambda: 1]))])

    async def authorize(key: object, arguments: object) -> None:
        return None

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    registry = TurnToolRegistry()
    registry.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    app = FastAPI()
    bind_agent_cli_registry(app, registry)
    app.include_router(router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        unavailable = await client.post("/api/agent-cli/operations", json={})
        assert unavailable.status_code == 401
        headers = {"Authorization": f"Bearer {grant.raw_token}"}
        async with owner._window("bash") as window:
            for payload in (
                {"operation": "tools.list"},
                {"operation": "tools.search", "query": "calculator"},
                {"operation": "context.list"},
                {"operation": "context.read", "name": "instructions"},
            ):
                for refused in (headers, headers | {AGENT_CLI_WINDOW_HEADER: "bash"}):
                    result = await client.post("/api/agent-cli/operations", headers=refused, json=payload)
                    assert result.status_code == 409
            headers[AGENT_CLI_WINDOW_HEADER] = window
            listing = await client.post("/api/agent-cli/operations", headers=headers, json={"operation": "tools.list"})
            assert listing.status_code == 200
            assert listing.json()["items"][0]["toolkit"] == "calculator"
            wrong = await client.get(f"/api/agent-cli/calls/{uuid4()}", headers=headers)
            assert (wrong.status_code, wrong.json()) == (unavailable.status_code, unavailable.json())
            malformed = await client.post(
                "/api/agent-cli/operations",
                headers=headers,
                content='{"operation":"tools.list","operation":"tools.call"}',
            )
            assert malformed.status_code == 422
            oversized = await client.post("/api/agent-cli/operations", headers=headers, content=b" " * 65537)
            assert oversized.status_code == 413
            identity = await client.post(
                "/api/agent-cli/operations",
                headers=headers,
                json={"operation": "tools.list", "requester_id": "other"},
            )
            assert identity.status_code == 422
            cursor = await client.post(
                "/api/agent-cli/operations",
                headers=headers,
                json={"operation": "tools.list", "cursor": "99"},
            )
            assert (cursor.status_code, cursor.json()["detail"]) == (422, "Invalid discovery cursor")
            bind_agent_cli_registry(app, None)
            detached = await client.post("/api/agent-cli/operations", headers=headers, json={"operation": "tools.list"})
            assert detached.status_code == 401
            bind_agent_cli_registry(app, registry)
            rebound = await client.post("/api/agent-cli/operations", headers=headers, json={"operation": "tools.list"})
            assert rebound.status_code == 200
        closed = await client.post("/api/agent-cli/operations", headers=headers, json={"operation": "tools.list"})
        assert closed.status_code == 409
        owner.revoke()
        denied = await client.post("/api/agent-cli/operations", headers=headers, json={"operation": "tools.list"})
        assert (denied.status_code, denied.json()) == (401, unavailable.json())
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("gateway_only", [True, False], ids=["isolated-worker", "primary-shell"])
async def test_cli_grant_is_scoped_to_its_listener(tmp_path: Path, *, gateway_only: bool) -> None:
    catalog = await _catalog(tmp_path, [])
    assert catalog.runtime_context is not None

    async def authorize(key: object, arguments: object) -> None:
        return None

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=None,
    )
    registry = TurnToolRegistry()
    registry.register(owner)
    now = time.time_ns()
    grant = owner.issue(now_ns=now, expires_at_ns=now + 10**12)
    owner.shell_env = AgentCliShellEnv("http://test", grant.raw_token, gateway_only=gateway_only)
    try:
        async with owner._window("bash") as window:
            headers = {"Authorization": f"Bearer {grant.raw_token}", AGENT_CLI_WINDOW_HEADER: window}
            for gateway in (False, True):
                app = FastAPI()
                app.include_router(router)
                bind_agent_cli_registry(app, registry, gateway=gateway)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    response = await client.post(
                        "/api/agent-cli/operations",
                        headers=headers,
                        json={"operation": "tools.list"},
                    )
                    assert response.status_code == (200 if gateway or not gateway_only else 401)
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_internal_factory_key_error_is_not_client_validation(tmp_path: Path) -> None:
    catalog = await _catalog(tmp_path, [])

    async def broken_factory() -> Toolkit:
        msg = "internal settings missing"
        raise KeyError(msg)

    async def authorize(key: object, arguments: object) -> None:
        return None

    catalog.add_deferred(DeferredAgentToolkit("broken", "Broken integration", broken_factory))
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    registry = TurnToolRegistry()
    registry.register(owner)
    grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
    app = FastAPI()
    bind_agent_cli_registry(app, registry)
    app.include_router(router)
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client,
        owner._window("bash") as window,
    ):
        headers = {"Authorization": f"Bearer {grant.raw_token}", AGENT_CLI_WINDOW_HEADER: window}
        for toolkit, expected_status in (("missing", 422), ("broken", 500)):
            response = await client.post(
                "/api/agent-cli/operations",
                headers=headers,
                json={"operation": "tools.describe", "toolkit": toolkit, "function": "run"},
            )
            assert response.status_code == expected_status
    await owner.close()


@pytest.mark.asyncio
async def test_live_retry_disconnect_conflict_and_restart_are_owner_scoped(tmp_path: Path) -> None:  # noqa: PLR0915
    """Lost HTTP replies never own invocation lifetime or survive owner restart."""
    executed = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def change(value: str) -> str:
        executed.append(value)
        started.set()
        await release.wait()
        return value

    async def authorize(key: object, arguments: object) -> None:
        return None

    async def make_owner(name: str) -> tuple[LiveTurnTools, dict[str, str]]:
        catalog = await _catalog(tmp_path / name, [adapt_toolkit(Toolkit(name="state", tools=[change]))])
        owner = live_turn_tools_for_test(
            CliTurnOwner(catalog.runtime_context.execution_identity, name, "run"),
            catalog=catalog,
            authorize=authorize,
            output_file_policy=ToolOutputFilePolicy(tmp_path / name / "workspace"),
        )
        registry.register(owner)
        grant = owner.issue(now_ns=time.time_ns(), expires_at_ns=time.time_ns() + 10**12)
        return owner, {"Authorization": f"Bearer {grant.raw_token}"}

    registry = TurnToolRegistry()
    owner, headers = await make_owner("first")
    other, other_headers = await make_owner("other")
    app = FastAPI()
    bind_agent_cli_registry(app, registry)
    app.include_router(router)
    accepted = asyncio.Event()

    async def disconnecting_app(scope: Scope, receive: Receive, send: Send) -> None:
        async def interrupted_send(message: Message) -> None:
            if message["type"] == "http.response.start" and (b"x-lose-reply", b"1") in scope["headers"]:
                accepted.set()
                await asyncio.Event().wait()
            await send(message)

        await app(scope, receive, interrupted_send)

    call_id = str(uuid4())
    payload = {
        "operation": "tools.call",
        "call_id": call_id,
        "toolkit": "state",
        "function": "change",
        "arguments": {"value": "once"},
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=disconnecting_app),
        base_url="http://test",
    ) as client:
        window_headers = headers | {AGENT_CLI_WINDOW_HEADER: "parent-bash"}
        outside = await client.post("/api/agent-cli/operations", headers=window_headers, json=payload)
        assert (outside.status_code, outside.json()) == (
            409,
            {
                "detail": "This shell command's Bash call has ended; call mindroom-agent from a Bash call that is still running",
            },
        )
        async with owner._window("parent-bash") as window:
            window_headers[AGENT_CLI_WINDOW_HEADER] = window
            lost = asyncio.create_task(
                client.post("/api/agent-cli/operations", headers=window_headers | {"x-lose-reply": "1"}, json=payload),
            )
            await accepted.wait()
            lost.cancel()
            with pytest.raises(asyncio.CancelledError):
                await lost
            first = await client.post("/api/agent-cli/operations", headers=window_headers, json=payload)
            assert first.status_code == 200
            assert first.json()["status"] == "running"
            for changed in [{"arguments": {"value": "changed"}}, {"function": "different"}, {"toolkit": "different"}]:
                conflict = await client.post(
                    "/api/agent-cli/operations",
                    headers=window_headers,
                    json=payload | changed,
                )
                assert conflict.status_code == 409
            wrong = await client.get(f"/api/agent-cli/calls/{call_id}", headers=other_headers)
            unknown = await client.get(f"/api/agent-cli/calls/{call_id}")
            assert (wrong.status_code, wrong.json()) == (unknown.status_code, unknown.json())
            await started.wait()
            retried = await client.post("/api/agent-cli/operations", headers=window_headers, json=payload)
            assert retried.json()["status"] == "running"
            release.set()
        completed = await client.get(f"/api/agent-cli/calls/{call_id}", headers=headers)
        assert completed.json()["status"] == "completed"
        assert completed.json()["outcome"] == "once"
        replay = await client.post("/api/agent-cli/operations", headers=headers, json=payload)
        assert replay.json() == completed.json()
        assert executed == ["once"]
        bind_agent_cli_registry(app, None)
        await owner.close()
        await other.close()
        registry = TurnToolRegistry()
        restarted, restarted_headers = await make_owner("first")
        bind_agent_cli_registry(app, registry)
        for authority in (headers, restarted_headers):
            response = await client.get(f"/api/agent-cli/calls/{call_id}", headers=authority)
            assert (response.status_code, response.json()) == (unknown.status_code, unknown.json())
        await restarted.close()

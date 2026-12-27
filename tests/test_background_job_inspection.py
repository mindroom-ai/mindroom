"""Only a shell job's original requester can read its bounded outcome, without collecting it."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from starlette.datastructures import State

from mindroom import ai
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import main
from mindroom.api.app_state import ensure_app_state
from mindroom.api.client_sessions import client_session_store
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.main import Config
from mindroom.event_journal.store import ToolJobStore
from mindroom.llm.events import ToolCompleted
from mindroom.matrix.authenticated_user import AUTHENTICATED_USER_SCOPE_KEY
from mindroom.orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from mindroom.redaction import REDACTED
from mindroom.response_turn import ResponseTurnContext
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_ids import create_session_id
from mindroom.tool_jobs.authorization import authority_snapshot
from mindroom.tool_jobs.results import ToolResultPayload, encode_result_payload
from mindroom.tool_jobs.runtime import BackgroundOutcome, register_background_runtime
from mindroom.tool_system.construction import tool_config_signature
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import report_tool_progress
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.api.conftest import publish_api_config
from tests.delegation_helpers import turn_tool_context
from tests.identity_helpers import entity_ids, persist_entity_accounts
from tests.minimal_agent_fixtures import ScriptedProvider
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.matrix_http import matrix_identity
from tests.tool_job_helpers import start_job, tool_job_journal

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from starlette.types import Receive, Scope, Send

    from mindroom.event_journal.store import EventJournalStore

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]

_ALICE, _BOB, _ALIAS = "@alice:localhost", "@bob:localhost", "@bridge:localhost"
_ROOM, _OTHER_ROOM = "!room:localhost", "!other:localhost"
_THREAD = "$original"
_FIXTURE = json.loads(Path(__file__).with_name("fixtures").joinpath("nested-tool-handoff.json").read_text())
_JOB_ID = _FIXTURE["running"]["job_id"]
_OWNER = ToolExecutionIdentity("matrix", "helper", _ALICE, _ROOM, None, _THREAD, create_session_id(_ROOM, _THREAD))


@pytest_asyncio.fixture(params=["https", "olm"])
async def client_and_jobs(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[AsyncClient, ToolJobRuntimeCoordinator]]:
    """Share the genuine client API and job store on one loop, including the runtime's live grant."""
    paths = test_runtime_paths(tmp_path)
    state = ensure_app_state(FastAPI())
    for app in (main.app, main.client_api_app):
        monkeypatch.setattr(app, "state", State({"mindroom_app_state": state}))
    main.initialize_api_app(main.app, paths)
    config = Config.model_validate(
        {
            "background_tool_jobs": {"enabled": True},
            "authorization": {"aliases": {_ALICE: [_ALIAS]}},
            "agents": {
                name: {
                    "display_name": name,
                    "memory_backend": "file",
                    "tools": ["shell"],
                    "private": {"per": "user"},
                    "access": {"users": [_ALICE, _BOB]},
                }
                for name in ("helper", "other")
            },
        },
    )
    publish_api_config(main.app, config)
    persist_entity_accounts(config, paths)
    responders = {name: identity.full_id for name, identity in entity_ids(config, paths).items()}

    async def members(_room: str) -> dict[str, str]:
        return dict.fromkeys((_ALICE, _BOB, _ALIAS, *responders.values()), "")

    state.room_members = members
    viewers = (_ALICE, _BOB, _ALIAS, responders["helper"], "@outside:localhost")
    sessions = client_session_store(main.app)
    tokens = {user: sessions.create(user).token for user in viewers}

    async def transport(scope: Scope, receive: Receive, send: Send) -> None:
        request_headers = dict(scope["headers"])
        viewer = request_headers[b"x-test-viewer"].decode()
        if request.param == "olm":
            scope[AUTHENTICATED_USER_SCOPE_KEY] = matrix_identity(viewer)
            await main.client_api_app(scope, receive, send)
        else:
            if viewer in tokens:
                scope["headers"] = [*scope["headers"], (b"authorization", f"Bearer {tokens[viewer]}".encode())]
            await main.app(scope, receive, send)

    journals: list[EventJournalStore] = []

    def open_journal() -> EventJournalStore:
        journal = tool_job_journal(paths.storage_root)
        journals.append(journal)
        return journal

    coordinator = ToolJobRuntimeCoordinator(
        paths,
        lambda: config,
        lambda _: None,
        AgentReplyMembershipIndex(),
        open_journal,
    )
    await coordinator.initialize()
    register_background_runtime(paths, coordinator.runtime)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=transport),
            base_url="https://mindroom.test",
            headers={"x-test-viewer": _ALICE},
        ) as client:
            yield client, coordinator
    finally:
        await coordinator.stop()
        for journal in journals:
            await journal.close()


def _path(job_id: str = _JOB_ID, room_id: str = _ROOM) -> str:
    return f"/api/rooms/{room_id}/background-jobs/{job_id}"


def _params(coordinator: ToolJobRuntimeCoordinator, **override: str) -> dict[str, str]:
    responders = entity_ids(coordinator.config_provider(), coordinator.runtime_paths)
    return {"sender_id": responders["helper"].full_id, "thread_id": _THREAD, **override}


def _spec(
    coordinator: ToolJobRuntimeCoordinator,
    operation: Callable[[], Awaitable[BackgroundOutcome]],
    **override: Any,  # noqa: ANN401 - Overrides exercise different job admission fields.
) -> dict[str, Any]:
    config, paths = coordinator.config_provider(), coordinator.runtime_paths
    return {
        "owner": _OWNER,
        "depth": 0,
        "tool_name": SHELL_FUNCTION,
        "toolkit_name": "shell",
        "kind": "tool",
        "adapter": {
            "authority": {
                **authority_snapshot(config, _OWNER.agent_name),
                "construction": {
                    "name": "shell",
                    "config_signature": tool_config_signature({}),
                    "factory_origin": config_plugins(config, paths).tools.origin("shell"),
                },
            },
        },
        "operation": operation,
        **override,
    }


async def _result(text: str) -> BackgroundOutcome:
    return BackgroundOutcome(
        "completed",
        text,
        encode_result_payload(ToolResultPayload(text, inspectable_shell_preview=True)),
    )


async def test_inspection_leaves_collection_and_cold_storage_alone(
    client_and_jobs: tuple[AsyncClient, ToolJobRuntimeCoordinator],
) -> None:
    """Both transports give the exact contract, before collection, after collection, and after restart."""
    client, coordinator = client_and_jobs
    runtime = coordinator.runtime
    finish, reported = asyncio.Event(), asyncio.Event()

    async def operation() -> BackgroundOutcome:
        report_tool_progress("Live output is not part of the read.")
        reported.set()
        await finish.wait()
        return await _result(_FIXTURE["completed"]["result_preview"])

    await start_job(runtime, _JOB_ID, **_spec(coordinator, operation))
    await reported.wait()
    params = _params(coordinator)
    running = await client.get(_path(), params=params)
    assert running.status_code == 200, running.text
    assert running.headers["cache-control"] == "no-store"
    assert running.json() == _FIXTURE["running"]
    finish.set()
    waited = await runtime.wait(_JOB_ID, owner=_OWNER, depth=0)
    assert waited.claim is not None
    assert (await client.get(_path(), params=params)).json() == _FIXTURE["completed"]
    await runtime.acknowledge_wait(_JOB_ID, waited.claim)
    assert (await client.get(_path(), params=params)).json() == _FIXTURE["completed"]

    await coordinator.stop()
    await coordinator.initialize()
    runtime = coordinator.runtime
    await runtime.recover()
    register_background_runtime(coordinator.runtime_paths, runtime)
    assert runtime.retained_job(_JOB_ID) is None
    assert (await client.get(_path(), params=params)).json() == _FIXTURE["completed"]
    assert runtime.retained_job(_JOB_ID) is None

    async def source_finished(_job: object) -> bool:
        return True

    await runtime.expire_ended(now=datetime.now(UTC) + timedelta(days=31), source_finished=source_finished)
    assert (await client.get(_path(), params=params)).status_code == 404


async def test_inspection_requires_exact_conversation_and_current_human_grant(
    client_and_jobs: tuple[AsyncClient, ToolJobRuntimeCoordinator],
) -> None:
    """A link grants nothing to another human, a spoofed sender, or a different session or thread."""
    client, coordinator = client_and_jobs
    runtime = coordinator.runtime
    params = _params(coordinator)
    alternate = entity_ids(coordinator.config_provider(), coordinator.runtime_paths)["other"].full_id
    await start_job(runtime, _JOB_ID, **_spec(coordinator, partial(_result, "Example output.")))
    unavailable = await client.get(_path("9" * 16), params=params)
    assert unavailable.status_code == 404
    assert (await client.get(_path(), params={"thread_id": _THREAD})).status_code == 422
    assert (await client.get(_path(), params=params, headers={"x-test-viewer": _ALIAS})).status_code == 200
    for path, query, viewer in [
        (_path(_JOB_ID[:8]), params, _ALICE),
        (_path(room_id=_OTHER_ROOM), params, _ALICE),
        (_path(), {"sender_id": params["sender_id"]}, _ALICE),
        (_path(), {**params, "thread_id": "$another"}, _ALICE),
        (_path(), {**params, "sender_id": alternate}, _ALICE),
        (_path(), params, _BOB),
        (_path(), params, params["sender_id"]),
    ]:
        denied = await client.get(path, params=query, headers={"x-test-viewer": viewer})
        assert denied.status_code == 404
        assert denied.json() == unavailable.json()

    outside = await client.get(_path(), params=params, headers={"x-test-viewer": "@outside:localhost"})
    assert outside.status_code == 403
    payload = coordinator.config_provider().authored_model_dump()
    payload["authorization"]["aliases"] = {_BOB: [_ALIAS, _ALICE]}
    publish_api_config(main.app, Config.model_validate(payload))
    assert (await client.get(_path(), params=params, headers={"x-test-viewer": _ALIAS})).status_code == 404
    payload["authorization"]["aliases"] = {}
    payload["agents"]["helper"]["access"] = {"current_room_members": True}
    publish_api_config(main.app, Config.model_validate(payload))
    assert (await client.get(_path(), params=params)).status_code == 404  # Awaiting a proven grant.
    payload["agents"]["helper"]["access"] = {"users": [_BOB]}
    publish_api_config(main.app, Config.model_validate(payload))
    assert (await client.get(_path(), params=params)).status_code == 404  # Saved before applied.
    payload["agents"]["helper"]["access"] = {"users": [_ALICE]}
    publish_api_config(main.app, Config.model_validate(payload))
    coordinator.config_provider().agents["helper"].access = ResponderAccessConfig(users=[_BOB])
    assert (await client.get(_path(), params=params)).status_code == 404  # Applied denial also wins.


async def test_inspection_rechecks_grant_after_reading_preview_provenance(
    client_and_jobs: tuple[AsyncClient, ToolJobRuntimeCoordinator],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live access change during the stored result read prevents disclosure."""
    client, coordinator = client_and_jobs
    runtime = coordinator.runtime
    await start_job(runtime, _JOB_ID, **_spec(coordinator, partial(_result, "Example output.")))
    waited = await runtime.wait(_JOB_ID, owner=_OWNER, depth=0)
    await runtime.release_wait(_JOB_ID, waited.claim)
    payload_starts_with = ToolJobStore.payload_starts_with

    async def revoke_access_on_read(store: ToolJobStore, job_id: str, prefix: str) -> bool:
        result = await payload_starts_with(store, job_id, prefix)
        coordinator.config_provider().agents["helper"].access = ResponderAccessConfig(users=[_BOB])
        return result

    monkeypatch.setattr(ToolJobStore, "payload_starts_with", revoke_access_on_read)
    response = await client.get(_path(), params=_params(coordinator))
    assert response.status_code == 404
    assert "Example output." not in response.text


async def test_inspection_filters_jobs_and_omits_unsafe_output(
    client_and_jobs: tuple[AsyncClient, ToolJobRuntimeCoordinator],
) -> None:
    """Read status but not partial credentials, live output, inline outcomes or unrelated work."""
    client, coordinator = client_and_jobs
    runtime = coordinator.runtime
    params = _params(coordinator)
    for index, (override, inline) in enumerate(
        [
            ({"silent": True}, False),
            ({}, True),
            ({"owner": replace(_OWNER, session_id="wrong")}, False),
            ({"tool_name": "other_shell_function"}, False),
            ({"depth": 1}, False),
        ],
    ):
        job_id = f"{index:016x}"
        await start_job(runtime, job_id, **_spec(coordinator, partial(_result, "Unlisted output."), **override))
        waited = await runtime.wait(job_id, owner=override.get("owner", _OWNER), depth=override.get("depth", 0))
        await runtime.acknowledge_wait(job_id, waited.claim, returned_inline=inline)
        assert (await client.get(_path(job_id), params=params)).status_code == 404

    for index, (text, truncated) in enumerate(
        [
            ("password=example-test-value", False),
            ("password=" + "x" * 600, True),
        ],
        start=10,
    ):
        job_id = f"{index:016x}"
        await start_job(runtime, job_id, **_spec(coordinator, partial(_result, text)))
        waited = await runtime.wait(job_id, owner=_OWNER, depth=0)
        assert waited.claim is not None
        response = await client.get(_path(job_id), params=params)
        assert response.status_code == 200
        assert response.json()["truncated"] is truncated
        assert "example-test-value" not in response.text
        if truncated:
            assert "result_preview" not in response.json()
        else:
            assert REDACTED in response.json()["result_preview"]
        await runtime.release_wait(job_id, waited.claim)


@pytest.mark.parametrize(
    ("exit_code", "extra_arguments", "preview"),
    [
        (0, {}, "Example output."),
        (0, {"tail": 1}, None),
        (0, {"mindroom_output_path": "example.txt"}, None),
        (7, {"mindroom_output_path": "example.txt"}, None),
    ],
    ids=["plain", "tailed", "redirected", "failed-redirect"],
)
async def test_inspection_only_previews_plain_managed_shell_output(
    client_and_jobs: tuple[AsyncClient, ToolJobRuntimeCoordinator],
    monkeypatch: pytest.MonkeyPatch,
    exit_code: int,
    extra_arguments: dict[str, str | int],
    preview: str | None,
) -> None:
    """Only complete plain text is previewed; actual redirects stay collectible on either transport."""
    client, coordinator = client_and_jobs
    config, paths, runtime = coordinator.config_provider(), coordinator.runtime_paths, coordinator.runtime
    provider = ScriptedProvider(
        steps=[
            [
                (
                    SHELL_FUNCTION,
                    {
                        "args": f"printf 'Example output.'; exit {exit_code}",
                        "background_after": 0,
                        **extra_arguments,
                    },
                ),
            ],
            "done",
        ],
    )
    provider.install(monkeypatch)
    ctx = ResponseTurnContext(
        entity_label="helper",
        session_id=create_session_id(_ROOM, _THREAD),
        run_id=None,
        prompt="Save the example output.",
        correlation_id="inspection-test",
        reply_to_event_id=None,
        matrix_run_metadata=None,
        execution_identity=_OWNER,
        room_id=_ROOM,
        thread_id=_THREAD,
        requester_id=_ALICE,
        supports_native_tool_approval=True,
    )
    with tool_runtime_context(turn_tool_context(config, paths, _OWNER)):
        (receipt,) = [
            event.call.result
            async for event in ai.stream_agent_response(ctx, paths, config)
            if isinstance(event, ToolCompleted) and event.call.tool_name == SHELL_FUNCTION
        ]
    assert receipt is not None
    job_id = json.loads(receipt)["job_id"]
    waited = await runtime.wait(job_id, owner=_OWNER, depth=0)
    assert waited.claim is not None
    assert waited.job.result is not None
    assert not waited.job.summary_truncated
    if "mindroom_output_path" in extra_arguments:
        assert "example.txt" in waited.job.result
        workspace = resolve_agent_runtime("helper", config, paths, execution_identity=_OWNER).workspace
        assert workspace is not None
        assert "Example output." in (workspace.root / "example.txt").read_text()
    expected = {"job_id": job_id, "tool": "shell", "status": "failed" if exit_code else "completed", "truncated": False}
    if preview is not None:
        expected["result_preview"] = preview
    try:
        assert (await client.get(_path(job_id), params=_params(coordinator))).json() == expected
    finally:
        await runtime.acknowledge_wait(job_id, waited.claim)
    assert (await client.get(_path(job_id), params=_params(coordinator))).json() == expected

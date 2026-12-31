"""The requester answers an agent's secret request from Chat: the key lands in the agent's Agent Keys scope.

Alice and Bob use ``code``, a personal Agent Keys agent, and ``team``, a shared one whose keys Alice manages. Each
request is Alice's, as the tool registers it, and only she may answer it while it is pending.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import json
import stat
import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from urllib.parse import quote

import httpx
import nio
import pytest
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute, iter_route_contexts
from structlog.testing import capture_logs

from mindroom import secret_request_cards
from mindroom import secret_requests as secret_request_store
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.api import main, secret_requests
from mindroom.api.client_api import create_client_api_app
from mindroom.api.client_sessions import client_session_store
from mindroom.api.egress_status import agent_services
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.egress_broker import EgressService
from mindroom.config.main import Config
from mindroom.credentials import manager as credential_storage
from mindroom.credentials.manager import (
    get_runtime_credentials_manager,
    load_scoped_credentials,
    scoped_credentials_path,
)
from mindroom.custom_tools.egress_credentials import EgressCredentialsTools
from mindroom.egress_broker.secrets import load_secret, save_secret
from mindroom.egress_broker.user_services import load_user_services, save_user_service
from mindroom.http_validation import validation_error_response
from mindroom.matrix.authenticated_user import MatrixDeviceAddress
from mindroom.matrix.http_protocol import now_ms
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.message_target import MessageTarget
from mindroom.secret_requests import (
    SECRET_REQUEST_CONTENT_KEY,
    SECRET_REQUEST_TTL_SECONDS,
    KeyTarget,
    TemporaryTarget,
    _SecretHolder,
    _TemporarySecrets,
    secret_request_registry,
)
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import ToolRuntimeContext, tool_runtime_context
from tests.api.test_plugin_room_agents import ALICE, BOB, ROOM, _Room, _room
from tests.egress_broker.conftest import worker_target
from tests.matrix.http_receiver_support import EPOCH, make_bot
from tests.matrix.http_wire_fixtures import POST_REQUEST
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.secret_requests import PendingSecretRequest
    from mindroom.tool_system.worker_routing import WorkerScope

pytestmark = pytest.mark.usefixtures("enforce_turn_authorization")

SECRET = "ghp-test-secret-value"  # noqa: S105 - test credential
NOT_ACTIVE = "This request is no longer active."
CANNOT_SET = "You can no longer set keys for this agent."
# A static runner's URL places the agents' shell calls in a worker, and the broker's port turns Agent Keys on.
ENV = {"MINDROOM_SANDBOX_PROXY_URL": "http://sandbox-runner.test", "MINDROOM_EGRESS_BROKER_PORT": "8768"}
GITHUB: dict[str, object] = {
    "display_name": "GitHub",
    "rules": [{"host": "api.github.com", "auth": {"type": "bearer"}}],
}
TOOLS = ["shell", "egress_credentials"]
# The scope each agent's tool calls run in, which the tool records with the request.
SCOPES: dict[str, WorkerScope | None] = {"code": "user_agent", "team": "shared", "old": None}


def _config(
    *,
    code_users: tuple[str, ...] = (ALICE, BOB),
    team_managers: tuple[str, ...] = (ALICE,),
    services: dict[str, object] | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> Config:
    """``code`` for ``code_users``, and ``team`` for Alice and Bob, whose keys ``team_managers`` manage.

    Both use ``services``, by default the GitHub service the requests ask for; ``aliases`` maps people to their bridge
    accounts.
    """
    return Config(
        authorization={"aliases": aliases or {}},
        egress_broker={"services": {"github": GITHUB} if services is None else services},
        agents={
            "code": AgentConfig(
                display_name="Code",
                tools=TOOLS,
                include_default_tools=False,
                private=AgentPrivateConfig(per="user_agent"),
                access=ResponderAccessConfig(users=list(code_users)),
            ),
            "team": AgentConfig(
                display_name="Team",
                tools=TOOLS,
                include_default_tools=False,
                worker_scope="shared",
                credential_managers=list(team_managers),
                access=ResponderAccessConfig(users=[ALICE, BOB]),
            ),
        },
    )


def _answering_room(tmp_path: Path, config: Config, **env: str) -> _Room:
    """The router, Alice, Bob and Carol in ``ROOM`` with ``config``'s agents, on an app serving it and the route."""
    room = _room(tmp_path, dict(config.agents), **ENV, **env)
    room.serve(config)
    room.app.include_router(secret_requests.router)
    room.app.add_exception_handler(RequestValidationError, validation_error_response)
    return room


@pytest.fixture
def room(tmp_path: Path) -> _Room:
    """The router, Alice, Bob and Carol in ``ROOM`` with both agents, on an app serving the route."""
    return _answering_room(tmp_path, _config())


@pytest.fixture
def ask() -> Iterator[Callable[..., PendingSecretRequest]]:
    """Register Alice's requests in the process-wide registry as the tool does, and forget them after the test."""
    registry = secret_request_registry()
    registered: list[str] = []

    def ask(
        agent: str = "code",
        *,
        room_id: str = ROOM,
        now: float | None = None,
        new_service: dict[str, object] | None = None,
        asking_device: MatrixDeviceAddress | None = None,
    ) -> PendingSecretRequest:
        """Ask for the GitHub key, or for the key of the new service `acme` the agent proposes as `new_service`."""
        proposed = (
            None if new_service is None else EgressService.model_validate({**new_service, "oauth_provider": None})
        )
        request = registry.register(
            room_id=room_id,
            requester_id=ALICE,
            agent_name=agent,
            asking_device=asking_device,
            target=KeyTarget(
                service="github" if proposed is None else "acme",
                worker_target=worker_target(ALICE, agent, scope=SCOPES[agent]),
                hosts=("api.github.com",) if proposed is None else tuple(sorted({r.host for r in proposed.rules})),
                new_service=proposed,
            ),
            now=time.time() if now is None else now,
        )
        registered.append(request.request_id)
        return request

    yield ask
    for request_id in registered:
        registry.discard(request_id)


async def _answer(
    room: _Room,
    user_id: str,
    request_id: str,
    body: dict[str, object],
) -> httpx.Response:
    """POST ``body`` as ``user_id``'s answer to ``request_id`` in ``ROOM``, signed in with a client session."""
    token = client_session_store(room.app).create(user_id).token
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=room.app), base_url="http://test") as http:
        return await http.post(
            f"/api/rooms/{ROOM}/secret-requests/{request_id}",
            json=body,
            headers={"Authorization": f"Bearer {token}"},
        )


def _stored(room: _Room, request: PendingSecretRequest) -> str | None:
    """The GitHub key stored in the request's Agent Keys scope, if any."""
    stored = load_scoped_credentials(
        "egress_github",
        credentials_manager=get_runtime_credentials_manager(room.paths),
        worker_target=request.target.worker_target,
        primary_built_tool=True,
    )
    return None if stored is None else stored["secret"]


def test_the_api_serves_the_route() -> None:
    """The main app mounts the route Chat calls."""
    paths = {route.path for route in iter_route_contexts(main.app.routes) if isinstance(route.original_route, APIRoute)}

    assert "/api/rooms/{room_id}/secret-requests/{request_id}" in paths


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["code", "team"])
async def test_saving_stores_the_key_in_the_agents_scope(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    agent: str,
) -> None:
    """The secret becomes the agent's GitHub key in the request's scope, and the tool learns it was saved."""
    request = ask(agent)

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert response.status_code == 204
    assert _stored(room, request) == SECRET
    assert request.outcome.result() == "saved"


@pytest.mark.asyncio
async def test_decline_resolves_without_storing(room: _Room, ask: Callable[..., PendingSecretRequest]) -> None:
    """A decline stores nothing and tells the tool the requester declined."""
    request = ask()

    response = await _answer(room, ALICE, request.request_id, {"decline": True})

    assert response.status_code == 204
    assert request.outcome.result() == "declined"
    assert _stored(room, request) is None


@pytest.mark.asyncio
async def test_another_member_gets_403(room: _Room, ask: Callable[..., PendingSecretRequest]) -> None:
    """Bob may use the agent but was not asked: his key is refused and Alice can still answer."""
    request = ask()

    response = await _answer(room, BOB, request.request_id, {"secret": "bobs-key"})

    assert (response.status_code, response.json()) == (403, {"detail": "Only the person the agent asked can answer."})
    assert _stored(room, request) is None
    assert not request.outcome.done()
    assert (await _answer(room, ALICE, request.request_id, {"secret": SECRET})).status_code == 204
    assert _stored(room, request) == SECRET


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_user", "first_body", "status", "detail", "logs_expected"),
    [
        pytest.param(
            BOB,
            {"decline": True},
            403,
            "Only the person the agent asked can answer.",
            ["forbidden", "saved"],
            id="not-the-requester",
        ),
        pytest.param(
            ALICE,
            {"secret": SECRET, "keep": "disk"},
            422,
            "A key is always stored as the agent's key, so it has no keep to choose.",
            ["saved"],
            id="keep-on-a-key",
        ),
    ],
)
async def test_a_refused_key_answer_does_not_block_an_overlapping_answer(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    first_user: str,
    first_body: dict[str, object],
    status: int,
    detail: str,
    logs_expected: list[str],
) -> None:
    """The route refuses the first caller without holding the claim across a yield to the requester."""
    request = ask()

    # The in-process requests reach the route in order without any network I/O before it claims the card.
    with capture_logs() as logs:
        refused, saved = await asyncio.gather(
            _answer(room, first_user, request.request_id, first_body),
            _answer(room, ALICE, request.request_id, {"secret": SECRET}),
        )

    assert (refused.status_code, refused.json()) == (status, {"detail": detail})
    assert saved.status_code == 204
    assert request.outcome.result() == "saved"
    assert _stored(room, request) == SECRET
    assert [entry["status"] for entry in logs if entry["event"] == "secret_request_answered"] == logs_expected


@pytest.mark.asyncio
async def test_unknown_or_expired_request_gets_404(room: _Room, ask: Callable[..., PendingSecretRequest]) -> None:
    """An unknown request, an expired one, and one asked in another room are not active here."""
    expired = ask(now=time.time() - SECRET_REQUEST_TTL_SECONDS - 1)
    elsewhere = ask(room_id="!other:localhost")

    for request_id in ("no-such-request", expired.request_id, elsewhere.request_id):
        response = await _answer(room, ALICE, request_id, {"secret": SECRET})
        assert (response.status_code, response.json()) == (404, {"detail": NOT_ACTIVE})
    assert _stored(room, expired) is None


@pytest.mark.asyncio
async def test_second_answer_gets_404(room: _Room, ask: Callable[..., PendingSecretRequest]) -> None:
    """Once answered, a request takes no other key and no decline."""
    request = ask()
    assert (await _answer(room, ALICE, request.request_id, {"secret": SECRET})).status_code == 204

    for body in ({"secret": "another-key"}, {"decline": True}):
        response = await _answer(room, ALICE, request.request_id, body)
        assert (response.status_code, response.json()) == (404, {"detail": NOT_ACTIVE})
    assert _stored(room, request) == SECRET
    assert request.outcome.result() == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["live", "cancelled", "deadline"])
async def test_an_answer_while_the_first_saves_gets_404(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    monkeypatch: pytest.MonkeyPatch,
    interruption: str,
) -> None:
    """Even a cancelled or timed-out caller holds its claim until the write finishes."""
    request = ask()
    saving, release = threading.Event(), threading.Event()
    saved: list[str] = []

    def slow_save(*args: object, **kwargs: object) -> None:
        saved.append(str(args[3]))
        saving.set()
        release.wait(timeout=30)
        save_secret(*args, **kwargs)

    monkeypatch.setattr(secret_requests, "save_secret", slow_save)
    deadline = asyncio.timeout(None)

    async def submit_first() -> httpx.Response:
        async with deadline:
            return await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    first = asyncio.create_task(submit_first())
    try:
        assert await asyncio.to_thread(saving.wait, 30)
        if interruption == "cancelled":
            first.cancel()
        if interruption == "deadline":
            deadline.reschedule(asyncio.get_running_loop().time())
        await asyncio.sleep(0)
        assert not request.outcome.done()
        second = await _answer(room, ALICE, request.request_id, {"decline": True})
    finally:
        release.set()
    if interruption == "live":
        assert (await first).status_code == 204
    else:
        expected = asyncio.CancelledError if interruption == "cancelled" else TimeoutError
        with pytest.raises(expected):
            await first
    assert (second.status_code, second.json()) == (404, {"detail": NOT_ACTIVE})
    assert saved == [SECRET]
    assert _stored(room, request) == SECRET
    assert request.outcome.result() == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent", "revised"),
    [
        pytest.param("code", _config(code_users=(BOB,)), id="no-longer-uses-the-agent"),
        pytest.param("team", _config(team_managers=()), id="no-longer-manages-shared-keys"),
    ],
)
async def test_revoked_permission_gets_403_and_stores_nothing(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    agent: str,
    revised: Config,
) -> None:
    """The route checks the config it serves now; a decline still ends the request."""
    request = ask(agent)
    room.serve(revised)

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert (response.status_code, response.json()) == (403, {"detail": CANNOT_SET})
    assert _stored(room, request) is None
    assert not request.outcome.done()
    assert (await _answer(room, ALICE, request.request_id, {"decline": True})).status_code == 204
    assert request.outcome.result() == "declined"


@pytest.mark.asyncio
async def test_a_missing_key_scope_does_not_block_an_overlapping_decline(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
) -> None:
    """Losing access to the agent refuses a key without blocking the requester's decline."""
    request = ask()
    room.serve(_config(code_users=(BOB,)))

    refused, declined = await asyncio.gather(
        _answer(room, ALICE, request.request_id, {"secret": SECRET}),
        _answer(room, ALICE, request.request_id, {"decline": True}),
    )

    assert (refused.status_code, refused.json()) == (403, {"detail": CANNOT_SET})
    assert declined.status_code == 204
    assert request.outcome.result() == "declined"
    assert _stored(room, request) is None


@pytest.mark.asyncio
async def test_a_card_for_a_scope_its_agent_left_takes_no_key(
    tmp_path: Path,
    ask: Callable[..., PendingSecretRequest],
) -> None:
    """Alice may set her personal keys now, but the card was for the global ones, which another agent still uses."""

    def config(old: dict[str, object]) -> Config:
        """``old`` and ``other``, two agents without a worker scope for Alice and Bob; Bob manages ``other``'s keys."""
        agent = {"tools": TOOLS, "include_default_tools": False, "access": {"users": [ALICE, BOB]}}
        return Config(
            egress_broker={"services": {"github": GITHUB}},
            agents={
                "old": AgentConfig.model_validate({**agent, "display_name": "Old", **old}),
                "other": AgentConfig.model_validate({**agent, "display_name": "Other", "credential_managers": [BOB]}),
            },
        )

    room = _answering_room(tmp_path, config({"credential_managers": [ALICE]}))
    manager = get_runtime_credentials_manager(room.paths)
    save_secret(manager, None, "github", "bobs-global-key")
    request = ask("old")
    room.serve(config({"worker_scope": "user_agent"}))

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert (response.status_code, response.json()) == (404, {"detail": NOT_ACTIVE})
    assert request.outcome.result() == "expired"
    assert load_secret(manager, None, "github") == "bobs-global-key"
    assert load_secret(manager, worker_target(ALICE, "old", scope="user_agent"), "github") is None
    assert (await _answer(room, ALICE, request.request_id, {"secret": SECRET})).status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "services",
    [
        pytest.param({}, id="deleted"),
        pytest.param({"github": {**GITHUB, "admin_key": True}}, id="admin-key"),
        pytest.param(
            {
                "github": {
                    **GITHUB,
                    "github_app": {"credentials_service": "acme_app", "repositories": {"acme/api": "read"}},
                },
            },
            id="keyless",
        ),
        pytest.param({"github": {**GITHUB, "agents": ["team"]}}, id="agent-excluded"),
        pytest.param(
            {"github": {**GITHUB, "rules": [{"host": "api.other.test", "auth": {"type": "bearer"}}]}},
            id="hosts-changed",
        ),
    ],
)
async def test_a_card_for_a_service_that_changed_takes_no_key(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    services: dict[str, object],
) -> None:
    """The key would no longer go where the card said, so the request ends and the agent can ask again."""
    request = ask()
    room.serve(_config(services=services))

    with capture_logs() as logs:
        response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert (response.status_code, response.json()) == (404, {"detail": NOT_ACTIVE})
    assert request.outcome.result() == "expired"
    assert _stored(room, request) is None
    assert [entry["status"] for entry in logs if entry["event"] == "secret_request_answered"] == ["stale"]
    assert (await _answer(room, ALICE, request.request_id, {"decline": True})).status_code == 404


@pytest.mark.asyncio
async def test_a_turn_from_a_bridge_alias_asks_the_person(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn from Alice's bridge account posts a card for Alice herself, and her answer stores the key in her scope."""
    alias = "@telegram_alice:localhost"
    config = _config(aliases={ALICE: [alias]})
    room = _answering_room(tmp_path, config, MINDROOM_COMPUTER_ALLOWED_ORIGINS='["https://chat.example.org"]')
    monkeypatch.setattr(secret_request_cards, "homeserver_openid_binding", AsyncMock(return_value=True))
    bound = bind_runtime_paths(config, room.paths)
    client = make_matrix_client_mock(user_id=room.ids["code"])
    client.room_send.return_value = nio.RoomSendResponse("$card", ROOM)
    context = ToolRuntimeContext(
        agent_name="code",
        target=MessageTarget.resolve(room_id=ROOM, thread_id="$thread", reply_to_event_id="$request"),
        requester_id=alias,
        client=client,
        config=bound,
        runtime_paths=room.paths,
        plugins=config_plugins(bound, room.paths),
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
        agent_reply_memberships=AgentReplyMembershipIndex(),
    )
    tool = EgressCredentialsTools(runtime_paths=room.paths, worker_target=worker_target(alias, scope="user_agent"))

    with tool_runtime_context(context):
        task = asyncio.create_task(tool.request_secret("github", "to open the pull request"))
    while not client.room_send.await_count and not task.done():  # noqa: ASYNC110 - the tool sends from its own task
        await asyncio.sleep(0)
    card = client.room_send.await_args_list[0].kwargs["content"][SECRET_REQUEST_CONTENT_KEY]
    response = await _answer(room, ALICE, card["request_id"], {"secret": SECRET})
    result = json.loads(await task)

    assert card["requester_id"] == ALICE
    assert response.status_code == 204
    assert result["status"] == "saved"
    manager = get_runtime_credentials_manager(room.paths)
    assert load_secret(manager, worker_target(ALICE, scope="user_agent"), "github") == SECRET
    assert load_secret(manager, worker_target(alias, scope="user_agent"), "github") is None


@pytest.mark.asyncio
async def test_invalid_secret_gets_422_and_stays_pending(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
) -> None:
    """A value the key store refuses is answered with its reason, never the value, and Alice can try again."""
    request = ask()

    response = await _answer(room, ALICE, request.request_id, {"secret": "a\nb"})

    assert (response.status_code, response.json()) == (
        422,
        {"detail": "Secret contains invalid control character (ord 10)"},
    )
    assert "a\nb" not in response.text
    assert "a\\nb" not in response.text
    assert not request.outcome.done()
    assert (await _answer(room, ALICE, request.request_id, {"secret": SECRET})).status_code == 204
    assert request.outcome.result() == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"secret": SECRET, "decline": True},
        {},
        {"decline": False},
        {"secret": SECRET, "note": "extra"},
    ],
    ids=["both", "neither", "decline-false", "extra-field"],
)
async def test_body_needs_exactly_one_of_secret_or_decline(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    body: dict[str, object],
) -> None:
    """Any other body is a 422 that repeats no value and leaves the request pending."""
    request = ask()

    response = await _answer(room, ALICE, request.request_id, body)

    assert response.status_code == 422
    assert SECRET not in response.text
    assert not request.outcome.done()
    assert _stored(room, request) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "status"), [(SECRET, 204), (f"{SECRET}\x7f", 422)], ids=["saved", "refused"])
async def test_value_never_logged(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    value: str,
    status: int,
) -> None:
    """The answer logs one line naming the request, never the value, whether it was saved or refused."""
    request = ask()

    with capture_logs() as logs:
        response = await _answer(room, ALICE, request.request_id, {"secret": value})

    assert response.status_code == status
    assert [entry for entry in logs if SECRET in repr(entry)] == []
    answered = [entry for entry in logs if entry["event"] == "secret_request_answered"]
    assert answered == [
        {
            "event": "secret_request_answered",
            "log_level": "info",
            "request_id": request.request_id,
            "agent": "code",
            "service": "github",
            "status": "saved" if status == 204 else "invalid",
            "user_id": ALICE,
        },
    ]


ACME: dict[str, object] = {
    "display_name": "Acme",
    "rules": [{"host": "api.acme.test", "path_prefix": "/v1/", "auth": {"type": "bearer"}}],
}


def _own_services(room: _Room, request: PendingSecretRequest) -> dict[str, EgressService]:
    return load_user_services(get_runtime_credentials_manager(room.paths), request.target.worker_target)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", ["code", "team"])
async def test_saving_a_proposed_service_adds_it_with_the_key(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    agent: str,
) -> None:
    """Save adds the service the card proposed to the agent's scope, as one of the user's own, and stores its key."""
    request = ask(agent, new_service=ACME)

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert response.status_code == 204
    assert request.outcome.result() == "saved"
    services = _own_services(room, request)
    assert {name: service.authored_model_dump() for name, service in services.items()} == {
        "acme": {**ACME, "oauth_provider": None},
    }
    manager = get_runtime_credentials_manager(room.paths)
    assert load_secret(manager, request.target.worker_target, "acme") == SECRET


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["config-took-the-name", "own-service-took-the-name", "hosts-now-denied"])
async def test_a_proposed_service_the_config_served_now_refuses_expires(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    change: str,
) -> None:
    """The proposal is checked again against the config served now; a refusal ends the request and adds nothing."""
    request = ask(new_service=ACME)
    manager = get_runtime_credentials_manager(room.paths)
    mine = EgressService.model_validate({"rules": [{"host": "api.mine.test", "auth": {"type": "bearer"}}]})
    if change == "config-took-the-name":
        room.serve(_config(services={"github": GITHUB, "acme": GITHUB}))
    elif change == "own-service-took-the-name":
        save_user_service(manager, request.target.worker_target, "acme", mine, config_services={}, oauth_providers=())
    else:
        config = _config()
        broker = config.egress_broker.model_copy(update={"unmatched_hosts": "deny"})
        room.serve(config.model_copy(update={"egress_broker": broker}))

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert (response.status_code, response.json()) == (404, {"detail": NOT_ACTIVE})
    assert request.outcome.result() == "expired"
    own = _own_services(room, request)
    assert own == ({"acme": mine} if change == "own-service-took-the-name" else {})
    assert load_secret(manager, request.target.worker_target, "acme") is None


@pytest.mark.asyncio
async def test_a_proposed_service_that_is_not_the_one_the_card_showed_takes_no_key(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole definition must be the card's, not only its hosts; otherwise the added service is taken back."""
    request = ask(new_service=ACME)
    other_path = EgressService.model_validate({"rules": [{"host": "api.acme.test", "auth": {"type": "bearer"}}]})
    monkeypatch.setattr(secret_requests, "agent_services", lambda *_args, **_kwargs: {"acme": other_path})

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert (response.status_code, request.outcome.result()) == (404, "expired")
    assert _own_services(room, request) == {}
    assert load_secret(get_runtime_credentials_manager(room.paths), request.target.worker_target, "acme") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prior", "fail_initial_read"),
    [("absent", True), ("absent", False), ("saved-sibling", False), ("seeded-sibling", False)],
    ids=["initial-read", "verify-absent", "verify-saved-sibling", "verify-seeded-sibling"],
)
async def test_a_proposed_service_answer_can_retry_an_unavailable_store(
    tmp_path: Path,
    ask: Callable[..., PendingSecretRequest],
    monkeypatch: pytest.MonkeyPatch,
    prior: str,
    *,
    fail_initial_read: bool,
) -> None:
    """An unreadable services document must not strand a partly saved proposal or consume its card."""
    config, agent, runtime_env = _config(), "code", {}
    sibling = EgressService.model_validate({"rules": [{"host": "api.sibling.test", "auth": {"type": "bearer"}}]})
    if prior == "seeded-sibling":
        agent = "old"
        config.agents[agent] = AgentConfig(
            display_name="Old",
            tools=TOOLS,
            include_default_tools=False,
            credential_managers=[ALICE],
            access=ResponderAccessConfig(users=[ALICE]),
        )
        runtime_env["MINDROOM_CREDENTIAL_SEEDS_JSON"] = json.dumps(
            {
                "service": "egress__services",
                "credentials": {"services": {"value": {"sibling": sibling.authored_model_dump()}}},
            },
        )
    room = _answering_room(tmp_path, config, **runtime_env)
    request = ask(agent, new_service=ACME)
    manager, target = get_runtime_credentials_manager(room.paths), request.target.worker_target
    if prior == "saved-sibling":
        save_user_service(manager, target, "sibling", sibling, config_services={}, oauth_providers=())
    document = scoped_credentials_path("egress__services", credentials_manager=manager, worker_target=target)
    before = document.read_bytes() if document.is_file() else None
    original_services = {} if prior == "absent" else {"sibling": sibling}
    assert _own_services(room, request) == original_services
    cached = agent_services(config, manager, target)
    read, publish = credential_storage._read_credentials_payload, credential_storage._atomic_write_private_file
    proposed_written = False

    def stop_reading(path: Path) -> bytes | None:
        if path == document and (fail_initial_read or proposed_written):
            msg = "internal-store-detail"
            raise OSError(errno.EIO, msg, path)
        return read(path)

    def publish_proposal(path: Path, payload: bytes) -> None:
        nonlocal proposed_written
        publish(path, payload)
        if path == document:
            proposed_written = True

    with monkeypatch.context() as failing:
        failing.setattr(credential_storage, "_read_credentials_payload", stop_reading)
        failing.setattr(credential_storage, "_atomic_write_private_file", publish_proposal)
        failed = await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert proposed_written is not fail_initial_read
    assert failed.status_code == 503, failed.text
    assert "internal-store-detail" not in failed.text
    assert not request.outcome.done()
    assert (document.read_bytes() if document.is_file() else None) == before
    assert _own_services(room, request) == original_services
    assert agent_services(config, manager, target) == cached
    assert load_secret(manager, target, "acme") is None
    assert (await _answer(room, ALICE, request.request_id, {"secret": SECRET})).status_code == 204
    assert request.outcome.result() == "saved"
    assert set(_own_services(room, request)) == {*original_services, "acme"}
    assert load_secret(manager, target, "acme") == SECRET


@pytest.mark.asyncio
async def test_a_key_that_fails_to_save_takes_the_proposed_service_back(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No service without its key stays behind, and the request stays pending for another try."""
    request = ask(new_service=ACME)

    def failing_save(*_args: object, **_kwargs: object) -> None:
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(secret_requests, "save_secret", failing_save)
    with pytest.raises(OSError, match="disk full"):
        await _answer(room, ALICE, request.request_id, {"secret": SECRET})

    assert _own_services(room, request) == {}
    assert not request.outcome.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"decline": True}, {"secret": "a\nb"}], ids=["decline", "invalid-key"])
async def test_a_decline_or_a_refused_key_adds_no_proposed_service(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    body: dict[str, object],
) -> None:
    """Only a saved key adds the service; a refused value leaves the request pending."""
    request = ask(new_service=ACME)

    response = await _answer(room, ALICE, request.request_id, body)

    assert response.status_code == (204 if "decline" in body else 422)
    assert _own_services(room, request) == {}
    assert load_secret(get_runtime_credentials_manager(room.paths), request.target.worker_target, "acme") is None


TEMPORARY = "open-sesame-123"
HOLDER = _SecretHolder(agent_name="code", room_id=ROOM, thread_id="$thread", requester_id=ALICE)


@pytest.fixture
def given(monkeypatch: pytest.MonkeyPatch) -> _TemporarySecrets:
    """A store of temporary secrets of this test's own."""
    store = _TemporarySecrets()
    monkeypatch.setattr(secret_request_store, "_TEMPORARY_SECRETS", store)
    return store


@pytest.fixture
def ask_temporary() -> Iterator[Callable[..., PendingSecretRequest]]:
    """Register Alice's requests for the variable ``SUDO_PASSWORD`` of her conversation with ``code``."""
    registry = secret_request_registry()
    registered: list[str] = []

    def ask(asking_device: MatrixDeviceAddress | None = None) -> PendingSecretRequest:
        request = registry.register(
            room_id=ROOM,
            requester_id=ALICE,
            agent_name="code",
            asking_device=asking_device,
            target=TemporaryTarget(name="SUDO_PASSWORD", holder=HOLDER),
            now=time.time(),
        )
        registered.append(request.request_id)
        return request

    yield ask
    for request_id in registered:
        registry.discard(request_id)


def _given(room: _Room, store: _TemporarySecrets) -> dict[str, str]:
    return store.values(HOLDER, now=time.time(), storage_root=room.paths.storage_root)


def _secret_files(room: _Room) -> list[Path]:
    directory = room.paths.storage_root / "temporary_secrets"
    return sorted(directory.iterdir()) if directory.exists() else []


@pytest.mark.asyncio
async def test_a_temporary_answer_is_given_to_the_conversation(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
) -> None:
    """Without a keep the value stays in memory: the conversation's commands receive it and no file holds it."""
    request = ask_temporary()

    response = await _answer(room, ALICE, request.request_id, {"secret": TEMPORARY})

    assert response.status_code == 204
    assert (request.outcome.result(), request.kept) == ("saved", "memory")
    assert _given(room, given) == {"SUDO_PASSWORD": TEMPORARY}
    assert _secret_files(room) == []


@pytest.mark.asyncio
async def test_a_temporary_answer_kept_on_disk(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
) -> None:
    """The requester may keep the value on disk, in one private file."""
    request = ask_temporary()

    response = await _answer(room, ALICE, request.request_id, {"secret": TEMPORARY, "keep": "disk"})

    assert response.status_code == 204
    assert (request.outcome.result(), request.kept) == ("saved", "disk")
    assert _given(room, given) == {"SUDO_PASSWORD": TEMPORARY}
    (file,) = _secret_files(room)
    assert stat.S_IMODE(file.stat().st_mode) == 0o600


@pytest.mark.asyncio
async def test_only_the_requester_gives_a_temporary_secret(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
) -> None:
    """Another member of the room cannot put a value into Alice's conversation, and her card stays open."""
    request = ask_temporary()

    response = await _answer(room, BOB, request.request_id, {"secret": TEMPORARY})

    assert response.status_code == 403
    assert not request.outcome.done()
    assert _given(room, given) == {}
    assert (await _answer(room, ALICE, request.request_id, {"secret": TEMPORARY})).status_code == 204


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["a\x00b", "x" * (16 * 1024 + 1), "   "], ids=["control", "too-long", "blank"])
async def test_an_invalid_temporary_value_is_refused(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
    value: str,
) -> None:
    """A value a key could not have either is refused with the reason, never the value, and Alice can try again."""
    request = ask_temporary()

    response = await _answer(room, ALICE, request.request_id, {"secret": value, "keep": "disk"})

    assert response.status_code == 422
    assert value not in response.text
    assert not request.outcome.done()
    assert request.kept is None
    assert _given(room, given) == {}
    assert _secret_files(room) == []


@pytest.mark.asyncio
async def test_a_blank_temporary_answer_does_not_block_an_overlapping_answer(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
) -> None:
    """A synchronous value refusal cannot make an overlapping valid answer see an inactive card."""
    request = ask_temporary()

    with capture_logs() as logs:
        refused, saved = await asyncio.gather(
            _answer(room, ALICE, request.request_id, {"secret": "   ", "keep": "disk"}),
            _answer(room, ALICE, request.request_id, {"secret": TEMPORARY}),
        )

    assert (refused.status_code, refused.json()) == (422, {"detail": "Secret cannot be empty or whitespace"})
    assert saved.status_code == 204
    assert (request.outcome.result(), request.kept) == ("saved", "memory")
    assert _given(room, given) == {"SUDO_PASSWORD": TEMPORARY}
    assert _secret_files(room) == []
    assert [entry["status"] for entry in logs if entry["event"] == "secret_request_answered"] == ["invalid", "saved"]


@pytest.mark.asyncio
async def test_a_temporary_decline(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
) -> None:
    """A decline gives the conversation nothing."""
    request = ask_temporary()

    response = await _answer(room, ALICE, request.request_id, {"decline": True})

    assert response.status_code == 204
    assert (request.outcome.result(), request.kept) == ("declined", None)
    assert _given(room, given) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("keep", ["memory", "disk"])
async def test_keep_is_refused_for_a_key_request(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    keep: str,
) -> None:
    """A key is always stored as the agent's Agent Keys key, so its answer has no keep to choose."""
    request = ask()

    response = await _answer(room, ALICE, request.request_id, {"secret": SECRET, "keep": keep})

    assert response.status_code == 422
    assert SECRET not in response.text
    assert not request.outcome.done()
    assert _stored(room, request) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [{"decline": True, "keep": "disk"}, {"secret": TEMPORARY, "keep": "forever"}],
    ids=["decline-with-keep", "unknown-keep"],
)
async def test_keep_needs_a_secret_and_a_known_value(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,
    body: dict[str, object],
) -> None:
    """Any other use of ``keep`` is a 422 that repeats no value and leaves the request pending."""
    request = ask_temporary()

    response = await _answer(room, ALICE, request.request_id, body)

    assert response.status_code == 422
    assert TEMPORARY not in response.text
    assert not request.outcome.done()
    assert _given(room, given) == {}


@pytest.mark.asyncio
async def test_the_log_names_the_variable_not_the_value(
    room: _Room,
    ask_temporary: Callable[[], PendingSecretRequest],
    given: _TemporarySecrets,  # noqa: ARG001
) -> None:
    """The answer's log line names the variable in place of a service, and never the value."""
    request = ask_temporary()

    with capture_logs() as logs:
        response = await _answer(room, ALICE, request.request_id, {"secret": TEMPORARY, "keep": "disk"})

    assert response.status_code == 204
    assert [entry for entry in logs if TEMPORARY in repr(entry)] == []
    assert [entry for entry in logs if entry["event"] == "secret_request_answered"] == [
        {
            "event": "secret_request_answered",
            "log_level": "info",
            "request_id": request.request_id,
            "agent": "code",
            "variable": "SUDO_PASSWORD",
            "status": "saved",
            "user_id": ALICE,
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["key", "temporary"])
@pytest.mark.parametrize("action", ["save", "decline"])
async def test_olm_answer_is_bound_to_the_asking_user_and_device(
    room: _Room,
    ask: Callable[..., PendingSecretRequest],
    ask_temporary: Callable[..., PendingSecretRequest],
    given: _TemporarySecrets,
    kind: str,
    action: str,
) -> None:
    """Both card kinds can settle over inline Olm, but only on the client that posted the card."""
    ask_card = ask if kind == "key" else ask_temporary
    device = MatrixDeviceAddress(room.ids["code"], "ASKING")
    pending = ask_card(asking_device=device)
    no_device = ask_card()
    isolated = create_client_api_app(room.app)
    target = MatrixHttpTarget(isolated, EPOCH)
    bot = make_bot(target, room.paths, user=ALICE, bot_id=device.user_id)
    wrong_requester = make_bot(target, room.paths, user=BOB, bot_id=device.user_id)
    wrong_requester.client.device_id = device.device_id
    answer = {"secret": SECRET} if action == "save" else {"decline": True}
    url = f"/api/rooms/{quote(ROOM, safe='')}/secret-requests/"

    async def send(request_id: str, number: int, *, body: dict = answer, as_bob: bool = False) -> dict:
        receiver = wrong_requester if as_bob else bot
        reply_id = f"answer-{number}"
        await receiver.receive(
            {
                **POST_REQUEST,
                "path": url + request_id,
                "request_id": reply_id,
                "expires_at_ms": now_ms() + 30_000,
                "body_b64": base64.b64encode(json.dumps(body).encode()).decode(),
                "headers": {**POST_REQUEST["headers"], "x-mindroom-recipient-device": device.device_id},
            },
        )
        reply = receiver.reply()
        assert reply["request_id"] == reply_id
        assert "body_mxc" not in reply
        assert SECRET.encode() not in base64.b64decode(reply.get("body_b64", ""))
        return reply

    # A bearer and headers could reach the direct app, but cannot pass the isolated route's transport guard.
    token = client_session_store(room.app).create(ALICE).token
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=isolated), base_url="https://test") as client:
        assert (
            await client.post(url + pending.request_id, json=answer, headers={"Authorization": f"Bearer {token}"})
        ).status_code == 404
    assert (await send(pending.request_id, 1))["status"] == 404  # same user, different device
    bot.client.device_id = ""
    assert (await send(pending.request_id, 2))["status"] == 404  # missing trusted recipient
    bot.client.device_id, bot.client.user_id = device.device_id, room.ids["team"]
    assert (await send(pending.request_id, 3))["status"] == 404  # same device ID, different Matrix user
    bot.client.user_id = device.user_id
    assert (await send(no_device.request_id, 4))["status"] == 404  # no pin on the card
    assert (await send(pending.request_id, 5, as_bob=True))["status"] == 403
    assert (await send(pending.request_id, 6, body={"secret": SECRET, SECRET: True}))["status"] == 422
    assert (await send(pending.request_id, 7, body={"secret": f"{SECRET}\x7f"}))["status"] == 422
    assert not pending.claimed
    assert not pending.outcome.done()
    assert not no_device.outcome.done()

    with capture_logs() as logs:
        reply = await send(pending.request_id, 8)
    assert reply["status"] == 204
    assert "body_b64" not in reply
    assert SECRET not in repr(logs)
    assert (await send(pending.request_id, 9))["status"] == 404
    assert pending.outcome.result() == ("saved" if action == "save" else "declined")
    if kind == "key":
        assert _stored(room, pending) == (SECRET if action == "save" else None)
    else:
        assert _given(room, given) == ({"SUDO_PASSWORD": SECRET} if action == "save" else {})
        assert _secret_files(room) == []

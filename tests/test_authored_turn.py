"""A live authored turn shares the existing admission and final Matrix delivery owners."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_scope
from mindroom.dispatch_source import TRUSTED_INTERNAL_RELAY_SOURCE_KIND
from mindroom.hooks.registry import HookRegistry
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.plugin_api import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_TURN_AUTHORED,
    AuthoredReply,
    IsolatedCompletionError,
    hook,
    isolated_route,
)
from mindroom.providers.isolated import IsolatedHttpClient
from mindroom.reply_turn.locked_turn import LockedTurns
from mindroom.turn_origin import TurnIntent
from mindroom.turn_record import SourceDisposition
from mindroom.usage.stats import collect_admin_usage
from tests.bot_helpers import _hook_plugin, unique_room_send_responses
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.response_runner_helpers import _bot, _noop_typing, _plain_request, _target
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_response_payload_preparation import _preparation

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import httpx2

    from mindroom.bot import AgentBot
    from mindroom.plugin_api import AfterResponseContext, AuthoredTurnContext
    from mindroom.reply_turn.request import ResponseRequest


def _human_event(event_id: str, content: dict[str, object], *, room_id: str = "!room:localhost") -> nio.RoomMessageText:
    return nio.RoomMessageText.from_dict(
        {
            "type": "m.room.message",
            "room_id": room_id,
            "event_id": event_id,
            "sender": "@user:localhost",
            "origin_server_ts": time.time_ns() // 1_000_000 + 1,
            "content": {"msgtype": "m.text", "body": "A standalone help question", **content},
        },
    )


def _human_request(
    bot: AgentBot,
    *,
    thread_id: str | None = None,
    **extra_content: object,
) -> tuple[ResponseRequest, int]:
    request = _plain_request(_target(thread_id=thread_id))
    envelope = request.response_envelope
    request = replace(
        request,
        response_envelope=replace(envelope, origin=replace(envelope.origin, _human_authored=True)),
    )
    source = _human_event("$event", extra_content, room_id=request.room_id)
    assert bot.client is not None
    bot.client._send = AsyncMock(return_value=RawRoomEventResponse(source))
    return request, source.server_timestamp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handled", "routed", "mode", "thread_id"),
    [
        pytest.param(True, False, None, None, id="fixed"),
        pytest.param(False, False, None, None, id="generated"),
        pytest.param(True, True, None, None, id="routed"),
        pytest.param(True, False, "auto", None, id="chat-root"),
        pytest.param(True, False, "queue", "$thread", id="chat-thread-queue"),
        pytest.param(True, False, "steer", "$thread", id="chat-thread-steer"),
    ],
)
async def test_authored_turn_binds_to_the_acknowledged_final_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handled: bool,
    routed: bool,
    mode: str | None,
    thread_id: str | None,
) -> None:
    """A fixed answer skips the normal model, while either answer exposes its real Matrix event."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    content: dict[str, object] = {}
    if mode is not None:
        content = {"io.mindroom.mid_turn": mode, "m.mentions": {"user_ids": [bot.matrix_id.full_id]}}
    if thread_id is not None:
        content["m.relates_to"] = {
            "rel_type": "m.thread",
            "event_id": thread_id,
            "is_falling_back": True,
            "m.in_reply_to": {"event_id": thread_id},
        }
    request, timestamp = _human_request(bot, thread_id=thread_id, **content)
    if routed:
        steward_text = "The steward's distinct prompt"
        origin = replace(
            request.response_envelope.origin,
            intent=TurnIntent.ROUTER_HANDOFF,
            _human_authored=False,
            source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            transport_sender_id="@steward:localhost",
        )
        envelope = replace(request.response_envelope, origin=origin, body=steward_text, source_event_id="$route")
        preparation = _preparation(_target(), prompt=steward_text)
        request = replace(
            request,
            response_envelope=envelope,
            sources=replace(
                request.sources,
                pending_event_ids=("$route",),
                logical_source_event_ids=("$route",),
                discovery_event_ids=("$event",),
            ),
            prompt=steward_text,
            prompt_source_event_ids=("$event",),
            payload_preparation=replace(
                preparation,
                dispatch=replace(preparation.dispatch, envelope=envelope),
                human_route=True,
                authored_route_sender="@user:localhost",
            ),
        )
    model = ScriptedModel([answer("Normal answer")])
    install_model_providers(monkeypatch, {"default": model})
    admitted: list[AuthoredTurnContext] = []
    delivered: list[AfterResponseContext] = []

    @hook(EVENT_TURN_AUTHORED, agents=["general"], rooms=[request.room_id])
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply | None:
        admitted.append(ctx)
        assert await ctx.turn.source_is_current()
        return AuthoredReply("Public acknowledgement") if handled else None

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        delivered.append(ctx)
        assert ctx.authored_turn is not None
        assert await ctx.authored_turn.source_is_current()

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        await runner.generate_response(request)

    [seen] = admitted
    [final] = delivered
    assert final.authored_turn is seen.turn
    assert final.turn_id == seen.turn.turn_id == request.turn_id
    assert seen.turn.source_event_id == "$event"
    assert seen.turn.author_id == "@user:localhost"
    assert seen.turn.server_timestamp_ms == timestamp
    assert seen.turn.revision == (0, "$event")
    assert seen.turn.thread_id == thread_id
    assert seen.turn.text == "A standalone help question"
    assert seen.turn.model_name == "default"
    assert final.result.response_text == ("Public acknowledgement" if handled else "Normal answer")
    assert final.result.response_event_id == "$sent1"
    assert final.result.response_event_revision_id == "$sent2"
    assert len(model.requests) == (0 if handled else 1)
    assert not await seen.turn.source_is_current()


def _unproven_request(request: ResponseRequest, case: str) -> ResponseRequest:
    origin = request.response_envelope.origin
    match case:
        case "automated":
            origin = replace(origin, automation_origin="fixture")
        case "delegated":
            origin = replace(origin, acts_for_requester=True)
        case "edited":
            origin = replace(origin, source_kind="edit")
        case "goal":
            request = replace(request, disposition=SourceDisposition.GOAL_USAGE)
        case "mixed":
            request = replace(request, sources=replace(request.sources, logical_source_event_ids=("$other", "$event")))
        case "relayed":
            origin = replace(origin, intent=TurnIntent.ROUTER_HANDOFF, source_kind="trusted_internal_relay")
        case "rerun":
            request = replace(request, rerun_of_event_id="$previous")
    return replace(request, response_envelope=replace(request.response_envelope, origin=origin))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "automated",
        "delegated",
        "edited",
        "extra-field",
        "forwarded",
        "goal",
        "malformed-relation",
        "mixed",
        "non-string-mode",
        "recovery",
        "relayed",
        "rerun",
        "team",
        "unknown-mode",
    ],
)
async def test_unproven_turns_cannot_offer_a_fixed_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Never let the authored hook create effects from ordinary but ineligible sources."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    rejected_content: dict[str, dict[str, object]] = {
        "forwarded": {"m.forwarded": "$elsewhere"},
        "extra-field": {"io.mindroom.mid_turn": "auto", "io.example.unknown": True},
        "malformed-relation": {"io.mindroom.mid_turn": "auto", "m.relates_to": {"rel_type": []}},
        "unknown-mode": {"io.mindroom.mid_turn": "unknown"},
        "non-string-mode": {"io.mindroom.mid_turn": {"mode": "auto"}},
    }
    request, _ = _human_request(bot, **rejected_content.get(case, {}))
    request = _unproven_request(request, case)
    offered: list[AuthoredTurnContext] = []
    delivered: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx)
        return AuthoredReply("Unexpected")

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        delivered.append(ctx.result.response_text)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer("Normal answer")])})
    with (
        patch_response_runner_module(typing_indicator=_noop_typing, should_use_streaming=AsyncMock(return_value=False)),
        turn_dispatch_recovery_scope(active=case == "recovery"),
    ):
        if case == "team":
            await runner.generate_team_response_helper(request, member_names=("general",), team_mode="collaborate")
        else:
            await runner.generate_response(request)
    assert not offered
    if case == "malformed-relation":
        assert delivered == ["Normal answer"]


def _chat_stream(model: str) -> str:
    chunk = {
        "id": "completion",
        "object": "chat.completion.chunk",
        "model": model,
        "created": 1,
        "choices": [{"index": 0, "delta": {"content": "Isolated answer"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "success",
        "error",
        "redirect",
        "changed_endpoint",
        "revoked",
        "changed_source",
        "relations_unavailable",
        "policy",
        "reload",
        "cancel",
        "plugin_revoked",
        "plugin_error",
        "plugin_cancel",
        "budget",
    ],
)
async def test_isolated_completion_wire(  # noqa: C901, PLR0915 - one wire flow, including dispatch-time races
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """A real SDK request never falls through to retries, redirects, history or the normal agent provider."""
    caplog.set_level(logging.DEBUG)
    sentinel = "isolated-body-sentinel-492"
    received: list[dict[str, object]] = []
    active_hook: asyncio.Task[object] | None = None
    cancelled = False

    async def wire(req: web.Request) -> web.Response:
        received.append(await req.json())
        if case == "cancel":
            assert active_hook is not None
            active_hook.cancel()
        if case == "error":
            return web.json_response({"error": {"message": sentinel}}, status=503)
        if case == "redirect":
            return web.Response(status=307, headers={"Location": "/v1/other"})
        return web.Response(text=_chat_stream("fixture"), content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/{tail:.*}", wire)
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    request, _ = _human_request(bot)
    config = runner.deps.runtime.config
    config.debug.log_llm_requests = True
    model = ScriptedModel([answer("Unexpected fallback")])
    install_model_providers(monkeypatch, {"default": model})
    successes: list[str] = []
    refused: list[IsolatedCompletionError] = []

    send = IsolatedHttpClient.send
    authorized = runner.locked.request_remains_authorized
    revoked = False
    plugin_consent = True
    edit_seen = False

    async def replacements(*_args: object, **_kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
        if edit_seen:
            if case == "relations_unavailable":
                raise nio.RemoteProtocolError
            yield _human_event(
                "$edit",
                {
                    "body": "* Edited question",
                    "m.new_content": {"msgtype": "m.text", "body": "Edited question"},
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$event"},
                },
            )

    assert bot.client is not None
    bot.client.room_get_event_relations = replacements

    async def live_authorized(
        _owner: LockedTurns,
        checked: ResponseRequest,
        *,
        reply_entity_names: tuple[str, ...] = (),
    ) -> bool:
        return not revoked and await authorized(checked, reply_entity_names=reply_entity_names)

    monkeypatch.setattr(LockedTurns, "request_remains_authorized", live_authorized)

    async def change_at_dispatch(client: IsolatedHttpClient, req: httpx2.Request, *, stream: bool) -> httpx2.Response:
        nonlocal revoked, plugin_consent, edit_seen
        if case == "changed_endpoint":
            config.models["default"].extra_kwargs = {"base_url": "http://127.0.0.1:1/v1"}
        if case == "revoked":
            revoked = True
        if case in {"changed_source", "relations_unavailable"}:
            edit_seen = True
        if case in {"plugin_revoked", "plugin_error"}:
            plugin_consent = False
        if case == "reload":
            bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([])
        return await send(client, req, stream=stream)

    monkeypatch.setattr(IsolatedHttpClient, "send", change_at_dispatch)

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        nonlocal active_hook, cancelled
        active_hook = asyncio.current_task()
        assert route is not None
        assert ctx.turn.model_route() == route
        assert route.endpoint == f"{endpoint}/chat/completions"

        async def authorize() -> bool:
            if case == "plugin_cancel":
                raise asyncio.CancelledError
            if not plugin_consent and case == "plugin_error":
                raise RuntimeError(sentinel)
            return plugin_consent

        if case in {"plugin_revoked", "plugin_error"}:
            assert await authorize()
        try:
            completion = await ctx.turn.complete(
                sentinel,
                route=route,
                authorize=authorize,
                instructions=("Translate this text",),
            )
            successes.append(completion)
            if case == "budget":
                successes.append(await ctx.turn.complete(sentinel, route=route, authorize=authorize))
        except IsolatedCompletionError as error:
            refused.append(error)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return AuthoredReply("Public acknowledgement")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    async with TestServer(app) as server:
        endpoint = str(server.make_url("/v1"))
        config.models["default"] = ModelConfig(
            provider="llama_cpp",
            id="fixture",
            extra_kwargs={"base_url": "http://127.0.0.1:1/v1", "client_params": {"base_url": endpoint}},
            fallbacks=["fallback"],
        )
        config.models["fallback"] = ModelConfig(provider="llama_cpp", id="other", extra_kwargs={"base_url": endpoint})
        if case == "budget":
            config.models["default"].pricing = ModelPricing(input=10, output=10)
            config.budgets = BudgetsConfig(fallback_model="fallback", monthly_limit_usd=0.0001)
            await bot.orchestrator.budgets._scan(requested=True)
        if case == "policy":
            config.ai_policy = AIPolicyConfig(default=["blocked"])
        route = isolated_route(config, runner.deps.runtime_paths, "default")
        with patch_response_runner_module(typing_indicator=_noop_typing):
            await runner.generate_response(request)

    assert successes == (["Isolated answer"] if case in {"success", "budget"} else [])
    assert cancelled is (case in {"cancel", "plugin_cancel"})
    assert len(refused) == (case not in {"success", "cancel", "plugin_cancel"})
    assert all(error.__context__ is None and sentinel not in str(error) for error in refused)
    if case in {"success", "redirect", "error", "cancel", "budget"}:
        [body] = received
        assert body["model"] == "fixture"
        assert "tools" not in body
        assert "previous_response_id" not in body
        assert body["messages"] == [
            {"role": "system", "content": "Translate this text"},
            {"role": "user", "content": sentinel},
        ]
    else:
        assert received == []
    assert model.requests == []
    if case == "success":
        usage = collect_admin_usage(config=config, runtime_paths=runner.deps.runtime_paths, include_requests=True)
        assert usage.totals.total_tokens == 13
        assert usage.session_count == 0
    assert sentinel not in caplog.text
    assert all(sentinel.encode() not in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file())


@pytest.mark.asyncio
async def test_openai_responses_wire_is_stateless(tmp_path: Path) -> None:
    """Use the actual Responses adapter over HTTP without provider replay state or authored storage preferences."""
    bot = _bot(tmp_path)
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    config = runner.deps.runtime.config
    request, _ = _human_request(bot)
    received: list[dict[str, object]] = []
    completions: list[str] = []

    async def wire(req: web.Request) -> web.Response:
        received.append(await req.json())
        response = {
            "id": "fixture-response",
            "status": "completed",
            "model": "fixture",
            "output": [
                {
                    "type": "message",
                    "id": "msg-fixture",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "Translated answer", "annotations": []},
                    ],
                },
            ],
        }
        frame = json.dumps({"type": "response.completed", "response": response})
        delta = json.dumps({"type": "response.output_text.delta", "delta": "Translated answer"})
        return web.Response(text=f"data: {delta}\n\ndata: {frame}\n\n", content_type="text/event-stream")

    @hook(EVENT_TURN_AUTHORED)
    async def authored(_ctx: AuthoredTurnContext) -> AuthoredReply:
        return AuthoredReply("Public answer")

    async def authorize() -> bool:
        return True

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        turn = ctx.authored_turn
        assert turn is not None
        route = turn.model_route()
        assert route is not None
        assert route.api == "responses"
        translated = await turn.complete(
            ctx.result.response_text,
            route=route,
            authorize=authorize,
            instructions=("Translate",),
        )
        completions.append(translated)

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored, after])])
    app = web.Application()
    app.router.add_post("/v1/responses", wire)
    async with TestServer(app) as server:
        config.models["default"] = ModelConfig(
            id="fixture",
            provider="openai",
            api="responses",
            api_key="fixture",
            extra_kwargs={
                "base_url": str(server.make_url("/v1")),
                "store": True,
            },
        )
        with patch_response_runner_module(typing_indicator=_noop_typing):
            await runner.generate_response(request)

    [body] = received
    assert body["store"] is False
    assert "tools" not in body
    assert "previous_response_id" not in body
    assert "Public answer" in json.dumps(body["input"])
    assert completions == ["Translated answer"]

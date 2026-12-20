"""OpenAI Responses wire coverage for the delivered authored-turn callback."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from mindroom.config.models import ModelConfig
from mindroom.hooks.registry import HookRegistry
from mindroom.plugin_api import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_TURN_AUTHORED,
    AuthoredReply,
    IsolatedCompletionError,
    hook,
)
from tests.bot_helpers import _hook_plugin, unique_room_send_responses
from tests.response_runner_helpers import _bot, _noop_typing
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_mocks import patch_response_runner_module
from tests.test_authored_turn import _human_request, _source_edit

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import nio

    from mindroom.plugin_api import AfterResponseContext, AuthoredTurnContext


@pytest.mark.asyncio
@pytest.mark.parametrize("revocation", [None, "edit", "requester"])
async def test_openai_responses_wire_is_stateless(  # noqa: C901, PLR0915 - one wire flow across the authorizer await
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    revocation: str | None,
) -> None:
    """An after-response call is stateless and refuses stale authority even after the reply has settled."""
    bot = _bot(tmp_path)
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    config = runner.deps.runtime.config
    request, _ = _human_request(bot)
    received: list[dict[str, object]] = []
    completions: list[str] = []
    refused: list[IsolatedCompletionError] = []
    authorizing, resume_authorizer = asyncio.Event(), asyncio.Event()

    async def replacements(*_args: object, **_kwargs: object) -> AsyncIterator[nio.RoomMessageText]:
        yield _source_edit()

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
        authorizing.set()
        await resume_authorizer.wait()
        return True

    @hook(EVENT_MESSAGE_AFTER_RESPONSE)
    async def after(ctx: AfterResponseContext) -> None:
        turn = ctx.authored_turn
        assert turn is not None
        route = turn.model_route()
        assert route is not None
        assert route.api == "responses"
        assert ctx.result.response_event_id == "$sent1"
        try:
            translated = await turn.complete(ctx.result.response_text, route=route, authorize=authorize)
        except IsolatedCompletionError as error:
            refused.append(error)
        else:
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
            async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
                tasks.create_task(runner.generate_response(request))
                await authorizing.wait()
                if revocation == "edit":
                    assert bot.client is not None
                    bot.client.room_get_event_relations = replacements
                elif revocation == "requester":
                    monkeypatch.setattr(runner.locked, "request_remains_authorized", AsyncMock(return_value=False))
                resume_authorizer.set()

    if revocation is not None:
        assert received == []
        assert completions == []
        assert len(refused) == 1
        return
    assert not refused
    [body] = received
    assert body["store"] is False
    assert "tools" not in body
    assert "previous_response_id" not in body
    assert "Public answer" in json.dumps(body["input"])
    assert completions == ["Translated answer"]

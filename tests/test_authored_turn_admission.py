"""Ingress and routing tests for the admitted authored-turn hook."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import nio
import pytest

from mindroom import plugin_api
from mindroom.config.cold_cache import ColdCacheConfig
from mindroom.config.models import ModelConfig
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_active
from mindroom.event_journal.models import (
    EventClass,
    EventKind,
    IngestionBatchAdmission,
    IngestionRecordAdmission,
    IngestionRecordDisposition,
)
from mindroom.hooks.registry import HookRegistry
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.plugin_api import EVENT_TURN_AUTHORED, AuthoredReply, hook
from tests.bot_helpers import _hook_plugin, unique_room_send_responses
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.response_runner_helpers import _bot, _config, _noop_typing
from tests.runtime_fixture_helpers import runtime_paths_for
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import drain_coalescing
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.test_authored_turn import _human_event, _human_request, _live_request

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.plugin_api import AuthoredTurnContext


@pytest.mark.asyncio
async def test_journal_offers_only_the_first_live_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dispatch a live event, its redelivery, and pending journal work without a live admission."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    room = nio.MatrixRoom("!room:localhost", bot.matrix_id.full_id)
    bot.client.rooms = {room.room_id: room}
    mentions = {"m.mentions": {"user_ids": [room.own_user_id]}}
    fresh = _human_event("$fresh", mentions)
    pending = _human_event("$pending", mentions)
    restarted = _human_event("$restarted", mentions)
    bot.client._send = AsyncMock(return_value=RawRoomEventResponse(fresh))
    model = ScriptedModel([answer("Ordinary answer to the replay"), answer("Ordinary answer after restart")])
    install_model_providers(monkeypatch, {"default": model})
    offered: list[str] = []
    recovering: list[bool] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx.turn.source_event_id)
        recovering.append(turn_dispatch_recovery_active())
        return AuthoredReply("Public reply")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    journal = bot._journal_dispatcher
    principal = bot.journal_principal()
    generation, stream_id = uuid4(), uuid4()
    await principal.load_or_create_ingestion_consumer(new_generation=generation)
    await principal.bind_ingestion_stream(generation=generation, stream_id=stream_id)

    async def ingest(event: nio.RoomMessageText, sequence: int, live_generation: str | None) -> None:
        admission = IngestionRecordAdmission(
            IngestionRecordDisposition.SEMANTIC_EVENT,
            event=_inbound_event(room.room_id, event, EventKind.MESSAGE, EventClass.ACTIONABLE),
            live_turn_generation=live_generation,
            projected=_projected_event(room.room_id, event, EventKind.MESSAGE, self_sender=room.own_user_id),
        )
        await principal.admit_ingestion_batch(IngestionBatchAdmission(stream_id, sequence, (admission,)))
        # Draining can start immediately when the receipt commits, before any after-admission callback.
        journal.wake()

    await ingest(fresh, 1, journal.runtime_generation)
    with patch_response_runner_module(
        typing_indicator=_noop_typing,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        assert await journal.drain_once() == 1
        await drain_coalescing(bot)
        assert offered == [fresh.event_id]
        await ingest(fresh, 2, journal.runtime_generation)
        assert await journal.drain_once() == 0
        bot.client._send = AsyncMock(return_value=RawRoomEventResponse(pending))
        await ingest(pending, 3, None)
        assert await journal.drain_once() == 1
        await drain_coalescing(bot)
        bot.client._send = AsyncMock(return_value=RawRoomEventResponse(restarted))
        await ingest(restarted, 4, "earlier-runtime-generation")
        assert await journal.drain_once() == 1
        await drain_coalescing(bot)
    assert offered == [fresh.event_id]
    assert len(model.requests) == 2
    assert recovering == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("html", "body", "mentioned", "offers"),
    [
        pytest.param(
            '<p><a href="https://matrix.to/#/@mindroom_general:localhost">@General</a>\u00a0!approve</p>',
            "@General\u00a0!approve",
            "@mindroom_general:localhost",
            True,
            id="nbsp-mention",
        ),
        pytest.param(
            '<p><a href="https://matrix.to/#/@mindroom_general:localhost">@General</a> !approve</p>',
            "@General !approve",
            "@mindroom_general:localhost",
            True,
            id="stock-mention",
        ),
        pytest.param(
            '<p><a href="https://matrix.to/#/@mindroom_general:localhost">@General</a>  !approve</p>',
            "@General  !approve",
            "@mindroom_general:localhost",
            False,
            id="collapsed-pill-space",
        ),
        pytest.param("<p><strong>!approve</strong></p>", "!approve", None, True, id="lossless-emphasis"),
        pytest.param("<code>!approve</code>", "!approve", None, False, id="code"),
        pytest.param('<a href="https://example.org">!approve</a>', "!approve", None, False, id="unrelated-link"),
        pytest.param(
            '<a href="https://matrix.to/#/@other:localhost">@General</a>\u00a0!approve',
            "@General\u00a0!approve",
            "@mindroom_general:localhost",
            False,
            id="wrong-pill",
        ),
        pytest.param(
            '<a href="https://matrix.to/#/@mindroom_general:localhost">@General</a>\u00a0!approve',
            "@General\u00a0!approve",
            "@other:localhost",
            False,
            id="wrong-structured-id",
        ),
        pytest.param("<blockquote>!approve</blockquote>", "!approve", None, False, id="quoted"),
        pytest.param("<s>!approve</s>", "!approve", None, False, id="strike"),
        pytest.param("<span data-mx-spoiler>!approve</span>", "!approve", None, False, id="spoiler"),
        pytest.param("<p>!approve\nnow</p>", "!approve\nnow", None, False, id="collapsed-whitespace"),
        pytest.param("<p>!approve<br>\nnow</p>", "!approve\nnow", None, True, id="explicit-line-break"),
        pytest.param("<p>!cancel</p>", "!approve", None, False, id="divergent"),
        pytest.param("<strong>!approve", "!approve", None, False, id="unbalanced"),
        pytest.param('<strong style="display:none">!approve</strong>', "!approve", None, False, id="unsafe"),
    ],
)
async def test_rich_authority_matches_the_original_plain_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    html: str,
    body: str,
    mentioned: str | None,
    *,
    offers: bool,
) -> None:
    """The stock leading pill has a structured responder ID; other links and hidden text are not authority."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    model = ScriptedModel([answer("Ordinary")])
    install_model_providers(monkeypatch, {"default": model})
    content = {"m.mentions": {"user_ids": [mentioned]}} if mentioned else {}
    request, _ = _human_request(bot, body=body, format="org.matrix.custom.html", formatted_body=html, **content)
    seen: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        if await ctx.turn.source_is_current():
            seen.append(ctx.turn.text)
        return AuthoredReply("Approved")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert seen == ([body] if offers else [])
    assert len(model.requests) == int(not offers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mentions", "expected"),
    [
        pytest.param({"user_ids": ["@mindroom_general:localhost"]}, ("@mindroom_general:localhost",), id="responder"),
        pytest.param({"user_ids": ["@other:localhost"]}, ("@other:localhost",), id="other-user"),
        pytest.param(
            {"user_ids": ["@other:localhost", "@mindroom_general:localhost"]},
            ("@other:localhost", "@mindroom_general:localhost"),
            id="multiple",
        ),
        pytest.param({"user_ids": ["@other:localhost", "@other:localhost"]}, None, id="duplicate"),
        pytest.param({"user_ids": ["@other:localhost"], "room": True}, None, id="room-wide"),
        pytest.param({"user_ids": ["@other:localhost"], "room": 0}, None, id="malformed-room"),
        pytest.param({"user_ids": ["@other:localhost"], "room": False}, ("@other:localhost",), id="not-room-wide"),
        pytest.param({"user_ids": ["@other:localhost", "@display name:localhost"]}, None, id="malformed-id"),
        pytest.param({"user_ids": ["@other:localhost", "@missing-domain"]}, None, id="missing-domain"),
        pytest.param({"user_ids": "@other:localhost"}, None, id="not-an-array"),
        pytest.param(None, None, id="no-structured-mentions"),
    ],
)
async def test_authored_turn_uses_only_verified_structured_mentions(
    tmp_path: Path,
    mentions: object,
    expected: tuple[str, ...] | None,
) -> None:
    """The exact structured IDs are distinct from the turn's display prefix and responder."""
    bot = _bot(tmp_path)
    unique_room_send_responses(bot.client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    content = {} if mentions is None else {"m.mentions": mentions}
    request, _ = _human_request(bot, body="@General Question", **content)
    observed: list[tuple[str, tuple[str, ...] | None]] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        observed.append((ctx.turn.text, ctx.turn.mention_user_ids))
        return AuthoredReply("Fixed answer")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert observed == [("@General Question", expected)]


@pytest.mark.asyncio
@pytest.mark.parametrize("rich", [False, True])
async def test_authored_turn_rechecks_structured_mentions_and_rich_authority(tmp_path: Path, *, rich: bool) -> None:
    """Changing only the structured mentions or rich body invalidates the source on recheck."""
    bot = _bot(tmp_path)
    assert bot.client is not None
    client = bot.client
    unique_room_send_responses(client)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    if rich:
        content = {"format": "org.matrix.custom.html", "body": "!approve", "formatted_body": "<b>!approve</b>"}
        request, timestamp = _human_request(bot, **content)
        changed = _human_event("$event", {**content, "formatted_body": "<code>!approve</code>"})
    else:
        request, timestamp = _human_request(bot, **{"m.mentions": {"user_ids": ["@other:localhost"]}})
        changed = _human_event("$event", {"m.mentions": {"user_ids": [bot.matrix_id.full_id]}})
    changed.source["origin_server_ts"] = timestamp
    changed.server_timestamp = timestamp
    checks: list[bool] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        checks.append(await ctx.turn.source_is_current())
        client._send = AsyncMock(return_value=RawRoomEventResponse(changed))
        checks.append(await ctx.turn.source_is_current())
        return AuthoredReply("Must not be published")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    with _live_request(request), patch_response_runner_module(typing_indicator=_noop_typing):
        await runner.generate_response(request)

    assert checks == [True, False]


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_model", [True, False])
async def test_authored_turn_never_runs_after_cold_cache_judging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    explicit_model: bool,
) -> None:
    """A known model can settle a fixed answer, but a model-assisted route never offers the hook."""
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    unique_room_send_responses(bot.client)
    request, _ = _human_request(bot, thread_id="$event")
    request = replace(request, scheduled_model="default" if explicit_model else None)
    config = runner.deps.runtime.config
    config.models["cheap"] = ModelConfig(provider="openai", id="cheap-model")
    config.agents["general"].cheap_model = "cheap"
    config.defaults.cold_cache = ColdCacheConfig()
    judge = AsyncMock(return_value="cheap")
    model = ScriptedModel([answer("Ordinary answer")])
    install_model_providers(monkeypatch, {"default": model, "cheap": model})
    offered: list[str] = []

    @hook(EVENT_TURN_AUTHORED)
    async def authored(ctx: AuthoredTurnContext) -> AuthoredReply:
        offered.append(ctx.turn.model_name)
        return AuthoredReply("Fixed answer")

    bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("aid", [authored])])
    with (
        _live_request(request),
        patch_response_runner_module(typing_indicator=_noop_typing, select_cold_cache_model=judge),
    ):
        await runner.generate_response(request)

    assert offered == (["default"] if explicit_model else [])
    assert judge.await_count == len(model.requests) == (0 if explicit_model else 1)


def test_isolated_route_uses_effective_configured_endpoint(tmp_path: Path) -> None:
    """Resolve an operator choice before constructing a turn or authenticating to a provider."""
    config = _config(tmp_path)
    runtime_paths = runtime_paths_for(config)
    config.models["default"] = ModelConfig(
        provider="llama_cpp",
        id="fixture",
        extra_kwargs={"base_url": "http://127.0.0.1:1/v1", "client_params": {"base_url": "http://localhost:2/v1/"}},
    )
    assert plugin_api.isolated_route(config, runtime_paths, "default") == plugin_api.IsolatedModelRoute(
        model_name="default",
        provider="llama_cpp",
        model_id="fixture",
        api="chat_completions",
        endpoint="http://localhost:2/v1/chat/completions",
    )
    assert plugin_api.isolated_route(config, runtime_paths, "missing") is None

"""A Codex login failover is communicated once, only in the foreground conversation."""
# ruff: noqa: D103

from __future__ import annotations

from dataclasses import replace
from functools import partial
from itertools import count
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.config.participation import ParticipationConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.error_handling import describe_reply_error
from mindroom.llm.errors import PROVIDER_LOGIN_REQUIRED, ProviderError, RateLimited
from mindroom.llm.provider import ModelRequest, ModelSelected
from mindroom.participation import ParticipationDecision
from mindroom.providers.login_notices import claim_disconnected_notice, reset_disconnected_notice
from mindroom.providers.openai.codex_auth import login_required_error
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.turn_origin import TurnIntent
from tests.bot_helpers import _noop_typing_indicator, unwrap_extracted_collaborator
from tests.conftest import install_model_providers, patch_response_runner_module
from tests.fakes.scripted_model import Await, ScriptedModel, answer
from tests.response_runner_helpers import _bot, _plain_request, _target

if TYPE_CHECKING:
    from pathlib import Path


def _model(error: ProviderError, *, turns: int = 1) -> WrappedProvider:
    async def fail() -> None:
        raise error

    fallback = ScriptedModel([answer("The fallback answered.") for _ in range(turns)])
    return WrappedProvider(
        ScriptedModel([[Await(fail)] for _ in range(turns)]),
        partial(
            fallback_stream,
            model_name="codex-primary",
            chain=(ChainModel("backup", None, lambda: fallback, "login-test-backup"),),
            cooldown_key="login-test-primary",
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("login_required", [True, False])
async def test_pipeline_marks_login_failover_only(login_required: bool) -> None:
    error = login_required_error() if login_required else RateLimited("wait", provider="codex")
    events = [event async for event in _model(error).stream(ModelRequest(messages=()))]
    selected = [event for event in events if isinstance(event, ModelSelected)]
    assert [item.model_name for item in selected] == ["codex-primary", "backup"]
    last = selected[-1]
    assert (last.fallback_from_model, last.fallback_reason, last.fallback_provider) == (
        ("codex-primary", PROVIDER_LOGIN_REQUIRED, "codex") if login_required else (None, None, None)
    )


def test_disconnected_episode_and_terminal_copy(tmp_path: Path) -> None:
    for user in ("@alice:localhost", "@bob:localhost"):
        assert claim_disconnected_notice(tmp_path, user, "codex")
        assert not claim_disconnected_notice(tmp_path, user, "codex")
    reset_disconnected_notice(tmp_path, "@alice:localhost", "codex")
    assert claim_disconnected_notice(tmp_path, "@alice:localhost", "codex")
    assert not claim_disconnected_notice(tmp_path, "@bob:localhost", "codex")
    error = login_required_error()
    info = describe_reply_error(error)
    assert (info.title, info.summary) == (
        "Codex sign-in required",
        "Connect your Codex account in MindRoom Connections, then retry.",
    )
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"MINDROOM_PUBLIC_URL": "https://example.org/"})
    assert "https://example.org/connections/#model-accounts" in describe_reply_error(error, runtime_paths=paths).summary


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_visible_human_reply_posts_notice_once_until_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    paths = runner.deps.runtime_paths
    assert bot.client is not None
    event_ids = count()
    bot.client.room_send.side_effect = lambda **kwargs: nio.RoomSendResponse(
        event_id=f"$response-{next(event_ids)}",
        room_id=kwargs["room_id"],
    )
    install_model_providers(monkeypatch, {"default": _model(login_required_error(), turns=6)})
    with patch_response_runner_module(
        typing_indicator=_noop_typing_indicator,
        should_use_streaming=AsyncMock(return_value=streaming),
        create_participation_decider=lambda *_args, **_kwargs: AsyncMock(
            return_value=ParticipationDecision(action="respond", reason="approved fixture"),
        ),
    ):
        for index in range(6):
            event_id = f"$event-{index}"
            request = _plain_request(_target(reply_to_event_id=event_id), source_event_id=event_id)
            if index == 0:
                envelope = request.response_envelope
                origin = replace(envelope.origin, intent=TurnIntent.MANAGED_MESSAGE)
                request = replace(request, response_envelope=replace(envelope, origin=origin))
            if index == 1:
                envelope = request.response_envelope
                origin = replace(envelope.origin, source_kind=SILENT_SCHEDULE_SOURCE_KIND)
                request = replace(request, response_envelope=replace(envelope, origin=origin))
            if index == 2:
                request = replace(request, participation=ParticipationConfig())
            if index == 5:
                reset_disconnected_notice(paths.storage_root, "@user:localhost", "codex")
            await runner.generate_response(request)
            notices = [
                call.kwargs["content"]["body"]
                for call in bot.client.room_send.await_args_list
                if call.kwargs["content"].get("msgtype") == "m.notice"
                and "Codex isn't connected" in call.kwargs["content"]["body"]
            ]
            assert len(notices) == (0, 0, 0, 1, 1, 2)[index]
    assert all("I used backup for this reply" in notice for notice in notices)
